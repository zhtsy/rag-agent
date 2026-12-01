# 法律知识问答 Agent —— 冻结版架构规划（v1.0-freeze）

> 目标：一次性把系统收敛到「结构无硬伤、行为可解释、后续不再变更」的状态。
> 本文档是**唯一权威**。代码与本文档冲突时，以本文档为准；要改，先改本文档。

---

## 0. 为什么现在必须停

过去的改动有一个共同特征：**每一处都有充分理由，但合起来让主链路变成了 6 层 if 瀑布 + 3 套并行判据 + 40 个开关**。
后果不是功能差，而是**没人能一次讲清"一个问题进来会发生什么"**——包括写代码的人。

这次不做增量优化，做三件事：**划边界、定契约、删冗余**。做完之后，对外行为、模块边界、配置项、评测口径四样东西冻结。

---

## 1. 现状诊断

### 1.1 结构性问题

| # | 问题 | 证据 | 后果 |
|---|---|---|---|
| S1 | 检索实现与编排混在一个文件 | `rag_agent.py` 3276 行，其中 `_search_knowledge_base_impl` 占 863–1240（377 行） | 检索链路**零单测**（需加载 1.2G reranker），改一处只能靠全量回归验证 |
| S2 | 阶段 1 是 6 层 if 瀑布，**顺序本身承载语义** | `rag_agent.py:2395–2504`：元问题 → 前置闸 → 代词 → 书名号 → 裸法名 → 模型决策 → 显式要求 | 顺序不能调、不能读，只能靠注释解释"为什么放这后面" |
| S3 | 三套并行判据描述同一件事 | `law_scope.missing_laws` / `missing_bare_laws` / `derived_gap` 与 `law_gate.decide` / `declare` 并存 | 同一个问题两处能给出不同结论，改一处不知道另一处要不要跟着改 |

### 1.2 正确性缺陷（有行号，必须修）

| # | 缺陷 | 位置 | 影响 |
|---|---|---|---|
| B1 | `.env` 里 `RAG_TRACE_FILE` 出现两次，后者为空，dotenv 取后者 | `.env:10` / `.env:64`，`obs.py:50-56` | **trace 全程不落盘**，所有性能/路由分析都是盲的 |
| B2 | 决策整段失败 → 不检索直接生成 | `rag_agent.py:2071-2073` | 该查不查、凭记忆答，外部只看到 `status=ungrounded` |
| B3 | `thread_id` 取不到 → 一律 `"default"` | `rag_agent.py:1739-1740` | **跨会话串台**：两个用户的上下文可能混到一起 |
| B4 | `_push_token` 队列异常 `except: pass` | `rag_agent.py:254-255` | token 静默丢失，用户看到答案突然缺字，日志无痕 |
| B5 | 声明（缺料/派生缺口）只靠提示词，7B 遵守率不稳 | `rag_agent.py:1223-1233` + 生成侧 | 实测 D06 声明生成了但模型不复述，等于没做 |

### 1.3 认知负担（这是"繁琐感"的真正来源）

| 项 | 现状 | 处理 |
|---|---|---|
| 环境变量 | 40+ 个，含大量内部常量（超时、重试、TTL） | 收敛为 **18 个产品级**，其余写死进代码 |
| 索引目录 | 11 个 `chroma_db*`（含 `chroma_db`、`_v2`、`_v3`、5 个 bak） | 只留主库 + 1 个备份 |
| 遗留链路 | `admin_app` + `qa_logger` + `streamlit_app` 一条（读 MySQL），`evidence.py` + `mcp_server.py` 一条 | 前者归档，后者保留（有测试） |
| 死代码 | `flywheel_analyzer.py`（703 行，0 import）、`ENTITY_FILTER_SUPPORTED`（只给 health 用）、旧三道闸函数 | 删除 |

---

## 2. 目标架构

### 2.1 分层与依赖方向（只允许向下依赖）

```
┌─────────────────────────────────────────────────────┐
│ L5 接入层    main1.py（HTTP/SSE）、mcp_server.py      │  鉴权 · 并发 · 流式
├─────────────────────────────────────────────────────┤
│ L4 编排层    rag_agent.py（LangGraph 三节点）         │  只做流程，不做检索
│              agent ──tools──> assess ──> agent        │
├─────────────────────────────────────────────────────┤
│ L3 能力层    retrieval_service.py（检索全链）        │
│              answer_service.py（生成 + 声明注入）     │
├─────────────────────────────────────────────────────┤
│ L2 判据层    law_gate.py（能不能答）                  │
│              kb_meta.py（库里有什么）                 │
│              law_scope.py（法名归一，纯字符串）        │
│              confidence.py / faithfulness.py（答案定性）│
├─────────────────────────────────────────────────────┤
│ L1 基础设施  embeddings / bm25 / rerank / chroma /    │
│              redis_checkpoint / memory_store / obs    │
└─────────────────────────────────────────────────────┘
```

**硬规则**：L4 不允许出现 `vectorstore.search`、`rerank`、`build prompt` 这类实现细节；L3 不允许出现 `if state["messages"]` 这类流程判断。跨层调用只能向下。

### 2.2 五层职责边界（越界即视为架构违规，写进契约测试）

| 层 | 只负责 | 明确不负责 |
|---|---|---|
| L4 编排 | 决定"查不查 / 查几次 / 什么时候生成" | 怎么检索、怎么拼证据、怎么打分 |
| L3 能力 | 给定 query 返回候选 + 分数 + 声明 | 决定要不要查、要不要拒答 |
| L2 判据 | 纯函数式判定（名字在不在、条号在不在、域外与否） | I/O（除一次全库文件名清单） |
| L1 基础 | 连接、缓存、模型加载、落盘 | 任何业务语义 |

### 2.3 四条设计原则（写进文档，供你背）

**P1 确定性归代码，语义归模型。**
法名存不存在、条号在不在、是不是域外、算术——这些有确定答案的事必须由代码定，不能让模型"觉得"。
反之，"这句话在问什么""这些证据够不够""怎么组织答案"必须交给模型，不能用正则替代。
**判断依据**：能不能写出一个不依赖模型的判据。能写就归代码。

**P2 判据的误判代价决定它的位置。**
说"有"只是去检索（可恢复），说"没有"就是直接拒答（不可恢复）。所以"宁可放过"的判据放前面当路由，"宁可错杀"的判据放后面当闸门。

**P3 每一种"拒绝"都必须有确定性出口。**
凡是影响用户看到什么的判断，不能只有提示词。提示词是概率，概率会失效。B5 就是教训。

**P4 静默降级必须显式。**
所有 `except: pass` 要么改成"记日志 + 走确定性兜底"，要么在 `signals` 里留痕。不允许"看起来正常但其实失效"（B1/B4 就是这类）。

---

## 3. 冻结契约

### 3.1 对外接口（不再变更）

| 接口 | 契约 |
|---|---|
| `POST /chat/stream` | SSE。`data:{"text":...}` 逐 token，终帧含 `sources/confidence/status/contexts/timings/signals`，`data:[DONE]` 结束 |
| `status` 五态 | `answered` / `out_of_scope`（无证据）/ `missed`（有证据却拒）/ `ungrounded`（无证据硬答）/ `hedged` |
| `confidence` | rerank **原始** max（未加 boost），拒答时为 `null` |
| 鉴权 | `X-API-Key` 或 `Authorization: Bearer`；`/`、`/health`、`/feedback` 开放 |
| 会话 | `session_id` 必填且**必须唯一**（B3 修复后缺失即 400，不再兜底成 `default`） |

### 3.2 配置冻结：40+ → 18

**保留（产品级，可调）**

| 变量 | 默认 | 说明 |
|---|---|---|
| `RAG_RERANK_WINDOW` | 12 | 精排窗口 |
| `RAG_MIN_RELEVANT` | 0.15 | 相关性门槛 |
| `RAG_SCOPED_K` | 15 | 点名法名时的召回数 |
| `RAG_LLM_PROVIDER` | deepseek | deepseek/hybrid/local |
| `RAG_LOCAL_LLM_MODEL` | qwen2.5:7b | |
| `RAG_EMBED_PROVIDER` | bge | bge/ollama |
| `RAG_EMBED_MODEL` | bge-base-zh-v1.5 | |
| `RAG_RERANKER_PATH` | BAAI/bge-reranker-base | |
| `RAG_MAX_CONCURRENT` | 4 | 并发上限 |
| `RAG_QUEUE_WAIT` | 8 | 排队预算 |
| `RAG_API_KEY` / `RAG_API_KEY_FILE` | — | 鉴权 |
| `RAG_ALLOW_REGISTER` | 0 | 注册开关 |
| `RAG_ANSWER_GUARD` | 1 | 完整性兜底 |
| `RAG_TRACE_FILE` | `logs/trace.jsonl` | **修 B1** |
| `RAG_LAW_GATE` | 1 | 三道闸总开关（保留一个总开关便于对照） |
| `RAG_LAW_GRAPH` | 1 | 条文引用图 |
| `RAG_CACHE_TTL` | 3600 | 检索缓存 |

**删除或写死（不再读环境变量）**
`RAG_ASSESS_*`（3 个）→ 常量 `ASSESS_TIMEOUT=8`、`ASSESS_SKIP_SCORE=0.90`
`RAG_DECIDE_RETRY*`（2 个）→ 常量
`RAG_TOPIC_JUDGE` / `RAG_TOPIC_TIMEOUT` → 规则层恒定生效，模型判定分支删除
`RAG_NO_TABLE` / `RAG_SHADOW_PENALTY` / `RAG_SHADOW_DEDUP_RATIO` / `RAG_QUERY_REWRITE` / `RAG_RERANK_CANDIDATES` → 删除（消融实验改用 `RAG_ABLATE` 单一入口，只给评测脚本用）
`RAG_CKPT_*`（3 个）→ 常量
`RAG_MEMORY_EVAL_SESSIONS` → 常量（评测会话永不写记忆）

### 3.3 评测口径冻结

| 套件 | 指标 | 基线 |
|---|---|---|
| 主回归 71 题 | 平均得分 / 召回率 | **0.958 / 1.000** |
| OOD 40 条 | 合格数 | 37 |
| 工具过程 12 条 | 三个独立布尔 | 12/12 |
| pytest | 全过 | 753 |

**冻结规则**：基线只允许"上升"。任何改动后若低于基线，视为回归，必须修回或显式降级并在 `RESULTS.md` 记录原因。

---

## 4. 实施阶段

### P0 修正确性缺陷（不改变架构，先止血）
1. B1 `.env` 重复键 + `obs` 空路径显式报错
2. B3 `session_id` 缺失即 400
3. B2 决策失败 → 走确定性强制检索（不是直接生成）
4. B4 `_push_token` 异常计数 + 日志 + `signals.token_drop`
5. 验证：71 题 0.958 + pytest 全绿 + trace 文件真的有内容

### P1 拆层（纯搬移，不改行为）
6. 抽 `retrieval_service.py`：`_search_knowledge_base_impl` + 后过滤 + 去重 + 精排 + 组装
7. 抽 `route_planner.py`：把 `2395-2504` 的 6 层瀑布压成 `plan(state) -> RetrievalPlan`
8. 删死代码：`flywheel_analyzer.py`、`ENTITY_FILTER_SUPPORTED`、`law_scope` 里被 `law_gate` 取代的三个函数
9. 验证：71 题答案文本**逐字不变**（`details[].answer` diff）

### P2 声明确定性化（已完成）与元数据过滤（**不做**）

10. 【不做】检索层加 jurisdiction / doc_type 过滤 → 域外闸从"词表判断"变成"0 命中"。
    理由：这个过滤会改变召回集，必须重跑全部评测；而域外闸当前行为已正确
    （11/11 构造用例通过）。它是"更优雅的实现"，不是"修 bug"。冻结版阶段
    不做会改变召回分布的改动——那属于"让系统更好看"，不属于"让系统不出错"。
    留给 v2，与索引重建一起做。
11. 【已完成】声明改为**确定性前置**（B5）：生成前由代码把缺料声明推给前端，
    模型再续写正文，不依赖模型复述。
12. 【已验证】OOD 40 条 **38 合格**（基线 37，近名法 9→10）；
    CT / D6 / J5 三条声明 100% 出现在答案最前面。

### P3 冻结与文档
13. 补契约测试：`tests/test_architecture.py`（分层依赖越界扫描）+ `tests/test_flow_contract.py`（假 LLM 跑图，钉住五态）
14. 三份文档：`ARCHITECTURE.md`（分层+调用链）、`DECISIONS.md`（每个判据的存在理由）、`CONFIG.md`（18 项配置表）
15. 清理 11 个索引目录 → 1 主 + 1 备份；打 tag `v1.0-freeze`

---

## 5. 明确不做（避免再次发散）

| 不做 | 理由 |
|---|---|
| 重写 chunker 修「修改决定」条号 | 438 块，无场景，改完无法证明变好 |
| 加更多拒答闸（A05 碳排放权 / A06 跨境电商） | 两个低成本判据都已被数据否掉，继续加等于过拟合 |
| 换更大模型 / 换向量库 | 当前瓶颈不在模型，在评测与结构 |
| 做多跳推理、GraphRAG 升级 | 出度 0.08，没有可走的路 |
| admin_app 那一整条 MySQL 链路 | 与主问答无关，归档到 `sandbox/legacy/` |

---

## 6. 验收标准（冻结的定义）

一次改动达到以下五条，系统即视为"冻结版"：

1. **一条命令起服务，一条命令跑回归**，两条都在 README 第一屏
2. **任何一个问题进来，能在 10 秒内讲清走了哪条路**（trace 里 `route` + `plan.reason` 齐全）
3. **每种拒答都有确定性出口**，不依赖提示词
4. **契约测试能挡住跨层调用与行为漂移**
5. **文档与代码一一对应**，`DECISIONS.md` 里每个判据都写着"为什么留/为什么删"
