# 系统架构（v1.0-freeze）

一份问答从进来到出去，代码到底做了什么。**这份文档是给你背的**：任何一处与代码不符，以本文档为准，先改文档再改代码。

---

## 一、一句话说清这个系统

> 一个**确定性边界包住模型自主区**的法律问答 Agent：
> 代码负责"这部法在不在库、这条有没有、是不是域外、算术对不对"，
> 模型负责"这句话在问什么、这些证据够不够、怎么组织答案"。
> 两者之间用**四工具 + 一次反思**连接，全部状态进 Redis，全链路留 trace。

---

## 二、分层（只允许向上层调用下层，反向即违规）

```
L5 接入    main1.py           HTTP/SSE、鉴权、并发闸门、归档
L4 编排    rag_agent.py       LangGraph 三节点：agent → tools → assess
L3 能力    （检索/生成实现）   _search_knowledge_base_impl、生成器
L2 判据    law_gate / kb_meta / law_scope / confidence / faithfulness
L1 基础    embeddings / bm25 / rerank / chroma / redis / mysql / obs
```

**L4 不许出现** `vectorstore.search`、`rerank`、`build prompt`。
**L3 不许出现** `if state["messages"]`。
违反这两条，架构就开始烂。

---

## 三、一次问答的完整时序

### 3.1 接入（main1.py）

```
POST /chat/stream
  → require_chat_access（X-API-Key 或 Bearer；缺失 401，服务端没配 503）
  → 会话决定：
      登录用户 → conversation_id（归属校验 404）
      未登录   → resolve_session_id 三档
                 ① 传了真 ID → 用它
                 ② 没传/占位符 → anon-<客户端指纹>（同设备复用）
                 ③ 连指纹都没有 → 每次新会话
                 （绝不使用固定默认值，否则 A 的问题会出现在 B 的上下文里）
  → 并发闸门（RAG_MAX_CONCURRENT + RAG_QUEUE_WAIT，超时 429）
  → obs.start(question)  开一条 trace
  → stream_conversation()
```

### 3.2 图（rag_agent.py）

```
        ┌─────────────────────────────────┐
        │            agent                │
        │  阶段1：要不要查（六层瀑布）      │
        │  阶段2：流式生成                 │
        └───────────┬─────────────────────┘
                    │ should_continue
        ┌───────────┴───────────┐
        │ 有 tool_calls         │ 无 / 本轮已有 3 条回执
        ▼                       ▼
   ┌─────────┐               END
   │  tools  │  执行四个工具之一
   └────┬────┘
        │ add_edge（必经）
        ▼
   ┌─────────┐
   │ assess  │  证据够不够？不够 → 带 next_query 再查一次
   └────┬────┘  够 / 跳过 → 回 agent 生成
        └──────────────► agent
```

**注意**：`tools → agent` 没有直连边，任何检索之后必经 `assess`。这是"反思"的位置。

### 3.3 阶段 1：六层瀑布（顺序即语义，不能调）

`agent_node` 里 `if not already_retrieved:` 之后的顺序：

| 层 | 判据 | 触发后 | 为什么在这个位置 |
|---|---|---|---|
| 1 | `tool_router.wants_law_list` | 伪造 `list_laws` 回执 | 最先：问"库里有哪些法"时可能一个完整法名都点不到 |
| 2 | `law_gate.decide` → `outside` / `absent` | 直接拒答并 return | 必须在模型决策之前：7B 会自决"不用查"，闸门就没机会执行（实测香港利得税） |
| 3 | 有代词 + `prev_entities` | 用记忆里的实体强制检索 | 指代消解的前置 |
| 4 | `entities` 非空（书名号） | 代码强制注入检索 | 显式指称，模型没有"查不查"的发言权 |
| 5 | `bare_law_names` 非空（无书名号） | 同上 | 中文里"计量法第三十六条"才是常态 |
| 6 | `_run_tool_decision`（模型自主） | 按模型给的 tool_calls 走 | 语义判断（要不要算、要不要列目录）只有模型能做 |
| 6.5 | 模型沉默 + `requires_retrieval`（用户说"根据知识库"） | 强制注入 | 放在 6 之后：只接管"决定"，不接管"措辞"（措辞影响召回 8 倍） |

**决策失败**（模型/网络异常）：法律类问题 → 确定性强制检索（查不到会拒答，比编答案安全）；非法律类 → 返回 None 交给生成。

### 3.4 阶段 2：生成

```
选 system prompt（有证据 / 无证据）
  → 拼滚动摘要（话题变了就不拼）
  → 【确定性前置】缺料声明 gap_banner 先推给前端   ← 2026-12-01 新增
  → local_llm_stream.astream(...) 逐 token 清洗后推送
  → 合并成 AIMessage（content = banner + 正文）
```

**为什么声明要前置**：提示词是概率，概率会失效。D06 问《企业所得税法实施细则》，gap note 进了上下文，7B 仍然直接说"根据《企业所得税法实施条例》"就答了。现在代码先推这一句，模型复述与否只影响是否重复。

### 3.5 工具：四个，四层控制

| 工具 | 干什么 | 由谁触发 |
|---|---|---|
| `search_knowledge_base` | 混合检索 + 精排 + 组装证据 | 图层强制 / 模型自主 |
| `get_article_text` | 按法名 + 条号取原文 | 模型自主（补全上下文） |
| `calculate` | AST 白名单算术 | 模型自主（纯算术题算完直接放行） |
| `list_laws` | 列知识库法规目录 | 代码造调用（元问题） |

**控制顺序**：代码造调用（列目录）→ 代码强制检索（法名/条号/法律术语）→ 模型自主 → 用户显式要求。

### 3.6 检索内部（`_search_knowledge_base_impl`）

```
query 自包含判定（不自包含才改写，自包含用原话兜底）
  → 条文引用图 law_graph（法名+条号 → 内存索引，TTL 300s；0 行自动降级）
  → 精确条号直取 _exact_article_lookup（where source_file + article，conf 0.9，最多 8 块）
  → law_gate.decide（域外 / 未收录 → 拒答）
  → scoped_sources（点名了法 → 只在该法文件里召回）
  → 两路召回：BM25(k=10/15) + 向量(k=10/15)，RRF weights=[0.4, 0.6]
  → 作用域后过滤 → 影子去重（同法同条 / 3-gram 覆盖 ≥0.85）
  → rerank 窗口截断（只精排前 12）
  → compute_score → 语义选块（retrieval_policy.select）
  → top1 < 0.15 → 「未在知识库中找到相关信息」（sources 与 contexts 都置空）
  → 拼【来源】【置信度】+ law_gate.declare（派生缺口声明）
```

### 3.7 收尾（main1.py）

```
aget_session_meta → 下发终帧 {sources, confidence, status, contexts, timings, signals}
finalize_turn → 写 chat_turns / 摘要 / 实体（失败只 warning，不影响答案）
obs.finish → 一行 JSON 落 logs/trace.jsonl
```

---

## 四、五态与置信度

| status | 含义 | 谁判 |
|---|---|---|
| `answered` | 正常作答 | 有证据 + 不像拒答 |
| `out_of_scope` | 无证据拒答（正常行为） | top1 < 0.15 或域外闸 |
| `missed` | **有证据却拒答**（要查） | 有 sources 但答案像拒答 |
| `ungrounded` | **无证据硬答**（幻觉风险） | 无 sources 但答案不像拒答 |
| `hedged` | 答了但带回避 | 措辞判据 |

`confidence` = rerank **原始 max**（不加 boost），拒答时为 `null`。它**不是**"答对的概率"，别做业务阈值。

---

## 五、状态与存储

| 存什么 | 存哪 | 丢了会怎样 |
|---|---|---|
| 图执行状态（messages 全序列） | Redis `lg:ckpt:*`，TTL 7 天 | 断点续跑能力消失，回落到 MySQL 台账补最近几轮 |
| 会话台账 | MySQL `chat_turns` | 前端历史列表为空 |
| 会话元信息 / 摘要 | MySQL `chat_summaries` | 多轮"重讲前情"变弱 |
| 会话归属 | SQLite `app.db` | 登录用户的会话列表 |
| 请求级 trace | `logs/trace.jsonl` | 性能与路由分析全盲（**曾经的静默坑**） |

**checkpoint 与台账不是冗余**：前者存图状态（含 tool_calls 与证据原文），后者只存"问-答-来源"的人可读记录。

---

## 六、判据放在哪（为什么这样分）

| 判据 | 层 | 输出 | 误判代价 |
|---|---|---|---|
| 法名归一 `law_stem` | L2 纯字符串 | 归一后的名字 | 无（只是字符串） |
| 库里有没有 `law_gate.decide` | L2 → 检索入口 | 拒答 / 放行 | **高**：判错即拒答，故必须保守（双向包含） |
| 是不是域外 | L2 → 检索入口 | 拒答 | 高：故词表 + 位置 + 邻近法律词四条同时成立 |
| 派生缺口 `declare/banner` | L2 → 结果拼装 | 只加声明 | 低：不拒答，故可以激进 |
| 相关性 `0.15` | L3 选块 | 落空 | 中：只挡噪声地板，不挡"看着像" |
| 证据够不够 `assess` | L4 反思 | 补查一次 | 低：最多多查一次 |
| 答案像不像拒答 | L2 定性 | 只改 status | 低：不影响答案内容 |

**一句话**：误判代价高的判据放前面且保守，代价低的判据放后面且激进。

---

## 七、配置（18 项，唯一真相）

见 `docs/CONFIG.md`。原则：**环境变量只放"产品级可调项"**，内部常量（超时、重试、TTL、阈值）写死进代码，避免"改了参数不生效"。

---

## 八、评测口径

| 套件 | 指标 | 基线 |
|---|---|---|
| 71 题主回归 | 平均分 / 召回 | 0.958 / 1.000 |
| 40 条 OOD | 合格数 | 37 |
| 12 条工具过程 | 三个独立布尔 | 12/12 |
| pytest | 全绿 | 753 |

**只允许上升**。低于基线视为回归。
