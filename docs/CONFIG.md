# 配置表（v1.0-freeze）

## 原则

**环境变量只放"产品级可调项"。** 内部常量（超时、重试次数、TTL、阈值）写死进代码。

理由：曾经有 40+ 个 `os.environ.get` 散在十几个文件里，其中大部分是"内部实现细节"。后果是**改了参数不生效**——你以为是产品配置，其实是某处代码里有默认值覆盖；或者改了 A 文件，B 文件还读旧名。这类问题排查成本远高于它带来的灵活性。

判断标准：**这个值需要运维/部署时改吗？** 需要 → 环境变量；不需要 → 常量。

---

## 一、保留的 18 项

### 检索

| 变量 | 默认 | 作用 | 调整后果 |
|---|---|---|---|
| `RAG_RERANK_WINDOW` | 12 | 只精排前 N 块 | 调小更快但会截掉正确块（**最差正确块历史位次第 7**，12 有余量）；调大更准但线性变慢 |
| `RAG_MIN_RELEVANT` | 0.15 | top1 低于此值判"检索落空" | 只挡噪声地板：OOD 实测 0.0143，正常题 ≥0.6，中间无重叠。**不要当"答对概率"用** |
| `RAG_SCOPED_K` | 15 | 点名某部法时的召回数 | 收窄到该法后块少，15 足够；调大只是多花 rerank |
| `RAG_CACHE_TTL` | 3600 | 检索缓存有效期 | 语料变更后旧结果最多残留这么久 |
| `RAG_LAW_GATE` | 1 | 三道闸（域外/未收录/派生声明）总开关 | 只在对照实验时关；关掉后"问不存在的法"会拿别的法条文硬答 |
| `RAG_LAW_GRAPH` | 1 | 条文引用图 | 关掉后"被哪些条文援引"类问题从 1.000 掉到 0.364（11 道图谱题消融实测） |

### 模型

| 变量 | 默认 | 作用 |
|---|---|---|
| `RAG_LLM_PROVIDER` | deepseek | `deepseek` 全云 / `hybrid` 云决策+本地生成 / `local` 全本地 |
| `RAG_LOCAL_LLM_MODEL` | qwen2.5:7b | 本地生成模型 |
| `RAG_EMBED_PROVIDER` | bge | `bge`（进程内，768 维）/ `ollama`（bge-m3，1024 维）。**换它必须换索引**，维度不兼容 |
| `RAG_EMBED_MODEL` | bge-base-zh-v1.5 | 与索引 `index_meta` 里记录的一致，否则启动报错 |
| `RAG_RERANKER_PATH` | BAAI/bge-reranker-base | 本地权重路径（离线环境必填） |

### 服务

| 变量 | 默认 | 作用 |
|---|---|---|
| `RAG_MAX_CONCURRENT` | 4 | 流式并发上限（2 核机器别往上调） |
| `RAG_QUEUE_WAIT` | 8 | 排队预算（秒），超时返回 429 |
| `RAG_API_KEY` | — | 接口密钥；也可用 `.rag_api_key` 文件（**优先文件**，改完立即生效免重启） |
| `RAG_ALLOW_REGISTER` | 0 | 是否开放注册；内网 demo 才开 |
| `RAG_ANSWER_GUARD` | 1 | 答案完整性兜底（漏维度时追加提醒） |

### 观测

| 变量 | 默认 | 作用 |
|---|---|---|
| `RAG_TRACE_FILE` | `logs/trace.jsonl` | 请求级 trace 落盘路径。**整个 .env 里只能出现一次**——重复时 dotenv 取最后一个，写成空值会让 trace 静默不落盘（真实事故） |

---

## 二、已删除 / 写死为常量

| 原变量 | 处理 | 理由 |
|---|---|---|
| `RAG_RERANK_CANDIDATES` | 删除（读到时告警） | 旧名，说的是"候选数"实际是"窗口"，名不符实 |
| `RAG_ASSESS` / `RAG_ASSESS_PROVIDER` / `RAG_ASSESS_SKIP_SCORE` / `RAG_ASSESS_TIMEOUT` | 常量 `8s / 0.90` | 评估节点的行为不是运维可调项；开关只在消融时用，改由 `RAG_ABLATE=assess` 统一控制 |
| `RAG_DECIDE_RETRY` / `RAG_DECIDE_RETRY_TIMEOUT` | 常量（重试 1 次，8s） | 同上 |
| `RAG_TOPIC_JUDGE` / `RAG_TOPIC_TIMEOUT` | 删除模型分支，规则层恒定生效 | 模型判话题默认关，线上从未启用；留着只会让人以为有这功能 |
| `RAG_NO_TABLE` / `RAG_SHADOW_PENALTY` / `RAG_SHADOW_DEDUP_RATIO` / `RAG_QUERY_REWRITE` | 合入 `RAG_ABLATE`（逗号分隔） | 这些都是消融开关，不是产品配置；分散在 4 个变量里，改一个忘一个 |
| `RAG_CKPT_PREFIX` / `RAG_CKPT_TTL` / `RAG_CKPT_MAX` | 常量 | 没有场景需要部署时改 |
| `RAG_MEMORY_EVAL_SESSIONS` | 常量 0 | 评测会话永不写记忆，这是正确性要求不是配置 |
| `LANGSMITH_*`（4 个） | 从 .env 删除 | 已停用（额度耗尽且限流会阻塞重试），保留键只会误导 |

---

## 三、常见调整场景

**「答得太慢」**
先看 trace：`stages` 里 `retrieve` / `rerank` / `llm` 三段各占多少。
- `llm` 占大头 → 换 provider 或降 `RAG_LOCAL_NUM_*`
- `rerank` 占大头 → 降 `RAG_RERANK_WINDOW`（12 → 8，实测分数不变但快 30%）
- `retrieve` 占大头 → 检查是否点名了法却没收敛（看 trace 的 `candidates`）

**「总是拒答」**
看 `retrieval_top1`。低于 0.15 是检索真没找到，不是门槛问题——**不要降门槛**，那是把噪声放进来。

**「答案引用了错误的法」**
看该轮 trace 的 `route`，以及日志里有没有 `📄 缺口声明`。若有声明但答案没体现，是模型复述问题（现在声明已确定性前置）。

**「换索引」**
`RAG_CHROMA_DIR` 指到新目录；必须同步 `RAG_EMBED_PROVIDER` / `RAG_EMBED_MODEL`（维度要匹配 `index_meta`）。
