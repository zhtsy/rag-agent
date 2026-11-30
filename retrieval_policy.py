# -*- coding: utf-8 -*-
"""检索的「选块策略」——纯函数，零依赖。

为什么要把这几行从 `rag_agent.py` 里搬出来
──────────────────────────────────────────
这个文件里没有任何模型、没有 langchain、没有 jieba。原因是**可测试性**：
`rag_agent.py` 一 import 就会加载 chroma + bge-reranker（约 15 秒 / 1.2GB），
真正出过 bug 的那几行逻辑因此从来没被自动化测试覆盖过 —— 每次改完只能靠
跑 38 条 eval 看总分，而总分是模型生成的，抖动足以把 bug 掩盖掉。

而这里编码的三条规则，每一条都对应一次线上事故：

  1. `DEFAULT_RERANK_WINDOW = 12`
     曾是 6。T019「加里奥为什么能吸收魔法」的 12 个候选里，含「禁魔石」的
     3 块在 RRF 里排下标 6/7/8，被截在门外，答案永远吐不出「禁魔石」。

  2. 排序分（含关键词加成）与原始分**分开存放**
     曾把加成后的 0.9966+0.05=1.0466 当成置信度写进结果，超过 1 后被下游
     `<= 1.0` 的过滤整条丢掉，满分题于是显示成 0.5（"无度量"）。

  3. 取前 5 必须**纯按分数**
     曾用「关键词命中硬占 4 个名额 + 另一队列补 1 个」，导致第 5 高分
     （0.4942，含禁魔石）被砍，换进一个 0.285 的低分块 —— 高分被低分挤掉。

测试在 `tests/test_retrieval_policy.py`，其中 `test_window_6_drops_forbidden_stone`
就是"把窗口改回 6 会立刻变红"的那一条。
"""

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ========== 策略常量（唯一的定义点，rag_agent 从这里取） ==========

# ⚠️ 历史：这里曾经有个 `DEFAULT_RERANK_CANDIDATES = 10`，配 `candidate_window()` /
# `rerank_window()` 两个"按索引规模自适应放大窗口"的函数。那条规则从上线起一次
# 都没触发过（候选数由 k 决定，跟库有多大无关），而且名字长得像"候选数"，实际
# 掐的是"窗口"——.env 里那个 `RAG_RERANK_CANDIDATES=12` 就是这么一路误导下来的。
# 2026-11-30 一并删除，只保留 `DEFAULT_RERANK_WINDOW` 一个定义点。

# rerank 精排窗口（2026-11-25 恢复截断）。
#
# 候选池 → 只精排前 N 块，后面的直接丢弃。这是整条链路唯一的"用便宜排序换时间"
# 的开关：RRF 排出的顺序在这里第一次、也是唯一一次真正影响最终结果。全量精排时
# 它被 rerank 完全覆盖（排序无意义），恢复窗口后才重新成为"粗排"。
#
# 12 的来历：71 道评测题里 31 道走精确条号直取、不进 ensemble；真正走两路召回
# 的 39 道，正确块最差位次是 7。硬下限是 8 —— 窗口 6 会掉 MX03/MX05 那两道
# 表格题，与 T019「禁魔石」排 6/7/8 被截掉是同一种失效。
# ⚠️ 换语料必须重测这个位次分布，不能照搬 12（v3 的 3,000 块语料上出现过第 12）。
DEFAULT_RERANK_WINDOW = 12

# 相关性门槛。rerank 分回答的是"这块与问题有多相关"，而向量检索 + RRF 无论相关
# 与否都会返回 top-k。实测越界问题（"马斯克是谁"）top1 只有 0.0026~0.0535，
# 正常问题最低 0.6078，中间差一个数量级，0.15 落在空档里。
DEFAULT_MIN_RELEVANT = 0.15

# 关键词加成的权重。**默认关闭（0.0）**，机制保留，见下。
#
# 为什么从 0.05 改成 0
# ────────────────────
# 它原本的意图是"只在分数接近时做倾向"，但量级从来没对上过：
#
#   · 加成值 0.05
#   · 实测 rerank 分差 0.0019 ~ 0.005（同一题相邻名次之间）
#   · 0.05 是分差的 10~26 倍
#
# 所以它不是"微调"，是硬性优先。拿真实候选做对照（2026-11-24，5 道法律题，
# 同一批候选、同一批重排分，只改 boost）：4 道题的 top-5 完全一致，1 道题的
# 第 1 名与第 8 名互换。看着"没影响"，是因为法条块几乎**全部**命中关键词
# （实测 11/11、13/13、18/19、17/19）——大家一起加 0.05 等于都没加，
# 加成退化成常数。"没问题"是巧合，不是设计成立。
#
# 真正的风险场景恰好是向量检索最擅长的场景：**正确答案的措辞不含问题原词**。
# 问「被辞退能拿多少补偿」，条文写的是「经济补偿」「违法解除劳动合同」；
# 那 0.05 足够把它挤到 top-5 之外。而"同义改写"正是这条链路要解决的问题，
# 用它去惩罚同义改写，方向是反的。
#
# 保留机制（`select(..., boost=...)` 仍然生效）是为了两件事：
#   1. tests 里那两条事故测试仍能验证"加成不污染 raw"；
#   2. 将来真找到量级合适的值（< 0.002），改这一行就能开。
KEYWORD_BOOST = 0.0

# 最终喂给大模型的内容块数量。
TOP_K = 5

# 参与关键词加成的词长度下限、以及不承载检索意图的词。
MIN_KEYWORD_LEN = 2
STOPWORDS = frozenset({
    "什么", "为什么", "怎么", "如何", "哪里", "哪个", "介绍", "告诉",
    "根据", "知识库", "的", "了", "是", "能", "会", "被", "把", "和", "与",
})


@dataclass
class Selection:
    """选块结果。

    items 里每项是 `(原始下标, 排序分, 原始 rerank 分)`：
      · 排序分（含关键词加成）只用来**排名次**；
      · 原始分才是"这块与问题有多相关"的真实度量，置信度必须取它。
    两者分开存就是为了不再犯文件头第 2 条那个错。
    """

    items: List[Tuple[int, float, float]]
    best_raw: float
    relevant: bool
    n_candidates: int

    @property
    def indices(self) -> List[int]:
        return [i for i, _, _ in self.items]

    @property
    def raw_scores(self) -> List[float]:
        return [r for _, _, r in self.items]


def fallback_tokenize(text: str) -> List[str]:
    """不依赖 jieba 的粗切：按非中文/非字母数字边界切开。

    在线链路用的是 jieba（词边界准得多），这里只给"没装 jieba 的环境"兜底，
    比如 CI。测试用它可以不引入 jieba 依赖。
    """
    import re

    return re.findall(r"[\u4e00-\u9fa5]+|[a-zA-Z0-9]+", text or "")


def extract_keywords(
    query: str, tokenizer: Callable[[str], Sequence[str]] = None
) -> List[str]:
    """从 query 里取用于加成的关键词：长度 ≥2 且不在停用词表里。"""
    tok = tokenizer or fallback_tokenize
    return [
        w for w in tok(query or "")
        if len(w) >= MIN_KEYWORD_LEN and w not in STOPWORDS
    ]


def candidate_slice(total: int, max_candidates: int) -> range:
    """rerank 之前要打分的那一段下标。

    截断必须发生在 **rerank 之前**（打分耗时正比于候选对数），所以这里返回
    下标区间而不是过滤后的列表。`max_candidates <= 0` 视为不截断。
    """
    if max_candidates is None or max_candidates <= 0:
        return range(total)
    return range(min(total, max_candidates))


# 窗口覆盖值的环境变量名。
#
# 历史坑（2026-11-30 修）：这条配置原名 `RAG_RERANK_CANDIDATES`，名字里的
# "CANDIDATES（候选数）"和它实际的作用（窗口 = 只精排前 N 块）完全不是一回事。
# 加上当年还有个同名的 `candidate_window()` 死函数，排查时极易被带偏 —— 实验里
# 改了代码不生效，就是因为 `.env` 用这个旧名把值钉住了。
#
# 现在主用 `RAG_RERANK_WINDOW`，旧名继续兼容（云端那份 .env 我不动，靠兼容活着），
# 但旧名一旦被使用就在启动日志里喊一声，提醒该改了。
ENV_WINDOW = "RAG_RERANK_WINDOW"
ENV_WINDOW_LEGACY = "RAG_RERANK_CANDIDATES"


def env_window(environ=None) -> "Optional[str]":
    """读窗口覆盖值。新名优先，旧名兜底，都没有返回 None。

    这是**唯一**的读取入口：`rerank_budget`、`/health`、缓存 key 签名、启动日志
    全部走它。以前这三处各读各的 `os.environ.get("RAG_RERANK_CANDIDATES")`，
    改名时漏掉任何一处就是新的"改代码不生效"。
    """
    env = os.environ if environ is None else environ
    for name in (ENV_WINDOW, ENV_WINDOW_LEGACY):
        val = (env.get(name) or "").strip()
        if val:
            return val
    return None


def window_source(environ=None) -> str:
    """窗口取值来自哪里：新名 / 旧名 / 默认值。给启动日志用。"""
    env = os.environ if environ is None else environ
    if (env.get(ENV_WINDOW) or "").strip():
        return ENV_WINDOW
    if (env.get(ENV_WINDOW_LEGACY) or "").strip():
        return f"{ENV_WINDOW_LEGACY}（旧名，建议改名）"
    return "代码默认值"


def effective_config(environ=None) -> Dict[str, object]:
    """启动时该打出来的全部关键检索参数，口径与运行期完全一致。

    「改了配置没反应」这类坑的根因永远是：实际生效值和代码里写的不是一回事，
    而进程启动时不告诉任何人。这个函数就是让进程自己把答案喊出来。
    """
    env = os.environ if environ is None else environ
    override = env_window(env)
    min_rel = (env.get("RAG_MIN_RELEVANT") or "").strip() or DEFAULT_MIN_RELEVANT
    try:
        min_rel = float(min_rel)
    except (TypeError, ValueError):
        min_rel = DEFAULT_MIN_RELEVANT
    return {
        "rerank_window": rerank_budget(10 ** 6, override),
        "window_source": window_source(env),
        "min_relevant": min_rel,
        "top_k": TOP_K,
        "keyword_boost": KEYWORD_BOOST,
    }



def rerank_budget(n_candidates: int, override=None) -> int:
    """实际送去重排的块数：候选池的**前 window 块**。

    2026-11-25 恢复截断。上一版是全量（`return n`），理由写的是"候选数由 k
    决定，窗口这个旋钮是空的"。那个判断在**正确性**上成立，但在**成本**上把
    问题推给了下游：全量精排意味着付 n 对的钱，而 n 由 k 决定、通常 14~29。

    为什么必须截
    ────────────
    rerank 是唯一决定 top-5 的一层，耗时严格正比于精排对数。法名作用域下两路
    各 k=15，实测候选 14~29（中位 18）。云端 2 核单对 0.35s，18 对就是 6.3s，
    在一道题 12~14s 的端到端里占掉一半。砍掉 6 对比在别处省 2 秒容易得多。

    为什么是 12
    ───────────
    实测（2026-11-25，71 道评测题）：31 道是「法名+条号」，由
    `_exact_article_lookup` 直取、根本不进 ensemble；真正走两路召回 + RRF 的
    39 道，**正确块最差位次是 7**（MX03「挂车的车船税怎么计算」、MX05「大气
    污染物环境保护税」都是第 7 位），窗口 8 以上零损失。

    留到 12 而不是 8：那 39 道是评测集，真实问句分布更散，留 5 个位次余量。
    硬下限是 8 —— 窗口 6 会掉上面那 2 道表格题，与 T019「禁魔石」排 6/7/8 被
    截掉是同一种失效。v3 语料（3,000 块）上还出现过正确块排第 12 的情况，
    所以换语料必须重测这个分布，不能照搬 12。

    override 现在可以调小
    ────────────────────
    上一版是 `max(n, want)`，语义"窗口只能调大"—— 那是为了防 .env 里一个
    过时的 `RAG_RERANK_CANDIDATES=10` 把窗口悄悄压窄。现在截断是设计意图本身，
    语义回到"override 就是窗口大小"，`.env` 已同步改成 12。

    为什么不再按索引规模分档
    ──────────────────────
    `candidate_window(index_size)` 的判据是索引块数，但候选数由 k 决定，
    与索引规模无关。那条"300 以上 16、1000 以上 24"的规则从上线起一次都没
    触发过（实测候选全部小于 24），只作历史保留。
    """
    n = max(0, int(n_candidates or 0))
    if n <= 0:
        return 0
    window = DEFAULT_RERANK_WINDOW
    if override is not None and not (
        isinstance(override, str) and not override.strip()
    ):
        try:
            want = int(override)
        except (TypeError, ValueError):
            want = 0
        if want > 0:
            window = want
    return min(n, window)


def select(
    contents: Sequence[str],
    scores,
    keywords: Sequence[str] = (),
    *,
    min_relevant: float = DEFAULT_MIN_RELEVANT,
    top_k: int = TOP_K,
    boost: float = KEYWORD_BOOST,
) -> Selection:
    """按 rerank 分选块，并判断这一轮检索是否"落空"。

    contents 与 scores 必须一一对应（scores 是这些块的 rerank 原始分）。
    `scores` 允许是标量：只有一个候选时 `compute_score` 返回 float 而不是列表，
    不归一化的话下游 zip 会直接抛错（这是踩过的坑之一）。
    """
    if isinstance(scores, (int, float)):
        scores = [float(scores)]
    scores = [float(s) for s in scores or []]

    if len(contents) != len(scores):
        raise ValueError(
            f"contents 与 scores 数量不一致：{len(contents)} vs {len(scores)}"
        )
    if not contents:
        return Selection(items=[], best_raw=0.0, relevant=False, n_candidates=0)

    ranked: List[Tuple[int, float, float]] = []
    for idx, (content, raw) in enumerate(zip(contents, scores)):
        # 加成只进"排序分"，raw 原样保留
        sort_score = raw + (boost if any(kw in content for kw in keywords) else 0.0)
        ranked.append((idx, sort_score, raw))

    # 纯按排序分降序；同分时按下标升序，保证结果稳定可复现
    ranked.sort(key=lambda x: (-x[1], x[0]))

    best_raw = max(scores)
    relevant = best_raw >= min_relevant
    return Selection(
        items=ranked[:top_k] if relevant else [],
        best_raw=best_raw,
        relevant=relevant,
        n_candidates=len(contents),
    )


def keyword_hit_count(
    contents: Sequence[str], indices: Sequence[int], keywords: Sequence[str]
) -> int:
    """选中的块里有几块命中了关键词——只用于日志，不参与决策。"""
    return sum(
        1 for i in indices
        if i < len(contents) and any(kw in contents[i] for kw in keywords)
    )


def describe(sel: Selection) -> Dict[str, object]:
    """给日志/埋点用的摘要（不含正文，避免日志满天飞）。"""
    return {
        "n_candidates": sel.n_candidates,
        "best_raw": round(sel.best_raw, 4),
        "relevant": sel.relevant,
        "picked": len(sel.items),
        "raw_scores": [round(r, 4) for r in sel.raw_scores],
    }
