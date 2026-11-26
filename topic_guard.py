# -*- coding: utf-8 -*-
"""topic_guard.py —— 多轮里「这一轮是新话题，还是上一轮的追问」的判定。

为什么需要它
──────────
现在的多轮处理有两个动作都是**无条件**做的，而它们只在「追问」时才对：

  1. 生成阶段永远拼会话摘要（`_summary_block`）；
  2. 决策阶段只要本轮有代词，就拿上一轮实体替换（`_rewrite_pronoun`）。

于是出现两种串台，而且都很难从外部看出来：

  · **旧话题污染新答案**：先问「劳动合同法试用期」，再问「印花税税率」，
    摘要里的「试用期」仍在 prompt 里。答案看上去正常，只是偶尔多一句
    「与前述试用期规定不同…」——这是旧话题被当成背景带了进来。
  · **代词错指**：先问劳动合同法，再问「专利法的保护期，它有多长」。
    「它」在语法上属于「专利法」（就近），但实体记忆里还是劳动合同法，
    一旦改写生效，query 就整体跑偏了。

判据分三层，先确定性后概率
────────────────────────
  ① 强信号（不调模型，零成本）
     · 本轮点了法名，与上一轮实体**无交集** → switch
     · 本轮点了法名，与上一轮**有交集** → same
     · 本轮无新法名、但有「它 / 该法 / 上述」 → same
  ② 字面重合：2-gram Jaccard
     · ≥ 0.35 → same；≤ 0.10 → switch；中间 → unclear
  ③ unclear 才问模型（`RAG_TOPIC_JUDGE=llm`，默认关闭）

为什么默认不调模型：这套判据只在**多轮**里生效，而评测集里几乎没有多轮题
（71 题全是单轮），调模型的收益无法用现有指标衡量；每题多一次往返的代价
却是确定的。规则能覆盖的（点了法名 / 带代词）就不该花钱。

调用方拿 verdict 做什么
──────────────────────
  · switch → 不拼摘要、不沿用上一轮实体做代词消解
  · same   → 正常拼摘要、正常做代词消解
  · unclear → 按 same 处理（保守：宁可多给背景，也别让追问失去上下文）
"""

import re
from typing import Collection, Optional, Sequence, Tuple

SAME = "same"
SWITCH = "switch"
UNCLEAR = "unclear"
FIRST = "first"          # 没有上一轮，无从比较

# 指的是「前面说的那件事」的表达。刻意不含「本法」：
# 「本法」在法条语境里指当前引用的那部法，不一定等于上一轮问的那部。
_FOLLOWUP_RE = re.compile(
    r"这部法|该法|上述|前述|前面提到|刚刚提到|(?<!其)它|(?<!其)他|她"
)

_JACCARD_SAME = 0.35
_JACCARD_SWITCH = 0.10


def _bigrams(text: str) -> set:
    t = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", str(text or ""))
    if len(t) < 2:
        return set()
    return {t[i:i + 2] for i in range(len(t) - 1)}


def similarity(a: str, b: str) -> float:
    """2-gram Jaccard。用 2-gram 而不是分词，是为了不引第三方词典依赖。"""
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def continuity(prev_question: str,
               prev_entities: Optional[Collection[str]],
               current_question: str,
               current_entities: Optional[Collection[str]] = None
               ) -> Tuple[str, str]:
    """判定本轮与上一轮的关系。返回 (verdict, reason)。

    entities 由调用方传入（用 law_scope / law_graph 抽到的法名），
    这个模块不自己去抽——它必须保持零依赖，才能进快 CI。
    """
    if not str(prev_question or "").strip():
        return FIRST, "没有上一轮"

    prev_set = {str(e).strip() for e in (prev_entities or []) if str(e).strip()}
    cur_set = {str(e).strip() for e in (current_entities or []) if str(e).strip()}

    # ① 法名是最硬的信号：点了另一部法就是换了话题
    if cur_set and prev_set:
        if cur_set & prev_set:
            return SAME, f"本轮法名与上轮有交集 {sorted(cur_set & prev_set)}"
        return SWITCH, f"本轮换成了另一部法 {sorted(cur_set)}（上轮 {sorted(prev_set)}）"
    if cur_set and not prev_set:
        # 上轮没记到法名（可能是操作类问题），本轮点了法 → 按新话题处理
        return SWITCH, f"上轮无语料实体，本轮点了 {sorted(cur_set)}"

    # ② 指代表达：没有新法名，又说「它/该法」→ 只能是追问
    if _FOLLOWUP_RE.search(str(current_question or "")):
        return SAME, "本轮含指代表达，判定为追问"

    # ③ 字面重合
    sim = similarity(prev_question, current_question)
    if sim >= _JACCARD_SAME:
        return SAME, f"字面重合 {sim:.2f} ≥ {_JACCARD_SAME}"
    if sim <= _JACCARD_SWITCH:
        return SWITCH, f"字面重合 {sim:.2f} ≤ {_JACCARD_SWITCH}"
    return UNCLEAR, f"字面重合 {sim:.2f} 落在模糊区"


# ============================================================
# 可选：让模型判（只在 unclear 且开关打开时调用）
# ============================================================
TOPIC_PROMPT = """判断下面「这一轮的问题」和「上一轮的问题」是不是同一个话题。

· same   —— 是追问：在上一轮的基础上补充条件、问细节、问例外、指代上一轮的某个东西
· switch —— 换了话题：问的是另一部法、另一件事，即使都属法律领域

只输出一行 JSON：{"topic": "same"} 或 {"topic": "switch"}

上一轮：{prev}
这一轮：{cur}"""


def parse_topic(raw: str) -> Optional[str]:
    text = str(raw or "").strip().lower()
    if not text:
        return None
    if "switch" in text or "换" in text or "新话题" in text:
        return SWITCH
    if "same" in text or "追问" in text or "同一" in text:
        return SAME
    return None
