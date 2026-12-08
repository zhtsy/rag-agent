# -*- coding: utf-8 -*-
"""query_signals.py —— 问句形态判定与改写策略的唯一入口。

为什么单独一个文件
──────────────────
这四条判据（有没有代词、是不是省略式追问、问句是否自包含、改写走哪个模式）
原来埋在 rag_agent.py 里。要在 CI 里测它们，就得先 import rag_agent —— 而它顶层
就 import torch / FlagEmbedding / chromadb，CI 装不起也不该装。结果是
tests/test_self_contained.py 只能挂一个 importorskip 整文件跳过：
**最需要回归守卫的那条判据，长期没有自动化测试看着。**

搬到这里之后本模块只依赖 re 和 os，`pytest tests/test_self_contained.py` 在一个
没有 torch、没有 chroma、没有 langchain 的干净环境里也能跑完。

判据为什么必须钉死
──────────────────
改写只在「问句自己说不清对象」时才有信息量：代词（它/这个）、省略式追问（那呢）、
极短问句。其余情况下模型改写只是把「是怎么规定的」换个说法，而**换法每次不同**，
检索到的块就跟着每次不同。实测（2026-11-25，同一题连打两次）：
  改写 A「商标法 集体商标 是指什么」 / 改写 B「商标法 集体商标 定义」
  → top-k 里第 3、4 块直接换了两条条文（0.9918→0.9941），答案跟着变。
加上模型侧本身不保证逐字复现（DeepSeek 实测 2/3），这就是"同一题 1 过 2 挂"的
第二个来源，且它比 seed 更隐蔽：seed 只影响生成，改写影响的是**证据**。
所以自包含问句直接用原话检索 —— 既确定，也省掉一次无谓的语义漂移。

判据本身的两个方向都会出事：太宽 → 追问被当成自包含，代词再也消解不掉；
太窄 → 该跳的没跳，抖动照旧。改这个文件的值之前先看 tests/test_self_contained.py。
"""

import os
import re
from typing import List

# 指代词表：用于判断"这一轮是不是在追问上一轮的实体"
# 注意：不收 "该"/"其"——它们会命中"应该""其他""其实"等常用词，造成无辜强制检索
PRONOUNS = ("这位", "那位", "这只", "这个", "那个", "他", "她", "它")

# (?<!其) 是为了避开"其他""其它"里的那个代词字。
# 「其它」一度漏了负向断言：法律文本里"其它情形""其它组织"极常见，
# 命中之后会把上一轮的实体硬塞进一个本来通顺的问句，query 直接被改写坏。
PRONOUN_RE = re.compile(r'这位|那位|这只|这个|那个|(?<!其)他|她|(?<!其)它')

# 省略式追问的开头：这些词打头说明主语被省了（"那专利呢""还有别的注意事项吗"）。
ELIDE_START_RE = re.compile(r"^(那|那么|还有|再|另外|同样|它|他|她|该|此|这)")

# 少于这个字数基本不可能是自包含问句（"税率多少""怎么算"），一律交给改写。
_MIN_SELF_CONTAINED_CHARS = 8


def has_pronoun(text: str) -> bool:
    """用正则判断对话里面是否有指代词，从而判断是否是追问上句话的实体"""
    return bool(text) and bool(PRONOUN_RE.search(text))


def rewrite_pronoun(text: str, entities: List[str]) -> str:
    """
    确定性代词消解：把"他/它/这个"替换成上一轮记忆里的实体。
    不依赖大模型，7B 再偷懒也绕不过去。
    """
    if not text or not entities:
        return text
    return PRONOUN_RE.sub(entities[0], text, count=1)


def is_self_contained(text: str) -> bool:
    """问句自己说清了对象，不依赖历史消解指代。"""
    t = (text or "").strip()
    if len(t) < _MIN_SELF_CONTAINED_CHARS or has_pronoun(t):
        return False
    return not ELIDE_START_RE.match(t)


def rewrite_mode() -> str:
    """RAG_QUERY_REWRITE: auto（默认，自包含问句用原话）/ llm（一律用模型改写）/ raw（一律原话）"""
    return (os.getenv("RAG_QUERY_REWRITE") or "auto").strip().lower()
