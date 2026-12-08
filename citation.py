# -*- coding: utf-8 -*-
"""citation.py —— 引注与证据抽取：把「索引元数据」和「本轮工具返回」还原成
可展示的来源名、可核验的原文块、以及 reranker 打分。

为什么单独一个文件
──────────────────
这段代码原来是 rag_agent.py 里连续的一整段（第 2846 行往后）。它是 status 判定的
上游：`has_evidence = bool(sources)` —— sources 抽不出来，一次正确答案就会被判成
ungrounded（无证据硬答），前端直接显示「无据可依」。历史上先后踩了三回：

1. 多格式索引只写 `source_file` / `source_path`，读取端只认 `source`
   → 46 道题的 sources 全是「未知来源」，召回率掉到 0.202（看着像检索坏了）。
2. `list_laws` 的返回里没有【来源：】，一次正确的目录查询被判 ungrounded。
3. 纯算术题只调 `calculate`，同样没有【来源：】，TC01/TC02 工具选对、答案也对，
   status 却是 ungrounded。

这三条都在 tests/test_source_label.py 和 tests/test_sources_calc.py 里钉住了。但
这两个文件原来都必须 import rag_agent 才能测，而 rag_agent 顶层就是
torch / FlagEmbedding / chromadb，CI 装不起 —— 于是被 importorskip 整文件跳过，
**守着线上 status 的判据，CI 里从来没真跑过。** 搬到本模块后只依赖
`os` / `re` / `langchain_core`，三个都是 CI 现有依赖，可以真跑。

与 evidence.py 的分工
────────────────────
两个文件名很像，职责不重叠，改之前先看清：
  · evidence.py  —— 解析**检索工具的输出字符串**，给 MCP / HTTP / 评测用（format_evidence）
  · citation.py  —— 从**一轮对话的 ToolMessage** 与**索引元数据**里抽来源，供 SSE 下发
本模块不解析工具输出的完整结构，只取【来源：】标签；也不判断「是不是没命中」，
只按 NO_EVIDENCE_MARKERS 把这些回执排除掉。

本模块不做检索、不碰置信度。confidence.py 负责「有证据之后怎么判分与拒答」，
两者不要互相 import。
"""

import os
import re
from typing import Any, Dict, List, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

# 检索结果里的来源标记：search_knowledge_base 用 "【来源：xxx】\n正文" 拼接
SOURCE_TAG_RE = re.compile(r"【来源：([^】]+)】")
# 检索结果里的置信度标记：search_knowledge_base 用 "【置信度：0.xxxx】" 嵌入 reranker 分数
SCORE_TAG_RE = re.compile(r"【置信度：([0-9.]+)】")


# 来源路径前缀，长的必须排在短的之前
SOURCE_PREFIXES = ("./knowledge_base/", "knowledge_base/", "./")

# PDF 语料的文件名带日期和对象 id（`..._20201017_ff808081752b7d43.pdf`），
# 展示前要洗掉。md 语料没有这个尾巴，所以只匹配「日期 + ≥4 位十六进制」。
PDF_SOURCE_RE = re.compile(r"^(?P<stem>.+?)_\d{8}_[0-9a-f]{4,}(?P<ext>\.pdf)$", re.IGNORECASE)

# 检索"没找到 / 出错"的回执文案。它们没有【来源：】标记，也不是证据，
# 不能当 context 下发（否则拒答题也会有一堆"上下文"，事实核查会被喂假证据）。
NO_EVIDENCE_MARKERS = (
    "未在知识库中找到",
    "图谱中未找到",
    "图谱检索出错",
    "检索工具执行失败",
    "检索问题为空",
    # 点名法库里没有时的回执。它也是"没有证据"，不是一块证据——
    # 漏了这条的后果实测过：assess 把它当成 1 块证据，于是判定"不够"再补查一次，
    # 而补查必然还是空（missing_laws 在检索前就判死了），白花一个来回。
    "知识库中没有收录",
)


def norm_source_name(name: str) -> str:
    """统一来源写法。

    同一个文件在两条检索路径里写法不一致：
        · 向量库 metadata["source"]  → "./knowledge_base/test8.txt"
        · 图谱节点 source（fix_source）→ "test8.txt"
    不归一的话，同一条来源会以两种形式同时出现在 sources 里，
    前端看起来像两个不同文件，评测比对 expected_source 也会误判。

    另外把 PDF 文件名洗成人类可读的样子：索引里的 `source_file` 是原始文件名
    `中华人民共和国专利法_20201017_ff808081752b7d43.pdf`，那串日期和对象 id
    对用户没有任何意义，直接展示会让来源栏变成一行乱码。
    """
    name = (name or "").strip()
    for pref in SOURCE_PREFIXES:
        if name.startswith(pref):
            name = name[len(pref):]
            break
    m = PDF_SOURCE_RE.match(name)
    if m:
        stem = m.group("stem").replace("中华人民共和国", "").strip() or m.group("stem")
        return f"{stem}{m.group('ext')}"
    return name


def doc_source(meta: Dict[str, Any]) -> str:
    """从索引元数据里取出**可展示的来源名**。

    为什么不能只读 metadata["source"]：
        只有最早的 145 块索引（手工灌入）写了 `source`；走 ingest 管线建的
        多格式索引（chroma_db_v2 / v3 / law）写的是 `source_file` + `source_path`。
        只读 `source` 的话，整条多格式链路都会把来源标成「未知来源」——
        前端看不出来源，评测比对 expected_source 也永远不命中，
        表现出来就是"召回率 0.20"这种假故障。
    """
    for key in ("source_file", "source", "source_path"):
        val = meta.get(key)
        if val and str(val).strip():
            # source_path 是绝对路径，展示与比对都要 basename
            return norm_source_name(os.path.basename(str(val).strip())
                                    if key == "source_path" else str(val).strip())
    return "未知来源"


def sources_from_turn(turn_messages: Sequence[BaseMessage]) -> List[str]:
    """
    阶段2 不再输出 JSON，"sources" 字段没了 —— 但前端还要展示来源。
    这里直接从本轮检索结果的【来源：xxx】里抽，比让模型自己编更准。
    """
    out: List[str] = []
    used_calc = False
    for msg in turn_messages:
        if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
            continue
        tool_name = getattr(msg, "name", "")
        # list_laws 给的是法规目录，正文里本来就没有【来源：】——它不是检索结果。
        # 不补这一条，一次正确的目录查询会被判成 ungrounded（sources 空 + 有答案
        # = "无证据硬答"），而实际上每个字都来自索引元数据。
        if tool_name == "list_laws" and "知识库法规目录" not in out:
            out.append("知识库法规目录")
        elif tool_name == "calculate":
            used_calc = True
        for raw in SOURCE_TAG_RE.findall(msg.content):
            name = norm_source_name(raw)
            if name and name not in out:
                out.append(name)

    # 纯算术题：答案的唯一依据就是计算器本身，返回里当然没有【来源：】。
    # 不补这一条会被判成 ungrounded（有答案 + sources 空 = 无证据硬答），
    # 但它不是编的，是算的。只在**没有任何检索来源**时才补——「先算金额再查法条」
    # 那种题已经有法条来源了，多挂一个计算器只会让来源列表变吵。
    if not out and used_calc:
        out.append("计算器")
    return out


def contexts_from_turn(turn_messages: Sequence[BaseMessage]) -> List[str]:
    """从本轮 ToolMessage 里抽出【检索到的原始文档块】列表（数据飞轮的证据来源）。

    注意：这是"原文"，不是模型总结过的 sources 文件名。
    有了它，离线归因才能做事实比对（判断回答是忠于上下文，还是无中生有）。

    拼接约定（与 search_knowledge_base 的返回保持一致）：
        search_knowledge_base 把 top_k 个块拼成 "【来源：xxx】\\n正文"，块间用 "\\n\\n---\\n\\n" 分隔，
        所以这里按同一个分隔符切回去，切出来的每一块就是一条独立 context。
        其它工具（图谱检索 / 报错字符串）没有这个分隔符，整体当作一条。

    只吃本轮的 ToolMessage —— 否则上一轮的检索结果会污染本轮的证据链。
    """
    contexts: List[str] = []
    for msg in turn_messages:
        if not isinstance(msg, ToolMessage) or not msg.content:
            continue

        content = msg.content if isinstance(msg.content, str) else str(msg.content)

        if "【来源：" in content:
            chunks = content.split("\n\n---\n\n")
            contexts.extend([c.strip() for c in chunks if c.strip()])
        elif content.strip().startswith(NO_EVIDENCE_MARKERS):
            # "未在知识库中找到相关信息。" / "图谱中未找到相关信息。" 这类回执不是证据
            continue
        else:
            contexts.append(content.strip())

    return contexts


def scores_from_turn(turn_messages: Sequence[BaseMessage]) -> List[float]:
    """从本轮 ToolMessage 里提取 reranker 打分（降序）。"""
    scores: List[float] = []
    for msg in turn_messages:
        if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
            continue
        for s in SCORE_TAG_RE.findall(msg.content):
            try:
                val = float(s)
                if 0.0 <= val <= 1.0:
                    scores.append(val)
            except (TypeError, ValueError):
                pass
    return sorted(scores, reverse=True)
