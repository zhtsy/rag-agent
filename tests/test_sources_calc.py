"""`_sources_from_turn` 的来源补全规则。

背景：status 的判定是 `has_evidence = bool(sources)`，所以只要某类工具
的返回里没有【来源：】标签，一次正确的作答就会被判成 ungrounded
（有答案 + 无证据 = 幻觉风险）。历史上先后踩了两回，都在这里钉住：

1. list_laws —— 法规目录来自索引元数据，正文里没有【来源：】
2. calculate —— 纯算术题的依据就是计算器，更不会有【来源：】

第 2 条是 2026-11-26 补的。当时 TC01/TC02 工具选对了、答对了，status
却是 ungrounded，前端会显示「无据可依」。
"""

from __future__ import annotations

import pytest

# CI 只装 pytest（见 .github/workflows/ci.yml）：`from rag_agent import _sources_from_turn`
# 会把 torch / FlagEmbedding 一并拖进来，CI 装不起也不该装。缺重依赖时整文件跳过。
pytest.importorskip("torch", reason="CI 不装 torch/FlagEmbedding，本文件需 import rag_agent")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent import _sources_from_turn


def _tool(name: str, content: str) -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id=f"call_{name}")


def test_pure_calculation_counts_as_evidence():
    """纯算术题：只有 calculate，没有任何检索来源 → 补「计算器」。"""
    turn = [
        HumanMessage(content="100000的20%是多少？"),
        _tool("calculate", "20000"),
        AIMessage(content="20000"),
    ]
    assert _sources_from_turn(turn) == ["计算器"]


def test_calculator_not_added_when_law_source_exists():
    """先算金额再查法条：已有法条来源，不再挂计算器。"""
    turn = [
        HumanMessage(content="违法解除劳动合同的赔偿金是多少？"),
        _tool("calculate", "48000"),
        _tool("search_knowledge_base", "【来源：劳动合同法.md】\n第八十七条……"),
        AIMessage(content="48000 元"),
    ]
    assert _sources_from_turn(turn) == ["劳动合同法.md"]


def test_law_list_keeps_its_own_tag():
    """法规目录用固定标签，不能退化成「计算器」。"""
    turn = [_tool("list_laws", "知识库共收录 481 部法律法规：\n……")]
    assert _sources_from_turn(turn) == ["知识库法规目录"]


def test_no_tool_no_source():
    """没调工具就没有来源，别凭空补。"""
    turn = [HumanMessage(content="你好"), AIMessage(content="你好，请问想了解哪部法律？")]
    assert _sources_from_turn(turn) == []
