# -*- coding: utf-8 -*-
"""「《某法》第 N 条」引用型问句的解析与精确定位。

事故：换真实法律语料后，「《专利法》第三十六条是怎么规定的？」在 4,703 块里
一个专利法的块都进不了 top-5（top1=0.4599，选出来的是民法典物权编）。
52 部法律的条文措辞高度同构，重排只能按"像不像法条"打分。这类查询本质是
精确匹配：法名 → 文件，条号 → 段落。
"""
import pytest

# CI 只装 pytest，rag_agent 依赖 langchain，缺依赖时按项目惯例跳过。
pytest.importorskip("langchain")

import rag_agent as R  # noqa: E402


@pytest.mark.parametrize("q,law,num", [
    ("《专利法》第三十六条是怎么规定的？", "专利法", "三十六"),
    ("劳动合同法第23条说了什么", "劳动合同法", "23"),
    ("民法典第577条", "民法典", "577"),
    ("《中华人民共和国民法典》第五百七十七条", "中华人民共和国民法典", "五百七十七"),
])
def test_regex_extracts_law_and_article(q, law, num):
    m = R._ARTICLE_REF_RE.search(q)
    assert m, f"没匹配上：{q}"
    assert m.group(1) == law
    assert m.group(2) == num


@pytest.mark.parametrize("q", [
    "《专利法》是怎么规定的？",       # 没有条号
    "竞业限制最长几年？",             # 没有法名
    "哪部法律规定，发明专利的申请人请求实质审查的时候？",
])
def test_regex_ignores_non_citation_queries(q):
    assert R._ARTICLE_REF_RE.search(q) is None


def test_int2cn_roundtrip_for_article_numbers():
    assert R._int2cn(5) == "五"
    assert R._int2cn(36) == "三十六"
    assert R._int2cn(577) == "五百七十七"
    assert R._int2cn(1260) == "一千二百六十"


# ========== 长条切成多块时必须全部回给模型 ==========
#
# 事故（2026-12-01 复查时发现）：原来的实现硬编码 `return docs[:2]`。
# 普通条文只有 1 块，取两块够用；但**长条会被切成多块**，且每块仍带同一个
# article —— 实测《无人驾驶航空器飞行管理暂行条例》第六十二条 8 块、
# 《最高人民法院关于限制被执行人高消费…》第一条 9 块，全库 3,832 组同法同条
# 多块。取两块 = 只答了这条的一小部分；而 Chroma 的返回顺序不保证，
# 实际拿到的是"随机的两块"，连"开头两块"都不是。

class _FakeStore:
    """只回一份固定的块列表，忽略 where —— 用来模拟"该条在库里有 N 块"。"""

    def __init__(self, docs):
        self._docs = docs

    def get(self, where=None, include=None):
        return {"documents": self._docs, "metadatas": [{} for _ in self._docs]}


_LAW_FILE = "无人驾驶航空器飞行管理暂行条例.md"
_LONG_Q = "《无人驾驶航空器飞行管理暂行条例》第六十二条是怎么规定的"


def test_long_article_returns_all_chunks(monkeypatch):
    bodies = [f"第六十二条（{i}）某定义……" for i in range(5)]
    monkeypatch.setattr(R, "_all_source_files", lambda: [_LAW_FILE])
    monkeypatch.setattr(R, "vectorstore", _FakeStore(bodies))

    got = R._exact_article_lookup(_LONG_Q)

    assert len(got) == 5, "长条 5 块必须全回，不能只回前 2 块"
    assert [d.page_content for d in got] == bodies, "顺序不能被改动（改排序会改变答案措辞）"


def test_long_article_respects_upper_bound(monkeypatch):
    """超过上限要截断：9 块 × 220 字再加历史，会挤掉 7B 的 4096 窗口。"""
    n = R._EXACT_ARTICLE_MAX_CHUNKS + 4
    bodies = [f"第六十二条（{i}）某定义……" for i in range(n)]
    monkeypatch.setattr(R, "_all_source_files", lambda: [_LAW_FILE])
    monkeypatch.setattr(R, "vectorstore", _FakeStore(bodies))

    got = R._exact_article_lookup(_LONG_Q)

    assert len(got) == R._EXACT_ARTICLE_MAX_CHUNKS


def test_single_chunk_article_unchanged(monkeypatch):
    """绝大多数条只有一块，行为必须与改动前完全一致。"""
    bodies = ["第六十二条　本条例下列用语的含义：（一）空中交通管理机构……"]
    monkeypatch.setattr(R, "_all_source_files", lambda: [_LAW_FILE])
    monkeypatch.setattr(R, "vectorstore", _FakeStore(bodies))

    got = R._exact_article_lookup(_LONG_Q)

    assert len(got) == 1
    assert got[0].page_content == bodies[0]
