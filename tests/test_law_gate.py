# -*- coding: utf-8 -*-
"""kb_meta / law_gate 的单元测试。

全部用**假文件清单**，不碰 chroma、不碰模型——这两个模块的职责就是
「字符串 → 结构化字段」，判错的代价是拒答或错答，必须能单独钉住。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kb_meta
import law_gate

FILES = [
    "专利法.md",
    "专利法实施细则.md",
    "中华人民共和国专利法_20201017_ff808081752b7d430175e4651cbd1547.pdf",
    "商标法.md",
    "商标法实施条例.md",
    "公司登记管理条例.md",
    "最高人民法院关于适用《公司法》若干问题的规定（二）.md",
    "最高人民法院关于适用《公司法》若干问题的规定（三）.md",
    "最高人民法院关于适用《公司法》若干问题的规定（四）.md",
    "药品管理法实施条例.md",
    "最高人民法院关于内地与香港特别行政区法院相互认可和执行婚姻家庭民事案件判决的安排.md",
    "劳动合同法.md",
    "chuancai.txt",
]


# ------------------------------------------------------------------ kb_meta
def test_base_name_strips_version_and_hash():
    assert kb_meta.base_name(
        "中华人民共和国专利法_20201017_ff808081752b7d430175e4651cbd1547.pdf"
    ) == "中华人民共和国专利法"
    assert kb_meta.base_name("专利法.md") == "专利法"


def test_version_date_only_when_present():
    assert kb_meta.version_date(
        "中华人民共和国专利法_20201017_ff808081752b7d430175e4651cbd1547.pdf") == "20201017"
    assert kb_meta.version_date("专利法.md") == ""


def test_doc_type_taxonomy():
    assert kb_meta.doc_type("专利法") == kb_meta.DOC_LAW
    assert kb_meta.doc_type("商标法实施条例") == kb_meta.DOC_DERIVED
    assert kb_meta.doc_type("公司登记管理条例") == kb_meta.DOC_ADMIN
    assert kb_meta.doc_type("最高人民法院关于适用《公司法》若干问题的规定") == kb_meta.DOC_JUDICIAL
    assert kb_meta.doc_type("chuancai") == kb_meta.DOC_OTHER


def test_derived_beats_judicial():
    """「实施细则」里有「细则」，不能因为同时也像解释就归到司法解释。"""
    assert kb_meta.doc_type("专利法实施细则") == kb_meta.DOC_DERIVED


def test_jurisdiction_mainland_issuer_wins():
    """最高人民法院发的涉港安排属于中国大陆法域，不能因为名字里有香港就标 HK。"""
    name = "最高人民法院关于内地与香港特别行政区法院相互认可和执行婚姻家庭民事案件判决的安排"
    assert kb_meta.jurisdiction(name) == "CN"


def test_parent_law_structural_without_corpus():
    """派生文件的母法是**结构性**剥出来的，不依赖库里有没有母法。"""
    assert kb_meta.parent_law("药品管理法实施条例", []) == "药品管理法"
    assert kb_meta.parent_law("专利法实施细则", []) == "专利法"


def test_parent_law_from_book_title():
    assert kb_meta.parent_law("最高人民法院关于适用《公司法》若干问题的规定（三）", []) == "公司法"


def test_parent_law_empty_for_mother_law():
    assert kb_meta.parent_law("专利法", ["专利法"], "专利法") == ""


def test_ordinal():
    assert kb_meta.derived_ordinal("…若干问题的规定（三）") == "三"
    assert kb_meta.derived_ordinal("…解释(5)") == "五"
    assert kb_meta.derived_ordinal("专利法") == ""


def test_build_rows_consistency():
    rows = kb_meta.build_rows(FILES)
    assert rows["专利法实施细则.md"]["parent_law"] == "专利法"
    assert rows["专利法.md"]["parent_law"] == ""
    assert rows["药品管理法实施条例.md"]["doc_type"] == kb_meta.DOC_DERIVED
    assert rows["药品管理法实施条例.md"]["parent_law"] == "药品管理法"


# ---------------------------------------------------------------- law_gate
def _idx():
    return law_gate.KbMetaIndex.from_source_files(FILES)


def test_outside_jurisdiction_blocked():
    idx = _idx()
    d = law_gate.decide("香港利得税的标准税率是多少？", "香港利得税的标准税率是多少？", idx)
    assert d.kind == law_gate.OUTSIDE
    assert d.blocks and d.jurisdiction == "中国香港"


def test_domestic_context_not_blocked():
    """「在美国上市」问的是境内披露义务，不能拦。"""
    idx = _idx()
    d = law_gate.decide("这家公司在美国上市，公告里的关联交易怎么披露？",
                        "这家公司在美国上市，公告里的关联交易怎么披露？", idx)
    assert d.kind != law_gate.OUTSIDE


def test_absent_law_blocked():
    idx = _idx()
    d = law_gate.decide("信托法规定受托人有哪些义务？", "信托法规定受托人有哪些义务？", idx)
    assert d.kind == law_gate.ABSENT
    assert "信托法" in d.names


def test_known_law_passes():
    idx = _idx()
    d = law_gate.decide("《专利法》第三十六条讲什么？", "《专利法》第三十六条讲什么？", idx)
    assert d.kind == law_gate.OK and not d.gaps


def test_derived_missing_when_only_mother():
    idx = _idx()
    q = "《专利法实施条例》对职务发明的奖励是怎么规定的？"
    note = law_gate.declare(q, q, idx)
    assert "知识库未收录" in note and "专利法" in note


def test_derived_present_no_note():
    idx = _idx()
    q = "《专利法实施细则》对职务发明的奖励是怎么规定的？"
    assert law_gate.declare(q, q, idx) == ""


def test_judicial_ordinal_gap():
    idx = _idx()
    q = "《公司法》司法解释（五）是怎么规定的？"
    note = law_gate.declare(q, q, idx)
    assert "（五）" in note or "五" in note
    assert "二" in note and "四" in note      # 库里有的那几份要列出来


def test_judicial_ordinal_present():
    idx = _idx()
    q = "《公司法》司法解释（三）是怎么规定的？"
    assert law_gate.declare(q, q, idx) == ""


def test_parent_missing_when_only_child():
    """库里只有《药品管理法实施条例》，没有《药品管理法》——必须声明。"""
    idx = _idx()
    q = "《药品管理法》对假药是怎么规定的？"
    d = law_gate.decide(q, q, idx)
    assert d.kind == law_gate.OK
    assert [g["name"] for g in d.gaps] == ["药品管理法"]
    assert "知识库未收录" in law_gate.declare(q, q, idx)


def test_no_index_means_no_block():
    """索引不可用时一律放行：绝不把整库问题拒成「未收录」。"""
    d = law_gate.decide("信托法规定受托人有哪些义务？", "", None)
    assert d.kind == law_gate.OK and not d.blocks
