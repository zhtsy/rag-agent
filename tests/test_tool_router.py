# -*- coding: utf-8 -*-
"""tool_router 的判据测试。

这个模块决定「要不要绕过模型、直接调 list_laws」。误判的代价不对称：
把「劳动合同法有哪些规定」判成名单问题，用户要条文却得到一份书目，
而且接口上看不出异常（status=answered、有 sources）。所以负例比正例更重要。
"""

import pytest

import tool_router as tr


@pytest.mark.parametrize("q", [
    "你们知识库里收录了哪些关于增值税的法律法规？",
    "有没有关于外卖骑手的条例？",
    "库里有哪些劳动方面的法律",
    "知识库包含哪些法规",
    "你们收有哪些司法解释",
    "给我一份法规目录",
])
def test_list_questions_are_detected(q):
    assert tr.wants_law_list(q) is True


@pytest.mark.parametrize("q", [
    "劳动合同法有哪些规定？",              # 问某部法的内容，附"有哪些"
    "《劳动合同法》第十九条怎么规定的",     # 有条号
    "《劳动合同法》收录了哪些内容",         # 有书名号 → 问的是这部法
    "个人所得税的税率是多少",
    "收录了哪些内容？",                    # 没有法规词
    "试用期最长可以多久",
    "你好",
    "",
])
def test_content_questions_are_not_misrouted(q):
    assert tr.wants_law_list(q) is False


def test_long_text_is_not_routed():
    """超长输入（贴了一整段案情）不该被判成名单问题。"""
    q = "我朋友在公司干了三年，现在公司说要解除劳动合同，" * 6 + "你们收录了哪些法规？"
    assert tr.wants_law_list(q) is False


@pytest.mark.parametrize("q,expect", [
    ("你们知识库里收录了哪些关于增值税的法律法规？", "增值税"),
    ("有没有关于外卖骑手的条例？", "外卖骑手"),
    ("库里有哪些劳动方面的法律", "劳动"),
    ("给我一份法规目录", ""),
    ("", ""),
])
def test_topic_extraction(q, expect):
    """剥框架词是防假相似度的关键：残留"关于/法律/法规"会让一堆司法解释排到前面。"""
    assert tr.topic_of(q) == expect


def test_topic_drops_frame_words():
    """抽出来的词里不该再含任何疑问/框架词，否则子串匹配会全军覆没。"""
    t = tr.topic_of("你们知识库收录了哪些关于个人所得税的法律法规")
    assert t == "个人所得税"
    for word in ("哪些", "关于", "法律", "法规", "知识库"):
        assert word not in t

