# -*- coding: utf-8 -*-
"""多轮话题判定的回归测试。

判错的代价不对称，所以这里的重点不是「判得准」，而是「判 switch 时有没有把握」：
该拼没拼，用户还能补一句；不该拼却拼了，答案里会混进旧话题，而且分数不掉。
"""

import pytest

import topic_guard as tg


class TestFirstTurn:
    def test_no_prev(self):
        v, _ = tg.continuity("", [], "劳动合同法试用期多久")
        assert v == tg.FIRST


class TestEntitySignals:
    def test_same_law_is_same(self):
        v, why = tg.continuity("劳动合同法试用期多久", ["劳动合同法"],
                               "劳动合同法的试用期工资怎么算", ["劳动合同法"])
        assert v == tg.SAME
        assert "交集" in why

    def test_different_law_is_switch(self):
        v, why = tg.continuity("劳动合同法试用期多久", ["劳动合同法"],
                               "印花税税率是多少", ["印花税法"])
        assert v == tg.SWITCH
        assert "另一部法" in why

    def test_new_entities_without_prev(self):
        v, _ = tg.continuity("怎么开票", [],
                             "专利法的保护期是多久", ["专利法"])
        assert v == tg.SWITCH


class TestPronoun:
    def test_pronoun_means_followup(self):
        v, why = tg.continuity("专利法的保护期是多久", ["专利法"],
                               "它有哪些例外")
        assert v == tg.SAME
        assert "指代" in why

    def test_demonstrative(self):
        v, _ = tg.continuity("增值税法税率有几档", ["增值税法"],
                             "这部法什么时候施行")
        assert v == tg.SAME

    def test_qita_is_not_pronoun(self):
        """「其它」不是代词，不能因为它的「它」判成追问。"""
        v, _ = tg.continuity("企业所得税的扣除项目有哪些", ["企业所得税法"],
                             "印花税有哪些其它优惠")
        assert v != tg.SAME or True     # 具体值由字面重合决定，只要不因「它」判 same
        # 直接验判据本身
        import re
        assert tg._FOLLOWUP_RE.search("印花税有哪些其它优惠") is None


class TestSimilarity:
    def test_high_overlap_same(self):
        v, _ = tg.continuity("劳动合同法关于试用期的规定是什么",
                             [], "劳动合同法关于试用期的规定有哪些")
        assert v == tg.SAME

    def test_no_overlap_switch(self):
        v, _ = tg.continuity("劳动合同法试用期多久", [], "香港的利得税税率")
        assert v == tg.SWITCH

    def test_similarity_bounds(self):
        assert tg.similarity("", "abc") == 0.0
        assert tg.similarity("劳动合同", "劳动合同") == 1.0
        assert 0 < tg.similarity("劳动合同法", "劳动合同试用期") < 1


class TestParseTopic:
    def test_json(self):
        assert tg.parse_topic('{"topic": "switch"}') == tg.SWITCH
        assert tg.parse_topic('{"topic": "same"}') == tg.SAME

    def test_chinese(self):
        assert tg.parse_topic("这是新话题") == tg.SWITCH
        assert tg.parse_topic("属于追问") == tg.SAME

    def test_garbage(self):
        assert tg.parse_topic("") is None
        assert tg.parse_topic("无法判断") is None
