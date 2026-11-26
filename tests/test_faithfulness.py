# -*- coding: utf-8 -*-
"""忠实度判定的回归测试。

用例来源是**法律问答里真实出现过的幻觉形态**，不是编出来的边界：
  · 证据写「六个月」，答案写「三个月」——最典型的一类，旧链路完全看不见
  · 中文数字与阿拉伯数字混写（模型一会儿「六个月」一会儿「6个月」）
  · 条号被当成数值断言（「第十九条」里的「十九」不该被查）
"""

import pytest

import faithfulness as fa


# ============================================================
# 1. 中文数字
# ============================================================

class TestCnToNum:
    @pytest.mark.parametrize("s,expect", [
        ("六", 6), ("十", 10), ("十五", 15), ("三十", 30),
        ("一百二十", 120), ("五千", 5000), ("五万", 50000),
        ("3", 3), ("15.5", 15.5),
    ])
    def test_ok(self, s, expect):
        assert fa.cn_to_num(s) == pytest.approx(expect)

    def test_none_on_garbage(self):
        assert fa.cn_to_num("大概") is None
        assert fa.cn_to_num("") is None


# ============================================================
# 2. 数值抽取：归一化是核心
# ============================================================

class TestExtractNumbers:
    def test_cn_and_arabic_normalized_same(self):
        assert fa.extract_numbers("六个月") == fa.extract_numbers("6个月")

    def test_percent_cn_and_symbol(self):
        assert fa.extract_numbers("百分之十五") == [("pct", 15.0)]
        assert fa.extract_numbers("15%") == [("pct", 15.0)]

    def test_per_mille(self):
        # 千分之五 = 0.5%
        assert fa.extract_numbers("千分之五") == [("pct", 0.5)]

    def test_money_unit_scaling(self):
        assert fa.extract_numbers("三十万元") == [("money", 300000.0)]
        assert fa.extract_numbers("300000元") == [("money", 300000.0)]

    def test_article_numbers_not_assertions(self):
        # 条号/款号/项号不是事实断言，全都要剔掉
        assert fa.extract_numbers("第十九条第一款第（三）项") == []

    def test_half_year(self):
        assert fa.extract_numbers("半年") == [("month", 6.0)]

    def test_day_and_year(self):
        assert fa.extract_numbers("提前三十日") == [("day", 30.0)]
        assert fa.extract_numbers("满三年") == [("year", 3.0)]

    def test_empty(self):
        assert fa.extract_numbers("") == []
        assert fa.extract_numbers("没有数字的一段话") == []


# ============================================================
# 3. 比对：只报「证据里完全没有」的
# ============================================================

CTX = ["劳动合同期限三年以上和无固定期限的，试用期不得超过六个月。"
       "劳动者在试用期的工资不得低于本单位相同岗位最低档工资的百分之八十。"]


class TestUnsupportedNumbers:
    def test_fabricated_value_caught(self):
        """证据说六个月，答案说三个月 —— 这是必须抓到的。"""
        missing = fa.unsupported_numbers(
            "试用期最长不得超过三个月，工资不得低于同岗位的80%。", CTX)
        assert "month:3" in missing

    def test_correct_value_passes(self):
        assert fa.unsupported_numbers(
            "试用期最长不得超过六个月，工资不得低于同岗位工资的80%。", CTX) == []

    def test_cn_arabic_mix_passes(self):
        assert fa.unsupported_numbers(
            "试用期不得超过6个月，工资不低于百分之八十。", CTX) == []

    def test_dimension_mismatch_is_not_match(self):
        """证据六个月，答案写「6个工作日」——量纲不同，不能算命中。"""
        missing = fa.unsupported_numbers(
            "试用期不得超过6个工作日，工资不低于80%。", CTX)
        assert "day:6" in missing

    def test_single_assertion_skipped(self):
        """单个数字误报率太高（「一般情况下」），不判。"""
        assert fa.unsupported_numbers("一般情况下不得超过99年。", CTX) == []

    def test_no_numbers_in_context_skips(self):
        """证据里一个数字都没有时没有参照系，整段跳过。"""
        assert fa.unsupported_numbers(
            "税率为15%，期限为30日。", ["本条只作原则性规定。"]) == []

    def test_no_contexts(self):
        assert fa.unsupported_numbers("15%，30日", []) == []


# ============================================================
# 4. 模型判定的解析：三值 + 兜底
# ============================================================

class TestParseVerdict:
    def test_json(self):
        assert fa.parse_verdict('{"verdict": "supported"}') == fa.SUPPORTED
        assert fa.parse_verdict('{"verdict":"contradicted","reason":"x"}') == fa.CONTRADICTED
        assert fa.parse_verdict('{"verdict": "unsupported"}') == fa.UNSUPPORTED

    def test_with_code_fence(self):
        assert fa.parse_verdict('```json\n{"verdict": "contradicted"}\n```') == fa.CONTRADICTED

    def test_plain_word(self):
        assert fa.parse_verdict("supported") == fa.SUPPORTED
        assert fa.parse_verdict("contradicted") == fa.CONTRADICTED

    def test_chinese(self):
        assert fa.parse_verdict('{"verdict": "矛盾"}') == fa.CONTRADICTED
        assert fa.parse_verdict("结论：与条文矛盾") == fa.CONTRADICTED

    def test_garbage_is_none(self):
        assert fa.parse_verdict("") is None
        assert fa.parse_verdict("我无法判断") is None


class TestIsFaithful:
    def test_contradicted_fails(self):
        assert fa.is_faithful(fa.CONTRADICTED) is False

    def test_supported_and_unsupported_pass(self):
        # unsupported 只记录、不判死：证据只给原则、答案做归纳是正常的
        assert fa.is_faithful(fa.SUPPORTED) is True
        assert fa.is_faithful(fa.UNSUPPORTED) is True

    def test_unknown_passes(self):
        assert fa.is_faithful(None) is True
