# -*- coding: utf-8 -*-
"""assess_guard 的单元测试。

这一层全是纯判据，不碰模型、不碰 chroma，可以进 0.2 秒那档 CI。
样本取自真实会出现的形态：模型回 markdown 代码块、只回一个 true、
把结构化结果写坏一半、多轮抢答——不是编造的漂亮 JSON。
"""

import assess_guard as ag


class TestParseVerdict:
    def test_plain_json_true(self):
        assert ag.parse_verdict('{"sufficient": true}')["sufficient"] is True

    def test_plain_json_false(self):
        v = ag.parse_verdict('{"sufficient": false, "missing": "申报期限", "next_query": "增值税 申报期限"}')
        assert v["sufficient"] is False
        assert v["next_query"] == "增值税 申报期限"

    def test_fenced_json(self):
        raw = '```json\n{"sufficient": false, "missing": "税率"}\n```'
        v = ag.parse_verdict(raw)
        assert v["sufficient"] is False
        assert v["missing"] == "税率"

    def test_bare_true(self):
        assert ag.parse_verdict("true")["sufficient"] is True

    def test_bare_false(self):
        assert ag.parse_verdict("False")["sufficient"] is False

    def test_broken_json_but_value_readable(self):
        raw = '{"sufficient": false, "missing": "期限"'
        v = ag.parse_verdict(raw)
        assert v["sufficient"] is False

    def test_garbage_returns_none(self):
        assert ag.parse_verdict("我需要再查一下《增值税法》") is None

    def test_empty_returns_none(self):
        assert ag.parse_verdict("") is None
        assert ag.parse_verdict(None) is None


class TestDecideSkip:
    def test_second_round_always_skipped(self):
        skip, reason = ag.decide_skip(n_contexts=5, top_score=0.2, already_rounds=2)
        assert skip is True
        assert "补查过" in reason

    def test_no_evidence_skipped(self):
        skip, reason = ag.decide_skip(n_contexts=0, top_score=0.0, already_rounds=1)
        assert skip is True
        assert "证据" in reason

    def test_high_score_many_blocks_skipped(self):
        skip, _ = ag.decide_skip(n_contexts=5, top_score=0.93, already_rounds=1)
        assert skip is True

    def test_high_score_few_blocks_still_assessed(self):
        # 高分但只有 2 块：可能是单条长条文，也可能漏了另一问，必须让模型看
        skip, _ = ag.decide_skip(n_contexts=2, top_score=0.93, already_rounds=1)
        assert skip is False

    def test_low_score_assessed(self):
        skip, _ = ag.decide_skip(n_contexts=6, top_score=0.61, already_rounds=1)
        assert skip is False

    def test_below_relevance_threshold_skipped(self):
        # 实测：OOD 题（碳排放配额、增值税法）最高分连 0.15 都不到，补查必然还是空
        skip, reason = ag.decide_skip(n_contexts=5, top_score=0.0535, already_rounds=1)
        assert skip is True
        assert "门槛" in reason

    def test_none_score_is_not_blocked(self):
        # 条文引用图的块没有 rerank 分，不能当成 0 分误拦
        skip, _ = ag.decide_skip(n_contexts=5, top_score=None, already_rounds=1)
        assert skip is False

    def test_threshold_is_configurable(self):
        assert ag.decide_skip(4, 0.80, 1, skip_at=0.75)[0] is True
        assert ag.decide_skip(4, 0.80, 1, skip_at=0.95)[0] is False


class TestBuildQuery:
    def test_prefers_next_query(self):
        assert ag.build_query({"missing": "期限", "next_query": "增值税申报期限"}) == "增值税申报期限"

    def test_falls_back_to_missing(self):
        assert ag.build_query({"missing": "申报期限"}) == "申报期限"

    def test_empty(self):
        assert ag.build_query({}) == ""
        assert ag.build_query(None) == ""


class TestBrokenDecision:
    def test_explicit_no_tool_is_not_broken(self):
        assert ag.looks_like_broken_decision('{"need_tool": false}') is False

    def test_no_tool_with_prefix_is_not_broken(self):
        assert ag.looks_like_broken_decision('好的。{"need_tool": false}') is False

    def test_truncated_json_is_broken(self):
        raw = '{"name": "search_knowledge_base", "args": {"query": "增值税税率"'
        assert ag.looks_like_broken_decision(raw) is True

    def test_wrong_schema_is_broken(self):
        assert ag.looks_like_broken_decision('{"sufficient": true}') is True

    def test_empty_is_not_broken(self):
        assert ag.looks_like_broken_decision("") is False

    def test_long_answer_is_not_broken(self):
        # 多轮抢答：内容完整，重试只会再抢答一次
        assert ag.looks_like_broken_decision("根据《增值税法》第十条，税率是百分之十三。") is False

    def test_pure_punctuation_is_broken(self):
        assert ag.looks_like_broken_decision("...") is True


class TestRetryHint:
    def test_contains_bad_output_and_contract(self):
        hint = ag.retry_hint('{"name": "search_knowledge_base", "args"')
        assert "search_knowledge_base" in hint
        assert "need_tool" in hint
        assert "重新输出" in hint

    def test_truncates_long_output(self):
        hint = ag.retry_hint("x" * 500)
        assert len(hint) < 400


class TestPrompt:
    def test_prompt_declares_both_shapes(self):
        assert '{"sufficient": true}' in ag.SYSTEM_PROMPT_ASSESS
        assert "next_query" in ag.SYSTEM_PROMPT_ASSESS
        assert "不要任何其他文字" in ag.SYSTEM_PROMPT_ASSESS
