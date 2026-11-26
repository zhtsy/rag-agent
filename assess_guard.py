# -*- coding: utf-8 -*-
"""证据充分性评估 + 决策格式纠错的纯判据。

为什么单独一个模块
────────────────
`rag_agent` 一 import 就会加载 chroma + bge-reranker（约 1.2G、十几秒），
tests/conftest.py 明确写着「刻意不 import rag_agent」。所以和 decide_guard 一样，
把「怎么判」放在这里，「怎么调模型、怎么拼状态」留在 rag_agent。
本模块零第三方依赖、零 IO，可以进 0.2 秒那档 CI。

两件事：
1. `decide_skip` / `parse_verdict` / `build_query` —— assess 节点的判断逻辑
2. `looks_like_broken_decision` —— 决策输出要不要回填重试
"""

import json
import re
from typing import Optional, Sequence

import decide_guard as dg


# ----------------------------------------------------------------------
# 1. 证据充分性评估
# ----------------------------------------------------------------------
SYSTEM_PROMPT_ASSESS = """你在做「证据够不够」的最后检查。

用户的问题在下面，检索系统已经从本地法律知识库取回若干条文。你只做一件事：
判断这些条文是否足以回答问题；不够就指出缺什么，并给出一句新的检索词。

【sufficient=true 的情形】
· 问题的每个组成部分都有对应条文覆盖
· 证据明确写着「未在知识库中找到相关信息」（这是库外问题，不该再查）

【sufficient=false 的情形】
· 问题有两问或需要两条以上不同条文，而现有证据只覆盖其中一部分
· 现有条文只是出现了相同词汇，并不直接回答问题（比如问的是一部法、拿回来的是另一部近名法）
· 条文只给了原则，缺少用户问的那个具体数值、期限、比例或构成要件

输出严格 JSON，不要任何其他文字、不要 markdown 代码块：
{"sufficient": true}
或
{"sufficient": false, "missing": "缺哪一方面", "next_query": "一句自包含的检索句子"}

next_query 的硬要求：必须指向缺失的那一部分，不能重复已经检索过的内容；
不许出现「他/它/这个/上面」这类需要上下文才能理解的词。"""


def parse_verdict(raw: str) -> Optional[dict]:
    """把模型返回解析成 {"sufficient": bool, ...}。解析不出来返回 None。

    三种形态都要认，因为这是线上真实会遇到的：
      · 标准 JSON
      · ```json 包一层（模型习惯）
      · 只回了一个 true / false（7B 常见）
    """
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()

    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "sufficient" in obj:
                return obj
        except Exception:  # noqa: BLE001
            pass

    mm = re.search(r'"?sufficient"?\s*[:=]\s*(true|false)', text, re.I)
    if mm:
        return {"sufficient": mm.group(1).lower() == "true"}

    low = text.lower()
    if low in ("true", "false"):
        return {"sufficient": low == "true"}
    return None


def decide_skip(
    n_contexts: int,
    top_score,
    already_rounds: int,
    skip_at: float = 0.90,
    min_contexts: int = 4,
    min_relevant: float = 0.15,
) -> tuple:
    """要不要跳过评估。返回 (skip, reason)。

    `already_rounds` 是本轮**已经发起过几轮工具调用**（数带 tool_calls 的 AIMessage），
    不是 ToolMessage 条数——一次调用返回多条时后者会把「还没补查」误判成「已补查」。
    >= 2 说明已经补查过一次，无论够不够都放行：这是「最多补一次」的唯一实现点。

    `top_score` 允许为 None：条文引用图的块没有 rerank 分，那种情况不能按
    「分数太低」拦掉，否则会把唯一一类确定性证据挡在门外。

    为什么还要一条「低于相关性门槛就不补」：实测 3 次补查里有 2 次是 OOD 题
    （「碳排放配额交易」「增值税法」），第一次检索最高分连 0.15 都不到，
    补查必然还是空，白花一次评估 + 一次检索。低于门槛的题正确行为是拒答，
    不是再查一遍。
    """
    if already_rounds >= 2:
        return True, "本轮已补查过，直接放行"
    if n_contexts <= 0:
        return True, "没有任何证据，交给门槛与拒答逻辑"
    if top_score is not None and top_score < min_relevant:
        return True, f"最高分 {top_score:.4f} 低于相关性门槛 {min_relevant}，交给拒答"
    if top_score is not None and top_score >= skip_at and n_contexts >= min_contexts:
        return True, f"最高分 {top_score:.4f} ≥ {skip_at} 且 {n_contexts} 块，跳过评估"
    return False, ""


def build_query(verdict: dict) -> str:
    """从评估结论里取下一句检索词。优先 next_query，退而用 missing 原文。"""
    if not isinstance(verdict, dict):
        return ""
    return str(verdict.get("next_query") or verdict.get("missing") or "").strip()


# ----------------------------------------------------------------------
# 2. 决策输出要不要回填重试
# ----------------------------------------------------------------------
def looks_like_broken_decision(raw: str) -> bool:
    """「想说结构化结果但说坏了」才值得回填重试。

    不能对所有空 tool_calls 都重试，理由：
      · 明确 {"need_tool": false} → 正常履约，重试等于推翻它的判断
      · 多轮里模型直接答了问题（抢答）→ 内容完整，重试只会再抢答一次
      · 真正的沉默（空内容）→ 重试大概率还是空，白花一个来回
    """
    t = (raw or "").strip()
    if not t:
        return False
    if dg.explicit_no_tool(t):
        return False
    if t.startswith("{") or "need_tool" in t or "tool_call" in t.lower():
        return True
    return len(t) <= 12 and not dg.has_substance(t)


def retry_hint(bad_output: str) -> str:
    """回填给模型的重试提示。把坏输出贴回去，比只说「格式不对」有效。"""
    return (
        "你上一次的输出不符合约定，原文是：\n"
        f"{(bad_output or '').strip()[:200]}\n\n"
        "只有两种合法输出：一次 search_knowledge_base 调用，"
        '或者 {"need_tool": false} 这七个字。\n'
        "不要解释、不要回答用户的问题、不要输出任何多余文字。重新输出。"
    )
