# -*- coding: utf-8 -*-
"""eval_tools.py —— 工具选择评测（过程评测的第一块）。

为什么不复用 eval_system.py
────────────────────────────
那个判的是**终态答案**里的 must_contain 子串。它能说"答对了"，但说不出
"是怎么答对的"。多工具上线后这两件事会分叉：
  · 问「收录了哪些增值税法规」，模型用 search 也凑出一段看着像答案的话
  · 问赔偿金，模型心算出一个数，答案对、但没有计算工具调用，也就无法核对
答案对了，工具选错了。这类错误会随工具数量放大，而且从外部完全看不出来。

判据（三件事分开算，不揉成一个分）
────────────────────────────────
    tool_hit     expected 里任一工具被调用（选对了）
    no_forbidden forbidden 里的工具一次都没被调（没选错）
    step_ok      调用次数 ≤ max_steps（没有反复试错）
三条全过才算这条通过。只用"最终调了哪个"一个指标，会把"先乱试三个再试对"
也算成功，而那正是最该被发现的失败模式。

用法
────
    python eval_tools.py --base http://127.0.0.1:8020
    python eval_tools.py --limit 4 --out reports/tools.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests


def _api_key() -> str:
    env = (os.environ.get("RAG_API_KEY") or "").strip()
    if env:
        return env
    for p in ("/home/zh/py_code/.rag_api_key", "/app/.rag_api_key", "/root/rag_deploy/.rag_api_key"):
        try:
            return Path(p).read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return ""


def ask(base: str, question: str, session_id: str, timeout: int = 240) -> dict:
    """发一次请求，返回终帧里的 signals + 答案。

    只认终帧：过程信号（tools）跟答案不在同一个 data 块里，
    中途的 token 块没有它。
    """
    resp = requests.post(
        f"{base.rstrip('/')}/chat/stream",
        json={"message": question, "session_id": session_id},
        headers={"X-API-Key": _api_key()},
        stream=True,
        timeout=timeout,
    )
    resp.raise_for_status()
    answer, final = "", None
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload.strip() == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("text"), str):
            answer += obj["text"]
        if "signals" in obj or "status" in obj:
            final = obj
    return {"answer": answer, "final": final or {}}


def judge(case: dict, tools: list[str]) -> dict:
    expected = case.get("expected") or []
    alt = case.get("alt") or []
    forbidden = case.get("forbidden") or []
    max_steps = case.get("max_steps", 3)

    if not expected:
        # 「不该调工具」的题：任何工具调用都算错
        hit = not tools
        return {"tool_hit": hit, "no_forbidden": not tools, "step_ok": not tools, "passed": hit}

    hit = any(t in tools for t in expected + alt)
    clean = not (set(tools) & set(forbidden))
    step_ok = len(tools) <= max_steps
    return {"tool_hit": hit, "no_forbidden": clean, "step_ok": step_ok,
            "passed": hit and clean and step_ok}


def first_tool(tools: list[str], expected: list[str]) -> str:
    """混淆矩阵用的"首选工具"：优先取命中期望着，否则取第一次调用。"""
    for t in tools:
        if t in expected:
            return t
    return tools[0] if tools else "(none)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8020")
    ap.add_argument("--cases", default="test_cases_tools.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--session-tag", default="")
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]
    tag = args.session_tag.strip() or time.strftime("%m%d%H%M%S")

    results = []
    for i, case in enumerate(cases, 1):
        cid = case["id"]
        # 每条题一个独立会话：串了历史，工具选择会被上一轮的话题带偏，
        # 测出来的就不是"看这句话选工具"的能力了。
        sid = f"eval-tools-{tag}-{cid}"
        t0 = time.time()
        try:
            out = ask(args.base, case["question"], sid)
            signals = (out["final"] or {}).get("signals") or {}
            tools = signals.get("tools") or []
            verdict = judge(case, tools)
            row = {
                "id": cid, "cat": case.get("cat", ""), "question": case["question"],
                "expected": case.get("expected") or [], "tools": tools,
                "status": (out["final"] or {}).get("status"),
                "answer": out["answer"][:160],
                "elapsed_s": round(time.time() - t0, 1),
                **verdict,
            }
        except Exception as e:  # noqa: BLE001
            row = {"id": cid, "cat": case.get("cat", ""), "question": case["question"],
                   "expected": case.get("expected") or [], "tools": [],
                   "passed": False, "error": f"{type(e).__name__}: {e}",
                   "elapsed_s": round(time.time() - t0, 1)}
        results.append(row)
        flag = "PASS" if row.get("passed") else "FAIL"
        print(f"[{i}/{len(cases)}] {cid} {flag} expected={row['expected']} got={row['tools']} ({row['elapsed_s']}s)")
        if args.sleep:
            time.sleep(args.sleep)

    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    print()
    print(f"总条数 {total}，通过 {passed}，准确率 {passed / total:.4f}" if total else "无用例")

    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r.get("cat") or "unknown"][1] += 1
        if r.get("passed"):
            by_cat[r.get("cat") or "unknown"][0] += 1
    print("\n按题型：")
    for cat, (ok, n) in sorted(by_cat.items()):
        print(f"  {cat:8s} {ok}/{n}  {ok / n:.2f}")

    matrix = defaultdict(Counter)
    for r in results:
        expected = r.get("expected") or ["(none)"]
        matrix[(r.get("cat") or "unknown")][first_tool(r.get("tools") or [], r.get("expected") or [])] += 1
    print("\n混淆矩阵（题型 × 实际首选工具）：")
    for cat, counter in sorted(matrix.items()):
        print(f"  {cat:8s} " + ", ".join(f"{k}:{v}" for k, v in counter.most_common()))

    report = {"total": total, "passed": passed,
              "accuracy": round(passed / total, 4) if total else 0.0,
              "by_cat": {k: {"passed": v[0], "total": v[1]} for k, v in by_cat.items()},
              "results": results}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入 {args.out}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
