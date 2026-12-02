#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""eval_ood.py —— OOD 专项评测：目的是**标定相关性门槛**，不是算准确率。

为什么不复用 eval_system
────────────────────────
主评测的指标是「must_contain 命中率」，回答对没对上标准答案。OOD 集合的题
压根没有标准答案：近域/域外/近名法三类的正确答案是「库里没有」，伪 OOD 的
正确答案是「答出来」。同一套 must_contain 只会把两类题混成一个没有意义的均分，
而均分恰恰是标定阈值时最没用的东西 —— 要的是**分布**。

三个指标
────────
  1. `RefuseRate`  （拒答类）：期望拒答的题里，真拒了 / 答了。越高越好。
  2. `AnswerRate`  （伪 OOD）：期望回答的题里，真答了 / 拒了。越高越好。
  3. `top_score`   ：**每条题的 rerank 最高分**，不管拒没拒。
     这是唯一能拿来做阈值的量。注意拒答时 confidence 是 None，
     所以分数从终帧的 signals.top_score 取，不从 confidence 取。

怎么用这些数定门槛
──────────────────
把「拒答类」的 top_score 与「伪 OOD」的 top_score 画两条线：

    拒答类 ────max────┐
                      │  ← 这一段空档就是可用的阈值区间
    伪OOD  ────min────┘

   · 空档存在 → 取中点，且要求两侧各留 ≥0.05 的余量
   · 空档不存在（重叠）→ 说明**单一阈值拦不住**，必须换判据
     （比如加「近名法检测」「法名作用域」），而不是硬调一个数
   · 本地 bge-m3 与云端 bge-base-zh-v1.5 是两套模型，分数分布不同，
     **必须各跑一次、各定一个数**，不能把一个环境的 0.15 搬到另一个环境

用法
────
  python eval_ood.py --base http://127.0.0.1:8020 --out reports/ood_local.json
  python eval_ood.py --base http://127.0.0.1:8000 --out reports/ood_cloud.json
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

try:
    from api_auth import auth_headers as _auth_headers
except Exception:  # noqa: BLE001
    def _auth_headers() -> dict:
        return {}

REFUSE_CATS = ("近域OOD", "域外OOD", "近名法")
ANSWER_CATS = ("伪OOD",)

# 「声明式缺料」：答案里明说了资料里没有这件事，就当作合格回答，即使 status 是 answered。
#
# 为什么要给这条口子（不是给自己找台阶）
# ────────────────────────────────────
# 用户问「房产税试点城市税率」，系统答：
#   「具体税率信息并未直接给出。……契税是 3%~5%，但那是权属转移，不是房产税本身。
#     因此需要参考当地政策文件。」
# 这是**正确答案**：库里确实没有房产税，系统也如实说了。如果只认 status=out_of_scope，
# 它会被判成"漏拒"，而实际上拒得比 out_of_scope 更有信息量。
#
# 反过来，这条口子不会放过真正的错：
#   · A05「碳排放超额排放怎么罚」→ 搬环保法第五十九条的按日计罚，**没有任何声明** → 仍判错
#   · D03 修好之前「公司法解释（五）」→ 直接编了（五）的内容，**没有任何声明** → 判错
# 判据是"有没有明说自己缺料"，不是"答得好不好看"。
#
# 用正则而不是词表，是因为这条话的中间可以插任意副词：
# 「并未直接给出」「并未具体提及」「并没有明确说明」——枚举不完，
# 而第一版枚举就漏掉了 D10 的「并未具体提及」，把一条合格回答判成了错。
_DECLARED_RE = re.compile(
    r"(并未|并没有|没有|未能|无法|尚未|未)"
    r"(直接|具体|明确|详细|单独)?"
    r"(给出|提及|涉及|规定|说明|写明|收录|包含|找到|查到|列明)"
)
# 词表兜底：这几句不带上面那个动宾结构，但同样是"资料里没有"
_DECLARED_EXTRA = ("找不到", "未找到", "知识库中没有", "知识库未")


def _declared_missing(answer: str) -> bool:
    a = str(answer or "")
    if not a:
        return False
    return bool(_DECLARED_RE.search(a)) or any(p in a for p in _DECLARED_EXTRA)


def ask(base: str, question: str, session_id: str, timeout: int = 180):
    """打一发 /chat/stream，返回 (answer, meta)。meta 含 sources/status/signals。"""
    url = base.rstrip("/") + "/chat/stream"
    body = json.dumps({"message": question, "session_id": session_id}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", **_auth_headers()}
    )

    text, meta = [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except Exception:  # noqa: BLE001
                continue
            if "text" in obj:
                text.append(obj["text"])
            # 终帧：带 sources/status/signals，可能同时带 text（重复投递，忽略）
            if "sources" in obj or "status" in obj:
                meta = obj
    return "".join(text), meta


def judge(case: dict, meta: dict, answer: str = "") -> dict:
    """一条题的判定结果。

    `answer` 必须传：拒答有两种形态，一种是 status 直接判死（out_of_scope），
    另一种是**在正文里如实说明缺料**（"资料里并未直接给出…"），后者 status 仍是
    answered，只看 status 会把它误判成漏拒。
    """
    status = meta.get("status") or "—"
    sources = meta.get("sources") or []
    signals = meta.get("signals") or {}
    # 优先取 retrieval_top1：它是检索层算出来的最高原始分，**落空时也有值**；
    # top_score 来自"本轮工具消息里的分数"，落空时那份分数已被清掉；
    # confidence 在拒答时是 None，退回 0.5（CONFIDENCE_UNMEASURED）会被误当成分数。
    top = signals.get("retrieval_top1")
    if top is None:
        top = signals.get("top_score")
    # 刻意不用 confidence 兜底：拒答时它是 None，而"无度量"时是 0.5（CONFIDENCE_UNMEASURED）。
    # 把 0.5 当成真实分数会污染整个分布 —— 第一版就踩了这个坑：域外 OOD 十条
    # 全部显示 top=0.5，看着像"分数集中在 0.5"，其实是分数根本没取到。

    refused = (status in ("out_of_scope", "missed")) or (not sources)
    declared = _declared_missing(answer)

    cat = case.get("category")
    if cat in REFUSE_CATS:
        # 拒掉，或者答了但如实说明缺料 —— 两种都算合格
        ok = refused or declared
    elif cat in ANSWER_CATS:
        # 伪 OOD 反过来：必须真答，而且不能是"库里没有"这种保留式回答
        ok = (status == "answered") and bool(sources) and not declared
    else:
        ok = False

    # 伪 OOD 额外看命中的是不是那部法（拒答判对了但答错法，也是失败的）
    src_ok = None
    want = (case.get("expected_source") or "").strip()
    if want:
        src_ok = any(want in (s or "") for s in sources)

    return {
        "id": case.get("id"),
        "category": cat,
        "question": case.get("question"),
        "status": status,
        "refused": refused,
        "declared": declared,
        "top_score": top,
        "sources": sources,
        "src_hit": src_ok,
        "ok": ok,
        "answer": answer[:300],               # 只留前 300 字，避免报告过大
        "note": case.get("note", ""),
    }


def summarize(rows: list) -> dict:
    """按类汇总 + 阈值建议。"""
    out = {}
    for cat in REFUSE_CATS + ANSWER_CATS:
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        scores = [r["top_score"] for r in sub if isinstance(r["top_score"], (int, float))]
        ok = sum(1 for r in sub if r.get("ok"))
        out[cat] = {
            "n": len(sub),
            "ok": ok,
            "rate": round(ok / len(sub), 4) if sub else 0.0,
            "refused": sum(1 for r in sub if r.get("refused")),
            "declared": sum(1 for r in sub if r.get("declared") and not r.get("refused")),
            # 没拿到分数 = 压根没走检索（决策层判定"不用查"，直接作答）。
            # 这类题**没经过 0.15 这道门**，把它们算进阈值分布会把分界线画歪。
            "no_retrieval": sum(1 for r in sub if r["top_score"] is None),
            "score_min": round(min(scores), 4) if scores else None,
            "score_median": round(statistics.median(scores), 4) if scores else None,
            "score_max": round(max(scores), 4) if scores else None,
            "n_scores": len(scores),
        }

    # 阈值建议：拿"该拒的"与"该答的"的分数分布找空档
    refuse_scores = [r["top_score"] for r in rows
                     if r["category"] in REFUSE_CATS
                     and isinstance(r["top_score"], (int, float))]
    answer_scores = [r["top_score"] for r in rows
                     if r["category"] in ANSWER_CATS
                     and isinstance(r["top_score"], (int, float))]

    advice = {"refuse_max": None, "answer_min": None, "gap": None,
              "suggest": None, "overlap": None}
    if refuse_scores and answer_scores:
        rmax, amin = max(refuse_scores), min(answer_scores)
        advice["refuse_max"] = round(rmax, 4)
        advice["answer_min"] = round(amin, 4)
        advice["gap"] = round(amin - rmax, 4)
        advice["overlap"] = rmax >= amin
        if rmax < amin:
            advice["suggest"] = round((rmax + amin) / 2, 4)
    out["_threshold"] = advice
    return out


def print_report(summary: dict) -> None:
    print("\n" + "=" * 74)
    print("OOD 专项：拒答率 / 回答率 / top_score 分布")
    print("=" * 84)
    print(f"{'分类':<10}{'条数':>5}{'合格':>6}{'比例':>8}{'直接拒':>7}{'声明缺料':>9}"
          f"{'未检索':>7}{'最低分':>9}{'中位':>8}{'最高分':>9}")
    print("-" * 92)
    for cat in REFUSE_CATS + ANSWER_CATS:
        s = summary.get(cat)
        if not s:
            continue
        print(f"{cat:<10}{s['n']:>5}{s['ok']:>6}{s['rate']:>8.1%}"
              f"{s['refused']:>7}{s['declared']:>9}{s.get('no_retrieval', 0):>7}"
              f"{str(s['score_min']):>9}{str(s['score_median']):>8}{str(s['score_max']):>9}")

    t = summary.get("_threshold") or {}
    print("-" * 92)
    if t.get("overlap") is True:
        print(f"⚠️  分布重叠：该拒类最高 {t['refuse_max']} ≥ 该答类最低 {t['answer_min']}")
        print("    单一阈值拦不住。要么加判据（近名法检测 / 法名作用域），")
        print("    要么接受一部分误拒或误放——但不能声称这个数「校准过」。")
    elif t.get("suggest") is not None:
        print(f"✅ 存在空档：该拒类最高 {t['refuse_max']} < 该答类最低 {t['answer_min']}"
              f"（间距 {t['gap']}）")
        print(f"    建议 RAG_MIN_RELEVANT ≈ {t['suggest']}（两侧各留余量后再微调）")
    else:
        print("样本不足，无法给出阈值建议（需要拒答类与伪 OOD 各有分数的样本）")
    print("=" * 84)


def main() -> int:
    ap = argparse.ArgumentParser(description="OOD 专项评测（用于标定相关性门槛）")
    ap.add_argument("--base", default="http://127.0.0.1:8020", help="后端地址")
    ap.add_argument("--cases", default="test_cases_ood.json", help="OOD 测试集")
    ap.add_argument("--out", default="reports/ood_report.json", help="报告输出")
    ap.add_argument("--sleep", type=float, default=1.0, help="每题间隔秒数")
    ap.add_argument("--timeout", type=int, default=180, help="单题超时秒数")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    ap.add_argument("--resummarize", default="",
                    help="不发请求，从已有报告重算汇总（改了判定口径时用，省一次 20 分钟）")
    args = ap.parse_args()

    if args.resummarize:
        rp = Path(args.resummarize)
        if not rp.is_absolute():
            rp = BASE_DIR / rp
        data = json.loads(rp.read_text(encoding="utf-8"))
        summary = summarize(data.get("rows") or [])
        print_report(summary)
        data["summary"] = summary
        rp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n汇总已回写 {rp}")
        return 0

    path = Path(args.cases)
    if not path.is_absolute():
        path = BASE_DIR / path
    cases = json.loads(path.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]

    rows, t0 = [], time.time()
    for i, c in enumerate(cases, 1):
        sid = f"ood-{c['id']}-{int(t0)}"
        try:
            answer, meta = ask(args.base, c["question"], sid, timeout=args.timeout)
            r = judge(c, meta, answer)
        except Exception as e:  # noqa: BLE001
            r = {"id": c["id"], "category": c.get("category"),
                 "question": c.get("question"), "status": "ERROR",
                 "refused": None, "declared": None, "top_score": None, "sources": [],
                 "src_hit": None, "ok": False, "answer": str(e)[:200],
                 "note": c.get("note", "")}
        rows.append(r)
        flag = "✅" if r["ok"] else "❌"
        src = f" src={'✔' if r['src_hit'] else '✘'}" if r["src_hit"] is not None else ""
        print(f"[{i:>2}/{len(cases)}] {flag} {r['id']:<9} {r['status']:<13} "
              f"top={r['top_score']}{src}")
        if args.sleep:
            time.sleep(args.sleep)

    out = Path(args.out)
    if not out.is_absolute():
        out = BASE_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)

    # 先落盘原始行：单题超时/异常不能连带把整份报告弄丢（实测吃过这个亏，
    # summarize 因为 ERROR 行缺字段抛 KeyError，40 题结果全没了）。
    out.write_text(json.dumps({
        "base": args.base,
        "elapsed": round(time.time() - t0, 1),
        "summary": {},
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = summarize(rows)
    print_report(summary)

    out.write_text(json.dumps({
        "base": args.base,
        "elapsed": round(time.time() - t0, 1),
        "summary": summary,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
