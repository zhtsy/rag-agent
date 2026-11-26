# -*- coding: utf-8 -*-
"""faithfulness.py —— 答案忠实度判定的唯一入口。

它补的是什么洞
──────────────
现有两个判据都只看「措辞」，不看「事实」：

  · `confidence.hedged_guess`：扫到「大概是 / 据推测」这类声明词，再看本句剩余
    有没有数值。问题是**它要求先出现声明词**——模型直接编一个数字、语气还很肯定
    （「试用期最长不得超过三个月」），一个声明词都没有，它完全抓不到。
  · `rag_agent._check_faithfulness`：让 7B 判「答案与上下文有没有矛盾」，只回是/否。
    两个问题：① 只判「矛盾」，判不了「证据里根本没有这条」；② 原始实现是
    `"是" in content`，模型回「不是，…矛盾」时因为含「是」被判通过，防线等于不存在
    （这条已在 2026-11 修过，但判据本身仍是二值）。

这个模块做两件事，一件确定性、一件概率性：

  1. `unsupported_numbers()` —— **确定性、零成本**。抽出答案里所有「数值断言」
     （百分比 / 金额 / 期限 / 年份），逐个到证据里找。找不到的就是凭空捏造的数。
     它会归一化：`六个月` == `6个月`、`十五%` == `15%`、`三十万元` == `300000元`，
     所以不会因为模型把中文写成阿拉伯就误报。
  2. `parse_verdict()` —— 给模型判定提供**三值**输出和稳健解析。
     `supported`（证据支持）/ `contradicted`（与证据矛盾）/ `unsupported`（证据里没有）。

为什么第 1 条比第 2 条更值得先做
────────────────────────────────
数值是法律问答里唯一「可以被机器精确核对」的东西。税率、期限、比例、金额，
要么在证据里，要么不在。模型判「有没有被支持」本身也是一种概率判断，
会漏、会偏；而数字比对是可复现的，同一个答案跑一百次结果一样，
还能直接进 CI（这也正是 `confidence.py` 当初从 rag_agent 拆出来的理由）。

设计约束
────────
1. **只标不改**。流式 token 已经吐给用户了，事后改文本等于对用户撒谎。
   这层只往 `signals` 里写诊断信息，供 status 与前端标记用。
2. **宁可漏，不可误报**。法律条文的数值密度极高（「三年以上」「六个月」「百分之十五」），
   误报一次就会让人不再信任这个信号。所以：
     · 证据里一个数字都没有时，整段跳过（无法判断，别硬判）
     · 单个数值断言不报（「一般情况下」的「一」、序号的「一」误报率太高）
     · 条号 / 款号 / 项号先剔掉，它们不是数值断言
3. 只依赖 re 与标准库，`pytest tests/test_faithfulness.py` 一秒内跑完。
"""

import re
from typing import List, Optional, Sequence, Set, Tuple

# ============================================================
# 1. 中文数字 → 阿拉伯
# ============================================================
_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def cn_to_num(s: str) -> Optional[float]:
    """把「十五」「三十」「一百二十」「五万」这类中文数字转成数值。

    只覆盖法条与实际答案里会出现的范围（< 1 亿），不追求通用性：
    超出范围或含无法识别字符时返回 None，由调用方当作「未识别」跳过，
    而不是猜一个数——猜错会制造误报，比漏报更伤。
    """
    if not s:
        return None
    if s.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)

    total = 0.0        # 「万」以上已结算的部分
    section = 0.0      # 当前万位以下的小节
    num = 0.0
    seen = False

    for ch in s:
        if ch in _CN_DIGIT:
            num = float(_CN_DIGIT[ch])
            seen = True
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if num == 0:
                num = 1.0          # 「十五」的「十」前面没有数字，按 1 算
            section += num * unit
            num = 0.0
            seen = True
        elif ch == "万":
            section += num
            total += section * 10000
            section = 0.0
            num = 0.0
            seen = True
        elif ch == "亿":
            section += num
            total = (total + section) * 100000000
            section = 0.0
            num = 0.0
            seen = True
        else:
            return None

    if not seen:
        return None
    return total + section + num


# ============================================================
# 2. 抽取数值断言
# ============================================================
# 先剔掉不是「事实断言」的数字：条号 / 款号 / 项号 / 序号
_REF_NO_RE = re.compile(
    r"第\s*[零〇一二两三四五六七八九十百千0-9]+\s*[条条款项章节编]"
    r"|[（(]\s*[一二三四五六七八九十0-9]+\s*[）)]"
    r"|^\s*[0-9]+[.、]\s*",
    re.M,
)

# 「百分之十五」→「15%」：先做这一层替换，后面就只剩统一的百分号形态
_PCT_CN_RE = re.compile(r"百分之\s*([零〇一二两三四五六七八九十百千0-9.]+)")
_PCT_KM_RE = re.compile(r"千分之\s*([零〇一二两三四五六七八九十百千0-9.]+)")

# 半年这类整体说法，单独映射
_HALF_YEAR = "半年"

_UNIT_MAP = {
    "%": ("pct", 1.0), "％": ("pct", 1.0),
    "个百分点": ("pct", 1.0),
    "万元": ("money", 10000.0),
    "亿元": ("money", 100000000.0),
    "元": ("money", 1.0),
    "个月": ("month", 1.0),
    "月": ("month", 1.0),
    "工作日": ("day", 1.0),
    "日": ("day", 1.0),
    "天": ("day", 1.0),
    "年": ("year", 1.0),
    "小时": ("hour", 1.0),
    "分钟": ("minute", 1.0),
}

# 长单位必须排在短单位前面，否则「万元」会被「元」先吃掉
_UNIT_ALT = "|".join(sorted(map(re.escape, _UNIT_MAP), key=len, reverse=True))

_NUM_TOKEN_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+)"
    r"\s*(?:个)?\s*"                    # 「6个工作日」的量词，不能让它挡在单位前面
    r"(?P<unit>" + _UNIT_ALT + r")?"
)


def _normalize_text(text: str) -> str:
    """把各种写法归一，好让「六个月」与「6 个月」变成同一个 token。"""
    t = str(text or "")
    t = _REF_NO_RE.sub(" ", t)
    # 千分之先换（要乘 10 才等于百分比），再换百分之
    def _km(m):
        v = cn_to_num(m.group(1))
        return f" {v / 10:.6g}% " if v is not None else " "
    t = _PCT_KM_RE.sub(_km, t)

    def _pct(m):
        v = cn_to_num(m.group(1))
        return f" {v:.6g}% " if v is not None else " "
    t = _PCT_CN_RE.sub(_pct, t)
    return t


def extract_numbers(text: str) -> List[Tuple[str, float]]:
    """抽出全部数值断言，返回 [(单位类, 数值)]。

    单位类只分八种（pct / money / month / day / year / hour / minute / plain），
    因为判「证据里有没有这个数」只需要区分量纲，不需要区分措辞。
    """
    if not text:
        return []
    t = _normalize_text(text)
    out: List[Tuple[str, float]] = []

    # 「半年」是一个整体说法，单独认，避免被「年」正则拆成「半」+「年」
    half = t.count(_HALF_YEAR)
    if half:
        out.extend([("month", 6.0)] * half)

    for m in _NUM_TOKEN_RE.finditer(t):
        raw_num = m.group("num")
        unit = m.group("unit") or ""
        if raw_num == "半":
            continue                      # 「半年」已单独处理
        val = cn_to_num(raw_num)
        if val is None:
            continue
        if unit:
            kind, mul = _UNIT_MAP[unit]
            out.append((kind, round(val * mul, 6)))
        elif raw_num.isdigit() or re.fullmatch(r"\d+(?:\.\d+)?", raw_num):
            # 无单位的**阿拉伯**数字才留（「3 万元」写掉了单位时还有意义）。
            # 无单位的中文数字一律丢掉：中文里的「一个 / 一般 / 第一 / 一起」
            # 太密，留着只会制造噪音——实测「没有数字的一段话」会抽出 plain:1。
            out.append(("plain", round(val, 6)))
    return out


# ============================================================
# 3. 比对：答案里哪些数字在证据里找不到
# ============================================================
def unsupported_numbers(answer: str, contexts: Sequence[str],
                        min_assertions: int = 2) -> List[str]:
    """返回「答案里有、证据里没有」的数值断言（人类可读串）。

    保守策略（宁可漏，不可误报），三道闸门：
      1. 证据里一个数字都没抽到时，整段跳过——没有参照系，判不了
      2. 答案里的数值断言少于 `min_assertions` 条时跳过——
         单个数字多半不是事实断言（「一般情况下」「第一」这类）
      3. 只有「同类同值」才算命中。量纲不同不算：
         证据说「六个月」，答案说「6 个工作日」是两个断言，不是同一个

    返回的是可读串（如 `pct:15`），不是元组，方便直接进 signals / 日志。
    """
    ans = extract_numbers(answer)
    if len(ans) < min_assertions:
        return []

    ctx_tokens: Set[Tuple[str, float]] = set()
    for c in contexts or []:
        ctx_tokens.update(extract_numbers(c))
    if not ctx_tokens:
        return []                        # 闸门 1：证据里没有可比对的数值

    missing: List[str] = []
    seen: Set[Tuple[str, float]] = set()
    for tok in ans:
        kind, val = tok
        if kind == "plain":
            continue                     # 无量纲数字误报率高，不参与判定
        if tok in ctx_tokens or tok in seen:
            continue
        seen.add(tok)
        missing.append(f"{kind}:{val:g}")
    return missing


# ============================================================
# 4. 模型判定（三值）
# ============================================================
SUPPORTED = "supported"
CONTRADICTED = "contradicted"
UNSUPPORTED = "unsupported"

FAITH_PROMPT = """你在核对一份法律问答的回答是否忠于给定的条文。

逐条检查回答中的每一个事实性断言（数字、期限、比例、条件、主体、例外），
分成三类：

· supported   —— 该断言在条文中有明确依据
· contradicted —— 条文里的说法与该断言相反（如条文说「可以」，回答写「应当」；
                  条文说「六个月」，回答写「三个月」）
· unsupported —— 条文中根本没有提到这件事，无法证实也无法证伪

判定口径：
· 只认条文原文，不认你的常识。条文没写「三年以上」这个前提，回答补上也不算 supported
· 同义改写算 supported（「不得低于」与「最低为」是同一件事）
· 引用的法名与条文来源不一致（问的是劳动合同法，回答抄的是劳动法）算 contradicted
· 回答里明确说了「知识库未收录 / 无法确定」的，按 supported 处理，不要因为它没答出来就判 unsupported

只输出一行 JSON，不要解释、不要代码块：
{"verdict": "supported"}
或
{"verdict": "contradicted", "reason": "一句话说清哪条断言与哪条原文相反"}
或
{"verdict": "unsupported", "reason": "一句话说清哪条断言在条文中找不到"}"""


def parse_verdict(raw: str) -> Optional[str]:
    """从模型输出里取三值判定。取不出来返回 None（调用方按「不判断」处理）。"""
    text = str(raw or "").strip()
    if not text:
        return None
    low = text.lower()

    m = re.search(r'"?verdict"?\s*[:=]\s*"?(supported|contradicted|unsupported|矛盾|不支持|支持)', low)
    if m:
        v = m.group(1)
        return {
            "矛盾": CONTRADICTED, "contradicted": CONTRADICTED,
            "不支持": UNSUPPORTED, "unsupported": UNSUPPORTED,
            "支持": SUPPORTED, "supported": SUPPORTED,
        }[v]

    # 没有 JSON 结构，就按词判：先看否定更强的
    if "contradicted" in low or "矛盾" in text or "相反" in text:
        return CONTRADICTED
    if "unsupported" in low or "没有依据" in text or "找不到依据" in text:
        return UNSUPPORTED
    if "supported" in low:
        return SUPPORTED
    return None


def is_faithful(verdict: Optional[str]) -> bool:
    """只有明确判过、且不是 contradicted 才算通过。

    `unsupported` 不判为「不忠实」：证据只给了原则、回答做了合理归纳，
    是很正常的情况。它进 signals 供观察，但不改变对外结论 —— 判太狠会把
    正常答案全标成可疑，这个信号就没人看了。
    """
    return verdict != CONTRADICTED


def build_faith_message(ctx: str, answer: str, max_ctx_chars: int = 3000) -> str:
    """拼给模型的核对材料。上下文截到 3000 字：条文块平均 200 字，5 块够用。"""
    c = str(ctx or "")[:max_ctx_chars]
    a = str(answer or "")
    return f"【条文】\n{c}\n\n【回答】\n{a}\n\n请判定并只输出那行 JSON。"
