# -*- coding: utf-8 -*-
"""kb_meta.py —— 把「文件名里的法律语义」落成结构化字段。

为什么要有这个模块
──────────────────
`law_scope.py` 里的三道闸（域外 / 未收录 / 派生缺口）都在做同一件事：
**在查询时用字符串去猜结构化信息**。

  · 「香港利得税」→ 猜库里覆盖哪些法域   → 70 行词表 + 4 条位置判据
  · 「信托法在不在」→ 猜库里有哪些法名   → law_stem 双向包含，516 次 any()
  · 「公司法司法解释（五）有没有」→ 猜派生关系 → 三套正则 + 序号对账

这些信息在**建库那一刻就已经确定**，只是没落库。落下来之后：
  · 域外 → `jurisdiction` 不在库的集合里
  · 未收录 → `by_stem` 查不到（O(1) 字典，不是 516 次扫描）
  · 派生缺口 → `(parent_law, doc_type, ordinal)` 分组，直接看出缺哪一版

这是从「查询时猜」到「建库时落」的搬家，判据一处都不改。

字段
────
| 字段 | 取值 | 来源 |
|---|---|---|
| `jurisdiction` | CN / HK / MO / TW | 发布主体 + 地名（内地与特区安排属 CN） |
| `doc_type` | 法律 / 行政法规 / 司法解释 / 规章 / 派生文件 / 修正决定 / 其他 | 名称后缀 |
| `parent_law` | 母法 stem，空表示自身就是母法 | 《》引用 or 派生后缀剥离 |
| `derived_ordinal` | 一~十 / 空 | 尾部序号 |
| `version_date` | YYYYMMDD / 空 | 官方库文件名里的版本戳 |

⚠️ `version_date` 只对 PDF 有效（`中华人民共和国专利法_20201017_ff8080….pdf`）。
md 文件没有版本戳，留空——**不猜**。空白比错的好：拿它做过期过滤时，
空值应该走"不过滤"，而不是"当作最新"。
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

# ---------------------------------------------------------------- 取值域
JURISDICTION = {"CN": "中国大陆", "HK": "中国香港", "MO": "中国澳门", "TW": "中国台湾"}

DOC_LAW = "法律"
DOC_ADMIN = "行政法规"
DOC_JUDICIAL = "司法解释"
DOC_RULE = "规章"
DOC_DERIVED = "派生文件"
DOC_DECISION = "修正决定"
DOC_OTHER = "其他"

# 派生文件：与母法**条文不同**的独立规范性文件，问它们时拿母法答就是错答。
DERIVED_SUFFIXES = ("实施细则", "实施条例", "实施办法", "施行细则", "试行办法")

# 司法解释的标识。注意「若干问题的规定」——库里 53 份，全是司法解释，
# 光看「解释」两个字会漏掉一大半。
JUDICIAL_MARKERS = ("司法解释", "若干问题的规定", "批复", "答复", "会议纪要", "指导性案例")

# 修正决定：正文是「将第X条改为…」，条号体系与母法不一致，
# 单独成一类，免得被当成母法条文直取。
DECISION_MARKERS = ("修正案", "修改决定", "修订决定")

# 发布主体：这些前缀说明文件是**中国大陆机关**发的，即便名字里有「香港」。
# 库里 8 份涉港澳台文件全是这一类（内地与特区相互认可和执行的安排）。
MAINLAND_ISSUERS = ("最高人民法院", "最高人民检察院", "全国人民代表大会", "全国人大",
                    "国务院", "内地与", "国家市场监督管理总局", "人力资源和社会保障部")

_LOCALITY = (("香港", "HK"), ("澳门", "MO"), ("台湾", "TW"))

_EXT_RE = re.compile(r"\.(pdf|md|txt|docx|png|jpg)$", re.I)
_HASH_TAIL_RE = re.compile(r"_[0-9a-f]{16,}$", re.I)
_DATE_TAIL_RE = re.compile(r"_(\d{8})$")
_BOOK_TITLE_RE = re.compile(r"《([^》]{2,40})》")
# 「印发/转发/通知」载体文件：本身是司法解释，不是谁的实施细则
_PRINTING_RE = re.compile(r"印发|转发|通知")
_ORDINAL_RE = re.compile(r"[（(]([一二三四五六七八九十百]+|\d{1,3})[）)]\s*$")
_NUM_CN = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
           "6": "六", "7": "七", "8": "八", "9": "九", "10": "十"}


def base_name(source_file: str) -> str:
    """文件名 → 干净的名字（去目录、去扩展名、去版本戳与哈希尾巴）。

    `中华人民共和国专利法_20201017_ff808081752b….pdf` → `中华人民共和国专利法`
    """
    s = (source_file or "").strip().replace("\\", "/").split("/")[-1]
    s = _EXT_RE.sub("", s)
    s = _HASH_TAIL_RE.sub("", s)
    s = _DATE_TAIL_RE.sub("", s)
    return s.strip()


def version_date(source_file: str) -> str:
    """从官方库文件名里取版本戳（`_20201017_…`）。取不到返回空串，不猜。"""
    s = (source_file or "").strip().split("/")[-1]
    s = _EXT_RE.sub("", s)
    m = re.search(r"_(\d{8})(?:_[0-9a-f]{16,})?$", s, re.I)
    if m:
        d = m.group(1)
        if d[:4].isdigit() and "1990" <= d[:4] <= "2035":
            return d
    return ""


def doc_type(name: str) -> str:
    """按名称后缀判文件类型。顺序即优先级，别随意调换。

    派生文件必须在「司法解释」之前判：`专利法实施细则` 里既有「细则」也可能
    带「解释」字样，但它首先是母法的实施细则，不是司法解释。
    """
    n = name or ""
    if any(s in n for s in DERIVED_SUFFIXES):
        return DOC_DERIVED
    if any(m in n for m in JUDICIAL_MARKERS) or n.endswith("解释"):
        return DOC_JUDICIAL
    if any(m in n for m in DECISION_MARKERS) or n.endswith("决定"):
        return DOC_DECISION
    # 最高法/最高检发的，除了派生文件外都不是「法律」也不是「行政法规」，
    # 一律按司法解释归。库里那些「…的安排」「…的规定」全在这一类里，
    # 漏掉就会掉进「其他」（实测 124 份，其中 100 份是这类）。
    if any(m in n for m in ("最高人民法院", "最高人民检察院")):
        return DOC_JUDICIAL
    if n.endswith("法典") or n.endswith("法"):
        return DOC_LAW
    if "条例" in n:
        return DOC_ADMIN
    if any(t in n for t in ("规定", "办法", "细则", "规则", "通知")):
        return DOC_RULE
    return DOC_OTHER


def jurisdiction(name: str) -> str:
    """文件属于哪个法域。默认中国大陆——库的定位就是大陆法规。

    只有**发布主体不是大陆机关**的文件才改判。库里 8 份涉港澳台文件全是
    「最高人民法院关于内地与香港特别行政区…的安排」，发布主体是最高法，
    法域是中国大陆，不能因为名字里有「香港」就标成 HK。
    """
    n = name or ""
    if any(m in n for m in MAINLAND_ISSUERS):
        return "CN"
    for mark, code in _LOCALITY:
        if mark in n:
            return code
    return "CN"


def derived_ordinal(name: str) -> str:
    """尾部的序号：「…若干问题的规定（三）」→ 「三」。没有序号返回空串。"""
    m = _ORDINAL_RE.search(name or "")
    if not m:
        return ""
    raw = m.group(1)
    return _NUM_CN.get(raw, raw)


def strip_ordinal(name: str) -> str:
    return _ORDINAL_RE.sub("", name or "").strip()


def parent_law(name: str, known_stems: Iterable[str] = (), self_stem: str = "") -> str:
    """派生文件 / 司法解释的母法 stem。自身就是母法时返回空串。

    三条路，从硬到软：
      ① 名称里有《…》→ 取书名号里的法名。司法解释几乎都这么写，**这条最硬**，
         即使母法不在库也照返回（母法缺失本身就是要判的东西）。
      ② 名称以派生后缀结尾 → 结构性剥离（`药品管理法实施条例` → `药品管理法`）。
         **不看库**：库里有没这部法，是另一个问题（见 `law_gate.PARENT_MISSING`）。
         早期版本要求母法在库才算 parent，结果「只有实施条例、没有母法」这类
         一条都判不出来——那恰恰是最该报的情形。
      ③ 其余走语料匹配，只在母法级文件里找最长前缀，找不到就不给，**不猜**。

    `self_stem` 是这份文件自己的 stem：母法不能把自己当母法，
    否则 `专利法.md` 会得到 `parent_law=专利法` 这种自指，下游分组直接乱套。
    """
    from law_scope import law_stem

    n = name or ""
    own = self_stem or law_stem(n)
    # 「印发 / 转发 / 通知」这类文件是**载体**，不是派生文件：
    # `最高人民法院关于印发《马原副院长…讲话》的通知` 里的《》指的是它自己
    # 要印发的内容，不是它的母法。不排除的话会造出「库里没有《马原副院长讲话》」
    # 这种荒谬声明（实测 5 条）。
    if _PRINTING_RE.search(n):
        return ""
    for ref in _BOOK_TITLE_RE.findall(n):
        cand = law_stem(ref)
        if cand and cand != own:
            return cand

    core = law_stem(strip_ordinal(n))
    if not core:
        return ""
    for suf in DERIVED_SUFFIXES:
        if core.endswith(suf) and len(core) > len(suf):
            parent = core[: -len(suf)]
            # 剥完还是自己（`专利法` 不会走到这），说明没有母法
            return "" if parent == own else parent
    if core == own:
        return ""

    stems = [s for s in known_stems if s]
    hits = [s for s in stems if core.startswith(s) and len(s) >= 2 and s != core]
    if hits:
        return max(hits, key=len)
    return ""


def build_rows(source_files: Iterable[str]) -> Dict[str, dict]:
    """文件名清单 → `{文件名: 五个字段}`。两趟：先收母法候选，再定母法。

    ⚠️ 母法候选**只收法律/行政法规/规章**，不收司法解释。否则司法解释会互相认父：
    「…若干问题的规定（二）」的前缀会命中另一份「…若干问题的解释」，
    实测 214 份司法解释里一大半 parent 被指成了别的司法解释。
    司法解释的母法只走《》那一条路——没写书名号就不给母法，不猜。
    """
    from law_scope import law_stem

    files = sorted({f for f in source_files if f})
    bases = {f: base_name(f) for f in files}
    types = {f: doc_type(bases[f]) for f in files}
    mother_types = (DOC_LAW, DOC_ADMIN, DOC_RULE)
    stems = set()
    for f in files:
        if types[f] in mother_types:
            st = law_stem(bases[f])
            if st and len(st) >= 2:
                stems.add(st)
    out: Dict[str, dict] = {}
    for f in files:
        b = bases[f]
        own = law_stem(b)
        out[f] = {
            "jurisdiction": jurisdiction(b),
            "doc_type": types[f],
            "parent_law": parent_law(b, stems, own),
            "derived_ordinal": derived_ordinal(b),
            "version_date": version_date(f),
        }
    return out


def summarize(rows: Dict[str, dict]) -> str:
    """一行统计，给建库/回填脚本打日志用。"""
    from collections import Counter

    dt = Counter(r["doc_type"] for r in rows.values())
    ju = Counter(r["jurisdiction"] for r in rows.values())
    with_parent = sum(1 for r in rows.values() if r["parent_law"])
    with_date = sum(1 for r in rows.values() if r["version_date"])
    parts = [f"{k}={v}" for k, v in dt.most_common()]
    return (f"文件 {len(rows)}｜法域 {'/'.join(f'{k}:{v}' for k, v in ju.most_common())}"
            f"｜类型 {' '.join(parts)}｜有母法 {with_parent}｜有版本戳 {with_date}")
