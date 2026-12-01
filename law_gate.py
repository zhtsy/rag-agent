# -*- coding: utf-8 -*-
"""law_gate.py —— 一道门：用户点名的那部法，库里到底以什么形态存在。

合并了什么（原先是三处独立判据）
──────────────────────────────
| 旧实现 | 位置 | 新实现 |
|---|---|---|
| `law_scope.outside_jurisdiction()` 70 行词表 + 4 条位置判据 | 检索工具内 | `decide()` → `outside`：词表只负责**识别法域**，判断改成「该法域在不在库的 jurisdiction 集合里」 |
| `law_scope.missing_laws()` / `missing_bare_laws()` 两套抽取 + 516 次 `any()` 扫描 | 检索工具内 | `decide()` → `absent`：查 `by_stem` 字典 |
| `law_scope.derived_gap()` 三套正则 + 序号对账 | 结果拼装 | `declare()` → `derived_missing` / `parent_missing`：按 `(parent_law, doc_type, ordinal)` 分组 |

为什么合并之后反而更准（不是纯搬家）
────────────────────────────────
按 `doc_type + parent_law` 分组之后，一类**以前判不出来**的情况浮出来了：
库里有《药品管理法实施条例》，但没有《药品管理法》。旧逻辑里
`law_stem` 双向包含会判「药品管理法」在库（因为它是实施条例的前缀），
于是放行、检索、拿实施条例的条文回答母法的问题——有来源、有分数、答错文件。
现在 `parent_missing` 能确定性判出来。

三种结论
────────
| kind | 含义 | 动作 |
|---|---|---|
| `ok` | 没发现问题 | 正常检索 |
| `outside` | 问的是库里没有的法域 | 拒答，0 候选 |
| `absent` | 点名了，库里一篇都没有（含派生也没有） | 拒答，0 候选 |
| `parent_missing` | 只有子法（实施条例/细则），没有母法 | **不拒答**，答案前加声明 |
| `derived_missing` | 只有母法，没有用户要的那份派生文件 / 那个序号 | **不拒答**，答案前加声明 |

后两种不拒答，理由和原来一样：母法（或实施条例）条文对用户仍然有用，
「没有你要的那份所以什么都不说」是更坏的结果。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import kb_meta
import law_scope

logger = logging.getLogger(__name__)

OK = "ok"
OUTSIDE = "outside"
ABSENT = "absent"
PARENT_MISSING = "parent_missing"
DERIVED_MISSING = "derived_missing"

MOTHER_TYPES = (kb_meta.DOC_LAW, kb_meta.DOC_ADMIN, kb_meta.DOC_RULE)

# 派生文件排序：按序号数值，不是按字符编码。
# `sorted()` 直接排中文会得到「三、二、四」——看着像随手写的，不像系统输出的。
_ORD_EVAL = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
             "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12, "十三": 13,
             "十四": 14, "十五": 15}


def _kid_key(k: dict):
    return (_ORD_EVAL.get(k.get("ordinal") or "", 99), k.get("file") or "")


@dataclass
class Decision:
    kind: str = OK
    names: List[str] = field(default_factory=list)
    """涉及的法名（用户写法，用于话术）"""
    jurisdiction: str = ""
    """outside 时的规范化法域名"""
    gaps: List[dict] = field(default_factory=list)
    """parent_missing / derived_missing 的明细，供 declare 拼话术"""

    @property
    def blocks(self) -> bool:
        """要不要在检索前斩断。"""
        return self.kind in (OUTSIDE, ABSENT)


class KbMetaIndex:
    """库内文件的元数据索引。一次构建，进程内复用。

    从 `source_file` 清单现场派生（508 个文件名，微秒级），不依赖索引里
    是否已经回填了新字段——**回填失败也不影响判据**。已回填时优先用落库值，
    将来索引里有多个法域、或人工修正过类型时，以库里的为准。
    """

    def __init__(self, rows: Dict[str, dict]):
        self.rows = rows or {}
        self.by_stem: Dict[str, List[str]] = {}
        self.jurisdictions: set = set()
        self.by_parent: Dict[str, List[dict]] = {}
        self._rebuild()

    def _rebuild(self) -> None:
        for f, r in self.rows.items():
            stem = law_scope.law_stem(kb_meta.base_name(f))
            if not stem:
                continue
            self.by_stem.setdefault(stem, []).append(f)
            self.jurisdictions.add(r.get("jurisdiction") or "CN")
            parent = r.get("parent_law") or ""
            if parent:
                self.by_parent.setdefault(parent, []).append({
                    "file": f,
                    "doc_type": r.get("doc_type") or "",
                    "ordinal": r.get("derived_ordinal") or "",
                })

    # ---------------------------------------------------------------- 构建
    @classmethod
    def from_source_files(cls, files: Iterable[str]) -> "KbMetaIndex":
        return cls(kb_meta.build_rows(files))

    @classmethod
    def from_metadatas(cls, metadatas: Sequence[dict]) -> "KbMetaIndex":
        """优先用索引里已落库的字段；缺字段的文件现场派生（混合也支持）。"""
        rows: Dict[str, dict] = {}
        need_derive: List[str] = []
        for m in metadatas or []:
            f = str(m.get("source_file") or m.get("source") or "").split("/")[-1]
            if not f or f in rows:
                continue
            if m.get("doc_type"):
                rows[f] = {
                    "jurisdiction": m.get("jurisdiction") or "CN",
                    "doc_type": m.get("doc_type") or "",
                    "parent_law": m.get("parent_law") or "",
                    "derived_ordinal": m.get("derived_ordinal") or "",
                    "version_date": m.get("version_date") or "",
                }
            else:
                need_derive.append(f)
        if need_derive:
            rows.update(kb_meta.build_rows(need_derive))
        return cls(rows)

    # ---------------------------------------------------------------- 查询
    def lookup(self, name: str) -> List[str]:
        """这个名字命中了哪些文件。

        三档，逐步放宽：精确 → 以名字开头（实施条例）→ **双向包含**。

        第三档是回归修回来的：上一版只有前缀两档，比它要替代的
        `law_scope.missing_laws`（双向包含）更严，于是「最高人民法院关于适用
        民法典合同编通则若干问题的解释」被 `bare_law_names` 抽成
        「人民法院关于适用民法典合同编通则」后，既不是任何库内 stem 的前缀、
        也没有任何 stem 是它的前缀 → 判「未收录」直接拒答，而这份文件就在库里。
        旧逻辑放行、新逻辑拒答，属于重构引入的回归。

        只管**存在性**（有/没有），不管**范围收敛**——后者仍用双向前缀，
        否则「民法典」会把 16 份司法解释全圈进检索范围。
        """
        stem = law_scope.law_stem(name)
        if not stem:
            return []
        if stem in self.by_stem:
            return list(self.by_stem[stem])
        hits: List[str] = []
        for s, fs in self.by_stem.items():
            if s.startswith(stem) or stem.startswith(s):
                hits.extend(fs)
        if hits:
            return hits
        # 第三档：双向包含。名字被抽残（少了「最高」、多了「若干问题的」）时靠它兜。
        for s, fs in self.by_stem.items():
            if stem and (stem in s or s in stem):
                hits.extend(fs)
        return hits

    def self_hit(self, name: str) -> bool:
        """这份文件**自己**就在库里（stem 完全相等），与它是不是母法无关。

        派生文件 / 司法解释 / 修正决定的 `doc_type` 都不是母法类型，
        拿 `mother_files()` 判会把它们判成「只有子法、没有本体」，
        于是「问《传染病防治法实施办法》」会得到「知识库未收录《传染病防治法
        实施办法》」——而它就在库里，96 块。这是纯粹的类型误用。
        """
        stem = law_scope.law_stem(name)
        if not stem:
            return False
        return any(law_scope.law_stem(kb_meta.base_name(f)) == stem
                   for f in self.lookup(name))

    def mother_files(self, name: str) -> List[str]:
        """这个名字对应**母法级**文件（法律/行政法规/规章）。"""
        stem = law_scope.law_stem(name)
        return [f for f in self.lookup(name)
                if (self.rows.get(f, {}).get("doc_type") in MOTHER_TYPES)
                and law_scope.law_stem(kb_meta.base_name(f)) == stem]

    def derived_children(self, name: str) -> List[dict]:
        stem = law_scope.law_stem(name)
        return list(self.by_parent.get(stem, []))


def decide(query: str, raw_query: str = "", index: Optional[KbMetaIndex] = None) -> Decision:
    """检索前的闸。`outside` / `absent` 要斩断，其余继续。"""
    if index is None:
        return Decision()
    q = query or ""
    raw = raw_query or ""

    # ① 法域：识别在查询侧（词表），判断在索引侧（库里覆盖哪些法域）
    code, label = law_scope.detect_jurisdiction(raw or q)
    if code and code not in index.jurisdictions:
        logger.info(f"🌏 域外法域：{label}（知识库法域集合 {sorted(index.jurisdictions)}）")
        return Decision(kind=OUTSIDE, jurisdiction=label, names=[label])

    # ② 点名的法在不在
    explicit = law_scope.mentioned_laws(q) or law_scope.mentioned_laws(raw)
    names = list(explicit)
    bare = law_scope.bare_law_names(q)
    if not bare and raw and raw != q:
        bare = law_scope.bare_law_names(raw)
    for n in bare:
        # 书名号是显式指称，裸词在它内部切出来的都是碎片：
        # 「《传染病防治法实施办法》」还会被裸词扫出「传染病防治法」「实施办法」，
        # 前者会额外报一条「库里没有传染病防治法」，全是噪声。
        if any(n != e and n in e for e in explicit):
            continue
        if n not in names:
            names.append(n)
    if not names:
        return Decision()
    # 已经被「本体在库」覆盖的名字一并剔除（同上，避免长名放行、短名报缺）
    known = [n for n in names if index.self_hit(n)]
    if known:
        names = [n for n in names
                 if n in known or not any(n != k and n in k for k in known)]
    if not names:
        return Decision()

    # 用户点名的是母法的**配套文件**，而那份配套文件就在库
    # →「缺母法本体」不成立，不该报。
    # 例：「《公司法》司法解释（三）」抽出的显式法名是「公司法」，
    # 若只看 mother_files 会报「库里没有《公司法》」——但用户要的是解释（三），
    # 它在库。判据交给 derived_requests：序号/后缀能在库里对上就算满足。
    satisfied: set = set()
    for want in law_scope.derived_requests(raw or q):
        parent = law_scope.law_stem(want.get("parent") or "")
        if not parent:
            continue
        kids = index.derived_children(parent)
        if not kids:
            continue
        ordv = want.get("ordinal") or ""
        if ordv:
            if any(k.get("ordinal") == ordv for k in kids):
                satisfied.add(parent)
        else:
            suffix = want.get("suffix") or ""
            if suffix and any(suffix in k["file"] for k in kids):
                satisfied.add(parent)

    missing: List[str] = []
    gaps: List[dict] = []
    for n in names:
        hits = index.lookup(n)
        if not hits:
            missing.append(n)
            continue
        # 这个名字本身就在库（问的就是那份文件）→ 直接放行。
        # 必须在 mother_files 之前判：`传染病防治法实施办法` 是派生文件，
        # doc_type 不属于母法类型，mother_files 恒为空，会被误判成「缺本体」。
        if index.self_hit(n):
            continue
        if law_scope.law_stem(n) in satisfied:
            continue
        # 命中了，但只有子法：库里没有这部法本身，只有它的实施条例/细则
        if not index.mother_files(n):
            kids = index.derived_children(n)
            if kids:
                ordered = [k["file"] for k in sorted(kids, key=_kid_key)]
                gaps.append({"name": n, "kind": PARENT_MISSING,
                             "kids": ordered[:3], "n": len(ordered)})
    # 与旧逻辑同一条宽松原则：只要有一部对得上就不整题拒
    if missing and len(missing) == len(names):
        logger.info(f"📕 未收录点名法: {missing}")
        return Decision(kind=ABSENT, names=missing)
    return Decision(kind=OK, gaps=gaps)


def declare(query: str, raw_query: str = "", index: Optional[KbMetaIndex] = None) -> str:
    """检索后的声明前缀。返回空串表示不用声明。

    只做两件事：`derived_missing`（有母法没子法）与 `parent_missing`
    （有子法没母法）。两条都不拒答。
    """
    if index is None:
        return ""
    gaps: List[dict] = list(decide(query, raw_query, index).gaps)

    # 问的是派生文件（实施条例/细则/司法解释/带序号），库里只有母法
    raw = raw_query or query or ""
    for want in law_scope.derived_requests(raw):
        parent = law_scope.law_stem(want["parent"] or "")
        if not parent:
            continue
        kids = index.derived_children(parent)
        if want["ordinal"]:
            have_ord = {k["ordinal"] for k in kids
                        if k["doc_type"] == kb_meta.DOC_JUDICIAL and k["ordinal"]}
            if want["ordinal"] in have_ord:
                continue
            gaps.append({"name": want["name"], "kind": DERIVED_MISSING,
                         "parent": parent,
                         "have": sorted(have_ord, key=lambda o: _ORD_EVAL.get(o, 99))})
        else:
            suffix = want["suffix"]
            # `kids` 为空也要报：母法在库、派生文件一份都没有，正是最该声明的情形。
            if suffix and any(suffix in k["file"] for k in kids):
                continue
            gaps.append({"name": want["name"], "kind": DERIVED_MISSING,
                         "parent": parent, "have": []})

    if not gaps:
        return ""

    parts: List[str] = []
    for g in _dedup(gaps):
        if g["kind"] == PARENT_MISSING:
            kids = g["kids"]
            total = g.get("n") or len(kids)
            example = kb_meta.base_name(kids[0]) if kids else ""
            parts.append(
                f"【知识库未收录：{g['name']}】知识库里有 {total} 份与它配套的文件"
                f"（如{example}），但没有《{g['name']}》本身。下面引用的都是配套文件的相关条文，"
                f"与这部法本身的规定并不相同，回答时必须写明「知识库未收录你要的这部法，"
                f"以下是配套文件的规定」。"
            )
        else:
            parts.append(
                f"【知识库未收录：{g['name']}】以下是母法《{g['parent']}》的相关条文。"
                + (f"知识库里这一系列只有「{'、'.join(g['have'])}」，没有你要的那一份。"
                   if g.get("have") else "两份文件的条文并不相同，")
                + "回答时必须明确说明「知识库未收录你要的那份，以下是对应母法的规定」，"
                  "不要把母法条文说成是那份文件的规定。"
            )
    return "\n\n".join(parts) + "\n\n"


def banner(query: str, raw_query: str = "", index: Optional[KbMetaIndex] = None) -> str:
    """面向用户的**一句话**缺料声明，不含给模型的指令。

    为什么单独有一个函数：`declare()` 的文本是给模型看的（含"必须写明…"这类
    要求），直接推给用户很奇怪；而只靠模型复述又不稳——实测 D06 问《企业所得税
    法实施细则》，gap note 确实进了上下文，7B 仍然直接说"根据《企业所得税法实施
    条例》"就答了，声明一个字都没出现。

    所以声明改成**确定性前置**：生成之前由代码把这一句推给前端，再让模型续写
    正文。模型复述是加分项，不复述也不影响用户看到。
    """
    text = declare(query, raw_query, index)
    if not text:
        return ""
    names: List[str] = []
    for n in re.findall(r"【知识库未收录：([^】]+)】", text):
        n = (n or "").strip()
        if n and n not in names:
            names.append(n)
    if not names:
        return ""
    return f"【知识库未收录：{'、'.join(names)}】以下内容来自知识库中的配套/相近条文。\n\n"


def _dedup(gaps: List[dict]) -> List[dict]:
    seen, out = set(), []
    for g in gaps:
        key = (g["kind"], g["name"])
        if key in seen:
            continue
        seen.add(key)
        out.append(g)
    return out
