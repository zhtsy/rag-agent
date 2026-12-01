# -*- coding: utf-8 -*-
"""law_scope.py —— 「用户点名的这部法，库里到底有没有」。

为什么单开一个纯函数模块
───────────────────────
这件事看着像一行 `if`，但它决定的是**要不要拒答**，判错的代价不对称：

  · 该拒没拒 → 拿《招标投标法》的条文回答《计量法》的问题。用户看不出来，
    因为它长得像法条、还带着来源标注。这是最坏的一种错。
  · 不该拒却拒了 → 一个本可以答的问题变成"没有收录"。用户至少知道没答。

所以判据要能单独测。这里只做字符串归一与比对，不碰索引、不碰模型，
`tests/test_law_scope.py` 在纯 pytest 环境下就能跑。

真实场景（2026-11-12）
──────────────────────
`test_cases_pdf.json` 的 P03 问「《计量法》规定国家采用什么计量单位制？」。
《计量法》那份 PDF 的字体缺 ToUnicode 映射，抽出来全是 `/G21 /G22`，
而且没有内嵌位图（OCR 也无从下手），所以它**确实不在库里**。
但检索照样返回了 5 块《招标投标法》——里面也有"计量"二字，相关性门槛过得去。
答案于是"有出处、有分数、但不是问的那部法"。
"""

from __future__ import annotations

import re
from typing import Iterable, List

# 书名号里的法名。上限 40 字是为了不把「《关于修改〈…〉的决定》」这类长标题吞掉。
_LAW_REF = re.compile(r"《([^》]{2,40})》")

# 这些不是"一部法"，是立法文件/解释。库里按篇收录时它们往往并进母法，
# 拿它们去比对必然找不到，会造成误拒答。
_SKIP_MARKERS = ("决定", "修正案", "决议", "解释", "说明")


def law_stem(name: str) -> str:
    """归一成"可以互相包含比对"的短名。

    去掉国名前缀、空白、下划线、扩展名——《中华人民共和国专利法》、
    `专利法.pdf`、`民法典_合同编.md` 都要能和用户写的《专利法》《民法典》对上。
    """
    s = (name or "").strip()
    s = re.sub(r"\.(pdf|md|txt|docx)$", "", s, flags=re.I)
    s = s.replace("中华人民共和国", "")
    s = re.sub(r"[《》〈〉\s_\-·—]", "", s)
    return s


def mentioned_laws(query: str) -> List[str]:
    """问句里点名了哪几部法（去掉立法文件类标题）。"""
    out: List[str] = []
    for name in _LAW_REF.findall(query or ""):
        if any(m in name for m in _SKIP_MARKERS):
            continue
        name = name.strip()
        if name and name not in out:
            out.append(name)
    return out


def missing_laws(query: str, source_files: Iterable[str]) -> List[str]:
    """点名了、但库里一篇都没有的法。空列表表示"不用拒答"。

    两个"宁可放过"的出口，都是为了避免误拒答：
      · 问句里没有书名号 → 返回空（"专利法第三十六条"这种不带书名号的，
        交给既有链路处理，这里不擅自拦）；
      · 拿不到来源清单（索引没起来/读失败）→ 返回空。宁可让它去检索，
        也不要在索引异常时把所有问题都拒成"没有收录"。
    """
    names = mentioned_laws(query)
    if not names:
        return []
    stems = [law_stem(f) for f in source_files if f]
    stems = [s for s in stems if s]
    if not stems:
        return []

    missing = []
    for name in names:
        stem = law_stem(name)
        if not stem:
            continue
        # 双向包含：库里是「民法典合同编」，用户写「民法典」；或反之。
        if not any(stem in s or s in stem for s in stems):
            missing.append(name)
    # 只要有一部能对上就不拒——问了《专利法》和《商标法》，答复专利法那半也算答了。
    return missing if len(missing) == len(names) else []


# 用户可能点名的「派生文件」后缀。它们不是独立的法，但有独立文号与检索价值：
# 「劳动合同法实施条例」和「劳动合同法」是两份不同的规范性文件，条文也不一样。
_DERIVED_SUFFIXES = (
    "实施条例", "实施细则", "实施办法", "实施规定", "施行细则",
    "司法解释", "指导意见", "若干规定", "暂行规定", "暂行办法",
)

# 书名号外面跟着限定词的情况：「《公司法》司法解释（五）」「《民法典》侵权责任编的解释（二）」。
# 光看 `mentioned_laws`（只取书名号内）会把它当成"《公司法》"，于是缺口判不出来 ——
# 这是实测里最贵的一条：「解释（五）」库里没有，系统直接编出了（五）的内容。
_TAIL_QUALIFIER = re.compile(
    r"《([^》]{2,40})》\s*("
    r"司法解释\s*[（(][^）)]{1,8}[）)]"
    r"|[^，。？；、\s]{0,10}(?:实施条例|实施细则|实施办法|施行细则)"
    r")"
)

# 尾部的序号：司法解释（五）、解释(二)。判后缀之前要先剥掉，否则
# 「公司法司法解释（五）」对不上「司法解释」这个后缀。
_ORDINAL_TAIL = re.compile(r"[（(][一二三四五六七八九十百0-9]+[）)]$")


def _derived_names(query: str) -> List[str]:
    """问句里点名的派生文件名（含书名号外限定词），去掉重复。"""
    out: List[str] = []
    for m in _TAIL_QUALIFIER.finditer(query or ""):
        out.append((m.group(1) + m.group(2)).replace(" ", ""))
    for name in mentioned_laws(query):
        if any(name.endswith(s) for s in _DERIVED_SUFFIXES):
            out.append(name)
    return list(dict.fromkeys(out))


_NUM_CN = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
           "6": "六", "7": "七", "8": "八", "9": "九", "10": "十", "11": "十一",
           "12": "十二", "13": "十三", "14": "十四", "15": "十五"}


def derived_requests(query: str) -> List[dict]:
    """问句里点名的**派生文件**请求，拆成结构化字段。

    返回 `[{name, core, suffix, ordinal, parent}]`：
      · `name`  用户原话写法（话术要用）
      · `core`  去掉序号后的完整名（`公司法司法解释`）
      · `suffix`命中的派生后缀（`司法解释` / `实施条例` / `实施细则` / 空）
      · `ordinal`尾部序号（`五` / 空）
      · `parent` 母法 stem（`公司法`）

    这是 `derived_gap` 里那段「剥序号 → 剥后缀 → 取母法」的抽取部分，
    单独拿出来给 `law_gate` 用：判断换成查元数据，抽取逻辑仍然只此一份。
    """
    out: List[dict] = []
    for name in _derived_names(query):
        stem = law_stem(name)
        if not stem:
            continue
        m = _ORDINAL_TAIL.search(stem)
        raw_ord = re.sub(r"[（()）]", "", m.group(0)) if m else ""
        ordinal = _NUM_CN.get(raw_ord, raw_ord)
        core = _ORDINAL_TAIL.sub("", stem)
        suffix = next((s for s in _DERIVED_SUFFIXES if core.endswith(s)), "")
        if not suffix and not ordinal:
            continue
        parent = core[: -len(suffix)] if suffix else core
        item = {"name": name, "core": core, "suffix": suffix,
                "ordinal": ordinal, "parent": parent}
        if item not in out:
            out.append(item)
    return out


def derived_gap(query: str, source_files: Iterable[str]):
    """用户点名的是一份**派生文件**，而库里只有它的母法。

    返回 [(用户写的名字, 库里那份母法的文件名)]，空列表表示没有这种情况。

    为什么必须单独判（2026-11-26，40 条 OOD 实测暴露）
    ────────────────────────────────────────────────
    `scoped_sources` 用了双向前缀，注释里写明是**故意**的：
    「用户写《企业所得税法》时，企业所得税法实施条例也要纳入」——方向对。

    但反过来没人管：用户写《劳动合同法实施条例》时，前缀判据同样成立
    （`劳动合同法实施条例`.startswith(`劳动合同法`)），于是那部正法被当成
    「用户点名的法」，`missing_laws` 判「库里有」，检索照常进行，
    最后拿正法的条文理直气壮地回答实施条例的问题。

    实测后果：10 条近名法题里 9 条走了这条路，top1 分数 0.86~0.9998，
    其中「《公司法》司法解释（五）」直接编出了（五）的内容（库里只有二三四）。
    这类错误**相关性门槛完全无能为力**——它检索得又准又稳，只是答的不是那份文件。

    所以这里只做一件事：把「库里缺这份派生文件、但有母法」识别出来，
    交给上层在答案里声明。**不拒答**：母法的条文对用户仍然有用，
    直接拒掉等于因为「没有细则」就不告诉人家「法是怎么规定的」。
    """
    names = _derived_names(query)
    if not names:
        return []
    pairs = []
    for f in source_files or ():
        if not f:
            continue
        stem = law_stem(f)
        if stem:
            pairs.append((f, stem))
    if not pairs:
        return []

    gaps = []
    for name in names:
        stem = law_stem(name)
        if not stem:
            continue
        core = _ORDINAL_TAIL.sub("", stem)
        suffix = next((s for s in _DERIVED_SUFFIXES if core.endswith(s)), None)
        if not suffix:
            continue
        parent = core[: -len(suffix)]
        if not parent:
            continue

        # 库里到底有没有这份派生文件？分两种情况，不能混用同一条判据：
        #   · 带序号的（司法解释（三））→ 序号的写法很乱：用户写「司法解释（三）」，
        #     库里叫「若干问题的规定（三）」。所以只对账「母法名 + 同一序号」，
        #     否则《公司法》司法解释（三）会被误报成缺失（库里确实有）。
        #   · 不带序号的（实施条例 / 实施细则）→ 必须**完整名字**对得上。
        #     不能只看母法在不在——母法在恰恰是缺口的定义，用它会全部漏报。
        ordinal_m = _ORDINAL_TAIL.search(stem)
        ordinal = ordinal_m.group(0) if ordinal_m else None
        if ordinal:
            exists = any(
                parent in s and _ORDINAL_TAIL.search(s)
                and _ORDINAL_TAIL.search(s).group(0) == ordinal
                for _, s in pairs
            )
        else:
            exists = any(s == core for _, s in pairs)
        if exists:
            continue

        for f, s in pairs:
            # 母法必须精确相等或用户写法更细（合同编 / 物权编）
            if s == parent or s.startswith(parent):
                gaps.append((name, f))
                break
    return gaps


def scoped_sources(query: str, source_files: Iterable[str]) -> List[str]:
    """问句点名了库里**确实有**的法 → 返回这几部法的来源文件，用于收敛召回范围。

    空列表 = 不限定（问句没点名，或点名的法库里一篇都没有——后者由
    `missing_laws` 直接拒答，轮不到这里）。

    为什么需要它
    ────────────
    同一句「《某法》」原来只被用来判**有没有**（`missing_laws`），判完就丢掉了。
    于是「《劳动合同法》关于试用期的规定」这类问句（点名了法、但没有条号，
    走不了 `_exact_article_lookup`）仍然在 31,856 块里做全库检索，
    别的法只要出现"试用期"三个字就能挤进 top-5 —— 和 P03 那次
    「拿《招标投标法》回答《计量法》」是同一个失效模式，只是那次是法根本不存在，
    这次是法存在但没被当成范围。

    判据必须与 missing_laws 完全一致（law_stem + 双向包含），否则会出现
    "missing_laws 说库里有、scoped_sources 说不匹配"这种自相矛盾，
    表现为"既没拒答、又一块都检索不到"。

    注意双向包含的副作用是**故意保留**的：用户写《企业所得税法》时，
    `企业所得税法实施条例` 也会被纳入 —— 那正是该查的东西。
    """
    names = mentioned_laws(query)
    if not names:
        return []
    pairs = []
    for f in source_files or ():
        if not f:
            continue
        stem = law_stem(f)
        if stem:
            pairs.append((f, stem))
    if not pairs:
        return []

    hits: List[str] = []
    for name in names:
        stem = law_stem(name)
        if not stem:
            continue
        for f, fs in pairs:
            # 双向前缀，不是双向包含。
            #
            # 「包含」会把中间命中也算进来：`最高人民法院关于适用民法典侵权责任编
            # 的解释` 里确实有"民法典"三个字，但它不是民法典本身。实测《民法典》
            # 用包含判据会圈进 17 个文件（16 份司法解释），收敛等于没做；
            # 《企业所得税法》会圈进 `外商投资企业和外国企业所得税法实施细则`
            # —— 那部法 2008 年就废止了。前缀判据把这两类误匹配一起排除：
            #   · 相等          → 同一部法
            #   · 文件以用户开头 → 实施条例 / 实施细则 / 合同编 / 物权编
            #   · 用户以文件开头 → 用户写了更细的编名
            if f in hits:
                continue
            if fs == stem or fs.startswith(stem) or stem.startswith(fs):
                hits.append(f)
    return hits


# ----------------------------------------------------------------------
# 域外管辖区：库里只有中国大陆法规
# ----------------------------------------------------------------------
# 为什么需要这一层（2026-12-01，40 条 OOD 复盘）
# ──────────────────────────────────────────
# 有两道闸门，但中间有一段无人区：
#   · 名字闸 —— 只在**用户用书名号点名**时成立（见 missing_laws）；
#   · 分数闸 —— 只在分数很低时成立（0.15）。
# 「香港利得税标准税率」两头都不占：不带书名号，名字闸不触发；话题贴近中国税法，
# 分数闸也拦不住。这类问题的正确答案是「库里没有」，但系统会拿最像的条文硬答。
#
# 这一层只解决**其中一类**：问的是域外法本身。
# 它盖不住「境内但没收录」的问题（碳排放权交易、跨境电商），
# 那类要靠下游的证据自检，不能指望一张词表。
_OUTSIDE_MARKERS = (
    "香港", "澳门", "台湾", "欧盟", "美国", "英国", "日本", "韩国",
    "新加坡", "加拿大", "澳大利亚", "德国", "法国", "俄罗斯", "印度",
    "GDPR", "通用数据保护条例",
)

# 出现这些词说明问的是「域外主体在境内的义务」或「内地与特区的司法协助」——
# 后者库里**真有**（如「内地与香港特别行政区相互认可和执行民商事判决的安排」），
# 拦掉就是误杀。所以判据必须是「域外标识 且 没有境内视角」。
_DOMESTIC_MARKERS = (
    "内地", "境内", "国内", "我国", "大陆", "在华",
    "认可和执行", "司法协助", "相互委托", "税收安排", "税收协定", "避免双重征税",
)

# 规范写法：涉港涉澳涉台一律带「中国」前缀，不能当成独立管辖区。
# GDPR 的中文名归一成「欧盟」，否则回给用户的话会是「未收录通用数据保护条例的相关法规」，
# 听起来像库里应该有这部法、只是没录，实际上是整个法域都没有。
_CANON = {
    "香港": "中国香港", "澳门": "中国澳门", "台湾": "中国台湾",
    "通用数据保护条例": "欧盟",
}

# 邻近判据用的法律词：问的是「域外的那部法」，不是「域外发生的事」。
# 「欧盟的GDPR…」是用英文缩写指法，也算，否则会被「欧盟」这个标识带偏。
_LEGAL_WORDS = (
    "法", "条例", "规定", "税", "法典", "规则", "办法", "细则",
    "解释", "合规", "监管", "处罚", "责任", "GDPR", "gdpr",
)


# 法域代码：判「库里有没有这个法域」要用代码，不能用中文名。
# 库里只有 CN，所以任何非 CN 代码都会在 index.jurisdictions 里查不到。
_JURISDICTION_CODE = {
    "香港": "HK", "澳门": "MO", "台湾": "TW",
    "欧盟": "EU", "美国": "US", "英国": "UK", "日本": "JP", "韩国": "KR",
    "新加坡": "SG", "加拿大": "CA", "澳大利亚": "AU", "德国": "DE",
    "法国": "FR", "俄罗斯": "RU", "印度": "IN",
    "GDPR": "EU", "通用数据保护条例": "EU",
}


def detect_jurisdiction(query: str):
    """问句点名的是哪个法域。返回 `(代码, 规范化中文名)`，空串表示没点名。

    判据（四条同时成立）：
      ① 出现域外标识；
      ② 没有任何境内视角的词；
      ③ 标识出现在问句前半段；
      ④ 标识**邻近出现法律词**（「美国专利法」算，「在美国上市」不算）。

    第 ④ 条是实测补上的：只判位置会把「这家公司在美国上市，公告里的关联交易
    怎么披露」判成域外问题——它问的是境内信息披露义务，库里答得出来。

    第 ④ 条不能省。索引有了 `jurisdiction` 字段之后，「库里有没有这个法域」
    变成一次集合查询，但**「这句话是不是在问那个法域的法」仍然只能在查询侧判**——
    元数据替代不了这一步，别以为加了字段就能删词表。
    """
    q = query or ""
    if not q.strip():
        return "", ""
    hit, pos = "", -1
    for m in _OUTSIDE_MARKERS:
        i = q.find(m)
        if i >= 0 and (pos < 0 or i < pos):
            hit, pos = m, i
    if not hit:
        return "", ""
    # 前半段：标识必须早于问句长度的 60%（短问句基本都满足）
    if pos > max(12, int(len(q) * 0.6)):
        return "", ""
    if any(d in q for d in _DOMESTIC_MARKERS):
        return "", ""
    # 邻近得有法律词才叫「问域外法」。GDPR / 通用数据保护条例 本身就是法名，豁免。
    if hit not in ("GDPR", "通用数据保护条例"):
        window = q[max(0, pos - 4): pos + len(hit) + 6]
        if not any(w in window for w in _LEGAL_WORDS):
            return "", ""
    code = _JURISDICTION_CODE.get(hit, "")
    return code, _CANON.get(hit, hit)


def outside_jurisdiction(query: str) -> str:
    """问的是不是「域外法本身」。返回规范化后的标识，空串表示不拦。

    只做一件事：把「库里根本没有这个法域」说清楚，不判断具体条文有没有。
    识别逻辑在 `detect_jurisdiction`，这里只是保留旧签名（云端还是旧索引，
    `law_gate` 走 fallback 时要能直接调）。
    """
    return detect_jurisdiction(query)[1]


# ----------------------------------------------------------------------
# 不带书名号的法名
# ----------------------------------------------------------------------
# 为什么需要（2026-12-01）
# ────────────────────
# `mentioned_laws` 只认《》，而中文里「计量法第三十六条」「信托法怎么规定」
# 本来就是完整指称，没人会写书名号。结果是这类问题连「库里有没有这部法」
# 都判不了，只能靠检索分数——而近名法（库里只有母法、用户问实施条例）
# 的分数能到 0.99，两道闸一起失效。
#
# 这里补的是**识别**，判「有没有」仍然用 `missing_laws` 的同一套 law_stem 判据，
# 免得出现「名字闸说没有、作用域闸说有」这种自相矛盾。
_LAW_TAILS = (
    "暂行条例", "实施条例", "管理条例", "实施细则", "暂行办法", "暂行规定",
    "条例", "规定", "办法", "细则", "法典", "通则", "法",
)

# 泛指，不是具体法名。命中它们不代表用户在点某一部法，判缺料就是误杀。
_GENERIC_NAMES = (
    "法律法规", "行政法规", "地方性法规", "规范性文件", "规章制度", "司法解释",
    "本条例", "本法", "该法", "此法", "上述规定", "相关规定", "有关规定",
    "这个规定", "这一规定", "我国法律", "现行法律", "法律规定", "政策规定",
)

_LEAD_FILLERS = ("根据", "依照", "按照", "依据", "关于", "对于", "有关", "详见",
                 "参见", "以及", "和", "与", "及", "等", "在", "按")

# 这些字开头的是代词、指示词或结构助词，不是专名（「这个方法」「的正确做法」）
_PRONOUN_HEADS = "这那该本此上下各某其的"

# 前缀里出现这些字，说明它是一句问话的碎片，不是法名。
# 实测反例：「哪部法律规定」「第五百一十条的规定」「是怎么规定」「有哪些新规定」
# ——「规定」这个后缀在口语里太常见，不排除这些就全是误杀。
_FUNC_CHARS = "的是有哪怎什如何些吗呢"


def _is_cn(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fa5"


def bare_law_names(query: str) -> List[str]:
    """问句里**不带书名号**的法名候选（「计量法」「增值税暂行条例」）。

    只做识别，不判有没有。长后缀优先并占位，避免「增值税暂行条例」
    再被「条例」切出一个「值税暂行条例」。

    四条防误切规则，每条都对应一个实测反例：
      · 前缀扫描遇到已占用的字就停 —— 否则「增值税暂行条例**规定**的税率」
        会多切出一个「增值税暂行条例规定」；
      · 前缀为空也占位 —— 否则「法律法规」的第二个「法」会切出「法律法」；
      · 前缀以代词开头就丢 —— 「**这个**方法」不是法名；
      · 前缀不能再含后缀里的字 —— 「法律法」的「法律」含「法」，是拼接错误。
    """
    q = query or ""
    if not q.strip():
        return []
    taken = [False] * len(q)
    out: List[str] = []
    for tail in _LAW_TAILS:
        for m in re.finditer(re.escape(tail), q):
            i, j0 = m.start(), m.end()
            if any(taken[i:j0]):
                continue
            j = i
            while j > 0 and _is_cn(q[j - 1]) and not taken[j - 1] and i - j < 14:
                j -= 1
            pre = q[j:i]
            for f in _LEAD_FILLERS:
                if pre.startswith(f) and len(pre) >= len(f) + 1:
                    pre = pre[len(f):]
                    break
            # 前缀至少 2 字：「方法」「做法」这类两字词就此排除
            if len(pre) < 2:
                continue
            if pre[0] in _PRONOUN_HEADS:
                continue
            if any(ch in pre for ch in _FUNC_CHARS):
                continue
            if any(ch in pre for ch in tail):
                continue
            # 前缀本身已经是完整法名（「信托法」+「规定」）时不要再拼一层。
            # 不排掉就会产出「信托法规定」这种不存在的法名，缺料声明直接露馅。
            if any(pre.endswith(t) for t in _LAW_TAILS):
                continue
            cand = pre + tail
            if cand in _GENERIC_NAMES:
                continue
            # 只有**通过全部过滤**的候选才占位。占位放在前面会让一个被否掉的
            # 候选把同一段文字里的正确候选挤掉：实测「计量法第三十六条是怎么规定」
            # 先被「规定」切出「计量法第三十六条是」（含「是」，本就该丢），
            # 它一占位，后面正确的「计量法」就再也切不出来了。
            for k in range(j, j0):
                taken[k] = True
            if cand not in out:
                out.append(cand)
    # 「信托法规定」是被「规定」这个后缀多切出来的，它已经包含了完整的「信托法」，
    # 留着会让缺料声明里出现一个不存在的法名。长的候选若以短的为前缀，丢掉长的。
    return [c for c in out if not any(o != c and c.startswith(o) for o in out)]


def missing_bare_laws(query: str, source_files: Iterable[str]) -> List[str]:
    """不带书名号、且库里一部都没有的法名。空列表表示「别拦」。

    与 `missing_laws` 的分工：那个处理书名号（用户明确引用），这个处理裸词。
    两者判据相同（law_stem + 双向包含），并且都遵守同一条宽松原则：
    **只要有一部能对上就不拒**——问了《专利法》和《计量法》，答上专利法那半也算答了，
    为此整题拒掉是更坏的错。用「包含」而不是「前缀」也是同理，宁可放过。
    """
    names = bare_law_names(query)
    if not names:
        return []
    stems = [law_stem(f) for f in source_files if f]
    stems = [s for s in stems if s]
    if not stems:
        return []
    missing = []
    for name in names:
        stem = law_stem(name)
        if not stem:
            continue
        if not any(stem in s or s in stem for s in stems):
            missing.append(name)
    return missing if len(missing) == len(names) else []
