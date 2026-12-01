"""域外管辖区判据 + 证据评估的补查上限。

为什么单独钉这一组（2026-12-01）
──────────────────────────────
40 条 OOD 复盘时发现两道闸门中间有一段无人区：
  · 名字闸（missing_laws）只认书名号——「香港利得税标准税率」不带《》，不触发；
  · 分数闸（0.15）只拦低分——这条话题贴近中国税法，分能到 0.9。
于是库里没有的法域，系统会拿最像的条文硬答。

这一组测试钉两件事：
  1. 域外标识必须能拦住，但「内地与香港司法协助」「香港公司在内地纳税」
     这类**库里有答案**的问法不能误伤；
  2. 补查之后仍判不够，不再无脑放行（否则补查换回来的还是一批近义词条）。
"""

import law_scope as ls
import assess_guard as ag


# ========== 该拦：问的是域外法本身 ==========

def test_foreign_tax_law_is_blocked():
    assert ls.outside_jurisdiction("香港利得税的标准税率是多少？") == "中国香港"


def test_foreign_patent_law_is_blocked():
    assert ls.outside_jurisdiction("美国专利法对软件专利怎么规定？") == "美国"


def test_gdpr_is_blocked_even_with_chinese_name():
    assert ls.outside_jurisdiction("欧盟的GDPR对数据出境有什么要求？") == "欧盟"
    assert ls.outside_jurisdiction("通用数据保护条例对企业有什么义务？") == "欧盟"


def test_taiwan_is_canonicalised_with_china_prefix():
    # 涉台表述必须带「中国」前缀，不能当独立管辖区
    assert ls.outside_jurisdiction("台湾地区的遗产税税率是多少？") == "中国台湾"


# ========== 不该拦：库里真有，或问的是境内义务 ==========

def test_judicial_assistance_with_hk_is_not_blocked():
    # 库里真实收着 4 份「内地与香港相互认可和执行」的安排，拦掉就是误杀
    q = "内地与香港特别行政区法院相互认可和执行民商事判决的安排有哪些内容？"
    assert ls.outside_jurisdiction(q) == ""


def test_hk_company_tax_in_mainland_is_not_blocked():
    assert ls.outside_jurisdiction("香港公司在内地提供劳务要交什么税？") == ""


def test_tax_treaty_is_not_blocked():
    assert ls.outside_jurisdiction("我国与新加坡的税收协定怎么规定常设机构？") == ""


def test_domestic_question_is_not_blocked():
    assert ls.outside_jurisdiction("增值税的基本税率是多少？") == ""
    assert ls.outside_jurisdiction("专利法第三十六条讲的是什么？") == ""


def test_mentioning_foreign_listing_is_not_a_foreign_law_question():
    # 「在美国上市」是顺带提及，问的是境内披露义务
    q = "这家公司在美国上市，公告里提到的关联交易怎么披露？"
    assert ls.outside_jurisdiction(q) == ""


def test_empty_query_is_safe():
    assert ls.outside_jurisdiction("") == ""
    assert ls.outside_jurisdiction(None) == ""


# ========== 补查上限 ==========

def test_assess_allows_one_supplement_then_must_stop():
    # 第一轮：可以补查
    skip, _ = ag.decide_skip(n_contexts=5, top_score=0.98, already_rounds=1, skip_at=1.01)
    assert skip is False
    # 补查之后一律放行——这条是「最多补一次」的唯一实现点，不要为了让证据评估
    # 多判一次而放宽它：实测放宽之后，正常题（「内地与香港判决安排有哪些内容」）
    # 被判定「不够」，多花两次模型调用，答案一个字没变。
    skip, reason = ag.decide_skip(n_contexts=5, top_score=0.98, already_rounds=2, skip_at=1.01)
    assert skip is True
    assert "已补查过" in reason


def test_assess_still_skips_when_no_evidence_or_too_low():
    assert ag.decide_skip(0, 0.9, 1)[0] is True
    assert ag.decide_skip(5, 0.05, 1)[0] is True


# ========== 不带书名号的法名 ==========

def test_bare_law_name_is_recognised():
    # 中文里「计量法第三十六条」本来就是完整指称，没人写书名号
    assert "计量法" in ls.bare_law_names("计量法第三十六条是怎么规定的？")
    assert "信托法" in ls.bare_law_names("信托法规定受托人有哪些义务？")


def test_long_suffix_wins_over_short_one():
    names = ls.bare_law_names("增值税暂行条例规定的税率有哪几档？")
    assert names == ["增值税暂行条例"]


def test_generic_phrases_are_not_law_names():
    # 这四条都是实测反例：原来「规定」「法」当后缀会切出这些假法名
    for q in ("哪部法律规定，发明专利的申请人请求实质审查的时候？",
              "《民法典》第五百一十条是怎么规定的？",
              "这个方法的正确做法是什么？",
              "法律法规对这类行为有什么要求？"):
        assert ls.bare_law_names(q) == [], q


def test_missing_bare_laws_needs_all_to_be_missing():
    files = ["专利法.md", "增值税暂行条例.md"]
    # 只有计量法缺 → 拒
    assert ls.missing_bare_laws("计量法第三十六条", files) == ["计量法"]
    # 专利法在库里 → 不拒（问了两部、答上一部也算答了）
    assert ls.missing_bare_laws("专利法和计量法分别怎么规定", files) == []
    # 都在库里 → 不拒
    assert ls.missing_bare_laws("专利法第三十六条", files) == []

