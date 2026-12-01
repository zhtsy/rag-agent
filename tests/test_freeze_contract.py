# -*- coding: utf-8 -*-
"""冻结契约测试：钉住 2026-12-01 修的五个点，防止有人（包括我）改回去。

这些都不是"功能测试"，而是"事故复现测试"——每一条都对应一次真实故障。
纯文本/AST 扫描 + 纯函数调用，不加载 chroma、不加载模型。
"""
import ast
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kb_meta
import law_gate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 与 test_law_gate.py 同一套假文件：有母法有细则、有母法无细则、有细则无母法
FILES = [
    "专利法.md",
    "专利法实施细则.md",
    "药品管理法实施条例.md",
    "劳动合同法.md",
    "最高人民法院关于适用《合同法》若干问题的解释（一）.md",
    "最高人民法院关于适用《合同法》若干问题的解释（二）.md",
    "企业所得税法.md",
    "企业所得税法实施条例.md",
]


def _idx():
    return law_gate.KbMetaIndex.from_source_files(FILES)


def _src(name: str) -> str:
    return io.open(os.path.join(ROOT, name), encoding="utf-8").read()


# ---------------------------------------------------------------- 缺料声明前置
def test_banner_for_parent_missing():
    """有子法没母法：问《药品管理法》，库里只有实施条例 → 必须有声明。"""
    q = "《药品管理法》第一百一十六条是怎么规定的？"
    b = law_gate.banner(q, q, _idx())
    assert b.startswith("【知识库未收录：药品管理法】"), b
    assert b.endswith("\n\n")


def test_banner_for_derived_missing():
    """有母法没子法：问《企业所得税法实施细则》，库里只有实施条例 → 必须有声明。"""
    q = "《企业所得税法实施细则》对业务招待费是怎么规定的？"
    b = law_gate.banner(q, q, _idx())
    assert "企业所得税法实施细则" in b, b


def test_banner_is_for_user_not_for_model():
    """banner 是给用户看的：不能带「回答时必须写明」这类给模型的指令。"""
    q = "《药品管理法》第一百一十六条是怎么规定的？"
    b = law_gate.banner(q, q, _idx())
    for bad in ("回答时必须", "必须写明", "不要把", "两份文件"):
        assert bad not in b, f"banner 里混进了给模型的指令：{bad}"


def test_banner_empty_when_file_exists():
    """问的文件就在库（专利法 + 实施细则都在）→ 不带任何声明。"""
    q = "《专利法实施细则》第五十条对职务发明是怎么规定的？"
    assert law_gate.banner(q, q, _idx()) == ""


def test_banner_and_declare_agree():
    """两个函数必须同进同退：declare 有内容时 banner 不能为空（否则用户看不到）。"""
    for q in [
        "《药品管理法》第一百一十六条是怎么规定的？",
        "《企业所得税法实施细则》对业务招待费是怎么规定的？",
        "《专利法》第三十六条是怎么规定的？",
    ]:
        d = law_gate.declare(q, q, _idx())
        b = law_gate.banner(q, q, _idx())
        assert bool(d) == bool(b), f"declare/banner 不一致：{q!r} declare={bool(d)} banner={bool(b)}"


def test_rag_agent_uses_banner_not_only_prompt():
    """生成阶段必须调用 law_gate.banner 做确定性前置。

    这条钉的是 B5：曾经只把声明拼进证据文本让 7B 复述，实测 D06 完全不提。
    如果有人把这段删掉、改回纯提示词，这个测试会红。
    """
    src = _src("rag_agent.py")
    assert "_law_gate.banner(" in src, "生成阶段没有调用 law_gate.banner，声明又变成概率了"
    assert "_gap_banner = _law_gate.banner(" in src.replace(" ", " ") or "_gap_banner = _law_gate.banner" in src


# ---------------------------------------------------------------- thread_id 隔离
def _func_src(src: str, name: str) -> str:
    """取某个顶层函数的源码段（AST 精确切，避免正则跨到相邻代码）。"""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"找不到函数 {name}")


def _func_code(src: str, name: str) -> str:
    """只取函数**代码体**（剥掉 docstring），避免注释里提到的旧写法被误判。"""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(
                getattr(body[0], "value", None), ast.Constant
            ) and isinstance(body[0].value.value, str):
                body = body[1:]
            return "\n".join(ast.get_source_segment(src, s) or "" for s in body)
    raise AssertionError(f"找不到函数 {name}")


def test_thread_id_has_no_default_fallback():
    """_thread_id_of 不许再兜底成固定的 "default"（会让不同请求共享上下文）。"""
    body = _func_code(_src("rag_agent.py"), "_thread_id_of")
    assert '"default"' not in body and "'default'" not in body, \
        "_thread_id_of 又出现了 'default' 兜底：所有异常请求会共享同一个会话键"
    assert "orphan-" in body, "_thread_id_of 应该退化为请求内唯一的孤立会话"


def test_push_token_rejects_empty_thread():
    """_push_token 必须拒绝空 thread_id，否则多个请求的 token 会串进同一个队列。"""
    body = _func_code(_src("rag_agent.py"), "_push_token")
    assert "if not text or not thread_id:" in body, \
        "_push_token 没有拒绝空 thread_id"


# ---------------------------------------------------------------- 观测不静默
def test_trace_file_key_is_unique():
    """.env 里 RAG_TRACE_FILE 只能出现一次。

    重复定义时 dotenv 取最后一个；写成空值会让 trace 静默不落盘，
    所有依赖 trace 的分析全成盲的（2026-12-01 真实事故）。
    """
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return                      # CI 里没有 .env，跳过
    txt = io.open(path, encoding="utf-8").read()
    keys = re.findall(r"^(RAG_TRACE_FILE)\s*=", txt, re.M)
    assert len(keys) <= 1, f".env 里 RAG_TRACE_FILE 定义了 {len(keys)} 次，dotenv 只保留最后一个"


def test_trace_file_has_value_in_example():
    """示例配置必须给出可用路径，不能留空（留空 = 照抄的人 trace 不落盘）。"""
    txt = _src(".env.example")
    m = re.search(r"^RAG_TRACE_FILE=(.*)$", txt, re.M)
    assert m and m.group(1).strip(), ".env.example 的 RAG_TRACE_FILE 是空值"


def test_obs_warns_when_path_missing():
    """trace 开了但路径为空时必须告警，不能静默只打 stdout。"""
    src = _src("obs.py")
    assert "_warn_once" in src and "RAG_TRACE_FILE 为空" in src


# ---------------------------------------------------------------- 决策失败不照答
def test_decide_failure_forces_retrieval():
    """工具决策异常时，法律类问题必须改为强制检索，不能直接生成。"""
    body = _func_src(_src("rag_agent.py"), "_run_tool_decision")
    assert "looks_legal" in body, "决策失败分支没有按法律性分流"
    assert "_forge_tool_call" in body, "决策失败分支没有构造强制检索请求"
    # 异常分支必须两条路都有出口，不能只剩 return None
    assert "return None" in body and "AIMessage(" in body
