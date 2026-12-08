# -*- coding: utf-8 -*-
"""
main1.py —— FastAPI 后端（SSE 流式 + 数据飞轮反馈采集）

关键点：
1. StreamingResponse + text/event-stream
2. headers 必须带 X-Accel-Buffering: no / Cache-Control: no-cache（否则反代会攒包）
3. 每次 yield 之后 await asyncio.sleep(0.01)，主动让出事件循环，逼 uvicorn 立刻下发
4. 【数据飞轮】/feedback 接口把点赞/踩 + 问题 + 回答 + ★检索上下文 落盘为 feedback_log.jsonl
5. 【证据链】/chat/stream 的收尾帧额外下发 contexts（原始文档块），前端随 👎 一起回传，
   离线归因脚本靠它做"事实比对"，而不是靠猜。

关于 /feedback 的线程安全：
    uvicorn 是多 worker/多协程的，append 写文件如果并发打开同一文件仍可能交错。
    这里用 threading.Lock 串行化写入 + 以 "a" 模式追加，保证"一行就是一条合法 JSON"。
    文件 IO 很轻（几 KB/次），但为了不阻塞事件循环，放进 asyncio.to_thread 里跑。
"""

import os
import json
import time
import uuid
import asyncio
import secrets
import threading
import traceback
from pathlib import Path
from datetime import datetime
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from loguru import logger

from rag_agent import (
    stream_conversation,
    aget_session_meta,
    finalize_turn,
    search_knowledge_base,
    KB_INFO,
)
from memory_context import resolve_session_id
from api_auth import api_key as _configured_api_key
from answer_guard import completeness_supplement
import evidence as _evidence   # 检索字符串 → 结构化证据；/search 与 MCP 共用，零依赖可单测
import obs as _obs   # 请求级 request_id + 分阶段耗时，收尾打一行 JSON（见 obs.py）
import law_graph as _law_graph             # 条文引用图；/health 只读它的状态
import retrieval_cache as _retrieval_cache   # 检索结果缓存；/health 暴露它的统计
import redis_checkpoint as _ckpt             # 检查点后端（redis / memory）；/health 暴露当前用的是哪个
import auth                      # 密码哈希 / 令牌签名 / 登录限流（纯标准库，见 auth.py）
import app_store                 # 用户与对话归档（SQLite，见 app_store.py 的"为什么另起一张库"）
import retrieval_policy as _rp   # 检索参数的唯一口径：窗口/门槛/top-k 与运行期从这里同源读取

# 注意：import rag_agent 会加载重排模型，终端里看到 Loading weights 是正常的


# =====================================================================
# 0. 常量 / 路径
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent          # 项目根目录（不管从哪个 cwd 启动都稳）
FEEDBACK_LOG_PATH = BASE_DIR / "feedback_log.jsonl"  # 飞轮原始数据（JSONL，追加写）

# 单条反馈的字符上限，防止有人粘贴一整本书把日志撑爆
MAX_QUESTION_CHARS = 4000
MAX_ANSWER_CHARS = 20000
MAX_COMMENT_CHARS = 2000
# 上下文的体积上限：块数 + 单块字符 + 总字符，三重限制，防止日志文件爆炸
MAX_CONTEXTS = 12
MAX_CONTEXT_CHARS = 3000
MAX_CONTEXTS_TOTAL_CHARS = 24000

# 写文件的全局锁：同一个进程内串行化 append，避免多协程同时写导致半行 JSON
_FEEDBACK_WRITE_LOCK = threading.Lock()

# ---------------------------------------------------------------- 并发闸门
# 为什么需要：PERF.md 实测（2 vCPU 突发性能型）饱和点在**并发 4**，再往上
# 吞吐不再增长、只是排队变长——而 rerank 是唯一随并发恶化的一段（929ms → 1848ms），
# 因为它是纯 CPU、和 LLM 的 I/O 等待抢不到同一份资源。
# 没有上限时，8 个并发请求会让每一个都变慢，第 9 个依然全速挤进来，
# 最后所有人一起等，P95 一路涨到不可用。
#
# 策略：**快速失败而不是无限排队**。超过上限就短暂等一会，等不到就回 429，
# 让调用方 5 秒后重试——这比让用户干等 40 秒拿到答案更有用。
# 上限默认 4 = 实测饱和点；机器换成非突发型可以调大，改 RAG_MAX_CONCURRENT。
MAX_CONCURRENT_STREAMS = max(1, int(os.environ.get("RAG_MAX_CONCURRENT", "4")))
# 排队等待预算（秒）。超过就 429：等 8 秒还没轮到，说明已经过载。
MAX_QUEUE_WAIT_S = max(0.0, float(os.environ.get("RAG_QUEUE_WAIT", "8")))

# 信号量延迟到首次使用才创建：asyncio 原语要绑定到**正在运行的事件循环**，
# 在模块导入期创建（那时还没有 loop）在部分 Python 版本上会绑定错 loop。
_STREAM_SLOTS: Optional[asyncio.Semaphore] = None
_INFLIGHT = 0           # 仅供观测：当前正在流式输出的请求数

# ---- /search 自己的闸门（与流式名额分开）----
# 为什么不复用流式名额：/search 是纯 CPU（rerank），和流式请求抢的是同两个核。
# 借流式的名额会让批量的检索任务占满通道，把正在等答案的用户挤成 429。
# 默认 2 = 这台机器（2 vCPU）的物理上限：再多也只是互相拖慢，
# 而吞吐不会增加——和 RAG_MAX_CONCURRENT 取 4 是同一个饱和点推导。
MAX_SEARCH_CONCURRENT = max(1, int(os.environ.get("RAG_MAX_SEARCH_CONCURRENT", "2")))
_SEARCH_SLOTS: Optional[asyncio.Semaphore] = None


def _search_slots() -> asyncio.Semaphore:
    global _SEARCH_SLOTS
    if _SEARCH_SLOTS is None:
        _SEARCH_SLOTS = asyncio.Semaphore(MAX_SEARCH_CONCURRENT)
    return _SEARCH_SLOTS


def _slots() -> asyncio.Semaphore:
    global _STREAM_SLOTS
    if _STREAM_SLOTS is None:
        _STREAM_SLOTS = asyncio.Semaphore(MAX_CONCURRENT_STREAMS)
    return _STREAM_SLOTS


def _release_stream_slot() -> None:
    """归还一个并发名额。必须是幂等的——生成器可能在多路径上关闭。"""
    global _INFLIGHT
    _INFLIGHT = max(0, _INFLIGHT - 1)
    sem = _STREAM_SLOTS
    if sem is not None:
        sem.release()


app = FastAPI(
    title="本地 RAG Agent API",
    description="基于 LangGraph + Qwen2.5 的本地知识库问答系统（真流式）",
    version="2.3.0",
)


async def _warm_local_model() -> None:
    """启动后在后台把本地生成模型拉进显存（只在 hybrid 档需要）。

    为什么值得单独做：Ollama 是懒加载的，进程起来了模型还没在显存里。第一个
    提问的人要替所有人付这 10 秒（实测首字 9.6s vs 热态 2.1s），而这 10 秒
    跟他的问题毫无关系。挪到启动阶段，用户就感觉不到了。

    失败不致命：预热只是提前加载；真失败了，第一次真实请求会自己加载。
    所以这里只 warning，绝不让启动失败。
    """
    if (os.getenv("RAG_LLM_PROVIDER") or "").strip().lower() != "hybrid":
        return

    def _call() -> float:
        import urllib.request
        base = (
            os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ).strip().rstrip("/")
        model = (os.getenv("RAG_LOCAL_LLM_MODEL") or "qwen2.5:7b").strip()
        # prompt 必须接近真实长度：只发一句"你好"，prefill 只要几毫秒，
        # 第一问仍要独自承担 1.9k token 的 prefill（实测 15.7s）；
        # 用 ~1500 字的假证据，把这一步也挪到启动阶段。
        warm = "【资料1】" + "劳动合同法第十九条　试用期最长不得超过六个月。" * 46
        body = json.dumps({
            "model": model,
            "prompt": warm,
            "stream": False,
            "keep_alive": os.getenv("RAG_LOCAL_KEEP_ALIVE") or "30m",
            # num_ctx 必须与生产一致：Ollama 把它算进"模型加载参数"，
            # 变了就会重载整个模型（实测首次请求多花 ~12s）。
            "options": {"num_predict": 1,
                        "num_ctx": int(os.getenv("RAG_LOCAL_NUM_CTX") or 4096)},
        }).encode()
        req = urllib.request.Request(
            base + "/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        began = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp.read()
        return time.perf_counter() - began

    async def _run() -> None:
        # 先预热"图 + Redis 检查点"：进程起来后第一个请求还要花约 4s 做
        # 图编译与 checkpointer 首次连接（这段时间日志里一行都没有，最难查）。
        # 法名门禁索引首次构建要扫全库元数据（496 文件 / 32,492 块，实测 2.7s）
        try:
            from rag_agent import _meta_index
            await asyncio.to_thread(_meta_index)
            logger.info("🔥 法名门禁索引预热完成")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 门禁索引预热失败（不影响服务）: {type(e).__name__}: {e}")
        try:
            from rag_agent import app as _graph, _seed_messages
            await _seed_messages("warmup-probe")
            await _graph.aget_state({"configurable": {"thread_id": "warmup-probe"}})
            logger.info("🔥 图与检查点预热完成")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 图预热失败（不影响服务）: {type(e).__name__}: {e}")
        try:
            cost = await asyncio.to_thread(_call)
            logger.info(f"🔥 本地模型预热完成（{cost:.1f}s），首问不必再等加载")
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"⚠️ 本地模型预热失败（不影响服务，首问会自行加载）: "
                f"{type(e).__name__}: {e}"
            )

    asyncio.create_task(_run())


app.on_event("startup")(_warm_local_model)   # FastAPI 0.141 移除了 add_event_handler


def _log_effective_config() -> None:
    """启动时把**实际生效**的检索参数喊出来，一行。

    为什么非打不可
    ──────────────
    这个仓库吃过两次「改了没反应」，两次都不是写错代码：

      ① `.env` 里用旧名 `RAG_RERANK_CANDIDATES` 把窗口钉在 12，改代码默认值等于没改；
      ② 改完 .py 没重启进程，跑的还是老的那份内存镜像。

    两次的共同点是：**从进程外面看不出它到底用了什么值**。正常人验证的手法是
    "我看了一眼代码"——但代码说的是默认值，不是生效值。这行日志让进程自己交代。

    面试被问「你怎么确认改对了」，答案是指这行日志，不是指代码。

    为什么不用 logger.debug：级别一调就看不见了。这行的信息量值得 info。
    """
    cfg = _rp.effective_config()
    ck = _ckpt.describe_state()
    scoped_k = (os.environ.get("RAG_SCOPED_K") or "").strip() or "15"
    logger.info(
        f"⚙️ 生效配置｜窗口={cfg['rerank_window']}（来源：{cfg['window_source']}）"
        f"｜相关门槛={cfg['min_relevant']}｜top_k={cfg['top_k']}"
        f"｜普通k=10 / 点名k={scoped_k}"
        f"｜关键词加成={cfg['keyword_boost']}"
        f"｜缓存={'on' if _retrieval_cache.enabled() else 'off'}"
        f"｜检查点={ck.get('backend', '?')}"
    )
    # 第二条：只在真有问题时喊。启动日志里"安静"本身就是一种信息。
    if "旧名" in str(cfg["window_source"]):
        logger.warning(
            f"⚠️ 窗口仍由旧名 {_rp.ENV_WINDOW_LEGACY} 提供，建议改名为 {_rp.ENV_WINDOW}"
        )
    if ck.get("backend") != "redis":
        logger.warning(
            f"⚠️ 检查点未落到 Redis（{ck.get('reason') or '未知原因'}）："
            f"多轮只能靠进程内 saver，重启即断，之后靠 MySQL 回填最近几轮。"
        )


# 模块级调用：`uvicorn main1:app` 时也执行（云端就是这么起的），不依赖 __main__ 块。
_log_effective_config()

# 允许跨域：Streamlit 走的是服务端 requests，本来不需要；
# 但如果你以后想用纯前端页面 / 浏览器直接调 /feedback，就不会被 CORS 挡住。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # 内网自用；对外暴露时请改成具体域名
    allow_credentials=False,   # allow_origins=["*"] 时必须为 False
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# 0.5 前端静态页（web/）
# =====================================================================
# 挂在 /ui 而不是 /：`/` 现在返回 JSON（探活脚本、部分调用方依赖它），
# 换成页面等于静默改变一个已有接口的语义。多一个 /ui 前缀的成本，远小于这个风险。
WEB_DIR = BASE_DIR / "web"
if WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="ui")


@app.get("/app", include_in_schema=False)
def _app_redirect():
    """给人用的短地址：/app → /ui/。"""
    return RedirectResponse(url="/ui/")


# =====================================================================
# 1. 请求/响应模型
# =====================================================================
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_session"
    # 登录用户走这个字段指定"这条消息记到哪个会话"。不传就新建一个。
    # 传了别人的会话 id 会被 404 挡住（见 app_store.own_conversation 的注释：
    # 不存在与无权访问返回同一个结果，避免用状态码反推别人的会话是否存在）。
    conversation_id: Optional[str] = Field(
        default=None,
        description="登录用户的目标会话；不传则自动新建。未登录时忽略。",
    )
    # 保留字段用于 chat_sessions 的归属记录（谁用过这个会话）。
    # 跨会话长期记忆已撤掉，传了也不会注入任何画像——理由见 memory_store 文件头。
    user_id: Optional[str] = Field(
        default=None,
        description="可选的用户标识，仅用于会话归属记录；不影响回答。",
    )


class SearchRequest(BaseModel):
    """纯检索请求体。

    query 必须自包含：检索层不做指代消解（那是对话链路的职责），
    所以"他住在哪"在这里查不到东西，调用方要先把"他"换成实体名。
    """
    query: str
    top_k: int = Field(
        default=5, ge=1, le=20,
        description="最多返回几条证据。只能往下截——上游选块数量由检索策略决定，"
                    "要 20 条也只给得到实际选出来的那几条。",
    )


class FeedbackRequest(BaseModel):
    """前端点👍/👎时提交的反馈体。

    必填 4 个字段（题目要求）；后面几个是可选的"增强字段"，
    前端传了就一起落盘，不传完全不影响——这样接口对老前端是向后兼容的。
    """
    session_id: Optional[str] = "default_session"
    question: str = Field(..., description="用户当时提的问题（原样，不要清洗）")
    answer: str = Field(..., description="系统给出的完整回答")
    feedback: Literal["good", "bad"] = Field(..., description="只有 good / bad 两种")

    # ↓ 可选增强字段（便于离线归因时看到上下文）
    sources: Optional[List[str]] = Field(default=None, description="本轮命中的知识来源")
    contexts: Optional[List[str]] = Field(
        default=None,
        description="★ 本轮检索到的原始文档块（前端从 SSE 收尾帧里拿到后原样回传，归因脚本靠它做事实比对）",
    )
    confidence: Optional[float] = Field(default=None, description="后端给出的置信度")
    comment: Optional[str] = Field(default=None, description="用户补充文字说明（可以没有）")
    message_id: Optional[str] = Field(default=None, description="前端消息唯一 ID，用于去重")


# =====================================================================
# 2. 基础探活接口
# =====================================================================
@app.get("/")
def root():
    return {"message": "RAG Agent API is running", "status": "healthy"}


@app.get("/health")
def health():
    # 带上并发水位：光 status=ok 看不出"已经排满了"，
    # 而排满时接口依然是 200（还在服务），监控会以为一切正常。
    #
    # 也带上缓存统计。理由不是"顺便看看"，而是让**评测能自证**：
    # 跑分时如果 cache.enabled=true 且 hits>0，那份耗时就不代表冷路径，
    # 分数也只能整体信、不能拿去和"无缓存基线"比。
    return {
        "status": "ok",
        "inflight": _INFLIGHT,
        "limit": MAX_CONCURRENT_STREAMS,
        "cache": _retrieval_cache.get_cache().stats(),
        # 当前连的哪套索引、多少块。切实验索引后第一眼就该能看见，
        # 而不是"分数掉了 → 翻日志 → 才发现连错库"。
        "kb": KB_INFO,
        # 归档层是否真的在写。只报 status=ok 看不出"登录能用但历史一条没存"，
        # 这三个计数涨不涨，是那个问题的直接判据。
        "accounts": app_store.stats(),
        # 条文引用图（只读缓存状态，不会触发新查询）。loaded=false 意味着所有
        # 「某条被谁援引」类问题都拿不到图证据，而问答照常返回 200 ——
        # 这是一类**看起来一切正常**的静默故障，只能靠这个字段看出来。
        "law_graph": _law_graph.stats(),
        # 检查点后端。backend=memory 意味着"进程一重启，多轮上下文就断"，
        # 而接口依然一路 200 —— 和 law_graph.loaded=false 是同一类静默故障。
        "checkpointer": _ckpt.describe_state(),
    }


def _sse(payload: dict) -> str:
    """统一的 SSE 帧格式：data: {json}\n\n（必须两个换行，否则浏览器不会 flush）"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# =====================================================================
# 2.5 访问鉴权（只保护 /chat/stream）
# =====================================================================
def _presented_api_key(request: Request) -> str:
    """从请求头取密钥，两种写法都认：X-API-Key 优先，其次 Authorization: Bearer。"""
    value = (request.headers.get("x-api-key") or "").strip()
    if value:
        return value
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_api_key(request: Request) -> None:
    """`/chat/stream` 的鉴权依赖：密钥不对直接 401，**在加载任何模型/检索之前**短路。

    为什么 fail-closed（密钥没配置就 503，而不是"没配就放行"）：
    8000 端口是挂在公网上的，放行等于"配错一次 = 永久无鉴权"，而且没人会察觉。
    宁可明确报错、让人立刻发现配置问题。

    key 每次请求都重新读文件（见 api_auth），所以轮换密钥不需要重启服务。
    """
    expected = _configured_api_key()
    if not expected:
        logger.error("🔐 后端未配置访问密钥（.rag_api_key 为空或不可读），已拒绝 /chat/stream")
        raise HTTPException(status_code=503, detail="服务端未配置访问密钥")

    got = _presented_api_key(request)
    if not got or not secrets.compare_digest(got, expected):
        client = request.client.host if request.client else "unknown"
        logger.warning(f"🚫 拒绝未授权请求 from {client}（密钥缺失或错误）")
        raise HTTPException(
            status_code=401,
            detail="无效或缺失的访问令牌（请在请求头带上 X-API-Key）",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def require_chat_access(request: Request) -> None:
    """`/chat/stream` 的准入：**登录用户 或 持有 API-Key 的程序**，二者其一。

    为什么不是"只允许登录"：eval_system.py / MCP / 批处理脚本都只带 X-API-Key，
    一旦改成强制登录，67 条回归当场全挂。反过来只留 API-Key，浏览器就得把密钥
    写进前端 JS——等于把密钥公开。
    所以这里做双通道：**人走 Cookie，机器走 Key**。
    """
    if auth.user_from_request(request):
        return
    require_api_key(request)


# =====================================================================
# 2.6 账号体系：注册 / 登录 / 登出 / 当前用户
# =====================================================================
class RegisterRequest(BaseModel):
    username: str = Field(..., description="3~24 位：字母、数字、下划线、连字符或中文")
    password: str = Field(..., description="至少 8 位；服务端只存 scrypt 哈希")
    email: Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str


def _public_user(row: dict) -> dict:
    """对外只暴露公开字段。**pwd_hash 连哈希都不能出接口**——
    泄漏了就等于把离线爆破的原料送出去。
    """
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row.get("email"),
        "created_at": row.get("created_at"),
        "last_login": row.get("last_login"),
    }


def _set_auth_cookie(resp, token: str) -> None:
    resp.set_cookie(
        key=auth.COOKIE_NAME,
        value=token,
        max_age=auth.TOKEN_TTL,
        httponly=True,   # JS 读不到 → 一次 XSS 也偷不走令牌
        samesite="lax",  # 跨站发起的 POST 不带 Cookie，挡掉大部分 CSRF
        path="/",
        # secure=True  # ← 上线 HTTPS 时必须打开；本地 http 打开会导致 Cookie 不下发
    )


def _record_auth(kind: str, username: str, request: Request) -> None:
    """记一条鉴权事件，供管理员的通知程序轮询。

    **绝不影响主流程**：app_store.log_event 内部吞掉所有异常，
    这里再包一层是因为连 `request.headers` 读取都不该让登录失败。
    """
    try:
        ua = request.headers.get("user-agent", "")
        app_store.log_event(
            kind, username, auth.client_ip(request), auth.device_of(ua), ua)
    except Exception:  # noqa: BLE001
        pass


def require_user(request: Request) -> dict:
    """需要登录的接口用这个依赖。401 而不是 403：这是"没认证"，不是"没权限"。"""
    user = auth.user_from_request(request)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="未登录或登录已过期",
            headers={"WWW-Authenticate": "Cookie"},
        )
    return user


def allow_public_register() -> bool:
    """转发到 auth 模块：注册开关与口令/令牌同属鉴权策略，且那里测试不用加载模型。"""
    return auth.allow_public_register()


@app.get("/auth/config")
def auth_config():
    """前端据此决定要不要显示注册入口。不含任何账号信息，匿名可访问。"""
    return {"allow_register": allow_public_register()}


@app.post("/auth/register")
def auth_register(req: RegisterRequest, request: Request):
    """注册即登录：注册成功直接下发 Cookie，省掉一次跳转。

    注册接口**不做登录限流**（还没账号），但要防重名刷库：
    重名由数据库 UNIQUE 约束兜底，并发下也不会插进两个同名用户。
    """
    if not allow_public_register():
        raise HTTPException(
            status_code=403,
            detail="本站已关闭公开注册，请联系管理员开通账号",
        )

    username = (req.username or "").strip()
    err = auth.validate_credentials(username, req.password or "")
    if err:
        raise HTTPException(status_code=400, detail=err)

    try:
        row = app_store.create_user(
            username, auth.hash_password(req.password), (req.email or "").strip()
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None

    token, exp = auth.issue_token(row["id"])
    logger.info(f"👤 新用户注册：{username}")
    _record_auth("register", username, request)
    resp = JSONResponse({"user": _public_user(row), "expires_at": exp})
    _set_auth_cookie(resp, token)
    return resp


@app.post("/auth/login")
def auth_login(req: LoginRequest, request: Request):
    """登录。失败统一回"用户名或密码错误"，**不区分是哪一种**。

    区分了就等于送一个用户名枚举接口：先探测哪些用户名存在，再针对性爆破。
    代价是用户自己输错时看不到更精确的提示——这个代价是值得付的。
    """
    username = (req.username or "").strip()
    client = request.client.host if request.client else "unknown"
    key = f"{client}|{username}"

    wait = auth.login_blocked(key)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"尝试次数过多，请 {wait} 秒后再试",
            headers={"Retry-After": str(wait)},
        )

    row = app_store.get_user_by_name(username)
    if not row or not auth.verify_password(req.password or "", row["pwd_hash"]):
        auth.note_failure(key)
        _record_auth("login_fail", username, request)
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    auth.clear_failures(key)
    app_store.touch_login(row["id"])
    token, exp = auth.issue_token(row["id"])
    logger.info(f"🔑 登录成功：{username}")
    _record_auth("login", username, request)
    resp = JSONResponse({"user": _public_user(row), "expires_at": exp})
    _set_auth_cookie(resp, token)
    return resp


@app.post("/auth/logout")
def auth_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.COOKIE_NAME, path="/")
    return resp


@app.get("/auth/me")
def auth_me(user: dict = Depends(require_user)):
    return {"user": _public_user(user)}


@app.get("/admin/events")
def admin_events(since: int = 0, limit: int = 50,
                 _: None = Depends(require_api_key)):
    """管理员事件流：新注册 / 登录成功 / 登录失败。

    **必须带 X-API-Key**：8000 对公网开放，不鉴权就等于把"谁在用、从哪个 IP、
    什么设备"广播出去，比 /health 敏感得多。

    `since` 是游标（上次处理到的 id），配合轮询做增量拉取。
    额外返回 `latest` 是为了首次启动时对齐——否则会把历史事件当新的全弹一遍。
    """
    return {
        "items": app_store.list_events(since, limit),
        "latest": app_store.latest_event_id(),
    }


# =====================================================================
# 2.7 会话归档：列表 / 新建 / 改名 / 删除 / 取消息
# =====================================================================
# 这些接口全部要求登录，且**每条都过 own_conversation**——
# 只按 id 查不管归属，是这类功能最常见的越权漏洞（换个 id 就能读别人的对话）。
class ConversationCreate(BaseModel):
    title: Optional[str] = None


class ConversationRename(BaseModel):
    title: str


@app.get("/conversations")
def list_conversations(user: dict = Depends(require_user)):
    return {"items": app_store.list_conversations(user["id"])}


@app.post("/conversations")
def create_conversation(req: ConversationCreate, user: dict = Depends(require_user)):
    return app_store.create_conversation(user["id"], (req.title or "新对话").strip())


@app.get("/conversations/{cid}")
def get_conversation(cid: str, user: dict = Depends(require_user)):
    conv = app_store.own_conversation(cid, user["id"])
    if not conv:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"conversation": conv, "messages": app_store.list_messages(cid)}


@app.patch("/conversations/{cid}")
def rename_conversation(cid: str, req: ConversationRename,
                        user: dict = Depends(require_user)):
    if not app_store.rename_conversation(cid, user["id"], (req.title or "").strip()):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.delete("/conversations/{cid}")
def delete_conversation(cid: str, user: dict = Depends(require_user)):
    if not app_store.delete_conversation(cid, user["id"]):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


# =====================================================================
# 2.8 会话 ID 兜底（修"所有人共用一个 default_session"）
# =====================================================================
def _resolve_session_id(req_session_id: Optional[str], request: Request) -> str:
    """决定这次请求落到哪个会话（逻辑在 memory_context，可单测，见 tests/）。"""
    return resolve_session_id(
        req_session_id or "",
        client_host=request.client.host if request.client else "",
        user_agent=request.headers.get("user-agent", ""),
        forwarded_for=request.headers.get("x-forwarded-for", ""),
    )


# =====================================================================
# 3. 流式对话接口（完全保持原样，未做任何改动）
# =====================================================================
@app.post("/chat/stream", dependencies=[Depends(require_chat_access)])
async def chat_stream_endpoint(request: ChatRequest, http_request: Request):
    """
    流式接口（SSE）。

    鉴权：
      必须带 `X-API-Key: <密钥>`（或 `Authorization: Bearer <密钥>`）。
      密钥来源见 api_auth.py（优先环境变量 RAG_API_KEY，否则 .rag_api_key 文件）。
      校验发生在进入本函数之前：401 = 密钥缺失/错误，503 = 服务端没配密钥。

    帧协议：
      data: {"text": "..."}                        ← 正文增量
      data: {"text": "（补充：…）"}                 ← 完整性兜底追加（可能没有）
      data: {"sources": [...], "confidence": 0.9,  ← 收尾元信息
             "status": "answered", "contexts": [...]}
      data: [DONE]                                 ← 结束标记
      data: {"error": "..."}                       ← 异常

    confidence 语义（唯一口径，见 rag_agent._compute_confidence）：
      · null       本轮是拒答（知识库没有就明说），"置信度"这个量不适用
      · 0.0~1.0    本轮检索最相关那块证据的 rerank 分（越高越贴题）
      · 0.5        拿不到 rerank 分（无度量），不要当成"中等把握"来用
    拒答为什么是 null 而不是 0：0 会被读成"答砸了"，但正确拒答并没有答错。
    想知道"拒答得对不对"，看 status：
      · answered      有证据 + 正常作答
      · out_of_scope  检索没命中 + 拒答 → 知识库本来就没有，正常
      · missed        检索命中 + 拒答   → 漏答，要排查
      · ungrounded    检索没命中 + 硬答 → 无依据作答，幻觉风险
      · hedged        自认无据却给了具体数值 → 幻觉补偿，最隐蔽（猜对了看不出来）
    confidence 不是"答对的概率"，别拿它做业务判断；质量监控请用 /feedback 的 bad 率。

    并发保护：
      同时在跑的流式请求上限 `RAG_MAX_CONCURRENT`（默认 4，= 实测饱和点）。
      排满后最多等 `RAG_QUEUE_WAIT` 秒（默认 8），等不到直接回 **429**
      （带 `Retry-After: 5`），而不是让请求无限排队把 P95 拖到不可用。
    """
    # ---- 身份与会话归属 ----
    # 登录用户：会话 id 由归档层决定，并**同时作为记忆层的 session_id**——
    #   两边同一个 id，模型看到的上下文和用户打开历史看到的才是同一段对话。
    # 程序调用（持 API-Key）：沿用原来的匿名/客户端指纹兜底，不写归档。
    caller = auth.user_from_request(http_request)
    conv_id = (request.conversation_id or "").strip()
    title_hint = ""
    if caller:
        if conv_id:
            if not app_store.own_conversation(conv_id, caller["id"]):
                # 别人的会话与不存在的会话回同一个 404，不泄漏 id 是否存在
                raise HTTPException(status_code=404, detail="会话不存在")
        else:
            conv_id = app_store.create_conversation(
                caller["id"], (request.message or "")[:24] or "新对话"
            )["id"]
        session_id = conv_id
        user_id = caller["id"]
        title_hint = (request.message or "")[:24]
        app_store.append_message(conv_id, "user", request.message or "")
    else:
        session_id = _resolve_session_id(request.session_id, http_request)
        user_id = (request.user_id or "").strip()

    logger.info(
        f"📥 [stream] 收到请求(session={session_id[:8]}"
        f"{', user=' + user_id[:8] if user_id else ''}): {request.message}"
    )

    # ★ 请求级计时起点。在端点里 start()（而不是在生成器里），
    #   是因为 ContextVar 一旦在这条请求的上下文里设好，后面 create_task /
    #   线程池里的工具调用都自动继承——不用到处传参。
    trace = _obs.start(request.message)

    # ---- 并发闸门：先抢名额，抢不到就快速失败 ----
    # 放在 StreamingResponse 之前：一旦开始吐 header 就没法再改成 429 了。
    global _INFLIGHT
    wait_began = time.perf_counter()
    try:
        await asyncio.wait_for(_slots().acquire(), timeout=MAX_QUEUE_WAIT_S)
    except asyncio.TimeoutError:
        waited_ms = (time.perf_counter() - wait_began) * 1000
        trace.add("queue", waited_ms)
        _obs.finish(trace, error="overloaded", inflight=_INFLIGHT)
        logger.warning(
            f"🚦 并发已满（{_INFLIGHT}/{MAX_CONCURRENT_STREAMS}），"
            f"排队 {waited_ms:.0f}ms 仍未轮到，回 429"
        )
        return JSONResponse(
            status_code=429,
            content={
                "error": "服务繁忙，请稍后重试",
                "inflight": _INFLIGHT,
                "limit": MAX_CONCURRENT_STREAMS,
                "retry_after_s": 5,
            },
            headers={"Retry-After": "5"},
        )
    _INFLIGHT += 1
    queue_ms = (time.perf_counter() - wait_began) * 1000
    if queue_ms >= 50:
        # 只有真排过队才记：否则每次请求都多一个 0.3ms 的噪声阶段
        trace.add("queue", queue_ms)
        logger.info(f"⏳ 排队等待 {queue_ms:.0f}ms 才拿到并发名额")

    async def event_generator():
        # 先把响应头顶出去，避免浏览器/requests 等 header 时"卡住不动"
        yield ": connected\n\n"
        await asyncio.sleep(0.01)

        pieces: List[str] = []

        try:
            async for chunk in stream_conversation(request.message, session_id, user_id=user_id):
                if not chunk:
                    continue
                # 阶段事件（dict）不是答案正文：原样下发，不进 pieces、不落库
                if isinstance(chunk, dict):
                    yield _sse(chunk)
                    await asyncio.sleep(0.01)
                    continue
                pieces.append(chunk)
                yield _sse({"text": chunk})
                # 关键：主动让出事件循环，逼 Uvicorn 把这一帧立刻 write 出去
                await asyncio.sleep(0.01)

        except asyncio.CancelledError:
            logger.info("🔌 客户端已断开，流式响应终止")
            raise
        except Exception as e:
            logger.error(f"❌ 流式输出报错: {e}")
            logger.error(traceback.format_exc())
            _obs.finish(trace, error=type(e).__name__)
            yield _sse({"error": str(e)})
            await asyncio.sleep(0.01)
            return

        # ---- 收尾元信息（失败不影响正文）----
        meta = None
        try:
            meta = await aget_session_meta(session_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 读取收尾元信息失败: {e}")

        # ---- 完整性兜底：模型偶发丢掉原文限定成分（答"布丁"丢"仓鼠"）----
        # 不改写模型已吐出的正文，只在末尾补一句"来自检索原文"的说明。
        # 规则是确定性的（见 answer_guard.py），判错最多多一句原文事实，不会编造。
        extra = ""      # 先初始化：下面任何异常都不会让这里变成 NameError
        try:
            extra = completeness_supplement("".join(pieces), (meta or {}).get("contexts") or [])
            if extra:
                logger.info(f"🧩 完整性兜底追加：{extra}")
                yield _sse({"text": extra})
                await asyncio.sleep(0.01)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 完整性兜底失败（忽略）: {e}")

        try:
            if meta:
                yield _sse({
                    "sources": meta.get("sources", []),
                    # 可能是 None：本轮拒答时"置信度"不适用（见 rag_agent._compute_confidence）。
                    # 不要用 0.0 兜底——0 会被读成"系统答得很差"，而拒答本身可能是完全正确的。
                    "confidence": meta.get("confidence"),
                    # 本轮属于哪种情况，前端据此决定显示"置信度 x%"还是"知识库无相关内容"
                    "status": meta.get("status", "answered"),
                    # ★ 新增：把检索到的原始文档块一起下发。
                    #   前端会把它挂在这条消息上，用户点 👎 时原样回传，归因脚本才有"证据"可比。
                    "contexts": meta.get("contexts", []),
                    # ★ 分阶段耗时（毫秒）：前端可以展示"检索 0.5s / 生成 0.6s"，
                    #   离线评测也能据此算 P95——不用再单独维护一套埋点。
                    "timings": trace.snapshot(),
                    # ★ 置信度的构成（top_score / n_scores / abstained / number_check /
                    #   unsupported_numbers / faithfulness）+ 检索层最高原始分。
                    #   为什么必须下发分数：拒答时 confidence 是 None、sources 与 contexts
                    #   都被清空，外部只看到"知识库没有"，看不到它离门槛有多近。而标定
                    #   RAG_MIN_RELEVANT 要的恰恰是这个数——只统计"答出来的题"全是正例，
                    #   画不出分界线（2026-11-26 实测 40 条 OOD 时，30 条拒答题的分数全丢）。
                    #   top_score 与 retrieval_top1 在正常题上相等；落空时只有后者有值。
                    "signals": {
                        **meta.get("signals", {}),
                        "retrieval_top1": trace.notes.get("retrieval_top1"),
                    },
                })
                await asyncio.sleep(0.01)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 下发收尾元信息失败: {e}")

        # ---- 归档落库：同样必须在 [DONE] 之前 ----
        # 落的是"用户实际看到的全文"（pieces + 兜底补充），不是模型原始输出。
        # 否则下次打开历史会少一句，用户会以为记录被改过。
        if conv_id:
            app_store.append_message(
                conv_id, "assistant", "".join(pieces) + extra,
                sources=(meta or {}).get("sources"),
                contexts=(meta or {}).get("contexts"),
                confidence=(meta or {}).get("confidence"),
                status=(meta or {}).get("status", ""),
            )
            app_store.touch_conversation(conv_id, title_if_new=title_hint)

        # ---- 记忆落库：必须在 [DONE] 之前 ----
        # 踩过的坑：一开始放在 [DONE] 之后，结果前端收到 [DONE] 就关连接，
        # uvicorn 立刻取消这个生成器，yield 之后那几行**一次都没执行过**——
        # 表现是"对话正常、数据库永远空"，而且日志里一条错误都没有。
        # 这几步都是毫秒级（读一次 state + 两条 insert），放在这里不影响体感；
        # 真正耗时的用户事实抽取是后台任务，不在这条链路上。
        try:
            await finalize_turn(session_id, request.message, user_id=user_id, meta=meta)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"⚠️ 记忆收尾失败（不影响本轮回答）: {type(e).__name__}: {e}")

        # 一行 JSON 汇总本轮：{rid, total_ms, stages{decide/retrieve/rerank/llm}, ttft_ms, ...}
        # 打在这里而不是在 finally 里，是为了让 total_ms 覆盖到最后一次 yield。
        _obs.finish(trace)

        yield "data: [DONE]\n\n"
        await asyncio.sleep(0.01)

    async def guarded_stream():
        """包一层只为**归还并发名额**。

        不把 try/finally 塞进 event_generator 里，是因为它内部有多处 `return`
        （异常、客户端断开），逐条路径去补释放一定会漏。包在最外层，
        正常结束、抛异常、被取消、被 GC 关闭——四种关闭方式都会走到 finally。
        """
        try:
            async for piece in event_generator():
                yield piece
        finally:
            _release_stream_slot()

    return StreamingResponse(
        guarded_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# =====================================================================
# 3.5 纯检索接口 —— 只要证据，不要生成
# =====================================================================
# 为什么这件事值得一个独立端点，而不是让调用方去消费 /chat/stream：
#
#   1. **拿得到证据本身**。走过 /chat/stream 拿到的是"模型读完证据后的复述"，
#      而评测归因、MCP 工具、外部 agent 要的都是原始证据。从答案反推证据是不可能的。
#   2. **省一次 LLM 调用**。检索 1~4s，生成再叠 2~8s。批处理场景下这个差价是决定性的。
#   3. **不占流式名额**。它有自己的闸门（见 MAX_SEARCH_CONCURRENT），批量的检索
#      不会把正在等答案的用户挤成 429。
#
# 返回 kind 的四种取值（语义见 evidence.py 文件头）：
#   evidence / graph_answer / no_match / error
# 注意：**no_match 返回 200 而不是 404**。"知识库里没有这条"是正常的业务结果，
# 不是"资源不存在"。用 404 会诱导调用方去重试一个本来就该拒答的问题。
@app.post("/search", dependencies=[Depends(require_api_key)])
async def search_endpoint(request: SearchRequest):
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    if len(query) > MAX_QUESTION_CHARS:
        raise HTTPException(
            status_code=400, detail=f"query 过长（上限 {MAX_QUESTION_CHARS} 字符）"
        )

    began = time.perf_counter()
    try:
        await asyncio.wait_for(_search_slots().acquire(), timeout=MAX_QUEUE_WAIT_S)
    except asyncio.TimeoutError:
        logger.warning(f"🚦 [search] 检索通道已满，回 429")
        raise HTTPException(
            status_code=429,
            detail="检索繁忙，请稍后重试",
            headers={"Retry-After": "5"},
        )

    try:
        # 先探一次缓存，只为在响应里标出 cached。
        # 真正的读取仍是 search_knowledge_base 内部做的——这里不做拦截，
        # 是为了保住那层原有的 obs 埋点（cache=hit/miss）。
        cached = _retrieval_cache.lookup(query, query) is not None

        # 检索是同步的、且 rerank 吃满 CPU，必须挪到线程池，
        # 否则会把整个事件循环卡住——流式请求也会跟着停。
        text = await asyncio.to_thread(
            search_knowledge_base.invoke,
            {"query": query, "original_query": query},
        )
    finally:
        _search_slots().release()

    elapsed_ms = (time.perf_counter() - began) * 1000
    payload = _evidence.parse_retrieval(text)
    payload["hits"] = payload["hits"][: request.top_k]
    payload["query"] = query
    payload["cached"] = cached
    payload["elapsed_ms"] = round(elapsed_ms, 1)

    # raw 一并返回，不省这点带宽：
    # 解析逻辑一旦和上游拼装格式脱节（kind=text 就是信号），
    # 只有原文能定位问题。丢了 raw 就只能靠猜。
    logger.info(
        f"🔎 [search] {query!r} → {payload['kind']}，{len(payload['hits'])} 条，"
        f"{elapsed_ms:.0f}ms，cached={cached}"
    )
    return payload


# =====================================================================
# 4. 【新增】反馈接收接口 —— 数据飞轮的入口
# =====================================================================
def _append_feedback_line(record: dict) -> None:
    """把一条反馈以 JSONL 形式追加到文件末尾（同步函数，会在工作线程里被调用）。

    为什么用 "a" 追加模式：
        O_APPEND 语义下，单次 write 的偏移由内核保证在文件尾，
        再加上 _FEEDBACK_WRITE_LOCK，基本杜绝"两条 JSON 粘在同一行"。
    为什么 flush + fsync：
        飞轮数据丢了就白瞎了，落盘确认一下；量级只有每天几百条，开销可忽略。
    """
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)   # ensure_ascii=False：中文原样存，方便人肉看

    with _FEEDBACK_WRITE_LOCK:
        with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())   # 极端重视数据安全时可留；嫌慢可删掉这 2 行
            except OSError:
                pass


def _sanitize_contexts(contexts: Optional[List[str]]) -> List[str]:
    """上下文瘦身：限块数、限单块长度、限总长度。

    为什么要限：contexts 是原文，动辄几千字。不设上限的话，
    几百条反馈就能把 feedback_log.jsonl 撑到几百 MB，后面分析脚本读一次要几十秒。
    """
    if not contexts:
        return []

    out: List[str] = []
    used = 0
    for raw in contexts:
        if not isinstance(raw, str):
            raw = str(raw)
        text = raw.strip()
        if not text:
            continue
        text = text[:MAX_CONTEXT_CHARS]
        if used + len(text) > MAX_CONTEXTS_TOTAL_CHARS:
            break
        out.append(text)
        used += len(text)
        if len(out) >= MAX_CONTEXTS:
            break
    return out


def _read_feedback_stats() -> dict:
    """统计日志文件里的 good / bad 条数（坏行自动跳过），顺带统计"带证据"的覆盖率。"""
    if not FEEDBACK_LOG_PATH.exists():
        return {"total": 0, "good": 0, "bad": 0, "bad_with_context": 0}

    total = good = bad = bad_with_context = 0
    with FEEDBACK_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue          # 半行/脏行直接忽略，不要让统计接口 500
            total += 1
            if obj.get("feedback") == "good":
                good += 1
            elif obj.get("feedback") == "bad":
                bad += 1
                if obj.get("contexts"):
                    bad_with_context += 1
    return {"total": total, "good": good, "bad": bad, "bad_with_context": bad_with_context}


@app.post("/feedback", dependencies=[Depends(require_api_key)])
async def submit_feedback(req: FeedbackRequest):
    """接收前端点赞/踩，追加写入 feedback_log.jsonl。

    鉴权：与 /chat/stream 同一把钥匙（X-API-Key / Authorization: Bearer）。
    为什么不能匿名开放——这个接口会把 question + answer + contexts 原样落盘，
    匿名可达等于"任何人都能往你的数据飞轮里灌垃圾"，归因分析直接失真。

    请求示例：
        POST /feedback
        {
          "session_id": "uuid-xxx",
          "question": "RAG 的重排是怎么做的？",
          "answer": "……",
          "feedback": "bad",
          "contexts": ["【来源：ch3.md】\\n重排使用 bge-reranker……", "..."],
          "sources": ["ch3.md"],
          "confidence": 0.62,
          "message_id": "a1b2c3d4"
        }

    返回：
        {"ok": true, "feedback_id": "...", "saved_to": "feedback_log.jsonl"}
    """
    feedback_id = uuid.uuid4().hex
    contexts = _sanitize_contexts(req.contexts)

    record = {
        # ---- 核心字段（题目要求的 4 个）----
        "session_id": req.session_id or "default_session",
        "question": (req.question or "")[:MAX_QUESTION_CHARS],
        "answer": (req.answer or "")[:MAX_ANSWER_CHARS],
        "feedback": req.feedback,
        # ★ 证据字段：没有它，离线归因只能靠猜（全被判成"检索未命中"）
        "contexts": contexts,
        "contexts_count": len(contexts),
        # ---- 追踪字段：出问题时能对上号 ----
        "feedback_id": feedback_id,
        "message_id": req.message_id,
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        # ---- 可选上下文 ----
        "sources": req.sources or [],
        "confidence": req.confidence,
        "comment": (req.comment or "")[:MAX_COMMENT_CHARS] if req.comment else None,
    }

    try:
        # 文件 IO 放到线程池，避免阻塞事件循环（其他 SSE 连接不会被拖慢）
        await asyncio.to_thread(_append_feedback_line, record)
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ 反馈写入失败: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"反馈写入失败: {e}")

    logger.info(
        f"📝 收到反馈[{req.feedback}] session={record['session_id'][:8]} "
        f"id={feedback_id[:8]} contexts={len(contexts)} q={record['question'][:30]!r}"
    )
    return {
        "ok": True,
        "feedback_id": feedback_id,
        "saved_to": FEEDBACK_LOG_PATH.name,
    }


@app.get("/feedback/stats", dependencies=[Depends(require_api_key)])
async def feedback_stats():
    """【附赠】看一眼当前反馈分布，验证前端到底有没有写进来。

    例：curl -H "X-API-Key: <密钥>" http://127.0.0.1:8000/feedback/stats
    统计结果会暴露"哪些问题被踩了"，同样不适合匿名开放。
    """
    try:
        stats = await asyncio.to_thread(_read_feedback_stats)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"统计失败: {e}")

    bad = stats.get("bad", 0)
    total = stats.get("total", 0)
    with_ctx = stats.get("bad_with_context", 0)
    return {
        **stats,
        "bad_rate": round(bad / total, 4) if total else 0.0,
        # 证据覆盖率：bad 里有多少条带 contexts。低于 100% 说明还有老数据/前端没升级。
        "bad_context_coverage": round(with_ctx / bad, 4) if bad else 0.0,
        "log_path": str(FEEDBACK_LOG_PATH),
    }


# 注意：本端点必须定义在 require_api_key 之后。
# 装饰器在导入期就会求值，放前面会直接 NameError，表现为容器反复重启。
@app.post("/admin/cache/clear", dependencies=[Depends(require_api_key)])
def clear_retrieval_cache():
    """清空检索缓存。

    为什么值得一个端点：评测要测的是**模型自身的方差**。缓存开着时，
    同一批问题重复跑拿到的是同一份缓存答案，方差恒为 0 —— 测了等于没测。
    评测脚本在每一轮重复前调这里，才能拿到真实的冷路径分布。

    线上也用得上：改了检索策略想立刻生效，不必重启后端（重启要重载 1.2GB 模型）。
    """
    cache = _retrieval_cache.get_cache()
    before = cache.stats()
    cache.clear()
    return {"cleared": True, "before": before, "after": cache.stats()}


# ================= 启动代码 =================
if __name__ == "__main__":
    import uvicorn

    # 默认端口 8020：与 systemd 的 rag-backend.service、scripts/regress_law.sh、
    # eval_system/eval_tools/eval_ood 的 --base 默认值、README 全部对齐。
    # 历史上这里写死 8000（早期手搓入口的遗留），于是「右键 Run main1.py」会把服务
    # 起在 8000，而评测连 8020 失败——看起来像评测坏了，实际是端口漂移。
    # 云端容器用 `uvicorn main1:app --port 8000`（模块方式），__name__ 不等于
    # "__main__"，根本不进这个块，所以云端不受影响。
    _port = int(os.getenv("RAG_PORT") or 8020)
    logger.info(f"🚀 正在启动 FastAPI 服务...（port={_port}）")
    uvicorn.run(app, host="0.0.0.0", port=_port, log_level="info")
