# -*- coding: utf-8 -*-
"""redis_checkpoint.py —— LangGraph 的 Redis 持久化检查点。

为什么不 pip install langgraph-checkpoint-redis
──────────────────────────────────────────────
官方 saver 依赖 RedisJSON + RediSearch，要用 `redis/redis-stack` 镜像。为了存一个
几十 KB 的 checkpoint 去拉一个带搜索模块的镜像，在这台 3.6G 的机器上不划算；
RediSearch 的索引维护在「每轮写一次、99% 的时间只读最新一条」的场景里也是纯开销。
这里只用 string / hash / list 三种基础类型，redis >= 5 都能跑。

存了什么
────────
    lg:ids:{thread}:{ns}                 LIST   检查点 id，按写入顺序，尾部最新
    lg:ckpt:{thread}:{ns}:{cid}          HASH   c=检查点  m=元数据  p=父检查点
    lg:blob:{thread}:{ns}:{ch}:{ver}     STRING 通道值（同一版本只写一次）
    lg:writes:{thread}:{ns}:{cid}        HASH   中间结果，field=task_id\\x1f idx

为什么通道值（channel_values）要拆出来单独存
────────────────────────────────────────────
checkpoint 里只有 channel_versions（版本号），真正的值按版本寻址。同一版本会在
后续十几个检查点里被反复引用，跟着 checkpoint 一起存等于把同一段 messages 复制
十几遍；拆开之后每轮新增只多写一段，旧检查点只多一个 id。

三条纪律
────────
1. **连不上不许冒泡**。Redis 挂了系统必须还能答，只失去「跨进程续跑」。
   connect() 失败返回 InMemorySaver，并退避 60 秒不再重试（否则每轮都卡在超时上）。
2. **TTL 与条数双上限**。thread_id 由前端生成，可以无限增长；不设上限的 list 会把
   内存吃干。默认保留最近 200 个检查点、7 天过期。
3. **写失败只降级不抛出**。「这一轮没存上」远好于「这一轮答不出来」，
   但每一条降级都必须留日志，不能静默。

与 memory_store.py 的分工（不是替代）
────────────────────────────────────
    · checkpoint   存**图的状态**（messages / 工具结果 / assess 轮次），恢复「跑到哪了」
    · memory_store 存**问答流水**（轮次 / 摘要 / 实体），恢复「说过什么」
checkpoint 有 TTL，过期后还能从 MySQL 把最近几轮拼回来——这条双保险是刻意留的。
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, AsyncIterator, Iterator, Optional, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

try:
    from logger_config import logger  # type: ignore
except Exception:  # noqa: BLE001
    import logging

    logger = logging.getLogger(__name__)

# 序列化结果的前缀分隔符。type 名只有 msgpack / json / empty，不含 0x1f，
# 所以按第一个 0x1f 切一刀是安全的（payload 里出现 0x1f 也不影响）。
_SEP = b"\x1f"


def _pack(serde, obj: Any) -> bytes:
    kind, payload = serde.dumps_typed(obj)
    return kind.encode() + _SEP + payload


def _unpack(serde, raw: bytes) -> Any:
    at = raw.index(_SEP)
    return serde.loads_typed((raw[:at].decode(), raw[at + 1:]))


class RedisSaver(BaseCheckpointSaver):
    """把 LangGraph 的检查点写进 Redis。同步实现 + 异步薄包装。

    为什么用同步 client 再 to_thread，而不是 redis.asyncio：
    checkpoint 读写在整条链路里只占 1~3ms，用线程池换「一套代码两种调用方式都正确」
    是划算的；而 asyncio client 要求所有调用点都在同一个 loop 上，这套系统还有
    `_run_sync` 这种给 RAGAS / pytest 用的同步入口，混起来坑更多。
    """

    def __init__(
        self,
        client,
        *,
        prefix: str = "lg:",
        ttl: int = 7 * 24 * 3600,
        max_checkpoints: int = 200,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._r = client
        self._prefix = prefix
        self._ttl = int(ttl)
        self._max = max(1, int(max_checkpoints))

    # ------------------------------------------------------------------
    # key 布局
    # ------------------------------------------------------------------
    @property
    def client(self):
        """只读暴露连接，供健康检查 / 运维脚本 / 测试直接用（不要在业务代码里改数据）。"""
        return self._r

    def _ids_key(self, thread: str, ns: str) -> str:
        return f"{self._prefix}ids:{thread}:{ns}"

    def _ck_key(self, thread: str, ns: str, cid: str) -> str:
        return f"{self._prefix}ckpt:{thread}:{ns}:{cid}"

    def _blob_key(self, thread: str, ns: str, ch: str, ver: Any) -> str:
        return f"{self._prefix}blob:{thread}:{ns}:{ch}:{ver}"

    def _writes_key(self, thread: str, ns: str, cid: str) -> str:
        return f"{self._prefix}writes:{thread}:{ns}:{cid}"

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def _load_blobs(self, thread: str, ns: str, versions: dict) -> dict:
        """按 channel_versions 把值取回来。

        versions 里列了但没存过的通道（值为 None 的那些）用 b"" 占位，
        取回来还原成 None——不能直接跳过，否则 messages 通道会少一个键，
        add_messages 会以为这是全新会话。
        """
        if not versions:
            return {}
        keys = [self._blob_key(thread, ns, ch, ver) for ch, ver in versions.items()]
        raws = self._r.mget(keys)
        out = {}
        for (ch, _ver), raw in zip(versions.items(), raws):
            if raw is None:
                continue
            out[ch] = None if raw == b"" else _unpack(self.serde, raw)
        return out

    def _load_writes(self, thread: str, ns: str, cid: str):
        raw = self._r.hgetall(self._writes_key(thread, ns, cid))
        if not raw:
            return None
        items = []
        for field, blob in raw.items():
            try:
                idx = int(field.rsplit(_SEP, 1)[1])
            except (IndexError, ValueError):
                idx = 0
            task_id, channel, value, _task_path = _unpack(self.serde, blob)
            items.append((idx, (task_id, channel, value)))
        items.sort(key=lambda pair: pair[0])
        return [item for _, item in items]

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        cfg = config["configurable"]
        thread = cfg["thread_id"]
        ns = cfg.get("checkpoint_ns", "")
        asked_exact = get_checkpoint_id(config) is not None
        cid = get_checkpoint_id(config)

        if cid is None:
            # 没给 id 就是「取最新」：list 尾部就是最后写入的那个
            tail = self._r.lrange(self._ids_key(thread, ns), -1, -1)
            if not tail:
                return None
            cid = tail[0].decode()

        stored = self._r.hgetall(self._ck_key(thread, ns, cid))
        if not stored:
            return None

        checkpoint = _unpack(self.serde, stored[b"c"])
        parent_id = stored.get(b"p", b"").decode()

        # 给了确切 id 时原样返回入参 config：调用方可能在里面挂了 user_id 等
        # configurable 字段，重建会把它们抹掉（langgraph 的 astream 靠它透传）。
        out_config = config if asked_exact else {
            "configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}
        }
        return CheckpointTuple(
            config=out_config,
            checkpoint={
                **checkpoint,
                "channel_values": self._load_blobs(thread, ns, checkpoint.get("channel_versions") or {}),
            },
            metadata=_unpack(self.serde, stored[b"m"]),
            parent_config=(
                {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
                if parent_id
                else None
            ),
            pending_writes=self._load_writes(thread, ns, cid),
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        cfg = (config or {}).get("configurable", {})
        thread = cfg.get("thread_id")
        if not thread:
            return
        ns_filter = cfg.get("checkpoint_ns")
        before_id = get_checkpoint_id(before) if before else None

        # ns 没指定时把这个 thread 下所有 namespace 的 id 列表都捞出来。
        # 用 SCAN 而不是 KEYS：线上 redis 可能是共享的，KEYS 会阻塞。
        pattern = f"{self._prefix}ids:{thread}:*"
        keys = [k.decode() for k in self._r.scan_iter(match=pattern, count=200)]
        if ns_filter is not None:
            keys = [k for k in keys if k == self._ids_key(thread, ns_filter)]

        emitted = 0
        for ids_key in keys:
            ns = ids_key[len(self._ids_key(thread, "")):]
            ids = [x.decode() for x in self._r.lrange(ids_key, 0, -1)]
            for cid in reversed(ids):          # 新 → 旧，与官方 saver 的约定一致
                if before_id and cid >= before_id:
                    continue
                stored = self._r.hgetall(self._ck_key(thread, ns, cid))
                if not stored:
                    continue
                metadata = _unpack(self.serde, stored[b"m"])
                if filter and any(metadata.get(k) != v for k, v in filter.items()):
                    continue
                checkpoint = _unpack(self.serde, stored[b"c"])
                parent_id = stored.get(b"p", b"").decode()
                yield CheckpointTuple(
                    config={"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}},
                    checkpoint={
                        **checkpoint,
                        "channel_values": self._load_blobs(
                            thread, ns, checkpoint.get("channel_versions") or {}
                        ),
                    },
                    metadata=metadata,
                    parent_config=(
                        {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
                        if parent_id
                        else None
                    ),
                    pending_writes=self._load_writes(thread, ns, cid),
                )
                emitted += 1
                if limit is not None and emitted >= limit:
                    return

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = config["configurable"]
        thread = cfg["thread_id"]
        ns = cfg.get("checkpoint_ns", "")
        parent_id = cfg.get("checkpoint_id")
        cid = checkpoint["id"]

        body = dict(checkpoint)
        values = body.pop("channel_values", {}) or {}
        ids_key = self._ids_key(thread, ns)
        ck_key = self._ck_key(thread, ns, cid)

        pipe = self._r.pipeline(transaction=False)
        for ch, ver in (new_versions or {}).items():
            # 值不存在时存 b""：占位，读回来是 None。不跳过是因为「这个版本确实
            # 没有值」和「这个版本还没写过」在语义上是两件事。
            pipe.set(self._blob_key(thread, ns, ch, ver), _pack(self.serde, values[ch]) if ch in values else b"")
            pipe.expire(self._blob_key(thread, ns, ch, ver), self._ttl)
        pipe.hset(ck_key, mapping={
            "c": _pack(self.serde, body),
            "m": _pack(self.serde, get_checkpoint_metadata(config, metadata)),
            "p": parent_id or "",
        })
        # 同一个 id 重复 put 不能产生重复项（langgraph 在某些重试路径会重放），
        # 先 LREM 再 RPUSH 保证幂等。
        pipe.lrem(ids_key, 0, cid)
        pipe.rpush(ids_key, cid)
        pipe.ltrim(ids_key, -self._max, -1)
        pipe.expire(ids_key, self._ttl)
        pipe.expire(ck_key, self._ttl)
        pipe.execute()

        return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}}

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = config["configurable"]
        thread = cfg["thread_id"]
        ns = cfg.get("checkpoint_ns", "")
        cid = cfg["checkpoint_id"]
        key = self._writes_key(thread, ns, cid)

        existing = set(self._r.hkeys(key)) if writes else set()
        pipe = self._r.pipeline(transaction=False)
        for idx, (channel, value) in enumerate(writes):
            # 特殊通道（ERROR / SCHEDULED / INTERRUPT / RESUME）用负数下标，
            # 普通通道用写入顺序。同一个 (task, idx) 只写一次。
            slot = WRITES_IDX_MAP.get(channel, idx)
            field = f"{task_id}".encode() + _SEP + str(slot).encode()
            if slot >= 0 and field in existing:
                continue
            pipe.hset(key, field, _pack(self.serde, (task_id, channel, value, task_path)))
        pipe.expire(key, self._ttl)
        pipe.execute()

    def delete_thread(self, thread_id: str) -> None:
        # 四种前缀分开扫：ckpt / blob / writes / ids。用 SCAN + 批量 DEL，
        # 不用 KEYS；删除量通常只有几十个 key。
        for pattern in (
            f"{self._prefix}ids:{thread_id}:*",
            f"{self._prefix}ckpt:{thread_id}:*",
            f"{self._prefix}blob:{thread_id}:*",
            f"{self._prefix}writes:{thread_id}:*",
        ):
            batch = []
            for k in self._r.scan_iter(match=pattern, count=200):
                batch.append(k)
                if len(batch) >= 200:
                    self._r.delete(*batch)
                    batch = []
            if batch:
                self._r.delete(*batch)

    # ------------------------------------------------------------------
    # 异步薄包装
    # ------------------------------------------------------------------
    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        # 先在线程里一次性物化再逐条 yield：不能在 async generator 里直接
        # 等待一个调用方可能提前 break 的同步迭代器，那样线程会悬着。
        snapshot = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in snapshot:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


# =====================================================================
# 工厂：连不上就降级，绝不冒泡
# =====================================================================
_FAIL_BACKOFF_S = 60.0
_last_fail_at = 0.0
_memory_fallback = None
# 给 /health 用的「当前用的是什么、为什么」。只记录 connect 时的结论，
# 不做实时 ping：健康检查每次探一下 redis 会把 1s 的超时成本摊到每次探活上。
_state = {"backend": "unknown", "reason": "", "ttl": 0, "max_checkpoints": 0}


def describe_state() -> dict:
    return dict(_state)


def _env_num(name: str, default, cast=int):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return default


def _redis_url() -> str:
    """环境变量优先，再回落到 settings。

    顺序与其它配置相反（别处都是 settings 为准），理由是这里需要**运行时可覆盖**：
    演练"redis 挂了会怎样"时不能要求重启进程。settings 仍作为默认值来源。
    """
    runtime = (os.environ.get("REDIS_URL") or "").strip()
    if runtime:
        return runtime
    try:
        from settings import REDIS_URL  # 延迟导入：settings 会读 .env，测试环境可能没有

        if REDIS_URL:
            return REDIS_URL
    except Exception:  # noqa: BLE001
        pass
    return ""


def _fallback(reason: str, *, quiet: bool = False):
    """降级到进程内 saver。用单例：换成新的 MemorySaver 等于把历史全丢了。"""
    global _memory_fallback, _last_fail_at
    from langgraph.checkpoint.memory import InMemorySaver

    if _memory_fallback is None:
        _memory_fallback = InMemorySaver()
    _state["backend"] = "memory"
    _state["reason"] = reason
    if not quiet:
        _last_fail_at = time.time()
        logger.warning(f"🔌 checkpointer 降级为进程内（{reason}）；60s 内不再重试 Redis")
    return _memory_fallback


def connect():
    """按配置返回 saver。RAG_CHECKPOINT_BACKEND=memory 可强制走进程内。"""
    global _last_fail_at

    backend = (os.environ.get("RAG_CHECKPOINT_BACKEND") or "auto").strip().lower()
    if backend in ("memory", "inmemory", "off", "0"):
        return _fallback("RAG_CHECKPOINT_BACKEND=memory", quiet=True)
    if _last_fail_at and (time.time() - _last_fail_at) < _FAIL_BACKOFF_S:
        return _fallback("退避中", quiet=True)

    url = _redis_url()
    if not url:
        return _fallback("未配置 REDIS_URL", quiet=True)

    try:
        import redis as _redis
    except ImportError:
        return _fallback("未安装 redis-py")

    try:
        client = _redis.Redis.from_url(
            url,
            socket_connect_timeout=1.0,   # 1s：宁可降级，不要让首字延迟被 redis 拖死
            socket_timeout=2.0,
            max_connections=32,
            decode_responses=False,       # 检查点是二进制 msgpack，必须原样返回
            health_check_interval=30,
        )
        client.ping()
    except Exception as e:  # noqa: BLE001
        return _fallback(f"{type(e).__name__}: {e}")

    saver = RedisSaver(
        client,
        prefix=(os.environ.get("RAG_CKPT_PREFIX") or "lg:"),
        ttl=_env_num("RAG_CKPT_TTL", 7 * 24 * 3600),
        max_checkpoints=_env_num("RAG_CKPT_MAX", 200),
    )
    logger.info(f"🔌 checkpointer 使用 Redis（{url.split('@')[-1]}，TTL {saver._ttl}s，上限 {saver._max} 条）")
    _state.update({"backend": "redis", "reason": "", "ttl": saver._ttl, "max_checkpoints": saver._max})
    return saver
