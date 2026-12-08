# -*- coding: utf-8 -*-
"""RedisSaver 的协议正确性测试。

前置条件：本地有 redis（`docker run -d -p 6379:6379 redis:7-alpine`）。
连不上整个文件 skip —— 它不在"纯函数快 CI"里，因为需要外部服务。

为什么这些用例值得写：
自研 checkpointer 最容易错的地方不是"存不进去"，而是**协议细节**：
  · 最新一条怎么定位（list 尾部 vs 字典序最大）
  · 重复 put 同一个 id 会不会产生重复项
  · put_writes 的幂等键是 (task_id, idx) 还是 (task_id, channel)
  · 通道值按版本寻址后，两个检查点引用同一版本时是否只存了一份
这些错了不会报错，只会表现为"多轮对话偶尔丢一两句"或"恢复后模型重复回答上一条"，
所以必须逐条钉死。
"""

import pytest

import redis_checkpoint as rc

REDIS_URL = "redis://127.0.0.1:6379/9"


@pytest.fixture()
def client():
    redis = pytest.importorskip("redis")
    c = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=0.5, socket_timeout=2)
    try:
        c.ping()
    except Exception:  # noqa: BLE001
        pytest.skip("本地没有 redis，跳过 RedisSaver 测试")
    c.flushdb()
    yield c
    c.flushdb()


@pytest.fixture()
def saver(client):
    return rc.RedisSaver(client, prefix="t:", ttl=60, max_checkpoints=5)


def _cp(cid, values=None, versions=None, ts="2026-01-01T00:00:00+00:00"):
    values = values or {}
    return {
        "v": 1,
        "id": cid,
        "ts": ts,
        "channel_values": values,
        "channel_versions": versions or {k: "1" for k in values},
        "versions_seen": {},
        "updated_channels": list(values),
    }


def _cfg(thread="t1", ns="", cid=None):
    conf = {"thread_id": thread, "checkpoint_ns": ns}
    if cid:
        conf["checkpoint_id"] = cid
    return {"configurable": conf}


META = {"source": "input", "step": 0, "parents": {}}


# =====================================================================
# 基本读写
# =====================================================================
def test_put_then_get_latest(saver):
    saver.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})
    saver.put(_cfg(cid="c1"), _cp("c2", {"messages": ["a", "b"]}, {"messages": "2"}), META, {"messages": "2"})

    got = saver.get_tuple(_cfg())
    assert got is not None
    assert got.checkpoint["channel_values"]["messages"] == ["a", "b"]
    assert got.metadata["step"] == 0
    # 查询最新时，返回的 config 必须带上真实的 checkpoint_id，
    # 否则 langgraph 下一步会把它当"没有检查点"再跑一遍。
    assert got.config["configurable"]["checkpoint_id"] == "c2"


def test_get_by_exact_id_keeps_caller_config(saver):
    saver.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})
    config = {"configurable": {"thread_id": "t1", "checkpoint_ns": "", "checkpoint_id": "c1", "user_id": "u9"}}

    got = saver.get_tuple(config)
    assert got.checkpoint["channel_values"]["messages"] == ["a"]
    # 调用方挂的 user_id 不能被重建 config 时抹掉（astream 靠它透传）
    assert got.config["configurable"]["user_id"] == "u9"


def test_parent_chain(saver):
    saver.put(_cfg(), _cp("c1"), META, {})
    saver.put(_cfg(cid="c1"), _cp("c2"), META, {})

    got = saver.get_tuple(_cfg(cid="c2"))
    assert got.parent_config["configurable"]["checkpoint_id"] == "c1"
    assert saver.get_tuple(_cfg(cid="c1")).parent_config is None


def test_missing_returns_none(saver):
    assert saver.get_tuple(_cfg()) is None
    assert saver.get_tuple(_cfg(cid="nope")) is None


def test_put_is_idempotent_on_same_id(saver):
    for _ in range(3):
        saver.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})
    assert saver.client.lrange("t:ids:t1:", 0, -1) == [b"c1"]


def test_channel_value_stored_once_per_version(saver):
    """两个检查点引用同一版本时，值只存一份——这是拆 blob 的全部意义。"""
    saver.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})
    # c2 不改 messages，new_versions 为空 → 不应产生新的 blob
    saver.put(_cfg(cid="c1"), _cp("c2", {"messages": ["a"]}), META, {})

    keys = [k for k in saver.client.scan_iter(match="t:blob:*")]
    assert len(keys) == 1
    assert saver.get_tuple(_cfg(cid="c2")).checkpoint["channel_values"]["messages"] == ["a"]


def test_none_channel_value_roundtrip(saver):
    """值为 None 的通道要能原样读回 None，不能被当成"没存过"而丢掉键。"""
    saver.put(_cfg(), _cp("c1", {"summary": None}), META, {"summary": "1"})
    got = saver.get_tuple(_cfg())
    assert "summary" in got.checkpoint["channel_values"]
    assert got.checkpoint["channel_values"]["summary"] is None


# =====================================================================
# 中间写入
# =====================================================================
def test_writes_roundtrip_and_dedup(saver):
    saver.put(_cfg(), _cp("c1"), META, {})
    conf = _cfg(cid="c1")
    saver.put_writes(conf, [("messages", ["x"]), ("messages", ["y"])], task_id="taskA")
    # 同一个 task 重复写同一个槽位必须被忽略
    saver.put_writes(conf, [("messages", ["x"])], task_id="taskA")

    writes = saver.get_tuple(conf).pending_writes
    assert [w[2] for w in writes] == [["x"], ["y"]]
    assert all(w[0] == "taskA" for w in writes)


def test_writes_order_follows_index(saver):
    saver.put(_cfg(), _cp("c1"), META, {})
    conf = _cfg(cid="c1")
    saver.put_writes(conf, [("a", 1), ("b", 2), ("c", 3)], task_id="tA")
    assert [w[2] for w in saver.get_tuple(conf).pending_writes] == [1, 2, 3]


# =====================================================================
# 历史列表
# =====================================================================
def test_list_newest_first(saver):
    for i in range(3):
        saver.put(_cfg(cid=f"c{i}" if i else None), _cp(f"c{i}"), META, {})
    ids = [t.config["configurable"]["checkpoint_id"] for t in saver.list(_cfg())]
    assert ids == ["c2", "c1", "c0"]


def test_list_limit_and_before(saver):
    for i in range(3):
        saver.put(_cfg(cid=f"c{i}" if i else None), _cp(f"c{i}"), META, {})
    assert len(list(saver.list(_cfg(), limit=2))) == 2
    before = {"configurable": {"thread_id": "t1", "checkpoint_ns": "", "checkpoint_id": "c2"}}
    assert [t.config["configurable"]["checkpoint_id"] for t in saver.list(_cfg(), before=before)] == ["c1", "c0"]


def test_trim_keeps_recent_only(saver):
    """max_checkpoints=5：写 8 个，只该留最后 5 个。"""
    for i in range(8):
        saver.put(_cfg(cid=f"c{i}" if i else None), _cp(f"c{i}"), META, {})
    ids = [t.config["configurable"]["checkpoint_id"] for t in saver.list(_cfg())]
    assert ids == ["c7", "c6", "c5", "c4", "c3"]


def test_ttl_is_set(saver):
    saver.put(_cfg(), _cp("c1", {"messages": []}), META, {"messages": "1"})
    assert 0 < saver.client.ttl("t:ckpt:t1::c1") <= 60
    assert 0 < saver.client.ttl("t:ids:t1:") <= 60


def test_delete_thread(saver):
    saver.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})
    saver.put_writes(_cfg(cid="c1"), [("messages", ["x"])], task_id="tA")
    saver.delete_thread("t1")
    assert saver.get_tuple(_cfg()) is None
    assert not list(saver.client.scan_iter(match="t:*:t1:*"))


# =====================================================================
# 端到端：换一个 saver 实例（模拟进程重启）还能接着聊
# =====================================================================
def test_graph_roundtrip_across_process_restart(client):
    redis = pytest.importorskip("redis")
    from typing import Annotated, TypedDict

    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages

    class St(TypedDict):
        messages: Annotated[list, add_messages]

    def build(sv):
        g = StateGraph(St)
        g.add_node("echo", lambda s: {"messages": [AIMessage(content=f"ok{len(s['messages'])}")]})
        g.add_edge(START, "echo")
        g.add_edge("echo", END)
        return g.compile(checkpointer=sv)

    conf = {"configurable": {"thread_id": "restart"}}
    app1 = build(rc.RedisSaver(client, prefix="g:"))
    app1.invoke({"messages": [HumanMessage("a")]}, conf)
    app1.invoke({"messages": [HumanMessage("b")]}, conf)

    # 模拟进程重启：全新连接 + 全新 saver 实例，只靠 redis 里的东西恢复
    fresh_client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=0.5)
    app2 = build(rc.RedisSaver(fresh_client, prefix="g:"))
    state = app2.get_state(conf)

    assert [m.content for m in state.values["messages"]] == ["a", "ok1", "b", "ok3"]
    # 继续第三轮：只会传一条新消息，历史必须由检查点补上
    out = app2.invoke({"messages": [HumanMessage("c")]}, conf)
    assert [m.content for m in out["messages"]] == ["a", "ok1", "b", "ok3", "c", "ok5"]


def test_async_path_uses_same_storage(client):
    """aget_tuple / aput 必须和同步路径读同一份数据（llm 主链路走的是 async）。"""
    import asyncio

    async def _run():
        sv = rc.RedisSaver(client, prefix="t:")
        sv.put(_cfg(), _cp("c1", {"messages": ["a"]}), META, {"messages": "1"})

        got = await sv.aget_tuple(_cfg())
        assert got.checkpoint["channel_values"]["messages"] == ["a"]

        await sv.aput(_cfg(cid="c1"), _cp("c2", {"messages": ["a", "b"]}, {"messages": "2"}), META, {"messages": "2"})
        assert sv.get_tuple(_cfg()).checkpoint["channel_values"]["messages"] == ["a", "b"]

        listed = [t async for t in sv.alist(_cfg())]
        assert len(listed) == 2

    asyncio.run(_run())


# =====================================================================
# 降级：redis 不可用不许把主流程拖死
# =====================================================================
def test_connect_falls_back_when_unreachable(monkeypatch):
    monkeypatch.setattr(rc, "_last_fail_at", 0.0)
    monkeypatch.setattr(rc, "_memory_fallback", None)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6399/0")
    monkeypatch.setenv("RAG_CHECKPOINT_BACKEND", "auto")

    sv = rc.connect()
    from langgraph.checkpoint.memory import InMemorySaver

    assert isinstance(sv, InMemorySaver)


def test_connect_falls_back_when_forced(monkeypatch):
    monkeypatch.setenv("RAG_CHECKPOINT_BACKEND", "memory")
    sv = rc.connect()
    from langgraph.checkpoint.memory import InMemorySaver

    assert isinstance(sv, InMemorySaver)


def test_connect_uses_redis_when_available(client, monkeypatch):
    """有 redis 时必须真连上。

    依赖 `client` fixture 探活：它 ping 不通就 pytest.skip。CI（GitHub Actions）
    不提供 redis 服务，本用例以前硬连 6379，connect() 降级成 InMemorySaver，
    断言直接失败——三个 Python 版本一起红，就是这么来的（2026-12-08）。
    本地/容器里有 redis 时照常执行。
    """
    monkeypatch.setattr(rc, "_last_fail_at", 0.0)
    monkeypatch.setenv("REDIS_URL", REDIS_URL)
    monkeypatch.setenv("RAG_CHECKPOINT_BACKEND", "auto")
    sv = rc.connect()
    assert isinstance(sv, rc.RedisSaver)
    sv._r.flushdb()


def test_fallback_is_singleton(monkeypatch):
    """降级时反复 connect 必须拿到同一个实例，否则每次都是一段新历史。"""
    monkeypatch.setattr(rc, "_memory_fallback", None)
    a = rc._fallback("x", quiet=True)
    b = rc._fallback("x", quiet=True)
    assert a is b
