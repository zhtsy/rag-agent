#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 kb_meta 派生的字段回填进向量库的元数据。

为什么要有这一步（它不是判据的前置条件）
────────────────────────────────────
`law_gate` 只用文件名现场派生就能判，**不依赖回填**（见 rag_agent._meta_index 的注释）。
回填的价值是另外两件事：
  1. 索引自描述——以后想做 `where={"jurisdiction": "CN"}` 这种检索侧过滤，
     不必每次把 508 个文件名读进内存再拼判据；
  2. 人工可修正——把某个文件误判的 doc_type 改一行元数据就生效，
     不用改代码再重启。

纯粹改元数据，**不重算向量**：实测 chroma 1.5.9 的 `update(ids, metadatas=…)`
是 merge 语义，旧字段保留、count 不变、embedding 不动。所以：
  · 幂等：重复跑不会写坏，也不会变慢（只是又写一遍同样的值）
  · 便宜：31,856 块约 1~2 分钟

用法
────
    python scripts/backfill_metadata.py                 # 只算不写，打印统计
    python scripts/backfill_metadata.py --apply         # 真写
    python scripts/backfill_metadata.py --apply --limit 2000   # 先小批试
    python scripts/backfill_metadata.py --collection langchain

⚠️ 写之前请停掉后端（`systemctl stop rag-backend`）。SQLite 支持并发写，
但回填期间检索会读到半写状态，没必要冒这个险——而且停掉后端正好腾出内存。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb  # noqa: E402

import kb_meta   # noqa: E402
from kb_paths import resolve as resolve_chroma_dir  # noqa: E402

FIELDS = ("jurisdiction", "doc_type", "parent_law", "derived_ordinal", "version_date")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的写库（默认只 dry-run）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 块，0 = 全部")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--collection", default="langchain")
    args = ap.parse_args()

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path, why = resolve_chroma_dir(base)
    print(f"索引目录：{path}（{why or '默认'}）")

    client = chromadb.PersistentClient(path=path)
    # embedding_function=None：不加载嵌入模型。本脚本只读写元数据，
    # 传默认函数会白拉一个 400M 的 onnx 模型进来。
    col = client.get_collection(args.collection, embedding_function=None)
    total = col.count()
    print(f"集合 {args.collection}：{total} 块")

    got = col.get(include=["metadatas"])
    ids, metas = got["ids"], got["metadatas"]
    if args.limit:
        ids, metas = ids[: args.limit], metas[: args.limit]

    files = sorted({str(m.get("source_file") or m.get("source") or "").split("/")[-1]
                    for m in metas} - {""})
    rows = kb_meta.build_rows(files)
    print("派生结果：" + kb_meta.summarize(rows))

    if not args.apply:
        print("\n（dry-run）前 5 块会写成这样：")
        for i, m in enumerate(metas[:5]):
            f = str(m.get("source_file") or "").split("/")[-1]
            print(f"  {f[:38]:40s} {rows.get(f)}")
        print(f"\n确认无误后加 --apply 写入 {len(ids)} 块。")
        return 0

    written = 0
    for start in range(0, len(ids), args.batch):
        chunk_ids, chunk_metas = ids[start:start + args.batch], metas[start:start + args.batch]
        payload = []
        for m in chunk_metas:
            f = str(m.get("source_file") or m.get("source") or "").split("/")[-1]
            merged = dict(m)
            merged.update(rows.get(f) or {})
            merged["meta_version"] = 1
            payload.append(merged)
        col.update(ids=chunk_ids, metadatas=payload)
        written += len(chunk_ids)
        print(f"  写入 {written}/{len(ids)}", end="\r")
    print(f"\n✅ 完成：{written} 块")

    check = col.get(ids=ids[:1], include=["metadatas"])["metadatas"][0]
    print("抽查第一块：" + ", ".join(f"{k}={check.get(k)!r}" for k in FIELDS))
    print(f"count 复核：{col.count()}（应仍为 {total}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
