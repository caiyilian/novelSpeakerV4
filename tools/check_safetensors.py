"""验证 safetensors 文件完整性（不加载到内存）。

safetensors 格式：
    [8 字节 little-endian uint64 = header 长度 N]
    [N 字节 JSON header：{"tensor_name": {"dtype":..., "shape":[...],
                                         "data_offsets":[start, end]}, "__metadata__": ...}]
    [数据区：从 8+N 开始]

判据：
  1. 文件大小 >= 8 + N
  2. 每个 tensor 的 data_offsets[1] <= 文件大小 - (8+N)
  3. 所有 tensor 的 data_offsets 不重叠且无空洞（可选，容许对齐）
  4. __metadata__ 里的 total_size 若存在，应与数据区大小一致

若文件被截断：header 仍可解析（它在文件开头），但 tensor 的 end offset
会超过文件大小 —— 这正好导致"能加载但输出退化"。
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys


def check(path: pathlib.Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return {"ok": False, "error": "文件小于 8 字节"}
        (n,) = struct.unpack("<Q", head)
        if n > 100_000_000 or n == 0:
            return {"ok": False, "error": f"header 长度异常: {n}"}
        raw = f.read(n)
    try:
        meta = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"header JSON 解析失败: {exc}"}

    tensors = {k: v for k, v in meta.items() if k != "__metadata__"}
    data_start = 8 + n
    data_size = size - data_start
    max_end = 0
    n_bad = 0
    for name, info in tensors.items():
        try:
            s, e = info["data_offsets"]
        except Exception:
            n_bad += 1
            continue
        max_end = max(max_end, int(e))
        if int(e) > data_size:
            n_bad += 1

    md = meta.get("__metadata__") or {}
    return {
        "ok": n_bad == 0 and max_end <= data_size,
        "file_size": size,
        "header_len": n,
        "data_start": data_start,
        "data_size": data_size,
        "n_tensors": len(tensors),
        "max_tensor_end": max_end,
        "n_bad_offsets": n_bad,
        "metadata": md,
        "truncated_by": data_size - max_end,
    }


def main() -> None:
    paths = sys.argv[1:] or [
        "E:/projects/stable-audio-3/ckpt/medium/model.safetensors",
        "E:/projects/stable-audio-3/ckpt/small-music/model.safetensors",
        "E:/projects/stable-audio-3/ckpt/medium/t5gemma-b-b-ul2/model.safetensors",
    ]
    for p in paths:
        pp = pathlib.Path(p)
        if not pp.exists():
            print(f"{p}: 不存在")
            continue
        r = check(pp)
        print(f"=== {pp}")
        if "error" in r:
            print(f"  ❌ {r['error']}")
            continue
        flag = "✅" if r["ok"] else "❌"
        print(f"  {flag} ok={r['ok']}")
        print(f"    文件大小     {r['file_size']:,}")
        print(f"    header 长度  {r['header_len']:,}")
        print(f"    数据区大小   {r['data_size']:,}")
        print(f"    tensor 数    {r['n_tensors']}")
        print(f"    tensor 最大 end {r['max_tensor_end']:,}")
        print(f"    越界 tensor  {r['n_bad_offsets']}")
        print(f"    剩余字节     {r['truncated_by']:,}")
        md = r.get("metadata") or {}
        if md:
            print(f"    metadata     {json.dumps(md, ensure_ascii=False)[:200]}")
        print()


if __name__ == "__main__":
    main()
