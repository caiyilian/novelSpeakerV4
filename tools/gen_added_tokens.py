"""从 tokenizer.json 生成缺失的 added_tokens.json。

背景
----
`ckpt/medium/t5gemma-b-b-ul2/` 有 7 个文件，但缺 `added_tokens.json`。
transformers 找不到它时回退去 HF 仓库拉 → gated repo 403。

而 `tokenizer.json` 里**已经包含完整的 added_tokens 列表**（249 条）。
`added_tokens.json` 只是它的一个子集的扁平映射，可确定性生成。

格式（HF transformers 约定）：
    {"<pad>": 0, "<eos>": 1, "<bos>": 2, ...}
只包含 `special: true` 的 token。

用法：
    python tools/gen_added_tokens.py --ckpt-dir E:/projects/stable-audio-3/ckpt/medium
    python tools/gen_added_tokens.py --ckpt-dir ... --apply    # 真正写盘
"""
from __future__ import annotations

import argparse
import json
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--sub", default="t5gemma-b-b-ul2")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--special-only", action="store_true", default=True)
    args = ap.parse_args()

    root = pathlib.Path(args.ckpt_dir) / args.sub
    tok_path = root / "tokenizer.json"
    out_path = root / "added_tokens.json"

    if not tok_path.exists():
        raise SystemExit(f"找不到 {tok_path}")

    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    added = tok.get("added_tokens") or []
    if not added:
        raise SystemExit("tokenizer.json 里没有 added_tokens 字段")

    keep = [t for t in added if t.get("special")] if args.special_only else added
    mapping = {t["content"]: int(t["id"]) for t in keep}

    print(f"tokenizer.json added_tokens: {len(added)} 条")
    print(f"其中 special=true: {len(keep)} 条")
    print(f"生成映射 {len(mapping)} 条：")
    for k, v in list(mapping.items())[:10]:
        print(f"  {k!r}: {v}")

    print()
    print(f"目标：{out_path}")
    if out_path.exists():
        print("  已存在，将覆盖")

    if not args.apply:
        print("\n（干跑，未写盘。加 --apply 执行）")
        return

    out_path.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  已写入 {out_path.stat().st_size} bytes")

    # 复核
    back = json.loads(out_path.read_text(encoding="utf-8"))
    assert back == mapping, "写盘后复核失败"
    print("  复核通过")


if __name__ == "__main__":
    main()
