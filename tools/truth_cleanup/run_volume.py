"""Run the full cleanup pipeline for one volume (stages 0..resolve).

Usage:
    python run_volume.py --volume 3
    python run_volume.py --volume 3 --through 4     # stop after reverse pass
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [
    ("stage0_build.py", []),
    ("stage1_entities.py", []),
    ("stage1b_labels.py", []),
    ("build_registry.py", []),
    ("stage2_blind.py", []),
    ("stage3_audit.py", []),
    ("stage4_reverse.py", []),
    ("merge_votes.py", []),
    ("stage5_arbiter.py", ["--model", "sensenova-6.9-flash"]),
    ("stage5_arbiter.py", ["--model", "deepseek-flash"]),
    ("resolve_arbiter.py", []),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--through", type=int, default=len(STAGES))
    ap.add_argument("--from", dest="start", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    for i, (script, extra) in enumerate(STAGES, 1):
        if i < args.start or i > args.through:
            continue
        cmd = [sys.executable, str(HERE / script), "--volume", str(args.volume)] + extra
        print(f"\n=== [{i}/{len(STAGES)}] {script} {' '.join(extra)} ===", flush=True)
        rc = subprocess.call(cmd, cwd=str(HERE))
        if rc != 0:
            raise SystemExit(f"stage {script} failed with {rc}")
    print(f"\nvolume {args.volume}: done in {round((time.time()-t0)/60,1)} min", flush=True)


if __name__ == "__main__":
    main()
