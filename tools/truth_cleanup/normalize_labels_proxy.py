"""Shim: expose the production normalizer to truth_cleanup scripts."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_ANN = _ROOT / "annotator"
if str(_ANN) not in sys.path:
    sys.path.insert(0, str(_ANN))

import normalize_labels as _nl  # noqa: E402

_CACHE: dict[int, dict] = {}


def resolve_label_for(label: str, volume: int) -> str:
    if volume not in _CACHE:
        _CACHE[volume] = _nl.load_table(volume)
    table = _CACHE[volume]
    can, _ = _nl.resolve(label, table)
    return can
