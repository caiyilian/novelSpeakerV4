"""Small shared helpers for label canonicalization."""
from __future__ import annotations

import json
import pathlib

SPECIAL = {"无人称引语", "非人物发声", "非人物"}

_GLOBAL_CACHE: dict | None = None


def _global_map() -> dict:
    """Cross-volume alias table (committed). Empty dict if unavailable."""
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is not None:
        return _GLOBAL_CACHE
    path = pathlib.Path(__file__).resolve().parents[2] / "annotator" / "label_tables_global.json"
    try:
        _GLOBAL_CACHE = json.loads(path.read_text(encoding="utf-8")).get("map") or {}
    except (OSError, ValueError):
        _GLOBAL_CACHE = {}
    return _GLOBAL_CACHE


def split_labels(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split("|") if p.strip()]


def resolve_label(label: str, registry: dict) -> str | None:
    """Resolve any alias to its canonical; None if it is not in the registry.

    Falls back to the cross-volume table so that a surface form belonging to
    another volume (伊弗 lives in vol5) still resolves when scoring vol1-4.
    """
    label = (label or "").strip()
    if not label:
        return None
    if label in SPECIAL:
        return "无人称引语"
    lm = registry.get("label_map", {})
    if label in lm:
        return lm[label]
    for c in registry.get("characters", []):
        if label == c["canonical"]:
            return label
        if label in (c.get("unique_aliases") or []):
            return c["canonical"]
    return _global_map().get(label) or None


def is_generic(label: str, registry: dict) -> bool:
    for c in registry.get("characters", []):
        if c["canonical"] == label:
            return bool(c.get("generic"))
    return False


def canon(raw: str, registry: dict) -> str:
    """Pick one canonical label for a v1 entry (used for display, not scoring)."""
    lm = registry.get("label_map", {})
    parts = split_labels(raw)
    mapped = []
    for p in parts:
        if p in SPECIAL:
            mapped.append("无人称引语")
        elif p in lm:
            mapped.append(lm[p])
        else:
            mapped.append(p)
    if not mapped:
        return ""
    # prefer a specific (non-generic) canonical if the entry offered several
    generic = {c["canonical"] for c in registry.get("characters", []) if c.get("generic")}
    specific = [m for m in mapped if m not in generic]
    return (specific or mapped)[0]
