"""Small shared helpers for label canonicalization."""
from __future__ import annotations

SPECIAL = {"无人称引语", "非人物发声", "非人物"}


def split_labels(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split("|") if p.strip()]


def resolve_label(label: str, registry: dict) -> str | None:
    """Resolve any alias to its canonical; None if it is not in the registry."""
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
    return None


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
