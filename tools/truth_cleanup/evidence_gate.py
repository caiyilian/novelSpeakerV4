"""Mechanical evidence gate: reject changes that no line of text supports."""
from __future__ import annotations

CUES = (
    "说", "道", "问", "答", "喊", "叫", "嘟囔", "低语", "心想", "想", "开口",
    "回应", "回", "笑", "叹", "点头", "摇头", "皱眉", "看", "望", "听",
    "站", "坐", "走", "伸手", "递", "拿", "沉默", "应", "嚷", "吼", "念",
)
PRONOUNS = ("他们", "她们", "他", "她", "咱")


def _names(label: str, registry: dict) -> list[str]:
    for c in registry.get("characters", []):
        if c["canonical"] == label:
            return [label] + list(c.get("unique_aliases") or []) + list(c.get("generic_refs") or [])
    return [label]


def check(
    *,
    d: int,
    quote_line: int,
    label: str,
    ev: int | None,
    lines: list[str],
    registry: dict,
    scene_lo: int,
    scene_hi: int,
) -> tuple[bool, str]:
    if ev is None:
        return False, "no_evidence_line"
    if not (1 <= ev <= len(lines)):
        return False, "line_out_of_range"
    if abs(ev - quote_line) > 20 and not (scene_lo <= ev <= scene_hi):
        return False, "evidence_too_far"
    text = lines[ev - 1]
    if label == "无人称引语":
        return True, "non_person"
    names = _names(label, registry)
    if any(n and n in text for n in names):
        if ev == quote_line or any(c in text for c in CUES):
            return True, "name_on_line"
        return True, "name_on_line_no_cue"
    if any(p in text for p in PRONOUNS):
        for k in range(ev - 1, max(0, ev - 13), -1):
            if any(n and n in lines[k - 1] for n in names):
                return True, "pronoun_resolved"
    return False, "no_name_support"
