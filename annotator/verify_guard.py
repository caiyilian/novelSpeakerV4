"""Guard for verification passes: check a proposed label against the text.

Even a second model will confidently flip a correct label when the rule
"the candidate whose name is closest wins" is not what the text says.  These
checks are mechanical and cheap:

  * does the candidate's name actually appear near the quote?
  * does the text explicitly say "X 说道 / X 问道 / X 回答" within ±2 lines?
  * is the base label already supported by such an explicit cue?

If the base label has an explicit cue and the challenger does not, refuse the
override — that single rule prevents most of the observed regressions.
"""
from __future__ import annotations

import re

SPEAK_CUE = re.compile(
    r"(说道|说著|说着|问道|问说|答道|回答说|回答|喊道|叫道|低声|嘟囔|喃喃|开口|"
    r"点头|摇头|笑了笑|笑着|叹气|叹了口|皱|瞪|看|望|表示|接著说|继续说|补充说)"
)


def name_forms(canonical: str, registry: dict) -> list[str]:
    for c in registry.get("characters", []):
        if c["canonical"] == canonical:
            return [canonical] + [a for a in (c.get("unique_aliases") or []) if len(a) >= 2]
    return [canonical]


def explicit_attribution(label: str, quote_line: int, lines: list[str],
                         registry: dict, radius: int = 2) -> bool:
    """Is there a line within ±radius that says 「<label> … <speak cue>」?"""
    forms = name_forms(label, registry)
    lo, hi = max(1, quote_line - radius), min(len(lines), quote_line + radius)
    for k in range(lo, hi + 1):
        text = lines[k - 1]
        for f in forms:
            if not f or f not in text:
                continue
            tail = text[text.index(f) + len(f):]
            if SPEAK_CUE.search(tail):
                return True
    return False


def name_near(label: str, quote_line: int, lines: list[str], registry: dict,
              radius: int = 2) -> bool:
    forms = name_forms(label, registry)
    lo, hi = max(1, quote_line - radius), min(len(lines), quote_line + radius)
    window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
    return any(f and f in window for f in forms)


def should_accept(chosen: str, base: str, quote_line: int, lines: list[str],
                  registry: dict) -> tuple[bool, str]:
    """Decide whether a verification pass may replace the base label."""
    if not chosen or chosen == base:
        return False, "same"
    if chosen == "无人称引语":
        return True, "to_np"
    if base and base != "无人称引语":
        base_cue = explicit_attribution(base, quote_line, lines, registry)
        cand_cue = explicit_attribution(chosen, quote_line, lines, registry)
        if base_cue and not cand_cue:
            return False, "base_has_cue_challenger_has_none"
    if not name_near(chosen, quote_line, lines, registry, radius=3):
        return False, "chosen_name_not_near"
    return True, "ok"
