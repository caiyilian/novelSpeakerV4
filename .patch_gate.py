import pathlib

# 1) run_full: split_field 用自己的验收门
p = pathlib.Path(r"E:/projects/novel-voice-cast/scripts/run_full.py")
s = p.read_text(encoding="utf-8")

old = '''    profile_payload = read_json(group["profile_path"], {})
    profile_problems = validate_profile_payload(
        profile_payload,
        speakers,
        group_dialogues,
        novel_text,
        character_cards_text=cards,
    )
    force_profiles = bool(performance_config.get("force_profiles", False))
    backend = str(performance_config.get("profile_backend") or "split_field")'''

new = '''    profile_payload = read_json(group["profile_path"], {})
    backend_hint = str(performance_config.get("profile_backend") or "split_field")
    if backend_hint == "split_field":
        from app.core.profile_fields import validate_profile_payload_split_field

        profile_problems = validate_profile_payload_split_field(
            profile_payload,
            speakers,
            group_dialogues,
            novel_text,
            character_cards_text=cards,
            cast_path=_performance_cast_path(config),
        )
    else:
        profile_problems = validate_profile_payload(
            profile_payload,
            speakers,
            group_dialogues,
            novel_text,
            character_cards_text=cards,
        )
    force_profiles = bool(performance_config.get("force_profiles", False))
    backend = backend_hint'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("patched run_full validation dispatch")

# 2) 测试：新增 split_field 验收门用例
t = pathlib.Path(r"E:/projects/novel-voice-cast/tests/test_profile_fields.py")
ts = t.read_text(encoding="utf-8")
ts += '''

# --------------------------------------------------------------------------- #
# split_field acceptance gate (its own counterpart of validate_profile_payload)
# --------------------------------------------------------------------------- #


def _split_field_payload(temper=None):
    """Assemble a {meta, profiles} payload the way run_full does."""
    import hashlib as _hashlib

    entries, roster_fp = pf._roster_from_cast(["罗伦斯"], cast_path="")
    profiles, sidecars = {}, {}
    per_speaker = []
    for name in ("罗伦斯",):
        result = pf.build_character_profile(
            NOVEL, name, client=_client_for_all_fields(temper or {}), mode="fields",
            roster_fp=roster_fp,
        )
        profiles[name] = pf.to_legacy_validator_shape(result.profile)
        sidecars[name] = {"field_status": result.profile["field_status"],
                          "unverified_fields": result.profile["unverified_fields"]}
        per_speaker.append((name, result.payload["source_hash"]))
    source_hash = _hashlib.sha256(
        json.dumps({"roster": roster_fp, "per_speaker": sorted(per_speaker)},
                   ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "meta": {
            "backend": "split_field",
            "pipeline_version": pf.PROFILE_FIELDS_PIPELINE_VERSION,
            "prompt_signature": pf.PROFILE_FIELDS_PROMPT_SIGNATURE,
            "source_hash": source_hash,
            "roster_fingerprint": roster_fp,
            "target_speakers": ["罗伦斯"],
            "profile_sidecars": sidecars,
        },
        "profiles": profiles,
    }


def test_split_field_gate_accepts_a_clean_payload():
    payload = _split_field_payload()
    problems = pf.validate_profile_payload_split_field(
        payload, ["罗伦斯"], _dialogues(), NOVEL
    )
    assert problems == []


def test_split_field_gate_rejects_the_legacy_decision_path():
    payload = _split_field_payload()
    payload["profiles"]["罗伦斯"]["decision_path"] = "blind_dual_review_then_adjudication"
    problems = pf.validate_profile_payload_split_field(
        payload, ["罗伦斯"], _dialogues(), NOVEL
    )
    assert any("decision_path" in p for p in problems)


def test_split_field_gate_rejects_a_tampered_source_hash():
    payload = _split_field_payload()
    payload["meta"]["source_hash"] = "0" * 64
    problems = pf.validate_profile_payload_split_field(
        payload, ["罗伦斯"], _dialogues(), NOVEL
    )
    assert any("source hash" in p for p in problems)


def test_split_field_gate_rejects_a_missing_roster_fingerprint():
    payload = _split_field_payload()
    payload["meta"]["roster_fingerprint"] = ""
    problems = pf.validate_profile_payload_split_field(
        payload, ["罗伦斯"], _dialogues(), NOVEL
    )
    assert any("roster fingerprint" in p for p in problems)


def test_split_field_gate_rejects_a_payload_without_sidecars():
    payload = _split_field_payload()
    del payload["meta"]["profile_sidecars"]
    problems = pf.validate_profile_payload_split_field(
        payload, ["罗伦斯"], _dialogues(), NOVEL
    )
    assert any("profile_sidecars" in p for p in problems)


def test_roster_fingerprint_changes_when_the_roster_changes():
    a = [{"name": "甲", "aliases": [], "kind": "person"}]
    b = [{"name": "甲", "aliases": ["甲某"], "kind": "person"}]
    assert pf.roster_fingerprint(a) != pf.roster_fingerprint(b)


def test_direction_injection_marks_unverified_fields():
    payload = _split_field_payload({"stable_personality": '{"value": "", "quotes": []}'})
    injection = pf.to_direction_injection(
        payload["profiles"]["罗伦斯"], payload["meta"]["profile_sidecars"]["罗伦斯"]
    )
    assert pf.UNVERIFIED_MARK in injection
    assert "stable_personality" in injection


def test_direction_injection_recovers_status_from_the_sidecar():
    payload = _split_field_payload()
    profile = payload["profiles"]["罗伦斯"]
    assert "field_status" not in profile, "the stored profile must stay legacy-shaped"
    injection = pf.to_direction_injection(
        profile, payload["meta"]["profile_sidecars"]["罗伦斯"]
    )
    assert pf.UNVERIFIED_MARK not in injection
    assert "- narrative_role：" in injection
'''
t.write_text(ts, encoding="utf-8")
print("added split_field gate tests")
