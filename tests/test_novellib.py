"""novellib 包的测试：llm（缓存/限流/截断/结构化修正）+ evidence（证据校验）。

不调真实模型，全部本地逻辑验证。三环任何一环改动这个包都必须先过这里。
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from novellib import evidence, llm  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'✅' if cond else '❌'} {name}  {detail if not cond else ''}")
    if not cond:
        FAILED.append(name)


# ---------------------------------------------------------------- llm


def test_cache_key() -> None:
    msgs = [{"role": "user", "content": "abc"}]
    k1 = llm._key("t", "m", msgs, 100)
    k2 = llm._key("t", "m", msgs, 100)
    k3 = llm._key("t2", "m", msgs, 100)
    k4 = llm._key("t", "m", msgs, 200)
    check("相同输入同键", k1 == k2)
    check("task_key 影响键", k1 != k3)
    check("max_tokens 影响键", k1 != k4)


def test_cache_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        llm.configure(cache_dir=td)
        key = "k1"
        check("未写入前 miss", llm._cache_get(key) is None)
        llm._cache_put(key, "hello", {"prompt_tokens": 7})
        hit = llm._cache_get(key)
        check("写入后可读", hit is not None and hit["content"] == "hello")
        check("usage 保留", hit["usage"]["prompt_tokens"] == 7)


def test_truncation() -> None:
    check("finish=length 判定截断",
          llm.check_no_truncation("x", {"_finish_reason": "length"}) is not None)
    check("finish=stop 通过",
          llm.check_no_truncation("x", {"_finish_reason": "stop"}) is None)
    check("completion==max 判定触顶",
          llm.check_no_truncation("x", {"_finish_reason": "stop",
                                        "completion_tokens": 30000,
                                        "_max_tokens": 30000}) is not None)
    check("completion=max-1 通过",
          llm.check_no_truncation("x", {"_finish_reason": "stop",
                                        "completion_tokens": 29999,
                                        "_max_tokens": 30000}) is None)


def test_empty_check() -> None:
    fn = llm.check_not_empty()
    check("空字符串拒绝", fn("") is not None)
    check("纯空白拒绝", fn("  \n ") is not None)
    check("有内容通过", fn("D1|罗伦斯") is None)


def test_line_count() -> None:
    fn = llm.check_line_count(100, tolerance=0.10)
    ok = "\n".join(f"D{i}|x" for i in range(100))
    check("行数正确通过", fn(ok) is None)
    check("行数不足拒绝", fn("\n".join(f"D{i}|x" for i in range(50))) is not None)
    check("行数超出拒绝", fn("\n".join(f"D{i}|x" for i in range(200))) is not None)


def test_rate_limiter() -> None:
    lim = llm.RateLimiter(rpm=3, window=0.4)
    t0 = time.time()
    for _ in range(3):
        lim.acquire()
    check("配额内不阻塞", time.time() - t0 < 0.3)
    t1 = time.time()
    lim.acquire()
    check("超配额会等待", time.time() - t1 > 0.2)


def test_structured_repair() -> None:
    orig = llm._raw_chat
    calls = {"n": 0}

    def fake(model, messages, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return "不是JSON", {"prompt_tokens": 100, "completion_tokens": 5,
                                "_finish_reason": "stop"}
        return '{"ok": true}', {"prompt_tokens": 50, "completion_tokens": 5,
                                "_finish_reason": "stop"}

    llm._raw_chat = fake
    try:
        data, usage = llm.structured(
            "m", [{"role": "user", "content": "x"}],
            validate=lambda d: None if d.get("ok") else "缺 ok",
            tag="t", use_cache=False)
        check("首轮非法→次轮修正成功", data == {"ok": True})
        check("共 2 次调用", calls["n"] == 2, str(calls["n"]))
        check("usage 累加", usage["prompt_tokens"] == 150, str(usage))
    finally:
        llm._raw_chat = orig


def test_parse_pipe_lines() -> None:
    text = "D1|赫萝|发声动作\n表头|忽略\n\n```\nD2|罗伦斯|心想\n```\n---\n"
    rows = llm.parse_pipe_lines(text, min_fields=2)
    check("解析出 2 条", len(rows) == 2, str(rows))
    check("跳过代码围栏", any(r[0] == "D2" for r in rows))


# ---------------------------------------------------------------- evidence

NAMES = ["罗伦斯", "赫萝", "艾凡"]
TEXT = ("「这是最后一件了吧？」\n"
        "罗伦斯暗自嘀咕说：「果然没错。」\n"
        "赫萝回答：「当然啦。」\n"
        "「叩」的一声，阿洛德敲了敲门。\n"
        "所谓「生意」，就是买卖。\n")


def test_evidence_v2() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "发声动作", "罗伦斯暗自嘀咕", TEXT)
    check("V2 拒绝「罗伦斯嘀咕→无人称」", not r.accept, f"{r.rule} {r.reason}")
    r2 = v.verify("无人称引语", "发声动作", "赫萝回答", TEXT)
    check("V2 拒绝「赫萝回答→无人称」", not r2.accept, f"{r2.rule} {r2.reason}")


def test_evidence_v1() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "心想", "罗伦斯", TEXT)
    check("V1 拒绝「无人称+心想」", not r.accept, r.rule)


def test_evidence_v2b_caption() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "引用非对话", "罗伦斯苦笑着", TEXT,
                 quote="一副「早知道就不问了」的表情")
    check("V2b 拒绝神态字幕→无人称", not r.accept, f"{r.rule} {r.reason}")


def test_evidence_v4_fake() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "环境声", "原文里根本没有这段内容", TEXT)
    check("V4 拒绝编造证据", not r.accept, r.rule)


def test_evidence_v5_enum() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "我觉得像", "罗伦斯", TEXT)
    check("V5 拒绝非枚举类型", not r.accept, r.rule)


def test_evidence_v6_no_support() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("赫萝", "无直接证据", "无", TEXT)
    check("V6 拒绝无证据的具名判定", not r.accept, r.rule)


def test_evidence_accepts_legit() -> None:
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, NAMES)
    r = v.verify("无人称引语", "环境声", "「叩」的一声", TEXT, quote="叩")
    check("合法物体声→通过", r.accept, r.reason)
    r2 = v.verify("无人称引语", "引用非对话", "所谓「生意」，就是买卖", TEXT,
                  quote="生意")
    check("合法元语言→通过", r2.accept, r2.reason)
    r3 = v.verify("赫萝", "发声动作", "赫萝回答", TEXT)
    check("具名+发声证据→通过", r3.accept, r3.reason)


def test_bracket_domain() -> None:
    """一环用的 Domain：判"是不是对话"。"""
    v = evidence.Verifier(evidence.BRACKET_DOMAIN, NAMES)
    r = v.verify("非对话", "显式引述", "罗伦斯说道", TEXT)
    check("一环：显式引述却说非对话 → 拒绝", not r.accept, f"{r.rule} {r.reason}")
    r2 = v.verify("直接对白", "直接对白", "赫萝回答", TEXT)
    check("一环：合法对白 → 通过", r2.accept, r2.reason)


def test_v7_empty_label_immune() -> None:
    """V7：不许用「旁白吞并」空贴标签来免疫 V2。

    一环实测的坑：该标签被当作"支持是对话"，任何台词贴上去就免检。
    """
    v = evidence.Verifier(evidence.BRACKET_DOMAIN, ["罗伦斯", "赫萝"])
    t = "罗伦斯假装想了想，回答说「我不知道耶。」"
    r = v.verify("直接对白", "旁白吞并", "「我不知道耶。」", t)
    check("V7 拒绝无动作词的「旁白吞并」", not r.accept, f"{r.rule} {r.reason}")
    r2 = v.verify("直接对白", "旁白吞并", "罗伦斯假装想了想，回答说", t)
    check("V7 通过真含动作词的「旁白吞并」", r2.accept, r2.reason)


def test_v7_single_char_verb_trap() -> None:
    """单字动词陷阱：中文里「道」大量出现在"知道/味道"，「问」在"问题"。

    裸 in 检查会把这些当成说话动词。实测「「我不知道耶。」」曾被误判为"有动作动词"。
    """
    v = evidence.Verifier(evidence.BRACKET_DOMAIN, ["罗伦斯"])
    t = "罗伦斯回答说「我不知道耶。」"
    r = v.verify("直接对白", "显式引述", "「我不知道耶。」", t)
    check("单字「道」不因「知道」而误判", not r.accept, f"{r.rule} {r.reason}")
    # 双字动词可直接匹配
    r2 = v.verify("直接对白", "显式引述", "回答说", t)
    check("双字「回答」正常匹配", r2.accept, r2.reason)


def test_v4_rendered_text() -> None:
    """V4 的比对基必须与"喂给模型的文本"一致。

    历史：首轮 115 条 V4 全是假阳性 —— prompt 把「」换成《》以便高亮，
    模型回抄的 span 带《》，而校验比对原始 full_text 就找不到。
    """
    full = "罗伦斯暗自嘀咕说：「原来如此。」"
    rendered = "罗伦斯暗自嘀咕说：《原来如此。》"
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, ["罗伦斯"])

    # span 带《》，比对基是 rendered → 应通过
    r = v.verify("无人称引语", "环境声", "《原来如此。》", full,
                 rendered_text=rendered, quote="原来如此")
    check("V4 用 rendered_text 后不再假阳性", r.accept, f"{r.rule} {r.reason}")

    # 不传 rendered_text，但形态归一兜底也应通过
    r2 = v.verify("无人称引语", "环境声", "《原来如此。》", full, quote="原来如此")
    check("V4 形态归一兜底生效", r2.accept, f"{r2.rule} {r2.reason}")

    # 真编造仍必须拒绝 —— 修复不能变成放宽
    r3 = v.verify("无人称引语", "环境声", "完全不存在的一段内容", full,
                  rendered_text=rendered)
    check("V4 修复后真编造仍被拒", not r3.accept, f"{r3.rule} {r3.reason}")


def test_v4_normalize_marks() -> None:
    check("《》归一为「」",
          evidence._normalize_marks("《x》") == "「x」")
    check("『』归一为「」",
          evidence._normalize_marks("『x』") == "「x」")
    check("[] 归一为「」",
          evidence._normalize_marks("[x]") == "「x」")
    check("原文「」不变",
          evidence._normalize_marks("「x」") == "「x」")


def test_parse_evidence_line() -> None:
    got = evidence.parse_evidence_line(["D1", "无人称引语", "环境声", "「叩」的"])
    check("四段解析", got == ("D1", "无人称引语", "环境声", "「叩」的"), str(got))
    check("三段返回 None", evidence.parse_evidence_line(["D1", "x", "y"]) is None)


def main() -> None:
    for fn in (
        test_cache_key, test_cache_roundtrip, test_truncation, test_empty_check,
        test_line_count, test_rate_limiter, test_structured_repair,
        test_parse_pipe_lines, test_evidence_v2, test_evidence_v1,
        test_evidence_v2b_caption, test_evidence_v4_fake, test_evidence_v5_enum,
        test_evidence_v6_no_support, test_evidence_accepts_legit,
        test_bracket_domain, test_v4_rendered_text, test_v4_normalize_marks,
        test_v7_empty_label_immune,
        test_v7_single_char_verb_trap, test_parse_evidence_line,
    ):
        fn()
    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：{FAILED}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
