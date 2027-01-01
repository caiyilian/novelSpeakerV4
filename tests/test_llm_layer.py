"""llm_layer 的自测：不调真实模型，只验证缓存、限流、自检、结构化修正的逻辑。

真模型调用有成本，所以核心逻辑必须有纯本地的测试。
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.llm_layer as L  # noqa: E402

FAILED = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"✅ {name}")
    else:
        print(f"❌ {name} {detail}")
        FAILED.append(name)


def test_key_stability() -> None:
    msgs = [{"role": "user", "content": "abc"}]
    k1 = L._key("t", "m", msgs, 100)
    k2 = L._key("t", "m", msgs, 100)
    check("相同输入 → 相同缓存键", k1 == k2)
    k3 = L._key("t2", "m", msgs, 100)
    check("不同 task_key → 不同缓存键", k1 != k3)
    k4 = L._key("t", "m", msgs, 200)
    check("不同 max_tokens → 不同缓存键", k1 != k4)
    k5 = L._key("t", "m", [{"role": "user", "content": "abd"}], 100)
    check("内容不同 → 不同缓存键", k1 != k5)


def test_cache_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        old = L.CACHE_DIR
        L.CACHE_DIR = pathlib.Path(td)
        try:
            key = "abc123"
            check("未写入前 miss", L._cache_get(key) is None)
            L._cache_put(key, "hello", {"prompt_tokens": 10})
            hit = L._cache_get(key)
            check("写入后可读", hit is not None and hit["content"] == "hello")
            check("usage 保留", hit["usage"]["prompt_tokens"] == 10)
        finally:
            L.CACHE_DIR = old


def test_self_check_rejects() -> None:
    fn = L.check_line_count(100, tolerance=0.10)
    ok = "\n".join(f"D{i}|x" for i in range(100))
    check("行数正确 → 通过", fn(ok) is None)
    short = "\n".join(f"D{i}|x" for i in range(50))
    check("行数严重不足 → 拒绝", fn(short) is not None, str(fn(short)))
    many = "\n".join(f"D{i}|x" for i in range(200))
    check("行数严重超出 → 拒绝", fn(many) is not None)


def test_truncation_check() -> None:
    check("finish=length → 判定截断",
          L.check_no_truncation("x", {"_finish_reason": "length"}) is not None)
    check("finish=stop → 通过",
          L.check_no_truncation("x", {"_finish_reason": "stop"}) is None)
    # 历史漏检：completion 恰好等于 max_tokens，网关不回 finish=length
    check("completion == max_tokens → 判定触顶",
          L.check_no_truncation("x", {"_finish_reason": "stop",
                                      "completion_tokens": 30000,
                                      "_max_tokens": 30000}) is not None)
    check("completion 略小于 max_tokens → 通过",
          L.check_no_truncation("x", {"_finish_reason": "stop",
                                      "completion_tokens": 29999,
                                      "_max_tokens": 30000}) is None)


def test_empty_output_check() -> None:
    fn = L.check_not_empty()
    check("空字符串 → 拒绝", fn("") is not None)
    check("纯空白 → 拒绝", fn("  \n\t ") is not None)
    check("有内容 → 通过", fn("D1|罗伦斯") is None)


def test_call_tail_guard() -> None:
    """call() 必须无条件拦截触顶，即使调用方没传 self_check。"""
    orig = L.chat

    def fake_chat(model, messages, **kw):
        return "x" * 100, {"prompt_tokens": 10, "completion_tokens": 99,
                           "_finish_reason": "stop"}

    L.chat = fake_chat
    try:
        # max_tokens=99，completion=99 → 应抛
        try:
            L.call("m", [{"role": "user", "content": "x"}], max_tokens=99,
                   tag="t", use_cache=False)
            check("触顶应抛错（即使没传 self_check）", False)
        except ValueError as exc:
            check("触顶应抛错（即使没传 self_check）", "触顶" in str(exc), str(exc))
    finally:
        L.chat = orig


def test_rate_limiter() -> None:
    lim = L.RateLimiter(rpm=3, window=0.4)
    t0 = time.time()
    for _ in range(3):
        lim.acquire()
    fast = time.time() - t0
    check("配额内不阻塞", fast < 0.3, f"耗时 {fast:.2f}s")
    t1 = time.time()
    lim.acquire()
    waited = time.time() - t1
    check("超配额会等待", waited > 0.2, f"等待 {waited:.2f}s")


def test_structured_repair_shape() -> None:
    """验证 structured 的修正轮次控制：不调真实模型，用假的 call 替换。"""
    calls = {"n": 0}
    orig_call = L.call

    def fake_call(model, messages, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return "这不是JSON", {"prompt_tokens": 100, "completion_tokens": 5}
        return '{"ok": true}', {"prompt_tokens": 50, "completion_tokens": 5}

    L.call = fake_call
    try:
        data, usage = L.structured(
            "m", [{"role": "user", "content": "x"}],
            validate=lambda d: None if d.get("ok") else "缺 ok",
            tag="t", use_cache=False)
        check("首轮非法 JSON → 第二轮修正成功", data == {"ok": True})
        check("共调用 2 次", calls["n"] == 2, f"实际 {calls['n']}")
        check("usage 累加", usage["prompt_tokens"] == 150, str(usage))
    finally:
        L.call = orig_call


def test_structured_gives_up() -> None:
    orig_call = L.call
    n = {"c": 0}

    def fake_call(model, messages, **kw):
        n["c"] += 1
        return '{"bad": 1}', {"prompt_tokens": 10}

    L.call = fake_call
    try:
        try:
            L.structured("m", [{"role": "user", "content": "x"}],
                         validate=lambda d: "缺 ok",
                         tag="t", use_cache=False, repair_rounds=1)
            check("校验持续失败应抛错", False)
        except ValueError as exc:
            check("校验持续失败抛 ValueError", "缺 ok" in str(exc), str(exc))
        check("失败时共调用 repair_rounds+1 次", n["c"] == 2, f"实际 {n['c']}")
    finally:
        L.call = orig_call


def main() -> None:
    test_key_stability()
    test_cache_roundtrip()
    test_self_check_rejects()
    test_truncation_check()
    test_empty_output_check()
    test_call_tail_guard()
    test_rate_limiter()
    test_structured_repair_shape()
    test_structured_gives_up()
    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：{FAILED}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
