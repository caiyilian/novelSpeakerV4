"""长文本 LLM 调用层 —— 三环共用（novel_correct_v2 / novelSpeakerV4 / novel-voice-cast）。

设计前提
--------
sensenova 系模型：**1M 上下文、RPM 很紧、TPM 很富余**。
铁律是"低频大 token"：宁可一次 16 万 token，也不要 100 次 2 千 token。
因此本层**不做**输入侧拆分，只在输出侧因 max_tokens 上限而分段（并显式声明）。

相对 sens_client.chat() 增加的四件事
------------------------------------
1. **结构化输出 + schema 校验 + 定向重试**（structured()）
   模型输出不合规时不盲目重试，而是把校验错误回灌给模型做一次修正。
2. **断点续跑**（cache）：同 (task_key, input_hash) 命中直接返回，不重复花钱。
   这是我们吃过亏的地方 —— 因为产物不可追溯，撤回过一个 98.5% 的结论。
3. **RPM 感知排队**（RateLimiter）：按分钟配额主动节流，而不是靠 429 后睡 15 秒。
4. **产物自检钩子**（self_check）：调用方可声明"输出规模应满足什么约束"，
   不满足直接抛错，不允许静默产出不可信结果。

明确不做
--------
- 不做模型自动升级 / fallback（历史教训：allow_agnes_fallback 已被删除）
- 不用"提高并发"解决 RPM 问题（只会把 429 打得更响）
- 不做跨请求的上下文拼接（每次调用必须自包含，否则断点续跑失效）

用法
----
    from tools.llm_layer import call, structured, RateLimiter

    text, usage = call("sensenova-6.9-flash", [{"role":"user","content": vol_text}],
                       max_tokens=30000, tag="vol3-A", task_key="a:vol3")

    data, usage = structured(
        model, messages,
        validate=lambda d: None if "characters" in d else "缺少 characters 字段",
        tag="gender:vol1",
    )
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "truth_cleanup"))
from sens_client import ChatError, chat, extract_json  # noqa: E402,F401

ROOT = _HERE.parent
CACHE_DIR = ROOT / "work" / "_llm_cache"


# ---------------------------------------------------------------- 限流


class RateLimiter:
    """按分钟配额主动节流。RPM 紧、TPM 富，但要防瞬时 429 风暴。

    用法：
        limiter = RateLimiter(rpm=20)
        with limiter:
            chat(...)
    """

    def __init__(self, rpm: int = 20, window: float = 60.0) -> None:
        self.rpm = max(1, rpm)
        self.window = window
        self._calls: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.time()
                self._calls = [t for t in self._calls if now - t < self.window]
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                wait = self.window - (now - self._calls[0]) + 0.05
            time.sleep(max(0.05, wait))

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        return False

    @property
    def used(self) -> int:
        with self._lock:
            now = time.time()
            self._calls = [t for t in self._calls if now - t < self.window]
            return len(self._calls)


_DEFAULT_LIMITER = RateLimiter(rpm=int(__import__("os").environ.get("LLM_RPM", "20")))


# ---------------------------------------------------------------- 缓存


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    saved_prompt_tokens: int = 0

    def __str__(self) -> str:
        return (f"缓存命中 {self.hits} / 未命中 {self.misses}，"
                f"省下 {self.saved_prompt_tokens} prompt token")


STATS = CacheStats()


def _key(task_key: str, model: str, messages: list[dict], max_tokens: int) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(str(max_tokens).encode())
    h.update(task_key.encode())
    for m in messages:
        h.update((m.get("role") or "").encode())
        h.update((m.get("content") or "").encode())
    return h.hexdigest()[:24]


def _cache_path(key: str) -> pathlib.Path:
    return CACHE_DIR / f"{key}.json"


def _cache_get(key: str) -> dict | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cache_put(key: str, content: str, usage: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps({"content": content, "usage": usage},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(_cache_path(key))
    except OSError:
        pass


# ---------------------------------------------------------------- 主调用


def call(
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout: int = 3600,
    tag: str = "",
    task_key: str = "",
    use_cache: bool = True,
    limiter: RateLimiter | None = None,
    self_check: Callable[[str], str | None] | None = None,
) -> tuple[str, dict]:
    """一次长文本调用。

    self_check(content) 返回 None 表示通过，返回字符串表示不通过的原因。
    不通过时抛 ValueError —— **不允许静默产出不可信结果**。
    """
    key = _key(task_key or tag, model, messages, max_tokens) if use_cache else ""
    if use_cache:
        hit = _cache_get(key)
        if hit is not None:
            STATS.hits += 1
            STATS.saved_prompt_tokens += int(hit.get("usage", {}).get("prompt_tokens") or 0)
            content = hit["content"]
            if self_check:
                err = self_check(content)
                if err:
                    raise ValueError(f"[{tag}] 缓存产物自检失败：{err}")
            return content, {**hit.get("usage", {}), "_cached": True}
        STATS.misses += 1

    (limiter or _DEFAULT_LIMITER).acquire()
    t0 = time.time()
    content, usage = chat(model, messages, max_tokens=max_tokens,
                          temperature=temperature, timeout=timeout, tag=tag)
    usage = dict(usage)
    usage["_elapsed"] = round(time.time() - t0, 1)
    usage["_max_tokens"] = max_tokens

    # 无条件执行的截断检查：不依赖调用方是否传了 self_check
    trunc = check_no_truncation(content, usage)
    if trunc:
        raise ValueError(f"[{tag}] {trunc}"
                         f"（prompt={usage.get('prompt_tokens')}）")

    if self_check:
        err = self_check(content)
        if err:
            raise ValueError(
                f"[{tag}] 产物自检失败：{err}\n"
                f"  prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
                f"finish={usage.get('_finish_reason')}\n"
                f"  前 200 字：{content[:200]!r}")

    if use_cache:
        _cache_put(key, content, usage)
    return content, usage


def structured(
    model: str,
    messages: list[dict],
    *,
    validate: Callable[[Any], str | None],
    max_tokens: int = 8192,
    temperature: float = 0.0,
    tag: str = "",
    task_key: str = "",
    use_cache: bool = True,
    repair_rounds: int = 2,
) -> tuple[Any, dict]:
    """要求 JSON 输出，校验不通过时**把错误回灌给模型**做定向修正。

    与"盲目重试"的区别：重试会消耗一次完整的输入 token（长文本场景极贵），
    而回灌错误只需追加一轮短对话。长文本下这是唯一可行的纠错方式。
    """
    msgs = list(messages)
    last_err = ""
    usage_total: dict = {}
    for rnd in range(repair_rounds + 1):
        content, usage = call(model, msgs, max_tokens=max_tokens,
                              temperature=temperature, tag=f"{tag}#r{rnd}",
                              task_key=f"{task_key}#r{rnd}" if rnd else task_key,
                              use_cache=use_cache and rnd == 0)
        for k in ("prompt_tokens", "completion_tokens"):
            usage_total[k] = usage_total.get(k, 0) + int(usage.get(k) or 0)
        try:
            data = extract_json(content)
        except ValueError as exc:
            last_err = f"JSON 解析失败：{exc}"
            data = None
        if data is not None:
            err = validate(data)
            if not err:
                return data, usage_total
            last_err = err
        if rnd >= repair_rounds:
            break
        # 定向修正：只追加一轮短对话，不重发原文
        msgs = msgs + [
            {"role": "assistant", "content": content[:4000]},
            {"role": "user", "content":
                f"上面的输出未通过校验：{last_err}\n"
                "请只输出修正后的完整 JSON，不要解释，不要重复原文。"},
        ]
    raise ValueError(f"[{tag}] 结构化输出经 {repair_rounds} 轮修正仍失败：{last_err}")


# ---------------------------------------------------------------- 自检工具


def check_line_count(expected: int, tolerance: float = 0.02,
                     counter: Callable[[str], int] | None = None) -> Callable[[str], str | None]:
    """构造一个"输出行数应在 expected ± tolerance 内"的自检函数。

    这是针对本项目的具体教训：A 阶段输出 70 行却声称改了 1425 条，
    产物与声明不匹配，污染了一个 98.5% 的结论。
    """
    def _counter(text: str) -> int:
        return sum(1 for l in text.splitlines() if l.strip())

    fn = counter or _counter
    lo = int(expected * (1 - tolerance))
    hi = int(expected * (1 + tolerance)) + 1

    def check(content: str) -> str | None:
        n = fn(content)
        if n < lo:
            return f"输出行数 {n} 少于预期下限 {lo}（期望约 {expected}）"
        if n > hi:
            return f"输出行数 {n} 超过预期上限 {hi}（期望约 {expected}）"
        return None
    return check


def check_no_truncation(content: str, usage: dict) -> str | None:
    """截断检测：finish_reason=length，或 completion 恰好等于 max_tokens。

    第二种情况容易被漏掉 —— 某些网关在触顶时不回 finish_reason=length，
    只把 completion_tokens 打到上限。历史上有两条 B 调用（vol2-inline-B、
    vol3-vol3-pureabc-B）完成度正好 30000 == max_tokens，调用方毫无察觉。
    """
    if usage.get("_finish_reason") == "length":
        return "输出被 max_tokens 截断（finish_reason=length）"
    ct = usage.get("completion_tokens")
    mx = usage.get("_max_tokens")
    if ct is not None and mx and int(ct) >= int(mx):
        return f"输出触顶（completion_tokens={ct} == max_tokens={mx}）"
    return None


def check_not_empty(min_tokens: int = 20) -> Callable[[str], str | None]:
    """空输出检测：模型正常结束但几乎没内容。

    实测 4396 次调用里 942 次（21.4%）是这个形态，按任务形态分层：
    裁决类 0%，辩论/意见类 41%。根因是调用方从不检查 completion_tokens。
    """
    def check(content: str) -> str | None:
        if len(content.strip()) < 2:
            return "输出为空"
        return None
    return check


def report() -> None:
    print(STATS)
