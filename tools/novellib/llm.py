"""长文本 LLM 调用层（独立包，三环共用）。

三环：novel_correct_v2（OCR纠错）→ novelSpeakerV4（说话人标注）→ novel-voice-cast（有声书）。

设计前提
--------
sensenova 系：1M 上下文、**RPM 紧、TPM 富**。铁律"低频大 token"。
实测容量系数：**0.60–0.64 token/中文字**（卷1 全文 13.6 万字符 ≈ 8.5 万 token，
占 1M 窗口 8.5%）。全书 5 卷约 47 万 token。

因此本包**不做输入侧拆分**，只在输出侧因 max_tokens 上限而分段（并由调用方声明）。

四件事
------
1. structured()  结构化输出 + schema 校验 + **错误回灌定向修正**
   （不是盲目重发原文 —— 长文本下重发一次 8 万 token 代价极高）
2. cache         按内容哈希缓存，断点续跑。因为我们因产物不可追溯撤回过一个 98.5% 结论
3. RateLimiter   RPM 感知排队，不靠 429 后 sleep(15) 硬等
4. 自检钩子      截断/空输出/规模不符 → 直接抛错，不允许静默产出不可信结果

明确不做
--------
- 不做模型自动升级 / fallback（历史教训：allow_agnes_fallback 已被删除）
- 不用"提高并发"解决 RPM 问题（只会把 429 打得更响）
- 不做跨请求上下文拼接（每次调用必须自包含，否则断点续跑失效）

安装
----
    pip install -e tools/novellib
    # 或三环各自 vendor 本目录

    from novellib.llm import call, structured, RateLimiter
    from novellib.llm import check_no_truncation, check_line_count, check_not_empty
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import urllib.error
import urllib.request
import re

__all__ = [
    "call", "structured", "RateLimiter", "ChatError", "extract_json",
    "parse_pipe_lines", "check_no_truncation", "check_not_empty",
    "check_line_count", "report", "configure",
]

# ---------------------------------------------------------------- 网关


def _load_gateway() -> tuple[str, str]:
    url = os.environ.get("SENSENOVA_BASE_URL", "").strip()
    key = os.environ.get("SENSENOVA_API_KEY", "").strip()
    if url and key:
        return url.rstrip("/"), key
    try:
        raw = (pathlib.Path.home() / ".config/opencode/opencode.jsonc").read_text(
            encoding="utf-8")
        stripped = "\n".join(l for l in raw.splitlines() if not l.strip().startswith("//"))
        opts = json.loads(stripped)["provider"]["sensenova-pool"]["options"]
        url = url or str(opts.get("baseURL", "")).strip().rstrip("/")
        key = key or str(opts.get("apiKey", "")).strip()
    except Exception:
        pass
    return url or "http://127.0.0.1:18787/v1", key or "local-sensenova-pool"


BASE_URL, API_KEY = _load_gateway()
MAX_CONCURRENCY = int(os.environ.get("SENSENOVA_CONCURRENCY", "8"))

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SEM = threading.BoundedSemaphore(MAX_CONCURRENCY)
_LOG_LOCK = threading.Lock()
_CACHE_DIR = pathlib.Path(
    os.environ.get("NOVELLIB_CACHE", str(pathlib.Path.cwd() / "work" / "_llm_cache")))
_LOG_PATH = pathlib.Path(
    os.environ.get("NOVELLIB_USAGE_LOG", str(pathlib.Path.cwd() / "work" / "_usage.jsonl")))


def configure(cache_dir: str | pathlib.Path | None = None,
              usage_log: str | pathlib.Path | None = None) -> None:
    """三环各自配置自己的缓存与日志位置，避免写到别人的目录里。"""
    global _CACHE_DIR, _LOG_PATH
    if cache_dir is not None:
        _CACHE_DIR = pathlib.Path(cache_dir)
    if usage_log is not None:
        _LOG_PATH = pathlib.Path(usage_log)


class ChatError(RuntimeError):
    pass


def _log(record: dict) -> None:
    try:
        _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _LOG_LOCK:
            with _LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- 限流


class RateLimiter:
    """按分钟配额主动节流。"""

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


_DEFAULT_LIMITER = RateLimiter(rpm=int(os.environ.get("LLM_RPM", "20"))


                               )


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
    return _CACHE_DIR / f"{key}.json"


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
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps({"content": content, "usage": usage},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(_cache_path(key))
    except OSError:
        pass


# ---------------------------------------------------------------- 底层调用


def _raw_chat(model: str, messages: list[dict], *, max_tokens: int,
              temperature: float, timeout: int, retries: int,
              tag: str) -> tuple[str, dict]:
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = "unknown"
    started = time.time()

    for attempt in range(retries + 1):
        req = urllib.request.Request(
            BASE_URL + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + API_KEY},
            method="POST")
        try:
            with _SEM:
                with _OPENER.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", "ignore")
                    # 网关是 28 账号池轮换（sens_client.py 头注释："rotates accounts"）。
                    # 若不同账号落到不同后端，同一个 prompt 的结果会系统性偏移 ——
                    # 这可能是"temperature=0 仍大幅摆动"的另一个真因（不只是规则矛盾）。
                    # 记录可归因的标识，否则离群永远只能是"疑似"。
                    hdrs = {}
                    for k in ("x-request-id", "x-backend", "x-account",
                              "x-upstream", "server", "via"):
                        v = resp.headers.get(k)
                        if v:
                            hdrs[k] = v[:60]
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("error"):
                raise ChatError(str(data["error"])[:300])
            content = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            usage["_finish_reason"] = data["choices"][0].get("finish_reason")
            if hdrs:
                usage["_backend"] = hdrs
            _log({"ts": round(time.time(), 3), "tag": tag, "model": model,
                  "elapsed": round(time.time() - started, 2), "attempt": attempt,
                  "prompt_tokens": usage.get("prompt_tokens"),
                  "completion_tokens": usage.get("completion_tokens"),
                  "finish": usage["_finish_reason"], "chars": len(content),
                  "backend": hdrs})
            return content, usage
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            last_err = f"HTTP {exc.code}: {detail}"
            retryable = exc.code in (408, 409, 429, 500, 502, 503, 504)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            retryable = True
        except (KeyError, ValueError, ChatError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            retryable = True
        else:
            retryable = False
        if attempt < retries and retryable:
            time.sleep(min(30.0, 1.5 * (2 ** attempt)))
            continue
        break
    _log({"ts": round(time.time(), 3), "tag": tag, "model": model, "error": last_err})
    raise ChatError(last_err)


# ---------------------------------------------------------------- 自检


def check_no_truncation(content: str, usage: dict) -> str | None:
    """finish_reason=length，或 completion 恰好等于 max_tokens。

    第二种情况极易漏掉：某些网关触顶时不回 finish_reason=length，
    只把 completion_tokens 打到上限。历史上有两条 B 调用（30000==30000）因此
    被当作完整结果解析，其中一个整批错位后 eval 只有 11.65%（起点 97.19%）。
    """
    if usage.get("_finish_reason") == "length":
        return "输出被 max_tokens 截断（finish_reason=length）"
    ct = usage.get("completion_tokens")
    mx = usage.get("_max_tokens")
    if ct is not None and mx and int(ct) >= int(mx):
        return f"输出触顶（completion_tokens={ct} == max_tokens={mx}）"
    return None


def check_not_empty(min_chars: int = 2) -> Callable[[str], str | None]:
    """空输出检测。实测 4396 次调用里 942 次（21.4%）是 finish=stop 但几乎无内容。"""
    def check(content: str) -> str | None:
        if len(content.strip()) < min_chars:
            return f"输出为空（<{min_chars} 字符）"
        return None
    return check


def check_line_count(expected: int, tolerance: float = 0.02,
                     counter: Callable[[str], int] | None = None
                     ) -> Callable[[str], str | None]:
    """输出行数应在 expected ± tolerance 内。

    针对具体教训：A 阶段输出 70 行却声称改了 1425 条，产物与声明不匹配。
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


# ---------------------------------------------------------------- 主调用


def call(model: str, messages: list[dict], *, max_tokens: int = 8192,
         temperature: float = 0.0, timeout: int = 3600, tag: str = "",
         task_key: str = "", use_cache: bool = True,
         limiter: RateLimiter | None = None,
         self_check: Callable[[str], str | None] | None = None,
         retries: int = 5) -> tuple[str, dict]:
    """一次长文本调用。截断**无条件**拦截。"""
    key = _key(task_key or tag, model, messages, max_tokens) if use_cache else ""
    if use_cache:
        hit = _cache_get(key)
        if hit is not None:
            STATS.hits += 1
            STATS.saved_prompt_tokens += int(
                hit.get("usage", {}).get("prompt_tokens") or 0)
            content = hit["content"]
            if self_check:
                err = self_check(content)
                if err:
                    raise ValueError(f"[{tag}] 缓存产物自检失败：{err}")
            return content, {**hit.get("usage", {}), "_cached": True}
        STATS.misses += 1

    (limiter or _DEFAULT_LIMITER).acquire()
    t0 = time.time()
    content, usage = _raw_chat(model, messages, max_tokens=max_tokens,
                               temperature=temperature, timeout=timeout,
                               retries=retries, tag=tag)
    usage = dict(usage)
    usage["_elapsed"] = round(time.time() - t0, 1)
    usage["_max_tokens"] = max_tokens

    trunc = check_no_truncation(content, usage)
    if trunc:
        raise ValueError(f"[{tag}] {trunc}（prompt={usage.get('prompt_tokens')}）")

    if self_check:
        err = self_check(content)
        if err:
            raise ValueError(
                f"[{tag}] 产物自检失败：{err}\n"
                f"  prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')} "
                f"finish={usage.get('_finish_reason')}\n"
                f"  前 200 字：{content[:200]!r}")

    if use_cache:
        _cache_put(key, content, usage)
    return content, usage


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = _FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("no JSON object found")


def structured(model: str, messages: list[dict], *,
               validate: Callable[[Any], str | None],
               max_tokens: int = 8192, temperature: float = 0.0,
               tag: str = "", task_key: str = "", use_cache: bool = True,
               repair_rounds: int = 2) -> tuple[Any, dict]:
    """要求 JSON 输出；校验失败时把**错误回灌**给模型做定向修正。

    与"盲目重试"的区别：重试要重发一次完整输入（长文本 8 万 token 极贵），
    回灌错误只需追加一轮短对话。长文本下这是唯一可行的纠错方式。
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
        msgs = msgs + [
            {"role": "assistant", "content": content[:4000]},
            {"role": "user", "content":
                f"上面的输出未通过校验：{last_err}\n"
                "请只输出修正后的完整 JSON，不要解释，不要重复原文。"},
        ]
    raise ValueError(f"[{tag}] 结构化输出经 {repair_rounds} 轮修正仍失败：{last_err}")


def parse_pipe_lines(text: str, min_fields: int = 2,
                     require_id: bool = True) -> list[list[str]]:
    """解析 `A|B|C` 行，跳过表头、空行、代码围栏与分隔线。

    require_id=True（默认）时，第一字段必须是编号形态（`D12` 或纯数字），
    否则视为表头/噪声跳过。这是为了不让「表头|忽略」这类行混进结果 ——
    下游一旦按位置取值就会错位，而错位不会报错。
    """
    rows = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < min_fields:
            continue
        head = parts[0].upper()
        if head in {"D编号", "ID", "编号", "行号", "L编号"}:
            continue
        if head.startswith("D") and head[1:].isdigit():
            pass
        elif head.isdigit():
            pass
        elif require_id:
            continue
        if set(parts[0]) <= set("-—= "):
            continue
        rows.append(parts)
    return rows


def report() -> str:
    return str(STATS)
