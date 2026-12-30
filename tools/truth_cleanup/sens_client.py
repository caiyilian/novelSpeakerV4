"""Minimal client for the local SenseNova gateway (28-account pool).

The gateway at 127.0.0.1:18787 rotates accounts, cools down rate-limited ones
and exposes an OpenAI-compatible /v1/chat/completions endpoint.  This wrapper
only adds: bounded concurrency, retry with backoff, usage logging and a few
JSON helpers.  It deliberately does not implement its own key pool.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

def _load_gateway() -> tuple[str, str]:
    url = os.environ.get("SENSENOVA_BASE_URL", "").strip()
    key = os.environ.get("SENSENOVA_API_KEY", "").strip()
    if url and key:
        return url.rstrip("/"), key
    try:
        raw = (Path.home() / ".config/opencode/opencode.jsonc").read_text(encoding="utf-8")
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
_ROOT = Path(__file__).resolve().parents[2]
_LOG_PATH = Path(os.environ.get("SENSENOVA_USAGE_LOG", str(_ROOT / "work" / "_usage.jsonl")))


def _log(record: dict) -> None:
    try:
        _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _LOG_LOCK:
            with _LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass


class ChatError(RuntimeError):
    pass


def chat(
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout: int = 900,
    retries: int = 5,
    tag: str = "",
) -> tuple[str, dict]:
    """Return (content, usage). Raises ChatError after retries are exhausted."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = "unknown"
    started = time.time()

    for attempt in range(retries + 1):
        req = urllib.request.Request(
            BASE_URL + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY},
            method="POST",
        )
        try:
            with _SEM:
                with _OPENER.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", "ignore")
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("error"):
                raise ChatError(str(data["error"])[:300])
            content = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            usage["_finish_reason"] = data["choices"][0].get("finish_reason")
            _log({
                "ts": round(time.time(), 3),
                "tag": tag,
                "model": model,
                "elapsed": round(time.time() - started, 2),
                "attempt": attempt,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "finish": usage["_finish_reason"],
                "chars": len(content),
            })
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
            delay = min(30.0, 1.5 * (2 ** attempt))
            time.sleep(delay)
            continue
        break
    _log({"ts": round(time.time(), 3), "tag": tag, "model": model, "error": last_err})
    raise ChatError(last_err)


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    """Best-effort JSON extraction from model output."""
    text = text.strip()
    for candidate in (text,):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    m = _FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("no JSON object found")


def parse_pipe_lines(text: str, min_fields: int = 2) -> list[list[str]]:
    """Parse `A|B|C` lines, dropping headers, blanks and fences."""
    rows = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < min_fields:
            continue
        if parts[0].upper() in {"D编号", "ID", "编号"}:
            continue
        if set(parts[0]) <= set("-—= "):
            continue
        rows.append(parts)
    return rows
