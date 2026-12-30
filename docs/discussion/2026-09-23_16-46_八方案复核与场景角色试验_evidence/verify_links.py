"""GET every external Markdown citation in the sibling report and save results."""
from __future__ import annotations

import json
import re
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / (HERE.name[: -len("_evidence")] + ".md")
URLS = sorted(set(re.findall(r"\]\((https?://[^)\s]+)\)", REPORT.read_text(encoding="utf-8"))))


def validate(url):
    attempts = []
    for route, proxies in [("proxy7890", {"http": "http://127.0.0.1:7890",
                                            "https": "http://127.0.0.1:7890"}),
                           ("direct", {})]:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
        req = urllib.request.Request(url, headers={"User-Agent": "novelSpeakerV4-reference-check/1.0"})
        try:
            with opener.open(req, timeout=25) as response:
                final_url = response.geturl()
                body = response.read(2048)
                ok = response.status == 200 and bool(body) and "login" not in final_url.lower()
                return {"url": url, "ok": ok, "status": response.status,
                        "route": route, "final_url": final_url, "sample_bytes": len(body)}
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"{route}: {type(exc).__name__}: {str(exc)[:150]}")
    return {"url": url, "ok": False, "attempts": attempts}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(validate, URLS))
    HERE.joinpath("link_validation.json").write_text(
        json.dumps({"report": str(REPORT), "count": len(URLS), "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(URLS), "passed": sum(x["ok"] for x in results),
                      "failed": [x["url"] for x in results if not x["ok"]]}, ensure_ascii=False))
    if not all(x["ok"] for x in results):
        raise SystemExit(1)
