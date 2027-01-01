import sys, pathlib
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import chat
for m in ["sensenova-6.9-flash", "sensenova-6.8-flash-lite", "deepseek-flash"]:
    try:
        c, u = chat(m, [{"role": "user", "content": "回答一个字：好"}], max_tokens=16,
                    temperature=0.0, timeout=90, tag="e2-smoke")
        print(m, "OK", repr(c[:40]), u.get("prompt_tokens"), u.get("completion_tokens"), flush=True)
    except Exception as e:
        print(m, "FAIL", type(e).__name__, str(e)[:200], flush=True)
