import sys, pathlib
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import chat

for f in sorted((ROOT / "work" / "inline").glob("vol*_e2dry_b_prompt_run*.txt")):
    txt = f.read_text(encoding="utf-8")
    probe = txt + "\n\n只回答一个字：好"
    try:
        c, u = chat("deepseek-flash", [{"role": "user", "content": probe}],
                    max_tokens=4, temperature=0.0, timeout=300, tag="e2-tokprobe")
        print(f.name, "chars", len(txt), "est", int(len(txt) * 0.64),
              "actual_prompt_tokens", u.get("prompt_tokens"), flush=True)
    except Exception as e:
        print(f.name, "FAIL", str(e)[:150], flush=True)
