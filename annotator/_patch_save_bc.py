"""让 inline_experiment.run_bc 把 B/C 的原始输出存盘（之前只在内存里，无法诊断）。"""
import io
import pathlib

p = pathlib.Path(__file__).resolve().parent / "inline_experiment.py"
s = io.open(p, encoding="utf-8").read()

old = '''    b_raw = irv.run(vol, text, model_b, irv.B_SYSTEM, irv.B_RULES,
                    f"vol{vol}-{tag}-B", 30000)'''
new = '''    b_raw = irv.run(vol, text, model_b, irv.B_SYSTEM, irv.B_RULES,
                    f"vol{vol}-{tag}-B", 30000)
    (WORK / "inline" / f"vol{vol}_{tag}_B.txt").write_text(b_raw, encoding="utf-8")'''
assert old in s
s = s.replace(old, new)

old2 = '''    print(f"    C {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')}", flush=True)'''
new2 = '''    print(f"    C {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')}", flush=True)
    (WORK / "inline" / f"vol{vol}_{tag}_C.txt").write_text(c_raw, encoding="utf-8")'''
assert old2 in s
s = s.replace(old2, new2)

io.open(p, "w", encoding="utf-8").write(s)
print("patched")
