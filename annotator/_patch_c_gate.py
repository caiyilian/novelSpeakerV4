"""给 C 阶段加"B/C 标签一致"闸门：C 判成立但另起炉灶的，视为不可靠，不采纳。"""
import io
import pathlib

p = pathlib.Path(__file__).resolve().parent / "inline_review.py"
s = io.open(p, encoding="utf-8").read()

old = '''            if not label or len(label) > 12:
                label = b_suggest.get(d, "")
            if label:
                accepted[d] = label'''
new = '''            if not label or len(label) > 12:
                label = b_suggest.get(d, "")
            # 采纳闸门：C 的新标签必须与 B 的举报一致，否则视为另起炉灶，不采纳
            b_lab = b_suggest.get(d, "")
            if b_lab and label and label != b_lab:
                continue
            if label:
                accepted[d] = label'''
assert old in s, "anchor not found"
io.open(p, "w", encoding="utf-8").write(s.replace(old, new))
print("patched")
