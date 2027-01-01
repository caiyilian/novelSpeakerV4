"""修复 C 阶段判定解析：模型输出 `D234|驳回|理由`（3 段），而解析代码要求 `成立` 后还有新标签。

改为：
  * `D编号|驳回|理由`             → 不采纳
  * `D编号|成立|新标签|理由`       → 采纳
  * `D编号|成立|理由`（缺新标签）  → 用 B 阶段举报的标签
"""
import io
import pathlib

p = pathlib.Path(__file__).resolve().parent / "inline_review.py"
s = io.open(p, encoding="utf-8").read()

old = '''        accepted = {}
        for p in c_rows:
            try:
                d = int(p[0][1:])
            except ValueError:
                continue
            if p[1].strip() == "成立" and len(p) > 2:
                accepted[d] = p[2].strip()'''
new = '''        # B 阶段举报的标签，供 C 只说"成立"而不给标签时兜底
        b_suggest = {}
        for p in b_rows:
            try:
                b_suggest[int(p[0][1:])] = p[1].strip()
            except ValueError:
                continue
        accepted = {}
        for p in c_rows:
            try:
                d = int(p[0][1:])
            except ValueError:
                continue
            verdict = p[1].strip()
            if verdict != "成立":
                continue
            label = p[2].strip() if len(p) > 2 else ""
            # 若第 3 段不像标签（太长/含标点），回退到 B 阶段的建议
            if not label or len(label) > 12:
                label = b_suggest.get(d, "")
            if label:
                accepted[d] = label'''
assert old in s
s = s.replace(old, new)
io.open(p, "w", encoding="utf-8").write(s)
print("patched")
