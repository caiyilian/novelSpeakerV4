"""诊断 B 的判别力：真假阳性率对照。

问题：E2 两版 B 的召回都 ~0–1%。要去掉"B 只是在复述 A 的规则"这个混淆，
      直接测 B 的**判别力**：给 B 一批混在一起的条目，其中
        - 若干是 A 刚改过的（已知 B 判正确 → 无法救回）
        - 若干是**与 A 无关的随机未改动条目**，日志自己造错误、造正确，
          看 B 能不能区分「这条标注明显错」和「这条标注明显对」。

mock 构造（不与 gold 相关，用 strictly 可见的原文 + 标签一致性判断可行性）：
  对随机未改动条目 d（标注 L）：
    - "错版"：把标签改成 **不存在于该卷任何其他引语里的随机编号**，
             即给 B 一个**明显荒谬**的候选，看 B 是否会判「错误」。
              如果连这种荒谬候选 B 都判「正确」，说明 B 根本没看原文，只是在背书。
    - "对版"：保持原标签。
"""
import sys, json, pathlib, random, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import chat, parse_pipe_lines
from dataset import build_records, read_lines
import inline_labels as il
import abc_e2 as e2

W = ROOT / "work"
O = W / "inline"
NON = "无人称引语"


def main():
    vol = 4
    recs = build_records(vol)
    by_line = {}
    for r in recs:
        by_line.setdefault(r["line"], []).append(r["d"])
    lines = read_lines(ROOT / "data" / f"volume{vol}/novel.txt")
    start = e2.load_start(vol)
    reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
    # 只挑起点就正确的条目（clean），避免和真错混在一起
    gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    rnd = random.Random(20270101)
    clean = [r["d"] for r in recs if start.get(r["d"], "") == gold.get(r["d"], "")]
    pick = rnd.sample(clean, 30)

    # 构造两个 view：一半保持原标签，一半换成荒谬标签
    items = []
    for i, d in enumerate(pick):
        old = start[d]
        if i % 2 == 0:
            items.append({"d": d, "old": old, "new": old, "_truth": "对版(未改)"})
        else:
            absurd = "不存在的人名XYZ" if old != NON else "某个路人甲"
            items.append({"d": d, "old": old, "new": absurd, "_truth": "错版(荒谬候选)"})

    ctx = e2.render_context(vol, lines, {"all": recs, "by_line": by_line}, items, start, pad=8)
    dlist = e2.render_diff_list(items, 8, hide_a_reason=True)
    payload = f"{dlist}\n\n{ctx}\n\n{e2.B_RULES_DIFF}"
    print("prompt chars", len(payload), flush=True)
    for rep in (1, 2):
        b_raw, ub = chat("deepseek-flash",
                         [{"role": "system", "content": e2.B_SYSTEM_DIFF},
                          {"role": "user", "content": payload}],
                         max_tokens=8000, temperature=0.0, timeout=900,
                         tag=f"diag-b-raft-{rep}")
        (O / f"vol{vol}_diag_raff{rep}_B.txt").write_text(b_raw, encoding="utf-8")
        verd = {}
        for p in e2.pipe_rows(b_raw):
            verd[int(p[0][1:])] = p[1].strip()
        c = collections.Counter()
        for it in items:
            v = verd.get(it["d"], "（未审）")
            c[(it["_truth"], v)] += 1
        print(f"\nrep{rep}:")
        for k in sorted(c):
            print("  ", k, c[k])
        # 判别力：错版中判"错误"的比例 vs 对版中判"错误"的比例
        bad = [it for it in items if it["_truth"].startswith("错版")]
        good = [it for it in items if it["_truth"].startswith("对版")]
        hr = sum(1 for it in bad if verd.get(it["d"]) == "错误") / len(bad)
        fr = sum(1 for it in good if verd.get(it["d"]) == "错误") / len(good)
        print(f"   荒谬候选被识破率 {hr:.0%}（{len(bad)}条） / 正确标注被误驳率 {fr:.0%}（{len(good)}条）")
        for it in items[:6]:
            print("    sample", it["d"], it["old"], "->", it["new"], "|", verd.get(it["d"]), "|", it["_truth"])


main()
