# -*- coding: utf-8 -*-
"""Tests for the deterministic label normalizer."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "annotator"
sys.path.insert(0, str(HERE))

import normalize_labels as nl  # noqa: E402


def make_table(map_: dict, entities: list[str]) -> dict:
    return {"_missing": False, "map": map_, "entities": {c: {} for c in entities}}


class NonPersonTest(unittest.TestCase):
    def test_variants_collapse(self):
        for raw in ("无人称引语", "非人物发声", "非人物"):
            self.assertEqual(nl.canon_np(raw), "无人称引语")

    def test_other_labels_untouched(self):
        self.assertEqual(nl.canon_np("罗伦斯"), "罗伦斯")


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.table = make_table(
            {"贤狼赫萝": "赫萝", "伊弗": "芙洛儿", "叶克伯": "叶克柏", "商行老板": "商行的老板"},
            ["赫萝", "芙洛儿", "叶克柏", "罗伦斯", "商行的老板", "拉多培隆商行老板", "酒吧客人"],
        )

    def test_canonical_is_stable(self):
        self.assertEqual(nl.resolve("赫萝", self.table), ("赫萝", "none"))

    def test_exact_alias(self):
        self.assertEqual(nl.resolve("贤狼赫萝", self.table), ("赫萝", "exact"))
        self.assertEqual(nl.resolve("伊弗", self.table), ("芙洛儿", "exact"))

    def test_decision_affecting_labels_are_not_merged(self):
        # 商行老板 is a different (anonymous) shopkeeper in vol2, never the same
        # entity as 拉多培隆商行老板 — the table must keep them apart.
        self.assertEqual(nl.resolve("商行老板", self.table), ("商行的老板", "exact"))
        self.assertEqual(nl.resolve("拉多培隆商行老板", self.table),
                         ("拉多培隆商行老板", "none"))

    def test_honorific_prefix_only(self):
        self.assertEqual(nl.resolve("罗伦斯先生", self.table), ("罗伦斯", "prefix"))

    def test_role_suffix_is_never_absorbed(self):
        # "X手下/员工/成员" denote different people; must stay as-is.
        for label in ("罗伦斯手下", "赫萝的员工", "酒吧客人甲"):
            self.assertEqual(nl.resolve(label, self.table), (label, "none"))

    def test_spurious_prefix_not_applied(self):
        # a group name must not be swallowed by a longer similar canonical
        self.assertEqual(nl.resolve("雷玛里欧商行手下", self.table),
                         ("雷玛里欧商行手下", "none"))

    def test_unknown_label_passthrough(self):
        self.assertEqual(nl.resolve("谁都不是", self.table), ("谁都不是", "none"))


class NormalizeOutputTest(unittest.TestCase):
    def test_rewrites_only_label_column(self):
        table = make_table({"贤狼赫萝": "赫萝"}, ["赫萝"])
        text = "D1|贤狼赫萝\nD2|赫萝\n\nD3|无人称引语\n"
        out, stats = nl.normalize_output(text, table)
        lines = [l for l in out.splitlines() if l.strip()]
        self.assertEqual(lines, ["D1|赫萝", "D2|赫萝", "D3|无人称引语"])
        self.assertEqual(stats["rows"], 3)
        self.assertEqual(stats["exact"], 1)

    def test_missing_table_is_inert(self):
        table = {"_missing": True, "map": {}}
        out, stats = nl.normalize_output("D1|贤狼赫萝\n", table)
        self.assertEqual(out.strip(), "D1|贤狼赫萝")


if __name__ == "__main__":
    unittest.main()
