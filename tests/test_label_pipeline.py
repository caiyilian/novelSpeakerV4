# -*- coding: utf-8 -*-
"""Tests for the label normalizer + roster leak scanner (regression guards)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "src"))

import normalize_labels as nl  # noqa: E402
from check_roster import scan_py_files  # noqa: E402


class TableTest(unittest.TestCase):
    def test_tables_load_for_all_volumes(self):
        for v in range(1, 6):
            table = nl.load_table(v)
            self.assertFalse(table["_missing"], f"vol{v} table missing")
            self.assertGreater(len(table["map"]), 0)

    def test_cross_volume_alias_resolves_everywhere(self):
        for v in range(1, 6):
            table = nl.load_table(v)
            self.assertEqual(nl.resolve("贤狼赫萝", table)[0], "赫萝")


class RosterScanTest(unittest.TestCase):
    """The leak gate must catch strings but not comments/docstrings."""

    ROSTER = ["甲角色"]

    def _scan(self, source: str):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "probe.py"
            p.write_text(source, encoding="utf-8")
            return scan_py_files(d, self.ROSTER)

    def test_string_literal_is_caught(self):
        v = self._scan('X = "甲角色"\n')
        self.assertEqual(len(v), 1)

    def test_comment_is_ignored(self):
        v = self._scan("X = 1\n# 甲角色 只是注释\n")
        self.assertEqual(v, [])

    def test_docstring_is_ignored(self):
        v = self._scan('"""说明 甲角色 的用法"""\nX = 1\n')
        self.assertEqual(v, [])

    def test_prompt_string_still_caught(self):
        v = self._scan('PROMPT = """请参考 甲角色 的例子"""\n')
        self.assertEqual(len(v), 1)


if __name__ == "__main__":
    unittest.main()
