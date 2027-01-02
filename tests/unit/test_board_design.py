"""How the board pages show their values: the table and the notes."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SPACES = Path(__file__).parents[2] / "boards" / "spaces"
COMMON = SPACES / "common"
NODE = shutil.which("node")
PAGES = sorted(p.parent.name for p in SPACES.glob("*/index.html"))

DATA = r"""
const assert = require("assert");
globalThis.SPACE = { metric: "accuracy", primaryTitle: "Accuracy", averageColumns: [] };
const B = require(process.argv[2]);
const board = { averaged: ["X"], statistics: { confidence: 0.95 } };
const row = (i, primary, ci) => ({
  rank: i, rank_group: i, model: `lab/m${i}`, type: "vlm", primary, ci, average: {}, groups: {},
  datasets: { X: {} },
});
const three = [row(1, 0.9, [0.8, 1]), row(2, 0.6, [0.5, 0.7]), row(3, 0.5, null)];
const t = B.table(board, three, false);
// the score is next to the name, so a phone shows both
const first = ["Rank", "Group", "Model", "Accuracy", "95% CI", "Type"];
assert.deepStrictEqual(t.headers.slice(0, 6), first);
assert.deepStrictEqual([t.ties, t.score], ["Group", "Accuracy"]);
// the bar of a score starts at 0 and ends at 100%, so its length is the score
const bars = t.rows.map((r) => r[3].bar);
assert.deepStrictEqual(bars[0], { low: 0.8, high: 1, at: 0.9 });
assert.deepStrictEqual(bars[2], { low: 0.5, high: 0.5, at: 0.5 });  // no interval
assert.deepStrictEqual(t.rows[0][4], { text: "80.00 to 100.00", value: 80 });
// an error in years has no 100%: the longest bar is the highest value of the board
globalThis.SPACE.percent = false;
globalThis.SPACE.lowerIsBetter = true;
const years = B.table(board, [row(1, 4, [3, 5]), row(2, 8, [6, 10])], false);
assert.deepStrictEqual(years.rows.map((r) => r[3].bar.at), [0.4, 0.8]);
delete globalThis.SPACE.percent;
delete globalThis.SPACE.lowerIsBetter;
const plain = B.table({ averaged: ["X"] }, [{ ...row(1, 0.9), rank_group: undefined }], false);
assert.strictEqual(plain.ties, null);  // a board without statistics has no groups

console.log("ok");
"""

PAGE = r"""
const assert = require("assert");
require(process.argv[3]);
globalThis.SPACES = [];
globalThis.Board = require(process.argv[2]);
const els = {};
const node = (tag) => ({
  tag, value: "", textContent: "", hidden: false, children: [], dataset: {},
  pick() { this.value ||= this.children[0]?.value ?? ""; },
  replaceChildren(...c) { this.children = c; this.pick(); },
  appendChild(c) { this.children.push(c); this.pick(); return c; },
  setAttribute(k, v) { this[k] = v; },
  addEventListener(type, f) { this["on" + type] = f; },
  querySelectorAll: () => [],
});
const notes = ["\u2020", "\u2021"].map((mark) => ({ dataset: { mark }, hidden: false }));
globalThis.document = {
  getElementById: (id) => (id === "tab-samples" ? null : (els[id] ||= node(id))),
  createElement: node, createElementNS: (ns, tag) => node(tag),
  querySelectorAll: (q) => (q === "[data-mark]" ? notes : []),
};
const row = (i, group, more) => ({
  rank: i, rank_group: group, model: `lab/m${i}`, version: "v1", primary: 1 - i / 10,
  ci: [0.9 - i / 10, 1 - i / 10], average: {}, groups: {}, datasets: { X: { n: 4 } },
  complexity: { parameters: 10 ** (5 + i) }, ...more,
});
const rows = [row(1, 1), row(2, 1), row(3, 2, { test_overlap: true }), row(4, 3)];
globalThis.fetch = async (url) => {
  const body = url.includes("/refs") ? { tags: [] } : url.includes("/revision/") ? { sha: "s" }
    : { protocol: { ref: "p@v1" }, averaged: ["X"], datasets: [],
      statistics: { confidence: 0.95 } };
  const lines = rows.map((r) => JSON.stringify(r)).join("\n");
  return { ok: true, json: async () => body, text: async () => lines };
};
const { start } = require(process.argv[4]);
const table = () => els["board-table"].children[0];
const classes = () => table().children[1].children.map((tr) => tr.class || "");
const sort = (name) => table().children[0].children[0].children
  .map((th) => th.children[0]).find((b) => b.textContent === name).onclick();
(async () => {
  await start();
  assert.strictEqual(els.status.textContent, "");
  // the first group, which holds no significant difference, and a line before each other group
  assert.deepStrictEqual(classes(), ["leaders", "leaders", "next-group", "next-group"]);
  sort("Model");
  assert.deepStrictEqual(classes(), ["", "", "", ""]);  // another order has no groups
  sort("Rank");
  assert.deepStrictEqual(classes(), ["leaders", "leaders", "next-group", "next-group"]);
  const [dagger, double] = notes;
  assert.deepStrictEqual([dagger.hidden, double.hidden], [false, true]);  // only the marks in use
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _node(tmp_path: Path, script: str, *args: Path) -> None:
    file = tmp_path / "checks.js"
    file.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [str(NODE), str(file), *map(str, args)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_table(tmp_path: Path) -> None:
    _node(tmp_path, DATA, COMMON / "board.js")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_marks_the_groups_and_shows_the_notes_in_use(tmp_path: Path) -> None:
    _node(tmp_path, PAGE, COMMON / "board.js", SPACES / "brain" / "config.js", COMMON / "app.js")


@pytest.mark.parametrize("space", PAGES)
def test_every_page_starts_with_a_short_text(space: str) -> None:
    """The table comes soon on a phone: the details of the boards are in a part that opens."""
    page = (SPACES / space / "index.html").read_text(encoding="utf-8")
    intro = re.search(r'<p class="intro">(.*?)</p>', page, re.S)
    assert intro and len(re.sub(r"<[^>]+>", "", intro[1]).split()) <= 40
    assert '<details class="more">' in page
    if "not medical devices" in page:
        assert "not medical devices" in intro[1]  # a warning is not hidden
    for mark in re.findall(r"<p[^>]*>\s*&([dD]agger);", page):
        assert f'<p data-mark="&{mark};">' in page
