#!/usr/bin/env python3
"""cards_list_test.py [--self-test] -- which model has run on which card stands in server/internal/cards/cards.tsv and nowhere else.

1. No program and no check has a list of its own: a line of a Go, Python, shell or make file, of a workflow or of a table that names a card
   (or AWS's machine with it) AND a model, or, but for comments, a card and that something has run, is an error.  What such a line is there for instead stands
   in tests/cards_list.txt, with the reason: FILE | a part of the line | why.  A line there that nothing needs is an error too.  The engines'
   own sources are test_cards.py's, which starts every file on every card; tests are free to name what they start, and the website is text.
2. scripts/dist/gpu-instances.tsv, tie start's order of preference, names no card that the table doesn't have for the row: the image without
   an operating system in exact mode, the container in fast mode.  So does the form confidential-nvidia-gb20x of models.tsv."""
import csv
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu"))
import cards                                        # noqa: E402

CARD = re.compile(r"\b(?:L4|L40S|A10G|V100|V710|RTX PRO|PRO ?[46][05]00|DGX Spark|SPARK|GB20B|g5|g6e?|g7e?)\b")
MODEL = re.compile(r"(?i)\b(?:qwen|gemma|llama|mistral|gpt-?oss|nemotron|granite|phi-?[34]|muse|deepseek|inkling)")
RAN = re.compile(r"\b(?:has|have|had) (?:not |never )?run\b|\bran on\b|\bonly on\b|\balone\b")
REMARK = re.compile(r"\s*(?:#|//)")
LOOKED = re.compile(r"\.(?:go|py|sh|mk|yml|tsv|json)$|(?:^|/)Makefile$")
NOT = re.compile(r"^(?:[0-9]+-engine|docs|gpu|changelog\.d|speeds|audit|tests(?!/exact/answers/families\.json)|scripts/site|aarch64|x86|shared)/|(?:_test\.go|_test\.py|/test\.sh|/testdata/.*|/test_[^/]*)$|^server/internal/cards/|^server/internal/start/images\.json$")
MACHINE = {"g5": "A10G", "g6": "L4", "g6e": "L40S", "g7": "PRO4500", "g7e": "PRO6000"}


def files():
    out = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [f for f in out if LOOKED.search(f) and not NOT.search(f) and os.path.isfile(os.path.join(ROOT, f))]


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
        return f.read()


def lists(texts, allowed):
    bad, used = [], set()
    for path, text in texts:
        for n, l in enumerate(text.split("\n"), 1):
            if len(l) < 4000 and CARD.search(l) and (MODEL.search(l) or RAN.search(l) and not REMARK.match(l)):
                why = [a for a in allowed if a[0] == path and a[1] in l]
                used.update(why)
                if not why:
                    bad.append("%s:%d: a card and what has run on it: ask cards.tsv (server/internal/cards, scripts/gpu/cards.py), or say in tests/cards_list.txt what else this is\n    %s"
                               % (path, n, l.strip()[:200]))
    return bad + ["tests/cards_list.txt: nothing needs this line: %s | %s" % a[:2] for a in allowed if a not in used]


def allowed():
    return [tuple(x.strip() for x in l.split(" | ", 2)) for l in read("tests/cards_list.txt").split("\n") if l.strip() and l[0] != "#"]


def instances(table, text, models):
    """gpu-instances.tsv and models.tsv against the table"""
    facts = cards.published()

    def ran(row, card, mode, disk, confidential=False):
        if row not in facts:
            return "no header of it in tests/real-headers.json.xz"
        cell = "."
        for what in (("noos", "start") if disk else ("start",)):
            r = table.row(what, facts[row])
            if r and cell == ".":
                cell = r.cells[card][mode]
        return None if cell == "R" or cell == "O" and not confidential else "cards.tsv has %s for it" % cell
    bad = []
    for l in text.split("\n"):
        if not l or l[0] == "#":
            continue
        row, disk, container = l.split("\t")
        for on, mode, what in ((disk, 1, "the image without an operating system, exact mode"), (container, 0, "the container, fast mode")):
            for m in on.split() if on != "-" else ():
                why = ran(row, MACHINE[m], mode, mode == 1)
                if why:
                    bad.append("gpu-instances.tsv: %s on a %s (%s), %s: %s" % (row, m, MACHINE[m], what, why))
    for r in csv.DictReader(models.split("\n"), delimiter="\t"):
        if "confidential-nvidia-gb20x" in (r["forms"] or "").split(","):
            why = ran(r["row"], "PRO6000", 1, True, True)
            if why:
                bad.append("models.tsv: %s, confidential-nvidia-gb20x: %s" % (r["row"], why))
    return bad


def self_test(table, order, models):
    """each kind of mistake, planted: has to be found"""
    bad = []
    planted = ('var ran = map[string]string{"qwen3": "L4 A10G"}', "# Gemma 4 on an RTX PRO 4500", 'if card == "L40S" { return "has not run there" }', "g7e qwen3-4b", 'say "an L4 alone"')
    for l in planted:
        if not lists([("server/x.go", l)], []):
            bad.append("a list that isn't found: " + l)
    if not lists([], [("server/x.go", "gone", "why")]):
        bad.append("an exception that nothing needs isn't found")
    row = next(l for l in order.split("\n") if l and l[0] != "#")
    first = MACHINE[row.split("\t")[2].split()[0]]
    for r in table.rows:                            # the card taken out of the table
        r.was, r.cells = r.cells, dict(r.cells, **({first: "NN"} if r.what == "start" else {}))
    if not any(row.split("\t")[0] in b for b in instances(table, order, models)):
        bad.append("%s taken out of cards.tsv isn't found" % first)
    for r in table.rows:
        r.cells = r.was
    return bad


def main():
    table, order, models = cards.Table(), read("scripts/dist/gpu-instances.tsv"), read("scripts/dist/models.tsv")
    bad = list(table.wrong)
    if "--self-test" in sys.argv[1:]:
        bad += self_test(table, order, models)
    l = [(f, read(f)) for f in files() if f != "scripts/dist/gpu-instances.tsv"]
    bad += lists(l, allowed()) + instances(table, order, models)
    print("\n".join(bad) or "cards_list_test: %d files without a list of their own" % len(l))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
