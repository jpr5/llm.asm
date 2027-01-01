#!/usr/bin/env python3
"""test_cards_tie.py -- tie build and the server take a model file for the same row of cards.tsv as scripts/gpu/cards.py does.

test_cards.py holds the engines to the table by cards.py's reading of a file.  This holds Go's to it: every file of tests/real-headers.json.xz
of a family that the table has, as it is and with its matrices in other types (header_files.py), is given to TestCardsAsTheTable
(server/internal/imagebuild), with what cards.py says of it for every card, mode and form of image.  Needs Go and no GPU."""
import json
import lzma
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "gpu")]
import cards                                        # noqa: E402
import header_files                                 # noqa: E402
import test_real_headers as real                    # noqa: E402


def cells(table, what, facts):
    """the letters for each card; noos: start's, where the image without an operating system has none of its own"""
    row = table.row(what, facts)
    out = dict(row.cells) if row else dict.fromkeys(cards.CARDS, "--")
    if what == "noos":
        start = cells(table, "start", facts)
        out = {c: "".join(start[c][i] if row is None or x == "." else x for i, x in enumerate(v)) for c, v in out.items()}
    return out


def main():
    table = cards.Table()
    families = {r.family for r in table.rows if r.what == "start"}
    with lzma.open(real.RECORD) as r:
        files = [f for f in json.loads(r.read()) if f["arch"] in families]
    with tempfile.TemporaryDirectory(prefix="tie-cards-") as d:
        asks = []
        for f in files:
            for change in [None] + header_files.CHANGES:
                g = header_files.changed(f, *change) if change else f
                if g:
                    path = os.path.join(d, "%d.gguf" % len(asks))
                    real.write(path, g)
                    facts = cards.facts(g)
                    asks.append({"path": path, "name": f["file"].split("/")[-1] + ("@%s-%s" % change if change else ""),
                                 "cells": {w: cells(table, w, facts) for w in ("start", "noos", "steer", "drafts", "several")}})
        if len(asks) < 100:
            sys.exit("test_cards_tie.py: only %d files" % len(asks))
        with open(os.path.join(d, "asks.json"), "w") as o:
            json.dump(asks, o)
        return subprocess.run(["go", "test", "-count=1", "-v", "-run", "^TestCardsAsTheTable$", "./internal/imagebuild"], cwd=os.path.join(HERE, "..", "server"),
                              env=dict(os.environ, CARDS_ASKS=os.path.join(d, "asks.json"))).returncode


if __name__ == "__main__":
    sys.exit(main())
