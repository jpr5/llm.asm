#!/usr/bin/env python3
"""test_cards.py [--only TEXT] [--cards L4,..] [--table] -- the engines hold to server/internal/cards/cards.tsv, which says what has run on which card.

Every file of tests/real-headers.json.xz (test_real_headers.py: published files' headers, with a few layers) is started on every card of the
table, in fast and in exact mode, against stand-ins for the driver and the card that run no kernel.  What comes out, for each mode:
  +   it starts
  N   it is refused, and the kernels are there: under test (TIE_FAST=t, TIE_EXACT=t) it starts.  No card of this kind has run it
  K   it is refused under test, too: there are no kernels for it
The table's cell has to say the same: R, O and S are a start, B (too large for the card's memory) may be any.  A file that no row covers, or a row for
other files alone (--), is an error, so a hole that nobody has written down turns this red.

--table: the table alone is checked, its form and that it covers every file; needs no engine (ci-tree).
x86-64 Linux with nasm, aarch64 binutils and qemu-aarch64 (the DGX Spark's engine), no GPU."""
import argparse
import json
import lzma
import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "gpu")]
import cards                                        # noqa: E402
import test_real_headers as real                    # noqa: E402

NVIDIA = {"L4": ("CARD=l4", ""), "A10G": ("CARD=a10g", ""), "L40S": ("CARD=l40s", ""), "V100": ("", "70"),
          "PRO4500": ("TRACE_SMS=82", "120"), "PRO6000": ("TRACE_SMS=188", "120")}


class Nvidia:
    """the container's own engine, as the server starts it, and the op runtime for what is under test"""

    def __init__(self, card, folder):
        how, pack = NVIDIA[card]
        self.engine, self.under = (os.path.join(folder, "%s-%s" % (card, x)) for x in ("engine", "test"))
        gpu = {"L4": "TRACE_SMS=58 TRACE_ADA=1", "A10G": "", "L40S": "TRACE_SMS=142 TRACE_ADA=1"}.get(card, how)
        self.make = ["%s sh scripts/gpu/trace/link.sh gpu%s %s" % (gpu, pack or "86", shlex.quote(self.engine)),
                     "%s sh scripts/gpu/trace/%s %s %s" % (how, "link120.sh" if pack == "120" else "link.sh", "ops70" if pack == "70" else "ops", shlex.quote(self.under))]

    def starts(self, paths, mode, folder):
        env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
        r = subprocess.run([self.engine, "-m", paths[0], *(["--ple", paths[1]] if len(paths) > 1 else []), "-c", "64", "-t", "1", "--" + mode, "--worker"],
                           cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
        text = r.stderr.decode(errors="replace").strip()
        return r.returncode == 0 and "READY" in text, text.split("\n")[-1][-200:]

    def has(self, paths, mode, folder):
        return ops(self.under, paths, mode, folder)


class Amd:
    """the V710's container's own engine on a driver whose GPU runs nothing, and the op runtime with gfx11's kernels for what is under test.  ANY_SHAPE: without
    its list of mixtures' sizes (gpu/bm/amd/shapes.tsv), since these headers have a few layers of the files' alone; gpu/vfio/v710_test.py holds that list"""

    def __init__(self, card, folder):
        self.under, o = os.path.join(folder, card), "build/gpu/ops_gfx11"
        self.engine = os.path.join(folder, card + "-engine")
        self.make = ["sh scripts/gpu/g11run.sh > /dev/null", 'sh scripts/gpu/ops_gfx11.sh "$PWD/build/gpu/g11run/emuamd.o" > /dev/null',
                     "ld -static -nostdlib -z noexecstack -o %s $(cat %s/tieops.o-list) build/gpu/g11run/nullamd.o" % (shlex.quote(self.under), o),
                     'BM_FAMFLAGS=-DANY_SHAPE AMD_DRIVER_OBJ="$PWD/build/gpu/g11run/nullamd.o" sh scripts/gpu/vfio.sh amd-v710 > /dev/null',
                     "cp build/gpu/vfio/amd-v710/tie-gpu %s" % shlex.quote(self.engine)]
    starts = Nvidia.starts

    def has(self, paths, mode, folder):
        return ops(self.under, paths, mode, folder)


class Spark:
    """the ARM64 engine; what has kernels starts in it when it is asked for by name, so it says as much as Amd"""
    starts, make = None, ()

    def __init__(self, card, folder):
        self.engine = real.Spark(None)

    def has(self, paths, mode, folder):
        return self.engine.go(None, paths, mode, folder)


def ops(program, paths, mode, folder):
    ids = os.path.join(folder, "ids")
    with open(ids, "w") as o:
        o.write(",".join(str(300 + i) for i in range(20)))
    env = dict({k: v for k, v in os.environ.items() if not k.startswith("TIE_")}, TIE_MAX_SEQ="64", TIE_CARD="0", **{"TIE_EXACT" if mode == "exact" else "TIE_FAST": "t"},
               **({"TIE_PLE_PATH": paths[1]} if len(paths) > 1 else {}))
    r = subprocess.run([program, paths[0], "ids", ids, "2"], cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    return r.returncode == 0, real.said(r, 1)


def holds(cell, got, asked):
    """whether a letter of the table is what the engine did.  asked: it was asked whether the file may start, not for its kernels alone"""
    if cell == "B":
        return True
    return got == ("+" if cell in "ROS" else cell) if asked else (cell == "K") == (got == "K")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--cards", default="")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    table = cards.Table()
    bad = list(table.wrong)
    record = json.loads(lzma.open(real.RECORD).read())
    files = [f for f in record if f["arch"] != "-" and a.only in f["file"]]
    names, rows = [f["file"].split("/")[-1] for f in files], [table.row("start", cards.facts(f)) for f in files]
    bad += ["%s: %s" % (n, "no row of cards.tsv covers it" if r is None else "cards.tsv has it among other files alone (line %d)" % r.at)
            for n, r in zip(names, rows) if r is None or "--" in r.cells.values()]
    if a.table:                                     # planted: a card taken out of one row changes the engines' lists
        r = table.row("start", cards.facts(next(f for f in record if "gemma-4-31B" in f["file"])))
        before = cards.lists(table)
        r.cells["PRO4500"] = "NN"
        if cards.lists(table) == before:
            bad.append("a card taken out of a row changes no list of the engines")
    else:
        todo = [c for c in cards.CARDS if not a.cards or c in a.cards.split(",")]
        with tempfile.TemporaryDirectory(prefix="tie-cards-") as d:
            real.make("sh scripts/gpu/ops.sh > /dev/null", "sh scripts/gpu/ops_sm120.sh > /dev/null", "sh scripts/gpu/ops_sm70.sh > /dev/null", "sh scripts/gpu/vfio.sh nvidia-linux > /dev/null")
            engines = {c: (Spark if c == "SPARK" else Amd if c == "V710" else Nvidia)(c, d) for c in todo}
            for e in engines.values():
                if e.make:
                    real.make(*e.make)

            def go(job):
                n, f = job
                with tempfile.TemporaryDirectory(dir=d) as e:
                    paths, out = [], {}
                    for g in [f] + [g for g in record if g["arch"] == "-" and f["arch"] == "qwen4exp" and (g["repo"], os.path.dirname(g["file"])) == (f["repo"], os.path.dirname(f["file"]))]:
                        paths.append(os.path.join(e, "%d.gguf" % len(paths)))
                        real.write(paths[-1], g)
                    if len(paths) > 1:
                        os.symlink(paths[1], paths[0] + ".ple")
                    for c, x in engines.items():
                        for m in ("fast", "exact"):
                            w = os.path.join(e, "%s-%s" % (c, m))
                            os.mkdir(w)
                            ran, why = x.starts(paths, m, w) if x.starts else (False, "")
                            there, more = (True, "") if ran else x.has(paths, m, w)
                            out[c, m] = "+" if ran else "N" if there else "K", why or more
                    return out
            with ThreadPoolExecutor(int(os.environ.get("JOBS", "8"))) as pool:
                results = list(pool.map(go, zip(names, files)))
        print("%-52s %s" % ("fast, exact: what the engine does", " ".join("%-8s" % c for c in todo)))
        for n, r, got in zip(names, rows, results):
            print("%-52s %s" % (n[:52], " ".join("%-8s" % (got[c, "fast"][0] + got[c, "exact"][0]) for c in todo)))
            for c in todo if r else ():
                for i, m in enumerate(("fast", "exact")):
                    g, why = got[c, m]
                    if not holds(r.cells[c][i], g, engines[c].starts):
                        bad.append("%s on %s in %s mode: cards.tsv says %s, the engine %s%s" % (n, c, m, r.cells[c][i], g, ": " + why if why and g != "+" else ""))
    for b in bad:
        print("FAIL", b)
    print("test_cards: %d file(s), %d card(s), %d wrong" % (len(files), len(cards.CARDS), len(bad)))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
