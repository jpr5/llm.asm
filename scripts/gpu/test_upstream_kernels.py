#!/usr/bin/env python3
"""test_upstream_kernels.py BUILD [options] -- every kernel of upstream's that the NVIDIA engine is linked with is launched, and stays inside what was allocated: no GPU
(scripts/gpu/xemu/edges.py; a model with experts also whole, replay.py).  test_edges.py goes through the families on an A10G, where many of these kernels never come up: another card
takes them, another width, or only a row of the pack that is there for a case which no real file has.

BUILD: the folder that scripts/gpu/ops.sh has built into (build/gpu).  upstream_launches.txt, beside edges.py, has the launches: the program (which card), the row
that is brought to its turn, the model, the mode, the prompt's tokens and the context, and what is launched there.  A linked kernel
that no line launches, and a line that launches less than it says, are errors.  "Brought to its turn": in a copy of the program the rows of the pack before
that kernel's, for the same op, weights and family, are out of the way; "-P1 P2": the rows with these predicates are.

  --only TEXT      lines that have it (the kernels that are left out aren't missed then)
  --jobs N         cases at a time (the CPUs, and 3 GB for each)
  --short N        each allocation counts as N bytes shorter: has to be found"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from at_once import at_once  # noqa: E402
import test_edges as edges  # noqa: E402
import test_slots as t  # noqa: E402

CARDS = {"a10g": {"CARD": "a10g"}, "l4": {"CARD": "l4"}, "l40s": {"CARD": "l40s"}, "3090": {"TRACE_SMS": "82"}, "4090": {"TRACE_SMS": "128", "TRACE_ADA": "1"}}
QWEN4 = "qwen4-draft"
EXPERTS = re.compile("moe|qwen4")                       # their kernels read from lists that other launches write: these run whole, too (replay.py --bounds)
MODES = {"fast": {"TIE_EXACT": "0"}, "test": {"TIE_EXACT": "0", "TIE_FAST": "t"}, "exact": {"TIE_EXACT": "t"}}
OURS = ("ops_pack.o", "prog.o", "graph.o", "qmd3.o", "programs.o", "linux_main.o", "tok.o")
ROW, OP, WT, KERNEL, ARGS, PRED, BCLASS, FAM = 96, 0, 4, 24, 48, 64, 80, 84                      # ops.inc PE_*


def symbols(path, *how):
    return [x.split() for x in subprocess.run(["nm", *how, path], check=True, capture_output=True, text=True).stdout.split("\n") if x]


def linked(build):
    """upstream's kernels that our objects name"""
    ops, dense = build + "/ops/", build + "/ops-src/00-engine/kernels/sm86/dense/build/"
    ours = {x[-1] for o in OURS for x in symbols(ops + o, "-u")}
    there = {x[-1] for o in (dense + "kernels_sm86.o", ops + "q35_kernels.o", ops + "ma_kernels.o", ops + "ma_moe.o") for x in symbols(o, "--defined-only")}
    return {x for x in ours & there if re.match("(q35_|ma_)?k_", x)}


class Program:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.b = bytearray(f.read())
        at, n = struct.unpack_from("<Q", self.b, 32)[0], struct.unpack_from("<H", self.b, 56)[0]
        self.parts = [x for x in (struct.unpack_from("<IIQQQQ", self.b, at + 56 * i) for i in range(n)) if x[0] == 1]
        self.sym = {x[2]: int(x[0], 16) for x in symbols(path) if len(x) == 3}

    def at(self, va):
        return next(va - v + o for _, _, o, v, _, s in self.parts if v <= va < v + s)

    def without(self, preds, out):
        """the program without the rows whose predicates these are"""
        first, last = (self.at(self.sym[x] - d) + d for x, d in (("pack_table", 0), ("pack_table_end", 1)))
        b, out_of = bytearray(self.b), {self.sym[x] for x in preds}
        for o in range(first, last, ROW):
            if struct.unpack_from("<Q", b, o + PRED)[0] in out_of:
                struct.pack_into("<I", b, o + OP, 0x7fff0000)
        self.write(b, out)

    def write(self, b, out):
        with open(out, "wb") as f:
            f.write(b)
        os.chmod(out, 0o755)

    def alone(self, kernel, out):
        """the program with the first row of KERNEL at its turn"""
        u4 = lambda o, k: struct.unpack_from("<I", self.b, o + k)[0]  # noqa: E731
        who = lambda o: struct.unpack_from("<Q", self.b, o + KERNEL) + struct.unpack_from("<Q", self.b, o + ARGS)  # noqa: E731
        first = self.at(self.sym["pack_table"])
        rows = range(first, first + self.sym["pack_table_end"] - self.sym["pack_table"], ROW)
        mine = next(o for o in rows if who(o)[0] == self.sym[kernel])
        b = bytearray(self.b)
        for o in range(first, mine, ROW):
            if all(u4(o, k) == u4(mine, k) for k in (OP, WT, FAM)) and who(o) != who(mine):
                if u4(o, BCLASS) == u4(mine, BCLASS) or u4(mine, BCLASS) == 3:
                    struct.pack_into("<I", b, o + OP, 0x7fff0000)
                elif u4(o, BCLASS) == 3:                        # (one row or many: it stays for the other)
                    struct.pack_into("<I", b, o + BCLASS, 3 - u4(mine, BCLASS))
        self.write(b, out)


def case(progs, names, folder, line, o):
    card, row, model, mode, ids, ctx, want = line
    with tempfile.TemporaryDirectory() as d:
        tie = "%s/%s" % (folder, "tie-" + card)
        if row != "-":
            progs[card].alone(row, d + "/tie") if row[0] != "-" else progs[card].without(row[1:].split(), d + "/tie")
            tie = d + "/tie"
        ple = "%s/%s.gguf.ple" % (folder, model)
        f = t.with_context("%s/%s.gguf" % (folder, model), ctx, d)
        vocab = min(150000, t.vocab_of(f))
        with open(d + "/ids", "w") as g:
            g.write(",".join(map(str, np.random.default_rng(ctx + ids).integers(min(300, vocab // 2), vocab, ids))))
        env = dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_CACHED="1", TIE_PIECE="0", TIE_FILL="?", **MODES[mode])
        if os.path.exists(ple):
            env["TIE_PLE_PATH"] = ple
        p = subprocess.run([tie, f, "ids", "ids", "4"], cwd=d, env=env, capture_output=True, text=True, errors="replace")
        if p.returncode:
            return "status %d, %s" % (p.returncode, (p.stderr.strip().split("\n") or [""])[-1][:200]), set()
        e = subprocess.run([sys.executable, HERE + "/xemu/edges.py", tie, d + "/trace.bin", "--json", d + "/seen", *(["--short", str(o["--short"])] if o["--short"] else [])],
                           capture_output=True, text=True)
        told = [x for x in e.stdout.split("\n") if "outside" in x or "beside it" in x or "writes into" in x]
        if e.returncode or told:
            return " / ".join(told[:3]) or (e.stdout + e.stderr)[-400:], set()
        if EXPERTS.search(model):
            e = subprocess.run([sys.executable, HERE + "/xemu/replay.py", tie, d + "/trace.bin", "--bounds", "--stop-at-argmax", "2", "--head-ctas", "4"],
                               capture_output=True, text=True)
            if e.returncode:
                return "run whole: " + (e.stdout + e.stderr).strip()[-400:], set()
        with open(d + "/seen") as g:
            ran = {y for x in json.load(g)["kernels"] for y in names[card].get(x, [x])}     # (a mark can stand at a kernel's address)
        return "launches no " + ", ".join(want - ran) if want - ran else "", ran


def main():
    a, o = sys.argv[1:], {"--only": "", "--list": 0, "--jobs": at_once(3), "--short": 0}
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 1:
        sys.exit(__doc__)
    build = os.path.abspath(a[0])
    folder = build + "/edges/gguf"
    lines, never = [], {}
    with open(HERE + "/xemu/upstream_launches.txt") as f:
        for x in f:
            c = [y.strip() for y in x.split("|")]
            if x.strip() and x[0] != "#" and c[0] == "never":
                never[c[1]] = c[2]
            elif x.strip() and x[0] != "#" and o["--only"] in x:
                lines.append((c[0], c[1], c[2], c[3], int(c[4]), int(c[5]), set(c[6].split())))
    edges.DENSE = edges.DENSE + ["synth-q3-q4km"]
    edges.make(folder, sorted({x[2] for x in lines} - {QWEN4}))
    if any(x[2] == QWEN4 for x in lines) and not os.path.exists("%s/%s.gguf.ple" % (folder, QWEN4)):
        subprocess.run([sys.executable, edges.TOP + "/tests/exact/gpu/test_draft.py", "--save", "%s/%s.gguf" % (folder, QWEN4)], check=True, stdout=subprocess.DEVNULL)
    progs, names = {}, {}
    for card in {x[0] for x in lines}:
        tie = "%s/tie-%s" % (folder, card)
        subprocess.run(["sh", HERE + "/trace/link.sh", "ops", tie], env=dict(os.environ, TRACE_DATA="1", TRACE_GUARD="1", **CARDS[card]), check=True, stdout=subprocess.DEVNULL)
        progs[card] = p = Program(tie)
        at = {}
        for k, v in p.sym.items():
            at.setdefault(v, []).append(k)
        names[card] = {k: x for x in at.values() for k in x}
    wrong, ran, all_ = 0, set(), linked(build)
    with ThreadPoolExecutor(o["--jobs"]) as pool:
        for x, (why, k) in zip(lines, pool.map(lambda x: case(progs, names, folder, x, o), lines)):
            print("%-4s %s, %s, %s mode, %d tokens of %d%s" % ("FAIL" if why else "ok", x[0], x[2], x[3], x[4], x[5], ("" if x[1] == "-" else ", %s's turn" % x[1]) + (": " + why if why else "")), flush=True)
            wrong += bool(why)
            ran |= k & all_
            if o["--list"]:
                print("     " + " ".join(sorted(k & all_)))
    left = set() if o["--only"] else all_ - ran - set(never)
    for k in sorted(left):
        print("FAIL %s is linked, and no line of upstream_launches.txt launches it" % k)
    for k in sorted(set(never) & ran):
        print("FAIL %s is launched, and stands under never" % k)
    print("test_upstream_kernels: %d cases, %d wrong; %d of upstream's kernels are linked, %d launched, %d never" % (len(lines), wrong, len(all_), len(ran), len(never)))
    if o["--short"]:
        print("test_upstream_kernels: allocations %d bytes shorter: %s" % (o["--short"], "found" if wrong else "NOT FOUND"))
        return int(not wrong)
    return int(bool(wrong or left or set(never) & ran))


if __name__ == "__main__":
    sys.exit(main())
