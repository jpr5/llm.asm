#!/usr/bin/env python3
"""test_amd35.py TIEOPS CPU FOLDER [--pack gfx11] [--jobs N] [CASE...]: whole small Qwen3.5 files on AMD's kernels, without a GPU.

TIEOPS is the pack's tieops with emuamd.o in the driver's place (scripts/gpu/ops_gfx11.sh): its submits run on the wave32
emulator (gpu/bm/kernels/gfx11/tests/hw/cosim.py).  CPU is the engine for Qwen3.5 (build/asm-llm-qwen35), whose exact mode is the
contract's (tests/exact/models_test.py).  FOLDER gets the files (gen_fam_gguf.py) that aren't there.

  CASE  (FILE: synth-q35-FILE.gguf, and moe-X: synth-q35moe-X.gguf)
        FILE/LEN[:CHUNK]+N[,draft=ROWS[/MISS]][,fast][,ctx=C]: a prompt of LEN ids in chunks of CHUNK, and N written tokens, in a context of C.
        Exact mode: the scores after the prompt and after each token are the CPU engine's, byte for byte (the first ROWS_SEEN of them).
        draft: the model's own layer guesses, ROWS tokens a pass, and every MISSth guess is wrong (0: none is).  What the argmaxes read has
        every step's scores in it, in order.  fast: fast mode: the scores with drafts are those without, byte for byte, and without
        drafts they are near the CPU engine's.
What is chosen is always token CHOSEN (cosim.py --choose), so a guess is right but where a case makes it wrong."""
import argparse
import concurrent.futures as cf
import glob
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CASES = ["g4/1+1", "g4/9:4+3", "g4/40:16+1", "q4s/3+1", "27b/1+1", "27b/9+3", "27b/5+7,draft=2", "27b/5:4+7,draft=2/2", "27b/3+9,draft=4", "27b/9+9,draft=4/3", "27b/5+7,draft=4,ctx=11",
         "g4/9+3,fast", "27b/9+7,draft=4/3,fast"]
ROWS_SEEN, CHOSEN, CTX, NEAR = 256, 102, 64, 0.05


def ids(n):
    return ",".join(str((i * 791 + 101) % ROWS_SEEN) for i in range(n))


class Run:
    def __init__(self, a, case):
        m = re.fullmatch(r"([\w-]+)/(\d+)(?::(\d+))?\+(\d+)((?:,[\w=/]+)*)", case)
        if not m:
            sys.exit("not a case: %s" % case)
        self.a, self.case = a, case
        self.file, self.n, self.chunk, self.steps = os.path.join(a.folder, "synth-q35%s.gguf" % (m[1] if m[1].startswith("moe") else "-" + m[1])), int(m[2]), m[3] or "512", int(m[4])
        o = dict((x.split("=") + [""])[:2] for x in m[5].split(",") if x)
        self.ctx, self.fast, self.rows, self.miss = o.get("ctx", str(CTX)), "fast" in o, *(o.get("draft", "0/0") + "/0").split("/")[:2]
        self.dir = os.path.join(a.folder, re.sub(r"\W", "_", case))

    def tieops(self, name, draft):
        """what the argmaxes read, in order; [] and why"""
        d = os.path.join(self.dir, name)
        os.makedirs(d, exist_ok=True)
        for f in glob.glob(d + "/l/*"):
            os.unlink(f)
        with open(d + "/ids", "w") as f:
            f.write(ids(self.n))
        env = dict(os.environ, TIE_MAX_SEQ=self.ctx, TIE_CHUNK=self.chunk, **({"TIE_EXACT": "0", "TIE_FAST": "t"} if self.fast else {"TIE_EXACT": "t"}))     # (t: no card has run it)
        if draft:
            env.update(TIE_DRAFT="1", TIE_DRAFT_ROWS=self.rows, TIE_DRAFT_MISS=self.miss)
        cosim = os.path.join(ROOT, "gpu/bm/kernels/%s/tests/hw/cosim.py" % self.a.pack)
        r = subprocess.run([sys.executable, "-B", cosim, "--max-groups", "256", "--head-rows", str(ROWS_SEEN), "--choose", str(CHOSEN), "--logits", "l", "--",
                            self.a.tieops, self.file, "ids", "ids", str(self.steps)], cwd=d, env=env, capture_output=True, text=True)
        made = re.search(r"GEN_TOKENS:([\d,]+)", r.stdout)
        if r.returncode or not made or made[1] != ",".join([str(CHOSEN)] * self.steps):
            return [], "tieops: status %d, %s, %s" % (r.returncode, made and made[0], " | ".join(r.stderr.splitlines()[-3:]))
        if draft != ("drafting with" in r.stderr):
            return [], "tieops: drafts were%s asked for: %s" % ("" if draft else "n't", r.stderr[:300])
        got = [np.fromfile("%s/l/%d.f32" % (d, i), np.uint32)[:ROWS_SEEN] for i in range(len(glob.glob(d + "/l/*.f32")))]
        return got, ""

    def cpu(self, k):
        """the scores after the prompt and k written tokens"""
        out = os.path.join(self.dir, "cpu%d.f32" % k)
        subprocess.run([self.a.cpu, "-m", self.file, "-c", "2048", "--tokens", ",".join([ids(self.n)] + [str(CHOSEN)] * k), "-n", "1", "--exact", "--dump-logits", out, "-t", "2"],
                       check=True, capture_output=True)
        return np.fromfile(out, np.uint32)[:ROWS_SEEN]

    def go(self):
        want = [self.cpu(k) for k in range(self.steps)] if os.makedirs(self.dir, exist_ok=True) is None else []
        draft = self.rows != "0"
        if self.fast or not draft:
            got, why = self.tieops("plain", False)
            if len(got) != self.steps:
                return why or "%d argmaxes for %d steps" % (len(got), self.steps)
            for k, (g, w) in enumerate(zip(got, want)):
                f = np.abs(g.view(np.float32) - w.view(np.float32)).max() / np.abs(w.view(np.float32)).max()
                if not (f < NEAR if self.fast else (g == w).all()) or not g.any():
                    return "step %d: %d of %d scores aren't the CPU engine's, the farthest %.3g of the largest" % (k, (g != w).sum(), len(w), f)
            want = got
        if draft:
            got, why = self.tieops("draft", True)
            if why:
                return why
            if len(got) <= self.steps:
                return "%d argmaxes for %d steps: nothing was guessed" % (len(got), self.steps)
            at = 0
            for k, w in enumerate(want):
                while at < len(got) and (got[at] != w).any():
                    at += 1
                if at == len(got):
                    return "step %d with drafts: nobody computed its scores" % k
                at += 1
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tieops")
    ap.add_argument("cpu")
    ap.add_argument("folder")
    ap.add_argument("--pack", default="gfx11")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    a.tieops, a.cpu, a.folder = (os.path.abspath(x) for x in (a.tieops, a.cpu, a.folder))
    os.makedirs(a.folder, exist_ok=True)
    runs = [Run(a, c) for c in a.cases or CASES]
    for f in sorted({r.file for r in runs}):
        if not os.path.exists(f):
            subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", a.folder, "--only", os.path.basename(f)], check=True, stdout=subprocess.DEVNULL)
    bad = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for r, why in zip(runs, ex.map(Run.go, runs)):
            print("%s %s%s" % ("FAIL" if why else "ok  ", r.case, ": " + why if why else ""), flush=True)
            bad += bool(why)
    print("test_amd35: %d cases, %d wrong" % (len(runs), bad))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
