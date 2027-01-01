#!/usr/bin/env python3
"""test_edges.py TIEOPS FOLDER [options] -- where the launches of every family read and write, for one request and for several, at the
contexts where a kernel's sum changes: no GPU, and no kernel's work (scripts/gpu/xemu/edges.py).

TIEOPS is linked against the tracing NVRM with TRACE_DATA=1 TRACE_GUARD=1 (scripts/gpu/trace/link.sh ops).  FOLDER gets the small models that
aren't there (tests/exact/gpu/gen_fam_gguf.py, aarch64/tests/gen_gguf.py).  A case: a model, exact or fast mode, 1, 2, 4 or 16 requests, and a
context that they fill to its last position, so that the last passes are those with the most to write.  For each: no launch reads or
writes outside what was allocated for it, and of launches side by side none writes where another one reads or writes.  A family that turns
several requests down is said, and which do is written down in ALONE: a family that starts to take several shows.

  --only TEXT      models whose name has it
  --slots N,..     (1,2,4,16)      --modes exact,fast      --contexts N,..     (those of the short list; --every: the long one)
  --jobs N         cases at a time (the CPUs, and 3 GB for each)
  --short N        each allocation counts as N bytes shorter: has to be found
  --code TIEOPS86  the kernels' sm86 form, for a Blackwell build's trace (link120.sh)
  --several TEXT   models with TEXT in their names take several requests, too, in this TIEOPS
  --json FILE      what was looked at"""
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from at_once import at_once  # noqa: E402
import test_left as left  # noqa: E402
import test_slots as t  # noqa: E402

TOP = t.TOP
SHORT = [64, 257, 512, 1025, 4096, 8193, 32768]
EVERY = sorted({16, 17, 63, 64, 65, 127, 128, 129} | {n + d for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32256, 32768, 65536) for d in (-1, 0, 1)} | {131072})
# every family, and of a family each file whose matrices or heads take other kernels
FAMILY = ["synth-ll-g4", "synth-ll-g4u", "synth-ll-q8", "synth-ll-h64", "synth-q2-g4", "synth-q2-h64", "synth-gr-g4", "synth-gr-h64", "synth-phi3-g4", "synth-q35-g4", "synth-q35-27b",
          "synth-q3moe-g4", "synth-q35moe-g4", "synth-gm-g16", "synth-gm-g8", "synth-gm-g8q", "synth-gm-a4b", "synth-gm-a4q", "synth-gm-ag", "synth-gm-e2q", "synth-gm-e2b",
          "synth-gptoss", "synth-gptoss-e", "synth-gptoss-q8", "synth-mu-g16", "synth-mu-mix", "synth-ink-g3", "synth-ink-gz", "synth-nm-g4", "synth-nl-g4", "synth-nl-g5",
          "synth-gh-g4", "synth-gh-g6"]
DENSE = ["synth-g2-q4k", "synth-g3-q6k", "synth-g4-mix", "synth-g4-turns", "synth-u3-q6k"]
LARGE = ["synth-q3moe-f4", "synth-q35moe-f4", "synth-nm-f4"]            # the shapes that fast mode's tiles take
SEVERAL = re.compile("synth-(g[234]|u3|q3moe|gptoss|gm-(g|a))")         # slots.inc s_sl_archs, and no layer that reads another one's cache


def make(folder, names):
    os.makedirs(folder, exist_ok=True)
    if any(n in DENSE and not os.path.exists("%s/%s.gguf" % (folder, n)) for n in names):
        with tempfile.TemporaryDirectory(dir=folder) as d:
            subprocess.run([sys.executable, TOP + "/aarch64/tests/gen_gguf.py", "--out", d], check=True, stdout=subprocess.DEVNULL)
            for n in DENSE:
                os.replace("%s/%s.gguf" % (d, n), "%s/%s.gguf" % (folder, n))
    todo = [n for n in names if n not in DENSE and not os.path.exists("%s/%s.gguf" % (folder, n))]
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        for r in pool.map(lambda n: subprocess.run([sys.executable, TOP + "/tests/exact/gpu/gen_fam_gguf.py", "--out", folder, "--only", n + ".gguf"],
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True), todo):
            if r.returncode:
                raise SystemExit("test_edges: " + r.stderr[-600:])


def case(tie, folder, name, mode, n, ctx, o):
    """-> (state, line, counts): ok, FAIL, or not (the engine refuses that)"""
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        model = t.with_context("%s/%s.gguf" % (folder, name), ctx, d)
        vocab = min(150000, t.vocab_of(model))
        r = np.random.default_rng(ctx * 64 + n)
        args, writes = [], min(3, ctx // 8)
        for i in range(n):                              # each fills its context: the first ones read alone, then all write to the last position
            ids = r.integers(300, vocab, ctx)
            with open("%s/ids%d" % (d, i), "w") as f:
                f.write(",".join(map(str, ids)))
            args += ["0", str(ctx - writes - (i % 2 if n > 1 else 0)), "ids%d" % i]
        env = dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="t", TIE_CACHED="1", TIE_PIECE="0", TIE_FILL="?")
        p = subprocess.run([tie, model, "slots", *args], cwd=d, env=env, capture_output=True, text=True, errors="replace")
        why = (p.stderr.strip().split("\n") or [""])[-1][:160]
        if p.returncode:
            return ("not" if p.returncode == 1 else "FAIL"), "status %d, %s" % (p.returncode, why), {}
        said = len(re.findall(r"^SLOT ", p.stdout, re.M))
        look = [sys.executable, TOP + "/scripts/gpu/xemu/edges.py", tie, d + "/trace.bin", "--json", d + "/seen"]
        look += ["--from", str(max(0, n - 1)), "--to", str(said)] if ctx > 1024 else ["--to", str(said)]
        look += ["--short", str(o["--short"])] * bool(o["--short"]) + (["--code", o["--code"]] if o["--code"] else [])
        e = subprocess.run(look, capture_output=True, text=True)
        told = [x for x in e.stdout.split("\n") if "outside" in x or "beside it" in x or x.startswith("edges: ") and " grid " in x or "writes into" in x]
        if e.returncode or told:
            return "FAIL", "\n      ".join(told[:3]) or (e.stdout + e.stderr)[-500:], {}
        with open(d + "/seen") as f:
            seen = json.load(f)
        at = {m[4]: int(m[1]) for m in re.finditer(r"^FILL (\d+) (\d+) (\d+) (\d+)$", p.stderr, re.M)}
        seen["sites"] = {}
        for va, (size, end, who) in seen.pop("written").items():
            site = left.site_name(tie, at[va]) if va in at else "tieops"
            was = seen["sites"].get(site)
            if was is None or end * was[0] > was[1] * size:
                seen["sites"][site] = size, end, who
        return "ok", "%d launches, %d pairs side by side (%.0f s)" % (sum(x[0] for x in seen["kernels"].values()), seen["pairs"], time.time() - t0), seen


def main():
    a, o = sys.argv[1:], {"--only": "", "--slots": "1,2,4,16", "--modes": "exact,fast", "--contexts": "", "--jobs": at_once(3), "--short": 0, "--code": "", "--json": "", "--several": ""}
    every = "--every" in a
    a = [x for x in a if x != "--every"]
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    tie, folder = map(os.path.abspath, a)
    o["--code"] = o["--code"] and os.path.abspath(o["--code"])
    names = [n for n in FAMILY + DENSE + LARGE if o["--only"] in n]
    make(folder, names)
    contexts = [int(x) for x in o["--contexts"].split(",") if x] or (EVERY if every else SHORT)
    todo = [(n, m, int(s), c) for c in contexts for n in names for m in o["--modes"].split(",") for s in o["--slots"].split(",") if s == "1" or SEVERAL.match(n) or o["--several"] and o["--several"] in n]
    count, wrong, pairs, kernels, sites, t0 = collections.Counter(), [], 0, {}, {}, time.time()
    with ThreadPoolExecutor(o["--jobs"]) as pool:
        jobs = {pool.submit(case, tie, folder, *x, o): x for x in todo}
        for j in as_completed(jobs):
            (n, m, s, c), (state, line, seen) = jobs[j], j.result()
            count[state] += 1
            print("%-4s %s, %s mode, %d requests, a context of %d: %s" % (state, n, m, s, c, line), flush=True)
            if state == "FAIL":
                wrong.append((n, m, s, c))
            pairs += seen.get("pairs", 0)
            for k, x in seen.get("sites", {}).items():  # (the fullest)
                if k not in sites or x[1] * sites[k][0] > sites[k][1] * x[0]:
                    sites[k] = [*x, "%s %s, %d requests, a context of %d" % (n, m, s, c)]
            for k, x in seen.get("kernels", {}).items():
                was = kernels.setdefault(k, [0, 0, 1 << 62, 0])
                kernels[k] = [was[0] + x[0], was[1] + x[1], min(was[2], x[2]), was[3] + x[3]]
    print("test_edges: %d cases in %.0f s: %d as they should be, %d refused by the engine, %d wrong; %d kernels, %d launches, %d pairs side by side" % (
        len(todo), time.time() - t0, count["ok"], count["not"], count["FAIL"], len(kernels), sum(x[0] for x in kernels.values()), pairs))
    for k, x in sorted(sites.items()):
        print("  %-26s written up to %d of the %d bytes asked for, by %s (%s)" % (k, x[1], x[0], x[2], x[3]))
    if o["--json"]:
        with open(o["--json"], "w") as f:
            json.dump({"kernels": kernels, "sites": sites, "wrong": wrong, "cases": len(todo)}, f)
    if o["--short"]:
        print("test_edges: allocations %d bytes shorter: %s" % (o["--short"], "found" if wrong else "NOT FOUND"))
        return int(not wrong)
    return int(bool(wrong) or not count["ok"])              # (no case at all: --only has a name that is in none)


if __name__ == "__main__":
    sys.exit(main())
