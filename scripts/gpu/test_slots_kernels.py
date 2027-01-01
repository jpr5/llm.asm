#!/usr/bin/env python3
"""test_slots_kernels.py TIEOPS [TEXT] [--planted] [--blackwell]: several requests in one pass (gpu/bm/runtime/ops/slots.inc): there is a kernel for every call of every way
that a pass can be put together, on every card that takes several, without a GPU or the models.

TIEOPS runs with no GPU behind it (nullslots), taken for one with the card's SMs (TIE_SMS) and, for the L4 and the L40S, of its generation
(scripts/gpu/trace/as_ada.py), so that it chooses the card's kernels.
--blackwell: TIEOPS is the Blackwell build (scripts/gpu/ops_sm120.sh), and the card an RTX PRO 4500.
The files: those of tests/exact/gpu/real_files.json whose architecture takes several requests, with all their layers, over zeros.
The engine records every pass without running it (slots_check.inc, TIE_EVERY=1): 2 to 4 requests that write, with guesses up to 16 rows of them; a
piece of a prompt of every length beside 1 to 3 requests' rows, or 15 with guesses, going on and ending with it; at five positions of a context of 4,096; in both modes.  What has no kernel it says at its
start.  A mode that the card's kernels don't have for a model at all stands in ALONE_NEITHER.  TEXT: only files whose name has it.  --planted: the program has a mistake (-DSL_PLANT_FORM, a product that can't read its input beside a piece); good is that it's found.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TOP, "tests", "exact", "gpu"))
sys.path.insert(0, os.path.join(TOP, "scripts", "gpu", "trace"))
import test_real_files as R                                             # noqa: E402
from as_ada import as_ada                                               # noqa: E402

FAMILIES = ("qwen3", "qwen35", "qwen35moe", "gpt-oss", "gemma4", "llama")
CARDS = {"l4": (58, True), "a10g": (80, False), "l40s": (142, True)}   # SMs, Ada
BLACKWELL = {"pro4500": (82, False)}
FEWEST = 1000                                                           # passes that a run looks at, at least


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    planted, tieops, text = "--planted" in sys.argv, os.path.abspath(a[0]), a[1] if len(a) > 1 else ""
    cards = BLACKWELL if "--blackwell" in sys.argv else CARDS
    with open(os.path.join(R.HERE, "real_files.json")) as f:
        files = {n: x for n, x in json.load(f).items() if x["keys"][0][2] in FAMILIES and text in n}
    if not text and {x["keys"][0][2] for x in files.values()} != set(FAMILIES):
        sys.exit("test_slots_kernels: a family has no file")
    with tempfile.TemporaryDirectory() as d:
        for card, (_, ada) in cards.items():
            as_ada(tieops, os.path.join(d, "tieops-" + card)) if ada else shutil.copy(tieops, os.path.join(d, "tieops-" + card))
        with open(os.path.join(d, "ids"), "w") as f:
            f.write("300,301,302,303")
        for n, x in files.items():
            R.write(os.path.join(d, n), x["keys"], x["tensors"], True, R.shape_of(x["keys"])[1])

        def one(n, card, exact):
            # (TIE_FAMILY: Qwen3.5's family takes several only on a card that ran them, and this is to say whether it may)
            env = dict(os.environ, TIE_EVERY="1", TIE_MAX_SEQ="4096", TIE_FAMILY="1", TIE_EXACT="1" if exact else "0", TIE_SMS=str(cards[card][0]))
            r = subprocess.run([os.path.join(d, "tieops-" + card), n, "nullslots"] + ["0", "3", "ids"] * 4, cwd=d, env=env, capture_output=True, timeout=3000)
            t = r.stderr.decode("utf-8", "replace")
            looked = re.search(r"^ops: (\d+) ways to put a pass together have their kernels$", t, re.M)
            why = [x for x in t.split("\n") if "no kernel" in x or "at a time: not" in x]
            return r.returncode == 0 and looked is not None and int(looked[1]) >= FEWEST and not why, int(looked[1]) if looked else 0, "; ".join(why) or ("" if r.returncode == 0 else t[-200:].replace("\n", " "))
        bad = 0
        with ThreadPoolExecutor(int(os.environ.get("JOBS") or min(8, os.cpu_count() or 1))) as pool:
            runs = [((n, card, exact), pool.submit(one, n, card, exact)) for n in files for card in cards for exact in (False, True)]
            for (n, card, exact), f in runs:
                ok, looked, why = f.result()
                bad += not ok
                print("%s  %-36s %-7s %s %6d passes%s" % ("ok  " if ok else "FAIL", n, card, "exact" if exact else "fast ", looked, ": " + why if why else ""), flush=True)
    if planted:
        print("test_slots_kernels: the mistake: %s" % ("found" if bad else "NOT FOUND"))
        return 0 if bad else 1
    print("test_slots_kernels: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
