#!/usr/bin/env python3
"""muse_gpu_test.py [--server SERVER]

Which GPUs and which files Muse Glimmer starts with, without a GPU. An A10G, an L4 and an L40S have run it, with every matrix in Q4_K,
so:

  starts    on these cards, as a user starts it (no TIE_FAST=t, no TIE_EXACT=t), in both modes: tieops linked against
            the tracing NVRM as each (CARD=l4 scripts/gpu/trace/link.sh ops, build/tieops-l4)
  refused   on another card, whose kernels are the same (TRACE_SMS=64, build/tieops-64sm: a GPU of 64 SMs), on a V100
            and a Blackwell card, whose packs have none; and on an L4 a file with matrices of other types. The
            container's engine (build/tie-gpu86-64sm, -gpu70, -gpu120) exits 78 with the reason on its last line, and
            (--server) the Go server stops with it
  test      TIE_FAST=t and TIE_EXACT=t start all of these but the V100 and the Blackwell card

make test-gpu-muse-server builds what it needs. Small files with random weights (tests/exact/gpu/gen_fam_gguf.py).
"""
import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B = os.path.join(ROOT, "build")
REFUSED = 78
ALONE = "Muse Glimmer has run on NVIDIA's A10G, L4 and L40S alone"
TYPES = "a type the GPU's kernels do not read"
# what tieops says of the same: the tensor; no row for rope_kv, whose predicate knows the cards
OPS_TYPES, OPS_CARD = "a type the pack has no layout for: token_embd.weight", "ops_err 0x00000402"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", type=os.path.abspath)
    a = ap.parse_args()
    bad = 0
    base = {k: v for k, v in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def small(name):
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "exact", "gpu", "gen_fam_gguf.py"), "--out", td, "--only", name],
                           check=True, stdout=subprocess.DEVNULL)
            return os.path.join(td, name)
        q4, mix, ids = small("synth-mu-g16.gguf"), small("synth-mu-mix.gguf"), os.path.join(td, "ids")
        with open(ids, "w") as f:
            f.write(",".join(str(300 + 29 * i) for i in range(20)))
        for card, model, name, why in (("l4", q4, "Q4_K", None), ("l4", mix, "Q4_K, Q6_K and Q8_0", OPS_TYPES),
                                       ("a10g", q4, "Q4_K", None), ("l40s", q4, "Q4_K", None), ("64sm", q4, "Q4_K", OPS_CARD)):
            for mode, env in (("fast", dict(TIE_EXACT="0")), ("exact", dict(TIE_EXACT="1")),
                              ("fast, for a test", dict(TIE_EXACT="0", TIE_FAST="t")), ("exact, for a test", dict(TIE_EXACT="t"))):
                r = subprocess.run([os.path.join(B, "tieops-" + card), model, "ids", ids, "2"], cwd=td, env=dict(base, TIE_MAX_SEQ="1024", **env),
                                   capture_output=True, text=True, errors="replace", timeout=300)
                last = r.stderr.rstrip("\n").split("\n")[-1]
                up = r.returncode == 0 and "ops: ready" in r.stderr
                check("%s on %s, %s: %s" % (name, "a GPU of 64 SMs" if card == "64sm" else "an " + card.upper(), mode, "starts" if not why or "test" in mode else "refused"),
                      up if not why or "test" in mode else not up and why in r.stderr, "%d: %s" % (r.returncode, last[:200]))
        for prog, card, model, why in (("tie-gpu86-64sm", "a GPU of 64 SMs", q4, ALONE), ("tie-gpu86", "an A10G with other types", mix, TYPES),
                                       ("tie-gpu70", "a V100", q4, "kernel"), ("tie-gpu120", "a Blackwell card", q4, "")):
            prog = os.path.join(B, prog)
            for mode in ("--fast", "--exact"):
                what = "the container's engine on %s, %s mode" % (card, mode[2:])
                r = subprocess.run([prog, "-m", model, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, env=base, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, errors="replace", timeout=120)
                last = r.stderr.rstrip("\n").split("\n")[-1]
                want = "exact mode was asked for" if mode == "--exact" and why != ALONE else why
                check("%s: does not start" % what, r.returncode == REFUSED and want in last, "%d: %s" % (r.returncode, last[:240]))
                if a.server:
                    env = dict(base, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=model, TIE_ENGINE_PATH=prog, TIE_ENGINE_ARGS=mode, TIE_CTX_LEN="auto", TIE_SLOTS="1", TIE_WORKERS="1")
                    r = subprocess.run([a.server], env=env, cwd=td, capture_output=True, text=True, errors="replace", timeout=120)
                    check("%s: the server stops" % what, r.returncode == 1 and "restarting" not in r.stderr, "%d" % r.returncode)
    print("muse_gpu_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
