#!/usr/bin/env python3
"""draft_test.py --gpu TIE_GPU86 [--l40s TIE_GPU86] [--volta TIE_GPU70] [--blackwell TIE_GPU120] [--server SERVER]

The switch TIE_DRAFT, which turns drafting with Qwen4's own layer on (docs/QWEN4.md "Drafting"), against values and files
it isn't meant for, without a GPU: the container's engine linked against the tracing NVRM (scripts/gpu/trace/link.sh
gpu86, gpu70, gpu120).  make test-gpu-draft-switch builds what it needs.

  values    0, words, blanks, 1 with more behind it, 5,000 characters: the engine starts without drafts, launch for launch the same
  files     a file whose layer is missing, whose header names none, more than one, or a block that isn't there, one
            with a matrix of the layer missing or cut in shape, a model of another family: with TIE_DRAFT=1 the engine
            starts all the same and says that it doesn't draft; a file that is refused is refused with the same words
  cards     a V100, whose kernels have no drafting, TIE_DRAFT=1 changes neither a start nor a refusal there, nor on a Blackwell card with a
            model of another family; with a file of Qwen4 or Qwen3.5 that has the layer the Blackwell card drafts
  itself    not set, or empty, the engine drafts, launch for launch as with 1, on an A10G, an L40S and an RTX PRO 4500, and says nothing of it where
            the file has no such layer; with 0 or any other value it doesn't
  server    the Go server in front (--server): empty, 1, true, yes and on draft, 0, false, no and off don't, and with
            anything else it doesn't start and says which setting
"""
import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "aarch64", "tests")]
import gen_fam_gguf  # noqa: E402
import test_draft  # noqa: E402

ON, NO = "drafting with the model's own layer", "no drafting: "
LATE = "for one of its operations"                          # (found when the buffers for it are there already)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, type=os.path.abspath)
    ap.add_argument("--l40s", type=os.path.abspath)
    ap.add_argument("--volta", type=os.path.abspath)
    ap.add_argument("--blackwell", type=os.path.abspath)
    ap.add_argument("--server", type=os.path.abspath)
    a = ap.parse_args()
    bad = 0
    base = {k: v for k, v in os.environ.items() if k not in ("TIE_DRAFT", "TIE_EXACT", "TIE_FAST")}

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info and not ok else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def start(prog, path, draft, mode="--fast"):
            """The engine started and ended: its status, what it says, a sum of all it launched."""
            t = os.path.join(td, "trace.bin")
            if os.path.exists(t):
                os.remove(t)
            env = dict(base) if draft is None else dict(base, TIE_DRAFT=draft)
            ple = ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []
            r = subprocess.run([prog, "-m", path, *ple, "-c", "64", "-t", "1", mode, "--worker"], cwd=td, env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace", timeout=300)
            h = hashlib.sha256(open(t, "rb").read()).hexdigest() if os.path.exists(t) else ""
            return r.returncode, re.sub(r"\d+ ms\b|blob at [0-9A-F]{16}", "..", r.stderr), h

        def info(got):
            return "%d, trace %s: %s" % (got[0], got[2][:8], " | ".join(x[:160] for x in got[1].rstrip("\n").split("\n")[-5:]))

        q4 = os.path.join(td, "q4.gguf")
        test_draft.save(q4)
        whole = open(q4, "rb").read()

        def other(name, data):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(data)
            os.link(q4 + ".ple", p + ".ple")
            return p

        def swap(old, new, at=0):                       # (the same length: every offset stays)
            assert whole.count(old) == 1 and len(old) == len(new), (old, whole.count(old))
            i = whole.index(old) + at
            return whole[:i] + new[at:] + whole[i + len(new) - at:]

        def meta(key, value):                           # a u32 of the header
            i = whole.index(struct.pack("<Q", len(key)) + key) + 8 + len(key)
            assert struct.unpack_from("<I", whole, i)[0] == 4, key
            return whole[:i + 4] + struct.pack("<I", value) + whole[i + 8:]

        # ---- values
        for mode in ("--fast", "--exact"):
            off, on = start(a.gpu, q4, "0", mode), start(a.gpu, q4, "1", mode)
            check("%s, TIE_DRAFT=0: starts, no word of drafts" % mode[2:], off[0] == 0 and "READY" in off[1] and "drafting" not in off[1] and off[2] != "", info(off))
            check("%s, TIE_DRAFT=1: drafts" % mode[2:], on[0] == 0 and "READY" in on[1] and ON in on[1] and on[2] != off[2], info(on))
            for v in ("no", "off", "yes", "true", "t", "2", "-1", "1 ", " 1", "11", "1x", "01", "1" * 5000, "%s%n\x1b[2J"):
                got = start(a.gpu, q4, v, mode)
                check("%s, TIE_DRAFT=%r%s: as with 0" % (mode[2:], v[:8], " .." if len(v) > 20 else ""), got == off, info(got))
        # ---- files
        name = b"blk.4.nextn."
        files = [("no such layer in the header", meta(b"qwen4exp.nextn_predict_layers", 0)), ("two of them in the header", meta(b"qwen4exp.nextn_predict_layers", 2)),
                 ("4 billion of them", meta(b"qwen4exp.nextn_predict_layers", 0xffffffff)),
                 ("the layer's first matrix missing", swap(name + b"eh_proj.weight", name + b"eh_prox.weight"))]
        files += [("the layer's %s missing" % n, swap(name + n.encode() + b".weight", name + b"x" * len(n) + b".weight"))
                  for n in ("enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up")]
        k = name + b"eh_proj.weight"
        i = whole.index(k) + len(k) + 4                 # its shape: K, M
        for what, at, v in (("a row shorter", i, 256), ("a row of no length", i, 0), ("2^63 rows", i + 8, 1 << 63)):
            files.append(("the layer's first matrix with %s" % what, whole[:at] + struct.pack("<Q", v) + whole[at + 8:]))
        for n, (what, data) in enumerate(files):
            p = other("f%d.gguf" % n, data)
            off, on = start(a.gpu, p, "0"), start(a.gpu, p, "1")
            if off[0] == 0:
                check("%s: starts and says that it doesn't draft" % what, on[0] == 0 and "READY" in on[1] and NO in on[1] and ON not in on[1] and
                      (on[2] == off[2] or LATE in on[1]), info(on))
            else:                                       # (a file that is refused is refused the same way)
                check("%s: refused, as without TIE_DRAFT=1" % what, on[0] == off[0] and on[0] > 0 and on[1] == off[1], info(on))
        ll = os.path.join(td, "llama.gguf")
        with open(ll, "wb") as f:
            f.write(gen_fam_gguf.build(np.random.default_rng(7), arch="llama", heads=4, kv_heads=1))
        off, on = start(a.gpu, ll, "0"), start(a.gpu, ll, "1")
        check("a Llama file: starts and says that it doesn't draft", on[0] == 0 and "READY" in on[1] and NO in on[1] and on[2] == off[2] != "", info(on))
        # ---- cards without the kernels
        for card, prog in (("a V100", a.volta), ("a Blackwell card", a.blackwell)):
            for what, p in (("Qwen4", q4), ("a Llama file", ll)):
                if prog and not (prog == a.blackwell and p == q4):
                    off, on = start(prog, p, None), start(prog, p, "1")
                    check("%s on %s: %s, as without TIE_DRAFT=1" % (what, card, "starts" if off[0] == 0 else "refused"),
                          on[0] == off[0] >= 0 and on[2] == off[2] and ON not in on[1] and ("READY" in on[1]) == (on[0] == 0), info(on))
        if a.blackwell:
            p = os.path.join(td, "q35.gguf")
            test_draft.save(p, ("q35", "fast"))
            base["TIE_FAST"] = "t"                        # (no card has run a file of that shape)
            for what, p in (("Qwen3.5", p), ("Qwen4", q4)):
                off, on = start(a.blackwell, p, "0"), start(a.blackwell, p, "1")
                check("%s on a Blackwell card, TIE_DRAFT=1: drafts" % what, off[0] == on[0] == 0 and "READY" in off[1] and "READY" in on[1] and "drafting" not in off[1] and
                      ON in on[1] and on[2] != off[2], info(on))
            del base["TIE_FAST"]
        # ---- nobody said
        for card, prog, modes in (("an A10G", a.gpu, ("--fast", "--exact")), ("an L40S", a.l40s, ("--fast",)), ("an RTX PRO 4500", a.blackwell, ("--fast", "--exact"))):
            for mode in modes if prog else ():
                off, on = start(prog, q4, "0", mode), start(prog, q4, "1", mode)
                check("%s, %s, TIE_DRAFT=0: no drafts" % (card, mode[2:]), off[0] == 0 and "READY" in off[1] and "draft" not in off[1] and off[2] != on[2], info(off))
                for v in (None, ""):
                    got = start(prog, q4, v, mode)
                    check("%s, %s, %s: drafts, as with 1" % (card, mode[2:], "not set" if v is None else "empty"), ON in got[1] and got == on, info(got))
                for v in ("no", "2", "1x"):
                    got = start(prog, q4, v, mode)
                    check("%s, %s, TIE_DRAFT=%s: as with 0" % (card, mode[2:], v), got == off, info(got))
                off, on = start(prog, ll, "0", mode), start(prog, ll, None, mode)
                check("%s, %s, a Llama file: not a word of drafts" % (card, mode[2:]), on == off and "draft" not in on[1], info(on))
        # ---- behind the server
        for v in ("1", "yes", " On ", "", "0", "no", "1x", "y", "-1") if a.server else ():
            yes, no = v.strip().lower() in ("", "1", "yes", "on"), v in ("0", "no")
            log = os.path.join(td, "log")
            env = dict(base, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=q4, TIE_PLE_PATH=q4 + ".ple", TIE_ENGINE_PATH=a.gpu, TIE_ENGINE_ARGS="--fast", TIE_CTX_LEN="64",
                       TIE_SLOTS="1", TIE_WORKERS="1", TIE_DRAFT=v)
            with open(log, "w") as f:
                p = subprocess.Popen([a.server], cwd=td, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
                for _ in range(600):
                    t = open(log, errors="replace").read()
                    if p.poll() is not None or "engine ready" in t:
                        break
                    time.sleep(0.1)
                p.terminate()
                rc = p.wait(30)
            last = t.rstrip("\n").split("\n")[-1][:200]
            if yes or no:
                check("the server with TIE_DRAFT=%r: ready, %s" % (v, "drafting" if yes else "no word of drafts"),
                      "engine ready" in t and (ON in t) == yes and "restarting" not in t, last)
            else:
                check("the server with TIE_DRAFT=%r: doesn't start, and says which setting" % v,
                      rc > 0 and "engine ready" not in t and "TIE_DRAFT=" in last and "neither yes nor no" in last, "%d: %s" % (rc, last))
    print("draft_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
