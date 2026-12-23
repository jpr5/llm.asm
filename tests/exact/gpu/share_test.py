#!/usr/bin/env python3
"""share_test.py --tieops TIEOPS --cpu ASM_LLM [--cpu35 ASM_LLM_QWEN35] [--runs N] [--lengths 7,40,600,1200]
                 [--tokens 8] [--timeout 60] [--refs DIR] [--refs-only]
                 [--keep-going] A.gguf B.gguf

Two programs on one GPU at the same time, in exact mode, against the CPU engine's bytes. On a GPU box
(NVIDIA's driver); TIEOPS is scripts/gpu/ops.sh's.

  reference  per model and prompt length the CPU engine's logits after the prompt and its greedy tokens
             (kept in --refs)
  alone      the GPU's, one program at a time: all the same, or the rest would say nothing
  shared     two loops side by side, A's and B's, each starting tieops again and again (model upload,
             prompt, tokens, exit) with the prompt lengths in turn, B's shifted, until each has made N/2
             runs; neither loop stops before the other, so no run has the GPU to itself for long

A run is right when every logit's bytes and every token are the CPU's. The first run that differs, fails or
takes longer than --timeout stops both loops: its files stay in the work directory, named at the end.
With --keep-going every run is made and the bad ones are counted, with the last line each one wrote.
Exit status 0: all right, 1: not. The contexts are only as long as the prompts need (TIE_MAX_SEQ), so that
two models fit on the card: tieops sizes its own as if the card were its alone. The prompts are made-up ids, as in scripts/gpu/exact_prompts.sh.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

md5 = lambda b: hashlib.md5(b).hexdigest()[:8]


def gen(text):
    m = re.search(r"GEN_TOKENS:\s*([0-9, ]*)", text)
    return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tieops", required=True, type=os.path.abspath)
    ap.add_argument("--cpu", required=True, type=os.path.abspath)
    ap.add_argument("--cpu35", type=os.path.abspath)
    ap.add_argument("--runs", type=int, default=240)
    ap.add_argument("--lengths", default="7,40,600,1200")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--refs", type=os.path.abspath)
    ap.add_argument("--refs-only", action="store_true", help="the CPU engine's part alone, into --refs (no GPU)")
    ap.add_argument("--keep-going", action="store_true", help="count the bad runs, do not stop at the first")
    ap.add_argument("models", nargs=2, type=os.path.abspath)
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    work = tempfile.mkdtemp(prefix="share-")
    refs = a.refs or os.path.join(work, "refs")
    os.makedirs(refs, exist_ok=True)
    ids = {n: ",".join(str((i * 7919 + 1013) % 150000 + 300) for i in range(n)) for n in lengths}
    for n in lengths:
        with open(os.path.join(work, "ids-%d" % n), "w") as f:
            f.write(ids[n])
    ctx = max(2048, max(lengths) + a.tokens + 64)
    want = {}
    for m in a.models:
        with open(m, "rb") as f:
            cpu = a.cpu35 if a.cpu35 and b"qwen35" in f.read(4096) else a.cpu
        for n in lengths:
            r = os.path.join(refs, "%s-%d-%d" % (os.path.basename(m), n, a.tokens))
            if not (os.path.exists(r + ".f32") and os.path.exists(r + ".ids")):
                p = subprocess.run([cpu, "-m", m, "-c", str(ctx), "--tokens", ids[n], "-n", str(a.tokens), "--exact",
                                    "--print-tokens", "--dump-logits", r + ".f32"], capture_output=True)
                g = gen(p.stderr.decode("utf-8", "replace"))
                if p.returncode or not g:
                    sys.exit("share_test: the CPU engine: %s" % p.stderr.decode("utf-8", "replace")[-400:])
                with open(r + ".ids", "w") as f:
                    f.write(",".join(map(str, g)))
            with open(r + ".f32", "rb") as f, open(r + ".ids") as h:
                want[m, n] = md5(f.read()), [int(x) for x in h.read().split(",")]
            print("reference %s, %d ids: logits %s, tokens %s" % (os.path.basename(m), n, want[m, n][0], want[m, n][1]), flush=True)

    if a.refs_only:
        return 0
    procs, stop, bad, lock = set(), threading.Event(), [], threading.Lock()

    def once(m, n, name):
        """One run; None when it is right, else what is wrong."""
        out = os.path.join(work, name)
        env = dict(os.environ, TIE_EXACT="1", TIE_CACHED="1", TIE_MAX_SEQ=str(ctx), TIE_DUMP_LOGITS=out + ".f32")
        with open(out + ".log", "wb") as f:
            p = subprocess.Popen([a.tieops, m, "ids", os.path.join(work, "ids-%d" % n), str(a.tokens)], env=env, stdout=f, stderr=f)
            procs.add(p)
            try:
                rc = p.wait(a.timeout)
            except subprocess.TimeoutExpired:
                p.kill()                        # (one stuck in the driver does not end: not waited for)
                return "HUNG: no end after %d s" % a.timeout
            finally:
                procs.discard(p)
        if stop.is_set():
            return None                         # (killed with the other loop's bad run)
        if rc:
            return "FAILED: exit status %d" % rc
        with open(out + ".f32", "rb") as f:
            got = md5(f.read())
        with open(out + ".log", errors="replace") as f:
            g = gen(f.read()) or []
        logits, toks = want[m, n]
        if got != logits:
            return "WRONG: logits %s, the CPU's %s" % (got, logits)
        if g[:len(toks)] != toks:               # (the CPU engine stops at an end token)
            return "WRONG: tokens %s, the CPU's %s" % (g, toks)
        os.remove(out + ".f32")
        os.remove(out + ".log")
        return None

    for m in a.models:
        for n in lengths:
            t = time.time()
            e = once(m, n, "alone-%s-%d" % (os.path.basename(m), n))
            print("alone     %s, %d ids: %s (%.1f s)" % (os.path.basename(m), n, e or "the CPU's", time.time() - t), flush=True)
            if e:
                print("share_test: wrong with the GPU to itself; files: " + work)
                return 1

    each = (a.runs + 1) // 2
    done = [0, 0]
    t0 = time.time()

    def last(name):
        with open(os.path.join(work, name + ".log"), "rb") as f:
            t = f.read().decode("utf-8", "replace").strip().splitlines()
        return "\n            " + t[-1][-300:] if t else ""

    def loop(k):
        m = a.models[k]
        while not stop.is_set() and min(done) < each:
            n = lengths[(done[k] + k * (len(lengths) // 2)) % len(lengths)]
            name = "%s-%d-%d" % ("AB"[k], done[k] + 1, n)
            e = once(m, n, name)
            with lock:
                if e and not stop.is_set():
                    bad.append("%s, run %d, %d ids: %s (%s)%s" % (os.path.basename(m), done[k] + 1, n, e, name, last(name)))
                    print("BAD       " + bad[-1], flush=True)
                if e and not a.keep_going:
                    stop.set()
                    for p in list(procs):
                        p.kill()
                    return
                if not stop.is_set():
                    done[k] += 1
                    if done[k] % 20 == 0:
                        print("shared    %s: %d right, %.0f s" % (os.path.basename(m), done[k], time.time() - t0), flush=True)

    ts = [threading.Thread(target=loop, args=(k,), daemon=True) for k in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print("shared    %d + %d runs, %d bad, in %.0f s" % (done[0], done[1], len(bad), time.time() - t0))
    for b in bad:
        print("          " + b)
    print("share_test: %s" % ("NOT RIGHT; files: " + work if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
