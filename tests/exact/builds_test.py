#!/usr/bin/env python3
"""builds_test.py -- every build with an exact mode gives the same bytes.

The golden suite (run_exact.py) checks each kernel against the reference;
this checks the builds end to end, where a build can still differ while its
kernels pass: which rows a mode reads (a GGUF file's Q6_K rows while
generating, the Q8_0 rows the loader also keeps while a prompt is read), how
a mode is set up before the model is laid out, and which kernels a build
links (docs/EXACT.md).

  builds_test.py --bin NAME=CMD [--bin NAME=CMD ...] --model FILE [--model ...]
                 [--same MODES] [--threads 1,3] [--ref NAME] [--n 12]

--same names ways to ask for one mode, comma-separated, each a string of
flags ("default": none), e.g. "default,--exact,--exact-q6,--exact --no-batch"
(the default). Every --bin runs every --model at every thread count in each
of them: the logits the prompt ends in (--dump-logits), the logits of every
prompt position (--dump-all-logits), the text, and the log-probabilities of
each generated token (gen_steps.py: neither dump has those) must be the same
bytes for every binary and every way in a --same group. For a file with
Q6_K tensors, the generated tokens' log-probabilities of a group that holds
--exact-q6 must also differ from the ref binary's arithmetic of exact mode
on the widened Q8_0 rows (--fast-prompt --no-q4k-batch --kv f32): a build
that widens Q6_K while generating fails. (Prompt positions read the Q8_0
rows in both, so they may agree.) CMD may
hold a runner (qemu-aarch64 ...). Python 3 standard library only.
"""
import argparse, hashlib, os, shlex, struct, subprocess, sys, tempfile

from gen_steps import steps

PROMPT = "Explain why the sky is blue, briefly."
WIDENED = ["--fast-prompt", "--no-q4k-batch", "--kv", "f32"]
GGML_Q6_K = 14


def gguf_has_q6k(path):
    """Whether the GGUF file holds a Q6_K tensor (its tensor table)."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return False
        _, nt, nkv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def rval(t):
            if t == 8:
                rstr()
            elif t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                for _ in range(n):
                    rval(et)
            else:
                f.read(sizes[t])

        for _ in range(nkv):
            rstr()
            (t,) = struct.unpack("<I", f.read(4))
            rval(t)
        for _ in range(nt):
            rstr()
            (nd,) = struct.unpack("<I", f.read(4))
            f.read(8 * nd)
            (tt,) = struct.unpack("<I", f.read(4))
            f.read(8)
            if tt == GGML_Q6_K:
                return True
    return False


def run(cmd, model, threads, extra, n, tmp):
    last, allp = os.path.join(tmp, "last.bin"), os.path.join(tmp, "all.bin")
    for p in (last, allp):
        if os.path.exists(p):
            os.unlink(p)
    base = shlex.split(cmd) + ["-m", model, "--raw", "-p", PROMPT, "-t", str(threads)] + extra
    r = subprocess.run(base + ["-n", str(n), "--dump-logits", last],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
    r2 = subprocess.run(base + ["-n", "1", "--dump-all-logits", allp],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=3600)
    if r.returncode or r2.returncode or not os.path.exists(last) or not os.path.exists(allp):
        return None, (r.stderr + r2.stderr).decode(errors="replace")[-400:]
    st = steps(shlex.split(cmd), model, [40 + 7 * i for i in range(20)], n, ["-t", str(threads)] + extra)
    if isinstance(st, str) or len(st) < 2:
        return None, "the worker: %s" % (st if isinstance(st, str) else "no generated token")
    md5 = lambda b: hashlib.md5(b).hexdigest()
    return (md5(open(last, "rb").read()), md5(open(allp, "rb").read()), md5(r.stdout), md5(b"".join(st[1:]))), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="NAME=CMD")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--same", action="append")
    ap.add_argument("--threads", default="1,3")
    ap.add_argument("--ref", help="the binary whose widened arithmetic is the counter-check "
                                  "(a default build: it has --fast-prompt); default: the first")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    bins = [b.split("=", 1) for b in a.bin]
    refcmd = dict(bins)[a.ref or bins[0][0]]
    groups = [[m.strip() for m in g.split(",")]
              for g in (a.same or ["default,--exact,--exact-q6,--exact --no-batch"])]
    fails = 0
    tmp = tempfile.mkdtemp(prefix="exact-builds-")
    try:
        for model in a.model:
            q6 = gguf_has_q6k(model)
            for t in [int(x) for x in a.threads.split(",")]:
                widened = None
                for g in groups:
                    seen = {}
                    for name, cmd in bins:
                        for mode in g:
                            extra = [] if mode == "default" else mode.split()
                            got, err = run(cmd, model, t, extra, a.n, tmp)
                            if got is None:
                                print("FAIL %s -t %d %s %s: the run failed\n  %s" % (
                                    os.path.basename(model), t, name, mode, err.strip().replace("\n", "\n  ")))
                                fails += 1
                                continue
                            seen["%s %s" % (name, mode)] = got
                    desc = "%s -t %d: %s x {%s}" % (os.path.basename(model), t,
                                                     ", ".join(n for n, _ in bins), ", ".join(g))
                    vals = set(seen.values())
                    if len(vals) != 1:
                        print("FAIL %s: %d different outputs" % (desc, len(vals)))
                        for case, v in sorted(seen.items()):
                            print("       %-40s logits %s all %s text %s steps %s" % (case, *(x[:8] for x in v)))
                        fails += 1
                        continue
                    v = vals.pop()
                    line = "ok   %s: logits %s, all positions %s, text %s, steps %s" % (desc, *(x[:8] for x in v))
                    if q6 and "--exact-q6" in g:
                        if widened is None:
                            widened, err = run(refcmd, model, t, WIDENED, a.n, tmp)
                        if widened is None:
                            print("FAIL %s: the widened run failed\n  %s" % (desc, err))
                            fails += 1
                            continue
                        if widened[3] == v[3]:
                            print("FAIL %s: the widened Q8_0 rows' bytes (%s): Q6_K rows not read as the file "
                                  "has them" % (desc, widened[3][:8]))
                            fails += 1
                            continue
                        line += "; Q6_K rows as the file has them (widened: %s)" % widened[3][:8]
                    print(line)
    finally:
        for f in os.listdir(tmp):
            os.unlink(os.path.join(tmp, f))
        os.rmdir(tmp)
    print("exact builds: %s" % ("%d failed" % fails if fails else "the same bytes"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
