#!/usr/bin/env python3
"""test_slots.py TIEOPS MODEL [--planted TIEOPS2] [--fast] [CASE..] -- several requests in one pass of the model
(gpu/bm/runtime/ops/slots.inc): each one's logits in exact mode, the first of the vocabulary, are the bytes that it has alone,
and those of the contract's own model (tests/exact/ref/model.py), after its prompt and after every generated token.

No GPU: TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh), its launches run on
the SASS emulator (scripts/gpu/xemu/replay.py).  MODEL: aarch64/tests/gen_gguf.py's synth-g4-mix.gguf has what counts, Q6_K
matrices beside Q4_K ones: a prompt's tokens read their Q8_0 rows, a generated token its own.  The generated tokens are given, as
nothing chooses any here.

  --planted TIEOPS2   the same built with -DSL_PLANT (several rows taken for a prompt's): its test has to fail
  --fast              fast mode: no byte is promised; says how far each logit is from the request's alone
  CASE                START:PROMPT:TOKENS,..[@PIECE] a request each: the pass before which it comes, its prompt's length, the
                      tokens it reads after it; a prompt that comes while others write is read beside them, PIECE tokens
                      a pass (0, or none given: alone).  TIE_CHUNK as tieops reads it"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TOP, "tests", "exact", "ref"))
CASES = ["0:11:5,1:1:6,3:20:3",                     # one comes after the other, one with a prompt of one token; two end before the last
         "0:3:2,0:5:4,0:2:1,1:9:2,4:4:2",           # three at once, one alone for a pass, a new one in an ended one's company
         "0:3:7,2:21:3@8",                          # a prompt that joins in the middle and ends inside a piece (8, 8, 5)
         "0:5:5,0:4:6,2:17:2,2:3:2@8",              # one with a last piece of one token, one that waits for it
         "0:5:2,1:30:2@8"]                          # the writer ends before the prompt does: the rest of it alone
CTAS = 64
JOBS = os.environ.get("JOBS", "1")


def ids_of(k, n):
    r = np.random.default_rng(100 + k)
    return [int(x) for x in r.integers(300, 150000, n)]


def run(tie, model, reqs, d, made, fast, ctx, piece=0):
    """{(request, ids read): logits}: reqs [(start, prompt, ids)] through tieops slots and the emulator"""
    os.makedirs(d)
    args, every = [], set()
    for i, (start, p, ids) in enumerate(reqs):
        with open("%s/ids%d" % (d, i), "w") as f:
            f.write(",".join(map(str, ids)))
        args += [str(start), str(p), "ids%d" % i]
        every |= set(ids)
    with open(d + "/all", "w") as f:
        f.write(",".join(map(str, every)))
    env = dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_PIECE=str(piece), TIE_EXACT="0" if fast else "1")
    r = r0 = subprocess.run([tie, model, "slots", *args], cwd=d, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("test_slots: tieops failed:\n" + r.stderr[-600:])
    said = [tuple(map(int, m.groups())) for m in re.finditer(r"^SLOT (\d+) (\d+) ", r.stdout, re.M)]
    want = sorted((i, k) for i, (_, p, ids) in enumerate(reqs) for k in range(p, len(ids) + 1))
    if sorted(said) != want:
        raise SystemExit("test_slots: tieops answered for %s, not %s" % (said, want))
    r = subprocess.run([sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--head-ctas", str(CTAS), "--ids", d + "/all",
                        "--made", made, "--jobs", JOBS, "--stop-at-argmax", str(len(said)), "--logits", d + "/z"], capture_output=True, text=True)
    if r.returncode or "logits at" not in r.stdout:
        raise SystemExit("test_slots: the replay failed:\n" + (r.stdout + r.stderr)[-600:])
    cut = len(re.findall(r"^replay: launch \d+ .* the first", r.stdout, re.M))
    if cut > len(said):
        raise SystemExit("test_slots: the replay cut more than the heads")
    z = [np.fromfile(d + "/z" + ("" if n + 1 == len(said) else ".%d" % (n + 1)), np.float32)[:CTAS * 4] for n in range(len(said))]
    if not all(x.any() for x in z):
        raise SystemExit("test_slots: logits that nothing wrote")
    if len(reqs) > 1:
        print("  " + re.search(r"^slots: (.*), in \d+ us(.*)$", r0.stderr, re.M).expand(r"\1\2"), flush=True)
    return dict(zip(said, z))


def contract_of(model, reqs):
    import model as contract
    contract.load(build_dir=os.path.join(TOP, "build", "xemu", "ref"))
    m, out = contract.Model(model), {}
    for i, (_, p, ids) in enumerate(reqs):
        m.start()
        for t in ids[:p - 1]:
            m.feed(t)
        out[i, p] = contract.f32(m.step(ids[p - 1]))[:CTAS * 4].copy()
        for k in range(p, len(ids)):
            out[i, k + 1] = contract.f32(m.step(ids[k], gen=True))[:CTAS * 4].copy()
    return out


def same(a, b):
    return a.tobytes() == b.tobytes()


def main():
    a, planted, fast = sys.argv[1:], None, False
    if "--planted" in a:
        i = a.index("--planted")
        planted = os.path.abspath(a[i + 1])
        del a[i:i + 2]
    if "--fast" in a:
        a.remove("--fast")
        fast = True
    if len(a) < 2:
        sys.exit(__doc__)
    tie, model, bad = os.path.abspath(a[0]), os.path.abspath(a[1]), 0
    with tempfile.TemporaryDirectory() as tmp:
        made = tmp + "/made"
        for n, case in enumerate(a[2:] or CASES):
            reqs, (spec, _, piece) = [], case.partition("@")
            piece = int(piece or 0)
            for i, c in enumerate(spec.split(",")):
                s, p, g = map(int, c.split(":"))
                reqs.append((s, p, ids_of(16 * n + i, p + g)))
            ctx = max(256, 1 << max(len(r[2]) for r in reqs).bit_length())
            both = run(tie, model, reqs, "%s/%d" % (tmp, n), made, fast, ctx, piece)
            alone = {}
            for i, (_, p, ids) in enumerate(reqs):
                z = run(tie, model, [(0, p, ids)], "%s/%d-%d" % (tmp, n, i), made, fast, ctx)
                alone.update({(i, k): v for (_, k), v in z.items()})
            if fast:
                d = {k: float(np.abs(both[k] - alone[k]).max()) for k in both}
                span = max(float(np.ptp(v)) for v in alone.values())
                print("%s: fast mode: at most %.3g from the logits alone, which span %.3g; %d of %d the same bytes" %
                      (case, max(d.values()), span, sum(same(both[k], alone[k]) for k in both), len(both)), flush=True)
                if not max(d.values()) < 0.05 * span:
                    bad = 1
                continue
            ref = contract_of(model, reqs)
            wa = [k for k in sorted(both) if not same(both[k], alone[k])]
            wr = [k for k in sorted(both) if not same(both[k], ref[k])]
            print("%s: %d answers of %d requests: %s, %s" % (
                case, len(both), len(reqs), "the bytes each has alone" if not wa else "DIFFERENT from alone at (request, ids read) %s" % wa,
                "the contract's" if not wr else "NOT the contract's at %s" % wr), flush=True)
            bad |= bool(wa or wr)
            if planted:
                other = run(planted, model, reqs, "%s/%d-p" % (tmp, n), made, fast, ctx, piece)
                wp = [k for k in sorted(both) if not same(other[k], ref[k])]
                print("%s: with the rows of a prompt for several generated tokens: %s" % (case, "found, at %s" % wp if wp else "NOT FOUND"), flush=True)
                bad |= not wp
    print("test_slots: " + ("FAILED" if bad else "ok"))
    return bad


if __name__ == "__main__":
    sys.exit(main())
