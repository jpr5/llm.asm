#!/usr/bin/env python3
"""test_prefix.py TIEOPS MODEL [--fast] [--not-kept] [--plant TIEOPS2 CASE].. [CASE..] -- a prompt that begins like what the cache
holds (gpu/bm/runtime/ops/prefix.inc): the logits after it, and after every token written behind it, are the bytes of a fresh
start, and as many tokens were kept as the rules allow.

No GPU: TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh), its launches run on
the SASS emulator (scripts/gpu/xemu/replay.py), the first 256 logits of each.  Each CASE is run in one go and then its last prompt
alone.

  CASE        N+G,K/N+G[,K/N+G..]: a prompt of N ids with G tokens written after it; then one of N ids that begins with K ids of the
              one before (its written tokens, the tracing NVRM's 0, count behind its N) and has another at K; and so on
  @C:CASE     in chunks of C tokens (TIE_CHUNK)
  =T:CASE     T tokens are kept, not what the rule for models without rings says
  --fast      fast mode: whole chunks are kept
  --not-kept  the model has a state that can't go back: nothing is kept
  --damaged   fast mode and a file whose row of one token's embedding has a NaN: a prompt that has the token in the part that is kept
              gives no token, as a fresh start does (no launch runs); no CASE.  After --plant TIEOPS2 -: TIEOPS is the one with a rule left out
  --plant TIEOPS2 CASE   TIEOPS2, built with -DPFX_PLANT=.. (a rule left out), has to give other bytes in this case
EXACT=t: exact mode with the rows under test."""
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JOBS = os.environ.get("JOBS", "1")


def rows(model):
    """the tokens that the embedding has rows for"""
    with open(model, "rb") as f:
        b = f.read(64 << 20)
    i = b.index(b"\x11\0\0\0\0\0\0\0token_embd.weight") + 25
    return struct.unpack_from("<IQQ", b, i)[2]


def parse(case, fast, none, vocab):
    """-> prompts [(ids, steps)], chunk or 0, the tokens that the last one keeps"""
    kept = None
    m = re.match(r"=(\d+):", case)
    if m:
        kept, case = int(m[1]), case[m.end():]
    chunk = 0
    m = re.match(r"@(\d+):", case)
    if m:
        chunk, case = int(m[1]), case[m.end():]
    rng, out = np.random.default_rng(7), []
    for c in case.split(","):
        k, n, g = map(int, re.fullmatch(r"(?:(\d+)/)?(\d+)\+(\d+)", c).groups(default="0"))
        ids = [int(x) for x in rng.integers(300, min(vocab, 1300) - 1, n)]
        if out:
            old = out[-1][0] + [0] * (out[-1][1] - 1)
            ids[:k] = old[:k]
            if k < min(n, len(old)) and ids[k] == old[k]:
                ids[k] += 1
            same = min(next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), n)), len(out[-1][0]), n - 1)
            c = chunk or 512
            keep = 0 if none else min(same, len(out[-1][0]) // c * c) // c * c if fast else same
        else:
            keep = 0
        out.append((ids, g))
    return out, chunk, keep if kept is None else kept


def run(tie, model, prompts, chunk, fast, d, made):
    """-> the tokens kept of each prompt, [logits of each answer token] of the last"""
    os.makedirs(d)
    args = []
    for i, (ids, g) in enumerate(prompts):
        with open("%s/ids%d" % (d, i), "w") as f:
            f.write(",".join(map(str, ids)))
        args += ["ids%d" % i, str(g)]
    with open(d + "/all", "w") as f:
        f.write(",".join(map(str, sorted({t for ids, _ in prompts for t in ids} | {0}))))
    env = dict(os.environ, TIE_EXACT="0" if fast else os.environ.get("EXACT", "1"), **({"TIE_CHUNK": str(chunk)} if chunk else {}))
    env.setdefault("TIE_MAX_SEQ", "2048")
    r = subprocess.run([tie, model, "again", *args], cwd=d, env=env, capture_output=True, text=True)
    kept = [int(m[1]) for m in re.finditer(r"^AGAIN (\d+) of \d+: ", r.stdout, re.M)]
    if r.returncode or len(kept) != len(prompts):
        raise SystemExit("test_prefix: tieops failed:\n" + (r.stdout + r.stderr)[-600:])
    n = sum(g for _, g in prompts)
    r = subprocess.run([sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--head-ctas", "64", "--ids", d + "/all", "--made", made,
                        "--jobs", JOBS, "--stop-at-argmax", str(n), "--logits", d + "/z", "--no-noise"], capture_output=True, text=True)
    if r.returncode or "logits at" not in r.stdout:
        raise SystemExit("test_prefix: the replay failed:\n" + (r.stdout + r.stderr)[-600:])
    last = prompts[-1][1]
    z = [np.fromfile(d + "/z" + ("" if i == n else ".%d" % i), np.float32)[:256] for i in range(n - last + 1, n + 1)]
    if not all(len(np.unique(x)) > 48 and np.isfinite(x).all() for x in z):       # (a head of a row a workgroup: 64 of them)
        raise SystemExit("test_prefix: logits that nothing wrote, or that say nothing: %s" % [len(np.unique(x)) for x in z])
    os.remove(d + "/trace.bin")
    return kept, z


def damaged(tie, model, d, plant):
    """-> 0: fast mode answers the same prompt with no token, whether the damaged one is read or kept"""
    sys.path[:0] = [os.path.join(TOP, x) for x in ("tests/exact/gpu", "tests/exact", "tests/exact/ref", "aarch64/tests", "scripts")]
    import test_finite_fast as T
    with open(model, "rb") as f, open(d + "/bad.gguf", "wb") as g:
        g.write(T.damage(T.untie(f.read()), "token_embd.weight", row=T.BAD))
    good = [300 + i for i in range(40)]
    bad = good[:5] + [T.BAD] + good[6:]
    said = {}
    for name, seqs in (("kept", (bad, bad + good[:3])), ("alone", (bad + good[:3],)), ("good", (bad, good, good + bad[:3]))):
        args = []
        for i, ids in enumerate(seqs):
            with open("%s/%s%d" % (d, name, i), "w") as f:
                f.write(",".join(map(str, ids)))
            args += ["%s%d" % (name, i), "1"]
        r = subprocess.run([tie, "bad.gguf", "again", *args], cwd=d, env=dict(os.environ, TIE_EXACT="0", TIE_CHUNK="16", TIE_MAX_SEQ="256"), capture_output=True, text=True)
        said[name] = re.findall(r"^AGAIN (\d+) of \d+: (\d+)", r.stdout, re.M)
        if os.path.exists(d + "/trace.bin"):
            os.remove(d + "/trace.bin")
    want = {"kept": [("0", T.NONE), ("0", T.NONE)], "alone": [("0", T.NONE)], "good": [("0", T.NONE), ("0", "0"), ("32", "0")]}
    ok = said == want
    if plant:
        print("a damaged token, a rule left out: " + ("NOT FOUND" if ok else "found"), flush=True)
        return ok
    print("a damaged token: %s" % ("no answer where it is read, after a fresh start and a kept one" if ok else "%s, NOT %s" % (said, want)), flush=True)
    return not ok


def main():
    a, fast, none, plants, cases = sys.argv[1:], False, False, [], []
    if len(a) < 2:
        sys.exit(__doc__)
    tie, model, a = os.path.abspath(a[0]), os.path.abspath(a[1]), a[2:]
    while a:
        x = a.pop(0)
        if x == "--fast":
            fast = True
        elif x == "--not-kept":
            none = True
        elif x == "--plant":
            plants.append((os.path.abspath(a.pop(0)), a.pop(0)))
        elif x == "--damaged":
            with tempfile.TemporaryDirectory() as tmp:
                return damaged(tie, model, tmp, plants)
        else:
            cases.append((tie, x))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (t, case) in enumerate(cases + plants):
            prompts, chunk, keep = parse(case, fast, none, rows(model))
            made = tmp + "/made-" + os.path.basename(t)
            kept, z = run(t, model, prompts, chunk, fast, "%s/%d" % (tmp, i), made)
            _, alone = run(t, model, prompts[-1:], chunk, fast, "%s/%d-alone" % (tmp, i), made)
            off = [k for k, (x, y) in enumerate(zip(z, alone)) if x.tobytes() != y.tobytes()]
            if t != tie:
                print("%s, a rule left out: %d kept, %s" % (case, kept[-1], "found, at answer token %s" % off if off else "NOT FOUND"), flush=True)
                bad |= not off
                continue
            print("%s%s: %d of %d kept%s, %s" % (case, " fast" if fast else "", kept[-1], len(prompts[-1][0]), "" if kept[-1] == keep else ", NOT %d" % keep,
                                                 "the bytes of a fresh start" if not off else "OTHER bytes at answer token %s" % off), flush=True)
            bad |= bool(off) or kept[-1] != keep
    print("test_prefix: " + ("FAILED" if bad else "ok"))
    return bad


if __name__ == "__main__":
    sys.exit(main())
