#!/usr/bin/env python3
"""test_prefix.py TIEOPS MODEL [--amd] [--fast] [--copies] [--plant TIEOPS2 CASE].. [CASE..] -- a prompt that begins like what the cache
holds (gpu/bm/runtime/ops/prefix.inc): the logits after it, and after every token written behind it, are the bytes of a fresh
start, and as many tokens were kept as the rules allow.

No GPU: TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh), its launches run on
the SASS emulator (scripts/gpu/xemu/replay.py), the first 256 logits of each.  Each CASE is run in one go and then its last prompt
alone.

  CASE        N+G,K/N+G[,K/N+G..]: a prompt of N ids with G tokens written after it; then one of N ids that begins with K ids of the
              one before (its written tokens, the tracing NVRM's 0, count behind its N) and has another at K; and so on
  X.N+G       that prompt is X's (a letter; - nobody's; else a's): what another one's left, or nobody's, is not used, and as many launches
              run as when all of them are nobody's
  %S:CASE     exact mode goes on from a multiple of S (TIE_STEP; 1 when it isn't said), a prompt's copy is taken at one
  @C:CASE     in chunks of C tokens (TIE_CHUNK)
  =T:CASE     T tokens are kept, not what the rule for models without rings says
  --amd       TIEOPS has the gfx11 kernels and the emulator's end for a driver (scripts/gpu/ops_gfx11.sh, build/gpu/g11run/emuamd.o): its
              launches run on the wave32 emulator as they come (gpu/bm/kernels/gfx11/tests/hw/cosim.py).  It writes real tokens, so K <= N
  --fast      fast mode: whole chunks are kept
  --copies    the model has a state that can't go back: a prompt goes on from a copy of it (gpu/bm/runtime/ops/copies.inc)
  --damaged   fast mode and a file whose row of one token's embedding has a NaN: a prompt that has the token in the part that is kept
              gives no token, as a fresh start does (no launch runs); no CASE.  After --plant TIEOPS2 -: TIEOPS is the one with a rule left out
  --plant TIEOPS2 CASE   TIEOPS2, built with -DPFX_PLANT=.. (a rule left out), has to give other bytes in this case, or, with X., to keep other tokens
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
COSIM = [sys.executable, TOP + "/gpu/bm/kernels/gfx11/tests/hw/cosim.py", "--max-groups", "64", "--"]
AMD = "--amd" in sys.argv


def rows(model):
    """the tokens that the embedding has rows for"""
    with open(model, "rb") as f:
        b = f.read(64 << 20)
    i = b.index(b"\x11\0\0\0\0\0\0\0token_embd.weight") + 25
    return struct.unpack_from("<IQQ", b, i)[2]


def copies(prompts, c, fast, step):
    """the tokens that the last prompt keeps when there is a running state: what copies.inc and prefix.inc do, over again"""
    at, tail, read, full, was, kept = set(), 0, [], 0, None, 0
    for ids, _, who in prompts:
        n, p, last = len(ids), 0, tail
        tail = 0
        if who == was != "-":
            m = min(next((i for i, (a, b) in enumerate(zip(read, ids)) if a != b), min(len(read), n)), n - 1)
            d = last if m == n - 1 and m < len(read) else len(read) - m + 1       # (0: not known)
            tail = d if d <= c else 0
            m = min(m, full) // c * c if fast else m // step * step
            p = max([x for x in at if x <= m], default=0)
        at, full, was, kept = {x for x in at if x <= p}, min(full, p), who, p
        place = 0 if fast or not tail else max(n - tail + 1, 0) // step * step
        while p < n:
            r = min(c, n - p)
            if p < place:
                r = min(r, place - p)
            full += r if r == c and p == full else 0
            p += r
            left = n - p
            if who != "-" and p not in at and (left < 2 * c or p == place) and (full == p if fast else p % step == 0):
                at = set(sorted(at)[-3:]) | {p}
        read = ids
    return kept


def parse(case, fast, none, vocab):
    """-> prompts [(ids, steps, whose)], chunk or 0, the tokens that the last one keeps"""
    kept = None
    m = re.match(r"=(\d+):", case)
    if m:
        kept, case = int(m[1]), case[m.end():]
    chunk, step = 0, 1
    m = re.match(r"%(\d+):", case)
    if m:
        step, case = int(m[1]), case[m.end():]
    m = re.match(r"@(\d+):", case)
    if m:
        chunk, case = int(m[1]), case[m.end():]
    rng, out = np.random.default_rng(7), []
    for c in case.split(","):
        who, *c = re.fullmatch(r"(?:([a-zA-Z-])\.)?(?:(\d+)/)?(\d+)\+(\d+)", c).groups(default="0")
        k, n, g = map(int, c)
        who = "a" if who == "0" else who
        ids = [int(x) for x in rng.integers(300, min(vocab, 1300) - 1, n)]
        if out:
            old = out[-1][0] + [0] * (out[-1][1] - 1)
            ids[:k] = old[:k]
            if k < min(n, len(old)) and ids[k] == old[k]:
                ids[k] += 1
            same = min(next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), n)), len(out[-1][0]), n - 1)
            c = chunk or 512
            keep = min(same, len(out[-1][0]) // c * c) // c * c if fast else same // step * step
            if who == "-" or who != out[-1][2]:
                keep = 0
        else:
            keep = 0
        out.append((ids, g, who))
    if none:
        keep = copies(out, chunk or 512, fast, step)
    return out, chunk, step, keep if kept is None else kept


def said(z):
    """logits that a head wrote"""
    if not all(len(np.unique(x)) > 48 and np.isfinite(x).all() for x in z):       # (a head of a row a workgroup: 64 of them)
        raise SystemExit("test_prefix: logits that nothing wrote, or that say nothing: %s" % [len(np.unique(x)) for x in z])
    return z


def run(tie, model, prompts, chunk, step, fast, d, made):
    """-> the tokens kept of each prompt, [logits of each answer token] of the last, the launches"""
    os.makedirs(d)
    args = []
    for i, (ids, g, who) in enumerate(prompts):
        with open("%s/ids%d" % (d, i), "w") as f:
            f.write(",".join(map(str, ids)))
        args += [who + ":ids%d" % i, str(g)]
    with open(d + "/all", "w") as f:
        f.write(",".join(map(str, sorted({t for ids, _, _ in prompts for t in ids} | {0}))))
    env = dict(os.environ, TIE_EXACT="0" if fast else os.environ.get("EXACT", "t" if AMD else "1"), **({"TIE_CHUNK": str(chunk)} if chunk else {}), **({"TIE_STEP": str(step)} if step != 128 else {}))
    env.setdefault("TIE_MAX_SEQ", "2048")
    if AMD:
        env["TIE_DUMP_LOGITS"] = d + "/z"
    r = subprocess.run((COSIM if AMD else []) + [tie, model, "again", *args], cwd=d, env=env, capture_output=True, text=True)
    kept = [int(m[1]) for m in re.finditer(r"^AGAIN (\d+) of \d+: ", r.stdout, re.M)]
    if r.returncode or len(kept) != len(prompts):
        raise SystemExit("test_prefix: tieops failed:\n" + (r.stdout + r.stderr)[-600:])
    n, last = sum(g for _, g, _ in prompts), prompts[-1][1]
    if AMD:                                                     # (one file, a token's logits after the other's)
        z = list(np.fromfile(d + "/z", np.float32).reshape(n, -1)[n - last:, :256])
        return kept, said(z), int(re.search(r"submits, (\d+) launches", r.stderr)[1])
    r = subprocess.run([sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--head-ctas", "64", "--ids", d + "/all", "--made", made,
                        "--jobs", JOBS, "--stop-at-argmax", str(n), "--logits", d + "/z", "--no-noise"], capture_output=True, text=True)
    if r.returncode or "logits at" not in r.stdout:
        raise SystemExit("test_prefix: the replay failed:\n" + (r.stdout + r.stderr)[-600:])
    z = [np.fromfile(d + "/z" + ("" if i == n else ".%d" % i), np.float32)[:256] for i in range(n - last + 1, n + 1)]
    os.remove(d + "/trace.bin")
    return kept, said(z), int(re.search(r"replay: (\d+) launches in", r.stdout)[1])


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
        elif x == "--amd":
            pass
        elif x == "--copies":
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
            prompts, chunk, step, keep = parse(case, fast, none, rows(model))
            made = tmp + "/made-" + os.path.basename(t)
            kept, z, nl = run(t, model, prompts, chunk, step, fast, "%s/%d" % (tmp, i), made)
            _, alone, _ = run(t, model, prompts[-1:], chunk, step, fast, "%s/%d-alone" % (tmp, i), made)
            off = [k for k, (x, y) in enumerate(zip(z, alone)) if x.tobytes() != y.tobytes()]
            if t != tie:
                seen = any(p[2] != "a" for p in prompts) and kept[-1] != keep      # (somebody else's start gives the right bytes, too)
                print("%s, a rule left out: %d kept, %s" % (case, kept[-1], "found, at answer token %s" % off if off else "found, by what was kept" if seen else "NOT FOUND"), flush=True)
                bad |= not off and not seen
                continue
            if any(p[2] != "a" for p in prompts):           # nothing kept: nothing of it shows, either
                each = run(t, model, [(x, g, "-") for x, g, _ in prompts], chunk, step, fast, "%s/%d-nobody" % (tmp, i), made)[2]
                if not any(kept) and nl != each:
                    print("%s: %d launches, NOT %d" % (case, nl, each))
                    bad = 1
            print("%s%s: %d of %d kept%s, %s" % (case, " fast" if fast else "", kept[-1], len(prompts[-1][0]), "" if kept[-1] == keep else ", NOT %d" % keep,
                                                 "the bytes of a fresh start" if not off else "OTHER bytes at answer token %s" % off), flush=True)
            bad |= bool(off) or kept[-1] != keep
    print("test_prefix: " + ("FAILED" if bad else "ok"))
    return bad


if __name__ == "__main__":
    sys.exit(main())
