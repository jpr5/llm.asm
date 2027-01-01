#!/usr/bin/env python3
"""test_prefix.py TIEOPS MODEL [--amd] [--fast] [--copies] [--plant TIEOPS2 CASE].. [CASE..] -- a prompt that begins like what the cache
holds (gpu/bm/runtime/ops/prefix.inc): the logits after it, and after every token written behind it, are the bytes of a fresh
start, in fast mode that or one's that cuts its chunks at the same place, and as many tokens were kept as the rules allow.

No GPU: TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh), its launches run on
the SASS emulator (scripts/gpu/xemu/replay.py), the first 256 logits of each.  Each CASE is run in one go and then its last prompt
alone.

  CASE        N+G,K/N+G[,K/N+G..]: a prompt of N ids with G tokens written after it; then one of N ids that begins with K ids of the
              one before (its written tokens, the tracing NVRM's 0, count behind its N) and has another at K; and so on
  X.N+G       that prompt is X's (a letter; - nobody's; else a's): what another one's left, or nobody's, is not used, and as many launches
              run as when all of them are nobody's
  %S:CASE     a prompt goes on from a multiple of S (TIE_STEP; 1 when it isn't said), a prompt's copy is taken at one
  @C:CASE     in chunks of C tokens (TIE_CHUNK)
  =T:CASE     T tokens are kept, not what the rule for models without rings says
  --amd       TIEOPS has the gfx11 kernels and the emulator's end for a driver (scripts/gpu/ops_gfx11.sh, build/gpu/g11run/emuamd.o): its
              launches run on the wave32 emulator as they come (gpu/bm/kernels/gfx11/tests/hw/cosim.py).  It writes real tokens, so K <= N
  --fast      fast mode: a chunk rounds by its size, so the bytes may also be those of a fresh start in chunks as long as what was kept; with --copies whole chunks are kept
  --copies    the model has a state that can't go back: a prompt goes on from a copy of it (gpu/bm/runtime/ops/copies.inc)
  --damaged   fast mode and a file whose row of one token's embedding has a NaN: a prompt that has the token in the part that is kept
              gives no token, as a fresh start does (no launch runs); no CASE.  After --plant TIEOPS2 -: TIEOPS is the one with a rule left out
  --long      a prompt of 70,000 tokens in a context of 131,072, then the same one with more behind it: all of its whole steps are kept, in both
              modes; no CASE, no launch runs
  --plant TIEOPS2 CASE   TIEOPS2, built with -DPFX_PLANT=.. (a rule left out), has to give other bytes in this case, or, with X. or %S:, to keep other tokens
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


NEXT = 33       # (prefix.inc, PFX_NEXT)


def copies(prompts, c, step):
    """the tokens that the last prompt keeps when there is a running state: what copies.inc and prefix.inc do, over again"""
    at, tail, read, was, kept = set(), 0, [], None, 0
    for ids, _, who in prompts:
        n, p, tail = len(ids), 0, 0
        if who == was != "-":
            m = min(next((i for i, (a, b) in enumerate(zip(read, ids)) if a != b), min(len(read), n)), n - 1)
            m = m // step * step
            d = len(read) - m + 1 if m else NEXT if n > c else 0
            tail = d if d <= c or not m else 0
            p = max([x for x in at if x <= m], default=0)
        at, was, kept = {x for x in at if x <= p}, who, p
        place = 0 if not tail else max(n - tail + 1, 0) // step * step
        while p < n:
            r = min(c, n - p)
            if p < place:
                r = min(r, place - p)
            p += r
            left = n - p
            if who != "-" and p not in at and (left < 2 * c or p == place) and p % step == 0:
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
            keep = same // step * step
            if who == "-" or who != out[-1][2]:
                keep = 0
        else:
            keep = 0
        out.append((ids, g, who))
    if none:
        keep = copies(out, chunk or 512, step)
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
        r = subprocess.run([tie, "bad.gguf", "again", *args], cwd=d, env=dict(os.environ, TIE_EXACT="0", TIE_CHUNK="16", TIE_STEP="16", TIE_MAX_SEQ="256", TIE_ANY_WEIGHTS="1"), capture_output=True, text=True)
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


def shows(tie, model, d, plant):
    """-> 0: what is kept of a prompt, and of the same one again, is the same for every last prompt of its owner that has the same
    whole steps of 128 tokens in common with it: in both modes, no launches looked at"""
    bad = 0
    for exact, probe, lasts in ((e, *x) for e in ("1", "0") for x in ((188, [(n, k) for n in (40, 64, 100, 127) for k in (0, 1, 3, 4, 39)]), (300, [(200, k) for k in (128, 129, 150, 199)]), (490, [(500, k) for k in (384, 385, 450, 489)]))):
        seen = {}
        for n, k in lasts:
            ids = [300 + i % 700 for i in range(probe)]
            last = ids[:k] + [1100 + i % 90 for i in range(n - k)]
            for name, x in (("last", last), ("probe", ids)):
                with open("%s/%s" % (d, name), "w") as f:
                    f.write(",".join(map(str, x)))
            r = subprocess.run([tie, model, "again", "a:last", "1", "a:probe", "1", "a:probe", "1"], cwd=d, env=dict(os.environ, TIE_EXACT=exact, TIE_MAX_SEQ="2048"), capture_output=True, text=True)
            kept = tuple(int(m[1]) for m in re.finditer(r"^AGAIN (\d+) of \d+: ", r.stdout, re.M))
            if r.returncode or len(kept) != 3:
                raise SystemExit("test_prefix: tieops failed:\n" + (r.stdout + r.stderr)[-600:])
            seen.setdefault(kept, []).append((n, k))
        ok = len(seen) == 1
        bad |= not ok
        if not plant:
            print("%s mode: a prompt of %d tokens twice, behind %d last ones: %s" % ("exact" if exact == "1" else "fast", probe, len(lasts), "%d, %d and %d kept behind each" % next(iter(seen)) if ok else "NOT the same behind each: %s" % seen), flush=True)
    if plant:
        print("what is kept shows no single tokens, a rule left out: " + ("found" if bad else "NOT FOUND"), flush=True)
        return not bad
    return bad


def long(tie, model, d, plant):
    """-> 0: what is kept of a prompt ends where the prompt ends, not at a length that somebody took for the longest"""
    with open(model, "rb") as f, open(d + "/long.gguf", "wb") as g:
        b, n = re.subn(rb"(\.context_length\x04\0\0\0)....", lambda m: m[1] + struct.pack("<I", 131072), f.read(), flags=re.S)
        assert n == 1
        g.write(b)
    ids, bad = [300 + i * 7 % 701 for i in range(70100)], 0
    for exact in "10":
        args = []
        for name, n in (("first", 70000), ("next", 70100)):
            with open("%s/%s" % (d, name), "w") as f:
                f.write(",".join(map(str, ids[:n])))
            args += ["a:" + name, "1"]
        r = subprocess.run([tie, "long.gguf", "again", *args], cwd=d, env=dict(os.environ, TIE_EXACT=exact, TIE_MAX_SEQ="131072"), capture_output=True, text=True)
        kept = [int(m[1]) for m in re.finditer(r"^AGAIN (\d+) of \d+: ", r.stdout, re.M)]
        if os.path.exists(d + "/trace.bin"):
            os.remove(d + "/trace.bin")
        if r.returncode or len(kept) != 2:
            raise SystemExit("test_prefix: tieops failed:\n" + (r.stdout + r.stderr)[-600:])
        ok = kept == [0, 70000 // 128 * 128]
        bad |= not ok
        if not plant:
            print("%s mode: a prompt of 70,000 tokens, then 100 more: %d kept%s" % ("exact" if exact == "1" else "fast", kept[1], "" if ok else ", NOT 69888"), flush=True)
    if plant:
        print("a long prompt's end, a rule left out: " + ("found" if bad else "NOT FOUND"), flush=True)
        return not bad
    return bad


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
        elif x in ("--damaged", "--shows", "--long"):
            with tempfile.TemporaryDirectory() as tmp:
                return {"--damaged": damaged, "--shows": shows, "--long": long}[x](tie, model, tmp, plants)
        else:
            cases.append((tie, x))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (t, case) in enumerate(cases + plants):
            prompts, chunk, step, keep = parse(case, fast, none, rows(model))
            made = tmp + "/made-" + os.path.basename(t)
            kept, z, nl = run(t, model, prompts, chunk, step, fast, "%s/%d" % (tmp, i), made)
            _, alone, _ = run(t, model, prompts[-1:], chunk, step, fast, "%s/%d-alone" % (tmp, i), made)
            other = lambda y: [k for k, (a, b) in enumerate(zip(z, y)) if a.tobytes() != b.tobytes()]
            off, cut = other(alone), ""
            if off and fast and kept[-1] and t == tie:
                off, cut = other(run(t, model, prompts[-1:], kept[-1], step, fast, "%s/%d-cut" % (tmp, i), made)[1]), " that is cut there"
            if t != tie:
                seen = (step > 1 or any(p[2] != "a" for p in prompts)) and kept[-1] != keep      # (these give the right bytes, too)
                print("%s, a rule left out: %d kept, %s" % (case, kept[-1], "found, at answer token %s" % off if off else "found, by what was kept" if seen else "NOT FOUND"), flush=True)
                bad |= not off and not seen
                continue
            if any(p[2] != "a" for p in prompts):           # nothing kept: nothing of it shows, either
                # (as if they were nobody's; with copies, which an owner's prompts have taken of them, as if the ones before had been others)
                each = run(t, model, [(x, g, "-") if not none else (x if n == len(prompts) - 1 else [1299 - (y - 300) for y in x], g, w) for n, (x, g, w) in enumerate(prompts)],
                           chunk, step, fast, "%s/%d-nobody" % (tmp, i), made)[2]
                if not any(kept) and nl != each:
                    print("%s: %d launches, NOT %d" % (case, nl, each))
                    bad = 1
            print("%s%s: %d of %d kept%s, %s" % (case, " fast" if fast else "", kept[-1], len(prompts[-1][0]), "" if kept[-1] == keep else ", NOT %d" % keep,
                                                 "the bytes of a fresh start" + cut if not off else "OTHER bytes at answer token %s" % off), flush=True)
            bad |= bool(off) or kept[-1] != keep
    print("test_prefix: " + ("FAILED" if bad else "ok"))
    return bad


if __name__ == "__main__":
    sys.exit(main())
