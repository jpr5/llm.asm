#!/usr/bin/env python3
"""test_slots.py TIEOPS MODEL [--planted TIEOPS2] [--fast] [--alone] [CASE..] | --fits PROGRAM -- several requests in one pass of the model
(gpu/bm/runtime/ops/slots.inc): each one's logits in exact mode, the first of the vocabulary, are the bytes that it has alone,
and those of the contract's own model (tests/exact/ref/model.py), after its prompt and after every generated token.

No GPU: TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh), its launches run on
the SASS emulator (scripts/gpu/xemu/replay.py).  MODEL: aarch64/tests/gen_gguf.py's synth-g4-turns.gguf has what counts, Q6_K
matrices beside Q4_K ones, in the first layer and the last: a prompt's tokens read their Q8_0 rows, a generated token its own.  The generated tokens are given, as
nothing chooses any here.

  --planted TIEOPS2   the same built with -DSL_PLANT (several rows taken for a prompt's): its test has to fail
  --fast              fast mode: no byte is promised; says how far each logit is from the request's alone
  --alone             a family that model.py doesn't have: only against the request alone (scripts/gpu/test_exact_prompts.sh
                      compares that one with the CPU engine)
  --steer PLAN,PLAN..  exact mode, with --alone: the engine has these plans (`tie steer --plan`), and a CASE's request says which it
                      has after a slash: N, 1 for the first, N*S at S times its strengths, 0 or nothing: none.  Alone it's in an engine
                      that has its plan and no other (TIE_STEER, a request without: in one that has none)
  --bounds            every request at once and nothing else: no launch reads or writes outside what was allocated (TIEOPS is a
                      trace of TRACE_GUARD=1).  SLOTS_SHORT=N: replay.py's --short
  --fits PROGRAM      slots_fits.asm: a pass that has too many requests or rows, one request twice, or one past its context, is
                      refused before anything is written, and every other one is not
  SLOTS_CTX=N         the context, also one longer than the file says
  TIE_GUESS=N, Nx     each pass reads N more of a request's tokens behind its own, as if they were guessed; x: and a wrong one, which is
                      taken back.  Compared with the same without
  TIE_DRAFT=1         with TIE_DRAFT_ROWS=2: the model's own layer guesses for all that write (slots_draft.inc), and for one that is alone as
                      draft.inc does.  The tracing driver's GPU says token 0, so every other token that is read is a 0: guesses
                      that are right and wrong ones.  Compared with the same without, and in exact mode the layer's own scores with the
                      reference's (tests/exact/gpu/test_draft.py): a guess changes no answer, so nobody else would see a wrong one
  CASE                START:PROMPT:TOKENS,..[@PIECE] a request each: the pass before which it comes, its prompt's length, the
                      tokens it reads after it; a prompt that comes while others write is read beside them, PIECE tokens
                      a pass (0, or none given: alone).  TIE_CHUNK as tieops reads it.  CODE: the tieops whose kernels run in place of
                      TIEOPS' own, by name (a Blackwell build's launches on the kernels' sm86 form)"""
import itertools
import os
import re
import struct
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
BOUNDS = "--bounds" in sys.argv


VOCAB = [150000]
SIDE = [0]                                          # places of the last run where chains ran side by side


def ids_of(k, n, p=None):
    r = np.random.default_rng(100 + k)
    ids = [int(x) for x in r.integers(300, VOCAB[0], n)]
    if p is not None and "TIE_DRAFT" in os.environ:
        ids[p:] = [x if r.integers(0, 5) < 2 else 0 for x in ids[p:]]
    return ids


def vocab_of(model):
    """the tokens a GGUF file's tokenizer has"""
    with open(model, "rb") as f:
        b = f.read(1 << 26)
    i = b.index(b"tokenizer.ggml.tokens") + 21
    kind, item, n = np.frombuffer(b, np.uint32, 2, i).tolist() + np.frombuffer(b, np.uint64, 1, i + 8).tolist()
    assert (kind, item) == (9, 8)
    return n


def with_context(model, ctx, d):
    """the model, or a copy in folder d whose file says that it has a context of ctx tokens: a generated one has 512, and the
    engine takes no more than the file says"""
    with open(model, "rb") as f:
        b = bytearray(f.read())
    i = b.index(b".context_length") + 15
    assert b[i:i + 4] == b"\4\0\0\0"                    # a u32
    if int.from_bytes(b[i + 4:i + 8], "little") >= ctx:
        return model
    b[i + 4:i + 8] = ctx.to_bytes(4, "little")
    with open(d + "/model.gguf", "wb") as f:
        f.write(b)
    return d + "/model.gguf"


def run(tie, model, reqs, d, made, fast, ctx, piece=0, turned=False, more={}, quiet=False, noise=True, whose="", kept=None, drafts=None):
    """{(request, ids read): logits}: reqs [(start, prompt, ids)] through tieops slots and the emulator.  whose: a letter for each, or -;
    kept: a list that gets (request, its place, the tokens it didn't have to read) of each that has an owner; drafts: a dict that gets
    {(request, its tokens so far): logits} of the layer for drafts"""
    os.makedirs(d)
    args, every = [], set()
    for i, (start, p, ids) in enumerate(reqs):
        with open("%s/ids%d" % (d, i), "w") as f:
            f.write(",".join(map(str, ids)))
        args += [str(start), str(p), (whose[i] + ":" if whose else "") + "ids%d" % i]
        every |= set(ids)
    with open(d + "/all", "w") as f:
        f.write(",".join(map(str, every)))
    env = dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_PIECE=str(piece), TIE_EXACT="0" if fast else os.environ.get("TIE_EXACT", "1"))
    env.update({k: v for k, v in more.items() if v is not None})
    for k in more:
        if more[k] is None:
            env.pop(k, None)
    r = r0 = subprocess.run([tie, model, "slots", *args], cwd=d, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("test_slots: tieops failed:\n" + r.stderr[-600:])
    said, lane, lanes = [], None, []                    # by choice on the GPU: whose, or None: a wrong guess's, or the layer's for drafts
    for m in re.finditer(r"^(?:(SLOT|LATE|DRAFT) (\d+) (\d+)(?: |$)|(WRONG|DRAFT|LANE)$)", r.stdout, re.M):
        if m[1] == "LATE":                              # (the second of two tokens side by side, taken by the step after)
            said[lane] = int(m[2]), int(m[3])
            continue
        if m[4] == "LANE":
            lane = len(said)
            lanes.append(lane)
        said.append(((int(m[2]), int(m[3])) + (m[1] == "DRAFT") * (0,)) if m[1] else None)
    for k in lanes if turned else ():                   # (the second lane first: it chooses before the step's own)
        said[k - 1:k + 1] = said[k], said[k - 1]
    if kept is not None:
        kept += [tuple(map(int, m.groups())) for m in re.finditer(r"^KEPT (\d+) (\d+) (\d+)$", r.stdout, re.M)]
    with open(d + "/places", "w") as f:                 # (each request's own memory: a launch that touches another one's is an error)
        f.write("".join(x[6:] + "\n" for x in r.stdout.split("\n") if x.startswith("PLACE ")))
    want = sorted((i, k) for i, (_, p, ids) in enumerate(reqs) for k in range(p, len(ids) + 1))
    if sorted(x for x in said if x and len(x) == 2) != want:
        raise SystemExit("test_slots: tieops answered for %s, not %s" % (said, want))
    r = subprocess.run([sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--head-ctas", str(CTAS), "--ids", d + "/all",
                        "--made", made, "--jobs", JOBS, "--stop-at-argmax", str(len(said)), "--logits", d + "/z"] + (["--places", d + "/places"] if JOBS == "1" else []) + turned * ["--last-first"] + (not noise) * ["--no-noise"] + BOUNDS * ["--bounds", "--short", os.environ.get("SLOTS_SHORT", "0")] +
                       (["--code", os.environ["CODE"]] if "CODE" in os.environ else []), capture_output=True, text=True)
    if r.returncode or "logits at" not in r.stdout:
        told = [x for x in r.stdout.split("\n") if "outside every" in x or "touches the memory" in x or "beside it" in x]
        raise SystemExit("test_slots: the replay failed:\n" + ("\n".join(told[:4]) or (r.stdout + r.stderr)[-600:]))
    cut = len(re.findall(r"^replay: launch \d+ .* the first", r.stdout, re.M))
    if cut > len(said):
        raise SystemExit("test_slots: the replay cut more than the heads")
    z = [np.fromfile(d + "/z" + ("" if n + 1 == len(said) else ".%d" % (n + 1)), np.float32)[:CTAS * 4] for n in range(len(said))]
    if not all(x.any() for x in z):
        raise SystemExit("test_slots: logits that nothing wrote")
    SIDE[0] = int((re.findall(r"^replay: (\d+) times chains side by side", r.stdout, re.M) or [0])[0])
    if len(reqs) > 1 and not quiet:
        print("  " + re.search(r"^slots: (.*), in \d+ us(.*)$", r0.stderr, re.M).expand(r"\1\2"), flush=True)
    if drafts is not None:
        drafts.update({k[:2]: v for k, v in zip(said, z) if k and len(k) == 3})
    return {k: v for k, v in zip(said, z) if k and len(k) == 2}


def plan_list(paths):
    """the list of plans that an engine gets for a choice per request (runtime/ops/steer.inc)"""
    b = [open(p, "rb").read() for p in paths]
    h = struct.pack("<8sII%dQ" % len(b), b"TIESTSET", 1, len(b), *map(len, b))
    return h + bytes(-len(h) % 64) + b"".join(b)


def strengths(plan, by):
    """each record's, by times the plan's"""
    n, = struct.unpack_from("<I", plan, 16)
    return np.array([struct.unpack_from("<f", plan, 64 + 32 * i + 8)[0] for i in range(n)], np.float32) * np.float32(by)


def steered(d, plans, asks):
    """what tieops gets for all requests, and for each alone: its own plan at its own strength, with TIE_STEER's form"""
    with open(d + "/list", "wb") as f:
        f.write(plan_list(plans))
    sets, alone = b"", []
    for i, (n, by) in enumerate(asks):
        if not n:
            sets += struct.pack("<II", 0, 0)
            alone.append({})
            continue
        b = bytearray(open(plans[n - 1], "rb").read())
        a = strengths(b, by)
        sets += struct.pack("<II", n, len(a)) + a.tobytes()
        for k, v in enumerate(a):
            struct.pack_into("<f", b, 64 + 32 * k + 8, v)
        with open("%s/own%d" % (d, i), "wb") as f:
            f.write(b)
        alone.append({"TIE_STEER_PLAN": "%s/own%d" % (d, i)} if a.any() else {})
    with open(d + "/sets", "wb") as f:
        f.write(sets)
    return {"TIE_STEER_PLAN": d + "/list", "TIE_STEER_SETS": d + "/sets"}, alone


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


REFS = {}


def drafts_of(model, reqs, which):
    """the contract's own layer for drafts: its logits behind so many tokens of a request"""
    sys.path[:0] = [os.path.join(TOP, "tests", "exact", "gpu"), os.path.join(TOP, "tests", "exact")]
    import test_draft
    test_draft.R.load(build_dir=os.path.join(TOP, "build", "xemu", "ref"))
    ref = REFS[model] = REFS.get(model) or test_draft.Ref(model)
    return {(i, k): np.asarray(ref.draft(reqs[i][2][:k]), np.float32)[:CTAS * 4].copy() for i, k in which}


def same(a, b):
    return a.tobytes() == b.tobytes()


SL_MAX, MAX_CHUNK = 16, 512


def fits(program):
    """slots_fits.asm on the edges of each limit and on 20,000 passes near them; the limits written down again here"""
    def right(w, n, slot, most, cur, g, seq, chunk, end, pick, row, pos, vocab, tok):
        pos = pos[:cur] + [g] + pos[cur + 1:]
        most = min(max(most, 1), SL_MAX)
        if w + (n > 0) > SL_MAX or not w + (n > 0) or w and w + n > min(chunk, MAX_CHUNK) or n and end > 1:
            return 0
        if vocab and any(t >= vocab for t in tok[:w]):      # (0: a tool without a head)
            return 0
        who = [(r, len(list(g))) for r, g in itertools.groupby(row[:w])] + ([(slot, n)] if n else [])   # (guesses right behind a request's own row)
        return int(len(who) <= most and len({r for r, _ in who}) == len(who) and all(r < most and pos[r] + k <= seq for r, k in who))
    big, every, zero = 0xffffffff, list(range(16)), [0] * 16
    c = [[0, 0, 0, 4, 0, 0, 1024, 512, every, zero], [16, 0, 0, 16, 0, 0, 1024, 512, every, zero],
         [15, 400, 15, 16, 0, 0, 1024, 512, every, zero], [16, 1, 15, 16, 0, 0, 1024, 512, every, zero], [17, 0, 0, 99, 0, 0, 1024, 512, every, zero],
         [15, 497, 15, 16, 0, 0, 1024, 512, every, zero], [15, 498, 15, 16, 0, 0, 1024, 512, every, zero], [15, 498, 15, 16, 0, 0, 4096, 2048, every, zero],
         [2, 200, 3, 4, 0, 0, 1024, 201, every, zero], [2, 199, 3, 4, 0, 0, 1024, 201, every, zero],
         [big, 0, 0, 16, 0, 0, 1024, 512, every, zero], [big, 2, 0, 16, 0, 0, 1024, 512, every, zero], [1, big, 1, 16, 0, 0, 1024, 512, every, zero],
         [0, 4096, 0, 16, 0, 0, 4096, 512, every, zero], [0, 4097, 0, 16, 0, 0, 4096, 512, every, zero], [0, big, 0, 16, 0, 0, 4096, 512, every, zero],
         [4, 0, 0, 3, 0, 0, 1024, 512, every, zero], [3, 1, 3, 3, 0, 0, 1024, 512, every, zero], [2, 1, 1, 4, 0, 0, 1024, 512, every, zero],
         [2, 0, 0, 4, 0, 0, 1024, 512, [2, 2] + zero[2:], zero], [2, 0, 0, 4, 0, 0, 1024, 512, [2, 4] + zero[2:], zero],
         [1, 8, big, 4, 0, 0, 1024, 512, every, zero], [1, 0, 0, 4, 0, 0, 1024, 512, [big] + every[1:], zero],
         [1, 0, 0, 4, 0, 1023, 1024, 512, every, zero], [1, 0, 0, 4, 0, 1024, 1024, 512, every, zero], [1, 0, 0, 4, 0, big, 1024, 512, every, zero],
         [0, 8, 1, 4, 0, 0, 1024, 512, every, [0, 1016] + zero[2:]], [0, 8, 1, 4, 0, 0, 1024, 512, every, [0, 1017] + zero[2:]],
         [1, 0, 0, 0, 0, 0, 1024, 512, every, zero], [1, 0, 0, 0, 0, 0, 1024, 512, [1] + every[1:], zero]]
    r = np.random.default_rng(1)
    for _ in range(20000):
        most, seq, chunk = int(r.integers(0, 18)), int(r.integers(1, 700)), int(r.integers(1, 700))
        w, n = int(r.integers(0, max(most, 1) + 2)), int(r.choice([0, 1, r.integers(1, 700)]))
        row = [int(x) for x in r.permutation(max(most, 16) + (r.integers(0, 4) == 0))[:16]]
        if most < 16 and r.integers(0, 4):
            row = sorted(row)
        if r.integers(0, 8) == 0:
            row[int(r.integers(0, 16))] = row[0]
        if r.integers(0, 4) == 0:                           # several rows of one, and more of them than there are requests
            row = sorted(x % max(most, 1) for x in row)
            w = int(r.integers(1, 17))
        pos = [int(x) for x in r.integers(0, seq + 2 if r.integers(0, 8) == 0 else max(1, seq - 1), 16)]
        slot = int(r.integers(0, 17)) if r.integers(0, 2) else min(w, 15)
        if n and slot < 16 and r.integers(0, 2):
            pos[slot] = max(0, seq - n + int(r.integers(0, 2)))
        c.append([w, n, slot, most, int(r.integers(0, 16)), int(r.integers(0, seq + 1)), seq, chunk, row, pos])
    # whether the piece is its prompt's last (or something else than yes or no), and a request to go on with
    c = [x[:8] + [int(r.choice([0, 1, 1, 0, 0, 1, 2, big])), int(r.choice([0, x[3] % 16, max(x[3], 1) - 1, max(x[3], 1), r.integers(0, 40), big]))] + x[8:] for x in c]
    # and the writers' tokens: most of them there, some one behind the last, or the -1 of a request that has none
    c = [x + [500, [int(t) for t in r.integers(0, 500, 16)]] for x in c]
    for x in c[30:]:
        if r.integers(0, 4) == 0:
            x[12], x[13][int(r.integers(0, 16))] = int(r.choice([500, 0, 1])), int(r.choice([499, 500, big, 0x80000000]))
    c += [[2, 0, 0, 4, 0, 0, 1024, 512, 0, 0, every, zero, v, [3, t] + zero[2:]] for v, t in ((500, 499), (500, 500), (500, big), (0, big))]
    c += [[1, n, 1, 4, 0, 0, 1024, 512, 1, 0, every, zero, 500, [500] + zero[1:]] for n in (0, 8)]
    data = np.array([x[:10] + x[10] + x[11] + [x[12]] + x[13] for x in c], np.uint32)
    p = subprocess.run([program], input=data.tobytes(), capture_output=True)
    got = np.frombuffer(p.stdout, np.uint32).reshape(-1, 2)
    want = np.array([(right(*x), x[9] < min(max(x[3], 1), SL_MAX)) for x in c], np.uint32)
    if p.returncode or len(got) != len(c):
        print("test_slots: slots_fits ended with %d after %d of %d passes" % (p.returncode, len(got), len(c)))
        return 1
    bad = np.flatnonzero((got != want).any(axis=1))
    both = [((want[:, i] == 0).sum(), ((want[:, i] == 0) & (got[:, i] == 0)).sum()) for i in (0, 1)]
    print("passes that don't fit: %d of %d, %d refused before anything was written; requests there aren't: %d, %d refused%s" % (
        both[0][0], len(c), both[0][1], *both[1], "" if not len(bad) else "; WRONG: %s gave %s" % (c[bad[0]], got[bad[0]])), flush=True)
    return int(len(bad) > 0)


def main():
    if sys.argv[1:2] == ["--fits"]:
        return fits(os.path.abspath(sys.argv[2]))
    a, planted, fast = sys.argv[1:], None, False
    if "--planted" in a:
        i = a.index("--planted")
        planted = os.path.abspath(a[i + 1])
        del a[i:i + 2]
    plans = []
    if "--steer" in a:
        i = a.index("--steer")
        plans = [os.path.abspath(p) for p in a[i + 1].split(",")]
        del a[i:i + 2]
    lone = "--alone" in a
    if lone:
        a.remove("--alone")
    if BOUNDS:
        a.remove("--bounds")
    if "--fast" in a:
        a.remove("--fast")
        fast = True
    if len(a) < 2:
        sys.exit(__doc__)
    tie, model, bad, turned = os.path.abspath(a[0]), os.path.abspath(a[1]), 0, False
    VOCAB[0] = min(VOCAB[0], vocab_of(model))
    with tempfile.TemporaryDirectory() as tmp:
        made = tmp + "/made"
        model = with_context(model, int(os.environ.get("SLOTS_CTX", 0)), tmp)
        for n, case in enumerate(a[2:] or CASES):
            reqs, (spec, _, piece) = [], case.partition("@")
            piece = int(piece or 0)
            asks = []
            for i, c in enumerate(spec.split(",")):
                c, _, ask = c.partition("/")
                which, _, by = ask.partition("*")
                asks.append((int(which or 0), float(by or 1)))
                s, p, g = map(int, c.split(":"))
                reqs.append((s, p, ids_of(16 * n + i, p + g, p)))
            ctx = int(os.environ.get("SLOTS_CTX", 0)) or max(256, 1 << max(len(r[2]) for r in reqs).bit_length())
            more, own = {}, [{}] * len(reqs)
            if plans:
                os.makedirs("%s/%d-s" % (tmp, n))
                more, own = steered("%s/%d-s" % (tmp, n), plans, asks)
            guessed = {}
            both = run(tie, model, reqs, "%s/%d" % (tmp, n), made, fast, ctx, piece, more=more, drafts=guessed)
            if guessed and not fast:
                ref = drafts_of(model, reqs, guessed)
                wd = [k for k in sorted(guessed) if not same(guessed[k], ref[k])]
                print("%s: the layer for drafts chose %d times beside others: %s" % (case, len(guessed), "NOT the reference's scores at (request, tokens) %s" % wd if wd else
                                                                                   "the reference's scores"), flush=True)
                bad |= bool(wd)
            if "TIE_DRAFT" in os.environ and len(reqs) > 1 and not guessed:
                print("%s: the layer for drafts chose nothing" % case, flush=True)
                bad = 1
            print("%s: requests side by side at %d places" % (case[:60], SIDE[0]), flush=True)
            if BOUNDS:
                print("%s: %s mode, a context of %d: %d requests, nothing outside the allocations" % (case[:60], "fast" if fast else "exact", ctx, len(reqs)), flush=True)
                continue
            alone = {}
            for i, (_, p, ids) in enumerate(reqs):
                z = run(tie, model, [(0, p, ids)], "%s/%d-%d" % (tmp, n, i), made, fast, ctx, more={"TIE_GUESS": "0", "TIE_DRAFT": None, "TIE_DRAFT_ROWS": None, **own[i]})
                alone.update({(i, k): v for (_, k), v in z.items()})
            if not turned and len(reqs) > 2:            # their own calls run side by side (encoders/qmd3_side.inc): in the other
                turned = True                           # order the bytes are the same, and in neither does one touch another's
                other = run(tie, model, reqs, "%s/%d-t" % (tmp, n), made, fast, ctx, piece, True, more)
                wt = [k for k in sorted(both) if not same(both[k], other[k])]
                print("%s: side by side, the last one first: %s" % (case, "DIFFERENT at %s" % wt if wt else "the same bytes"), flush=True)
                bad |= bool(wt)
            if fast:
                both, alone = ({k: v[:CTAS] for k, v in x.items()} for x in (both, alone))   # (a step's own head: a row a CTA)
                d = {k: float(np.abs(both[k] - alone[k]).max()) for k in both}
                span = max(float(np.ptp(v)) for v in alone.values())
                print("%s: fast mode: at most %.3g from the logits alone, which span %.3g; %d of %d the same bytes" %
                      (case, max(d.values()), span, sum(same(both[k], alone[k]) for k in both), len(both)), flush=True)
                if not np.max(list(d.values())) < 0.2 * span:        # (random weights: a step alone and a prompt read at once are as far apart)
                    bad = 1
                continue
            ref = alone if lone else contract_of(model, reqs)
            wa = [k for k in sorted(both) if not same(both[k], alone[k])]
            wr = [k for k in sorted(both) if not same(both[k], ref[k])]
            print("%s: %d answers of %d requests: %s, %s" % (
                case, len(both), len(reqs), "the bytes each has alone" if not wa else "DIFFERENT from alone at (request, ids read) %s" % wa,
                "" if lone else "the contract's" if not wr else "NOT the contract's at %s" % wr), flush=True)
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
