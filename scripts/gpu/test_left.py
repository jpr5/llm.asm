#!/usr/bin/env python3
"""test_left.py TIEOPS FOLDER [options] -- nothing of what a request left on the card gets into the next one's answer, for every family, without a
GPU: tieops writes over the scratch before each pass, and over a place's caches and running states before a request that keeps nothing
(gpu/bm/linux/fill.inc, TIE_FILL), and each request's logits are the bytes that it has alone with fresh memory.  The launches run whole on the
SASS emulator (scripts/gpu/xemu/replay.py) with a guard behind every allocation: one that takes an address from what was left there
reads outside.

TIEOPS is linked against the tracing NVRM with TRACE_DATA=1 TRACE_GUARD=1 (scripts/gpu/trace/link.sh ops).  FOLDER gets the small models that aren't
there.  Which allocation is what stands in tests/security/card_memory.txt: one that isn't there is an error, so that a new buffer gets a line with
who writes it and why it may be shared.  A family that takes several requests runs with them, too: they come while others write,
in places that others have left; and with the layer's guesses for all that write (slots_draft.inc).  And a family with a layer of its own for drafts writes with it (TIE_DRAFT): what that layer keeps of a
request, and a token drafted wrong, is written over or left just so, and the next request's drafts and answers are those it has alone.

  --only TEXT      models whose name has it         --modes exact,fast
  --jobs N         cases at a time (the CPUs, and 3 GB for each)
  --code TIEOPS86  the kernels' sm86 form, for a Blackwell build's trace (link120.sh)
  --sites          which allocation is what, and nothing else
  --planted SITE   the check's own test: SITE (a line of card_memory.txt that isn't scratch) is written over, too: has to be found
  --with TEXT      as test_edges.py's --several
  --several        only the runs with several requests; --one: only those with one after the other; --drafts: only those that draft"""
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tests/exact/gpu"))
from at_once import at_once  # noqa: E402
import test_draft  # noqa: E402
import test_edges as e  # noqa: E402
import test_slots as t  # noqa: E402

TOP = t.TOP
LIST = os.path.join(TOP, "tests", "security", "card_memory.txt")
FILLED = "scratch", "state"
CTAS = 64
DRAFTS = {"draft-q4": (), "draft-q35": ("q35",), "draft-q36": ("q36",)}         # files with a layer for drafts (test_draft.py's)
CARRIED = "alloc_buffers.mk", "alloc_buffers.rows", "dr_alloc.lane"           # a draft begins with the streams of the last token of the pass before it
_labels, _kinds = {}, {}


def kinds():
    """{site: (what it is, the rest of its line)}"""
    if not _kinds:
        with open(LIST) as f:
            for n, line in enumerate(f, 1):
                if line.strip() and not line.startswith("#"):
                    p = [x.strip() for x in line.split("|")]
                    if len(p) != 5 or not all(p) or p[1] not in ("code", "weights", "table", "host", "state", "copy", "scratch", "join"):
                        raise SystemExit("%s:%d: five fields: site | code, weights, table, host, state, copy, scratch or join | who writes | how large | what checks it, or why it may be shared" % (LIST, n))
                    if p[0] in _kinds:
                        raise SystemExit("%s:%d: %s twice" % (LIST, n, p[0]))
                    _kinds[p[0]] = p[1:]
    return _kinds


def site_name(tie, at):
    """the label before an address in a program, and how many calls behind it"""
    if tie not in _labels:
        s = [x.split() for x in subprocess.run(["nm", tie], capture_output=True, text=True, check=True).stdout.split("\n")]
        _labels[tie] = sorted((int(x[0], 16), x[2]) for x in s if len(x) == 3 and x[1] in "tT")
    lab = _labels[tie]
    lo, hi = 0, len(lab)
    while lo < hi:
        m = (lo + hi) // 2
        lo, hi = (m + 1, hi) if lab[m][0] < at else (lo, m)     # (a call that ends a label's code returns to the next one's address)
    return lab[lo - 1][1]


def sites(tie, model, env):
    """[(site, name, bytes, flags, address)] of a run's allocations"""
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/ids", "w") as f:
            f.write("300,301,302")
        r = subprocess.run([tie, model, "again", "-:ids", "2"], cwd=d, env=dict(env, TIE_FILL="?"), capture_output=True, text=True, errors="replace")
    if r.returncode:
        return None, (r.stderr.strip().split("\n") or [""])[-1][:200]
    out = []
    for m in re.finditer(r"^FILL (\d+) (\d+) (\d+) (\d+)$", r.stderr, re.M):
        at, n, flags, va = map(int, m.groups())
        out.append((at, site_name(tie, at), n, flags, va))
    return out, ""


def fill_of(tie, model, env, planted="", carried=()):
    """TIE_FILL's value for a model; carried: scratch that a request's next pass reads, written over before each request"""
    have, why = sites(tie, model, env)
    if have is None:
        return None, why
    k, scratch, state = kinds(), set(), set()
    for at, name, n, flags, _ in have:
        if flags & 3:
            continue
        if name not in k:
            raise SystemExit("test_left: %s asks for %d bytes of card memory, and tests/security/card_memory.txt has no line for it" % (name, n))
        if (k[name][0] == "scratch" and name not in carried) or name == planted:
            scratch.add(at)
        elif k[name][0] == "state" or name in carried:
            state.add(at)
    return ",".join(map(str, sorted(scratch))) + "/" + ",".join(map(str, sorted(state))), ""


def replay(tie, d, n, code, made):
    look = [sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--head-ctas", str(CTAS), "--ids", d + "/all", "--made", made,
            "--stop-at-argmax", str(n), "--logits", d + "/z", "--no-noise", "--bounds"] + (["--code", code] if code else [])
    r = subprocess.run(look, capture_output=True, text=True)
    if r.returncode or "logits at" not in r.stdout:
        told = [x for x in r.stdout.split("\n") if "outside" in x or "beside it" in x]
        raise RuntimeError("\n      ".join(told[:3]) or (r.stdout + r.stderr)[-500:])
    return [np.fromfile(d + "/z" + ("" if i + 1 == n else ".%d" % (i + 1)), np.float32)[:CTAS * 4] for i in range(n)]


def after(tie, model, prompts, env, code, made, reads=lambda n: n):
    """the logits of prompts that come one after the other, [(ids, tokens written after them)], nobody's; reads(n): argmaxes for n tokens"""
    with tempfile.TemporaryDirectory() as d:
        args = []
        for i, (ids, n) in enumerate(prompts):
            with open("%s/ids%d" % (d, i), "w") as f:
                f.write(",".join(map(str, ids)))
            args += ["-:ids%d" % i, str(n)]
        with open(d + "/all", "w") as f:
            f.write(",".join(map(str, sorted({0} | {x for ids, _ in prompts for x in ids}))))
        r = subprocess.run([tie, model, "again", *args], cwd=d, env=env, capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError("tieops: " + r.stderr[-300:])
        if "TIE_DRAFT" in env and "drafting with" not in r.stderr:
            raise RuntimeError("tieops doesn't draft: " + r.stderr[-300:])
        z, out = replay(tie, d, sum(reads(n) for _, n in prompts), code, made), []
        for _, n in prompts:
            n = reads(n)
            out.append([x[:CTAS] for x in z[:n]] if env["TIE_EXACT"] == "0" else z[:n])     # (fast mode's head: a row a CTA)
            z = z[n:]
        return out


def one(tie, folder, name, mode, o):
    """requests one after the other -> (ok, line)"""
    t0, model = time.time(), "%s/%s.gguf" % (folder, name)
    env = dict(os.environ, TIE_MAX_SEQ="64", TIE_CHUNK="40", TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="t", TIE_CACHED="1")
    env.pop("TIE_FILL", None)
    fill, why = fill_of(tie, model, env, o["--planted"])
    if fill is None:
        return None, why
    r, vocab = np.random.default_rng(len(name)), min(150000, t.vocab_of(model))
    # (a long one, a short one that sees less of the cache, one token alone, and one longer than all: 20 and 40 are a chunk's kernels, 3 the ones for a few tokens)
    prompts = [([int(x) for x in r.integers(300, vocab, n)], w) for n, w in ((20, 2), (3, 2), (1, 2), (45, 1))]
    with tempfile.TemporaryDirectory() as d:
        try:
            alone = [after(tie, model, [p], env, o["--code"], d + "/made")[0] for p in prompts]
            both = after(tie, model, prompts, dict(env, TIE_FILL=fill), o["--code"], d + "/made")
        except RuntimeError as x:
            return False, str(x)
    bad = [(i, k) for i, (a, b) in enumerate(zip(alone, both)) for k, (x, y) in enumerate(zip(a, b)) if not t.same(x, y)]
    dead = [i for i, a in enumerate(alone) if not all(np.isfinite(x).all() and x.any() for x in a)]
    if bad or dead:
        return False, "different from alone at (request, token) %s" % bad if bad else "no numbers for requests %s" % dead
    return True, "%d requests one after the other: the bytes each has alone (%.0f s)" % (len(prompts), time.time() - t0)


def drafts(tie, folder, name, mode, o):
    """requests one after the other, their tokens drafted by the model's own layer, every second draft wrong -> (ok, line)"""
    t0, how = time.time(), DRAFTS[name] + (("fast",) if mode == "fast" else ())
    model = "%s/%s.gguf" % (folder, "-".join((name,) + how[len(DRAFTS[name]):]))
    test_draft.save(model, how)
    env = dict(os.environ, TIE_MAX_SEQ="64", TIE_CHUNK="40", TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="t", TIE_CACHED="1",
               TIE_DRAFT="1", TIE_DRAFT_MISS="2", TIE_DRAFT_ROWS="2")
    if os.path.exists(model + ".ple"):
        env["TIE_PLE_PATH"] = model + ".ple"
    env.pop("TIE_FILL", None)
    fill, why = fill_of(tie, model, env, o["--planted"], CARRIED)
    if fill is None:
        return False, why                               # (these files are made to be taken)
    r = np.random.default_rng(len(name))
    # (4 tokens: a draft that is right and one that is wrong, so each request begins with a right one again: the prompt's argmax, and for
    # each of the two passes the draft's and its two rows'.  The second reads fewer cells than the first left, the last one more)
    prompts = [([int(x) for x in r.integers(300, 150000, n)], w) for n, w in ((9, 4), (3, 4), (12, 4))]

    def reads(n):
        return 1 + 2 * (n - 1)
    with tempfile.TemporaryDirectory() as d:
        try:
            alone = [after(tie, model, [p], env, o["--code"], d + "/made", reads)[0] for p in prompts]
            both = after(tie, model, prompts, dict(env, TIE_FILL=fill), o["--code"], d + "/made", reads)
        except RuntimeError as x:
            return False, str(x)
    bad = [(i, k) for i, (a, b) in enumerate(zip(alone, both)) for k, (x, y) in enumerate(zip(a, b)) if not t.same(x, y)]
    dead = [i for i, a in enumerate(alone) if not all(np.isfinite(x).all() and x.any() for x in a)]
    if bad or dead:
        return False, "drafts: different from alone at (request, argmax) %s" % bad if bad else "drafts: no numbers for requests %s" % dead
    return True, "%d requests with drafts, one after the other: the bytes each has alone (%.0f s)" % (len(prompts), time.time() - t0)


def several(tie, folder, name, mode, o):
    """requests that come while others write, in places that others left"""
    t0, model = time.time(), "%s/%s.gguf" % (folder, name)
    fast = mode == "fast"
    fill, why = fill_of(tie, model, dict(os.environ, TIE_MAX_SEQ="64", TIE_EXACT="0" if fast else "t", TIE_FAST="t", TIE_CACHED="1"), o["--planted"])
    if fill is None:
        return None, why
    vocab = min(150000, t.vocab_of(model))
    ids = [[int(x) for x in np.random.default_rng(i).integers(300, vocab, n)] for i, n in enumerate((9, 24, 5, 7, 12))]
    # places for two or three: the third and later ones take what the first two left, one of them while its neighbour reads a prompt in pieces
    reqs = [(0, 6, ids[0]), (0, 21, ids[1]), (1, 3, ids[2]), (2, 4, ids[3]), (4, 10, ids[4])]
    more = {"TIE_FAST": "t", "TIE_CACHED": "1", "TIE_CHUNK": "40", "TIE_EXACT": "0" if fast else "t"}
    with tempfile.TemporaryDirectory() as d:
        try:
            alone = {}
            for i, x in enumerate(reqs):
                alone.update({(i, k): v for (_, k), v in t.run(tie, model, [(0, *x[1:])], "%s/a%d" % (d, i), d + "/made", fast, 64, more=more, quiet=True, noise=False).items()})
            both = t.run(tie, model, reqs, d + "/b", d + "/made", fast, 64, 8, more=dict(more, TIE_SLOTS="3", TIE_FILL=fill), quiet=True, noise=False, whose="-----")
            if fast:                                    # (a pass of several rounds otherwise than one alone: the same pass on fresh memory)
                alone = t.run(tie, model, reqs, d + "/c", d + "/made", fast, 64, 8, more=dict(more, TIE_SLOTS="3"), quiet=True, noise=False, whose="-----")
        except SystemExit as x:
            return False, str(x)
    most = CTAS if fast else CTAS * 4
    bad = [k for k in sorted(both) if not t.same(both[k][:most], alone[k][:most])]
    if bad:
        return False, "several at a time: different at (request, ids read) %s" % bad
    return True, "%d requests in 3 places, %d answers: the same bytes (%.0f s)" % (len(reqs), len(both), time.time() - t0)


def several_drafts(tie, folder, name, mode, o):
    """the same with the model's own layer, which guesses for all that write: the answers, and what the layer says of each token"""
    t0, fast = time.time(), mode == "fast"
    how = DRAFTS[name] + (("fast",) if fast else ())
    model = "%s/%s-s.gguf" % (folder, "-".join((name,) + how[len(DRAFTS[name]):]))
    test_draft.save(model, how)
    base = {"TIE_FAST": "t", "TIE_CACHED": "1", "TIE_CHUNK": "40", "TIE_EXACT": "0" if fast else "t", "TIE_DRAFT": "1", "TIE_DRAFT_ROWS": "2"}
    fill, why = fill_of(tie, model, dict(os.environ, TIE_MAX_SEQ="64", TIE_SLOTS="3", **base), o["--planted"], CARRIED)
    if fill is None:
        return False, why
    ids = []
    for i, (p, n) in enumerate(((6, 9), (21, 24), (3, 7), (4, 9), (10, 14))):
        r = np.random.default_rng(i)                    # (the tracing driver's layer guesses 0: some are right)
        ids.append([int(x) for x in r.integers(300, 150000, p)] + [0 if r.integers(0, 5) < 3 else int(x) for x in r.integers(300, 150000, n - p)])
    reqs = [(s, p, ids[i]) for i, (s, p) in enumerate(((0, 6), (0, 21), (1, 3), (2, 4), (4, 10)))]
    guessed, fresh = {}, {}
    with tempfile.TemporaryDirectory() as d:
        try:
            both = t.run(tie, model, reqs, d + "/b", d + "/made", fast, 64, 8, more=dict(base, TIE_SLOTS="3", TIE_FILL=fill), quiet=True, noise=False, whose="-----", drafts=guessed)
            clean = t.run(tie, model, reqs, d + "/c", d + "/made", fast, 64, 8, more=dict(base, TIE_SLOTS="3"), quiet=True, noise=False, whose="-----", drafts=fresh)
        except SystemExit as x:
            return False, str(x)
    most = CTAS if fast else CTAS * 4
    bad = [k for k in sorted(both) if not t.same(both[k][:most], clean[k][:most])]
    told = [k for k in sorted(guessed) if k not in fresh or not t.same(guessed[k], fresh[k])]
    if bad or told or not guessed:
        return False, "several with drafts: different at (request, ids read) %s, the layer at (request, tokens) %s of %d" % (bad, told, len(guessed))
    return True, "%d requests in 3 places, %d answers and %d guesses: the same bytes (%.0f s)" % (len(reqs), len(both), len(guessed), time.time() - t0)


def main():
    a, o = sys.argv[1:], {"--only": "", "--modes": "exact,fast", "--jobs": at_once(3), "--code": "", "--planted": "", "--with": ""}
    flags = {x for x in a if x in ("--sites", "--several", "--one", "--drafts")}
    a = [x for x in a if x not in flags]
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    tie, folder = map(os.path.abspath, a)
    o["--code"] = o["--code"] and os.path.abspath(o["--code"])
    names = [n for n in e.FAMILY + e.DENSE + e.LARGE if o["--only"] in n and "--drafts" not in flags]
    e.make(folder, names)
    if "--sites" in flags:
        seen = {}
        for n in names:
            for m in o["--modes"].split(","):
                got, why = sites(tie, "%s/%s.gguf" % (folder, n), dict(os.environ, TIE_MAX_SEQ="64", TIE_EXACT="t" if m == "exact" else "0", TIE_FAST="t", TIE_CACHED="1"))
                for _, name, size, fl, _ in got or []:
                    seen.setdefault((name, fl), []).append((n, m, size))
        for (name, fl), x in sorted(seen.items()):
            print("%-32s flags %-3d %3d runs, %d .. %d bytes, first %s %s; %s" % (name, fl, len(x), min(y[2] for y in x), max(y[2] for y in x), x[0][0], x[0][1], kinds().get(name, ["NOT LISTED"])[0]))
        return 0
    todo = [(one, n, m) for n in names for m in o["--modes"].split(",") if "--several" not in flags]
    todo += [(several, n, m) for n in names for m in o["--modes"].split(",") if not flags & {"--one", "--drafts"} and (e.SEVERAL.match(n) or o["--with"] and o["--with"] in n)]
    if "--several" not in flags:
        os.makedirs(folder, exist_ok=True)
        todo += [(drafts, n, m) for n in DRAFTS if o["--only"] in n for m in o["--modes"].split(",")]
        todo += [(several_drafts, n, m) for n in DRAFTS if o["--only"] in n and "q3" in n and not o["--code"] for m in o["--modes"].split(",")]     # (Qwen4 and Blackwell: one request)
    count, t0 = {True: 0, False: 0, None: 0}, time.time()
    with ThreadPoolExecutor(o["--jobs"]) as pool:
        jobs = {pool.submit(f, tie, folder, n, m, o): (n, m) for f, n, m in todo}
        for j in as_completed(jobs):
            (n, m), (ok, line) = jobs[j], j.result()
            count[ok] += 1
            print("%-4s %s, %s mode: %s" % ({True: "ok", False: "FAIL", None: "not"}[ok], n, m, line), flush=True)
    print("test_left: %d cases in %.0f s: %d as they should be, %d refused by the engine, %d wrong" % (len(todo), time.time() - t0, count[True], count[None], count[False]))
    if o["--planted"]:
        print("test_left: %s written over: %s" % (o["--planted"], "found" if count[False] else "NOT FOUND"))
        return int(not count[False])
    return int(count[False] > 0 or not count[True])


if __name__ == "__main__":
    sys.exit(main())
