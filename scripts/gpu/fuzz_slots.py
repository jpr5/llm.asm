#!/usr/bin/env python3
"""fuzz_slots.py TIEOPS FOLDER [options] -- requests that come, write and end at random in one pass of the model
(gpu/bm/runtime/ops/slots.inc), for every family that has such passes: in exact mode each one's logits, after its prompt and
after every token, are the bytes that it has alone.  No GPU: test_slots.py's way, on the SASS emulator.

FOLDER gets the small models (tests/exact/gpu/gen_fam_gguf.py, aarch64/tests/gen_gguf.py) when they aren't there.  A case is
a model and a number, and always the same one: who comes when, prompts and answers of all lengths, more requests than places (a new
one then takes what another left there, and goes on from it where it has the same owner and begins alike: as many tokens as
prefix.inc's rules say, none of another owner's), pieces of a prompt from 1 token on, chunks of any size, experts by lists or not, launches side by side or not and in
either order, the rows under test or those that a card has run.  What a request has alone is made in a process of its own, with none of these,
and kept for the next cases: a model's requests are always some of the same few dozen, broken off anywhere.

  --seconds S         go on for so long (default 600)
  --first N           the first case's number (default 1)
  --jobs N            so many at a time (default 1), a GB or two each: give all of them a limit from outside
  --only TEXT         models whose name has it
  --case MODEL:N      this one, and what is in it
  --fast              fast mode, which promises no bytes: a logit, of the first 64, may be further from the request's alone than BOUND (0.05)
                      of what they span only where alone is as far from exact mode's (a third at least); each case is said.  (What is wrong: request,
                      ids read, together from alone, alone from exact mode, together from exact mode.)  Prompts of 33 tokens and more, as a piece has at least so many there
  --set NAME=VALUE    this in the environment of every pass, whatever the case has (TIE_LISTS=64)
  --planted           TIEOPS has a mistake in it (-DSL_PLANT, -DSL_PLANT_PAIR, -DPFX_PLANT=7): good is that one is found

What fails is tried again with fewer requests, and then said with the command that does it again.  After 20 of them it ends."""
import collections
import multiprocessing
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

import test_slots as t

TOP = t.TOP
# by family, each file with other forms of matrices: what a pass has to do differently goes by them
MODELS = {"qwen3": ["synth-g2-q4k", "synth-g3-q6k", "synth-g4-mix", "synth-g4-turns", "synth-u3-q6k"],
          "qwen3moe": ["synth-q3moe-g4", "synth-q3moe-f4"],
          "qwen35": ["synth-q35-g4", "synth-q35-27b", "synth-q35-ud"],
          "qwen35moe": ["synth-q35moe-g4", "synth-q35moe-f4", "synth-q35moe-f6", "synth-q36moe-f4"],
          "gpt-oss": ["synth-gptoss", "synth-gptoss-e", "synth-gptoss-q8"],
          "gemma4": ["synth-gm-g16", "synth-gm-g8", "synth-gm-g8q", "synth-gm-a4b", "synth-gm-a4q"],
          "llama": ["synth-ll-g4", "synth-ll-g4u", "synth-ll-h64"]}
LARGE = ["synth-q3moe-f4", "synth-q35moe-f4", "synth-q35moe-f6", "synth-q36moe-f4"]     # (fast mode's shapes: only when --only or --case names one)
FASTONLY = ["synth-q35-ud"]                             # (exact mode has no rows for its types of matrices: docs/GPU-OPS.md)
EXACTONLY = {"synth-q3moe-g4": "synth-q3moe-f4", "synth-q35moe-g4": "synth-q35moe-f4"}     # (fast mode has no rows for its widths: the one that it runs in its place)
Case = collections.namedtuple("Case", "reqs piece turned more")     # reqs: (start, which of the model's requests, tokens it writes, whose: a letter, or - nobody's)
LENGTHS = [1, 1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16, 17, 20, 31, 32, 33, 40, 50, 63, 64, 65, 80, 130]
ALIKE = [0, 0, 1, 9, 20, 33, 60, 1000]                    # so many tokens at the start are the same for all (1000: the answer too, as a chat's next message has it)
ANSWER, CTX, SET = 8, 256, 1000
KEPT = [0, 0]                                           # prompts that went on from what another left, and tokens of them
WORK, FAST, ALWAYS = None, 0, {}


def make(folder, asked):
    """the models that aren't there: all but the large ones, or those whose name has what was asked for"""
    os.makedirs(folder, exist_ok=True)
    for fam, names in MODELS.items():
        for n in names:
            if os.path.exists("%s/%s.gguf" % (folder, n)) or n in LARGE and not asked and not (FAST and n in EXACTONLY.values()) or asked not in n:
                continue
            if fam == "qwen3":
                with tempfile.TemporaryDirectory(dir=folder) as d:
                    subprocess.run([sys.executable, TOP + "/aarch64/tests/gen_gguf.py", "--out", d], check=True, stdout=subprocess.DEVNULL)
                    for m in names:                     # (it writes all of them at once)
                        os.rename("%s/%s.gguf" % (d, m), "%s/%s.gguf" % (folder, m))
            else:
                subprocess.run([sys.executable, TOP + "/tests/exact/gpu/gen_fam_gguf.py", "--out", folder, "--only", n + ".gguf"], check=True,
                               stdout=subprocess.DEVNULL)


def request(model, number, which):
    """a prompt's length and all the ids: one for each of LENGTHS, others for every SET cases; many begin alike (ALIKE)"""
    r = random.Random("%s %d %d" % (os.path.basename(model), number // SET, which))
    vocab = min(150000, t.vocab_of(model))
    ids = [r.randrange(300, vocab) for _ in range(LENGTHS[which] + ANSWER)]
    same, n = random.Random("%s %d" % (os.path.basename(model), number // SET)), min(r.choice(ALIKE), len(ids))
    ids[:n] = [same.randrange(300, vocab) for _ in range(n)]
    return LENGTHS[which], ids


def case_of(model, number):
    """a case: always the same one for a model and a number"""
    r = random.Random("%s case %d" % (os.path.basename(model), number))
    few = r.random() < 0.75
    n = r.randint(2, 6) if few else r.randint(7, 16)
    lengths = r.choice([[1, 2, 3, 5, 8, 13], [1, 7, 8, 9, 15, 16, 17], [1, 4, 31, 32, 33, 40], [2, 20, 50, 63, 64, 65, 80], [1, 3, 64, 130]] if few else [[1, 2, 3, 5, 8]])
    answers = r.choice([[0, 1, 2, 3], [1, 3, 5], [4, 6, 8]] if few else [[0, 1, 2, 4]])
    gaps = r.choice([[0], [0, 0, 1], [0, 1, 2, 5], [1, 2, 3]])
    if FAST:
        n, lengths = min(n, 8), r.choice([[1, 8, 40, 64], [33, 50, 80], [2, 17, 65, 130]])
    whose = r.choice(["a", "a", "aab", "aab-", "ab-", "-"])
    among, reqs, start = [i for i, x in enumerate(LENGTHS) if x in lengths], [], 0
    for _ in range(n):                                  # (one twice: two requests that say the same)
        reqs.append((start, r.choice(among), r.choice(answers), r.choice(whose)))
        start += r.choice(gaps)
    if r.random() < 0.5:                                # (one that writes all the time, so that the others' prompts are read beside it)
        reqs[0] = (0, r.choice(among), ANSWER, r.choice(whose))
        reqs[1:] = [(s + 1, *x) for s, *x in reqs[1:]]
    more = {"TIE_EXACT": r.choice("1ttt")}
    if n > 2 and r.random() < (0.6 if whose == "-" else 0.9):
        more["TIE_SLOTS"] = str(r.randint(2, n - 1 if whose == "-" else max(2, n // 2)))
    if whose != "-":
        more["TIE_STEP"] = str(r.choice([1, 1, 2, 4, 8, 16]))
    if r.random() < 0.5:
        more["TIE_LISTS"] = str(r.choice([1, 2, 3, 8, 64]))
    if r.random() < 0.3:
        more["TIE_LANES"] = r.choice("01")
    piece, turned = r.choice([0, 33, 34, 40, 64]) if FAST else r.choice([0, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 33, 64, 64]), r.random() < 0.4
    if r.random() < 0.4:                                # (a sliding window's cache has room for so many rows and the window)
        more["TIE_CHUNK"] = r.choice(["40", "64"] if FAST else ["1", "4", "8", "16", "40"])
    return Case(reqs, piece, turned, more)


def said(c):
    return "%s@%d%s %s" % (",".join("%s.%d:%d:%d" % (o, s, LENGTHS[w], g) for s, w, g, o in c.reqs), c.piece, " last first" if c.turned else "",
                           " ".join("%s=%s" % x for x in sorted(c.more.items())))


def rows_for(tie, model, asked, fast):
    """TIE_EXACT for a model: t where it doesn't start with the rows that a card has run, or not for two requests"""
    if fast:
        return "0"
    f = "%s/exact-%s" % (WORK, os.path.basename(model))
    if not os.path.exists(f):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            pathlib.Path(d + "/ids").write_text("300")
            r = subprocess.run([tie, model, "slots"] + ["0", "1", "ids"] * 2, cwd=d, env=dict(os.environ, TIE_EXACT="1", TIE_MAX_SEQ=str(CTX)), capture_output=True)
        pathlib.Path("%s.%d" % (f, os.getpid())).write_text("t" if r.returncode else "1")
        os.replace("%s.%d" % (f, os.getpid()), f)
    return "t" if open(f).read() == "t" else asked


def made_at(model, d):
    """where the emulator keeps what a model's matrices become at load: this process's file, begun with what another one had"""
    mine, every = "%s/made-%s" % (d, os.path.basename(model)), "%s/made-%s" % (WORK, os.path.basename(model))
    if not os.path.exists(mine) and os.path.exists(every):
        shutil.copyfile(every, mine)
    elif os.path.exists(mine) and not os.path.exists(every):
        shutil.copyfile(mine, "%s.%d" % (every, os.getpid()))
        os.replace("%s.%d" % (every, os.getpid()), every)
    return mine


def kept_wrong(model, c, reqs, kept):
    """what each prompt went on from against prefix.inc's rules: -> what is wrong, or None.  kept: [(request, place, tokens)] in the order they came"""
    name, there = os.path.basename(model), {}
    came = {i for i, _, _ in kept}
    if came != {i for i, x in enumerate(c.reqs) if x[3] != "-"}:
        return "KEPT lines for %s" % sorted(came)
    step = int(c.more.get("TIE_STEP", 128))
    if any(x[3] == "-" for x in c.reqs):                # (who had a place in between is not said: no more than the most that anyone of the same owner left)
        for i, _, k in kept:
            most = max([alike(reqs[i], reqs[j]) for j, x in enumerate(c.reqs) if j != i and x[3] == c.reqs[i][3]], default=0)
            if k > most:
                return "request %d goes on from %d tokens, and at most %d are the same" % (i, k, most)
    else:
        for i, place, k in kept:
            was = there.get(place)
            most = alike(reqs[i], reqs[was]) if was is not None and c.reqs[was][3] == c.reqs[i][3] else 0
            rule = most // step * step
            runs = "-q35" in name or "-q36" in name     # (a running state: from a copy of it at one of the steps, where there is one)
            if k > most or (k % step or k > rule if runs else k not in ((0, rule) if "-gm-" in name else (rule,))):
                return "request %d goes on from %d tokens in place %d, not %d" % (i, k, place, rule)
            there[place] = i
    KEPT[0] += sum(k > 0 for _, _, k in kept)
    KEPT[1] += sum(k for _, _, k in kept)


def alike(new, old):
    """so many tokens of a prompt that another one's prompt began with, all but its last"""
    (p, ids), (q, was) = new, old
    return next((i for i in range(min(p - 1, q)) if ids[i] != was[i]), min(p - 1, q))


def alone(tie, model, number, which, d, made, fast):
    """a request's logits after its prompt and after each token, alone: [1 + ANSWER, ..]"""
    f = "%s/alone-%s%s-%d-%d.npy" % (WORK, "fast-" * bool(fast), os.path.basename(model), number // SET, which)
    if not os.path.exists(f):
        p, ids = request(model, number, which)
        z = t.run(tie, model, [(0, p, ids)], tempfile.mkdtemp(dir=d) + "/x", made, False, CTX, more={"TIE_EXACT": rows_for(tie, model, "1", fast)}, noise=not FAST)
        np.save("%s.%d.npy" % (f, os.getpid()), np.stack([z[0, p + k] for k in range(ANSWER + 1)]))
        os.replace("%s.%d.npy" % (f, os.getpid()), f)
    return np.load(f)


def check(tie, model, number, c, d):
    """-> where a request's logits aren't what it has alone, [(request, ids read)], or why the case ended; in fast mode a line, when
    nothing is wrong"""
    made = made_at(model, d)
    w = tempfile.mkdtemp(dir=d)
    try:
        want = [alone(tie, model, number, which, w, made, FAST) for _, which, *_ in c.reqs]
        made_at(model, d)
        reqs, kept = [request(model, number, which) for _, which, *_ in c.reqs], []
        both = t.run(tie, model, [(s, p, ids[:p + g]) for (s, _, g, _), (p, ids) in zip(c.reqs, reqs)], w + "/both", made, False, CTX, c.piece, c.turned,
                     dict(c.more, TIE_EXACT=rows_for(tie, model, c.more["TIE_EXACT"], FAST), **ALWAYS), True, not FAST, "".join(x[3] for x in c.reqs), kept)
        if not FAST:
            return [(i, k) for i, k in sorted(both) if not t.same(both[i, k], want[i][k - reqs[i][0]])] or kept_wrong(model, c, reqs, kept)
        wrong = kept_wrong(model, c, reqs, kept)
        if wrong:
            return wrong
        only = os.path.basename(model)[:-5] in FASTONLY         # (nothing of exact mode's to hold it against)
        true, far = want if only else [alone(tie, model, number, which, w, made, 0) for _, which, *_ in c.reqs], []
        for i, k in sorted(both):
            e, a = (x[i][k - reqs[i][0]][:64] for x in (true, want))
            far.append((i, k, *(round(float(np.abs(x - y).max() / np.ptp(e)), 4) for x, y in ((both[i, k][:64], a), (a, e), (both[i, k][:64], e)))))
        return [x for x in far if not x[2] <= FAST and (only or not x[4] <= 3 * x[3])] or "ok: at most %.4f of the span from alone; from exact mode alone %.4f, together %.4f" % tuple(
            max(x[j] for x in far) for j in (2, 3, 4))
    except SystemExit as e:
        return "it ended: " + str(e)
    finally:
        shutil.rmtree(w, ignore_errors=True)


def smaller(tie, model, number, c, d):
    """the same mistake with fewer requests, and shorter answers, as far as ten minutes get"""
    until, i = time.time() + 600, 0
    while i < len(c.reqs) and len(c.reqs) > 1 and time.time() < until:
        less = c._replace(reqs=c.reqs[:i] + c.reqs[i + 1:])
        if check(tie, model, number, less, d):
            c = less
        else:
            i += 1
    for i, (s, which, g, o) in enumerate(c.reqs):
        while g and time.time() < until:
            g //= 2
            less = c._replace(reqs=c.reqs[:i] + [(s, which, g, o)] + c.reqs[i + 1:])
            if not check(tie, model, number, less, d):
                break
            c = less
    return c


def one(job):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    tie, model, number, shrink = job
    d = "%s/w%d" % (WORK, os.getpid())
    os.makedirs(d, exist_ok=True)
    c, t0, least = case_of(model, number), time.time(), None
    KEPT[:] = 0, 0
    bad = check(tie, model, number, c, d)
    went = tuple(KEPT)
    if bad and shrink and not FAST:
        least = smaller(tie, model, number, c, d)
        least = said(least), check(tie, model, number, least, d)
    return model, number, said(c), bad, least, time.time() - t0, went


def main():
    a, o = sys.argv[1:], {"--seconds": 600, "--first": 1, "--jobs": 1, "--only": "", "--case": "", "--set": ""}
    global WORK, FAST, ALWAYS
    FAST, ALWAYS = 0, {}
    if "--fast" in a:
        a.remove("--fast")
        FAST, os.environ["TIE_FAST"] = float(os.environ.get("BOUND", "0.05")), os.environ.get("TIE_FAST", "t")
    planted = "--planted" in a
    if planted:
        a.remove("--planted")
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    ALWAYS = dict(x.split("=") for x in o["--set"].split(",") if x)
    tie, folder = map(os.path.abspath, a)
    make(folder, o["--only"] or o["--case"].partition(":")[0])
    models = ["%s/%s.gguf" % (folder, n) for i in range(max(map(len, MODELS.values()))) for names in MODELS.values() for n in names[i:i + 1]
              if o["--only"] in n and (o["--only"] or n not in LARGE or FAST and n in EXACTONLY.values()) and n not in (EXACTONLY if FAST else FASTONLY)]     # (a family after the other)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # (its folder goes then, too)
    with tempfile.TemporaryDirectory() as WORK:
        if o["--case"]:
            name, _, number = o["--case"].partition(":")
            todo, end = iter([(tie, "%s/%s.gguf" % (folder, name), int(number), True)]), float("inf")
        else:
            end = time.time() + o["--seconds"]
            todo = ((tie, m, n, not planted) for n in range(o["--first"], 1 << 30) for m in models if time.time() < end)
        count, wrong, t0, starts, tokens = collections.Counter(), [], time.time(), 0, 0
        with multiprocessing.Pool(o["--jobs"]) as pool:
            running = collections.deque()
            more = True
            while more or running:
                while more and len(running) < o["--jobs"]:
                    if time.time() >= end or planted and wrong or len(wrong) >= 20:
                        more = False
                        break
                    j = next(todo, None)
                    if j is None:
                        more = False
                        break
                    running.append(pool.apply_async(one, (j,)))
                r = next((x for x in running if x.ready()), None)
                if r is None:
                    time.sleep(0.05)
                    continue
                running.remove(r)
                model, number, text, bad, least, took, went = r.get()
                starts, tokens = starts + went[0], tokens + went[1]
                name = os.path.basename(model)[:-5]
                count[name] += 1
                if str(bad).startswith("ok: "):         # (fast mode)
                    print("%s:%d  %s\n    %s  (%.0f s)" % (name, number, text, bad[4:], took), flush=True)
                    continue
                if bad or o["--case"]:
                    print("%s:%d  %s\n    %s  (%.0f s)" % (name, number, text, "DIFFERENT from alone at (request, ids read) %s" % bad if isinstance(bad, list) and bad
                                                       else bad or "the bytes each has alone", took), flush=True)
                if least:
                    print("    with fewer: %s\n    %s" % least, flush=True)
                if bad:
                    wrong.append("%s:%d" % (name, number))
        print("%d prompts went on from what one before them had left, %d tokens" % (starts, tokens))
        print("%d cases in %.0f s: %s" % (sum(count.values()), time.time() - t0, ", ".join("%s %d" % x for x in sorted(count.items()))))
    if planted:
        print("fuzz_slots: the mistake was " + ("found, by %s" % wrong[0] if wrong else "NOT FOUND"))
        return int(not wrong)
    print("fuzz_slots: " + ("FAILED: fuzz_slots.py TIEOPS FOLDER --case " + ", ".join(wrong) if wrong else "ok"))
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
