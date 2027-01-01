#!/usr/bin/env python3
"""draft_back.py ENGINE MODEL [exact | fast] -- a DRAFT that goes back (a guess-ahead's draft, SPEC frames), on a CPU engine

  back     to every position that a step of the same draft has read: what it guesses there is what a new PROMPT of the same text gets, or it is
           refused (an engine whose state can't go back to there)
  refused  for its length, or because it can't go back: the conversation is what it was, a GENERATE behind it answers as without it

In fast mode a text read in other pieces may have other scores, so there only the second one holds.  Python's standard library only."""
import os
import random
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gpu", "vfio"))
import frames_fuzz as f  # noqa: E402

DRAFT, PROMPT = f.S_DRAFT, f.F_RESET | f.S_PROMPT | f.S_DRAFT
CTX = 512


def main():
    prog, model, mode = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), (sys.argv[3:] or ["exact"])[0]
    r, count, wrong = random.Random(4), {}, []
    toks = lambda n: [r.randrange(300, 1200) for _ in range(n)]
    with tempfile.TemporaryDirectory() as d:
        w = f.Worker({"--slots": 1, "--places": "", "--guard": "", "--ctx": CTX, "--mode": mode, "--more": [], "--behind": 0, "work": d}, prog, model, 1)

        def step(flags, n, ids, keep=0):
            """the tokens that it guesses, or an ERROR's number"""
            t, p = f.ask(w, f.SPEC, f.spec(flags, n, [(1, ids)], keep=keep).bytes())[-1]
            return struct.unpack_from("<I", p)[0] if t == f.ERROR else list(struct.unpack_from("<%dI" % ((len(p) - 24) // 4), p, 24))

        def generate(ids):
            got = f.ask(w, f.GEN, f.generate(0, 8, [(1, ids)]).bytes())
            return [p for t, p in got if t == f.TOKEN] if got[-1][0] == f.DONE else got[-1]

        for mid in (1, 2, 4, 8, 12) if mode == "exact" else ():
            for _ in range(6):
                a, x, t = toks(40), toks(mid), toks(1)
                g = step(PROMPT, 16, a)
                if len(g) < 6:                  # (it ended its text early)
                    continue
                for k in range(mid + 1):        # 42 + k: the prompt, two guesses, and k tokens of the step before
                    step(PROMPT, 16, a)
                    if isinstance(step(DRAFT, 1, x, 42), int):
                        what = "refused"        # (it can't go back at all)
                    else:
                        got = step(DRAFT, 8, t, 42 + k)
                        what = "refused" if isinstance(got, int) else "right" if got == step(PROMPT, 8, a + g[:2] + x[:k] + t) else "WRONG"
                    count[what] = count.get(what, 0) + 1
                    if what == "WRONG":
                        wrong.append("back to token %d of the %d that the step before read: not what a new prompt of the same text gets" % (k, mid))
        for _ in range(8):
            a, t = toks(40), toks(1)
            step(PROMPT, 16, a)
            as_it_is = generate(t)
            for name, ids, keep in (("for its length", toks(CTX - 7), 42), ("since it can't go back to there", toks(3), 5)):
                step(PROMPT, 16, a)
                said = step(DRAFT, 1, ids, keep)
                if not isinstance(said, int):
                    if name == "for its length":
                        wrong.append("a DRAFT that is longer than the context is taken")
                    continue
                count["refused, then a GENERATE"] = count.get("refused, then a GENERATE", 0) + 1
                if generate(t) != as_it_is:
                    wrong.append("a DRAFT refused %s (ERROR %d) changes what a GENERATE behind it answers" % (name, said))
        w.p.stdin.close()
        w.end()
    for what in sorted(set(wrong)):
        print("FAIL %s: %d times" % (what, wrong.count(what)))
    if mode == "exact" and not count.get("right") and not count.get("refused") or not count.get("refused, then a GENERATE"):
        wrong.append("nothing was looked at")
        print("FAIL nothing was looked at")
    print("draft_back: %s, %s: %s %s" % (os.path.basename(model), mode, "FAILED" if wrong else "ok", dict(sorted(count.items()))))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
