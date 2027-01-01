#!/usr/bin/env python3
"""Guess-ahead on real models: the same requests with and without it (docs/USAGE.md "Guess-ahead").

Each kind of text (texts.py) is asked of an engine in worker mode, 1, 2 or 4 requests at a time, for every
--args set in turn, round after round, so that a busy machine is busy for all of them.  The tokens have to be the same
in every set; the medians of the times are printed, and --out writes all of it, token ids included, as JSON.

  bench.py --engine build/asm-llm --model FILE [--args "--guess 0" --args "--guess auto"] [--at 1,2,4] [--rounds 3]
           [--max 256] [--threads N] [--only json,edit] [--temp 0.8] [--out FILE]
"""
import argparse, json, os, shlex, statistics, struct, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texts import TEXTS, STARTS

GEN, READY, TOKEN, DONE, ERROR, PROMPT = 1, 0x81, 0x82, 0x83, 0x84, 0x89


class Engine:
    def __init__(self, a, args, slots):
        cmd = shlex.split(a.run) + [a.engine, "-m", a.model, "--worker", "-c", str(a.ctx), "-t", str(a.threads)] + shlex.split(args)
        if slots > 1:
            cmd += ["--slots", str(slots)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        t, _, p = self.read()
        if t != READY:
            raise SystemExit("no READY: %r" % p)

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            raise SystemExit("the engine has ended")
        n, _, t, slot = struct.unpack("<IBBH", h)
        return t, slot, self.p.stdout.read(n)

    def ask(self, texts, most, temp, starts=None):
        """one request a slot -> for each {prompt, ids, stop, read, write (seconds)}.  starts: the answers' first words, given"""
        out = [{"prompt": [], "ids": []} for _ in texts]
        for slot, text in enumerate(texts):
            b = text.encode()
            seg = struct.pack("<II", 3, len(b)) + b
            if starts and starts[slot]:
                seg += struct.pack("<II", 2, len(starts[slot])) + starts[slot].encode()
            p = struct.pack("<IIffQII", 1 | 4 | 64, most, temp, 0.95, 7 + slot, 1 + (len(seg) > 8 + len(b)), 0) + seg
            self.p.stdin.write(struct.pack("<IBBH", len(p), 1, GEN, slot) + p)
        self.p.stdin.flush()
        left = len(texts)
        while left:
            t, slot, p = self.read()
            r = out[slot]
            if t == PROMPT:
                r["prompt"] += struct.unpack("<%dI" % (len(p) // 4), p)
            elif t == TOKEN:
                r["ids"].append(struct.unpack_from("<I", p)[0])
                r.setdefault("first", time.monotonic())
                r["last"] = time.monotonic()
            elif t == DONE:
                r["stop"] = struct.unpack_from("<I", p)[0]
                r["read"], r["write"] = [x / 1e9 for x in struct.unpack_from("<QQ", p, 16)]
                left -= 1
            elif t == ERROR:
                raise SystemExit("ERROR %r" % p)
        return out

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--args", action="append")
    ap.add_argument("--at", default="1")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--only", default=",".join(TEXTS))
    ap.add_argument("--run", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    sets, kinds, res, bad = a.args or [""], a.only.split(","), {}, 0
    for n in map(int, a.at.split(",")):
        eng = [Engine(a, s, n) for s in sets]
        for rnd in range(a.rounds):
            for k in kinds:
                first = None
                for s, e in zip(sets, eng):
                    r = e.ask([TEXTS[k]] * n if n == 1 else [TEXTS[kinds[(kinds.index(k) + i) % len(kinds)]] for i in range(n)],
                              a.max, a.temp)
                    res.setdefault((n, k), {}).setdefault(s, []).append(r)
                    ids = [(x["ids"], x["stop"]) for x in r]
                    first = first or ids
                    if ids != first:
                        bad += 1
                        print("DIFFERENT TOKENS: %d at a time, %s, %r" % (n, k, s))
            print("(%d at a time: round %d of %d)" % (n, rnd + 1, a.rounds), file=sys.stderr, flush=True)
        for e in eng:
            e.close()
        table(res, sets, n, a.rounds)
    if a.out:
        json.dump([{"at": n, "text": k, "args": s, "rounds": r} for (n, k), by in res.items() for s, r in by.items()], open(a.out, "w"))
    return 1 if bad else 0


def table(res, sets, at, rounds):
    print("tokens/s of writing, %d at a time, all together, median of %d" % (at, rounds))
    print("%-10s" % "text" + "".join("%22s" % (s or "(plain)")[-22:] for s in sets))
    for (n, k), by in res.items():
        if n != at:
            continue
        v = []
        for s in sets:
            x = []
            for r in by[s]:
                span = r[0]["write"] if n == 1 else max(q["last"] for q in r) - min(q["first"] for q in r)
                x.append((sum(len(q["ids"]) for q in r) - n) / max(span, 1e-9))
            v.append(statistics.median(x))
        print("%-10s" % k + "".join("%14.2f (%.2fx)" % (x, x / v[0]) for x in v), flush=True)


if __name__ == "__main__":
    sys.exit(main())
