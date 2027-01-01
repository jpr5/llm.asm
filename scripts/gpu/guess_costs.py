#!/usr/bin/env python3
"""What a pass takes by its rows on a card: the constants of guess-ahead (gpu/bm/runtime/ops/guess_costs.inc).

  guess_costs.py measure tie-gpu MODEL OUT.jsonl    on the card, nothing else running: always N guesses (--guess N) in a short text and in
                                                    a long one, in both modes
  guess_costs.py fit OUT.jsonl                      the costs, as guess_costs.inc has them: {ns, ns for each token of the text} for 1, 2, 4,
                                                    8 and 16 rows, exact mode and fast mode
  guess_costs.py patch OUT.jsonl exact|fast tie-gpu NEW    a copy of the program that has them for a model and a card without a row, to try them
"""
import json, os, pathlib, re, statistics, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../tests/guess"))
KNOTS, N = (1, 2, 4, 8, 16), 200


def measure(gpu, model, out):
    import bench
    from texts import TEXTS
    log = open(out, "a")
    for mode in ("--exact", "--fast"):
        for n in ("off", "1", "3", "7", "15", "off", "15", "7", "3", "1"):
            for k in ("edit", "summary"):
                err = open(out + ".err", "w+")
                e = bench.Engine.__new__(bench.Engine)
                e.p = subprocess.Popen([gpu, "-m", model, "--worker", "-c", "12288", "-t", "4", "--slots", "4", mode, "--guess", n], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
                if e.read()[0] != bench.READY:
                    raise SystemExit("not ready: see %s.err" % out)
                r = e.ask([TEXTS[k]], N, 0.0)[0]
                e.close()
                m = re.search(r"guess-ahead: (\d+) of (\d+) guesses right, in (\d+) passes", open(out + ".err").read())
                right, made, passes = map(int, m.groups()) if m else (0, 0, 0)
                t = len(r["ids"]) - 1
                d = dict(mode=mode, n=n, text=k, prompt=len(r["prompt"]), tokens=t, right=right, made=made, guessing=passes, plain=t - right - passes, ns=r["write"] * 1e9)
                log.write(json.dumps(d) + "\n"); log.flush(); print(d, flush=True)


def fit(name, mode):
    """-> [(ns, ns a token)] for KNOTS"""
    at = {}
    for k in ("edit", "summary"):
        rows = [r for r in map(json.loads, open(name)) if r["mode"] == mode and r["text"] == k]
        plain = statistics.median(r["ns"] / r["tokens"] for r in rows if r["n"] == "off")
        pts = [(1.0, plain)]
        for n in ("1", "3", "7", "15"):
            v = [(1 + r["made"] / r["guessing"], (r["ns"] - r["plain"] * plain) / r["guessing"]) for r in rows if r["n"] == n]
            pts.append(tuple(statistics.mean(x) for x in zip(*v)))

        def cost(x):
            lo, hi = next(((p, q) for p, q in zip(pts, pts[1:]) if x <= q[0]), pts[-2:])
            return lo[1] + (hi[1] - lo[1]) * (x - lo[0]) / (hi[0] - lo[0])
        at[k] = (statistics.mean(r["prompt"] + r["tokens"] / 2 for r in rows), [cost(x) for x in KNOTS])
    (n0, a), (n1, b) = at["edit"], at["summary"]
    out = []
    for x, y in zip(a, b):
        slope = max((y - x) / (n1 - n0), 0)
        out.append((round(x - slope * n0), round(slope)))
    return out


def main():
    if sys.argv[1:2] == ["measure"]:
        measure(*sys.argv[2:5])
    elif sys.argv[1:2] == ["fit"]:
        for mode in ("--exact", "--fast"):
            c = fit(sys.argv[2], mode)
            print("    dd 0,  " + ",  ".join("%d,%d" % x for x in c) + "    ; " + mode[2:] + ": " + ", ".join("%d rows %.2f/%.2f" % (r, (a + 300 * b) / (c[0][0] + 300 * c[0][1]), (a + 3000 * b) / (c[0][0] + 3000 * c[0][1])) for r, (a, b) in zip(KNOTS, c)))
    elif sys.argv[1:2] == ["patch"]:
        name, mode, gpu, new = sys.argv[2:6]
        inc = open(os.path.join(HERE, "../../gpu/bm/runtime/ops/guess_costs.inc")).read()
        old = [int(x) for x in re.findall(r"\d+", re.search(r"SG_ANY 0\n\s*dd ([^;\n]*)", inc)[1])]
        b, was = open(gpu, "rb").read(), struct.pack("<10I", *old)
        if len(old) != 10 or b.count(was) != 1:
            raise SystemExit("the program has these costs %d times" % b.count(was))
        pathlib.Path(new).write_bytes(b.replace(was, struct.pack("<10I", *sum(fit(name, "--" + mode), ()))))
        os.chmod(new, 0o755)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
