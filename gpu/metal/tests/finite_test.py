#!/usr/bin/env python3
"""finite_test.py --metal TIE_METAL --guard TIE_METAL_GUARD [CASE ...] -- a result that isn't finite ends its request, and nothing else, on a
Mac's GPU (docs/EXACT.md, "Results that are not finite").

A NaN or an infinity stands in one row of what the embedding wrote (gpu/metal/tests/guard.c, TIE_GUARD_ROW), in the prompt's last row
or in one whose logits nobody reads:
  once      the request ends with "not finite" and gives no token, greedy, sampled or scored, and where no token was asked for; the same request after it gets the bytes
            of an engine without a fault; the known prompt that the worker reads in between is sound, so it goes on
  never     the look itself (k_finite) isn't launched, which leaves the same 0 as rows that are all right: the request ends as above
  always    the known prompt isn't sound either: the worker ends with status 6 and a line; and with TIE_PROVE=1, as the server
            starts it then, with 78 before it is ready
And a model whose logits are all the same number (a head of zeros) gives no token.

A mixture's router chooses by comparing, and no comparison says anything of a NaN.  So in every mixture what a router is about to read
gets one, or an infinity (TIE_GUARD_ROUTER): in a prompt's row, read by each of the routers' kernels, and in a single token's.  The request ends as above, and
every expert that a router names is one of the file's: the guard build looks at each choice and ends with 99 where one isn't.

numpy; make test-metal-finite."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/exact", "aarch64/tests", "scripts")]
import models_test as mt  # noqa: E402
import worker_test as W  # noqa: E402

CASES = ("load-q4km", "gemma4-ple", "gpt-oss", "qwen35-256", "qwen4-256", "phi3-mix", "apart-gpu-nemotron")
# mixtures, by the router that their prompts take: up to 64 experts, up to 256, more or gate and up in one matrix, one with another way to choose
ROUTERS = ("qwen35-moe-256", "qwen3-moe-mix", "gemma4-moe-mix", "gpt-oss", "qwen4-256", "apart-gpu-nemotron-moe")
# its experts' shares are sigmoids: an infinity among their scores is a share of 0 or 1, and a number.  In what the router reads it ends the request here, too
SQUASHED = "apart-gpu-nemotron-moe"
UNSOUND, REFUSED, N = 6, 78, 40
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:300]), flush=True)


def requests(ids):
    return {"greedy": (W.T_GENERATE, W.generate_payload([W.seg_tokens(ids)], max_tokens=4)),
            "no token": (W.T_GENERATE, W.generate_payload([W.seg_tokens(ids)], max_tokens=0)),
            "sampled": (W.T_GENERATE, W.generate_payload([W.seg_tokens(ids)], max_tokens=4, temp=0.8, seed=5)),
            "scored": (W.T_SCORE, W.score_payload([W.seg_tokens(ids)], [([], [[W.seg_tokens([50, 51])], [W.seg_tokens([52])]])]))}


def worker(exe, path, more, mode, frames, plant=None, prove=False, nolook=None, router=None):
    """-> status, its last line, an answer for each request: [(type, payload)]"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
    env.update({"TIE_GUARD_ROW": plant} if plant else {}, **({"TIE_GUARD_ROUTER": router} if router else {}), **({"TIE_PROVE": "1"} if prove else {}), **({"TIE_GUARD_NOLOOK": nolook} if nolook else {}))
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([exe, "-m", path, "-c", "512", mode, "--worker"] + more, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env)

        def frame():
            h = p.stdout.read(8)
            if len(h) < 8:
                return None
            n, _, kind, _ = struct.unpack("<IBBH", h)
            return kind, p.stdout.read(n)
        answers, first = [], frame()
        for kind, body in frames if first else ():
            try:
                p.stdin.write(W.frame(kind, body))
                p.stdin.flush()
            except BrokenPipeError:
                break
            got = []
            while True:
                f = frame()
                if f is None:
                    break
                got.append(f if f[0] != W.T_DONE else (f[0], b""))      # (DONE has times)
                if f[0] in (W.T_DONE, W.T_ERROR):
                    break
            answers.append(got)
        try:
            p.stdin.close()
        except BrokenPipeError:                                         # (it has ended, and said why)
            pass
        status = p.wait()
        err.seek(0)
        return status, err.read().decode(errors="replace").strip().split("\n")[-1], answers


def not_finite(answer):
    return len(answer) == 1 and answer[0][0] == W.T_ERROR and b"not finite" in answer[0][1]


def routers(a, name, path, more, ids):
    """a mixture's routers read a row that isn't finite: a prompt of 40 tokens, of 5 and of 1"""
    for mode in ("--exact", "--fast"):
        for n, rows in ((N, (N - 1, 20)), (5, (2,)), (1, (0,))):
            req = (W.T_GENERATE, W.generate_payload([W.seg_tokens(ids[:n])], max_tokens=3))
            sound = worker(a.guard, path, more, mode, [req, req])
            check("%s %s %d tokens: an answer, and every expert is one of the file's" % (name, mode, n), sound[0] == 0 and len(sound[2]) == 2 and sound[2][0] == sound[2][1] and sound[2][0][-1][0] == W.T_DONE, sound)
            for row in rows:
                for bits in ("7fc00000", "7f800000", "ff800000"):
                    r = worker(a.guard, path, more, mode, [req, req], router="%d,%s,1" % (row, bits))
                    ends = len(r[2]) == 2 and (not_finite(r[2][0]) or (name, mode) == (SQUASHED, "--fast") and n > 1 and bits != "7fc00000" and r[2][0][-1][0] == W.T_DONE)
                    check("%s %s %d tokens: a router reads %s in row %d" % (name, mode, n, bits, row), r[0] == 0 and ends and r[2][1] == sound[2][0], r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--guard", required=True)
    ap.add_argument("--part", default="rows,routers")
    ap.add_argument("case", nargs="*")
    a = ap.parse_args()
    ids = [40 + (7 * i + 3 * i * i) % 800 for i in range(N)]
    with tempfile.TemporaryDirectory(prefix="metal-finite-") as tmp:
        for name in a.case or [x for x in dict.fromkeys(CASES + ROUTERS) if x in (CASES if "rows" in a.part else ()) or x in (ROUTERS if "routers" in a.part else ())]:
            path, blob, more = os.path.join(tmp, "m.gguf"), mt.CASES[name]["build"](), []
            if isinstance(blob, tuple):
                with open(path + ".ple", "wb") as f:
                    f.write(blob[1])
                blob, more = blob[0], ["--ple", path + ".ple"]
            with open(path, "wb") as f:
                f.write(blob)
            if name in ROUTERS and "routers" in a.part:
                routers(a, name, path, more, ids)
            for mode in ("--exact", "--fast") if name in CASES and "rows" in a.part else ():
                for what, req in requests(ids).items():
                    sound = worker(a.metal, path, more, mode, [req, req])
                    ok = sound[0] == 0 and len(sound[2]) == 2 and sound[2][0] == sound[2][1] and sound[2][0][-1][0] == W.T_DONE and (len(sound[2][0]) > 1 or what == "no token")
                    check("%s %s %s: an answer" % (name, mode, what), ok, sound)
                    for row, bits in ((N - 1, "7fc00000"), (N - 1, "7f800000"), (20, "7fc00000"), (20, "ff800000"))[:4 if what == "greedy" else 1]:
                        r = worker(a.guard, path, more, mode, [req, req], "%d,%s,1" % (row, bits))
                        check("%s %s %s: %s in row %d, once" % (name, mode, what, bits, row), r[0] == 0 and len(r[2]) == 2 and not_finite(r[2][0]) and r[2][1] == sound[2][0], r)
                    r = worker(a.guard, path, more, mode, [req, req], nolook="1")
                    check("%s %s %s: the look at the prompt's rows never ran" % (name, mode, what), r[0] == 0 and len(r[2]) == 2 and not_finite(r[2][0]) and r[2][1] == sound[2][0], r)
                r = worker(a.guard, path, more, mode, [req, req], "20,7fc00000,1000000")
                check("%s %s: always" % (name, mode), r[0] == UNSOUND and "known to be sound" in r[1] and not_finite(r[2][0]) and not (r[2][1:] and r[2][1]), r)
                r = worker(a.guard, path, more, mode, [req], "20,7fc00000,1000000", prove=True)
                check("%s %s: always, and started again" % (name, mode), r[0] == REFUSED and "after a new start" in r[1] and not r[2], r)
                r = worker(a.guard, path, more, mode, [req], prove=True)
                check("%s %s: started again, and sound" % (name, mode), r[0] == 0 and r[2] == [sound[2][0]], r)
        if "rows" not in a.part:
            print("finite_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
            return bad != 0
        head = mt.retyped(mt.CASES["load-q6k-head"]["build"](), output=mt.Q8)
        k, tens = mt.S.parse(head)
        with open(path, "wb") as f:
            f.write(mt.S.emit(k, [[n, d, t, bytes(len(b)) if n == "output.weight" else b] for n, d, t, b in tens]))
        for mode in ("--exact", "--fast"):
            for what, req in requests(ids).items():
                r = worker(a.metal, path, [], mode, [req])
                check("a head of zeros %s %s" % (mode, what), r[0] == UNSOUND and not_finite(r[2][0]), r)
    print("finite_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
