#!/usr/bin/env python3
"""hostile_test.py --metal TIE_METAL [--gpu] MODEL.gguf -- tie-metal with a model file
that somebody made for it, and with prompt ids that the model doesn't have.

  keys     a key twice, and a list of tokens that isn't as long as the embedding: refused
  tokens   a token with a very long text: all of it in its TOKEN frame, the next answer as ever
  ids      --ids past the vocabulary or the context, -n past what is left of it: refused before anything runs

TIE_METAL of scripts/metal/build.sh null needs no GPU and says which token comes next
(gpu/metal/tests/null.s); --gpu: the real one, without the part that needs to know that.
MODEL: scripts/metal/test_receipt.sh's synth-qwen3.gguf. python3 alone."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "aarch64", "tests")]
import fuzz_gguf as fuzz  # noqa: E402
import worker_test as W  # noqa: E402

TOKENS, TYPES = "tokenizer.ggml.tokens", "tokenizer.ggml.token_type"
REFUSED = 78                                    # (a start again would end the same way)
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:300]), flush=True)


def worker(metal, model, *frames):
    """tie-metal's status, its frames (type, payload), its messages; each request after the answer to the one before"""
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([metal, "-m", model, "-c", "256", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        out, left = [], list(frames)
        while True:
            h = p.stdout.read(8)
            if len(h) < 8:
                break
            n, version, t, zero = struct.unpack("<IBBH", h)
            if version != 1 or zero or n > 1 << 24:
                out.append(("broken", h))
                p.kill()
                break
            out.append((t, p.stdout.read(n)))
            if t in (W.T_READY, W.T_DONE, W.T_ERROR):
                try:
                    if left:
                        p.stdin.write(left.pop(0))
                        p.stdin.flush()
                    else:
                        p.stdin.close()
                except OSError:
                    pass
        rc = p.wait(120)
        err.seek(0)
        return rc, out, err.read()


def longer(value, entry, n):
    """an array with n more entries"""
    return (value[:8] + struct.pack("<Q", struct.unpack_from("<Q", value, 8)[0] + n) + value[16:] + entry * n).hex()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("model")
    a = ap.parse_args()
    g = fuzz.Gguf(a.model)
    kv, vocab = dict(map(tuple, g.kv)), len(g.tokens)
    more = [[TOKENS, longer(kv[TOKENS], struct.pack("<Q", 1) + b"!", 5000)], [TYPES, longer(kv[TYPES], struct.pack("<i", 1), 5000)]]
    with tempfile.TemporaryDirectory(prefix="metal-hostile-") as td:
        file = os.path.join(td, "m.gguf")

        def refused(what, ops):
            fuzz.apply(g, ops, file)
            past = W.score_payload([W.seg_tokens([5])], [([], [[W.seg_tokens([vocab + 4000])]])])
            rc, out, err = worker(a.metal, file, W.frame(W.T_SCORE, past))
            check("refused: " + what, rc == REFUSED and out == [], (rc, out and [(t, len(p)) for t, p in out], err[-200:]))
        refused("a longer list of tokens behind the first", [["more"] + x for x in more])
        refused("a longer list of tokens before it", [["first"] + x for x in more])
        refused("the same list twice", [["dup", TOKENS]])
        refused("another key twice", [["dup", "general.name"]])
        refused("more tokens than the embedding has rows", [["raw"] + x for x in more])
        refused("fewer tokens than it has rows", [["short", TOKENS, vocab - 1], ["short", TYPES, vocab - 1]])

        if not a.gpu:
            first = 31 * 5 % 1000                                               # what null.s answers to the prompt 5
            for n in (65535, 65536, 65537, 300000, 1000000):
                fuzz.apply(g, [["tok", first, b"a".hex(), n], ["elem", TYPES, first, 1]], file)
                ask = W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens([5])], max_tokens=2))     # (null.s looks between the two)
                then = W.frame(W.T_SCORE, W.score_payload([W.seg_tokens([5])], [([], [[W.seg_tokens([6, 7])]])]))
                rc, out, err = worker(a.metal, file, ask, then, ask)
                token = (W.T_TOKEN, struct.pack("<II", first, n) + b"a" * n)
                kinds = [W.T_READY, W.T_TOKEN, W.T_TOKEN, W.T_DONE, W.T_SCORED, W.T_DONE, W.T_TOKEN, W.T_TOKEN, W.T_DONE]
                check("a token of %d bytes" % n, rc == 0 and out and [t for t, _ in out] == kinds and out[1] == out[6] == token,
                      (rc, out and [(t, len(p)) for t, p in out], err[-200:]))

        for mode in ("--exact", "--fast"):
            def ids(text, n="2"):
                p = subprocess.run([a.metal, "-m", a.model, "-c", "256", mode, "--ids", text, "-n", n], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                return p.returncode, p.stdout, p.stderr
            for what, text, ok in (("the last token", "5,%d,7" % (vocab - 1), True), ("one past it", "5,%d,7" % vocab, False),
                                   ("past 32 bits", "5,%d,7" % (5 + (1 << 32)), False), ("the largest", "4294967295", False),
                                   ("as many as the context has room for", ",".join(["5"] * 254), True), ("one more", ",".join(["5"] * 255), False),
                                   ("100,000 of them", ",".join(["5"] * 100000), False)):
                rc, out, err = ids(text)
                check("%s --ids, %s: %s" % (mode, what, "taken" if ok else "refused"), (rc == 0 and out.strip() != b"") if ok else (rc == 1 and out == b"" and b"tie-metal: " in err),
                      (rc, out[:60], err[-200:]))
            for n, ok in ((254, True), (255, False), ((1 << 64) - 2, False), ((1 << 64) - 1, False)):
                rc, out, err = ids("5,7", str(n))
                check("%s -n %d after two ids: %s" % (mode, n, "taken" if ok else "refused"), (rc == 0 and out.strip() != b"") if ok else (rc == 1 and out == b"" and b"context" in err),
                      (rc, out[:60], err[-200:]))
    print("hostile_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
