#!/usr/bin/env python3
"""unused_ids_test.py --bin NAME=CMD [--bin ...] [--only GLOB] -- no answer has an id that the vocabulary has no token for.

Files of small models whose last ids are UNUSED entries of the vocabulary, as Qwen's are, with the largest logits of all on those
ids.  An engine leaves them out wherever it goes over the ids (HDR_ARGMAX_LIMIT, CTX_SAMPLE_N): the token of the largest logit, a sampled
one, the log-probabilities and their likeliest ids, scores, and an answer that a grammar holds.  So its answers are, byte for byte, those of the
same file with ordinary logits there.  The other way round, as a proof that the logits are the largest: with those ids named as
tokens the answers are others.

NAME=CMD: an engine's worker with its mode, "metal-exact=build/metal/tie-metal --exact".  numpy; make test-unused-ids-metal."""
import argparse
import fnmatch
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../../scripts/gpu")]
import models_test as mt  # noqa: E402
import worker_test as W  # noqa: E402

NORMAL, UNUSED, LAST = 1, 5, 7
MODELS = {"qwen35": lambda: mt.qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, head=mt.Q8, mtypes=mt.K4),
          "qwen35-moe": lambda: mt.qwen_moe("qwen36", dim=512, head_dim=256, rot=64, head=mt.Q8)}
IDS = [40 + (7 * i + 3 * i * i) % 800 for i in range(20)]


def file(blob, kind, louder):
    """the file with its last ids of this kind, and their rows of the head those of the first ids, so many times as loud"""
    (start, keys), tens = mt.S.parse(blob)
    b, k = bytearray(keys), b"tokenizer.ggml.token_type" + struct.pack("<II", 9, 5)
    p = bytes(b).index(k) + len(k)
    n, = struct.unpack_from("<Q", b, p)
    struct.pack_into("<%di" % LAST, b, p + 8 + 4 * (n - LAST), *[kind] * LAST)
    for t in tens:
        if t[0] == "output.weight":
            row = t[1][0] // 32 * 34
            data = mt.np.frombuffer(bytearray(t[3]), mt.np.uint8).reshape(-1, row).copy()
            for i in range(LAST):                       # (a row and its opposite: one of the two is above 0)
                blocks = data[40 + i // 2].reshape(-1, 34).copy()
                d = blocks[:, :2].copy().view("<f2") * mt.np.float16(-louder if i % 2 else louder)
                blocks[:, :2] = d.view(mt.np.uint8)
                data[n - LAST + i] = blocks.reshape(-1)
            t[3] = data.tobytes()
    return mt.S.emit((start, bytes(b)), tens)


def requests():
    seg = W.seg_tokens
    return {"greedy": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=8)),
            "sampled": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=8, temp=1.0, top_p=1.0, seed=7)),
            "top-p": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=8, temp=0.7, top_p=0.5, seed=9)),
            "logprobs": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=4, top_n=20)),
            "a bias": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=4, bias=[(50, 1.5)])),
            "JSON": (W.T_GENERATE, W.generate_payload([seg(IDS)], max_tokens=4, grammar=(1, b""))),
            "scores": (W.T_SCORE, W.score_payload([seg(IDS)], [([], [[seg([50, 51])], [seg([52])]])]))}


def answers(cmd, path):
    """{request: the frames of its answer, or the error}"""
    p, out = subprocess.Popen(cmd + ["-m", path, "-c", "256", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE), {}

    def frame():
        h = p.stdout.read(8)
        if len(h) < 8:
            raise SystemExit("unused_ids_test: %s ended: %s" % (cmd[0], p.stderr.read()[-300:].decode(errors="replace")))
        n, _, kind, _ = struct.unpack("<IBBH", h)
        return kind, p.stdout.read(n)
    frame()
    for what, (kind, body) in requests().items():
        p.stdin.write(W.frame(kind, body))
        p.stdin.flush()
        got = []
        while True:
            k, b = frame()
            got.append((k, b"" if k == W.T_DONE else b))        # (DONE has times)
            if k in (W.T_DONE, W.T_ERROR):
                break
        out[what] = got
    p.stdin.close()
    p.wait()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--only", default="*")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="unused-ids-") as tmp:
        for model, make in MODELS.items():
            if not fnmatch.fnmatchcase(model, a.only):
                continue
            blob, paths = make(), {}
            blob = blob[0] if isinstance(blob, tuple) else blob     # (a model and its second file, or none)
            for what, kind, louder in (("plain", UNUSED, 0.0), ("loud", UNUSED, 8.0), ("named", NORMAL, 8.0)):
                paths[what] = os.path.join(tmp, what + ".gguf")
                with open(paths[what], "wb") as f:
                    f.write(file(blob, kind, louder))
            for name, cmd in (x.split("=", 1) for x in a.bin):
                plain, loud, named = (answers(shlex.split(cmd), paths[x]) for x in ("plain", "loud", "named"))
                for what, want in plain.items():
                    ok = want[-1][0] == W.T_DONE and len(want) > 1 and loud[what] == want
                    seen = named[what] != want or what == "JSON"        # (no such id begins an object)
                    bad += not (ok and seen)
                    print("%s %s, %s, %s%s" % ("ok  " if ok and seen else "FAIL", name, model, what, "" if ok and seen else
                          ": the ids without a token count" if not ok else ": the test's own ids have no large logits"), flush=True)
    print("unused_ids_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
