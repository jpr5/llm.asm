#!/usr/bin/env python3
"""no_token_test.py TIE_GPU SYNTH_Q35.gguf [--guard build/guard_run]

A request whose schema allows none of the ids that the model can write ends with ERROR 16 and nothing written after it,
and the next request is served: the GPU containers' engine without a GPU (scripts/gpu/null_linux.sh), one request at a
time and with slots, with log-probabilities and without. Sampled: without a GPU all scores are the same, and the first
id that the schema allows is white space each time (greedy: scripts/gpu/test_pick.sh). The file is SYNTH_Q35
(tests/exact/gpu/gen_fam_gguf.py) with its ids from the first end token on marked as unused, so that no answer can end.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

GENERATE, READY, TOKEN, DONE, ERROR, LOGPROBS, FAILED = 1, 0x81, 0x82, 0x83, 0x84, 0x86, 16
RESET, SEED, WITH_LOGPROBS, GRAMMAR = 1, 4, 8, 32
END = 248044                                            # <|endoftext|>
SCHEMA = b'{"type":"object","properties":{"b":{"enum":["yes","no"]}},"required":["b"],"additionalProperties":false}'


def request(schema, temp, top):
    flags = RESET | SEED | (WITH_LOGPROBS if top else 0) | (GRAMMAR if schema else 0)
    b = struct.pack("<IIffQII", flags, 400 if schema else 3, temp, 1.0, 5, 1, top) + struct.pack("<II3I", 1, 3, 9707, 11, 1879)
    if schema:
        b += struct.pack("<II", 2, len(schema)) + schema
    return struct.pack("<IBBH", len(b), 1, GENERATE, 0) + b


def answer(p):
    out = []
    while not out or out[-1][0] not in (DONE, ERROR):
        h = p.stdout.read(8)
        if len(h) < 8:
            break
        n, _, t, _ = struct.unpack("<IBBH", h)
        out.append((t, p.stdout.read(n)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", type=os.path.abspath)
    ap.add_argument("model")
    ap.add_argument("--guard", type=os.path.abspath)
    a = ap.parse_args()
    bad = 0
    with open(a.model, "rb") as f:
        b = bytearray(f.read())
    at = b.index(b"tokenizer.ggml.token_type") + 25
    kind, of, n = struct.unpack_from("<IIQ", b, at)
    assert (kind, of) == (9, 5) and n > END
    b[at + 16 + 4 * END:at + 16 + 4 * n] = struct.pack("<I", 5) * (n - END)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.gguf")
        with open(path, "wb") as f:
            f.write(b)
        for slots in ((), ("--slots", "4")):
            with tempfile.TemporaryFile() as log:
                p = subprocess.Popen(([a.guard] if a.guard else []) + [a.gpu, "-m", path, "-c", "512", "-t", "1", "--fast", *slots, "--worker"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
                h = p.stdout.read(8)
                ready = len(h) == 8 and h[5] == READY and p.stdout.read(struct.unpack_from("<I", h)[0])
                for temp, top in ((0.9, 0), (0.9, 5), (2.0, 0), (2.0, 5)) if ready else ():
                    for schema in (SCHEMA, None):
                        p.stdin.write(request(schema, temp, top))
                        p.stdin.flush()
                        got = answer(p)
                        kinds = [t for t, _ in got]
                        ok = bool(got) and kinds[-1] == (ERROR if schema else DONE) and kinds.count(LOGPROBS) == (kinds.count(TOKEN) if top else 0) and TOKEN in kinds
                        if ok and schema:
                            ok = struct.unpack_from("<I", got[-1][1])[0] == FAILED
                        bad += not ok
                        print("%s  %s, temperature %g, top %d, %s: %d tokens, then %s" % (
                            "ok  " if ok else "FAIL", "slots" if slots else "one at a time", temp, top, "a schema that can't end" if schema else "the request after it",
                            kinds.count(TOKEN), hex(kinds[-1]) if kinds else "nothing"), flush=True)
                p.stdin.close()
                rc = p.wait(60)
                log.seek(0)
                if rc or not ready:
                    bad += 1
                    print("FAIL  the engine: %d: %s" % (rc, log.read().decode(errors="replace")[-600:]))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
