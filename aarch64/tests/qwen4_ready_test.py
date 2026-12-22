#!/usr/bin/env python3
"""qwen4_ready_test.py -- the worker's READY frame for a Qwen4 (qwen4exp) file.

  qwen4_ready_test.py --bin ENGINE [--run RUNNER] [--dir DIR]

The HTTP server writes the chat turns from the template kind and token ids in READY, so a
wrong layout gives Qwen4 another family's prompt.  Generates gen_qwen4_gguf.py's files and
checks the 64-byte payload: kind 18, then the ids of <|im_start|>, <|im_end|>, <think> and
</think> from the file's own vocabulary, then two zeros.
"""
import argparse
import glob
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WANT = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
KIND = 18


def vocab_ids(path):
    """Ids of WANT in a GGUF file's tokenizer.ggml.tokens."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        num = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        string = lambda: f.read(num("Q"))

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = num("I"), num("Q")
                return [value(et) for _ in range(n)]
            return f.read(size[t])

        assert f.read(4) == b"GGUF"
        num("I"), num("Q")
        for _ in range(num("Q")):
            key = string()
            v = value(num("I"))
            if key == b"tokenizer.ggml.tokens":
                return [v.index(w.encode()) for w in WANT]
    raise SystemExit("no tokenizer.ggml.tokens in " + path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--dir", default="", help="keep the generated files here (default: a temporary directory)")
    a = ap.parse_args()
    tmp = None
    if not a.dir:
        tmp = tempfile.TemporaryDirectory()
        a.dir = tmp.name
    if not glob.glob(os.path.join(a.dir, "synth-q*.gguf")):
        subprocess.run([sys.executable, os.path.join(HERE, "gen_qwen4_gguf.py"), "--out", a.dir],
                       check=True, stdout=subprocess.DEVNULL)
    ple = os.path.join(a.dir, "synth-ple-iq4nl.gguf")
    fails = 0
    for model in sorted(glob.glob(os.path.join(a.dir, "synth-q*.gguf"))):
        r = subprocess.run(shlex.split(a.run) + [os.path.abspath(a.bin), "-m", model, "--ple", ple, "-t", "2", "--worker"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        n, _, _, _ = struct.unpack("<IBBH", r.stdout[:8]) if len(r.stdout) >= 8 else (0, 0, 0, 0)
        got = struct.unpack("<7I", r.stdout[44:72]) if n == 64 else None
        want = (KIND, *vocab_ids(model), 0, 0)
        ok = r.returncode == 0 and got == want
        fails += not ok
        print("%s %s: %d-byte READY, kind and ids %s" % ("ok  " if ok else "FAIL", os.path.basename(model), n, got))
        if not ok:
            print("     want 64 bytes, %s; rc %d; %s" % (want, r.returncode, r.stderr.decode(errors="replace")[-300:]))
    if tmp:
        tmp.cleanup()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
