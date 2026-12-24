#!/usr/bin/env python3
"""text_test.py -- what a client of the bare-metal images gets of an answer's
text, and output.text_sha256 in its receipt, for the cases the Go server is
tested with too (tests/receipt/text.json; docs/RECEIPTS.md, "The text").

  text_test.py --bin build/x86/bm/text_drv [--run "qemu-x86_64 -cpu max"]
"""
import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys

CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tests", "receipt", "text.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    cases = [(c, stream) for c in json.load(open(CASES)) for stream in (0, 1)]
    data = b""
    for c, stream in cases:
        toks = [bytes.fromhex(t) for t in c["tokens"]]
        data += struct.pack("<II", stream, len(toks)) + b"".join(struct.pack("<I", len(t)) + t for t in toks)
    out = subprocess.run(shlex.split(a.run) + [a.bin], input=data, stdout=subprocess.PIPE, check=True).stdout
    bad = 0
    for c, stream in cases:
        n = struct.unpack_from("<I", out)[0]
        got, digest, out = out[4:4 + n].decode("utf-8"), out[4 + n:36 + n].hex(), out[36 + n:]
        text, i = "", 0
        while i < len(got):                     # a stream's pieces, one JSON string each
            s, i = json.JSONDecoder().raw_decode(got, i)
            text += s
        if text != c["text"] or digest != c["text_sha256"] or digest != hashlib.sha256(text.encode()).hexdigest():
            bad += 1
            print("FAIL %s, stream %d: %r, sha256 %s; want %r, %s" % (c["name"], stream, text, digest, c["text"], c["text_sha256"]))
    print("%d answers, whole and in pieces: %d wrong" % (len(cases), bad))
    return 1 if bad or out or len(cases) < 40 else 0


if __name__ == "__main__":
    sys.exit(main())
