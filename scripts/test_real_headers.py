#!/usr/bin/env python3
"""test_real_headers.py (--x86 ENGINE --x86-35 ENGINE | --a64 ENGINE) [--run RUNNER] [--stubs DIR]

The CPU engines' checks refuse none of the GGUF files that scripts/dist/models.tsv names.  Nothing is downloaded:
tests/real-headers.json.xz has what the files' headers say (record_real_headers.py wrote it from Hugging Face): every metadata
key, and every tensor's name, dimensions and type.  Two things are less than in the real file, so that the test is quick and
the record small:
  - layers: the first ones, as many as have each kind of layer and tensor once, and the last ones where they are of a kind of
    their own (for drafts, or with another layer's KV cache); what counts or sizes layers follows;
  - vocabulary: the tokens that aren't ordinary text, single characters, and the words of the chat template keep their ids;
    the others are made up, and there is one merge.  How the real vocabularies lie in the engines' hash tables is in the
    record too ("run": the longest row of used slots); the limit must stay at twice that or more.
A chat template is the model's own only under Apache-2.0 or MIT, or where aarch64/tests has it anyway (licenses/README.md).
For another one the record has a text of ours, as long, with the parts that the engines look for ("stand_in": the real one's
SHA-256).  So the test doesn't see whether the engines find those parts in the wording of that model's own template, nor that
a new version of it has lost one: --stubs does.
The weights are zeros in a hole of the file.  A file passes when the engine gives a token.

--stubs DIR: whole headers instead, all layers, all tokens (record_real_headers.py --stubs DIR fetches them: about 300 MB;
the larger models take up to 35 GB of memory)."""
import argparse
import glob
import json
import lzma
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RECORD = os.path.join(ROOT, "tests", "real-headers.json.xz")
Q35 = {"qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp"}
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 20: (32, 18), 21: (256, 110), 23: (256, 136), 30: (1, 2), 39: (32, 17), 40: (64, 36)}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def needles():
    """the texts by which the engines tell chat templates apart (shared/gguf.asm, gg_tpl_rules)"""
    with open(os.path.join(ROOT, "shared", "gguf.asm"), encoding="utf-8") as f:
        return set(re.findall(r'^\s+NEEDLE\s+"([^"]+)"', f.read(), re.M))


def may_stay(template, licence):
    """whether a chat template may be in the record word for word"""
    texts = [open(p, "rb").read() for p in glob.glob(os.path.join(ROOT, "aarch64", "tests", "*_chat_template*.jinja"))]
    return licence in ("apache-2.0", "mit") or template.encode("utf-8", "surrogateescape") in texts


def value(t, v):
    if t == 8:
        v = v.encode("utf-8", "surrogateescape")
        return struct.pack("<Q", len(v)) + v
    if t == 9:
        return struct.pack("<IQ", v[0], len(v[1])) + b"".join(value(v[0], x) for x in v[1])
    return struct.pack(FMT[t], v)


def write(path, f):
    """a file of the record: its header, then a hole; ones in place of zeros for the RoPE factors, which an engine divides by"""
    kv = [tuple(k) for k in f["keys"]]
    if "vocabulary" in f:
        v = f["vocabulary"]
        kept, kinds = {int(i): x for i, x in v["tokens"].items()}, {int(i): x for i, x in v["types"].items()}
        words = [kept.get(i, "zq%xz" % i) for i in range(v["size"])]
        lists = {"tokens": [8, words], "token_type": [5, [kinds.get(i, 1) for i in range(v["size"])]], "scores": [6, [-1000.0 - i for i in range(v["size"])]],
                 "merges": [8, v["merge"]]}
        kv = [(k, t, lists[k.split(".")[-1]] if x is None else x) for k, t, x in kv]
    infos, off, ones = b"", 0, []
    for name, dims, t in f["tensors"]:
        s = name.encode()
        infos += struct.pack("<Q", len(s)) + s + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, off)
        n = dims[0] // BLOCK[t][0] * BLOCK[t][1]
        for d in dims[1:]:
            n *= d
        if name.startswith("rope_") and t == 0:
            ones.append((off, dims[0]))
        off += (n + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(f["tensors"]), len(kv)) + b"".join(value(8, k) + struct.pack("<I", t) + value(t, x) for k, t, x in kv) + infos
    with open(path, "wb") as o:
        o.write(head + b"\0" * (-len(head) % 32))
        start = o.tell()
        o.truncate(start + off)
        for at, n in ones:
            o.seek(start + at)
            o.write(struct.pack("<f", 1.0) * n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x86")
    ap.add_argument("--x86-35")
    ap.add_argument("--a64")
    ap.add_argument("--run", default="")
    ap.add_argument("--stubs", help="a folder of record_real_headers.py --stubs")
    ap.add_argument("--only", help="files whose names have this")
    a = ap.parse_args()
    if bool(a.a64) == bool(a.x86 and a.x86_35):
        ap.error("give --a64, or --x86 and --x86-35")
    record = json.loads(lzma.open(RECORD).read())
    bad = 0

    def check(what, ok, more=""):
        nonlocal bad
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", what, ": " + more if more else ""), flush=True)
    with open(os.path.join(ROOT, "shared", "constants.inc")) as f:
        most = int(re.search(r"%define HT_MAX_RUN\s+(\d+)", f.read())[1])
    with open(os.path.join(ROOT, "aarch64", "constants.inc")) as f:
        check("both engines have one limit for a run in a hash table", int(re.search(r"\.equ HT_MAX_RUN,\s+(\d+)", f.read())[1]) == most)
    with open(os.path.join(HERE, "dist", "models.tsv")) as f:
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()][1:]
    have = {r for f in record for r in f["rows"]}
    lost = [r[0] for r in rows if r[3] not in ("export", "kev") and r[0] not in have]
    check("every GGUF row of models.tsv is in the record", not lost, " ".join(lost) and "missing: %s (scripts/record_real_headers.py)" % " ".join(lost))
    more = [f["file"] for f in record for k, t, x in f["keys"] if t == 8 and "template" in k and "stand_in" not in f and not may_stay(x, f["licence"])]
    check("every chat template in the record may be there", not more, " ".join(more))
    with tempfile.TemporaryDirectory(prefix="headers-") as d:
        for f in record:
            if a.only and a.only not in f["file"] or f["arch"] == "-":
                continue
            name = f["file"].split("/")[-1]
            check("%s: its longest run in a hash table, %d of %d" % (name, f["run"], most), 2 * f["run"] <= most)
            paths = []
            for g in [f] + [g for g in record if g["arch"] == "-" and f["arch"] == "qwen4exp" and (g["repo"], os.path.dirname(g["file"])) == (f["repo"], os.path.dirname(f["file"]))]:
                if a.stubs:
                    paths.append(os.path.join(a.stubs, "%s__%s" % (g["repo"].replace("/", "_"), g["file"].split("/")[-1])))
                else:
                    paths.append(os.path.join(d, "%d.gguf" % len(paths)))
                    write(paths[-1], g)
            engine = a.a64 or (a.x86_35 if f["arch"] in Q35 else a.x86)
            r = subprocess.run(shlex.split(a.run) + [engine, "-m", paths[0], "-t", "4", "-c", "64", "-n", "1", "--raw", "-p", "Hi"] +
                               (["--ple", paths[1]] if len(paths) > 1 else []), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
            last = r.stderr.decode(errors="replace").strip().split("\n")[-1][:300]
            check("%s (%s)" % (name, f["repo"].split("/")[0]), r.returncode == 0, "" if r.returncode == 0 else "status %d, %s" % (r.returncode, last))
    print("test_real_headers: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
