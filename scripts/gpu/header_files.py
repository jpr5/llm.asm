#!/usr/bin/env python3
"""header_files.py DIR: small model files without weights, for test_cards_tie.py and test_launch_types.py: each file of tests/real-headers.json.xz
whose family has a graph program, as it is and with its matrices in other types.  What a file's name says after the @:

  all-T      every matrix that has one of the block types, in T
  head-T     the output matrix (or the embedding that stands for it) in T
  experts-T  the experts' matrices in T;  down-T: their second ones alone
  ffdown-T   the feed-forward's second matrices in T, as Q4_K_S files have Q5_K there and Q4_K in the first two
  others-T   all in Q4_K, but each layer's v, its feed-forward's second matrix and the output matrix in T: a Q4_K_M file's mix
  layer-T    the feed-forward's matrices of the last layer in T: a file whose layers don't all have one mix"""
import json
import lzma
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import test_real_headers as real  # noqa: E402

NUMBER = {"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23, "Q4_0": 2, "Q3_K": 11, "BF16": 30}
CHANGES = [(what, t) for what, types in (("all", "Q8_0 Q4_K Q5_K Q6_K Q3_K Q4_0"), ("head", "Q8_0 Q4_K Q5_K Q6_K"), ("experts", "Q8_0 Q4_K Q5_K Q6_K IQ4_XS"),
                                         ("down", "Q8_0 Q4_K Q5_K Q6_K"), ("layer", "Q5_K Q8_0 IQ4_XS"), ("ffdown", "Q8_0 Q4_K Q5_K Q6_K"), ("others", "Q6_K")) for t in types.split()]
PROGRAMS = {"qwen3", "llama", "qwen2", "granite", "phi3", "gemma4", "muse-glimmer", "gpt-oss", "qwen35", "qwen35moe", "qwen3moe", "qwen4exp"}


def changed(f, what, t):
    """the file with those matrices in type t, or None: it has none, or has them so"""
    names = [n for n, _, _ in f["tensors"]]
    head = "output.weight" if "output.weight" in names else "token_embd.weight"
    last = max(int(m[1]) for m in (re.match(r"blk\.(\d+)\.", n) for n in names) if m)
    pick = {"all": lambda n: True, "head": lambda n: n == head, "experts": lambda n: "_exps." in n, "down": lambda n: "ffn_down_exps." in n,
            "ffdown": lambda n: n.endswith("ffn_down.weight"), "others": None, "layer": lambda n: re.match(r"blk\.%d\.ffn_(gate|up|down)\.weight$" % last, n)}[what]
    blocks, out = set(NUMBER.values()), []
    if what == "others":                        # (all in Q4_K, and in T what a Q4_K_M file has in Q6_K)
        f = changed(f, "all", "Q4_K") or f
        pick = lambda n: re.search(r"\.(attn_v|ffn_down)\.weight$", n) or n == head
    for n, dims, kind in f["tensors"]:
        fits = len(dims) >= 2 and kind in blocks and dims[0] % real.BLOCK[NUMBER[t]][0] == 0
        out.append([n, dims, NUMBER[t] if fits and pick(n) else kind])
    return None if [k for _, _, k in out] == [k for _, _, k in f["tensors"]] else dict(f, tensors=out)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    os.makedirs(sys.argv[1], exist_ok=True)
    with lzma.open(real.RECORD) as r:
        record = json.loads(r.read())
    n = 0
    for f in record:
        if f["arch"] not in PROGRAMS:
            continue
        name = os.path.basename(f["file"])[:-len(".gguf")]
        for what, g in [("", f)] + [("@%s-%s" % c, changed(f, *c)) for c in CHANGES]:
            if g:
                real.write(os.path.join(sys.argv[1], "%s%s.gguf" % (name, what)), g)
                n += 1
        for t in record:        # its table, in a file of its own
            if t["arch"] == "-" and f["arch"] == "qwen4exp" and (t["repo"], os.path.dirname(t["file"])) == (f["repo"], os.path.dirname(f["file"])):
                real.write(os.path.join(sys.argv[1], name + ".ple"), t)
    if n < 100:
        sys.exit("header_files.py: only %d files" % n)
    print("header_files.py: %d files" % n)


if __name__ == "__main__":
    main()
