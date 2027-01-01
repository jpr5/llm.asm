#!/usr/bin/env python3
"""joyai_pretok_test.py --bin ENGINE [--run CMD] [--texts N] [--tokenizer tokenizer.json]

The word split of tokenizer.ggml.pre joyai-llm (DeepSeek V4.1: numbers of up to three digits, then runs of Chinese characters
and kana, then an expression for the rest) in the engine against the regex engine of Hugging Face `tokenizers` (skipped
without that package): the token ids of texts that have every alternative of the expression in them, and of random ones. The
model is a tiny gpt-oss file with that pre-tokenizer named in it, and a vocabulary in which nearly any two characters next to
each other merge, so that a cut in another place gives other tokens.

--tokenizer: the model's own file instead (deepseek-ai/DeepSeek-V4.1-Flash-1214, SHA-256 c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b): its splits,
which have to be the three below, and its vocabulary."""
import argparse
import json
import os
import random
import re
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "aarch64/tests"), os.path.join(ROOT, "scripts")]
import gptoss_test as O  # noqa: E402
from test_gguf_faults import Gguf  # noqa: E402
from test_pretok import BYTE_LEVEL, TEXTS  # noqa: E402

NUMBERS = r"\p{N}{1,3}"
HAN = "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"
WORDS = (r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*"""
         r"|\s*[\r\n]+|\s+(?!\S)|\s+")
MORE = ["!abc !!abc !ab1 !a\u00e9 ~x~ @home #tag $x", "a 12 b  12 c   12\n12 \n 12", "1234567 12\u0663\u0664 \u00bd1", "e\u0301 \u0301x \u0301 !\u0301a \u0301\u0301",
        "\x01 \x01a \x01\x02a \x01\x02\x03 \x7f\x7f!", "\u200b\u200babc \u200b \u200d1", "\u0378\u0378a \u0378 \ue000\ue000\n", " \u20ac \u20ac5 \u20ac\u20acx + = \u2260 \u00a9",
        " \u3000\u3000a \u3000 ! \u3000", "a  !b  !  ", "  \r\n  x\r\n\r\n ", "\u4f60\u597d\uff0c\u4e16\u754c\u3002 \U0001f600a", " \u00ad\u00ad ", "x\t\ty\t1\t!",
        "\u30ab\u30bf\u30ab\u30ca\u3068\u6f22\u5b57 kana  \u304b\u306a", "a\u4e00b \u9fa5\u9fa6c \u30fb\u309b!\u30a0", "\ud55c\uad6d\uc5b4 \uff76\uff85 \u3400\u4e00", "  \u4f60 \n \u597d"]
ALPHABET = list("aBz\u304b\u00e9\u4f60!'.$\u20ac\u3002 \t\n\r12\u0663\u0301\x01\u200b\u0378") + ["  ", " !", "\u3000", "\U0001f600"]


def vocabulary(texts):
    """The 256 bytes, and merges of two that stand next to each other somewhere, by a fixed shuffle: as many as there is room for."""
    enc, pairs = O.b2u(), sorted({p for t in texts for p in zip(t.encode(), t.encode()[1:])})
    random.Random(3).shuffle(pairs)
    tokens, types = [b"[PAD%d]" % i for i in range(O.VOCAB)], [5] * O.VOCAB
    for b in range(256):
        tokens[b], types[b] = enc[b], 1
    for i, s in enumerate(O.SPECIALS):
        tokens[O.SPECIAL_AT + i], types[O.SPECIAL_AT + i] = s, 3
    free = [i for i in range(256, O.VOCAB) if types[i] == 5]
    merges = []
    for i, (a, b) in zip(free, pairs):
        tokens[i], types[i] = enc[a] + enc[b], 1
        merges.append(enc[a] + b" " + enc[b])
    return tokens, types, merges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--texts", type=int, default=300)
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("joyai_pretok_test: skipped, the Python package `tokenizers` is not there")
        return 0
    rnd = random.Random(41)
    texts = TEXTS + MORE + ["".join(rnd.choice(ALPHABET) for _ in range(rnd.randint(1, 24))) for _ in range(a.texts)]
    split = [dict(type="Split", pattern=dict(Regex=r), behavior="Isolated", invert=False) for r in (NUMBERS, HAN, WORDS)]
    if a.tokenizer:
        spec = json.load(open(a.tokenizer, encoding="utf-8"))
        real = [x["pattern"]["Regex"] for x in spec["pre_tokenizer"]["pretokenizers"] if x["type"] == "Split"]
        if [x.replace("\r", "\\r").replace("\n", "\\n") for x in real] != [NUMBERS, HAN, WORDS]:
            print("FAIL  other splits: %r" % real)
            return 1
        ids = dict(spec["model"]["vocab"])
        ids.update((x["content"], x["id"]) for x in spec["added_tokens"])
        tokens = [t.encode() for t, _ in sorted(ids.items(), key=lambda x: x[1])]
        added = {x["id"] for x in spec["added_tokens"]}
        types = [3 if i in added else 1 for i in range(len(tokens))]
        tokens, types = tokens + O.SPECIALS, types + [3] * len(O.SPECIALS)      # (the small file's own template needs them)
        merges = [(m if isinstance(m, str) else " ".join(m)).encode() for m in spec["model"]["merges"]]
    else:
        tokens, types, merges = vocabulary(texts)
    vocab = tokens, types, merges
    ref = Tokenizer.from_str(json.dumps(dict(
        version="1.0", truncation=None, padding=None, normalizer=None, post_processor=None, decoder=BYTE_LEVEL, added_tokens=[],
        pre_tokenizer=dict(type="Sequence", pretokenizers=split + [BYTE_LEVEL]),
        model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False, byte_fallback=False,
                   ignore_merges=False, vocab={t.decode(): i for i, t in enumerate(tokens)}, merges=[m.decode().split(" ") for m in merges]))))
    bad = cuts = 0
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.gguf")
        with open(path, "wb") as f:
            f.write(O.build(np.random.default_rng(1), dim=64, heads=2, kvh=1, hd=32, layers=1, experts=2, used=1, ffn=32, vocab=vocab))
        g = Gguf(path)
        pre = struct.pack("<IQ", 8, 9) + b"joyai-llm"
        g.write(path, [(k, pre if k == b"tokenizer.ggml.pre" else v) for k, v in g.kv], g.tn, True)
        for t in texts:
            p = subprocess.run(shlex.split(a.run) + [a.bin, "-m", path, "--raw", "-p", t, "-n", "1", "-t", "1", "--print-tokens"],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
            line = re.search(rb"PROMPT_TOKENS:([\d,]*)", p.stderr)
            got = [int(x) for x in line.group(1).split(b",") if x] if line else p.stderr[-200:]
            want = ref.encode(t, add_special_tokens=False).ids
            cuts += len(ref.pre_tokenizer.pre_tokenize_str(t))
            if got != want:
                bad += 1
                if bad <= 10:
                    print("FAIL  %r\n      pieces %s\n      wanted %s\n      got    %s" % (t, [x for x, _ in ref.pre_tokenizer.pre_tokenize_str(t)], want, got))
    print("joyai_pretok_test: %d of %d texts wrong, %d pieces" % (bad, len(texts), cuts))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
