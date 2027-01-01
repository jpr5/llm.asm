#!/usr/bin/env python3
"""test_odd_memory.py TIEOPS [--only PROGRAM,..] [--jobs N] -- what a model file makes the engine take is in what it reckons, for every graph
program and with one odd number at a time, without a GPU.

The engine takes the longest context that fits beside the weights and the program's reserve (prog.asm size_context).  What is allocated
goes by the file's widths, so a reserve that doesn't look at one of them is right for the models that somebody measured, and a file
with another number there gets a context that doesn't fit: the start fails late, with the weights on the card already.

A program's keys, tensors, shapes and check are read out of the program itself (gpu/metal/tests/shapes_test.py).  Each has an ordinary shape, then
one number of it as large as the program's check and the gate (shared/model_rules.inc) let in, then all of them, over zeros that take no room.  tieops with no GPU behind it, on
a card said to have so much free (TIE_FREE_MB), says what it allocates (TIE_ALLOC_LOG): at the start and in a prompt of a whole chunk it
has to fit.  What the first prompt asks for once the engine is ready it does without, if the card refuses it.  "--": there is no kernel for such a file, or the card is too small for the shortest context."""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [os.path.join(ROOT, "gpu", "metal", "tests"), os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "tests", "exact", "gpu")]
import gen_gguf  # noqa: E402
import shapes_test as S  # noqa: E402
from test_real_files import value  # noqa: E402

BLOCK = {**S.ranges.BLOCK, 0: (1, 4), 1: (1, 2), 40: (64, 36)}
TYPE = {**S.TYPE, "nvfp4": 40}
OWN = 262144
DENSE = {"block_count": 4, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 4, "attention.key_length": 128, "feed_forward_length": 4096,
         "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 10000.0, "context_length": OWN}
MIXED = {"expert_count": 8, "expert_used_count": 4, "expert_feed_forward_length": 512}
DELTA = {"full_attention_interval": 4, "rope.dimension_count": 64, "ssm.group_count": 16, "ssm.time_step_rank": 32}
WINDOW = {"attention.sliding_window": 1024, "attention.sliding_window_pattern": [True, True, True, False], "rope.freq_base_swa": 10000.0, "final_logit_softcapping": 30.0}
MAMBA = {"ssm.conv_kernel": 4, "ssm.inner_size": 4096, "ssm.state_size": 128, "ssm.group_count": 8, "ssm.time_step_rank": 64, "attention.head_count_kv": [0, 4, 0, 4]}
MIXER = [("ssm.inner_size", 32768), ("ssm.state_size", 1024)]
GRANITE = {"residual_scale": 0.25, "embedding_scale": 12.0, "logit_scale": 8.0, "attention.scale": 0.0625}
WIDE = [("embedding_length", 32768), ("feed_forward_length", 32768), ("attention.head_count", 128, "attention.head_count_kv", 128, "attention.key_length", 256)]
USED = [("expert_used_count", 16, "expert_count", 16), ("expert_feed_forward_length", 16384), ("expert_count", 256),
        ("expert_used_count", 16, "expert_count", 16, "expert_feed_forward_length", 16384)]
# a program: its ordinary shape, and what is odd, one after the other: a key, its number (and what has to go with it)
CASES = {
    "qwen3": ({**DENSE}, WIDE),
    "qwen2": ({**DENSE}, WIDE),
    "llama": ({**DENSE}, WIDE),
    "phi3": ({**DENSE, "rope.dimension_count": 96}, WIDE),
    "granite": ({**DENSE, **GRANITE}, WIDE),
    "gptoss": ({**DENSE, **MIXED, "attention.key_length": 64, "attention.sliding_window": 128}, [WIDE[0], WIDE[2]] + USED),
    "qwen3moe": ({**DENSE, "block_count": 48, "attention.head_count": 32, "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 768},     # Qwen3-30B-A3B's
                  [WIDE[0], WIDE[2]] + USED),
    "qwen35": ({**DENSE, **DELTA, "attention.key_length": 256, "attention.head_count_kv": 2}, [WIDE[0], WIDE[1], WIDE[2], ("ssm.time_step_rank", 64)]),
    "qwen35moe": ({**DENSE, **MIXED, **DELTA, "attention.key_length": 256, "attention.head_count_kv": 2, "expert_shared_feed_forward_length": 512},
                  [WIDE[0], WIDE[2], ("ssm.time_step_rank", 64), ("expert_shared_feed_forward_length", 32768)] + USED),
    "muse": ({**DENSE, **WINDOW, "logit_scale": 0.5}, WIDE + [("attention.sliding_window", 32768)]),
    "gemma4": ({**DENSE, **WINDOW, **MIXED, "embedding_length": 2816, "attention.key_length": 512, "attention.key_length_swa": 256, "attention.head_count_kv": [8, 8, 8, 2], "expert_count": 128,
                "expert_used_count": 8, "expert_feed_forward_length": 704, "feed_forward_length": 2112}, WIDE[:2] + USED + [("attention.sliding_window", 32768)]),
    "graniteh": ({**DENSE, **GRANITE, **MAMBA, "attention.head_count_kv": [0, 0, 8, 0], "ssm.group_count": 1}, WIDE[:2] + MIXER),
    "nemotronh": ({**DENSE, **MAMBA, "embedding_length": 3136, "feed_forward_length": [0, 12544, 0, 0], "attention.head_count": 40, "attention.head_count_kv": [0, 0, 8, 0], "ssm.inner_size": 7680,
                   "ssm.time_step_rank": 96}, [WIDE[0], ("feed_forward_length", [0, 32768, 0, 0]), ("ssm.inner_size", 24576), MIXER[1]]),
    "nemotronmoe": ({**DENSE, **MAMBA, "embedding_length": 2688, "feed_forward_length": [0, 1856, 0, 0], "attention.head_count": 32, "attention.head_count_kv": [0, 0, 2, 0], "expert_count": 128,
                     "expert_used_count": 6, "expert_feed_forward_length": 1856, "expert_shared_feed_forward_length": 3712}, [WIDE[0], ("expert_shared_feed_forward_length", 32768)] + MIXER + USED),
    "qwen4": ({**DENSE, **MIXED, **DELTA, "attention.key_length": 256, "attention.head_count_kv": 2, "expert_shared_feed_forward_length": 512, "hyper_connection.count": 4,
               "hyper_connection.low_rank": 64, "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4, "ple.eos_token_id": 3, "embedding_length_per_layer_input": 128,
               "attention.indexer.head_count": 4, "attention.indexer.key_length": 128, "attention.indexer.top_k": 1024, "ple.head_vocab_sizes": [900] * 16,
               "ple.head_offsets": [1000 * i for i in range(16)], "ple.layer_multipliers": [1, 3, 5]},
              [WIDE[2], ("expert_shared_feed_forward_length", 32768), ("attention.indexer.top_k", 65536), ("hyper_connection.low_rank", 4096)] + USED),
    "inkling": ({**DENSE, **WINDOW, **MIXED, "block_count": 6, "attention.head_count": [64] * 6, "attention.head_count_kv": [8] * 6, "attention.sliding_window_pattern": [True, True, True, False] * 1 + [True, False],
                 "attention.relative_length": 16, "attention.relative_extent": 1024, "attention.qk_clip": 8.0, "attention.relative_clip": 8.0, "attention.log_scale_alpha": 0.1,
                 "attention.log_scale_floor": 256, "expert_weights_scale": 1.0, "activation.situ_beta": 1.0, "activation.situ_linear_beta": 1.0, "loop.start": 2, "loop.end": 4, "loop.count": 3,
                 "loop.gate_rank": 64, "attn_res.block_size": 2, "vocab_size": None, "vocab_size_unpadded": None},
                [("embedding_length", 8192), ("expert_used_count", 16, "expert_count", 16), ("expert_feed_forward_length", 4096), ("loop.count", 16), ("attention.sliding_window", 32768)]),
}


def there(f, ident, layer, keys):
    """does the file have this tensor in this layer: a layer of Granite 4.0-H is a mixer or attention, with an FFN"""
    if f.name != "graniteh" or ident in ("in_norm", "ffn_norm", "wgate", "wup", "wdown"):
        return S.there(f, ident, layer, keys)
    return (ident in ("wq", "wk", "wv", "wo")) == bool(S.each(keys, "attention.head_count_kv")[layer])


def tokens():
    """a vocabulary that every tokenizer takes"""
    t, kinds, merges = gen_gguf.vocabulary(np.random.default_rng(1), q35=True)[:3]
    return [x.decode() for x in t], kinds, [x.decode() for x in merges]


def write(f, keys, path, words, exact=False):
    """the file, all zeros behind its header -> MiB of tensors, or None: the program's check doesn't take it"""
    keys = {k: len(words[0]) if v is None else v for k, v in keys.items()}
    env, ok = f.solve(keys, len(words[0]), 32000)
    if not ok:
        return None
    env.setdefault("cols", lambda t: 1)
    info, count, at = b"", 0, 0
    for per_layer, ident, name, types, k, m in f.tensors:
        for layer in range(keys["block_count"] if per_layer else 1):
            if not there(f, ident, layer, keys) or ident == "ptab":     # (that one is a file of its own)
                continue
            a, b = (int(eval(e, {}, dict(env, L=layer))) for e in (k, m))
            first = ("q8_0", "q6_k") if exact and ident in ("emb", "head") else ("q4_k", "mxfp4")     # (it has no rows of a Q4_K head)
            kind = next(TYPE[t] for t in (*first, *types) if t in types and t in TYPE and a % BLOCK[TYPE[t]][0] == 0)
            info += value(8, name.replace("%d", str(layer))) + struct.pack("<IQQIQ", 2, a, b, kind, at)
            count += 1
            at += (a // BLOCK[kind][0] * BLOCK[kind][1] * b + 31) & ~31
    kv = [("general.architecture", 8, f.arch)]
    for k, v in keys.items():
        kv.append((f.arch + "." + k, *((9, [7 if isinstance(v[0], bool) else 10 if k.startswith("ple.") else 4, v]) if isinstance(v, list) else (6 if isinstance(v, float) else 4, v))))
    kv += [("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "qwen2"), ("tokenizer.ggml.tokens", 9, [8, words[0]]), ("tokenizer.ggml.token_type", 9, [5, words[1]]),
           ("tokenizer.ggml.merges", 9, [8, words[2]])]
    head = struct.pack("<IIQQ", 0x46554747, 3, count, len(kv)) + b"".join(value(8, k) + struct.pack("<I", t) + value(t, v) for k, t, v in kv) + info
    with open(path, "wb") as g:
        g.write(head + b"\0" * (-len(head) % 32))
        g.truncate(g.tell() + at)
    if f.name == "qwen4":
        S.gguf(path + ".ple", f.arch, {}, 1, [("per_layer_token_embd.weight", (128, 32000), S.TYPE["iq4_nl"])])
    return (at >> 20) + 1


def known(f, keys):
    """those that the program or the loader reads"""
    return {k: v for k, v in keys.items() if k in f.keys or k.startswith("ple.") and f.name == "qwen4" or
            k in ("block_count", "context_length", "ssm.conv_kernel", "attention.sliding_window_pattern")}


def case(tie, sms, f, base, odd, exact, room, words):
    """-> (state, line): ok, FAIL, or -- (the engine has no kernels for it)"""
    keys = known(f, dict(base, **dict(zip(odd[::2], odd[1::2]))))
    what = "%s, %s, %5d MiB beside the weights: %s" % (f.name, "exact" if exact == "t" else "fast ", room, " ".join("%s %s" % x for x in zip(odd[::2], odd[1::2])) or "as it is")
    with tempfile.TemporaryDirectory() as d:
        mib = write(f, keys, d + "/m.gguf", words, exact == "t")
        if mib is None:
            return "FAIL", what + ": the program's own check doesn't take it"
        with open(d + "/ids", "w") as g:
            g.write(",".join(str(300 + i % 90) for i in range(2100)))
        free = mib + room
        env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
        env.update(TIE_FREE_MB=str(free), TIE_ALLOC_LOG="1", TIE_EXACT=exact, TIE_FAST="0" if exact == "t" else "t", TIE_SMS=sms)
        if f.name == "qwen4":
            env["TIE_PLE_PATH"] = d + "/m.gguf.ple"
        r = subprocess.run([tie, d + "/m.gguf", "nullids", "ids", "3"], cwd=d, env=env, capture_output=True, timeout=900)
    t = r.stderr.decode("utf-8", "replace")
    if "error: model file, " in t:                              # (the gate's: then nothing was reckoned, and the row says nothing)
        return "FAIL", "%s: no engine takes such a file: %s" % (what, t[t.index("error: model file, "):].split("\n")[0])
    took, late = ([int(n) / (1 << 20) for n, x in re.findall(r"^alloc (\d+) (\d+) ", part, re.M) if not int(x) & 1] for part in (t.partition("ops: ready")[::2]))
    took = sum(took)
    for n in late:
        took += n if took + n <= free else 0
    ctx = int((re.findall(r"^ops: context (\d+)", t, re.M) or ["0"])[0])
    if took > free and ctx > 2048:                              # (whatever became of the start: it had promised itself more than there is)
        return "FAIL", "%s: context %d, %d of %d MiB beside the weights: %d MiB MORE than there is" % (what, ctx, took - mib, room, took - free)
    if r.returncode or "ops: ready" not in t:
        why = [x for x in t.split("\n") if x.startswith("ops: ") and " on the op runtime" not in x and " tokens" not in x and "ops: context" not in x]
        return "--  ", "%s: context %d, %d MiB taken: %s" % (what, ctx, took, "; ".join(why)[-240:] or "exit %d: %s" % (r.returncode, t[-200:].replace("\n", " ")))
    if took > free and ctx == 2048:                             # (the least there is, tried whether it fits or not)
        return "--  ", "%s: %d MiB with the smallest context: a card of that size is too small" % (what, took - mib)
    chunk = re.search(r"chunks of up to (\d+)", t)
    line = "%s: context %d%s, %d of %d MiB beside the weights" % (what, ctx, ", chunks of " + chunk[1] if chunk else "", took - mib, room)
    return ("ok  " if took <= free else "FAIL"), line + ("" if took <= free else ": %d MiB MORE than there is" % (took - free))


def odd_ones(base, odds):
    """[(keys, what is odd)]: with four layers and eight experts at most, or one start reads hundreds of gigabytes of zeros; all numbers
    together without the widest embedding, for the same reason"""
    small = dict(base, block_count=min(base["block_count"], 4), **({"expert_count": 8, "expert_used_count": 4} if "expert_count" in base else {}))
    if base["block_count"] in (4, 48):
        return [(small, o) for o in odds] + [(small, sum((o for o in odds if o[0] != "embedding_length"), ()))]
    return [(base, o) for o in odds]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tieops", type=os.path.abspath)
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--sms", default="80", help="the SMs that the card is said to have")
    ap.add_argument("--quick", action="store_true", help="each program's ordinary shape, and all its odd numbers together, with the second of the rooms")
    ap.add_argument("--rooms", default="1500,2500,6000", help="MiB beside the weights: the ordinary shape with each, the odd ones with the second")
    a = ap.parse_args()
    words, bad = tokens(), 0
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(case, a.tieops, a.sms, f, keys, odd, exact, room, words) for name, (base, odds) in CASES.items() if not a.only or name in a.only.split(",") for f in [S.Family(name)]
                for keys, odd in [(base, ()), *odd_ones(base, odds)[-1 if a.quick else 0:]] for exact in "0t" for i, room in enumerate(map(int, a.rooms.split(",")))
                if i == 1 or not odd and not a.quick]
        for j in jobs:
            state, line = j.result()
            bad += state == "FAIL"
            print(state, line, flush=True)
    print("test_odd_memory: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
