#!/usr/bin/env python3
"""test_memory_end.py TIEOPS FOLDER [NAME] -- a card whose memory ends just behind what the engine takes: what it promises, it has.  No GPU.

For files with the headers of real models (tests/exact/gpu/real_files.json, all their layers over zeros that take no room), and for a small
Qwen4 with its second file, the table of n-gram rows beside the model: what a start with 2,048 tokens takes is measured first (tieops
TIE_ALLOC_LOG with no GPU behind it: every allocation, those of a prompt and three tokens as well).  Then the same on cards with that much
free memory and a little more, up to some gigabytes (TIE_FREE_MB), one request at a time and four, fast and exact: it starts, chooses its
context and its chunks by itself, and all that it takes is no more than there is.  test_slots_memory.py has the other half, that little
is left unused.  FOLDER gets the files, NAME: those with it in their names.  Needs numpy, x86-64 Linux."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(TOP, "tests", "exact", "gpu"), os.path.join(TOP, "aarch64", "tests")]
import numpy as np  # noqa: E402

import gen_gguf as g  # noqa: E402
import gen_qwen4_gguf as q4  # noqa: E402
import test_real_files as real  # noqa: E402

MORE = (0, 40, 300, 1000, 2500, 6000, 14000)            # MiB
AMD = False


def qwen4(path):
    """a Qwen4 file of every tensor kind, and its table"""
    rng = np.random.default_rng(13)
    types = {"ffn_gate_exps": q4.T_IQ4_XS, "ffn_up_exps": q4.T_IQ4_XS, "ffn_down_exps": g.T_Q4_K, "attn_qkv_gate": g.T_Q5_K, "hc_attn_up": g.T_Q6_K, "hc_ffn_up": g.T_Q6_K,
             "ple_key": g.T_BF16, "ple_value": g.T_BF16, "token_embd": g.T_Q5_K, "output": g.T_Q6_K}
    with open(os.path.join(TOP, "aarch64", "tests", "qwen4_chat_template.jinja"), "rb") as f:
        whole, rows, width = q4.build(rng, f.read(), g.vocabulary(rng, q35=True), dim=512, layers=4, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=64,
                                      mtypes={k + ".weight": v for k, v in types.items()})
    data = q4.iq4nl_tensor(rng, rows, width)
    with open(path, "wb") as f:
        f.write(whole)
    with open(path + ".ple", "wb") as f:
        f.write(q4.gguf(b"", 0, [("per_layer_token_embd.weight", q4.T_IQ4_NL, [width, rows])], None, lambda *a: data))


def start(tie, folder, name, mode, k, free, **more):
    """-> status, MiB of the card that it took, its context, what it said"""
    path = "%s/%s.gguf" % (folder, name)
    env = dict(os.environ, TIE_FREE_MB=str(free), TIE_ALLOC_LOG="1", TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="t", **more)
    if os.path.exists(path + ".ple"):
        env["TIE_PLE_PATH"] = path + ".ple"
    cmd = ["nullslots"] + ["0", "40", "ids"] * k if k > 1 else ["nullids", "ids", "3"]
    r = subprocess.run([tie, path] + cmd, env=env, capture_output=True, cwd=folder, timeout=600)
    t = r.stderr.decode("utf-8", "replace")
    # (a card's driver gives whole pages; AMD's has no memory of the host's to give, so what is asked for as such is the card's, too)
    took = sum(-(-int(n) // 4096) * 4096 for n, f in re.findall(r"alloc (\d+) (\d+) ", t) if AMD or not int(f) & 1) / (1 << 20)
    return r.returncode, took, t


def case(job):
    tie, folder, name, mode, k = job
    rc, least, t = start(tie, folder, name, mode, k, 200000, TIE_CTX_LEN="2048")
    if rc < 0:
        return False, "%s, %s, %d at a time: signal %d ended it" % (name, mode, k, -rc)
    if rc:
        return None, "%s, %s, %d at a time: not run: %s" % (name, mode, k, [x for x in t.strip().split("\n") if "alloc" not in x][0][:150])
    wrong, most = [], 0
    for more in MORE:
        free = int(least) + 1 + more
        rc, took, t = start(tie, folder, name, mode, k, free)
        few = "one request at a time" in t or re.search(r"^ops: \d+ requests at a time, \d+ tokens each: not", t, re.M)     # (said, and the pass of k is refused)
        if rc and not few or took > free:
            wrong.append("of %d MiB it takes %.1f, status %d, %s" % (free, took, rc, t.strip().split("\n")[-1][-120:]))
        most = max(most, int((re.findall(r"^ops: context (\d+)", t, re.M) or ["0"])[0]))
    return not wrong, "%s, %s, %d at a time: from %.0f MiB on, contexts up to %d%s" % (name, mode, k, least, most, ": " + "; ".join(wrong) if wrong else "")


def main():
    global AMD
    AMD = "gfx1" in sys.argv[1]
    tie, folder = map(os.path.abspath, sys.argv[1:3])
    os.makedirs(folder, exist_ok=True)
    only = sys.argv[3] if len(sys.argv) > 3 else ""
    with open(os.path.join(TOP, "tests", "exact", "gpu", "real_files.json")) as f:
        files = {n[:-5]: x for n, x in json.load(f).items() if only in n}
    for n, x in files.items():
        real.write("%s/%s.gguf" % (folder, n), x["keys"], x["tensors"], True, real.shape_of(x["keys"])[1])
    names = ["qwen4"] * (only in "qwen4") + sorted(files)
    qwen4(folder + "/qwen4.gguf")
    with open(folder + "/ids", "w") as f:
        f.write(",".join(str(5 + i) for i in range(44)))
    bad = ran = 0
    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        for ok, said in pool.map(case, [(tie, folder, n, mode, k) for n in names for mode in ("fast", "exact") for k in (1, 4)]):
            bad += ok is False
            ran += ok is not None
            print("%s  %s" % ("--  " if ok is None else "ok  " if ok else "FAIL", said), flush=True)
    bad += ran < len(names)
    print("test_memory_end: %d starts looked at: %s" % (ran, "%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
