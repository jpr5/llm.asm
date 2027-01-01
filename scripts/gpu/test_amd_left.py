#!/usr/bin/env python3
"""test_amd_left.py TIEOPS FOLDER [options] -- where the V710's launches (the gfx11 pack) read and write, for shapes that a model file may have,
and that nothing of what a request left on the card gets into the next one's answer.  No GPU: TIEOPS is tieops on the wave32 emulator
(scripts/gpu/ops_gfx11.sh with emuamd.o; gpu/bm/kernels/gfx11/tests/hw/cosim.py).  test_edges.py and test_left.py are the same for NVIDIA.

  edges   a file of a shape by chance (its width, feed-forward width, heads, key heads, their width, layers, the matrices' types; the first ones are
          fixed: Qwen3-4B's and 8B's widths with other heads), a mode and a context, filled by a prompt and the tokens after it.
          No launch touches a byte outside what was asked for, writes into the kernels, or into what another one without a barrier
          between them reads or writes (cosim.py --edges); the weights and tables are written before the first request alone.
          What the engine refuses is counted
  left    prompts one after the other, the scratch written over before each pass and the caches before each prompt that keeps nothing (tieops,
          TIE_FILL; what is which stands in tests/security/card_memory.txt): the first logits of every token are the bytes that the prompt
          has alone with fresh memory.  Launches run whole, the head's first rows of them

  --seconds N   edges: new shapes until then (120)      --cases N     no more than N of them      --seed N   other ones
  --all         edges: the files with many heads, too, each in both modes (more than an hour of one CPU)
  --of KIND     edges: files of one kind alone: qwen3, qwen3.5 or mixtures
  --jobs N      at a time (the CPUs)                    --only edges|left
  --short N     each allocation counts as N bytes shorter: has to be found
  --guess 1     of "left" those with a layer that guesses alone
  --planted S   the memory that the site S of card_memory.txt asked for is written over, too: has to be found"""
import collections
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import test_left as left
import test_slots as t

TOP = t.TOP
sys.path.insert(0, os.path.join(TOP, "aarch64", "tests"))
import gen_gguf as g  # noqa: E402
import gen_moe_gguf  # noqa: E402

COSIM = [sys.executable, os.path.join(TOP, "gpu", "bm", "kernels", "gfx11", "tests", "hw", "cosim.py")]
GROUPS = 300                                            # of the head, 32 rows each; more than any other launch has here
Q4, Q6, Q8 = g.T_Q4_K, g.T_Q6_K, g.T_Q8_0
PROJ = ("attn_k.weight", "attn_q.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
# (the label before a place where the build for one request at a time asks for memory, and the one that the list has)
SITE = {"alloc_forms.fx": "alloc_forms.one", "alloc_forms.mk": "alloc_forms.state"}
MIX = {"q8_0": {}, "q4_k_m": dict({p: Q4 for p in PROJ}, **{"token_embd.weight": Q6}),
       "q4_k_m, by layer": dict({p: Q4 for p in PROJ}, **{k: Q6 for k in ("token_embd.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight")})}
Q5, Q35 = g.T_Q5_K, "qwen3.5, "                          # Gated DeltaNet and gated attention, an attention every second layer; the types, with a layer that guesses
GATED = ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight")
ENDS = {"token_embd.weight": Q4, "nextn.eh_proj.weight": Q4}
MIX.update({Q35 + "q4_k_m": dict({p: Q4 for p in PROJ + GATED}, **{p: Q8 for p in ("ssm_alpha.weight", "ssm_beta.weight")}, **{"ffn_down.weight": Q6, "attn_v.weight": Q6}, **ENDS),
            Q35 + "q4_k_s": dict({p: Q4 for p in PROJ}, **{p: Q5 for p in GATED + ("ffn_down.weight",)}, **{p: Q4 for p in ("ssm_alpha.weight", "ssm_beta.weight")}, **ENDS)})
Q36 = "a mixture, "                                      # the same with experts: a shape has their number and a token's behind it, its second number is one's width
MIX.update({Q36 + "q4_k and q5_k": Q5, Q36 + "q4_k and q6_k": Q6})
HEAD_35 = 512                                           # of its head's rows are made, and prompts are of tokens below that
CHOSEN = 102
# (width, feed-forward width, layers, heads, key heads, their width), the matrices' types, the context
FIXED = [((2560, 512, 1, 20, 4, 128), "q4_k_m", 65), ((2560, 256, 1, 2, 1, 128), "q4_k_m", 64), ((2560, 256, 1, 1, 1, 128), "q8_0", 64),
         ((4096, 256, 1, 32, 8, 128), "q4_k_m", 257), ((4096, 256, 1, 64, 1, 128), "q4_k_m", 64), ((2560, 9728, 1, 20, 4, 128), "q4_k_m", 17),
         ((256, 512, 2, 2, 1, 128), "q4_k_m, by layer", 1025), ((256, 512, 1, 2, 1, 128), "q8_0", 4096), ((256, 256, 1, 4, 2, 128), "q4_k_m", 512),
         ((2560, 512, 2, 16, 4, 256), Q35 + "q4_k_m", 65), ((256, 512, 2, 6, 1, 256), Q35 + "q4_k_s", 1025), ((32, 96, 1, 3, 3, 128), "q8_0", 513), ((256, 512, 1, 2, 1, 128), "q4_k_m", 8193),
         ((2048, 512, 2, 16, 2, 256, 64, 8), Q36 + "q4_k and q6_k", 65), ((512, 256, 2, 4, 2, 256, 256, 8), Q36 + "q4_k and q5_k", 513), ((512, 256, 2, 3, 1, 256, 4, 1), Q36 + "q4_k and q6_k", 1025)]
# a mixture whose experts are wider than half the model: a token's gate and up take more than the buffer behind them has, so no such file may start
WIDE = [((512, 512, 2, 4, 2, 256, 8, 4), Q36 + "q4_k and q6_k", 65)]
# many heads and a long context: what attention keeps for every head and every 512 positions, past its room's end and at it.  A quarter of an
# hour each, so the first in exact mode alone unless --all
HEADS = [((256, 256, 1, 256, 1, 128), "q4_k_m", 32768), ((256, 256, 1, 252, 1, 128), "q4_k_m", 32768), ((256, 256, 1, 256, 1, 128), "q4_k_m", 32256)]


def site_of(tie, at):
    name = left.site_name(tie, at)
    return SITE.get(name, name)


def kind_of(mix):
    return "mixtures" if mix.startswith(Q36) else "qwen3.5" if mix.startswith(Q35) else "qwen3"


def shape_of(r, of=""):
    """a shape by chance: some have what a kernel's rows or tiles don't divide"""
    mix = str(r.choice([x for x in MIX if of in ("", kind_of(x))]))
    step = 32 if mix == "q8_0" else 256
    pick = lambda *x: int(x[r.integers(len(x))])
    width = pick(step, 2 * step, 3 * step, 256, 512, 768, 1024, 1280, 2048, 2560, 4096)
    ff = pick(step, 3 * step, 5 * step, 256, 768, 1536, 2816)
    hd = pick(128, 128, 128, 128, 128, 128, 64, 256)          # (the pack has kernels for heads of 128 alone)
    kv = pick(1, 1, 2, 3, 4, 8)
    heads = kv * pick(1, 1, 2, 3, 4, 5, 8)
    if mix.startswith(Q36):
        # (an expert is at most half as wide as the model, or the pack has no kernel for it (moe_args.inc); and a matrix has 32 M weights at most: the emulator's
        # card has 4 GB, and as many files are looked at side by side as there are CPUs)
        width = max(width // 256, 2) * 256
        ff = min(max(ff // 256, 1), width // 512) * 256
        experts = pick(*(x for x in (4, 8, 10, 64, 100, 256) if x * ff * width <= 1 << 25))
        used = min(experts, pick(1, 2, 7, 8, 16))
        # (wide experts with a long context and many experts a token take the emulator hours: half an hour a file at most)
        return (width, ff, 2, heads, kv, 256, experts, used), mix, pick(*(x for x in (16, 33, 65, 257, 512, 1025) if x == 16 or x * used * ff * width <= 1 << 30))
    if mix.startswith(Q35):                             # (heads of 256, and the state that goes from token to token is as large whatever the context)
        return (max(width // 256, 1) * 256, max(ff // 256, 1) * 256, 2, heads, kv, 256), mix, pick(16, 33, 65, 257, 512, 1025)
    while step == 256 and hd * heads % 256:             # (a K type's rows are whole blocks of 256)
        heads *= 2
    return (width, ff, pick(1, 1, 2), heads, kv, hd), mix, pick(16, 33, 64, 65, 100, 128, 257, 512, 640, 1025, 2049)


@contextlib.contextmanager
def context(ctx):
    """the files written meanwhile say that they are for so many positions"""
    kv = g.kv
    g.kv = lambda key, ty, v: kv(key, ty, ctx if key.endswith(".context_length") else v)
    try:
        yield
    finally:
        g.kv = kv


def write_model(path, shape, mix, ctx, seed):
    if mix.startswith(Q36):
        with open(os.path.join(g.HERE, "qwen36_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        types = {"ffn_gate_exps.weight": Q4, "ffn_up_exps.weight": Q4, "ffn_down_exps.weight": MIX[mix]}
        with open(path, "wb") as f:
            f.write(gen_moe_gguf.build(np.random.default_rng(seed), tpl, dim=shape[0], F=shape[1], Fs=shape[1], layers=shape[2], heads=shape[3], kv_heads=shape[4], head_dim=shape[5], E=shape[6],
                                       used=shape[7], rot=64, hk=2, hv=4, interval=2, ab=(Q8, g.T_F32)[seed & 1], head=Q6, mtypes=types, mtp=1, ctx=2048))
        return
    if mix.startswith(Q35):
        with open(os.path.join(g.HERE, "qwen35_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        rng = np.random.default_rng(seed)
        with open(path, "wb") as f, context(ctx):
            f.write(g.build35(rng, tpl, shape=shape, vocab=g.vocabulary(rng, q35=True), mtypes=MIX[mix], interval=2, rot=64, lin_heads=4, key_heads=2,
                              head=Q6, mtp=1))
        return
    with context(ctx):
        with open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        blob = g.build(np.random.default_rng(seed), tpl, shape=shape, mtypes=MIX[mix])[0]
    with open(path, "wb") as f:
        f.write(blob)


def cosim(tie, args, d, env, flags):
    return subprocess.run(COSIM + flags + ["--", tie, *args], cwd=d, env=env, capture_output=True, text=True, errors="replace")


def why(said):
    """what a run said last, and what it did wrong"""
    x = said.strip().split("\n")
    return " / ".join([y[:300] for y in x if y.startswith("cosim: submit ")] or [y[:240] for y in x if not y.startswith(("cosim: ", "FILL ", "  "))][-2:])


def env_of(mode, ctx, **more):
    return dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="t", TIE_CACHED="1", **more)


def edges(tie, folder, k, shape, mix, ctx, mode, o):
    """-> state, line, what was looked at"""
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=folder) as d:
        try:
            write_model(d + "/m.gguf", shape, mix, ctx, k)
        except (ValueError, AssertionError, SystemExit) as e:
            return "not", "no such file can be made: %s" % str(e)[:80], {}
        with open(d + "/ids0", "w") as f:
            f.write(",".join(map(str, np.random.default_rng(k).integers(300, 150000, ctx - 3))))
        r = cosim(tie, [d + "/m.gguf", "again", "-:ids0", "3"], d, env_of(mode, ctx, TIE_FILL="?"),
                  ["--edges", d + "/seen", "--from", str(max(0, (ctx - 3 + 511) // 512 - 2))] + ["--short", str(o["--short"])] * bool(o["--short"]))
        told = [x for x in r.stderr.split("\n") if x.startswith("cosim: ") and "; the program's exit status " not in x]
        if told:
            return "FAIL", "\n      ".join(x[:300] for x in told[:3]), {}
        if r.returncode:
            line = why(r.stderr)
            # (only a file that the engine refuses at its start is one that it needn't run)
            return ("not" if r.returncode == 1 and "did not start" in r.stderr else "FAIL"), "status %d, %s" % (r.returncode, line[:240]), {}
        with open(d + "/seen") as f:
            seen = json.load(f)
        if seen["kernels"].get("k_argmax1", [0])[0] != 3:
            return "FAIL", "%s tokens chosen, not 3" % seen["kernels"].get("k_argmax1", [0])[0], {}
        at, kinds, sites = {m[4]: int(m[1]) for m in re.finditer(r"^FILL (\d+) (\d+) (\d+) (\d+)$", r.stderr, re.M)}, left.kinds(), {}
        for va, (size, end, who, late) in seen.pop("written").items():
            site = site_of(tie, at[va]) if va in at else "tieops"
            what = kinds.get(site, ["-"])[0]
            if what == "-" and va in at:
                return "FAIL", "%s: tests/security/card_memory.txt has no line for it" % site, {}
            if late and what in ("code", "weights", "table"):
                return "FAIL", "%s writes into %s (%s) while a request runs" % (who, site, what), {}
            if site not in sites or end * sites[site][0] > sites[site][1] * size:
                sites[site] = [size, end, who]
        seen["sites"] = sites
        return "ok", "%d launches, %d pairs side by side (%.0f s)" % (sum(x[0] for x in seen["kernels"].values()), seen["pairs"], time.time() - t0), seen


def after(tie, model, prompts, env, folder, rows=0, each=None):
    """[[the first logits of each token]] of prompts that come one after the other.  rows: so many of them, all that a head made at load has.
    each: where a layer guesses, how many choices there are for each prompt ([]: one prompt, however many); CHOSEN is always chosen, so a guess is
    right but where TIE_DRAFT_MISS makes it wrong"""
    with tempfile.TemporaryDirectory(dir=folder) as d:
        args = []
        for i, (ids, n) in enumerate(prompts):
            with open("%s/ids%d" % (d, i), "w") as f:
                f.write(",".join(map(str, ids)))
            args += ["-:ids%d" % i, str(n)]
        r = cosim(tie, [model, "again", *args], d, env, ["--max-groups", str(GROUPS), "--logits", d + "/z"] + ["--head-rows", str(rows)] * bool(rows) + ["--choose", str(CHOSEN)] * (each is not None))
        if r.returncode:
            raise RuntimeError(why(r.stderr))
        have = len(os.listdir(d + "/z"))
        each = [n for _, n in prompts] if each is None else each or [have]
        n = sum(each)
        if have != n:
            raise RuntimeError("%d answers, not %d" % (have, n))
        z, out = [np.fromfile("%s/z/%d.f32" % (d, i), np.float32)[:rows or None] for i in range(n)], []
        for n in each:
            out.append(z[:n])
            z = z[n:]
        return out


def kept_clean(tie, folder, k, shape, mix, mode, o, guess=False):
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=folder) as d:
        write_model(d + "/m.gguf", shape, mix, 512, k)
        q35 = mix.startswith(Q35)
        env, rows, ids = env_of(mode, 128, TIE_CHUNK="64"), HEAD_35 * q35, (3, HEAD_35) if q35 else (300, 150000)
        if guess:                                       # the layer behind the others guesses, always as many, and every third one is made wrong
            env.update(TIE_DRAFT="1", TIE_DRAFT_ROWS="4", TIE_DRAFT_MISS="3")
        with open(d + "/ids", "w") as f:
            f.write("300,301,302")
        r = cosim(tie, [d + "/m.gguf", "again", "-:ids", "1"], d, dict(env, TIE_FILL="?"), ["--max-groups", "1", "--head-rows", "1"])
        if r.returncode:
            return "FAIL", why(r.stderr), {}
        kinds, scratch, state = left.kinds(), set(), set()
        for m in re.finditer(r"^FILL (\d+) (\d+) (\d+) (\d+)$", r.stderr, re.M):
            site = site_of(tie, int(m[1]))
            if int(m[3]) & 3:
                continue
            if site not in kinds:
                return "FAIL", "%s asks for %s bytes of card memory, and tests/security/card_memory.txt has no line for it" % (site, m[2]), {}
            if guess and site in left.CARRIED and site != o["--planted"]:       # (a guess begins with the streams of the pass before it)
                state.add(m[1])
            elif kinds[site][0] == "scratch" or site == o["--planted"]:
                scratch.add(m[1])
            elif kinds[site][0] == "state":
                state.add(m[1])
        fill, rng = ",".join(sorted(scratch)) + "/" + ",".join(sorted(state)), np.random.default_rng(k)
        # (long, short, one token, longer than a pass and long enough for the tiles of 64 tokens, short; Qwen3.5's launches take the emulator longer)
        sizes = ((9, 5), (1, 3), (12, 4)) if guess else ((20, 2), (1, 2), (34, 1), (3, 1)) if q35 else ((20, 2), (3, 2), (1, 2), (70, 2), (9, 1))
        prompts = [([int(x) for x in rng.integers(*ids, n)], w) for n, w in sizes]
        try:
            alone = [after(tie, d + "/m.gguf", [p], env, d, rows, [] if guess else None)[0] for p in prompts]
            both = after(tie, d + "/m.gguf", prompts, dict(env, TIE_FILL=fill), d, rows, [len(x) for x in alone] if guess else None)
            if guess and sum(map(len, alone)) <= sum(n for _, n in prompts):
                return "FAIL", "nothing was guessed", {}
        except RuntimeError as x:
            return "FAIL", str(x), {}
    bad = [(i, j) for i, (a, b) in enumerate(zip(alone, both)) for j, (x, y) in enumerate(zip(a, b)) if not t.same(x, y)]
    dead = [i for i, a in enumerate(alone) if not all(np.isfinite(x).all() and x.any() for x in a)]
    if bad or dead:
        return "FAIL", "different from alone at (prompt, token) %s" % bad if bad else "no numbers for prompts %s" % dead, {}
    return "ok", "%d prompts, %d answers: the bytes each has alone (%.0f s)" % (len(prompts), sum(map(len, both)), time.time() - t0), {}


def main():
    a, o = sys.argv[1:], {"--seconds": 120, "--cases": 1 << 30, "--seed": 1, "--jobs": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 2, "--only": "edges,left", "--short": 0, "--planted": "", "--json": "", "--guess": 0, "--of": ""}
    every = "--all" in a
    a = [x for x in a if x != "--all"]
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 2 or o["--of"] not in ("", "qwen3", "qwen3.5", "mixtures"):
        sys.exit(__doc__)
    tie, folder = map(os.path.abspath, a)
    if not os.access(tie, os.X_OK):
        sys.exit("test_amd_left: no program %s" % tie)
    os.makedirs(folder, exist_ok=True)
    t0, bad = time.time(), 0
    planted = o["--short"] or o["--planted"]

    def judge(what, state, line):
        print("%-4s %s: %s" % (state, what, line), flush=True)
        return state == "FAIL"
    with ProcessPoolExecutor(o["--jobs"]) as pool:
        if "left" in o["--only"] and not o["--short"]:
            jobs = {}
            for k, (shape, mix) in enumerate([] if o["--guess"] else [((256, 512, 2, 2, 1, 128), "q4_k_m, by layer"), ((256, 512, 1, 2, 1, 128), "q8_0"), ((512, 256, 1, 4, 2, 128), "q4_k_m"),
                                              ((256, 512, 4, 2, 1, 256), Q35 + "q4_k_m"), ((512, 256, 2, 4, 2, 256), Q35 + "q4_k_s")]):
                for mode in ("exact", "fast"):
                    jobs[pool.submit(kept_clean, tie, folder, k, shape, mix, mode, o)] = "one after the other, %s %s, %s mode" % (shape, mix, mode)
            for mode in ("exact", "fast"):
                jobs[pool.submit(kept_clean, tie, folder, 9, (256, 512, 2, 2, 1, 256), Q35 + "q4_k_m", mode, o, True)] = "one after the other, with a layer that guesses, %s mode" % mode
            n = [judge(jobs[j], *j.result()[:2]) for j in as_completed(jobs)]
            bad += sum(n)
        if "edges" in o["--only"] and not o["--planted"]:
            count, kernels, sites, pairs, k, wait = collections.Counter(), {}, {}, 0, 0, {}
            rng = np.random.default_rng(o["--seed"])
            until = time.time() + o["--seconds"]
            fixed = [(*x, m) for x in (WIDE + FIXED if o["--of"] else FIXED + WIDE) for m in ("exact", "fast")]
            fixed = ([(*x, m) for x in HEADS for m in ("exact", "fast")] if every else [(*HEADS[0], "exact")]) + fixed      # (the long ones first)
            fixed, drawn = [x for x in fixed if o["--of"] in ("", kind_of(x[1]))], collections.Counter()
            while wait or k < o["--cases"] and (k < len(fixed) or time.time() < until):
                while len(wait) < o["--jobs"] and k < o["--cases"] and (k < len(fixed) or time.time() < until):
                    x = fixed[k] if k < len(fixed) else (*shape_of(rng, o["--of"]), ("exact", "fast")[k & 1])
                    wait[pool.submit(edges, tie, folder, k, *x, o)] = "edges %d, %s %s, a context of %d, %s mode" % (k, *x)
                    k += 1
                for j in [next(as_completed(wait))]:
                    state, line, seen = j.result()
                    if any("%s %s," % x[:2] in wait[j] for x in WIDE):
                        state, line = {"not": ("ok", "refused, as it should be"), "ok": ("FAIL", "the engine takes it")}.get(state, (state, line))
                    else:
                        drawn[state] += Q36 in wait[j]
                    bad += judge(wait.pop(j), state, line)
                    count[state] += 1
                    pairs += seen.get("pairs", 0)
                    for n, x in seen.get("kernels", {}).items():
                        was = kernels.get(n, [0, 0, 1 << 62])
                        kernels[n] = [was[0] + x[0], was[1] + x[1], min(was[2], x[2])]
                    for n, x in seen.get("sites", {}).items():
                        if n not in sites or x[1] * sites[n][0] > sites[n][1] * x[0]:
                            sites[n] = x
            print("edges: %d files: %d as they should be, %d refused, %d wrong; %d launches of %d kernels, %d groups of them run, %d pairs side by side" % (
                k, count["ok"], count["not"], count["FAIL"], sum(x[0] for x in kernels.values()), len(kernels), sum(x[1] for x in kernels.values()), pairs))
            for n, x in sorted(sites.items()):
                print("  %-26s written up to %d of the %d bytes asked for, by %s" % (n, x[1], x[0], x[2]))
            print("  kernels: " + " ".join(sorted(kernels)))
            print("edges: %d mixtures of experts, %d of them ran" % (sum(drawn.values()), drawn["ok"]))
            if not planted and sum(drawn.values()) > 3 and drawn["not"] * 4 > sum(drawn.values()):        # (refused files show nothing)
                print("edges: more than a quarter of the mixtures were refused")
                bad += 1
            if not planted and count["ok"] < len(fixed) // 2:
                print("edges: only %d files ran" % count["ok"])
                bad += 1
    if planted:
        print("test_amd_left: the planted fault: %s" % ("found" if bad else "NOT FOUND"))
        return int(not bad)
    print("test_amd_left: %s in %.0f s" % ("%d FAILED" % bad if bad else "ok", time.time() - t0))
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
