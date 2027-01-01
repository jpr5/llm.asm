#!/usr/bin/env python3
"""test_narrow.py TIEOPS --cpu DIR [--code TIEOPS86] [--only TEXT] [--jobs N] [--list] [--rows] -- the ops that keep a state from token to token
(DeltaNet, Mamba, Inkling's loop, Qwen4's streams and its indexer, steering, the look at a chunk's rows), in files whose heads, states and widths
are the least and the odd ones that the kernel packs' conditions let through.  test_rows.py calls a row of a pack by itself; these read what
other launches of the same text left, so here a whole small file runs on the emulator, and

  - every byte that a launch reads or writes is one that was asked for (TRACE_GUARD=1, replay.py --bounds)
  - exact mode's logits are the CPU's, bit for bit; fast mode's are as near as fast_prompts.py asks
  - a file that the engine refuses is named with its reason, and has to be one of REFUSED: a refusal says nothing about a row
  - each row of those ops is launched by a file here, in its family and mode, or stands in NOT_HERE with the reason

TIEOPS: tieops linked against the tracing NVRM with TRACE_DATA=1 TRACE_GUARD=1 (scripts/gpu/trace/link.sh, link120.sh); DIR has the CPU engines
asm-llm and asm-llm-qwen35.  scripts/gpu/test_narrow.sh makes them.  No GPU.  Needs python3 with numpy.  Exit status 1 when a case fails."""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "ref"), os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "tests", "steer")]
import gen_gguf as G  # noqa: E402
import kernel_test as K  # noqa: E402
import models_test as T  # noqa: E402
import steps_test as S  # noqa: E402

FAR = "of the logits' spread from the CPU's exact ones"
STATE = ("CONV_L2", "DELTA", "CONV_SSM", "SSM_SCAN", "SSM_NORM", "RES_MIX", "RES_CTL", "CONV_RES", "HEADS", "ATTN_REL", "QSA_INDEX", "PLE_ROWS", "PLE_MIX", "STEER", "FINITE")
# prompts: (tokens, tokens a chunk): one token by itself, few, more than 8, 16, 32, 64; each with a generated token behind it
PROMPTS = ((1, 128), (20, 9), (40, 128))
MORE = {"qwen35": ((24, 128),), "nemotron": ((80, 128),)}      # where a kernel changes there, too
PLAN_MEAN = 0x800                                               # (a plan's flag: it reads the mean of a stream's four copies)


def qwen35(seed=2, **kw):
    """a Qwen3.5 of two layers, one of each kind, with a Q4_K_M file's types (Q6_K for the head alone, so that both modes and a generated token read the same rows)"""
    names = ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate", "ssm_out", "ffn_gate", "ffn_up", "ffn_down")
    types = dict({n + ".weight": T.Q4K for n in names}, **{"token_embd.weight": T.Q6K})
    if kw["lin_heads"] % 2:                                     # (K-quants have blocks of 256)
        types["ssm_out.weight"] = T.Q8
    return G.build35(np.random.default_rng(seed), T.template("qwen35"), vocab=G.vocabulary(T.rng(11), q35=True), shape=(256, 256, 2, 1, 1, 256), rot=64, mtypes=types, **kw), None


def qwen4(**shape):
    """a Qwen4 of this shape with the types of Unsloth's UD-IQ4_XS, which both modes read"""
    return T.qwen4(shape=dict(dict(dim=512, layers=3, interval=3, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=64), **shape), table=T.IQ4NL, ffn_gate_exps=T.IQ4XS, ffn_up_exps=T.IQ4XS,
                   ffn_down_exps=T.Q4K, attn_qkv_gate=T.Q5K, hc_attn_up=T.Q6K, hc_ffn_up=T.Q6K, ple_key=T.BF16T, ple_value=T.BF16T, token_embd=T.Q5K, output=T.Q6K)


def cases():
    """{name: (family, make)}: make() -> the file, its table or None"""
    out = {}

    def add(fam, name, f):
        out["%s %s" % (fam, name)] = fam, f
    # value heads on key heads, of 128 each: the convolution's width is (2 key heads + value heads) 128
    for nv, nk in ((1, 1), (2, 1), (3, 1), (3, 3), (4, 2), (5, 5), (6, 2), (6, 3), (8, 8), (12, 4), (16, 16), (24, 8), (32, 16)):
        add("qwen35", "%d on %d" % (nv, nk), lambda seed=2, nv=nv, nk=nk: qwen35(seed, lin_heads=nv, key_heads=nk))
    # a state's heads: their width P, number H, the state's size N, groups G
    for P, H, N, g in ((32, 1, 16, 1), (32, 6, 16, 2), (32, 3, 16, 3), (64, 3, 32, 1), (64, 5, 64, 5), (96, 4, 16, 2), (128, 16, 128, 8), (256, 2, 128, 1), (256, 4, 16, 4),
                       (48, 4, 16, 2), (32, 4, 8, 2), (64, 40, 128, 8)):
        for dim in (256, 384) if (P, H) == (32, 6) else (256,):
            add("nemotron", "%d heads of %d, %d states, %d groups, %d wide" % (H, P, N, g, dim),
                lambda P=P, H=H, N=N, g=g, dim=dim: (T.nemotron(dim=dim, heads=2, kvh=1, hd=128, P=P, H=H, N=N, G=g), None))
    # a loop: its width, the rank of what steers it, heads on KV heads (the engine takes heads of 128 alone, by eights);
    # each token takes all experts, so that no rounding picks another one
    for dim, rank, nh, nkv in ((256, 16, 8, 2), (256, 64, 8, 4), (512, 80, 8, 8), (256, 256, 16, 2), (768, 128, 24, 8), (256, 48, 40, 8), (256, 32, 56, 8), (2304, 16, 8, 2), (2560, 64, 8, 2)):
        add("inkling", "%d wide, rank %d, %d heads on %d" % (dim, rank, nh, nkv),
            lambda dim=dim, rank=rank, nh=nh, nkv=nkv: (T.inkling(dim=dim, rank=rank, heads=nh, kvh=nkv, hd=128, ffn=128, layers=4, core=(2, 4), passes=2, window=6, extent=12, floor=8, q8_from=0, used=8), None))
    # steered streams
    for dim in (128, 256, 384, 512, 768, 1280):
        add("steer", "%d wide" % dim, lambda dim=dim: (T.qwen3(shape=(dim, 256, 2, 2, 1, 128)), None))
    add("steer", "128 wide, 128 in its FFN", lambda: (T.qwen3(shape=(128, 128, 2, 2, 1, 128)), None))
    add("steer", "qwen4", qwen4)
    for hv, hk in ((1, 1), (2, 1), (4, 2), (8, 8), (16, 8), (3, 3), (6, 2)):
        add("qwen4", "%d on %d" % (hv, hk), lambda hv=hv, hk=hk: qwen4(hv=hv, hk=hk))
    for dim, per, top, lr in ((256, 1, 64, 256), (768, 3, 64, 256), (1024, 4, 64, 256), (512, 2, 128, 512)):
        add("qwen4", "%d wide, %d rows an n-gram, %d cells, rank %d" % (dim, per, top, lr),
            lambda dim=dim, per=per, top=top, lr=lr: qwen4(dim=dim, per=per, top_k=top, lr=lr))
    # the indexer, which chooses among the cells of a text longer than its choice (exact mode's; in fast mode the context ends there)
    for top, ih in ((4, 4), (8, 4), (16, 4), (32, 4)):
        add("qwen4", "%d indexer heads, %d cells" % (ih, top), lambda top=top, ih=ih: qwen4(top_k=top, ih=ih))
    return out


# files here that no kernel runs, so that the engine has to refuse them: {the case's name, its mode or both: (the op that has no row, or the form that nobody makes, why)}
REFUSED = {
    "qwen35 1 on 1": ("MATMUL", "8-bit rows of 128 values, or a number of them that 256 doesn't divide: those of ssm_out"),
    "qwen35 3 on 1": ("MATMUL", "as 1 on 1"), "qwen35 5 on 5, exact": ("MATMUL", "as 1 on 1"), "qwen35 5 on 5, fast": ("DELTA", "key heads: a power of 2"),
    "qwen35 3 on 3, exact": ("MATMUL", "as 1 on 1"), "qwen35 3 on 3, fast": ("DELTA", "key heads: a power of 2"), "qwen35 6 on 3, fast": ("DELTA", "key heads: a power of 2"),
    "qwen4 1 on 1": ("MATMUL", "K-quants have blocks of 256"), "qwen4 3 on 3, exact": ("MATMUL", "as 1 on 1"), "qwen4 3 on 3, fast": ("DELTA", "key heads: a power of 2"),
    "qwen4 256 wide, 1 rows an n-gram, 64 cells, rank 256, exact": ("MOE_GLU", "IQ4_XS experts of 256 values"),
    "nemotron 3 heads of 32, 16 states, 3 groups, 256 wide": ("SSM_NORM", "groups: a power of 2"),
    "nemotron 5 heads of 64, 64 states, 5 groups, 256 wide": ("SSM_NORM", "groups: a power of 2"),
    "nemotron 4 heads of 32, 8 states, 2 groups, 256 wide": ("SSM_SCAN", "states: 16 to 128"),
    # (a token by itself has its kernels, two have none: looked at before the engine is ready, gpu/bm/runtime/ops/prompt_check.inc)
    "steer 128 wide, 128 in its FFN, fast": ("EMBED", "8-bit rows of 128 values out of the FFN's gate and up"),
    # (Blackwell's kernels alone)
    "sm120: nemotron 1 heads of 32, 16 states, 1 groups, 256 wide, exact": ("MATMUL", "8-bit rows of 32 values in a chunk"),
    "sm120: inkling 256 wide, rank 16, 8 heads on 2": ("RES_MIX", "Inkling 2 has no kernels there"),
    "sm120: steer 128 wide, fast": ("Q8E", "no kernel makes 8-bit rows of 128 values of a prompt's"), "sm120: steer 128 wide, 128 in its FFN, fast": ("Q8E", "as 128 wide"),
}
# {(kernel, a row of exact mode): why no file here launches it}
NO_INDEX = "a context that needs an index is cut to one that needs none, without an indexer of four heads and in fast mode"
NOT_HERE = {("k_q4_fill", True): NO_INDEX, ("k_q4_fill", False): NO_INDEX, ("k_x_iq", False): NO_INDEX}


class Pack:
    """a pack's table, read from the engine's file"""

    def __init__(self, engine):
        inc = open(os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "ops.inc")).read()
        D = {}
        for name, v in re.findall(r"^%define\s+(\w+)\s+([^;\n]+)", inc, re.M):
            try:
                D[name] = int(eval(re.sub(r"[A-Za-z_]\w*", lambda m: str(D[m[0]]) if not re.fullmatch(r"x[0-9a-fA-F]+", m[0]) else m[0], v.strip()).replace("/", "//"), {}))
            except Exception:                               # (macros, text)
                pass
        self.D, b = D, open(engine, "rb").read()
        syms = [x.split() for x in subprocess.run(["nm", engine], capture_output=True, text=True, check=True).stdout.split("\n") if len(x.split()) == 3]
        at = {n: int(a, 16) for a, _, n in syms}
        names = {}
        for a, t, n in syms:
            if n not in names.values():
                names.setdefault(int(a, 16), n)
        ph, n = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
        seg = [struct.unpack_from("<IIQQQQQQ", b, ph + 56 * i) for i in range(n)]
        off = lambda va: next(va - s[3] + s[2] for s in seg if s[0] == 1 and s[3] <= va < s[3] + s[5])
        ops = {v: k[3:] for k, v in D.items() if k.startswith("OP_")}
        self.rows, self.name = [], "sm120" if any(n == "r8_wy" for _, _, n in syms) else "sm86"
        for i, va in enumerate(range(at["pack_table"], at["pack_table_end"], D["PE_SIZE"])):
            g = lambda k, f="I": struct.unpack_from("<" + f, b, off(va) + D["PE_" + k])[0]
            self.rows.append(dict(i=i, op=ops.get(g("OP"), "?"), name=names.get(g("KERNEL", "Q"), "?"), fam=g("FAM"), mode=g("MODE"), pred=names.get(g("PRED", "Q"), "")))

    def why(self, r):
        """why a row isn't launched here, or None"""
        return NOT_HERE.get((r["name"], bool(r["mode"] & (self.D["PM_EXACT"] | self.D["PM_XTEST"]))))

    def of(self, fam, exact, launched):
        """the rows of the ops with a state whose kernel ran, in this family's file and mode"""
        D = self.D
        want = D["FAM_QWEN35" if fam.startswith("qwen") else "FAM_QWEN3"]
        bits = (D["PM_EXACT"] | D["PM_XTEST"]) if exact else ~(D["PM_EXACT"] | D["PM_XTEST"])
        return {r["i"] for r in self.rows if r["op"] in STATE and r["name"] in launched and (not r["fam"] or r["fam"] & want or r["fam"] == want) and r["mode"] & bits
                and (r["name"] != "q35_k_conv4_l2_fused" or (r["pred"] == "p_conv_ldx") == (fam == "qwen4"))}


def plan(blob):
    """a plan for a file of this width: two directions behind its first layer, one behind its second; of four copies of a stream, their mean"""
    _, tens = S.parse(blob)
    width = next(t[1][0] for t in tens if t[0] == "token_embd.weight")
    rng = np.random.default_rng(5)
    of = lambda n: [(1.25, 0.0, None, (rng.standard_normal(width) / np.sqrt(width)).astype(np.float32)) for _ in range(n)]
    return K.plan(width, {0: of(2), 1: of(1)}, PLAN_MEAN if any(t[0].startswith("blk.0.hc_") for t in tens) else 0)


def refused(a, full):
    """the op for want of which this pack refuses a case in a mode, or None"""
    return next((REFUSED[p + n][0] for p in (a.pack.name + ": ", "") for n in (full, full.rpartition(", ")[0]) if p + n in REFUSED), None)


def draws(a, name, fam, make, exact):
    """run(); Qwen3.5 in fast mode: a file that is too far off counts if another draw of its numbers is, too.  Fast mode's kernels for one token read
    a block's scale and sum in 16 bits, and the logits of some draws hang on that; a kernel that reads something else is off with each"""
    said, rows = run(a, name, fam, make, exact)
    far = [x for x in said if x[0] == "FAIL" and FAR in x[1]]
    if exact or fam != "qwen35" or not far or len(far) < sum(x[0] != "ok" for x in said):
        return said, rows
    more = [run(a, name, fam, lambda: make(seed), exact)[0] for seed in (3, 4)]
    return ([("ok", "two of three draws")], rows) if all(x == [("ok", "")] for x in more) else (said + more[0] + more[1], rows)


def run(a, name, fam, make, exact):
    """-> [(state, what)], the rows launched"""
    said, rows = [], set()
    with tempfile.TemporaryDirectory(dir=a.tmp) as d:
        blob, table = make()
        with open(d + "/m.gguf", "wb") as f:
            f.write(blob)
        env = dict(os.environ, TIE_MAX_SEQ="128", TIE_EXACT="t" if exact else "0", TIE_FAST="t")
        cpu = [os.path.join(a.cpu, "asm-llm-qwen35" if fam.startswith("qwen") or name == "steer qwen4" else "asm-llm"), "-m", "m.gguf", "-c", "128", "-t", "2", "-n", "1"]
        if table:
            with open(d + "/ple", "wb") as f:
                f.write(table)
            env["TIE_PLE_PATH"] = d + "/ple"
            cpu += ["--ple", "ple"]
        if fam == "steer":
            with open(d + "/plan", "wb") as f:
                f.write(plan(blob))
            env["TIE_STEER_PLAN"] = d + "/plan"
            cpu += ["--steer", "plan"]
        for n, chunk in PROMPTS + MORE.get(fam, ()):
            what = "%d tokens%s" % (n, " in chunks of %d" % chunk if chunk < n else "")
            ids = [300 + 37 * i % 700 for i in range(n)]
            with open(d + "/ids", "w") as f:
                f.write(",".join(map(str, ids)))
            r = subprocess.run([a.tieops, "m.gguf", "ids", "ids", "2"], cwd=d, env=dict(env, TIE_CHUNK=str(chunk)), capture_output=True, text=True, errors="replace")
            if r.returncode:
                why = [x for x in r.stderr.strip().split("\n") if x and "engine did not start" not in x]
                if r.returncode != 1 or "did not run" in r.stderr:   # (a file that no kernel runs is refused at its load, not in a request)
                    return [("FAIL", "%s: status %d: %s" % (what, r.returncode, " / ".join(why[-2:])[:300]))], rows
                return [("refused", " / ".join(why[-2:-1] or why)[:200])], rows
            tool = [sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), a.tieops, "trace.bin", *(["--code", a.code] if a.code else [])]
            p = subprocess.run(tool + ["--names", "--stop-at-argmax", "2"], cwd=d, capture_output=True, text=True, errors="replace")
            rows |= a.pack.of("qwen4" if name == "steer qwen4" else fam, exact, {x.split(" ")[0] for x in p.stdout.split("\n") if x})
            p = subprocess.run(tool + ["--bounds", "--ids", "ids", "--made", "made", "--head-ctas", "64", "--stop-at-argmax", "2", "--logits", "gpu"], cwd=d, capture_output=True, text=True, errors="replace")
            told = [x for x in p.stdout.split("\n") if "outside" in x]
            if p.returncode or told:
                said.append(("FAIL", "%s: %s" % (what, " / ".join(told[:2]) or (p.stdout + p.stderr).strip()[-300:])))
                continue
            for k in (0, 1):                                    # (the generated token is id 0, the tracing NVRM's answer)
                got, ref = np.fromfile(d + ("/gpu.1" if k == 0 else "/gpu"), np.float32)[:64], {}
                for mode in ("--exact",) if exact else ("--exact", "--fast"):
                    c = subprocess.run(cpu + ["--tokens", ",".join(map(str, ids + [0] * k)), mode, "--dump-logits", "cpu"], cwd=d, capture_output=True, text=True, errors="replace")
                    if c.returncode:
                        return [("FAIL", "the CPU engine: " + (c.stdout + c.stderr).strip()[-200:])], rows
                    ref[mode] = np.fromfile(d + "/cpu", np.float32)
                c = ref["--exact"]
                text = what + (", the token behind them" if k else "")
                if exact:
                    if not np.array_equal(got.view(np.uint32), c[:64].view(np.uint32)):
                        said.append(("FAIL", "%s: %d of 64 logits aren't the CPU's, by up to %.3g" % (text, (got != c[:64]).sum(), np.abs(got - c[:64]).max())))
                    continue
                spread = float(c.max() - c.min())
                # (fast_prompts.py: a token by itself goes to kernels that round more)
                e, own = (float(np.abs(x - c[:64]).max()) / spread for x in (got, ref["--fast"][:64]))
                limit = max(0.005 * (6 if k or n == 1 else 1), 8 * max(own, 2e-3))
                if not (np.isfinite(got).all() and got.any() and e <= limit):
                    said.append(("FAIL", "%s: %.4f %s; %.4f is let through (the CPU's fast mode: %.4f)" % (text, e, FAR, limit, own)))
    if refused(a, "%s, %s" % (name, "exact" if exact else "fast")):
        said.append(("FAIL", "it ran: take it out of REFUSED"))
    return said or [("ok", "")], rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tieops", type=os.path.abspath)
    p.add_argument("--cpu", type=os.path.abspath, default=os.path.join(ROOT, "build"))
    p.add_argument("--code", type=os.path.abspath)
    p.add_argument("--only", default="", help="cases with this in their names (_ for a space)")
    p.add_argument("--mode", default="", help="exact or fast alone")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    a.tmp, a.pack = None, Pack(a.tieops)

    def one(x):
        try:
            return draws(a, *x)
        except Exception as e:                                  # (the test's own)
            return [("FAIL", "no result: %r" % e)], set()
    todo = [(n, f, make, m == "exact") for n, (f, make) in cases().items() if a.only.replace("_", " ") in n for m in ("exact", "fast") if a.mode in m and not (m == "fast" and "indexer" in n) and
            (f != "inkling" or a.pack.name == "sm86" or "sm120: " + n in REFUSED)]
    if a.list:
        return print("\n".join("%s, %s" % (n, "exact" if x else "fast") for n, _, _, x in todo))
    count, seen, why = {}, set(), {}
    with ThreadPoolExecutor(a.jobs) as pool:
        going = {pool.submit(one, x): x for x in todo}
        for done in as_completed(going):
            (name, fam, _, exact), (said, rows) = going[done], done.result()
            seen |= rows
            for state, text in said:
                if state == "refused":
                    full = "%s, %s" % (name, "exact" if exact else "fast")
                    op = refused(a, full)
                    if not op or not re.search("ops_err 0x%06X0[23]" % a.pack.D["OP_" + op if "OP_" + op in a.pack.D else "FMT_" + op], text):
                        state = "REFUSED"                       # (nobody has said that it is one)
                    why.setdefault(text, []).append(full)
                count[state] = count.get(state, 0) + 1
                print("%-8s %s, %s%s" % (state, name, "exact" if exact else "fast", ": " + text if text else ""), flush=True)
    for text, names in why.items():
        print("refused: %d files: %s" % (len(names), text))
    mine = [r for r in a.pack.rows if r["op"] in STATE]
    missing = [r for r in mine if r["i"] not in seen and not a.pack.why(r)]
    print("rows launched: " + " ".join(str(r["i"]) for r in mine if r["i"] in seen))
    for r in mine:
        if r["i"] not in seen:
            print("row %3d %-10s %-34s not launched%s" % (r["i"], r["op"], r["name"], ": " + a.pack.why(r) if a.pack.why(r) else ""))
    print("narrow: %s; %d of %d rows launched" % (", ".join("%d %s" % (v, k) for k, v in sorted(count.items())), len(mine) - len([r for r in mine if r["i"] not in seen]), len(mine)))
    return int(bool(count.get("FAIL") or count.get("REFUSED") or not count.get("ok") or missing and not a.only and not a.mode))


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
