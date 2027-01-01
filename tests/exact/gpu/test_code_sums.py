#!/usr/bin/env python3
"""test_code_sums.py -- the sum that lies beside a block's 8-bit codes is the sum of those codes, in every engine

A product with a Q4_K, Q5_K or Q4_1 matrix is d * sum(codes * weights) - min * s, two large terms that nearly cancel.  The codes are the rounded row;
s has to be the same row's sum.  Upstream's kernels for one token took it from the floats before the rounding, cut to 11 bits on top: each such product
was off by several times what the rounding itself takes, in fast mode and only in written tokens.

code_sums.tsv has a row for each engine and small file: the kernels that make such rows for a written token (FMT_Q8_1: codes, and {d, s / 8} a block), and
this test runs the launches on the SASS emulator and looks at what each of them left in memory: s / 8 = fl(fl(d sum(codes)) / 8), bit for bit.  Red, too:
a kernel of the table that never ran; a row of a built pack whose output is FMT_Q8_1 and whose kernel, or what its writer starts, isn't in the table; an
engine's own place for the sum (the rows with `source`: the rows whose bytes other tests hold against the contract) that is gone.
With --planted the first row's quantizer is upstream's own of before: it has to be found.

  test_code_sums.py [--planted] [ENGINE ..]     (scripts/gpu/test_code_sums.sh makes the files and the packs first)"""
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FILES = os.path.join(ROOT, "build", "gpu", "code_sums")
Q8_1, OUT_FMT, KERNEL, SIZE = 2, 12, 24, 96                  # ops.inc: FMT_Q8_1, PE_OUT_FMT, PE_KERNEL, PE_SIZE

# upstream's k_quant_q8_1_vec from the row's address on: the sum of the floats, and it and the scale in FP16
OLD = """
    S_FMAX_ABS_R        R16, RZ, R14, CTRL_WAIT(1, 1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R18, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R19, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R18, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R19, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FMUL_I            R12, R16, 0x3c010204, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R11, R17, R12, CTRL_ALU(6)
    S_F16_TO_F32_H0     R12, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R13, R11, CTRL_ALU(6)
    S_FMUL_I            R13, R13, 0x3e000000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R20, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R6, 0, R12, CTRL_ALU(1), PRED_P1
    S_FMUL_I            R20, R20, 0x42fe0000, CTRL_WAIT(4, 6)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R14, R14, R20, CTRL_ALU(6)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R4, 0, R14, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
"""


def table():
    for line in open(os.path.join(HERE, "code_sums.tsv")):
        if line.strip() and line[0] != "#":
            f = line.rstrip("\n").split("\t") + [""]
            yield dict(zip(("engine", "how", "file", "kernels", "rows"), f))


def spans(words):
    """word numbers -> (first, how many) of each stretch"""
    a = np.unique(words)
    return [(int(p[0]), len(p)) for p in np.split(a, np.nonzero(np.diff(a) > 1)[0] + 1)] if len(a) else []


def rows_in(mem, words):
    """(how far off the sums are at the worst, the block count, where the codes and the sums are) of the best reading of what a launch wrote as such a row; None: it wrote nothing of that shape"""
    s = spans(words)
    at = [(v, n) for v, n in s] + [(v + 4 * n // 5, n // 5) for v, n in s if n % 5 == 0] + [(v, 4 * n // 5) for v, n in s if n % 5 == 0]
    best = None
    for q, n in at:
        for d, m in at:
            if 4 * m != n or n % 16 or q <= d < q + n:         # (n words of codes, 32 a block; m of {d, s / 8})
                continue
            code, ds = mem.get(4 * q, np.int8, 4 * n), mem.get(4 * d, np.float32, m).reshape(-1, 2)
            if not np.isfinite(ds).all() or (ds[:, 0] < 0).any() or not (ds[:, 0] > 0).any() or np.abs(code.astype(int)).max() != 127:
                continue
            for c in (code.reshape(-1, 32), code.reshape(-1, 8, 2, 4).transpose(0, 2, 1, 3).reshape(-1, 32)):    # as they come, or a pair of blocks' words in turn
                live = ds[:, 0] > 0
                if not (np.abs(c[live].astype(int)).max(1) == 127).all():
                    continue
                want = (ds[:, 0] * c.sum(1, dtype=np.int64).astype(np.float32)) * np.float32(0.125)
                off = float((np.abs(ds[:, 1] - want) / (ds[:, 0] * 127)).max())
                if best is None or off < best[0]:
                    best = off, len(ds), 4 * int(q), 4 * int(d)
    return best


def ran(engine, code, model, arch):
    """the launches of a prompt and one written token -> {kernel: [(off, blocks) or None, ..]}, of the written token's alone.  In a process of its own: the
    emulator is one card's from its import on"""
    os.environ["XEMU_ARCH" if arch == "sm70" else "XEMU_SCHED"] = {"sm70": "sm70", "sm120": "sm120"}.get(arch, "")
    if arch == "sm86":
        del os.environ["XEMU_SCHED"]
    sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
    import replay as R
    real, got = R.run_launch, []

    def launch(k, jobs, order, mem, beside=None, log=False, kind=None, **how):
        out = real(k, jobs, order, mem, beside, True, kind, **how)
        got.append((kind, rows_in(mem, np.concatenate([R.words(v, n) for v, n, _ in out[0]])) if out[0] else None))
        return out if log else ([], out[1])
    R.run_launch = launch
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        with open("ids", "w") as f:
            f.write("300,329,358")
        subprocess.run([engine, model, "ids", "ids", "2"], check=True, capture_output=True, env=dict(os.environ, TIE_MAX_SEQ="64", TIE_LANES="0", TIE_EXACT="0", TIE_FAST="t"))
        sys.argv = ["replay", engine, "trace.bin", "--ids", "ids", "--head-ctas", "2", "--stop-at-argmax", "2", *(["--code", code] if code else [])]
        out, sys.stdout = sys.stdout, open(os.devnull, "w")
        try:
            R.run()
        finally:
            sys.stdout = out
        os.chdir(ROOT)
    at, names = {}, {}
    for line in subprocess.run(["nm", engine], capture_output=True, text=True, check=True).stdout.split("\n"):
        p = line.split()
        if len(p) == 3 and re.match(r"(q35_|ma_)?k_\w+$", p[2]):
            at[p[2]] = p[0]
            names[p[0]] = p[2]
        elif len(p) == 3 and "." not in p[2]:               # (a label of the sources at a kernel's address)
            at[p[2]] = p[0]
    n = [i for i, (k, _) in enumerate(got) if "embed" in k]
    res = {}
    for k, r in got[n[-1]:]:
        res.setdefault(names.get(at.get(k), k), []).append(r)
    return res


def makers(tieops):
    """the kernels of a built pack's rows that give FMT_Q8_1"""
    sys.path.insert(0, HERE)
    import test_packregs as P
    p, names = P.Program(tieops), {}
    for s, a in p.syms.items():
        names.setdefault(a, []).append(s)
    for r in range(p.at(p.syms["pack_table"]), p.at(p.syms["pack_table_end"]), SIZE):
        fmt, = struct.unpack_from("<I", p.b, r + OUT_FMT)
        if (fmt | fmt >> 8) & Q8_1:
            k, = struct.unpack_from("<Q", p.b, r + KERNEL)
            yield names.get(k, ["?"])


def planted(engine, out):
    """ENGINE with upstream's old steps in k_quant_q8_1_vec, behind its loads"""
    import cut
    with open(engine, "rb") as f:
        b = bytearray(f.read())
    e = cut.Elf(engine)
    v, sec = next((v, s) for n, v, s, _, _ in e.syms if n == "k_quant_q8_1_vec")
    a = e.secs[sec][4] + v - e.secs[sec][3]
    z = a + min(x - v for n, x, s, _, _ in e.syms if n and "." not in n and s == sec and x > v)
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/k.asm", "w") as f:
            f.write('bits 64\n%include "sass_sm86.inc"\n' + OLD)
        subprocess.run(["nasm", "-f", "bin", "-I", os.path.join(ROOT, "00-engine/kernels/sm86/dense") + "/", "-o", d + "/k", d + "/k.asm"], check=True)
        old = open(d + "/k", "rb").read()
        with open(d + "/k.asm", "w") as f:
            f.write('bits 64\n%include "sass_sm86.inc"\n    S_FMAX_ABS_R        R16, RZ, R14, CTRL_WAIT(1, 6)\n')
        subprocess.run(["nasm", "-f", "bin", "-I", os.path.join(ROOT, "00-engine/kernels/sm86/dense") + "/", "-o", d + "/k", d + "/k.asm"], check=True)
        i = b.find(open(d + "/k", "rb").read()[:16], a, z)
    if i < 0 or i + len(old) > z:
        sys.exit("planted: k_quant_q8_1_vec isn't as this test knows it")
    b[i:i + len(old)] = old
    with open(out, "wb") as f:
        f.write(b)
    os.chmod(out, 0o755)


def main():
    plant_it = "--planted" in sys.argv
    asked = [a for a in sys.argv[1:] if a[0] != "-"]
    if asked[:1] == ["_ran"]:
        print(repr(ran(*asked[1:2], None if asked[2] == "none" else asked[2], *asked[3:])))
        return 0
    sys.path[:0] = [HERE, os.path.join(ROOT, "scripts", "gpu")]
    bad, all_rows = 0, list(table())

    def say(ok, text):
        nonlocal bad
        bad += not ok
        print("%s %s" % ("ok  " if ok else "FAIL", text), flush=True)
    rows = [r for r in all_rows if (not asked or r["engine"] in asked)]
    for n, r in enumerate(rows):
        if r["how"] == "source":                            # FILE holds the lines that make the sum; the test after it holds their bytes against the contract
            path, _, test = r["file"].partition(" ")
            text = open(os.path.join(ROOT, path), encoding="utf-8").read()
            miss = [k for k in r["kernels"].split(" | ") if k not in text]
            say(not miss and all(os.path.exists(os.path.join(ROOT, t)) for t in test.split()), "%s: %s%s" % (r["engine"], path, " has no more: " + ", ".join(miss) if miss else ", held against the contract by " + test))
            continue
        engine, _, code = r["how"].partition(" ")
        engine, some, want = os.path.join(ROOT, engine), r["kernels"].split(), r["kernels"].replace("?", "").split()
        if plant_it:
            if n:
                break
            planted(engine, os.path.join(FILES, "planted.sums"))
            engine = os.path.join(FILES, "planted.sums")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_ran", engine, os.path.join(ROOT, code) if code else "none", os.path.join(FILES, r["file"] + ".gguf"), r["engine"].split()[0]], capture_output=True, text=True)
        if p.returncode:
            say(False, "%s, %s: %s" % (r["engine"], r["file"], p.stderr[-400:]))
            continue
        got = eval(p.stdout.strip().split("\n")[-1], {"inf": float("inf"), "nan": float("nan")})
        for k in want:
            seen = got.get(k, [])
            off = [x for x in seen if x]
            ok = bool(off) and (len(off) == len(seen) or k + "?" in some) and max(x[0] for x in off) == 0
            if plant_it and k == "k_quant_q8_1_vec":
                say(not ok, "planted: k_quant_q8_1_vec with the floats' sums is found")
                continue
            say(ok, "%s, %s, %s: %d launches for a written token, %d of them with such a row%s" % (
                r["engine"], r["file"], k, len(seen), len(off), ", %d blocks, the sums at most %.1e of a block's largest value off" % (sum(x[1] for x in off), max(x[0] for x in off)) if off else ""))
        other = sorted(k for k, v in got.items() if any(v) and k not in want)
        say(not other, "%s, %s: no other kernel writes such rows%s" % (r["engine"], r["file"], ": " + ", ".join(other) if other else ""))
    known = {k for r in all_rows if r["how"] != "source" for k in (r["kernels"].replace("?", "") + " " + r["rows"]).split()}
    for pack in {r["how"].split()[0] for r in rows if r["how"] != "source"} if not plant_it else ():
        path = os.path.join(ROOT, "build", "gpu", {"86": "ops", "20": "ops_sm120", "70": "ops_sm70"}[pack[-2:]], "tieops")
        miss = {n[0] for n in makers(path) if not known & set(n)}
        say(not miss, "%s: every row that gives FMT_Q8_1 has its kernel in the table%s" % (os.path.relpath(path, ROOT), ": not " + ", ".join(sorted(miss)) if miss else ""))
    print("test_code_sums: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
