#!/usr/bin/env python3
"""plant.py -- shows that the exact-contract suite catches contract breaks.

Each plant is one deliberate violation of docs/EXACT.md made in a throwaway
copy of the sources (Makefile, shared/, aarch64/, tests/): a reassociated
block sum, a fused multiply-add split into a multiply and an add, another
lane-reduction tree, flush-to-zero, an approximate reciprocal square root, a
rounding point moved. The copy's kernels are rebuilt and
`make test-exact-contract-<arch>` must fail; the unplanted copy must pass.
Plants with `models` build the engine and run those cases of models_test.py.

  plant.py --arch x86_64|aarch64 [--only ID,ID] [--keep]

Plants marked `needs` run only where the CPU has that path (AVX-512 VNNI);
elsewhere every variant that would run them is skipped and the plant is
reported as not run. Python 3 standard library only.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile

PLANTS = [
    # ---- arm64 ------------------------------------------------------------
    dict(id="a64-q6i-reassoc", arch="aarch64",
         what="Q6_K 4-row copy kernel (q6i_range): F folded as (F0+F2)+(F1+F3)",
         file="aarch64/q6k.inc",
         old="        fadd    v24.4s, v24.4s, v25.4s\n        fadd    v26.4s, v26.4s, v27.4s\n"
             "        fadd    v24.4s, v24.4s, v26.4s\n        movi    v25.2d, #0\n",
         new="        fadd    v24.4s, v24.4s, v26.4s\n        fadd    v25.4s, v25.4s, v27.4s\n"
             "        fadd    v24.4s, v24.4s, v25.4s\n        movi    v25.2d, #0\n",
         groups="mv_q6_k,mm_q6_k"),
    dict(id="a64-portable-q6dot", arch="aarch64",
         what="ARMv8.0 build's Q6_K rows (Q6DOT0): the upper 8 code bytes of a sub-block dropped",
         file="aarch64/q6k.inc",
         old="        smull2  v22.8h, v14.16b, v22.16b\n",
         new="        movi    v22.2d, #0\n",
         groups="mv_q6_k"),
    dict(id="a64-q8-unfused", arch="aarch64",
         what="Q8_0 A5 row kernels (ADDP4): F += float(T) * s as fmul + fadd instead of one fmla",
         file="aarch64/matmul.s",
         old="        scvtf   v\\t0\\().4s, v\\t0\\().4s\n        fmla    v\\f\\().4s, v\\t0\\().4s, v\\s\\().4s\n.endm",
         new="        scvtf   v\\t0\\().4s, v\\t0\\().4s\n        fmul    v\\t0\\().4s, v\\t0\\().4s, v\\s\\().4s\n"
             "        fadd    v\\f\\().4s, v\\f\\().4s, v\\t0\\().4s\n.endm",
         groups="mv_q8_0,mm_q8_0"),
    dict(id="a64-dot-lanetree", arch="aarch64",
         what="attention dot (dot_f32_avx2): 8 lanes reduced as a 4-lane pairwise tree "
              "((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)) instead of lo+hi first",
         file="aarch64/matmul.s",
         old="        fadd    v16.4s, v16.4s, v17.4s          // xmm0 = lo + hi\n"
             "        faddp   v16.4s, v16.4s, v16.4s          // vhaddps\n"
             "        faddp   s0, v16.2s                      // vhaddps -> lane 0\n",
         new="        faddp   v16.4s, v16.4s, v17.4s\n        faddp   v16.4s, v16.4s, v16.4s\n"
             "        faddp   s0, v16.2s\n",
         groups="elem"),
    dict(id="a64-ftz", arch="aarch64",
         what="flush-to-zero on (FPCR.FZ) for every kernel",
         file="tests/exact/drv/kx_a64.s",
         old="_start:\n", new="_start:\n        mrs     x9, fpcr\n        orr     x9, x9, #(1 << 24)\n        msr     fpcr, x9\n",
         groups="subnormal,rmsnorm,elem"),      # (with tie-exact/0.2 the products have no subnormals)
    dict(id="a64-quant-div", arch="aarch64",
         what="activation scale xs = m / 127 (a division) instead of m * fl(1/127)",
         file="aarch64/matmul.s",
         old="        fmul    s18, s16, s25                   // scale_x = max_abs * (1/127)\n",
         new="        fdiv    s18, s16, s26\n",
         groups="quant,mv_q8_0"),
    # ---- x86-64 -----------------------------------------------------------
    dict(id="x86-q8-reassoc", arch="x86_64",
         what="Q8_0 AVX2 rows (ROWDOT_A5): F folded as (F0+F2)+(F1+F3)",
         file="shared/matmul.asm",
         old="    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3\n",
         new="    vpermilps xmm0, xmm10, 0xD8\n    vhaddps xmm0, xmm0, xmm0\n",
         groups="mv_q8_0,mm_q8_0"),
    dict(id="x86-q8-unfused", arch="x86_64",
         what="Q8_0 AVX2 rows (ROWDOT_A5): F += float(T) * s as vmulps + vaddps",
         file="shared/matmul.asm",
         old="    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs\n    vfmadd231ps xmm10, xmm0, xmm2\n",
         new="    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs\n    vmulps  xmm0, xmm0, xmm2\n    vaddps  xmm10, xmm10, xmm0\n",
         groups="mv_q8_0,mm_q8_0"),
    dict(id="x86-dot-lanetree", arch="x86_64",
         what="attention dot (dot_f32_avx2): accumulators added ((a0+a1)+a2)+a3",
         file="shared/matmul.asm",
         old="    vaddps  ymm0, ymm0, ymm1\n    vaddps  ymm2, ymm2, ymm3\n    vaddps  ymm0, ymm0, ymm2\n"
             "    vextractf128 xmm1, ymm0, 1\n    vaddps  xmm0, xmm0, xmm1\n    vhaddps xmm0, xmm0, xmm0\n"
             "    vhaddps xmm0, xmm0, xmm0\n    ret\n",
         new="    vaddps  ymm0, ymm0, ymm1\n    vaddps  ymm0, ymm0, ymm2\n    vaddps  ymm0, ymm0, ymm3\n"
             "    vextractf128 xmm1, ymm0, 1\n    vaddps  xmm0, xmm0, xmm1\n    vhaddps xmm0, xmm0, xmm0\n"
             "    vhaddps xmm0, xmm0, xmm0\n    ret\n",
         groups="elem"),
    dict(id="x86-rsqrt", arch="x86_64",
         what="rmsnorm: 1/sqrt by vrsqrtss (approximate) instead of sqrt then divide",
         file="shared/math.asm",
         old="    vsqrtss xmm1, xmm1, xmm1            ; rms\n    vmovss  xmm2, [rel f_one]\n"
             "    vdivss  xmm1, xmm2, xmm1            ; inv_rms = 1.0 / rms\n",
         new="    vrsqrtss xmm1, xmm1, xmm1\n",
         groups="rmsnorm"),
    dict(id="x86-ftz-daz", arch="x86_64",
         what="flush-to-zero and denormals-are-zero on (MXCSR) for every kernel",
         file="tests/exact/drv/kx_x86.asm",
         old="_start:\n    and     rsp, -16\n",
         new="_start:\n    and     rsp, -16\n    sub     rsp, 16\n    stmxcsr [rsp]\n    or      dword [rsp], 0x8040\n"
             "    ldmxcsr [rsp]\n    add     rsp, 16\n",
         groups="subnormal,rmsnorm,elem"),      # (with tie-exact/0.2 the products have no subnormals)
    dict(id="x86-q4k8-gorder", arch="x86_64",
         what="Q4_K AVX2 prompt chunks, rows in lanes (q4k8_batch): the min term "
              "folded as ((G0+G2)+(G1+G3)) instead of ((G0+G1)+(G2+G3))",
         file="shared/matmul_q4k8.inc",
         old="    vaddps      ymm2, ymm2, [r10 + Q4K8_MIN_G + Q4K8_AS]\n"
             "    vmovaps     ymm3, [r10 + Q4K8_MIN_G + 2 * Q4K8_AS]\n"
             "    vaddps      ymm3, ymm3, [r10 + Q4K8_MIN_G + 3 * Q4K8_AS]\n",
         new="    vaddps      ymm2, ymm2, [r10 + Q4K8_MIN_G + 2 * Q4K8_AS]\n"
             "    vmovaps     ymm3, [r10 + Q4K8_MIN_G + Q4K8_AS]\n"
             "    vaddps      ymm3, ymm3, [r10 + Q4K8_MIN_G + 3 * Q4K8_AS]\n",
         groups="mm_q4_k"),
    dict(id="x86-q6v-reassoc", arch="x86_64", needs="avx512vnni",
         what="Q6_K AVX-512 VNNI rows (q6v_range): F folded as (F0+F2)+(F1+F3)",
         file="shared/matmul_q6k.inc",
         old="    vhaddps xmm0, xmm10, xmm10          ; F0 + F1, F2 + F3\n",
         new="    vpermilps xmm0, xmm10, 0xD8\n    vhaddps xmm0, xmm0, xmm0\n",
         groups="mv_q6_k,mm_q6_k"),
    # ---- whole models (models: the cases of models_test.py) ----------------------
    dict(id="x86-pairs-fused", arch="x86_64", models="llama-f16",
         what="RoPE on pairs (rope_pairs): a c - b s with the second product fused",
         file="shared/arch.asm",
         old="    vmulps  xmm7, xmm3, xmm5            ; b s\n    vsubps  xmm6, xmm6, xmm7\n",
         new="    vfnmadd231ps xmm6, xmm3, xmm5\n"),
    dict(id="x86-merge-order", arch="x86_64", models="llama-f32",
         what="attention over several chunks (ga_merge): the scores' maximum over the chunks taken from the first alone",
         file="shared/transformer.asm",
         old="    vmaxss  xmm9, xmm9, [rdx + rbp]\n    add     rdx, r14\n    inc     rcx\n    jmp     .m_lp\n",
         new="    add     rdx, r14\n    inc     rcx\n    jmp     .m_lp\n"),
    dict(id="x86-experts-rank", arch="x86_64", models="nemotron-moe",
         what="Nemotron's experts (nme_tail): added in rank order, not by id",
         file="shared/nemoe.inc",
         old="    cmp     [r9 + rax*4], edx\n    jbe     .ord_put\n",
         new="    jmp     .ord_put\n"),
    dict(id="x86-q4comb-fused", arch="x86_64", models="qwen4",
         what="Qwen4's residual streams (q4_comb): res + w o fused",
         file="shared/qwen4.inc",
         old="    vmulps  ymm0, ymm2, [rsi + rax]\n    vaddps  ymm1, ymm0, [rdi + rax]\n",
         new="    vmovups ymm1, [rdi + rax]\n    vfmadd231ps ymm1, ymm2, [rsi + rax]\n"),
    dict(id="a64-pairs-fused", arch="aarch64", models="llama-f16",
         what="RoPE on pairs (rope_pairs): a c - b s with the second product fused",
         file="aarch64/arch.s",
         old="        fmul    v6.4s, v1.4s, v3.4s\n        fsub    v4.4s, v4.4s, v6.4s\n",
         new="        fmls    v4.4s, v1.4s, v3.4s\n"),
    dict(id="a64-q4comb-fused", arch="aarch64", models="qwen4",
         what="Qwen4's residual streams (q4_comb): res + w o fused",
         file="aarch64/qwen4.inc",
         old="        fmul    v0.4s, v0.4s, v4.4s\n        fmul    v1.4s, v1.4s, v4.4s\n        ldp     q2, q3, [x0]\n"
             "        fadd    v2.4s, v2.4s, v0.4s\n        fadd    v3.4s, v3.4s, v1.4s\n",
         new="        ldp     q2, q3, [x0]\n        fmla    v2.4s, v0.4s, v4.4s\n        fmla    v3.4s, v1.4s, v4.4s\n"),
    dict(id="a64-ssm-fused", arch="aarch64", models="granite4h",
         what="Mamba-2 head step (ssm_scan_head): y + x D fused",
         file="aarch64/math.s",
         old="        fmul    v16.4s, v16.4s, v30.4s          // x * D\n", new="        fmla    v24.4s, v16.4s, v30.4s\n        movi    v16.2d, #0\n"),
]


BESIDE = {"aarch64": ("baremetal",), "scripts": ("dist", "gpu", "ci", "metal", "site", "baremetal")}
FROM_GPU = ("gen_fam_gguf.py",)                      # all that tests/exact needs of tests/exact/gpu (models_test.py)


def beside(at, names):
    return [n for n in names if n not in FROM_GPU] if at == os.path.join("tests", "exact", "gpu") else BESIDE.get(at, ())


def copy_tree(src, dst, models=False):
    shutil.copy2(os.path.join(src, "Makefile"), dst)
    # (not the no-OS platform, the release's scripts and the like: what is copied here counts as read, and each change of it would run this again)
    for d in ("shared", "aarch64", "tests/exact", "tests/gate") + (("01-qwen3-inference", "scripts") if models else ()):
        shutil.copytree(os.path.join(src, d), os.path.join(dst, d), symlinks=True, ignore=lambda at, names: beside(os.path.relpath(at, src), names))
    os.makedirs(os.path.join(dst, "server"))      # the contract's version (golden_sum.py, the Makefile)
    shutil.copy2(os.path.join(src, "server", "exact.version"), os.path.join(dst, "server"))
    shutil.copytree(os.path.join(src, "server", "internal", "modules"), os.path.join(dst, "server", "internal", "modules"))      # (the Makefile reads its list)


def run_suite(tree, arch, groups, models=None):
    if models:
        p = subprocess.run(["make", "-s", "BUILD=" + os.path.join(tree, "build"), "test-exact-models", "EXACT_MODELS_OPTS=--only " + models],
                           cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3600)
        return p.returncode, p.stdout.decode(errors="replace")
    tgt = "test-exact-contract-x86" if arch == "x86_64" else "test-exact-contract-a64"
    opts = "--edge skip --max-show 2" + (" --groups " + groups if groups else "")
    p = subprocess.run(["make", "-s", "BUILD=" + os.path.join(tree, "build"), tgt, "EXACT_OPTS=" + opts],
                       cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3600)
    return p.returncode, p.stdout.decode(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["x86_64", "aarch64"])
    ap.add_argument("--only", default="")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    plants = [p for p in PLANTS if p["arch"] == a.arch and (not a.only or p["id"] in a.only.split(","))]
    work = tempfile.mkdtemp(prefix="exact-plant-")
    results, bad = [], 0
    try:
        base = os.path.join(work, "base")
        os.mkdir(base)
        copy_tree(src, base)
        rc, out = run_suite(base, a.arch, "")
        ok = rc == 0 and "FAIL" not in out
        print("%-20s %s" % ("baseline", "PASS (unplanted copy passes)" if ok else "FAIL: the unplanted copy fails"))
        if not ok:
            print(out[-3000:])
            return 1
        for p in plants:
            tree = os.path.join(work, p["id"])
            os.mkdir(tree)
            copy_tree(src, tree, "models" in p)
            path = os.path.join(tree, p["file"])
            text = open(path).read()
            n = text.count(p["old"])
            if n < 1:
                print("%-20s ERROR: planted text not found in %s" % (p["id"], p["file"]))
                bad += 1
                continue
            open(path, "w").write(text.replace(p["old"], p["new"], 1))
            rc, out = run_suite(tree, a.arch, p.get("groups"), p.get("models"))
            failed = sorted(set(re.findall(r"^FAIL (\S+)", out, re.M)))
            ran = sorted(set(re.findall(r"^(?:PASS|FAIL) (\S+)", out, re.M)))
            first = re.search(r"^FAIL .*\n\s+(.*)$", out, re.M)
            if failed:
                status = "CAUGHT"
            elif p.get("needs") and (not ran or re.search(r"^SKIP x86-vnni\s", out, re.M)):
                status = "NOT RUN (needs %s)" % p["needs"]
            else:
                status = "MISSED"
                bad += 1
            print("%-20s %-8s %s" % (p["id"], status, p["what"]))
            if failed:
                print("%20s failing variants: %s" % ("", ", ".join(failed)))
                if first:
                    print("%20s e.g. %s" % ("", first.group(1)[:200]))
            if status == "MISSED":
                print(out[-2000:])
            results.append((p["id"], status))
    finally:
        if a.keep:
            print("kept " + work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    print("plants: %d caught, %d missed or broken, %d not run" % (
        sum(1 for _, s in results if s == "CAUGHT"), bad, sum(1 for _, s in results if s.startswith("NOT RUN"))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
