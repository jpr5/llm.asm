#!/usr/bin/env python3
"""blackwell_test.py

The GPU container's engine on a Blackwell GPU, without a GPU: build/tie-gpu120, which is tie-gpu of
scripts/gpu/vfio.sh nvidia-linux linked against the tracing NVRM (scripts/gpu/trace/link.sh gpu120). The
driver code for Ampere and Ada answers as on a Blackwell GPU, none of its compute classes, so the program
has to go on to its SM120 driver code and kernels by itself.

  doorbell  the driver code the other cards run is upstream's nvrm.asm, assembled as it is but for
            its wait for the GPU, which has an end (scripts/gpu/wait_ends.py); the SM120 build's
            differs from it in the doorbell page's class alone, and the script that changes it
            (scripts/gpu/nvrm_sm120.py) stops when upstream's lines are not the ones it knows
  pack      the sm120 kernels are loaded, and the program says so
  launches  a prompt's launches are tieops' (scripts/gpu/trace/link120.sh ops, build/tieops120), one by one,
            with their arguments, in fast and exact mode
  refused   exact mode for a file whose kind has not run in it on such a card, and what the sm120 pack cannot
            compute: exit 78 and the reason on the last line
  mixtures  Qwen3.5's experts in fast mode, and gpt-oss's, Qwen3.5's, Nemotron's and Gemma 4's under test, on such a card (80 SMs, not a DGX Spark's 48):
            every launch of a prompt and of a written token finds its kernel
  opened    gpt-oss on an RTX PRO 4500 (82 SMs) starts by itself, with the launches that ran on the card under test; not on
            another card nor in confidential mode, and experts in Q8_0 don't take the kernels that no card has run; Gemma 4 26B-A4B
            and Qwen3.6-35B-A3B on that card, in fast mode with their own programs for a prompt's experts, as under test; Qwen4-35B-A3B too, and
            both Nemotrons, in fast mode with their own for a token's norms

make test-gpu-blackwell builds what it needs. Models: small ones with random weights
(tests/exact/gpu/gen_fam_gguf.py). Needs nasm, python3 with numpy.
"""
import difflib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import volta_test as v  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "gpu"))
from longer import longer  # noqa: E402

gen_fam_gguf = v.gen_fam_gguf
import test_real_files  # noqa: E402
sys.path.insert(0, os.path.join(v.ROOT, "tests", "exact"))
B, G = v.B, os.path.join(v.B, "gpu")
v.OPS, v.ELF = os.path.join(B, "tieops120"), v.linked("cut120")
GPU = os.path.join(B, "tie-gpu120")
SM86 = os.path.join("00-engine", "kernels", "sm86", "dense")
SM70 = os.path.join("00-engine", "kernels", "sm70", "dense")
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)


def read(*path):
    with open(os.path.join(*path), "rb") as f:
        return f.read()


def doorbell(td):
    edit = os.path.join(v.ROOT, "scripts", "gpu", "nvrm_sm120.py")
    ends = os.path.join(td, "nvrm.asm")                 # upstream's with one edit: its own wait for the GPU has an end (wait_ends.py)
    shutil.copyfile(os.path.join(v.ROOT, SM86, "nvrm.asm"), ends)
    subprocess.run([sys.executable, os.path.join(v.ROOT, "scripts", "gpu", "wait_ends.py"), ends], check=True)
    for name, tree, src, asm in (("A10G, L4 and L40S", "ops-src", SM86, ends), ("V100", "ops_sm70-src", SM70, os.path.join(v.ROOT, SM70, "nvrm.asm"))):
        o = os.path.join(td, "nvrm.o")
        subprocess.run(["nasm", "-f", "elf64", "-O3", "-I" + os.path.join(v.ROOT, src) + "/", "-I" + os.path.join(v.ROOT, SM86) + "/",
                        "-o", o, asm], check=True)
        code = []
        for x in (o, os.path.join(G, tree, src, "build", "nvrm.o")):
            subprocess.run(["objcopy", "-O", "binary", "-j", ".text", x, os.path.join(td, "text")], check=True)
            code.append(read(td, "text"))
        check("%s: upstream's driver code%s" % (name, ", but for the wait that ends" if asm == ends else ", unchanged"), code[0] and code[0] == code[1]
              and read(asm) == read(G, tree, src, "nvrm.asm"), "%d bytes" % len(code[1]))
    a, b = (read(f).decode().splitlines() for f in (ends, os.path.join(G, "ops_sm120-src", SM86, "nvrm.asm")))
    d = [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if x[0] in "+-" and x[:3] not in ("+++", "---")]
    check("Blackwell: the doorbell page's class alone differs", len(d) == 7 and "TURING_USERMODE_A" in d[0] and "0xc661" in d[3], "%d lines" % len(d))
    for form in ("bar1", "read"):
        p = os.path.join(td, "changed.asm")
        with open(p, "w") as f:
            f.write("\n".join(a).replace("mov     esi, TURING_USERMODE_A", "mov     esi, dword TURING_USERMODE_A").replace("USERD_GPPUT], ecx", "USERD_GPPUT], edx"))
        was = read(p)
        r = subprocess.run([sys.executable, edit, p, form], capture_output=True, text=True)
        check("    upstream's lines changed: the build stops (%s)" % form, r.returncode != 0 and "changed" in r.stderr and read(p) == was, r.stderr.split("\n")[0])


def opened(td, rng):
    exe = {}
    for name, sms, more in (("an RTX PRO 4500", "82", {}), ("another card", "188", {}), ("an RTX PRO 4500 in confidential mode", "82", {"TRACE_CC": "1"})):
        exe[name] = os.path.join(td, "tieops-%s%s" % (sms, "cc" if more else ""))
        subprocess.run(["sh", os.path.join(v.ROOT, "scripts", "gpu", "trace", "link120.sh"), "ops", exe[name]], check=True, env=dict(os.environ, TRACE_SMS=sms, **more),
                       stdout=subprocess.DEVNULL)
    with open(os.path.join(td, "long.ids"), "w") as f:
        f.write(",".join(str(30 + i % 800) for i in range(2500)))
    clean = {k: x for k, x in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}

    with open(os.path.join(td, "short.ids"), "w") as f:
        f.write(",".join(str(30 + i) for i in range(20)))

    def go(name, file, env, out, ids="long.ids"):
        if file == "q4.gguf":                               # (for it alone: Gemma 4 would take the table for its own)
            env = dict(env, TIE_PLE_PATH=os.path.join(td, "q4.ple"))
        r = subprocess.run([exe[name], file, "ids", ids, "3"], cwd=td, capture_output=True, text=True, errors="replace", timeout=300,
                           env=dict(clean, TIE_MAX_SEQ="4096", **env))
        if r.returncode == 0:
            os.replace(os.path.join(td, "trace.bin"), os.path.join(td, out))
        return r
    for file, build in (("oss.gguf", None), ("oss8.gguf", True)):
        if build:
            with open(os.path.join(td, file), "wb") as f:
                f.write(gen_fam_gguf.build_gptoss(rng(7), q8=True))
        longer(os.path.join(td, file), 8192)
    keep, v.OPS = v.OPS, exe["an RTX PRO 4500"]
    for mode, env, test in (("fast", {}, {"TIE_FAST": "t"}), ("exact", {"TIE_EXACT": "1"}, {"TIE_EXACT": "t"})):
        a, b = go("an RTX PRO 4500", "oss.gguf", env, "a.bin"), go("an RTX PRO 4500", "oss.gguf", test, "b.bin")
        ok = a.returncode == 0 == b.returncode
        check("gpt-oss, %s mode, an RTX PRO 4500: starts by itself" % mode, ok, "" if ok else (a.stderr + b.stderr)[-400:])
        if ok:
            same, said = compare2(exe["an RTX PRO 4500"], td)
            check("    its launches are those under test", same, said)
        for other in ("another card", "an RTX PRO 4500 in confidential mode"):
            r = go(other, "oss.gguf", env, "c.bin")
            # (no row for the router, whose rows ask p_go_ran)
            check("gpt-oss, %s mode, %s: does not start" % (mode, other), r.returncode != 0 and "ops_err 0x00000E02" in r.stderr, r.stderr[-300:])
    r = go("an RTX PRO 4500", "oss8.gguf", {}, "d.bin")
    check("gpt-oss with experts in Q8_0, fast mode, an RTX PRO 4500: starts", r.returncode == 0, r.stderr[-300:] if r.returncode else "")
    with open(os.path.join(v.ROOT, "tests", "exact", "gpu", "real_files.json")) as f:
        head = json.load(f)["gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"]
    test_real_files.write(os.path.join(td, "gm26.gguf"), head["keys"], head["tensors"])      # (the real one's shapes, few layers, zeros)
    # Gemma 4 12B with one kind of matrix in another type.  Fast mode has kernels for the file's own types alone, so what is decided by
    # the types has to come after the look at them: a decision made before it started ffn_down in Q8_0 on kernels that no card had run together
    with open(os.path.join(v.ROOT, "tests", "exact", "gpu", "real_files.json")) as f:
        g12 = json.load(f)["gemma-4-12b-it-Q4_K_M.gguf"]
    for kind, types, fast in (("as it is", {}, True), ("ffn_gate and ffn_up in Q6_K", {".ffn_gate.": 14, ".ffn_up.": 14}, False), ("ffn_up in Q8_0", {".ffn_up.": 8}, False),
                              ("ffn_down in Q8_0", {".ffn_down.": 8}, False)):
        test_real_files.write(os.path.join(td, "g12.gguf"), g12["keys"], [[n, d, next((t for k, t in types.items() if k in n), was), l] for n, d, was, l in g12["tensors"]])
        if fast:                                            # steering: in the mode in which this card has steered it (dense_args.inc, x_steer_ran), and no other
            with open(os.path.join(td, "g12.plan"), "wb") as f:     # (steercheck.inc: one direction for the stream after the first layer)
                f.write(b"TIESTEER" + struct.pack("<IIII", 1, 3840, 1, 0) + bytes(40) + struct.pack("<IIffQQ", 0, 1, 1.0, 0.0, 0, 0) + bytes(32) + struct.pack("<3840f", 1.0, *[0.0] * 3839))
            r = go("an RTX PRO 4500 in confidential mode", "g12.gguf", {}, "c.bin")
            check("Gemma 4 12B, fast mode, confidential mode: does not start, and says why", r.returncode != 0 and "ops: ready" not in r.stderr and "no card has run it yet" in r.stderr, r.stderr[-300:])
            for mode, env, starts in (("fast", {}, False), ("exact", {"TIE_EXACT": "1"}, True)):
                r = go("an RTX PRO 4500", "g12.gguf", dict(env, TIE_STEER_PLAN="g12.plan"), "c.bin", "short.ids")
                check("Gemma 4 12B, steered, %s mode: %s" % (mode, "starts" if starts else "does not start, and says why"),
                      r.returncode == 0 if starts else r.returncode != 0 and "no card of this kind has steered such a model yet" in r.stderr, r.stderr[-300:])
        for mode, env, starts in (("fast", {}, fast), ("fast, TIE_FAST=t", {"TIE_FAST": "t"}, fast), ("exact", {"TIE_EXACT": "1"}, True)):
            r = go("an RTX PRO 4500", "g12.gguf", env, "c.bin")
            check("Gemma 4 12B, %s, %s mode: %s" % (kind, mode, "starts" if starts else "does not start, and says why"),
                  r.returncode == 0 if starts else r.returncode != 0 and "ops: ready" not in r.stderr and "types of this file's feed-forward matrices" in r.stderr, r.stderr[-300:])
        os.remove(os.path.join(td, "g12.gguf"))
    with open(os.path.join(td, "q36.gguf"), "wb") as f:
        f.write(gen_fam_gguf.build_moe36(rng(7)))
    longer(os.path.join(td, "q36.gguf"), 8192)
    import models_test as M
    blob, table = M.qwen4(shape=dict(dim=512, heads=16, kv_heads=2, head_dim=256, rot=64, per=2, top_k=4096, ih=4), table=M.IQ4NL, ffn_gate_exps=M.IQ4XS, ffn_up_exps=M.IQ4XS,
                          ffn_down_exps=M.Q4K, attn_qkv_gate=M.Q5K, hc_attn_up=M.Q6K, hc_ffn_up=M.Q6K, ple_key=M.BF16T, ple_value=M.BF16T, token_embd=M.Q5K, output=M.Q6K)
    for file, b in (("q4.gguf", blob), ("q4.ple", table)):
        with open(os.path.join(td, file), "wb") as f:
            f.write(b)
    longer(os.path.join(td, "q4.gguf"), 8192)
    for file, name in (("nano.gguf", "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf"), ("light.gguf", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf")):
        with open(os.path.join(v.ROOT, "tests", "exact", "gpu", "real_files.json")) as f:
            head = json.load(f)[name]
        test_real_files.write(os.path.join(td, file), head["keys"], head["tensors"])
    for name, file, own in (("Gemma 4 26B-A4B", "gm26.gguf", "k_fx_glu_q4g_ge"), ("Qwen3.6-35B-A3B's kind", "q36.gguf", "k_fx_glu_q4g_si"),
                            ("Qwen4-35B-A3B's kind", "q4.gguf", "k_fx_glu_iq4_si"), ("Nemotron 3 Nano 4B", "nano.gguf", "k_fx_norm1g"),
                            ("Nemotron 3.5 Lightning", "light.gguf", "k_fx_norm1g")):
        for mode, env, test in (("fast", {}, {"TIE_FAST": "t"}), ("exact", {"TIE_EXACT": "1"}, {"TIE_EXACT": "t"})):
            r = go("an RTX PRO 4500", file, env, "c.bin", "short.ids")
            check("%s, %s mode, an RTX PRO 4500: starts by itself with 20 tokens" % (name, mode), r.returncode == 0, r.stderr[-300:] if r.returncode else "")
            a, b = go("an RTX PRO 4500", file, env, "a.bin"), go("an RTX PRO 4500", file, test, "b.bin")
            ok = a.returncode == 0 == b.returncode
            check("%s, %s mode, an RTX PRO 4500: starts by itself" % (name, mode), ok, "" if ok else (a.stderr + b.stderr)[-400:])
            if not ok:
                continue
            if mode == "fast" or file not in ("nano.gguf", "light.gguf"):     # (the Nemotrons' exact mode has newer kernels under test)
                same, said = compare2(exe["an RTX PRO 4500"], td)
                check("    its launches are those under test", same, said)
            names = kernels(exe["an RTX PRO 4500"], os.path.join(td, "a.bin"))
            check("    with its own programs, in fast mode alone", names and (own in names) == (mode == "fast"), " ".join(names))
        for other in ("another card", *(("an RTX PRO 4500 in confidential mode",) if file != "gm26.gguf" else ())):
            r = go(other, file, {}, "c.bin")
            check("%s, fast mode, %s: does not start" % (name, other), r.returncode != 0, r.stderr[-300:])
        os.remove(os.path.join(td, file))
    v.OPS = keep


def kernels(exe, trace):
    """a trace's kernels, each once"""
    out = subprocess.run([sys.executable, "-B", os.path.join(v.ROOT, "scripts", "gpu", "trace", "cmp.py"), exe, trace, exe, trace, "--names"], capture_output=True, text=True, timeout=300).stdout
    m = re.search(r"^kernels: (.*)$", out, re.M)
    return m[1].split() if m else []


def compare2(exe, td):
    r = subprocess.run([sys.executable, "-B", os.path.join(v.ROOT, "scripts", "gpu", "trace", "cmp.py"), exe, os.path.join(td, "a.bin"), exe, os.path.join(td, "b.bin"), "--same"],
                       capture_output=True, text=True, timeout=300)
    n, d = (re.search(p, r.stdout, re.M) for p in (r"^launches: old (\d+), new (\d+)$", r"^launch differences: (\d+) "))
    if not n or not d:
        return False, (r.stdout + r.stderr)[-600:]
    return r.returncode == 0 and n[1] == n[2] != "0" and d[1] == "0", "%s and %s launches, %s different%s" % (n[1], n[2], d[1], "" if d[1] == "0" else "\n" + r.stdout[-1500:])


def main():
    with tempfile.TemporaryDirectory() as td:
        doorbell(td)

        def save(name, blob):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(blob)
            return p

        rng = np.random.default_rng
        qwen3 = os.path.join(B, "gguf", "synth-g4-mix.gguf")
        q35 = save("q35.gguf", gen_fam_gguf.build_q35(rng(7)))
        longer(q35, 65536)
        moe = save("moe.gguf", gen_fam_gguf.build_moe(rng(7), True))
        not_ran, make = "this model has not been checked in it on this GPU", gen_fam_gguf.build
        new = [(n, save(f, b)) for n, f, b in (("Nemotron 3.5 Lightning's kind", "nl.gguf", gen_fam_gguf.build_nemotron_moe(rng(7), True)),
                                                                            ("Nemotron 3 Nano 4B's kind", "nm.gguf", gen_fam_gguf.build_nemotron(rng(7))),
                                                                            ("Gemma 4 26B-A4B's kind", "gm.gguf", gen_fam_gguf.build_gemma_ud(rng(7))))]
        for name, path, mode, why in (("Llama", save("ll.gguf", make(rng(7), arch="llama", heads=4, kv_heads=1)), "--exact", not_ran),
                                      ("Qwen2", save("q2.gguf", make(rng(7), arch="qwen2", heads=4, kv_heads=2, bias=True)), "--exact", not_ran),
                                      ("Granite", save("gr.gguf", make(rng(7), arch="granite", heads=4, kv_heads=1)), "--exact", not_ran),
                                      ("Phi-4-mini", save("phi3.gguf", gen_fam_gguf.build_phi3(rng(7))), "--exact", not_ran),
                                      ("Qwen3-30B-A3B's kind", moe, "--fast", "no kernel for one of its operations"), ("Qwen3-30B-A3B's kind", moe, "--exact", "exact mode"),
                                      ("Qwen3.5-35B-A3B's kind", save("moe35.gguf", gen_fam_gguf.build_moe(rng(7), False)), "--exact", "exact mode"),
                                      ("Qwen3.6-35B-A3B's kind", save("moe36f.gguf", gen_fam_gguf.build_moe(rng(7), False, True, {"blk.1.ffn_down_exps.weight": 14})), "--fast", "no card has run this model"),
                                      ("gpt-oss", save("oss.gguf", gen_fam_gguf.build_gptoss(rng(7))), "--fast", "gpt-oss has not run on this kind of GPU"),
                                      ("gpt-oss", os.path.join(td, "oss.gguf"), "--exact", "exact mode"),
                                      *((n, p, m, w) for n, p in new for m, w in (("--fast", "no card has run"), ("--exact", not_ran)))):
            r = subprocess.run([GPU, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace", timeout=120)
            last = r.stderr.rstrip("\n").split("\n")[-1]
            check("%s, %s mode: does not start" % (name, mode[2:]), r.returncode == v.REFUSED and why in last, "%d: %s" % (r.returncode, last))
        with open(os.path.join(td, "ids"), "w") as f:
            f.write(",".join(str(30 + i % 900) for i in range(600)))
        save("moe35f.gguf", gen_fam_gguf.build_moe(rng(7), False, True))
        for f in ("moe35.gguf", "moe35f.gguf", "moe36f.gguf"):
            longer(os.path.join(td, f), 1024)
        for name, path, how, val in (("gpt-oss", "oss.gguf", "TIE_FAST", "t"), ("gpt-oss", "oss.gguf", "TIE_EXACT", "t"), ("Qwen3.5-35B-A3B's kind", "moe35.gguf", "TIE_EXACT", "t"),
                                     ("Qwen3.5-35B-A3B's kind", "moe35f.gguf", "TIE_EXACT", "0"), ("Qwen3.6-35B-A3B's kind", "moe36f.gguf", "TIE_FAST", "t"),
                                     *((n, p, h, "t") for n, p in new for h in ("TIE_FAST", "TIE_EXACT"))):
            for chunk in (1, 7, 40, 512):
                r = subprocess.run([v.OPS, path, "ids", "ids", "3"], cwd=td, capture_output=True, text=True, errors="replace", timeout=300,
                                   env=dict(os.environ, TIE_MAX_SEQ="1024", TIE_CHUNK=str(chunk), **{how: val}))
                check("%s, %s=%s, %d tokens at once: it reads and writes" % (name, how, val, chunk), r.returncode == 0 and "GEN_TOKENS" in r.stdout + r.stderr and "ops_err" not in r.stderr,
                      r.stderr[-300:] if r.returncode or "ops_err" in r.stderr else "")
        opened(td, rng)
        # (ctx: what the engine makes of the worker's -c 1024 for the file; exact mode's arguments hold it)
        for name, path, ctx, lengths in (("Qwen3", qwen3, "1024", (1, 9, 70, 500)), ("Qwen3.5", q35, "2048", (1, 9, 70, 513))):
            for mode, n in [(m, n) for m in ("fast", "exact") for n in lengths]:
                d = os.path.join(td, "%s-%s-%d" % (name, mode, n))
                os.mkdir(d)
                ids = [i % 500 for i in v.ids_of(n)]
                rc, types, log = v.run(GPU, path, "--" + mode, ids, d)
                check("%s, %s mode, %d tokens: the sm120 pack" % (name, mode, n), rc == 0 and types[:1] == [v.READY] and types[-1:] == [v.DONE]
                      and "kernel pack sm120" in log and "Blackwell: kernels sm120" in log and ("exact mode" in log) == (mode == "exact"), "" if rc == 0 else "%d: %s" % (rc, log[-400:]))
                mine, trace = os.path.join(d, "trace.bin"), os.path.join(d, "gpu.bin")
                if rc or not os.path.exists(mine):
                    continue
                os.rename(mine, trace)
                with open(os.path.join(d, "ids"), "w") as f:
                    f.write(",".join(map(str, ids)))
                r = subprocess.run([v.OPS, path, "ids", os.path.join(d, "ids"), "1"], cwd=d, capture_output=True, text=True, errors="replace",
                                   env=dict(os.environ, TIE_MAX_SEQ=ctx, TIE_EXACT=str(int(mode == "exact"))))
                if r.returncode:
                    check("tieops", False, r.stderr[-300:])
                    continue
                check("    its launches are tieops'", *v.compare(trace, mine))
    print("blackwell_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
