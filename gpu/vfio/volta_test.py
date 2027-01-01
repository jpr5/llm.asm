#!/usr/bin/env python3
"""volta_test.py [--server SERVER] [--logits] [--quick]

The GPU container's engine on a Volta GPU (Tesla V100), without a GPU: build/tie-gpu70, which is
tie-gpu of scripts/gpu/vfio.sh nvidia-linux linked against the tracing NVRM (scripts/gpu/trace/link.sh gpu70;
build/tie-gpu70-data: with TRACE_DATA=1). The driver code for Ampere and Ada answers as on a V100, no Turing usermode class, so the
program has to go on to its Volta driver code and the sm70 kernels by itself.

  pack      it does, and says so; fast and exact mode; the A10G's kernels are not loaded
  refused   what the sm70 pack cannot compute does not start, in either mode: exit 78 and the reason
            on the last line, and (--server, build/server/server) the Go server stops with it
  launches  a prompt's launches are tieops' (scripts/gpu/trace/link.sh ops70, build/tieops70), one by one,
            with their arguments
  logits    (--logits) the launches run on the SASS emulator (scripts/gpu/xemu/replay.py): exact mode's first
            512 logits are the bytes of the CPU engine's (build/asm-llm --exact), fast mode's within 2%
            of their spread, with the same first token. --quick: one token and a few, no chunk

make test-gpu-volta builds what it needs. Models: small ones with random weights (tests/exact/gpu/gen_fam_gguf.py,
aarch64/tests/gen_gguf.py). Needs python3 with numpy.
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B = os.path.join(ROOT, "build")
GPU, OPS, CPU = (os.path.join(B, x) for x in ("tie-gpu70", "tieops70", "asm-llm"))
ELF = os.path.join(B, "gpu", "ops_sm70", "tops.elf")            # the blob's symbols: the kernels' names


def linked(cut):
    """the same for another card's runtime, as it is in tie-gpu: cut.py has left out what no model reaches, so its kernels lie elsewhere than tieops'"""
    return os.path.join(B, "gpu", "bm", "nvidia-linux", cut, "tops.elf")


sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "aarch64", "tests")]
import gen_fam_gguf  # noqa: E402

GEN, READY, DONE, ERROR = 1, 0x81, 0x83, 0x84
RESET, SEED = 1, 4
REFUSED = 78


def ids_of(n):
    return [(i * 7919 + 1013) % 150000 + 300 for i in range(n)]


def run(gpu, model, mode, ids, cwd, ctx="1024"):
    """gpu (a tie-gpu) reads ids and writes one token: its log; trace.bin in cwd"""
    p = subprocess.Popen([gpu, "-m", model, "-c", ctx, "-t", "1", mode, "--worker"], cwd=cwd,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    f = struct.pack("<IIffQII", RESET | SEED, 1, 0.0, 1.0, 1, 1, 0) + struct.pack("<II%dI" % len(ids), 1, len(ids), *ids)
    out, err = p.communicate(struct.pack("<IBBH", len(f), 1, GEN, 0) + f, timeout=300)
    at, types = 0, []
    while at + 8 <= len(out):
        types.append(out[at + 5])
        at += 8 + struct.unpack_from("<I", out, at)[0]
    return p.returncode, types, err.decode(errors="replace")


def compare(a, b):
    """scripts/gpu/trace/cmp.py on tie-gpu's and tieops' traces: its launches' line, its verdict"""
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "scripts", "gpu", "trace", "cmp.py"), ELF, a, OPS, b, "--same"],
                       capture_output=True, text=True, timeout=300)
    n = re.search(r"^launches: old (\d+), new (\d+)$", r.stdout, re.M)
    d = re.search(r"^launch differences: (\d+) ", r.stdout, re.M)
    if not n or not d:
        return False, (r.stdout + r.stderr)[-400:]
    return r.returncode == 0 and n[1] == n[2] != "0" and d[1] == "0", "%s and %s launches, %s different" % (n[1], n[2], d[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", type=os.path.abspath)
    ap.add_argument("--logits", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    good = os.path.join(B, "gguf", "synth-g4-mix.gguf")
    with tempfile.TemporaryDirectory() as td:
        def save(name, blob):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(blob)
            return p

        rng = np.random.default_rng
        no_kernel, no_exact, no_volta = "no kernel for one of its operations", "exact mode was asked for", "on a Volta GPU"
        cases = [("Qwen2 (biases)", save("q2.gguf", gen_fam_gguf.build(rng(7), arch="qwen2", heads=4, kv_heads=2, bias=True)), no_kernel, no_exact),
                 ("Llama, 64-wide heads", save("h64.gguf", gen_fam_gguf.build(rng(7), arch="llama", heads=8, kv_heads=2, hd=64)), "attention heads", "attention heads"),
                 ("Llama", save("ll.gguf", gen_fam_gguf.build(rng(7), arch="llama", heads=4, kv_heads=1)), None, no_exact),
                 ("Granite", save("gr.gguf", gen_fam_gguf.build(rng(7), arch="granite", heads=4, kv_heads=1)), no_kernel, no_exact),
                 ("Phi-4-mini", save("phi3.gguf", gen_fam_gguf.build_phi3(rng(7))), no_volta, no_exact),
                 ("Qwen3.5", save("q35.gguf", gen_fam_gguf.build_q35(rng(7))), no_kernel, no_exact)]
        for name, path, fast, exact in cases:
            for mode, why in (("--fast", fast), ("--exact", exact)):
                if why is None:
                    continue
                what = "%s, %s mode" % (name, mode[2:])
                r = subprocess.run([GPU, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, errors="replace", timeout=120)
                last = r.stderr.rstrip("\n").split("\n")[-1]
                check("%s: does not start" % what, r.returncode == REFUSED and why in last, "%d: %s" % (r.returncode, last))
                if a.server:
                    env = dict(os.environ, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=path, TIE_ENGINE_PATH=GPU, TIE_ENGINE_ARGS=mode, TIE_CTX_LEN="auto", TIE_SLOTS="1", TIE_WORKERS="1")
                    r = subprocess.run([a.server], env=env, cwd=td, capture_output=True, text=True, errors="replace", timeout=120)
                    end = r.stderr.rstrip("\n").split("\n")[-1]
                    check("%s: the server stops" % what, r.returncode == 1 and why in end and "restarting" not in r.stderr, "%d" % r.returncode)

        prompts = (1, 3) if a.quick else (1, 3, 9, 70)
        for mode in ("--fast", "--exact"):
            for n in prompts:
                d = os.path.join(td, "%s%d" % (mode[2:], n))
                os.mkdir(d)
                ids = ids_of(n)
                rc, types, log = run(GPU, good, mode, ids, d)
                check("%s mode, %d tokens: the sm70 pack" % (mode[2:], n), rc == 0 and types[:1] == [READY] and types[-1:] == [DONE]
                      and "kernel pack sm70" in log and "Volta: kernels sm70" in log, "" if rc == 0 else "%d: %s" % (rc, log[-300:]))
                mine, trace = os.path.join(d, "trace.bin"), os.path.join(d, "gpu.bin")
                if rc or not os.path.exists(mine):
                    continue
                os.rename(mine, trace)
                with open(os.path.join(d, "ids"), "w") as f:
                    f.write(",".join(map(str, ids)))
                r = subprocess.run([OPS, good, "ids", os.path.join(d, "ids"), "1"], cwd=d, capture_output=True, text=True, errors="replace",
                                   env=dict(os.environ, TIE_MAX_SEQ="512", TIE_EXACT="1" if mode == "--exact" else "0"))
                if r.returncode:
                    check("tieops", False, r.stderr[-300:])
                    continue
                check("    its launches are tieops'", *compare(trace, mine))
                if not a.logits:
                    continue
                run(GPU + "-data", good, mode, ids, d)
                r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "xemu", "replay.py"), ELF, mine, "--head-ctas", "64",
                                    "--ids", os.path.join(d, "ids"), "--made", os.path.join(td, "made"), "--logits", os.path.join(d, "g.f32")],
                                   capture_output=True, text=True, env=dict(os.environ, XEMU_ARCH="sm70"))
                c = subprocess.run([CPU, "-m", good, "--tokens", ",".join(map(str, ids)), "-n", "1", "--dump-logits", os.path.join(d, "c.f32"), "-t", "2"]
                                   + (["--exact"] if mode == "--exact" else []), capture_output=True, text=True, errors="replace")
                if r.returncode or c.returncode:
                    check("    the emulator, the CPU engine", False, (r.stdout + r.stderr if r.returncode else c.stderr)[-400:])
                    continue
                k = 512 if mode == "--exact" else 256
                x, y = (np.fromfile(os.path.join(d, f), np.float32)[:k] for f in ("g.f32", "c.f32"))
                if mode == "--exact":
                    check("    its logits on the emulator are the CPU's bytes", len(x) == k and x.any() and x.tobytes() == y.tobytes(),
                          "%d of %d differ" % ((x.view(np.uint32) != y.view(np.uint32)).sum(), k))
                else:
                    e = np.abs(x - y).max() / (y.max() - y.min())
                    check("    its logits on the emulator are near the CPU's", x.any() and x.argmax() == y.argmax() and e <= 0.02, "%.2e of the spread" % e)
    print("volta_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
