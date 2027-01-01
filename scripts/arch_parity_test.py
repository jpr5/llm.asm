#!/usr/bin/env python3
"""What does not depend on the CPU behaves the same on both engines.

Runs the x86 binary and the AArch64 binary (under qemu on an x86-64 host) and
compares, byte for byte:
  1. the usage text (past its first line, which names the CPU);
  2. stdout, stderr's error line and the exit status of invocations that must
     fail the same way (no model, files the loaders refuse, a prompt past
     MAX_PROMPT_TOKENS);
  3. the generated text and the prompt logits in each mode (--exact, the
     default; --fast; --fast-prompt; --fast-native; --kv f16, f32, q8), for the synthetic .asmbin files and the
     generated GGUF files (Qwen3.5 with Q4_K matrices included), so the three
     flags mean the same on both
     (needs AVX-512 VNNI for the x86 fast modes).  Two things are one engine's alone
     (docs/USAGE.md), and are left out by its own switch: ARM64's --fast keeps a file's
     5- and 6-bit rows for writing where the memory has room (here it has none:
     --cgroup-root), and x86-64 with AVX-512 VNNI has Qwen3.5's matrices in compact rows
     with --fast-native (--kernel avx2: it hasn't);
  4. that each engine takes the other one's --kernel names and keeps its
     automatic choice;
  5. the context that a cgroup's memory leaves, for every one of the GGUF files, and
     for one .asmbin file the number that docs/USAGE.md's rule gives (holds()).

  arch_parity_test.py --x86 build/asm-llm --a64 build/a64/asm-llm --models DIR \\
      [--run "qemu-aarch64 -cpu max"]
"""
import argparse
import os
import shlex
import subprocess
import sys
import tempfile

FAILS = []


def noamx(mode):
    """fast mode's prompts have inputs of their own on AMX (docs/USAGE.md): there the x86 engine runs without it"""
    return ["--kernel", "vnni"] if mode and "--fast" in mode[0] and "amx_int8" in open("/proc/cpuinfo").read() else []


def run(argv, timeout):
    p = subprocess.run(argv, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def err_lines(b):
    return [l for l in b.decode(errors="replace").splitlines() if l.startswith("error")]


def check(what, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + what + ("" if ok else "  " + detail), flush=True)
    if not ok:
        FAILS.append(what)


def cgroup(d, limit, used, inactive=0):
    """a cgroup's files in d, for --cgroup-root"""
    for f, v in (("memory.max", limit), ("memory.current", used),
                 ("memory.stat", "anon 100\nfile 5000000\ninactive_file %d\nactive_file 10" % inactive)):
        with open(os.path.join(d, f), "w") as h:
            h.write("%s\n" % v)
    return ["--cgroup-root", d]


def holds(s, avail, q8=False, slots=1, share=1):
    """docs/USAGE.md, "A context of N tokens": 7/8 of the memory for the KV cache, 15/16 for it, a prompt chunk's
    attention scratch and its activations (128 tokens), for a model without a running state; s: gen_synth_model.py's shape"""
    hd, q, kv = s["head_dim"], s["heads"] * s["head_dim"], s["kv_heads"] * s["head_dim"]
    row = 2 * s["layers"] * s["kv_heads"] * (hd + hd // 16 if q8 else 4 * hd) * slots * share
    scratch = (((4 * hd + 64) // 512 + 5) * s["heads"] * 128 + 16 * 70) * share     # (16 * 70: a request, before it's read)
    chunk = 4 * 128 * (2 * (s["dim"] + s["hidden"] + q + kv) + hd) * share
    return min((avail - avail // 8) // row, (avail - avail // 16 - chunk) // (row + scratch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x86", required=True)
    ap.add_argument("--a64", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--x86-q35", help="the x86 Qwen3.5 build: used where the default x86 build sends a file there")
    ap.add_argument("--run", default="qemu-aarch64 -cpu max")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--gguf-dir", help="aarch64/tests/gen_gguf.py's files: the GGUFs and their "
                    "gguf_to_asmbin.py --widen .asmbin, exact mode on both engines")
    a = ap.parse_args()
    X = [a.x86]
    A = shlex.split(a.run) + [a.a64]
    T = a.timeout

    hx, ha = run(X + ["--help"], T), run(A + ["--help"], T)
    ux = hx[1].split(b"\n", 1)[1] if b"\n" in hx[1] else hx[1]   # --help: stdout
    ua = ha[1].split(b"\n", 1)[1] if b"\n" in ha[1] else ha[1]
    check("usage text (past the first line)", ux == ua)
    check("--help exit status", hx[0] == ha[0], "%d vs %d" % (hx[0], ha[0]))

    md = a.models
    bad = [["-p", "x"]]
    for f in ("empty.asmbin", "bad_magic.asmbin", "bad_version.asmbin", "a_directory.asmbin", "no-such-file.asmbin"):
        bad.append(["-m", os.path.join(md, f), "-p", "x"])
    m = os.path.join(md, "synth-s1-v2.asmbin")
    bad.append(["-m", m, "-p", "word " * 9000])
    bad.append(["-m", m, "--tokens", ",".join(["1"] * 9000)])
    bad.append(["-m", m, "-p", "x", "--kernel", "nosuch"])
    bad.append(["-m", m, "-p", "x", "--kv", "f8"])
    bad.append(["-m", m, "-p", "x", "--kv"])
    bad.append(["-m", m, "-p", "x", "--bogus"])
    bad.append(["-m", m, "-p", "x", "extra"])
    for args in bad:
        rx, ra = run(X + args, T), run(A + args, T)
        if any("use the qwen35 build" in l for l in err_lines(rx[2])):
            # x86 has two engine builds (qwen3, qwen35), ARM one for both
            if not a.x86_q35:
                print("  SKIP the x86 default build sends %s to the qwen35 build (--x86-q35 to compare it)" % args[1])
                continue
            rx = run([a.x86_q35] + args, T)
        name = " ".join(x if len(x) < 40 else x[:12] + "..." for x in args)
        check("fails the same: " + name, rx[0] == ra[0] and err_lines(rx[2]) == err_lines(ra[2]) and rx[1] == ra[1],
              "exit %d vs %d, %s vs %s" % (rx[0], ra[0], err_lines(rx[2])[:1], err_lines(ra[2])[:1]))

    prompt = "hello world this is a test of the prompt and some more words to read"
    names = sorted(n for n in os.listdir(md) if n.startswith("synth-s") and n.endswith(".asmbin"))
    if not names:
        sys.exit("arch_parity_test: no synth-s*.asmbin in " + md)
    for name in names:
        m = os.path.join(md, name)
        for mode in ([], ["--exact"], ["--fast"], ["--fast-prompt"], ["--fast-native"],
                     ["--exact", "--kv", "f16"], ["--fast", "--kv", "f32"], ["--exact", "--kv", "q8"],
                     ["--fast", "--kv", "q8"]):
            outs = []
            for b in (X, A):
                with tempfile.TemporaryDirectory() as d:
                    lf = os.path.join(d, "l")
                    r = run(b + ["-m", m, "-p", prompt, "--raw", "-n", "40", "-t", "2", "--dump-logits", lf] + mode + ([] if b is A else noamx(mode)), T)
                    outs.append((r[0], r[1], open(lf, "rb").read() if os.path.exists(lf) else b""))
            check("%s %s: same text, logits and exit status" % (name, " ".join(mode) or "(default)"),
                  outs[0] == outs[1], "exit %d vs %d" % (outs[0][0], outs[1][0]))

    # --kv q8 past one attention chunk (512 positions) at other thread counts
    m = os.path.join(md, "synth-s3-v2.asmbin")
    longp = " ".join("word%d" % (i % 97) for i in range(900))
    outs = []
    for b, t in ((X, "1"), (A, "3")):
        with tempfile.TemporaryDirectory() as d:
            lf = os.path.join(d, "l")
            r = run(b + ["-m", m, "-p", longp, "--raw", "-n", "40", "-t", t, "--kv", "q8", "--dump-logits", lf], T)
            outs.append((r[0], r[1], open(lf, "rb").read() if os.path.exists(lf) else b""))
    check("synth-s3-v2.asmbin --kv q8, %d-byte prompt, -t 1 vs -t 3: same text and logits" % len(longp),
          outs[0] == outs[1], "exit %d vs %d" % (outs[0][0], outs[1][0]))

    # the context lowered to what the memory available holds of the KV cache: a cgroup limit
    # under --cgroup-root (its usage less inactive file pages is taken off)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aarch64", "tests"))
    from gen_synth_model import SHAPES
    s3 = SHAPES["s3"]
    with tempfile.TemporaryDirectory() as cg:
        for limit, args, n in ((3000000, ["-c", "4096"], {}), (3000000, ["-c", "auto"], {}), (3000000, ["-c", "1000"], {}),
                               (3000000, ["-c", "500"], {}), (9000000, ["-c", "4096"], {}),
                               (3000000, ["-c", "4096", "--kv", "q8", "--slots", "3", "--mem-share", "2"], dict(q8=True, slots=3, share=2))):
            asked = 4096 if args[1] == "auto" else int(args[1])
            want = holds(s3, limit - 800000, **n)
            want = want if want < asked else None
            root, outs = cgroup(cg, limit, 2300000, 1500000), []
            for b in (X, A):
                r = run(b + ["-m", m, "-p", "hello", "--raw", "-n", "8", "-t", "2"] + root + args, T)
                outs.append((r[0], r[1], [l for l in r[2].decode(errors="replace").splitlines() if "context:" in l]))
            line = "[asm-llm] context: %d tokens, what the memory available holds of the KV cache (asked for %d)" % (want, asked) \
                if want else None
            check("%s with a %d MB cgroup limit: context %s on both, same text" % (" ".join(args), limit // 1000000, want or "as asked"),
                  outs[0] == outs[1] and outs[0][0] == 0 and outs[0][2] == ([line] if line else []),
                  "%r vs %r" % (outs[0][2], outs[1][2]))

    m = os.path.join(md, "synth-s1-v2.asmbin")
    for k in ("avx2", "vnni", "r2pf512", "il16sdot"):
        rx, ra = run(X + ["-m", m, "-p", "hi", "-n", "2", "--kernel", k], T), run(A + ["-m", m, "-p", "hi", "-n", "2", "--kernel", k], T)
        check("--kernel %s: both run, same text" % k, rx[0] == 0 and ra[0] == 0 and rx[1] == ra[1],
              "exit %d vs %d" % (rx[0], ra[0]))

    if a.gguf_dir:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import json
        import gguf_to_asmbin
        files = json.load(open(os.path.join(a.gguf_dir, "gguf.json")))
        with tempfile.TemporaryDirectory() as d:
            for name in files["good"] + files.get("mixed", []) + files.get("mixed35", []) + files.get("yarn", []):
                g = os.path.join(a.gguf_dir, name)
                gf = gguf_to_asmbin.GGUF(g)
                xb = X
                models = [(g, name)]
                if gf.kv.get("general.architecture") == b"qwen35":
                    if not a.x86_q35:
                        print("  SKIP %s: Qwen3.5, no --x86-q35" % name)
                        continue
                    xb = [a.x86_q35]
                    # Qwen3.5 keeps a 32-bit KV cache: --kv f16 and q8 refused the same way
                    for kv in ("f16", "q8"):
                        rx, ra = run(xb + ["-m", g, "-p", "x", "--kv", kv], T), run(A + ["-m", g, "-p", "x", "--kv", kv], T)
                        check("%s --kv %s: refused the same" % (name, kv),
                              rx[0] == ra[0] == 2 and err_lines(rx[2]) == err_lines(ra[2]),
                              "exit %d vs %d" % (rx[0], ra[0]))
                # (Qwen3.5 with Q4_K matrices, YaRN: no .asmbin)
                if name not in files.get("mixed35", []) + files.get("yarn", []):
                    w = os.path.join(d, "w.asmbin")
                    gguf_to_asmbin.convert(gf, w, widen=True)
                    models.append((w, name + " --widen .asmbin"))
                for m, what in models:
                    for mode in ("--exact", "--fast", "--fast-prompt", "--fast-native"):
                        outs = []
                        for b in (xb, A):
                            lf = os.path.join(d, "l")
                            own = []                            # what the engine does alone in this mode, switched off
                            if b is A and mode == "--fast":
                                own = cgroup(d, 250 << 20, 0) + ["--no-mem-check"]     # (it asks for 256 MiB beside the weights)
                            elif b is not A and b is not X and mode == "--fast-native":
                                own = ["--kernel", "avx2"]
                            r = run(b + ["-m", m, "-p", prompt, "-n", "8", "-t", "2", mode,
                                         "--dump-all-logits", lf] + (own or ([] if b is A else noamx([mode]))), T)
                            outs.append((r[0], r[1], open(lf, "rb").read() if os.path.exists(lf) else b""))
                            if os.path.exists(lf):
                                os.unlink(lf)
                        check("%s %s: same text, logits and exit status" % (what, mode),
                              outs[0] == outs[1] and outs[0][0] == 0, "exit %d vs %d" % (outs[0][0], outs[1][0]))

                # the longest context that the memory holds: the same number on both, whatever the family keeps beside its KV cache
                # (not for a mapped .asmbin: x86-64 takes its pages off)
                for limit in (4, 16, 300, 500):
                    root = cgroup(d, limit << 20, 0)
                    for c in ("1000000", "auto"):
                        outs = []
                        for b in (xb, A):
                            r = run(b + ["-m", g, "-p", "x", "-n", "1", "-t", "2", "-c", c, "--no-mem-check"] + root, T)
                            outs.append((r[0], r[1], [l for l in r[2].decode(errors="replace").splitlines() if "context:" in l or l.startswith("error")]))
                        check("%s -c %s with %d MiB: the same context" % (name, c, limit), outs[0] == outs[1], "%r vs %r" % tuple(outs))

    print("arch_parity_test: %d failure(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
