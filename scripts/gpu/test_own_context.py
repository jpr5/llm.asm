#!/usr/bin/env python3
"""test_own_context.py TIEOPS-TRACE: the context that exact mode takes by itself has the kernels of a shorter one, without a GPU.

Which kernels read the cache goes by the context's size, not by the prompt's.  Past what the newer ones take (heads_args.inc p_h_att_bw,
p_h_att_cw), older ones read one token at a time, whatever the prompt.  So the engine's own choice has to end before them (prog.asm
ctx_own): gpt-oss took 65,536 tokens, and wrote at a third of the speed on an L4.  TIEOPS-TRACE is tieops linked against the tracing NVRM
as on an L4 (CARD=l4 scripts/gpu/trace/link.sh ops OUT).  For files with the shapes of real models, on a card with room for more: the
kernels of a prompt of 600 tokens and of three steps in the engine's own context are those in one of 32,768.
"""
import bisect
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_slots_memory as M                                           # noqa: E402

IMAGES = {"sass_begin": "sass_end", "sass_kernels_start": "sass_kernels_end", "q35_sass_begin": "q35_sass_end", "pack_code_start": "pack_code_end",
          "ma_sass_kernels_start": "ma_sass_kernels_end", "ma_k_gemv_f32_4w": "ma_sass_moe_end", "kq128_start": "kq128_end"}


def kernels(syms, trace):
    """the names of the kernels that a trace launches"""
    with open(trace, "rb") as f:
        b = f.read()
    at, by, allocs, names, p = [a for a, _ in syms], {n: a for a, n in syms}, [], set(), 0
    images = [(by[s], by[e]) for s, e in IMAGES.items() if s in by and e in by]
    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x, y = struct.unpack_from("<QQ", b, p + 8)
            p += 32 + (4 * x if t == "S" else 0)
            if t == "A":
                bisect.insort(allocs, (x, y))
            continue
        q = struct.unpack_from("<64I", b, p + 16)
        p += 1040
        pa = q[48] | (q[49] & 0x1ffff) << 32
        i = bisect.bisect_right(allocs, (pa, 1 << 62)) - 1
        base, size = allocs[i]
        for st, en in images:
            if en - st <= size < en - st + 0x100000:
                names.add(syms[bisect.bisect_right(at, st + pa - base) - 1][1])
    return names


def main():
    tie, bad = os.path.abspath(sys.argv[1]), 0
    nm = subprocess.run(["nm", tie], capture_output=True, text=True, check=True).stdout
    syms = sorted((int(f[0], 16), f[2]) for f in (x.split() for x in nm.split("\n")) if len(f) == 3)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(M.ROOT, "aarch64/tests/gen_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(M.ROOT, "tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", "synth-gptoss.gguf"], check=True, stdout=subprocess.DEVNULL)
        with open(d + "/ids", "w") as f:
            f.write(",".join(str(300 + i % 900) for i in range(600)))
        for name, src, shape in (("gpt-oss", "synth-gptoss", M.gptoss), ("qwen3", "synth-g4-turns", M.qwen3)):
            mib = M.write(d + "/m.gguf", M.read(os.path.join(d, src + ".gguf")), *shape())
            got = {}
            for ctx in (32768, 0):
                r = subprocess.run([tie, "m.gguf", "ids", "ids", "4"], cwd=d, capture_output=True, text=True, errors="replace",
                                   env=dict(os.environ, TIE_EXACT="1", TIE_CTX_LEN=str(ctx), TIE_FREE_MB=str(mib + 40000)))
                own = re.search(r"^ops: context (\d+)", r.stderr, re.M)
                got[ctx] = kernels(syms, d + "/trace.bin") if r.returncode == 0 else None
            more = sorted((got[0] or set()) ^ (got[32768] or set()))
            ok = bool(got[0]) and own and int(own[1]) > 32768 and any("attn" in n for n in got[0]) and not more
            bad += not ok
            print("%s  %-8s exact, by itself: context %s, %s" % ("ok  " if ok else "FAIL", name, own[1] if own else "?", "a shorter one's kernels" if ok else
                                                                 "not a shorter one's kernels: " + ", ".join(more) if got[0] else r.stderr[-300:]), flush=True)
    print("test_own_context: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
