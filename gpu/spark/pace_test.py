#!/usr/bin/env python3
"""pace_test.py -- pace.py without a GPU (make test-spark-pace): its runs ask for
memory the way they say, its profile holds every launch, and its verdicts.  As
ask_test.py: a file of Qwen3-4B's shape, the model of the driver and the GPU, no
kernel runs."""
import hashlib
import math
import collections
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import ask
import ask_test
import hello_test as t
import pace

sys.path.insert(0, os.path.join(ask.ROOT, "gpu", "arm64", "tests"))
import engine_test as e     # noqa: E402

VOCAB = 151936


def main():
    model, questions = ask.recorded()
    d = tempfile.mkdtemp()
    program, image = e.build(os.path.join(d, "b"))
    file = os.path.join(d, "Qwen3-4B-Q4_K_M.gguf")
    subprocess.run([sys.executable, os.path.join(ask.ROOT, "00-engine", "tools", "trace", "synth_gguf.py"), "qwen3-4b", file], check=True,
                   stdout=subprocess.DEVNULL)
    last = next(a for a, n in e.kernel_names().items() if n == "k_x_argmax_p2")
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / VOCAB))[0]))
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    size = dict(model, bytes=os.path.getsize(file))
    tokens = [x for q in [next(q for q in questions if q["name"] == n) for n in pace.NAMES] * ask.ROUNDS for x in q["want"]]

    def gpu(tokens=tokens, **kw):
        left = list(tokens)

        def work(m, l):
            if l["at"] == last:
                m.wr(struct.unpack_from("<Q", l["const"], 0x168)[0] + 8, struct.pack("<I", left.pop(0)))
        return e.Gpu(image, work, **kw)
    keep = ask.recorded, ask.build, ask.checksum, ask.available
    ask.build, ask.checksum = lambda folder: program, lambda path: model["sha256"]
    ask.recorded, ask.available = lambda which=None: (size, zeros), lambda: 110.0

    machines = [gpu() for _ in range(5)] + [gpu(lose=(3000,)), gpu()]      # (a time that is lost does no harm)
    rc, out, log, left = t.job(program, list(machines), pace, [file], 0)
    print(out)
    t.check("seven runs, measured", rc == 0 and not left and out.count("answers at") == 5 and "MEASURED" in out, out)
    how = [{k for k, n in m.how.items() if n > 1 << 30} for m in machines]
    best = how[6]
    t.check("memory was asked for as each run says", how[:6] == [{(False, False)}, {(True, True)}, {(True, "own")}, {(True, "own")},
                                                               {(False, False)}, {(False, False)}], how)
    bars = [{l["q"] >> 624 & 3 for l in m.list} for m in machines]
    t.check("light barriers in the fourth run alone, and never at a graph's end", bars[:6] == [{1}, {1}, {1}, {1, 3}, {1}, {1}] and
            all(l["q"] >> 624 & 3 == 1 for l in machines[3].list if not l["q"] >> 336 & 1), bars)
    t.check("the launches are the same in every run", all(
        [(l["at"], l["grid"]) for l in m.list if l["at"] != last][-3000:] == [(l["at"], l["grid"]) for l in machines[0].list if l["at"] != last][-3000:]
        for m in machines), [len(m.list) for m in machines])
    t.check("the profile: a microsecond a launch, as the model's clock has it", out.count("next to nothing: 1.00 us") == 2 and best != how[0] and re.search(r"a token written: 0\.\d+ ms on the GPU in (\d+) launches", out), out)
    t.check("a launch without a time: counted in the log", re.search(r"136 graphs, \d+ bytes, 1 launches without a time: k_x", log) and
            "136 graphs" in log and ", 0 launches without a time" in log, [l for l in log.splitlines() if "graphs" in l])
    t.check("no path in the summary", d not in out + log, out)
    machines = [gpu() for _ in range(6)]
    rc, out, log, left = t.job(program, list(machines), pace, [file, "--kernels"], 0)
    print(out)
    names = e.kernel_names()
    new = [any(names[l["at"]] == "k_x_attn_p" for l in m.list) for m in machines]
    t.check("--kernels: the engine as it is and with the kernels under test, in turn", rc == 0 and not left and new == [False, True] * 3 and
            all({k for k, n in m.how.items() if n > 1 << 30} == {(True, "own")} for m in machines) and
            re.search(r"k_x_gs_q4k +108 x .* its weights at \d+ GB/s", out) and re.search(r"k_x_gr_q4k +126 x .* its weights at \d+ GB/s", out), (new, out))
    other = list(tokens)
    other[50] = 77
    machines = [gpu(), gpu(other), gpu(), gpu(), gpu(), gpu()]
    rc, out, log, left = t.job(program, list(machines), pace, [file, "--fast"], 0)
    print(out)
    new = [any(names[l["at"]] == "k_fused_qk_rope_gqa_f16" for l in m.list) for m in machines]
    t.check("--fast: exact mode and fast mode in turn, which may write other tokens", rc == 0 and not left and new == [False, True] * 3 and
            "1 of 4 answers differ" in out and out.count("its answers are exact mode's") == 2 and out.count("next to nothing: 1.00 us") == 2 and
            "k_kq4_glu_128" in out and "  19456 x 2560 " in out, (new, out))
    machines = [gpu() for _ in range(6)]
    rc, out, log, left = t.job(program, list(machines), pace, [file, "--own"], 0)
    print(out)
    big = [{k[1] for k, n in m.how.items() if k[0] and n > 1 << 26} for m in machines]
    t.check("--own: the large buffers the GPU's own, or none of them", rc == 0 and not left and [b - {True} for b in big[:4]] == [{"own"}, set()] * 2, (big, out))
    machines = [gpu() for _ in range(6)]
    rc, out, log, left = t.job(program, list(machines), pace, [file, "--tiles"], 0)
    print(out)
    new = [any(names[l["at"]] == "k_gemm_q4_k_hmma_64x128" for l in m.list) for m in machines]
    small = [sum(names[l["at"]] == "k_gemm_q4_k_hmma_sm86" and l["grid"] == (8, 304, 1) for l in m.list) for m in machines]
    t.check("--tiles: a chunk's matrices in small tiles and in large ones, in turn", rc == 0 and not left and new == [False, True] * 3 and
            small == [36 * 3 * ask.ROUNDS, 0] * 3 and "fast mode alone" in out and "exact mode wrote" not in out and out.count(" 19456 x 2560    36 x ") >= 4 and "T products/s" in out, (new, small, out))
    machines = [gpu() for _ in range(10)]
    rc, out, log, left = t.job(program, list(machines), pace, [file, "--next"], 0)
    print(out)
    new = [{names[l["at"]] for l in m.list} & {"k_att128", "k_att128f", "k_causal_gqa_hmma_batch_f16_outf16", "k_gemm_q4_k_hmma_sm86", "k_kq4_imma_128", "k_kq4_glu_128", "k_kq6_imma_128"}
           for m in machines]
    ways = [{"k_causal_gqa_hmma_batch_f16_outf16", "k_gemm_q4_k_hmma_sm86"}, {"k_att128", "k_gemm_q4_k_hmma_sm86"}, {"k_att128f", "k_kq4_imma_128", "k_kq4_glu_128", "k_kq6_imma_128"}]
    ways += [ways[2]]
    t.check("--next: a prompt's attention with the older kernel and the new one, then its matrices in 8 bits too, in turn", rc == 0 and not left and
            new[:8] == ways * 2 and new[8] == ways[0] and new[9] in ways[1:] and "fast mode alone" in out, (new, out))
    rows = [{(names[l["at"]], l["grid"]) for l in m.list if names[l["at"]] in ("k_kq6_imma_128", "k_gemm_q6_k_hmma_sm86")} for m in machines]
    few = [any(n == "k_gemm_q6_k_hmma_sm86" and g[1] == 16 for n, g in r) for r in rows]
    t.check("the last of the four: Q6_K matrices of 1,024 rows as f16, no other", few[:8] == [True, True, False, True] * 2 and
            {g[1] for n, g in rows[3] if n == "k_gemm_q6_k_hmma_sm86"} == {16}, rows)
    rc, out, log, left = t.job(program, [gpu(), gpu(other), gpu()], pace, [file], 0)
    t.check("a wrong token ends it", rc == 1 and "OTHER TOKENS than" in out and len(left) == 1, out)
    rc, out, log, left = t.job(program, [gpu(), gpu(runs=4000), gpu()], pace, [file], 0)
    t.check("a GPU that stops ends it", rc == 1 and "NOT RUN TO THE END" in out and "Xid 13" in out and len(left) == 1, out)
    rc, out, log, left = t.job(program, [gpu(no_huge=True) for _ in range(7)], pace, [file], 0)
    t.check("a computer without free pages of 2 MiB: said, and it goes on", rc == 0 and "\n  0 of" in out.replace("  0 of", "\n  0 of"), out)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    os.remove(file)
    rc, out, machines = ask_test.second(d, program, image, pace, ["--kernels"], pace.NAMES, 6)
    new = [any(names[l["at"]].startswith(("k_x_gr_", "k_x_gs_")) for l in m.list) for m in machines]
    t.check("Qwen3.5-4B: the same", rc == 0 and new == [True] * 6 and "k_x_gate35" in out and "MEASURED: every run" in out, (new, out))
    rc, out, machines = ask_test.second(d, program, image, pace, ["--fast"], pace.NAMES, 6)
    new = [any(names[l["at"]] == "q35_k_delta128_fast" for l in m.list) for m in machines]
    t.check("Qwen3.5-4B, --fast: the same", rc == 0 and new == [False, True] * 3 and "MEASURED: every run" in out, (new, out))
    rc, out, machines = ask_test.second(d, program, image, pace, ["--tiles"], pace.NAMES, 6)
    new = [[sum(names[l["at"]] == k and l["grid"] == g for l in m.list) for k, g in (("k_gemm_q4_k_hmma_sm86", (8, 144, 1)), ("q35_k_gemm_q4k_hmma_sm86", (144, 8, 1)))]
           for m in machines]
    t.check("Qwen3.5-4B, --tiles: Qwen3's kernels and its own, in turn", rc == 0 and new[0][0] > 0 and new == [[new[0][0], 0], [0, new[0][0]]] * 3 and
            out.count("  9216 x 2560 ") >= 4, (new, out))
    rc, out, machines = ask_test.second(d, program, image, pace, ["--next"], pace.NAMES, 10)
    new = [{names[l["at"]] for l in m.list} & {"k_att256", "q35_k_flash256_half", "q35_k_gemm_q5k_hmma_t", "k_gemm_q4_k_hmma_sm86", "k_kq5g_imma_128", "k_kq4_glu_128", "k_kq6_imma_128"} for m in machines]
    ways = [{"q35_k_flash256_half", "q35_k_gemm_q5k_hmma_t", "k_gemm_q4_k_hmma_sm86"}, {"k_att256", "q35_k_gemm_q5k_hmma_t", "k_gemm_q4_k_hmma_sm86"},
            {"k_att256", "k_kq5g_imma_128", "k_kq4_glu_128", "k_kq6_imma_128"}]
    ways += [ways[2]]
    t.check("Qwen3.5-4B, --next: the same", rc == 0 and new[:8] == ways * 2 and new[8] == ways[0] and new[9] in ways[1:] and "fast mode alone" in out, (new, out))

    rc, out, machines = ask_test.oss(d, program, image, pace, ["--fast"], pace.NAMES, 6)
    new = [any(names[l["at"]] == "k_h_attn_1bw" for l in m.list) for m in machines]
    t.check("gpt-oss, --fast: the same", rc == 0 and new == [False, True] * 3 and "MEASURED: every run" in out and "k_x_gs_mx" in out, (new, out))
    t.check("gpt-oss: the experts that a token uses are in the rates", re.search(r"320 x 192 .*, 4 experts a token", out), out)
    rc, out, machines = ask_test.four(d, program, image, pace, ["--fast"], pace.NAMES, 6)
    new = [any(names[l["at"]] == "k_quant_q8_1_vec" for l in m.list) for m in machines]
    t.check("Qwen4, --fast: the same", rc == 0 and new == [False, True] * 3 and "MEASURED: every run" in out and "k_x_ple_gate" in out, (new, out))
    rc, out, machines = ask_test.four(d, program, image, pace, ["--long"], pace.NAMES, 4)
    seen = [collections.Counter(names[l["at"]] for l in m.list) for m in machines]
    made, chunks = ([sum(l["grid"][0] for l in m.list if names[l["at"]] == "k_x_cvg_iq4xs") for m in machines], [s["k_x_embed_q80"] + s["q35_k_embed_q5k"] for s in seen])
    t.check("Qwen4, --long: fast mode by itself with long chunks, newer kernels and the experts' own programs, for a short prompt too; exact mode without and with the converted rows kept", rc == 0 and
            [bool(s["k_att256"] and s["k_kq5g_imma_128"] and s["k_fx_q80"] and s["k_fx_glu_iq4_si"]) for s in seen] == [True, False, False, True] and
            made[0] == made[3] == 0 < made[2] < made[1] and len(set(chunks)) == 1 and "MEASURED: every run" in out, (made, chunks, out))
    rc, out, machines = ask_test.four(d, program, image, pace, ["--write"], pace.NAMES, 10)
    seen = [collections.Counter(names[l["at"]] for l in m.list) for m in machines]
    t.check("Qwen4, --write: both modes as they are, with a written token's newer programs, and with two branches side by side; no branches under a clock", rc == 0 and
            [bool(s["k_x_ge_q80"] and s["k_x_rdots_1"]) for s in seen] == [False, True, True] * 2 + [False, True, False, True] and
            [bool(s["k_fx_ge_iq4xs"]) for s in seen] == [False, True, True, False, False, False, False, True, False, True] and
            [bool(m.forks) for m in machines] == [False, False, True] * 2 + [False, True, False, False] and "MEASURED: every run" in out, (seen, [m.forks for m in machines], out))
    lightning = "nemotron-3.5-lightning-30b-a3b-q4_0"
    rc, out, machines = ask_test.fifth(d, program, image, lightning, pace, ["--ahead"], pace.NAMES, 6)
    new = [({any(l["const"][0x1d4:0x1e4]) for l in m.list if names[l["at"]] == "k_x_gd_q40"}, any(names[l["at"]] == "k_g_attn_128" for l in m.list)) for m in machines]
    ways = [({False}, False), ({True}, False), ({False}, True), ({True}, True)]
    t.check("Lightning, --ahead: both modes, the experts' rows as they are and fetched ahead", rc == 0 and new[:5] == ways + ways[:1] and new[5] in ways[1:] and
            "MEASURED: every run" in out, (new, out))
    for which in ask_test.REAL:
        rc, out, machines = ask_test.fifth(d, program, image, which, pace, ["--fast"], pace.NAMES, 6)
        t.check("%s, --fast: measured" % which, rc == 0 and "MEASURED: every run" in out, out)
    rc, out, machines = ask_test.fifth(d, program, image, "gemma-4-26b-a4b-it-ud-q4_k_m", pace, ["--ahead"], pace.NAMES, 1)
    t.check("Gemma, --ahead: not with this file", rc == -1 and "NOT RUN: not with this file" in out and not machines[0].list, out)
    rc, out, machines = ask_test.oss(d, program, image, pace, ["--next"], pace.NAMES, 6)
    new = [{names[l["at"]] for l in m.list} & {"k_x_gs_mx", "k_x_gs_q80", "k_fx_mx", "k_fx_q80"} for m in machines]
    t.check("gpt-oss, --next: fast mode with exact mode's products and with its own, in turn", rc == 0 and new == [{"k_x_gs_mx", "k_x_gs_q80"}, {"k_fx_mx", "k_fx_q80"}] * 3 and
            "fast mode alone" in out and "k_fx_mx" in out, (new, out))
    t.check("gpt-oss: gate and up are two matrices, the experts' sum is none", re.search(r"k_fx_glu_mx .*\n +384 x 320 .*, 4 experts a token", out) and not re.search(r"k_fx_(sum|quant).* at ", out), out)
    rc, out, machines = ask_test.fifth(d, program, image, "gemma-4-26b-a4b-it-ud-q4_k_m", pace, ["--next"], pace.NAMES, 1)
    t.check("Gemma, --next: not with this file", rc == -1 and "NOT RUN: not with this file" in out and not machines[0].list, out)
    rc, out, machines = ask_test.fifth(d, program, image, "gemma-4-26b-a4b-it-ud-q4_k_m", pace, ["--long"], pace.NAMES, 5)
    t.check("Gemma, --long: its part, and gate and up are two matrices", rc == 0 and "MEASURED: every run" in out and re.search(r"k_fx_glu_q4g_ge .*\n +1408 x 2816 .*, 8 experts a token", out), out)

    smi = os.path.join(d, "nvidia-smi")
    with open(smi, "w") as f:
        f.write("#!/bin/sh\necho $$ > " + smi + ".pid\nwhile :; do echo '2418, [N/A], 61.20, 55, 0x0000000000000004'; echo '300, [N/A], 9, 50, 0x0000000000000001'; sleep 0.05; done\n")
    os.chmod(smi, 0o755)
    path, os.environ["PATH"] = os.environ["PATH"], d + ":" + os.environ["PATH"]
    c, t0 = pace.Clocks(), time.time()
    time.sleep(0.5)
    said = c.between(t0, time.time())
    c.end()
    t.check("nvidia-smi is stopped at the end", t.ended(open(smi + ".pid").read()))
    os.remove(smi + ".pid")

    def hangs(*a):
        t.soon(smi + ".pid")
        time.sleep(60)
    keep = pace.runs, ask.right_file, ask.build, ask.available
    pace.runs, ask.right_file, ask.build, ask.available, t0 = hangs, lambda *a: True, lambda folder: program, lambda: 110.0, time.time()
    rc, out, log, left = t.job(program, [], pace, [file], 0)
    pace.runs, ask.right_file, ask.build, ask.available = keep
    t.check("and when the job is ended from outside", rc == 1 and time.time() - t0 < 20 and "stopped from outside" in out and
            t.ended(open(smi + ".pid").read()), out)
    os.environ["PATH"] = path
    t.check("the clocks", said == "300 to 2418 MHz, 9 to 61 W, 50 to 55 C, held back: 0x0000000000000004", said)
    subprocess.run(["rm", "-r", d], check=True)
    print("pace_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
