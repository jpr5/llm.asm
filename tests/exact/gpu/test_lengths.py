#!/usr/bin/env python3
"""test_lengths.py [--jobs N] [--only NAME] [--cards NAME,..] -- a model that starts has kernels for a prompt of every length.

The op runtime looks for each call's kernel when it records a chunk, and which rows of the pack are asked depends on how
many tokens the chunk has.  When a model starts, one token and one long chunk are recorded, so a length without a row shows
only at the prompt that has it.  Gemma 4 12B did so on Blackwell with 2,049 tokens: the last chunk's one row found no kernel
for the matrix after the gate.

Here every family's small file (gen_fam_gguf.py) is read by every build, as on each kind of card that TIE knows, in both
modes, in lengths around every number that a predicate asks for, and around the chunk: whole ones, and one, two and three
tokens more.  No GPU: the engines record on the tracing NVRM (scripts/gpu/trace).  A file that a build refuses at the
start is counted as refused.  At the end rows are taken out of a build's pack, and this has to find the lengths that miss them.

Needs build/gpu/ops, ops_sm120, ops_sm90 and ops_sm70 (scripts/gpu/ops*.sh; what isn't there is left out only with --cards)."""
import argparse
import concurrent.futures
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import test_packregs  # noqa: E402

MODELS = """synth-gh-g4 synth-gh-g6 synth-gm-a4b synth-gm-a4q synth-gm-ag synth-gm-e2b synth-gm-e2q synth-gm-g16 synth-gm-g8 synth-gm-g8a
synth-gm-g8b synth-gm-g8q synth-gptoss synth-gptoss-e synth-gptoss-q8 synth-gr-g4 synth-gr-h64 synth-ink-g3 synth-ink-gf synth-ink-gz
synth-ll-g4 synth-ll-g4u synth-ll-h64 synth-ll-q8 synth-mu-g16 synth-mu-mix synth-nl-g4 synth-nl-g5 synth-nm-f4 synth-nm-g4 synth-phi3-g4
synth-q2-g4 synth-q2-h64 synth-q35-27b synth-q35-g4 synth-q35-ud synth-q35moe-f4 synth-q35moe-f6 synth-q35moe-g4 synth-q36moe-f4
synth-q3moe-f4 synth-q3moe-g4""".split()
# name: the build, how it is linked with the tracing NVRM, what makes it that card
CARDS = {"l4": ("ops", "link.sh", {"CARD": "l4"}), "a10g": ("ops", "link.sh", {"CARD": "a10g"}), "l40s": ("ops", "link.sh", {"CARD": "l40s"}),
         "4500": ("ops", "link120.sh", {"TRACE_SMS": "82"}), "6000": ("ops", "link120.sh", {"TRACE_SMS": "188"}),
         "h100": ("ops90", "link120.sh", {"TRACE_SMS": "132"}), "v100": ("ops70", "link.sh", {})}
MODES = ({"TIE_FAST": "t"}, {"TIE_EXACT": "t"}, {"TIE_FAST": "0"}, {"TIE_EXACT": "1"})      # (t: the rows that no card has run, too)
SHORT = (1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 191, 193, 255, 256, 257)
CONTEXT = 6200


def lengths(chunk):
    return sorted(set(n for n in SHORT if n < chunk) | {k * chunk + d for k in (1, 2) for d in (-1, 0, 1, 2, 3, 17, 33)})


def run(engine, model, mode, chunk, work, most=CONTEXT):
    """-> refused?, the lengths that found no kernel, what else went wrong.  (tieops ends at the first of them, with status 1: it starts again behind it)"""
    ls, missed = [n for n in lengths(chunk) if n + 2 <= most], []
    while ls:
        with tempfile.TemporaryDirectory(dir=work) as d:
            args = []
            for n in ls:
                with open(os.path.join(d, "%d" % n), "w") as f:
                    f.write(",".join(str(300 + i * 7 % 600) for i in range(n)))
                args += ["-:%d" % n, "2"]
            env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
            r = subprocess.run([engine, model, "again", *args], cwd=d, env=dict(env, TIE_MAX_SEQ=str(CONTEXT), TIE_CHUNK=str(chunk), **mode),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
        err = r.stderr.decode("utf-8", "replace")
        if "ops: ready" not in err:
            return True, [], "" if "did not start" in err or "ops: " in err else "exit %d: %s" % (r.returncode, err[-300:])
        m = re.search(r"do not fit the context, (\d+) positions", err)
        if m and int(m[1]) < most:                              # (this file's own context is shorter: Phi-3's changes its RoPE there)
            return run(engine, model, mode, chunk, work, int(m[1]))
        done = len(re.findall(rb"^AGAIN [^\n]*\n", r.stdout, re.M))      # (prompts with their two tokens: their line has its end)
        no = re.search(r"no kernel for an op \(ops_err (\w+)", err)
        if done == len(ls) and not no and not r.returncode:
            break
        if not no or not r.returncode or done >= len(ls):       # (status 0 behind a pass that wasn't made, or an end for another reason)
            return False, missed, "status %d, %d of %d prompts done: %s" % (r.returncode, done, len(ls), err[-300:])
        missed.append((ls[done], no[1]))
        ls = ls[done + 1:]
    return False, missed, ""


def without(engine, out, op, kernel, mode):
    """A copy of the engine whose pack has no row for this operation with this kernel in this mode (PM_*, ops.inc) -> how many rows went"""
    p = test_packregs.Program(engine)
    b, at, gone = bytearray(p.b), p.syms["pack_table"], 0
    end = min(a for n, a in p.syms.items() if a > at and n.startswith("pack_table_end"))
    for row in range(at, end, test_packregs.PE_SIZE):
        va, off = next((s[1], s[0]) for s in p.segs if s[1] <= row < s[1] + s[3])
        i = row - va + off
        if struct.unpack_from("<I", b, i)[0] == op and struct.unpack_from("<I", b, i + 16)[0] & mode and struct.unpack_from("<Q", b, i + test_packregs.PE_KERNEL)[0] == p.syms[kernel]:
            struct.pack_into("<I", b, i, 0xFFFF)
            gone += 1
    with open(out, "wb") as f:
        f.write(b)
    os.chmod(out, 0o755)
    return gone


# (card, file, mode, operation (ops.inc), kernel, its rows' mode, the lengths that have to miss it): one for each fault that this has found
PLANTS = (("4500", "synth-gm-g16", 0, 27, "k_g_geglu", 0x800, lambda n, c: n % c == 1 and n > c),)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--only")
    ap.add_argument("--cards", default=",".join(CARDS))
    a = ap.parse_args()
    bad, refused, ran = 0, [], 0
    with tempfile.TemporaryDirectory(prefix="lengths-") as work:
        files = [m for m in MODELS if not a.only or a.only in m]
        for m in files:
            subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", work, "--only", m + ".gguf"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "longer.py"), "8192", os.path.join(work, m + ".gguf")], check=True, stdout=subprocess.DEVNULL)
        engines = {}
        for card in a.cards.split(","):
            build, link, more = CARDS[card]
            engines[card] = os.path.join(work, "trace-" + card)
            subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "trace", link), build, engines[card]], env=dict(os.environ, **more), check=True, stdout=subprocess.DEVNULL)
        jobs = [(card, m, i, chunk) for card in engines for m in files for i in range(len(MODES)) for chunk in (40, 512, 2048)]
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            for (card, m, i, chunk), (no, missed, wrong) in zip(jobs, pool.map(
                    lambda j: run(engines[j[0]], os.path.join(work, j[1] + ".gguf"), MODES[j[2]], j[3], work), jobs)):
                ran += not no
                if no:
                    refused.append((card, m, i))
                if missed or wrong:
                    bad += 1
                    print("FAIL  %-5s %-18s %s, chunks of %d: %s" % (card, m, " ".join("%s=%s" % x for x in MODES[i].items()), chunk,
                          wrong or "no kernel for %s tokens (ops_err %s)" % (", ".join(str(n) for n, _ in missed), missed[0][1])), flush=True)
            for card, m, i, op, kernel, pm, wants in PLANTS:
                if card not in engines or m not in files:
                    continue
                cut = os.path.join(work, "cut")
                gone = without(engines[card], cut, op, kernel, pm)
                _, missed, wrong = run(cut, os.path.join(work, m + ".gguf"), MODES[i], 40, work)
                want = [n for n in lengths(40) if wants(n, 40)]
                ok = gone and want and [n for n, _ in missed] == want and not wrong
                bad += not ok
                print("%s  %s without %s: %s" % ("ok  " if ok else "FAIL", m, kernel, "found at %s tokens" % ", ".join(map(str, want)) if ok else (gone, missed, wrong)))
        print("%d runs of %d lengths at least, %d refused at the start" % (ran, len(lengths(40)), len(refused)))
        for card in engines:
            print("  %-5s refuses: %s" % (card, " ".join(sorted({"%s(%s)" % (m[6:], "".join(str(i) for c, n, i in sorted(set(refused)) if (c, n) == (card, m))) for c, m, _ in refused if c == card})) or "none"))
    print("test_lengths: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
