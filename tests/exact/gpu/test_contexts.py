#!/usr/bin/env python3
"""test_contexts.py [TIEOPS]: every graph can be recorded at every context size, without a GPU.

A kernel can have a longest cache it reads; a pack whose rows all stop there has no kernel for the attention of a
longer one, and the model does not start on a card with room for it (Qwen3.5-35B-A3B in exact mode on an L40S, from
65,536 on, when 24 GB cards never got there). For small files of each family's types (gen_fam_gguf.py), their
context_length made 262,144: tieops with no GPU behind it (its "null" commands) records the decode graph and a
prompt's at each context, in fast and in exact mode. The context may come out smaller, and the engine then says so.
And tieops itself: ids, bench, score and probe refuse ids that do not fit the context, and probe an operation whose
output is not kept in float32.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONTEXTS = [1 << k for k in range(9, 19)] + [4992, 65024, 99968]    # (the exact kernels of groups of 8 want a multiple of 32)


def main():
    tieops = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/gpu/ops/tieops"))
    bad = n = 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        ids = os.path.join(d, "ids")
        with open(ids, "w") as f:
            f.write(",".join(str(300 + i) for i in range(40)))
        for name in sorted(x for x in os.listdir(d) if x.endswith(".gguf")):
            path = os.path.join(d, name)
            with open(path, "r+b") as f:
                b = f.read(1 << 16)
                at = b.index(b".context_length") + len(b".context_length")
                assert struct.unpack_from("<I", b, at)[0] == 4          # a u32
                f.seek(at + 4)
                f.write(struct.pack("<I", 1 << 18))
            # t: whatever GPU this is not, and rows that no card has run. Fast mode's experts take the real files' shapes,
            # not these, and the UD file's types have no exact rows
            for exact in ("t",) if "moe" in name else ("",) if "-ud" in name else ("", "t"):
                wrong, less = [], set()
                for c in CONTEXTS:
                    env = dict(os.environ, TIE_MAX_SEQ=str(c), **({"TIE_EXACT": exact} if exact else {"TIE_FAST": "t"}))
                    r = subprocess.run([tieops, path, "nullids", ids, "2"], env=env, capture_output=True, timeout=300)
                    t = r.stderr.decode("utf-8", "replace")
                    n += 1
                    if r.returncode or "ops: ready" not in t or "no kernel" in t or "out of" in t:
                        wrong.append("%d: exit %d, %s" % (c, r.returncode, " ".join(re.findall(r"^ops: (?:no|out).*", t, re.M))[:90]))
                    less |= set(re.findall(r"^ops: context (\d+), the most", t, re.M))
                bad += bool(wrong)
                print("%s  %-22s %s%s%s" % ("FAIL" if wrong else "ok  ", name, "exact" if exact else "fast ",
                                            "  at most " + ", ".join(sorted(less)) if less else "", "  " + "; ".join(wrong) if wrong else ""), flush=True)
        name = os.path.join(d, "synth-ll-g4.gguf")
        ops, out = os.path.join(d, "ops"), os.path.join(d, "out")
        with open(ops, "w") as f:
            f.write("1 64\n2 64\n3 64\n9999 64\n")

        def run(ctx, *cmd):
            if os.path.exists(out):
                os.remove(out)
            r = subprocess.run([tieops, name, *cmd], env=dict(os.environ, TIE_MAX_SEQ=str(ctx), TIE_DUMP_LOGITS=out), capture_output=True, timeout=300)
            return r.returncode, re.findall(r"^tieops: (the prompt and|probe: op \d+: [a-z]+)", r.stderr.decode("utf-8", "replace"), re.M), \
                os.path.getsize(out) if os.path.exists(out) else 0
        no = (1, ["the prompt and"], 0)
        big = os.path.join(d, "big")
        with open(big, "w") as f:
            f.write("5 6 %d\n" % (2 ** 32 + 7))

        def says(line, *cmd, **more):
            """whether it ends with exit status 1 and that line: before anything is written past a table's end"""
            r = subprocess.run([tieops, name, *cmd], env=dict(os.environ, TIE_MAX_SEQ="512", **more), capture_output=True, timeout=300)
            return r.returncode, line in r.stderr.decode("utf-8", "replace")
        for what, got, want in (                                        # (40 ids)
                ("ids that fit", run(41, "nullids", ids, "2")[:2], (0, [])), ("ids, one too long", run(40, "nullids", ids, "2"), no),
                ("score that fits", run(40, "nullscore", ids, "40", "10", "10")[:2], (0, [])),
                ("score, one too long", run(39, "nullscore", ids, "40", "10", "10"), no),
                ("score, shorter sequences", run(39, "nullscore", ids, "20", "10", "10")[:2], (0, [])),
                ("ids, a number of tokens that comes round", says("do not fit", "nullids", ids, str(2 ** 64 - 38)), (1, True)),
                ("bench, the same", says("do not fit", "nullbench", "5", str(2 ** 64 - 3)), (1, True)),
                ("an id that comes round", says("past the model's vocabulary", "nullids", big, "2"), (1, True)),
                ("slots, more rows than a pass has", says("a pass has 16 rows", "nullslots", "0", "8", ids, TIE_GUESS="15x"), (1, True)),
                ("probe, one too long", run(39, "nullprobe", ids, ops), no),
                ("probe, fast: op 2 has no float32 output", run(40, "nullprobe", ids, ops),
                 (1, ["probe: op 2: not", "probe: op 9999: the"], 2 * 64 * 4))):
            n += 1
            bad += got != want
            print("%s  tieops, %s%s" % ("ok  " if got == want else "FAIL", what, "" if got == want else "  %s, not %s" % (got, want)), flush=True)
    print("test_contexts: %s (%d starts)" % ("%d FAILED" % bad if bad else "ok", n))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
