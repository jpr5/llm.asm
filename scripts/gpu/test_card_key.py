#!/usr/bin/env python3
"""test_card_key.py -- which card the NVIDIA engine takes a card for (gpu/bm/runtime/ops/cards.inc), without a GPU: by the chip that the driver names,
the SMs and the memory together.  The cards that TIE knows have their names; a card that shares its number of SMs with one of them, or
the chip, too, but not the memory, has none, and a driver that doesn't say the chip gives none.

Needs scripts/gpu/ops.sh, ops_sm120.sh and ops_sm70.sh run before; x86-64 Linux, nasm, GNU ld."""
import json
import os
import re
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# What NVIDIA's driver answered on the cards themselves (TIE_CARD=1 tieops), written down on December 30, 2026, driver 595.112.13: the chip, the SMs, MiB of
# memory (the A10G's by the same question as gpu/bm/linux/arch.asm's, with nobody else on the card and beside a model; the other two's out of nvidia-smi, whose total is that number)
L4, A10G, L40S = (0x194, 58, 23034), (0x172, 80, 23028), (0x192, 142, 46068)     # AWS g6.xlarge, g5.xlarge, g6e.xlarge
# build, SMs, Ada, chip (None: the known card that has so many; no answer of its own is written down yet), MiB; the name that it has to have
CASES = [
    ("ops", L4[1], 1, L4[0], L4[2], "CARD_L4"), ("ops", A10G[1], 0, A10G[0], A10G[2], "CARD_A10G"), ("ops", L40S[1], 1, L40S[0], L40S[2], "CARD_L40S"),
    ("ops", 142, 1, 0x192, 49140, "CARD_L40S"),         # an RTX 6000 Ada: the same chip, SMs and memory
    ("ops120", 82, 0, None, None, "CARD_PRO4500"), ("ops120", 188, 0, None, None, "CARD_PRO6000"), ("ops120", 48, 0, None, None, "CARD_SPARK"),
    ("ops70", 80, 0, None, None, "CARD_V100"),
    ("ops", 80, 1, 0x193, 16376, "CARD_NONE"),          # an RTX 4080 Super: Ada, with an A10G's SMs
    ("ops", 80, 0, 0x172, 12288, "CARD_NONE"),          # an RTX 3080 Ti: an A10G's chip and SMs, half its memory
    ("ops", 58, 1, 0x194, 12282, "CARD_NONE"),          # an RTX 4080 for laptops: an L4's, half its memory
    ("ops70", 80, 0, 0x140, 12288, "CARD_NONE"),        # a TITAN V
    ("ops", 58, 0, 0x172, 24564, "CARD_NONE"), ("ops", 142, 0, 0x172, 49140, "CARD_NONE"), ("ops", 58, 1, 0x192, 49140, "CARD_NONE"),
    ("ops", 80, 0, 0, 0, "CARD_NONE"),                  # the driver doesn't say
    ("ops120", 48, 0, 0x1b5, 12227, "CARD_NONE"),       # an RTX 5070: a DGX Spark's SMs
    ("ops120", 80, 0, 0x1b3, 16303, "CARD_NONE"), ("ops120", 58, 0, 0x1b5, 16303, "CARD_NONE"), ("ops120", 142, 0, 0x1b2, 98304, "CARD_NONE"),
    ("ops120", 82, 0, 0x1b2, 98304, "CARD_NONE"),
]

# A card without a name starts what a card of its generation with as many SMs starts: files whose operations have no other kernels than those of the tables
# of what has run.  Build, SMs, Ada, chip, MiB, the file (real-: the shape of a real one, tests/exact/gpu/real_files.json), exact mode
STARTS = [
    ("ops", 80, 0, 0x172, 12288, "synth-gptoss.gguf", 0), ("ops", 58, 1, 0x194, 12282, "synth-gptoss.gguf", 0),
    ("ops120", 48, 0, 0x1b5, 12227, "synth-q35moe-g4.gguf", 0), ("ops", 80, 1, 0x193, 16376, "real-gemma-4-12b-it-Q4_K_M.gguf", 1),
]


def link(build, sms, ada, chip, mib, exe):
    env = dict(os.environ, TRACE_SMS=str(sms), **({"TRACE_ADA": "1"} if ada else {}), **({} if chip is None else {"TRACE_CHIP": str(chip), "TRACE_MIB": str(mib)}))
    script, what = ("link120.sh", "ops") if build == "ops120" else ("link.sh", build)
    subprocess.run(["sh", TOP + "/scripts/gpu/trace/" + script, what, exe], check=True, env=env, stdout=subprocess.DEVNULL)


def starts(d):
    """-> how many of STARTS don't start"""
    sys.path.insert(0, TOP + "/tests/exact/gpu")
    import test_real_files as real
    bad = 0
    for i, (build, sms, ada, chip, mib, name, exact) in enumerate(STARTS):
        file = "%s/%s" % (d, name)
        if name.startswith("real-"):
            with open(TOP + "/tests/exact/gpu/real_files.json", encoding="utf8") as f:
                x = json.load(f)[name[5:]]
            real.write(file, x["keys"], x["tensors"], *real.shape_of(x["keys"]))
        elif not os.path.exists(file):
            subprocess.run([sys.executable, TOP + "/tests/exact/gpu/gen_fam_gguf.py", "--out", d, "--only", name], check=True, stdout=subprocess.DEVNULL)
        exe = "%s/s%d" % (d, i)
        link(build, sms, ada, chip, mib, exe)
        r = subprocess.run([exe, file, "ids", d + "/ids", "1"], cwd=d, env=dict(os.environ, TIE_CARD="1", TIE_EXACT=str(exact), TIE_MAX_SEQ="1024"), capture_output=True, text=True, errors="replace")
        ok = r.returncode == 0 and "CARD:0 " in r.stderr
        bad += not ok
        print("%s  %-6s %3d SMs, chip %#x, no name: %s, %s mode: %s" % ("ok  " if ok else "FAIL", build, sms, chip, name, "exact" if exact else "fast", "starts" if ok else r.stderr[-300:]), flush=True)
    return bad


def main():
    names = {n: eval(v.replace("|", "+")) for n, v in re.findall(r"^%define (CARD_\w+) +(0x\w+ \| \d+|\d+)", open(TOP + "/gpu/bm/runtime/ops/cards.inc").read(), re.M)}
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, TOP + "/aarch64/tests/gen_gguf.py", "--out", d], check=True, stdout=subprocess.DEVNULL)
        open(d + "/ids", "w").write("300,301,302")
        for i, (build, sms, ada, chip, mib, want) in enumerate(CASES):
            exe = "%s/t%d" % (d, i)
            link(build, sms, ada, chip, mib, exe)
            r = subprocess.run([exe, d + "/synth-g4-turns.gguf", "ids", d + "/ids", "1"], cwd=d, env=dict(os.environ, TIE_CARD="1", TIE_MAX_SEQ="64"), capture_output=True, text=True, errors="replace")
            m = re.search(r"CARD:(\d+)", r.stderr)
            got = {v: k for k, v in names.items()}.get(int(m[1]), m[1]) if m else "no answer: " + r.stderr[-200:]
            said = "one of the cards whose settings were measured" in r.stderr
            if got == want and said != (want == "CARD_NONE" and chip != 0):
                got = "%s, and the log %s" % (got, "says that it isn't known" if said else "doesn't say so")
            bad += got != want
            print("%s  %-6s %3d SMs%s, chip %s: %s%s" % ("ok  " if got == want else "FAIL", build, sms, ", Ada" if ada else "", "as the known card's" if chip is None else "%#x, %d MiB" % (chip, mib), got, "" if got == want else ", not " + want), flush=True)
        bad += starts(d)
    print("test_card_key: " + ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
