#!/usr/bin/env python3
"""test_slots_auto.py FOLDER -- how many requests at a time the container's engine takes with SLOTS=auto, its own setting, and why, without a GPU.

FOLDER has the container's worker on the tracing NVRM (scripts/gpu/trace/link.sh) as on cards of 58, 80, 142 and 48 SMs (tie-gpu86-58 and
so on: L4, A10G, L40S, and one that has run nothing) and as on a Blackwell card (tie-gpu120).  Files with the shape of real models and zeros
for weights: four at a time where slots.inc's sl_ran has the model and the card, else one, with a line that says so; a number that the
customer asks for wins; and a card whose engine has no such passes takes one whatever is asked, and says that.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

import test_slots_memory as M


def ready(prog, model, mode, slots):
    """-> requests at a time as READY says, stderr"""
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([prog, "-m", model, "-c", "2048", "-t", "1", mode, "--slots", slots, "--worker"], stdin=subprocess.DEVNULL, capture_output=True, cwd=d, timeout=300)
    b = p.stdout
    if p.returncode or len(b) < 8 or b[5] != 0x81:
        return None, p.stderr.decode("utf-8", "replace")[-500:]
    n = struct.unpack_from("<I", b)[0]
    return struct.unpack_from("<I", b, 8 + n - 8)[0], p.stderr.decode("utf-8", "replace")


def main():
    folder, bad = os.path.abspath(sys.argv[1]), 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(M.ROOT, "aarch64/tests/gen_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        src = M.read(os.path.join(d, "synth-g4-turns.gguf"))
        files = {}
        for name, width in (("Qwen3-4B", 2560), ("Qwen3-8B", 4096), ("a width that no card has run", 1024)):
            files[name] = os.path.join(d, "%d.gguf" % width)
            M.write(files[name], src, *M.qwen3(width))
        for prog in ("tie-gpu86-58", "tie-gpu86-80", "tie-gpu86-142", "tie-gpu86-48", "tie-gpu120"):
            for name, slots, mode in (("Qwen3-4B", "auto", "--fast"), ("Qwen3-4B", "auto", "--exact"), ("Qwen3-4B", "3", "--fast"), ("Qwen3-8B", "auto", "--fast"), ("a width that no card has run", "auto", "--fast"),
                                      ("a width that no card has run", "6", "--fast")):
                none = prog == "tie-gpu120"
                ran = name in ("Qwen3-4B", "Qwen3-8B") and prog != "tie-gpu86-48"
                want = 1 if none else int(slots) if slots != "auto" else 4 if ran else 1
                line = r"one request at a time \(this GPU's engine takes no more" if none else "" if slots != "auto" else r"up to 4 requests at a time: tested" if ran else r"one request at a time: more aren't tested"
                got, t = ready(os.path.join(folder, prog), files[name], mode, slots)
                ok = got == want and re.search(line, t) is not None
                bad += not ok
                print("%s  %-14s %s, %s, SLOTS=%s: %s at a time%s" % ("ok  " if ok else "FAIL", prog, name, mode[2:], slots, got, "" if ok else ", not %d with /%s/: %s" % (want, line, t)), flush=True)
    print("test_slots_auto: " + ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
