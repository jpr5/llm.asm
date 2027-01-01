#!/usr/bin/env python3
"""settings_test.py ENGINE MODEL [--mode exact|fast] -- a setting that a GPU container's engine takes does something, or is answered.  No GPU:
ENGINE is a worker (scripts/gpu/vfio.sh) whose GPU runs nothing, MODEL a small file that it takes.

Every option and variable that gpu/vfio/worker.asm knows is given to it, each alone.  What the engine then says of itself (its lines and the
READY frame) has to be other than without the setting, or the setting is in SEEN, where stands who sees that it does something.  An option
that this table hasn't got fails, too: whoever adds one says what is to be seen of it."""
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# what is given, in the environment (NAME=) or as an argument; None: needed for every start
GIVEN = {"-m": None, "--worker": None, "-c": "64", "-t": "2", "--slots": "4", "--guess": "4", "--fast": "", "--fast-prompt": "", "--fast-native": "", "--exact": "", "--exact-q6": "",
         "--gpu-options": "chunk=7", "--ple": "MODEL", "--steer": "MODEL", "--mem-share": "2", "--chat-form": "77", "--max-request": "4096",
         "TIE_EXACT=": "1", "TIE_FAST=": "t", "TIE_DRAFT=": "1", "TIE_KEEP_MB=": "5", "TIE_PROVE=": "1"}
BESIDE = {"--fast": "TIE_EXACT", "--fast-prompt": "TIE_EXACT", "--fast-native": "TIE_EXACT"}      # (fast is what it runs without a word: compared beside a request for the other)
SEEN = {"--gpu-options": "the prompt's chunks: gpu/vfio/v710_test.py and scripts/gpu/exact_prompts.sh compare them with whole prompts",
        "TIE_KEEP_MB=": "the most that exact mode may keep of a mixture's rows on an NVIDIA card, and this model has none to keep",
        "--max-request": "a longer frame ends the engine: gpu/vfio/frames_fuzz.py", "TIE_FAST=": "rows that no card has run: scripts/gpu/test_steer.sh and the cards' sessions",
        "TIE_PROVE=": "a GPU that computes wrongly ends the start, and this one doesn't: gpu/vfio/odd_test.py (scripts/gpu/test_odd.sh)"}


def said(engine, model, more, env):
    """-> status, its lines without the addresses, the first frame"""
    p = subprocess.Popen([engine, "-m", model, "--worker", *more], env=dict({k: v for k, v in os.environ.items() if not k.startswith("TIE_")}, **env),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate(b"", 120)
    n = struct.unpack_from("<I", out)[0] if len(out) >= 8 else 0
    return p.returncode, re.sub(r"\b[0-9A-F]{16}\b", "", err.decode(errors="replace")), out[:8 + n]


def main():
    engine, model = map(os.path.abspath, sys.argv[1:3])
    with open(os.path.join(HERE, "worker.asm"), encoding="utf-8") as f:
        known = re.findall(r'^(?:f_|s_env_)\w+:\s+db "([^"]+)", 0', f.read(), re.M)
    plain, bad = said(engine, model, [], {}), []
    if plain[0] or not plain[2]:
        sys.exit("settings_test.py: the engine doesn't start: " + plain[1][-300:])
    for k in known + [k for k in GIVEN if k not in known]:
        if k not in GIVEN or k not in known:
            bad.append(k)
            print("FAIL %s: %s" % (k, "worker.asm has it, this test doesn't" if k in known else "worker.asm hasn't got it any more"))
            continue
        v = GIVEN[k]
        if v is None:
            continue
        v = model if v == "MODEL" else v
        env = {BESIDE[k]: "1"} if k in BESIDE else {}
        without = said(engine, model, [], env) if env else plain
        got = said(engine, model, [], {k[:-1]: v}) if k.endswith("=") else said(engine, model, [k] + [v] * bool(v), env)
        new = [x for x in got[1].split("\n") if x not in without[1].split("\n")]
        ok = got != without or k in SEEN
        bad += [] if ok else [k]
        print("%s %s %s: %s" % ("ok  " if ok else "FAIL", k, v if v != model else "FILE", (new or ["its READY frame"] if got != without else ["nothing here; " + SEEN[k] if ok else "nothing is said, and nothing is other than without it"])[0][:200]))
    print("settings_test: %d settings, %d without effect" % (len(known), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
