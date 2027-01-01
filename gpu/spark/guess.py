#!/usr/bin/env python3
"""guess.py -- a model that guesses its own next tokens (its MTP layer) on a DGX Spark's GPU: are the
answers the same bytes with and without guesses, and how fast are both?

    python3 gpu/spark/guess.py /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf

It downloads nothing: the file is yours, from huggingface.co, one of
  unsloth/Qwen3.6-35B-A3B-MTP-GGUF, commit 5bc3e238d916f48a861bac2f8a1990a0e9b7e98d,
  Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, 22,663,387,424 bytes (the repository without MTP in its name has a file
  of the same name without the layer)
  ornith-ai/Ornith-1.5-9B-GGUF, commit abdd624b12ebf020b767fff532ff44fe552b28c3,
  Ornith-1.5-9B-Q4_K_M.gguf, 5,780,090,816 bytes
  unsloth/Qwen4-35B-A3B-GGUF, commit 3260a77d6f04ad2a5b227b1915b6a1d148140fad, the two files in UD-IQ4_XS that
  ask.py knows: name the first, the second lies beside it
Its SHA-256 is checked before the GPU is opened, and any other file is refused.

It builds TIE's engine as ask.py does and starts it six times, one after the other: in exact and in fast
mode, each without guesses, with one guess a pass and with up to three.  Each time it asks for a program, for
a story and for the program again.  Every token and its probability has to be what the mode wrote without
guesses.  The first difference or failure ends the job, and nothing is tried again.

No root, nothing installed, no setting changed, no network.  It doesn't start with less free memory than
ask.py wants for a file of that size (50 GiB for Qwen3.6, 47 for Qwen4, 24 for the 9B), nor while another program computes
on the GPU.  The log goes to ~/tie-spark/logs.

Exit status: 0 the same bytes, 1 not, 2 this can't run here.
"""
import os
import re
import struct
import sys

import ask
import job
from look import note, say
from served import Engine, bench
from texts import TEXTS         # (tests/guess: served.py knows the way)

QWEN4 = ask.recorded("qwen4-35b-a3b-ud-iq4_xs")[0]
# name: bytes, SHA-256, and the facts of a second file beside it (Qwen4's n-gram table)
FILES = {os.path.basename(QWEN4["file"]): (QWEN4["bytes"], QWEN4["sha256"], QWEN4["ple"]),
         "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf": (22663387424, "0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b"),
         "Ornith-1.5-9B-Q4_K_M.gguf": (5780090816, "70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6")}
ASKED = "code", "prose", "code"
MOST = 96           # tokens an answer
LIMIT = 180         # seconds for each start of the engine, its file read anew
WAYS = ("without guesses", ["--guess", "off"]), ("one guess a pass", ["--guess", "auto", "--guess-layer", "1"]), (
    "up to three", ["--guess", "auto", "--guess-layer", "3"])


def once(program, path, args):
    """One start -> its frames, tokens/s, the engine's own words about its guesses; or None with the reason said"""
    two = ask.second_file(path)
    e, frames, rate, why = Engine(program, path, [*args, *(["--ple", two] if two else [])], LIMIT), [], [], ""
    read = e.read

    def kept():
        t, slot, p = read()
        frames.append((t, p[:16] + p[32:] if t == bench.DONE else p))       # (every frame, DONE's times left out)
        return t, slot, p
    try:
        e.ready()
        e.read = kept
        for name in ASKED:
            r = e.ask([TEXTS[name]], MOST, 0.0)[0]
            rate.append((len(r["ids"]) - 1) / max(r["write"], 1e-9))
    except (SystemExit, BrokenPipeError, struct.error) as x:
        if type(x) not in (SystemExit, BrokenPipeError, struct.error):      # (look.Stopped: somebody ends the job)
            raise
        why = str(x) or "the engine has ended"
    finally:
        status, lines = e.end()
    job.told(lines, status, bool(not why and status == 0), LIMIT)
    if why or status:
        say(why or "the engine ended with status %s" % status)
        return None
    m = re.search(r"guess-ahead: (.*)", "\n".join(lines))
    return frames, rate, m[1] if m else ""


def play(folder, path):
    size, sha, *more = FILES.get(os.path.basename(path), (0, ""))
    need, free = ask.needed({"bytes": size}), ask.available()
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if size and free < need:
        return 3
    if not size or not ask.right_file(path, {"bytes": size, "sha256": sha, "file": os.path.basename(path), **({"ple": more[0]} if more else {})}):
        say("wanted", "one of the three files that guess.py names, by its own name")
        return 6
    program = ask.build(folder)
    if not program:
        return 1
    table = []
    for mode in "exact", "fast":
        first = None
        for words, args in WAYS:
            got = once(program, path, ["--" + mode, *args])
            if not got:
                return 1
            frames, rate, guesses = got
            first = first or got
            same = frames == first[0]
            note("tokens/s: " + " ".join("%.2f" % r for r in rate))
            table.append("%s mode, %s: %s; %s tokens/s (%s)%s" % (
                mode, words, "the same bytes" if same else "OTHER BYTES", ", ".join("%.1f" % r for r in rate), ", ".join(ASKED),
                "; " + guesses if guesses else ""))
            say(table[-1])
            if not same:
                at = next((i for i, (a, b) in enumerate(zip(frames, first[0])) if a != b), min(len(frames), len(first[0])))
                say("the first difference", "frame %d of %d" % (at + 1, len(first[0])))
                return 4
            if first is not got and not guesses:
                say("the engine made no guesses: is the layer in this file?")
                return 5
    return 0


JOB = ("TIE on a DGX Spark: a model's own guesses", "guess",
       "Runs a model with a guessing layer on a DGX Spark's GPU, with and without its guesses.", play,
       {0: "RIGHT: the same bytes with and without guesses", 3: "NOT RUN: too little free memory", 4: "OTHER BYTES with guesses",
        5: "NO GUESSES were made", 6: "NOT RUN: another file"},
       "unsloth's Qwen3.6-35B-A3B-UD-Q4_K_M.gguf from the repository with MTP in its name (22,663,387,424 bytes), or ornith-ai's "
       "Ornith-1.5-9B-Q4_K_M.gguf (5,780,090,816), or unsloth's Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf (20,516,282,464, its second file beside it)")

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
