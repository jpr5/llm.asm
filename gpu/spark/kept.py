#!/usr/bin/env python3
"""kept.py -- a prompt that goes on from a kept one, on a DGX Spark's GPU: is its answer the one that it gets when it is read cold?

    python3 gpu/spark/kept.py /path/to/FILE.gguf        one of the files that ask.py knows

It builds TIE's engine as ask.py does and starts it once, in exact mode, as the server does.  It asks ask.py's long recorded question, whose answer has to be
the recorded one.  Then another one, which begins like it and ends otherwise, and the long one again, which goes on from what the engine kept.  Every token
and every probability of that answer has to be what it was the first time.

No root, nothing installed, no setting changed, no network, and it wants as much free memory as ask.py.  The log goes to ~/tie-spark/logs."""
import struct
import sys

import ask
import job
import served
from look import note, say

LIMIT = 300


def play(folder, path):
    model, questions = ask.model_of(path)
    need, free = ask.needed(model), ask.available()
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not ask.right_file(path, model):
        return 6
    if not ask.read_questions(path, questions):
        return 8
    program = ask.build(folder)
    if not program:
        return 1
    q = next(q for q in questions if q["name"] == "long")
    ids, most = q["ids"], len(q["want"])
    part = len(ids) * 3 // 4
    two = ask.second_file(path)
    e, got, why = None, [], ""
    try:
        e = served.Engine(program, path, ["--exact", *(["--ple", two] if two else [])], LIMIT)
        e.ready()
        for words, prompt, owner in (("cold", ids, b"C"), ("another one, which begins like it", ids[:part] + ids[:40], b"K"), ("going on from that one", ids, b"K")):
            frames, kept = e.tokens(prompt, most, owner * 32)
            tokens = [struct.unpack_from("<I", p)[0] for t, p in frames if t == served.bench.TOKEN]
            say(words, "%d tokens read, %d of them kept; %d written" % (len(prompt), kept, len(tokens)))
            note("tokens: %s" % " ".join(map(str, tokens)))
            got.append((frames, kept, tokens))
    except (SystemExit, BrokenPipeError, struct.error) as x:
        if type(x) not in (SystemExit, BrokenPipeError, struct.error):          # (look.Stopped: somebody ends the job)
            raise
        why = str(x) or "the engine has ended"
    status, lines = e.end() if e else (None, [])
    for l in lines:
        (say if why or status else note)(l)
    if why or status:
        say(why or "the engine ended with status %s" % status)
        return 1
    cold, _, again = got
    if not cold[2] or cold[2] != q["want"][:len(cold[2])] or len(cold[2]) < most - 1:      # (the token that ends a turn isn't handed out)
        say("cold", "OTHER TOKENS than the recorded ones")
        return 2
    if not again[1]:
        return 5
    if again[0] != cold[0]:
        at = next((i for i, (a, b) in enumerate(zip(again[0], cold[0])) if a != b), min(len(again[0]), len(cold[0])))
        say("the first difference", "frame %d of %d" % (at + 1, len(cold[0])))
        return 4
    return 0


JOB = ("TIE on a DGX Spark: a prompt that goes on from a kept one", "kept",
       "Reads a prompt cold and behind a kept one on a DGX Spark's GPU, in exact mode, and compares the answers.", play,
       {0: "RIGHT: the same tokens and probabilities as cold", 2: "OTHER TOKENS than the recorded ones", 3: "NOT RUN: too little free memory",
        4: "ANOTHER ANSWER behind the kept prompt", 5: "NOTHING WAS KEPT", 6: "NOT RUN: another file", 8: "NOT RUN: the questions could not be made from the file"}, ask.FILES)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
