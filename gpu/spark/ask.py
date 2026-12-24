#!/usr/bin/env python3
"""ask.py -- Qwen3-4B or Qwen3.5-4B on a DGX Spark's GPU: four questions, each
answer checked token by token against the recorded one.

    python3 gpu/spark/ask.py /path/to/Qwen3-4B-Q4_K_M.gguf
    python3 gpu/spark/ask.py /path/to/Qwen3.5-4B-Q4_K_M.gguf [--how 0]

It downloads nothing: the file is yours, from huggingface.co, one of
  unsloth/Qwen3-4B-GGUF, commit 22c9fc8a8c7700b76a1789366280a6a5a1ad1120,
  2,497,281,312 bytes
  unsloth/Qwen3.5-4B-GGUF, commit e87f176479d0855a907a41277aca2f8ee7a09523,
  2,740,937,888 bytes
Its SHA-256 is checked before the GPU is opened, and any other file is refused.

It builds TIE's engine (gpu/arm64) with the system's as and ld in
~/tie-spark/build, starts it once, and asks the four questions twice, in exact
mode, whose answers are the same bytes on every machine.  The questions and the
right answers are the repository's (tests/exact/answers).  --how 0: without the
GPU's L2 cache and in small pages, for the case that something is wrong with them.
--how 11: with the kernels under test (gpu/bm/kernels/sm86/new120_rows.inc).

Like hello.py it needs no root, installs nothing, changes no setting and uses no
network.  It takes 5 to 7 GiB of memory and does not start with less than 16 GiB
free, nor while another program computes on the GPU.  It is over within 10
minutes (usually 2).  The first failure ends it, and nothing is tried again.  The
log goes to ~/tie-spark/logs.  The summary has no name, path, address or serial
number in it.

Exit status: 0 every token is right, 1 not, 2 this can't run here.
"""
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

import job
from look import note, say

ROOT = os.path.dirname(os.path.dirname(job.HERE))
ANSWERS = os.path.join(ROOT, "tests", "exact", "answers", "recorded")
MODELS = {"qwen3-4b-q4_k_m": 151645, "qwen3.5-4b-q4_k_m": 248046}       # and the token that ends a turn
LIMIT = 330         # seconds for the engine (it ends itself after 300)
CONTEXT, ROUNDS = 4096, 2


def recorded(which="qwen3-4b-q4_k_m"):
    """-> the file's facts, the questions: name, ids, the tokens to write, the right text, its log-probabilities' sum"""
    with open(os.path.join(ANSWERS, which + ".json")) as f:
        rec = json.load(f)
    with open(os.path.join(job.HERE, "ask.json")) as f:
        ids = json.load(f)[which]
    out = []
    for name, i in ids.items():
        a = rec["answers"][name]
        if hashlib.sha256(struct.pack("<%dI" % len(i), *i)).hexdigest() != a["prompt_sha256"]:
            raise SystemExit("ask.json: '%s' is not the recorded question" % name)
        out.append({"name": name, "ids": i, "want": a["output"] + ([MODELS[which]] if a["finish_reason"] == "stop" else []), "n": len(a["output"]),
                    "text": a["text"], "lnp": a["logprobs_sha256"]})
    return rec["model"], out


def model_of(path):
    """Which of the two a file is, by its size (right_file looks closer)"""
    for which in MODELS:
        model, questions = recorded(which)
        if os.path.exists(path) and os.path.getsize(path) == model["bytes"]:
            return model, questions
    return recorded()


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def right_file(path, model):
    try:
        size = os.path.getsize(path)
        if size == model["bytes"]:
            say("the file", "its SHA-256 is being computed")
        if size == model["bytes"] and checksum(path) == model["sha256"]:
            say("the file", "the right one, {:,} bytes".format(size))
            return True
        say("the file", "not the one this job is for ({:,} bytes).  Wanted: {}, {:,} bytes, SHA-256 {}".format(
            size, model["file"], model["bytes"], model["sha256"]))
    except OSError as e:
        say("the file", "can't be read: %s" % e.strerror)
    return False


def available():
    """GiB of memory that programs can still have"""
    try:
        with open("/proc/meminfo") as f:
            return int(re.search(r"MemAvailable:\s*(\d+)", f.read()).group(1)) / (1 << 20)
    except (OSError, AttributeError):
        return 0


def sums(lnp, n):
    """The record's sum over the first n log-probabilities that the engine printed"""
    return hashlib.sha256(b"".join(struct.pack("<Q", int(x, 16)) for x in lnp.split()[:n])).hexdigest()


def build(folder):
    """-> the engine, or None with the reason said"""
    d = os.path.join(folder, "arm64")
    p = subprocess.run(["sh", os.path.join(ROOT, "gpu", "arm64", "build.sh")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, env=dict(os.environ, BUILD_DIR=d, TOOL=""), timeout=300)
    if p.returncode:
        say("the engine could not be built:")
        for l in p.stdout.decode("utf-8", "replace").splitlines()[:20]:
            say("  " + l)
        return None
    return os.path.join(d, "tie-nv")


def judge(questions, lines):
    """The engine's lines against the record -> status; says each question's verdict and the speeds"""
    text, worst, speed = "\n".join(lines), 0, []
    reads = re.findall(r"^prompt \d+: (\d+) tokens in (\d+) us", text, re.M)
    wrote = re.findall(r"^answer \d+: (\d+) steps in (\d+) us, tokens((?: \d+)+)\n# lnp((?: [0-9a-f]+)+)", text, re.M)
    if len(reads) != len(questions) * ROUNDS or len(wrote) != len(reads):
        say("the engine answered %d of %d questions" % (len(wrote), len(questions) * ROUNDS))
        return 1
    for k, ((n, us), (steps, step_us, tokens, lnp)) in enumerate(zip(reads, wrote)):
        q = questions[k % len(questions)]
        got = [int(x) for x in tokens.split()]
        head = "%s%s: %s tokens read, %d written: " % (q["name"], ", again" if k >= len(questions) else "", n, len(got))
        at = next((i for i, (a, b) in enumerate(zip(got, q["want"])) if a != b), None)
        if at is not None or len(got) != len(q["want"]):
            say(head + "WRONG from token %d on: %s, not %s" % ((at or 0) + 1, got[at or 0], q["want"][at or 0]))
            note("written: %s" % got)
            worst = 2
        elif sums(lnp, q["n"]) != q["lnp"]:
            say(head + "the right tokens, but other probabilities than the record's")
            worst = worst or 5
        else:
            say(head + "right" + ("" if k >= len(questions) else ', "%s"' % " ".join(q["text"].split())[:60]))
        speed.append((int(n), int(us), int(steps), int(step_us)))
    say("")
    say("chip", re.search(r"^chip: (.*)", text, re.M).group(1))
    speed = speed[len(questions):]                      # the second time round
    n, us = max(s[:2] for s in speed)
    say("speed", "exact mode, first run: a prompt of %d tokens at %.0f tokens/s, answers at %.1f tokens/s" % (
        n, n * 1e6 / max(us, 1), sum(s[2] for s in speed) * 1e6 / max(sum(s[3] for s in speed), 1)))
    m = re.search(r"^model: ready in (\d+) ms", text, re.M), re.search(r"^memory: (\d+) MiB.*, (not )?in the GPU's L2 cache", text, re.M)
    if all(m):
        say("memory", "%.1f GiB taken, %sin the GPU's L2 cache; the model was ready after %.1f s" % (
            int(m[1].group(1)) / 1024, m[1].group(2) or "", int(m[0].group(1)) / 1000))
    return worst


def play(folder, path, a):
    model, questions = model_of(path)
    need = 8 + 3 * model["bytes"] / (1 << 30)           # (as main.s: 8 GiB stay free, three times the file)
    free = available()
    say("memory", "%.0f GiB available; this takes 5 to 7 and wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not right_file(path, model):
        return 6
    engine = build(folder)
    if not engine:
        return 1
    prompts = os.path.join(folder, "prompts")
    with open(prompts, "w") as f:
        for q in questions * ROUNDS:
            f.write(" ".join(map(str, [len(q["want"])] + q["ids"])) + "\n")
    lines = []
    status = job.attempt([engine, path, prompts, str(CONTEXT), str(LIMIT - 30), "-", "-", "-" if a.how is None else str(a.how)], LIMIT, lines)
    os.remove(prompts)
    return judge(questions, lines) if status == 0 else status


JOB = ("TIE on a DGX Spark: four questions to a model, twice", "ask",
       "Runs Qwen3-4B or Qwen3.5-4B on a DGX Spark's GPU and compares its answers with the recorded ones.", play,
       {0: "RIGHT: every token and its probability is exact mode's", 2: "OTHER TOKENS than the recorded ones",
        3: "NOT RUN: too little free memory", 5: "THE RIGHT TOKENS, but other probabilities", 6: "NOT RUN: another file"},
       "unsloth's Qwen3-4B-Q4_K_M.gguf (2,497,281,312 bytes) or Qwen3.5-4B-Q4_K_M.gguf (2,740,937,888 bytes)",
       lambda ap: ap.add_argument("--how", type=int, choices=range(16), help="how the engine asks for memory (gpu/spark/spark.inc)"))

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
