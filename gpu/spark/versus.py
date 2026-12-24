#!/usr/bin/env python3
"""versus.py -- TIE's exact mode, llama.cpp and vLLM one after the other on a
DGX Spark, with Qwen3-4B, as its owner has them installed.

    python3 gpu/spark/versus.py Qwen3-4B-Q4_K_M.gguf [--how N]
        [--llama-bench PATH] [--vllm 'COMMAND' --vllm-model FOLDER [--vllm-memory 0.3]]

One request at a time: a prompt of 512 and one of 4,096 tokens, then 128 tokens
written after each.  One run to warm up, then the median of five.  Each engine
has the GPU to itself, and this refuses to start one while something else
computes there.

TIE         the file of ask.py, exact mode.  --how: how it asks for memory (pace.py)
llama.cpp   the same file, llama-bench: every layer on the GPU, flash attention,
            pieces of 512 and of 2,048 tokens, of which the faster counts
vLLM        a checkpoint of its own, because its GGUF support is experimental and
            slow by its own word: Qwen/Qwen3-4B-AWQ, 4 bits like the file.
            COMMAND is what starts vLLM's Python (a virtual environment's python3,
            or docker run ... python3); it gets versus_vllm.py.  Prefix caching is
            off, or a prompt that is read again costs nothing.  Also 16 requests
            at once, which is what vLLM is made for and TIE can't do here yet

What is left out is said.  It downloads and installs nothing, needs no root, and
tells vLLM to send no usage statistics.  The summary has versions and speeds, no
names and no paths.

Exit status: 0 measured, 1 not, 2 this can't run here.
"""
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import ask
import job
import look
from look import note, say

SIZES, WRITE, ROUNDS, CONTEXT = (512, 4096), 128, 6, 4608       # (the first round warms up)
LIMITS = {"TIE": 240, "llama.cpp": 240, "vLLM": 900}


def prompts(questions):
    """The long question's ids, over and over: the same prompts for every engine that takes ids"""
    ids = next(q["ids"] for q in questions if q["name"] == "long")
    return {n: (ids * (n // len(ids) + 1))[:n] for n in SIZES}


def alone():
    """Does nothing compute on the GPU?  (An engine that has just ended may take a moment to go)"""
    for _ in range(10):
        n = look.apart("nvml").get("programs", [0])[0]
        if not n:
            return True
        time.sleep(1)
    say("  %d program(s) still compute on the GPU: not started" % n)
    return False


def outside(cmd, limit, env=()):
    """Runs a program of the owner's -> its standard output, or None with the reason said; the rest goes to the log"""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            p = subprocess.Popen(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ, **dict(env)))
        except OSError as e:
            say("  it can't be started: %s" % e.strerror)
            return None
        try:
            status = p.wait(limit)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)            # what this job started, and what that started
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            status = "no end within %d seconds" % limit
        out.seek(0), err.seek(0)
        text, more = out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")
    for l in more.splitlines()[-40:]:
        note("  " + l[:300])
    if status:
        say("  it ended badly: %s" % (status if isinstance(status, str) else "status %d" % status))
        return None
    return text


def tie(engine, path, folder, texts, how):
    """-> {("read" or "write", n): tokens/s}, what it is"""
    p = os.path.join(folder, "prompts")
    with open(p, "w") as f:
        for n in SIZES:
            f.write((" ".join(map(str, [WRITE + 1] + texts[n])) + "\n") * ROUNDS)
    lines = []
    status = job.attempt([engine, path, p, str(CONTEXT), str(LIMITS["TIE"] - 10), "-", "-", str(how)], LIMITS["TIE"], lines)
    os.remove(p)
    if status:
        return None
    text = "\n".join(lines)
    read = [int(x) for x in re.findall(r"^prompt \d+: \d+ tokens in (\d+) us", text, re.M)]
    wrote = [int(x) for x in re.findall(r"^answer \d+: %d steps in (\d+) us" % WRITE, text, re.M)]
    if len(read) != ROUNDS * len(SIZES) or len(wrote) != len(read):
        say("  it answered %d of %d prompts" % (len(wrote), ROUNDS * len(SIZES)))
        return None
    out = {}
    for i, n in enumerate(SIZES):
        part = slice(i * ROUNDS + 1, (i + 1) * ROUNDS)
        out["read", n] = n * 1e6 / statistics.median(read[part])
        out["write", n] = WRITE * 1e6 / statistics.median(wrote[part])
    version = re.search(r"tie-exact/([\d.]+)", text)
    return out, "tie-exact/%s, memory as --how %d" % (version.group(1) if version else "?", how)


def llama(bench, path):
    """llama-bench, twice: prompts, then writing after as many tokens as the prompts have"""
    every = [bench, "-m", path, "-ngl", "99", "-fa", "1", "-r", str(ROUNDS - 1), "-o", "json"]
    out, what = {}, ""
    for more in (["-p", ",".join(map(str, SIZES)), "-n", "0", "-ub", "512,2048"],
                 ["-p", "0", "-n", str(WRITE), "-d", ",".join(map(str, SIZES)), "-ub", "2048"]):
        note("  llama-bench " + " ".join(every[3:] + more))
        text = outside(every + more, LIMITS["llama.cpp"])
        if text is None:
            return None
        try:
            rows = json.loads(text[text.index("["):])
        except ValueError:
            say("  llama-bench gave no table")
            return None
        for r in rows:
            speed = statistics.median(r["samples_ts"]) if r.get("samples_ts") else r["avg_ts"]
            key = ("read", r["n_prompt"]) if r["n_prompt"] else ("write", r.get("n_depth", 0))
            note("  %s %d, pieces of %s: %.1f tokens/s" % (*key, r.get("n_ubatch"), speed))
            if key[1] in SIZES and speed > out.get(key, 0):
                out[key] = speed
            what = "build %s (%s), %s" % (r.get("build_number"), str(r.get("build_commit"))[:12], r.get("backends", "?"))
    return out, what


def vllm(command, model, folder, texts, share):
    given = os.path.join(folder, "versus.json")
    with open(given, "w") as f:
        json.dump({"prompts": {str(n): texts[n] for n in SIZES}, "write": WRITE, "rounds": ROUNDS, "context": CONTEXT, "memory": share}, f)
    text = outside(shlex.split(command) + [os.path.join(job.HERE, "versus_vllm.py"), model, given], LIMITS["vLLM"])
    os.remove(given)
    if text is None:
        return None
    line = next((l for l in reversed(text.splitlines()) if l.startswith('{"versus"')), None)
    if not line:
        say("  it gave no numbers")
        return None
    r = json.loads(line)["versus"]
    out = {}
    for n in SIZES:
        one, all_ = r["one"][str(n)], r["all"][str(n)]          # until the first token; until the last
        out["read", n] = n / statistics.median(one)
        out["write", n] = WRITE / (statistics.median(all_) - statistics.median(one))
    out["many", 512] = r["many"]
    return out, "vLLM %s, PyTorch %s, %s weights" % (r["vllm"], r["torch"], r["weights"])


def options(ap):
    ap.add_argument("--how", type=int, default=0, choices=range(8), help="how TIE asks for memory (pace.py's best)")
    ap.add_argument("--llama-bench", help="the owner's llama-bench")
    ap.add_argument("--vllm", help="the command that starts vLLM's Python")
    ap.add_argument("--vllm-model", help="a checkpoint for vLLM: Qwen/Qwen3-4B-AWQ's folder")
    ap.add_argument("--vllm-memory", type=float, default=0.3, help="the share of the memory that vLLM may take")


def play(folder, path, a):
    model, questions = ask.recorded()
    free = ask.available()
    need = max(8 + 3 * model["bytes"] / (1 << 30), 128 * a.vllm_memory + 16 if a.vllm else 0)
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not ask.right_file(path, model):
        return 6
    engine = ask.build(folder)
    if not engine:
        return 1
    texts, table = prompts(questions), []
    parts = [("TIE", "exact mode, 4 bits", lambda: tie(engine, path, folder, texts, a.how)),
             ("llama.cpp", "the same file", a.llama_bench and (lambda: llama(a.llama_bench, path))),
             ("vLLM", "its own checkpoint", a.vllm and a.vllm_model and (lambda: vllm(a.vllm, a.vllm_model, folder, texts, a.vllm_memory)))]
    for name, words, part in parts:
        say("")
        if not part:
            say(name + ": left out, no command for it was given")
            continue
        say("%s, %s:" % (name, words))
        got = part() if alone() else None
        if not got and name == "TIE":
            return 1
        if got:
            say("  " + got[1])
            table.append((name, got[0]))
    say("")
    say("tokens/s, one request, the median of %d" % (ROUNDS - 1))
    say("%-11s%12s%12s%16s%16s" % ("", "read 512", "read 4,096", "write at 512", "write at 4,096"))
    for name, got in table:
        say("%-11s" % name + "".join("%*s" % (w, "%.*f" % (k[0] == "write", got[k]) if k in got else "-") for w, k in (
            (12, ("read", 512)), (12, ("read", 4096)), (16, ("write", 512)), (16, ("write", 4096)))))
    many = next((got["many", 512] for _, got in table if ("many", 512) in got), None)
    if many:
        say("vLLM, 16 requests at once, 512 tokens read each: %.0f tokens/s written in all; TIE and llama-bench: not measured" % many)
    say("TIE's answers are the same bytes on every machine.  The other two don't promise that, and may round more.")
    return 0 if len(table) == sum(bool(p[2]) for p in parts) else 7


JOB = ("TIE on a DGX Spark, job 6: beside llama.cpp and vLLM", "j6-versus",
       "Measures TIE's exact mode, llama.cpp and vLLM with Qwen3-4B on a DGX Spark, one after the other.", play,
       {0: "MEASURED", 1: "NOT MEASURED: TIE's part did not end well", 3: "NOT RUN: too little free memory", 6: "NOT RUN: another file",
        7: "MEASURED, but not all of them"},
       "Qwen3-4B-Q4_K_M.gguf, unsloth's, 2,497,281,312 bytes", options)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
