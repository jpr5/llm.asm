#!/usr/bin/env python3
"""ask.py -- four questions to a model on a DGX Spark's GPU, each answer checked token by
token against the recorded one: Qwen3-4B, Qwen3.5-4B, Nemotron 3 Nano 4B, or a mixture of
experts, gpt-oss-20b, Qwen3.6-35B-A3B, Qwen3.5-35B-A3B, Qwen4-35B-A3B, Gemma 4 26B-A4B or
Nemotron 3.5 Lightning 30B-A3B.

    python3 gpu/spark/ask.py /path/to/Qwen3-4B-Q4_K_M.gguf
    python3 gpu/spark/ask.py /path/to/Qwen3.5-4B-Q4_K_M.gguf [--how 0]
    python3 gpu/spark/ask.py /path/to/gpt-oss-20b-MXFP4.gguf

It downloads nothing: the file is yours, from huggingface.co, one of
  unsloth/Qwen3-4B-GGUF, commit 22c9fc8a8c7700b76a1789366280a6a5a1ad1120,
  2,497,281,312 bytes
  unsloth/Qwen3.5-4B-GGUF, commit e87f176479d0855a907a41277aca2f8ee7a09523,
  2,740,937,888 bytes
  ggml-org/gpt-oss-20b-GGUF, commit 41e8a94d15d62070b36cf4553a0250717ecf46b8,
  12,109,566,624 bytes
  unsloth/Qwen3.6-35B-A3B-GGUF, commit a483e9e6cbd595906af30beda3187c2663a1118c,
  Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, 22,134,528,992 bytes
  unsloth/Qwen3.5-35B-A3B-GGUF, commit bc014a17be43adabd7066b7a86075ff935c6a4e2,
  Qwen3.5-35B-A3B-Q4_K_M.gguf, 22,016,023,168 bytes
  unsloth/Qwen4-35B-A3B-GGUF, commit 3260a77d6f04ad2a5b227b1915b6a1d148140fad, two
  files in UD-IQ4_XS, 20,516,282,464 and 11,520,258,240 bytes: name the first, the
  second (its n-gram table) lies beside it
  unsloth/gemma-4-26B-A4B-it-GGUF, commit c099eb48e663fd284577b04978a94ffccb261841,
  gemma-4-26B-A4B-it-UD-Q4_K_M.gguf, 16,947,541,728 bytes
  ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF, commit
  75d8aba6a80eb9481ae3802f39ed8abb06d6e2e0, 18,898,091,616 bytes
  nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF, commit ba223d14e45525f7fae81db77ea8cabeb2fc6c25,
  2,837,072,864 bytes
Its SHA-256 is checked before the GPU is opened, and any other file is refused.

It builds TIE's engine (gpu/arm64) with the system's as and ld in
~/tie-spark/build, starts it once, and asks the four questions twice, in exact
mode, whose answers are the same bytes on every machine.  The questions and the
right answers are the repository's (tests/exact/answers).  --how 0: without the
GPU's L2 cache and in small pages, for the case that something is wrong with them.
--how 547, with --fast 563: the two Qwen 4B files as the engine read them before December 28, 2026.
--fast: each question once in exact mode, checked as always, and once in fast mode,
which may round as it likes: how far its scores are from exact mode's after the prompt
and after each written token, as long as both wrote the same.  The scores take some 100 MB
in ~/tie-spark/build until the end.  With --how 115 none of a prompt's matrices is in 8 bits, with
1075 all but the Q6_K ones of 1,024 rows (gpu/spark/spark.inc, HOW_NEXT and HOW_FEW6).  With Nemotron 3.5 Lightning --how 291: its
experts' rows fetched ahead into the L2 cache, under test (HOW_AHEAD), in both modes.  With
gpt-oss-20b --how 563: fast mode without its own programs for a prompt's experts.
A mixture of experts has more under test: --how 4131, the experts' converted rows kept beside the model (HOW_KEEP; fast mode keeps its few by itself), for Qwen's 35Bs in
exact mode, up to 22 GiB more, where 16 GiB stay free; with --fast --how 32819 fast mode's
own programs for prompts of 16 tokens on, not of 128 (HOW_FEW; Qwen4 has them by itself), and 16435 chunks of 2,048 tokens (HOW_LONG) for
Lightning, which reads 512 at once by itself; for any file 524323, with --fast 524339: a prompt's rows are looked at before the last layer, and one that isn't finite ends the run (HOW_LOOK).  parts() has them all and together() their sum.

Like hello.py it needs no root, installs nothing, changes no setting and uses no
network.  With a file of 2.5 GB it takes 5 to 7 GiB of memory and does not start with less
than 16 GiB free, with gpt-oss-20b not with less than 31, with Gemma 40, with Lightning 44, with the 35Bs 50; nor does it while another program computes on the GPU.  It is over within 10
minutes (usually 2).  The first failure ends it, and nothing is tried again.  The
log goes to ~/tie-spark/logs.  The summary has no name, path, address or serial
number in it.

Exit status: 0 every token is right, 1 not, 2 this can't run here.
"""
import argparse
import array
import hashlib
import heapq
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import sys

import job
import words
from look import note, say

ROOT = os.path.dirname(os.path.dirname(job.HERE))
os.environ.update(TIE_EXACT="t", TIE_FAST="t")  # these jobs are what a model's first run on a Spark is (gpu/arm64/main.s, allowed)
ANSWERS = os.path.join(ROOT, "tests", "exact", "answers", "recorded")
MODELS = {"qwen3-4b-q4_k_m": 151645, "qwen3.5-4b-q4_k_m": 248046, "gpt-oss-20b-mxfp4": 200002, "qwen3.6-35b-a3b-ud-q4_k_m": 248046,
          "qwen3.5-35b-a3b-q4_k_m": 248046, "qwen4-35b-a3b-ud-iq4_xs": 248046, "gemma-4-26b-a4b-it-ud-q4_k_m": 106,
          "nemotron-3.5-lightning-30b-a3b-q4_0": 11, "nemotron-3-nano-4b-q4_k_m": 11}             # and the token that ends a turn
QUESTIONS = "capital", "turns", "code", "long"
LIMIT = 330         # seconds for the engine (it ends itself after 300)
CONTEXT, ROUNDS = 4096, 2
EXACT, FAST = 35, 51                    # tie-nv's HOW (gpu/spark/spark.inc)
LONG, KEEP, FEW, LOOK = 16384, 4096, 32768, 524288    # ... HOW_LONG, HOW_KEEP, HOW_FEW, HOW_LOOK
BEFORE = 512 | 8                        # ... HOW_BEFORE, HOW_NEW: none of what a card takes by itself
# Fast mode's limit, the one that the other cards are held to (docs/GPU-OPS.md): right after a prompt in the chat format at most this KL
# divergence from exact mode, and the same first choice.  While it writes there is no limit: from some word on it may choose others
NEAR = 0.05
# Qwen4's experts are nearly tied, so that any rounding chooses others, on every card: after 60 chats its fast mode was further than that at 34 to 38
# of them on an A10G, an L4 and an L40S, with a median of 0.06 to 0.08 and 1.1 to 4.1 at most.  It has to be as near here, and to
# choose exact mode's word where exact mode is surer than SURE
TIED, SURE = (0.08, 4.1), 0.8


def recorded(which="qwen3-4b-q4_k_m"):
    """-> the file's facts, the questions: name, ids (None: words.py makes them from the file, for the sum in "sha"), the tokens
    to write, the right text, its log-probabilities' sum"""
    with open(os.path.join(ANSWERS, which + ".json")) as f:
        rec = json.load(f)
    with open(os.path.join(job.HERE, "ask.json")) as f:
        known = json.load(f)                            # (all of Qwen3.5's and Qwen3.6's read the same ids)
    ids = known.get("qwen3.5-4b-q4_k_m" if which.startswith(("qwen3.5-", "qwen3.6-")) else which) or dict.fromkeys(QUESTIONS)
    out, four = [], which.startswith("qwen4-")
    for name, i in ids.items():
        a = rec["answers"][name]
        if i and words.digest(i) != a["prompt_sha256"]:
            raise SystemExit("ask.json: '%s' is not the recorded question" % name)
        out.append({"name": name, "ids": i, "sha": a["prompt_sha256"], "want": a["output"] + ([MODELS[which]] if a["finish_reason"] == "stop" else []), "n": len(a["output"]),
                    "text": a["text"], "lnp": a["logprobs_sha256"], "like": known["qwen3.5-4b-q4_k_m"][name] if four else None})
    return rec["model"], out


def read_questions(path, questions):
    """The ids that the record doesn't have, from the file's own vocabulary -> they are what was recorded"""
    names = [q["name"] for q in questions if not q["ids"]]
    try:
        like = {q["name"]: q["like"] for q in questions if q.get("like")}
        made = words.qwen4(path, like) if like else words.prompts(path, names) if names else {}
    except (ValueError, KeyError, struct.error) as e:
        say("the questions", "the file's vocabulary could not be read: %r" % e)
        return False
    for q in questions:
        q["ids"] = q["ids"] or made[q["name"]]
        if q["name"] in made and words.digest(q["ids"]) != q["sha"]:
            say("the questions", "'%s' is not in the recorded question's token ids (%d of them)" % (q["name"], len(q["ids"])))
            note("ids: %s" % q["ids"])
            return False
    return True


def model_of(path):
    """Which of these a file is, by its size (right_file looks closer)"""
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


def second_file(path):
    """Qwen4's n-gram table, a file of its own beside the model's; None for the others"""
    folder, name = os.path.split(path)
    return os.path.join(folder, name.replace("-00001-of-00002", "-00002-of-00002")) if "-00001-of-00002" in name else None


def rest(path, *profile):
    """The engine's last arguments: a file for its profile, Qwen4's second file"""
    two = second_file(path)
    return [*(profile or "-"), two] if two else [*profile]


def ran():
    """What a DGX Spark has run right: kernels with the sums of their bytes (gpu/chips.tsv)"""
    with open(os.path.join(ROOT, "gpu", "chips.tsv")) as f:
        return {k for c in (l.rstrip("\n").split("\t") for l in f) if c[0] == "ran" and c[3] == "GB20B" for k in c[8].split()}


def started(profile, words):
    """Which kernels a run started, by its profile, and which of them no DGX Spark has run right with today's bytes (ran).  The log has
    all of them with their sums, as a row there wants them"""
    import pace
    spec = importlib.util.spec_from_file_location("gen", os.path.join(ROOT, "gpu", "arm64", "gen.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    sums, known = gen.sums(), ran()
    here = ["%s=%s" % (k, sums.get(k)) for k in sorted({l[0] for g in pace.graphs(profile) for l in g["launches"]})]
    new = [k.split("=")[0] for k in here if k not in known]
    say("kernels", "%s started %d, %s" % (words, len(here), "%d of them for the first time on a DGX Spark with these bytes: %s" % (len(new), " ".join(new)) if new else
                                          "and a DGX Spark has run each of them with these bytes"))
    note("kernels, %s: %s" % (words, " ".join(here)))


def culprit(lines):
    """The engine has a clock on every launch here, so that it can say which one did not end: its name"""
    import pace
    m = re.search(r"^the launch that did not end: .*, kernel 0x([0-9a-f]+)", "\n".join(lines), re.M)
    if m:
        say("that kernel", pace.kernels().get(int(m.group(1), 16), "none of the pack's"))


def right_file(path, model):
    if "ple" in model and not right_file(second_file(path) or "", model["ple"]):
        return False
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


def answers(lines):
    """The engine's lines -> [(tokens read, us)], [(steps, us, tokens, log-probabilities)]"""
    text = "\n".join(lines)
    return (re.findall(r"^prompt \d+: (\d+) tokens in (\d+) us", text, re.M),
            re.findall(r"^answer \d+: (\d+) steps in (\d+) us, tokens((?: \d+)+)\n# lnp((?: [0-9a-f]+)+)", text, re.M))


def apart(a, b):
    """Two rows of scores (f32) -> the KL divergence of B's choice from A's, both first choices, and how far apart the
    log-probabilities of A's first ten choices are at most"""
    p, q = array.array("f", a), array.array("f", b)
    if not all(map(math.isfinite, q)):
        return math.inf, p.index(max(p)), -1, math.inf
    mp, mq = max(p), max(q)
    x = [math.exp(v - mp) for v in p]
    lp, lq = math.log(math.fsum(x)), math.log(math.fsum(math.exp(v - mq) for v in q))
    off = mp + lp - mq - lq
    return (max(0.0, math.fsum(e * (u - v - off) for e, u, v in zip(x, p, q)) / math.exp(lp)), p.index(mp), q.index(mq),
            max(abs(p[i] - q[i] - off) for i in heapq.nlargest(10, range(len(p)), p.__getitem__)))


def sure(a):
    """A row of scores (f32) -> the probability of its first choice"""
    p = array.array("f", a)
    m = max(p)
    return 1 / math.fsum(math.exp(v - m) for v in p)


def further(after, tied):
    """after: for each prompt, right after it, (the KL divergence, the same first choice?, how sure exact mode was) -> is fast mode further from exact mode than on the other cards?"""
    far = [kl for kl, _, _ in after]
    if not tied:
        return any(not kl <= NEAR or not same for kl, same, _ in after)
    return not (sorted(far)[len(far) // 2] <= TIED[0] and max(far) <= TIED[1]) or any(not same and p > SURE for _, same, p in after)


def beside(engine, path, folder, questions, fast, model=None):
    """Exact mode, then fast mode: each question once, and the scores of both"""
    prompts, files, got = os.path.join(folder, "prompts"), [os.path.join(folder, n) for n in ("scores-exact", "scores-fast")], []
    profiles = [f + ".launches" for f in files]
    try:
        with open(prompts, "w") as f:
            for q in questions:
                f.write(" ".join(map(str, [len(q["want"])] + q["ids"])) + "\n")
        for how, words, file, profile in ((EXACT, "exact mode", files[0], profiles[0]), (fast, "fast mode" + ("" if fast == FAST else ", --how %d" % fast), files[1], profiles[1])):
            say("")
            say(words + ":")
            lines = []
            status = job.attempt([engine, path, prompts, str(CONTEXT), str(LIMIT - 30), file, "-", str(how), *rest(path, profile)], LIMIT, lines)
            if status:
                culprit(lines)
                return status
            if how == EXACT:
                worst = judge(questions, lines, 1)
                if worst:
                    return worst
            got.append(answers(lines))
            started(profile, words)
            if not looked(lines, questions, model, how):
                return 9
        reads, wrote = got[1]
        rows = sum(len(q["want"]) for q in questions)
        size = os.path.getsize(files[0]) // rows
        if len(wrote) != len(questions) or os.path.getsize(files[1]) != size * rows or size < 4:
            say("  fast mode answered %d of %d questions" % (len(wrote), len(questions)))
            return 1
        after = []
        with open(files[0], "rb") as x, open(files[1], "rb") as y:
            for q, (_, _, tokens, _) in zip(questions, wrote):
                mine, same, first, worst, wide = [int(t) for t in tokens.split()], True, None, [], []
                for k, want in enumerate(q["want"]):
                    a, b = x.read(size), y.read(size)
                    if not same:
                        continue
                    kl, one, two, ten = apart(a, b)
                    note("  %s, %d written: KL %.2e, first choice %d, exact mode's %d; the first ten at most %.3f apart" % (q["name"], k, kl, two, one, ten))
                    wide.append(ten)
                    first = first or (kl, one == two, sure(a))
                    worst.append(kl)
                    same = mine[k] == want
                after.append(first)
                at = next((i for i, (a, b) in enumerate(zip(mine, q["want"])) if a != b), None)
                say("%s: after the prompt KL %.1e, %s first choice%s; %s; KL at most %.1e over %d tokens, the first ten scores %.2f apart" % (
                    q["name"], first[0], "the same" if first[1] else "ANOTHER", " (exact mode %.0f%% sure)" % (100 * first[2]) if "ple" in (model or {}) else "", "every token exact mode's" if at is None else
                    "another token from the %s on" % ("first" if not at else "%d." % (at + 1)), max(worst), len(worst), max(wide)))
        say("")
        pace = []
        for reads, wrote in got:
            n, us = max((int(a), int(b)) for a, b in reads)
            pace += [n * 1e6 / max(us, 1), sum(int(w[0]) for w in wrote) * 1e6 / max(sum(int(w[1]) for w in wrote), 1)]
        say("speed", "a prompt of %d tokens: exact %.0f, fast %.0f tokens/s; answers: exact %.1f, fast %.1f (one run: pace.py --fast measures)" % (
            n, pace[0], pace[2], pace[1], pace[3]))
        return 7 if further(after, "ple" in (model or {})) else 0
    finally:
        for f in [prompts] + files + profiles:
            if os.path.exists(f):
                os.remove(f)


def looked(lines, questions, model, how, rounds=1):
    """With HOW_LOOK: were the rows of every chunk looked at?  -> True, or it says that they weren't"""
    if not how & LOOK:
        return True
    m = re.search(r"^looked at: (\d+) chunks of prompts, every row finite", "\n".join(lines), re.M)
    n, want = int(m[1]) if m else 0, rounds * sum(-(-len(q["ids"]) // chunk(model, how)) for q in questions)
    say("a prompt's rows", "%d of %d chunks looked at before the last layer%s" % (n, want, ", every row finite" if n == want else ""))
    return n == want


def judge(questions, lines, rounds=ROUNDS):
    """The engine's lines against the record -> status; says each question's verdict and the speeds"""
    text, worst, speed = "\n".join(lines), 0, []
    reads, wrote = answers(lines)
    if len(reads) != len(questions) * rounds or len(wrote) != len(reads):
        say("the engine answered %d of %d questions" % (len(wrote), len(questions) * rounds))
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
    speed = speed[-len(questions):]                     # the last time round
    n, us = max(s[:2] for s in speed)
    say("speed", "exact mode, first run: a prompt of %d tokens at %.0f tokens/s, answers at %.1f tokens/s" % (
        n, n * 1e6 / max(us, 1), sum(s[2] for s in speed) * 1e6 / max(sum(s[3] for s in speed), 1)))
    m = re.search(r"^model: ready in (\d+) ms", text, re.M), re.search(r"^memory: (\d+) MiB.*, (not )?in the GPU's L2 cache(.*the GPU's own)?", text, re.M)
    if all(m):
        say("memory", "%.1f GiB taken, %sin the GPU's L2 cache%s; the model was ready after %.1f s" % (
            int(m[1].group(1)) / 1024, m[1].group(2) or "", ", most of it the GPU's own" if m[1].group(3) else "", int(m[0].group(1)) / 1000))
    return worst


def how(text):
    """--how's number: bits that spark.inc names (HOW_*), and no others"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "spark.inc")) as f:
        known = sum({int(n) for n in re.findall(r"^\s*\.equ\s+HOW_\w+,\s*(\d+)\b", f.read(), re.M) if bin(int(n)).count("1") == 1})
    n = int(text)
    if n < 0 or n & ~known:
        raise argparse.ArgumentTypeError("%s has bits that spark.inc has no HOW_* for" % text)
    return n


def options(ap):
    ap.add_argument("--how", type=how, metavar="N", help="how the engine asks for memory (gpu/spark/spark.inc)")
    ap.add_argument("--fast", action="store_true", help="fast mode beside exact mode")


def needed(model):
    """GiB of free memory that the engine wants (main.s): 8 stay free, and three times the file, or twice a large one"""
    gib = model["bytes"] / (1 << 30)
    return 8 + (2 if gib > 8 else 3) * gib


def mixture(model):
    """Is it a mixture of experts, or a Nemotron?  The kernels under test and the other tiles are for the two Qwen 4B files"""
    return model["file"].startswith(("gpt-oss", "gemma-4", "NVIDIA-Nemotron")) or "-A3B-" in model["file"]


def experts(model):
    """Is it a mixture of experts?"""
    return mixture(model) and "Nano-4B" not in model["file"]


def oss(model):
    """Is it gpt-oss-20b, whose fast mode has programs of its own for a prompt?"""
    return model["file"].startswith("gpt-oss")


def converts(model):
    """Is it one of Qwen's mixtures, whose experts' rows are converted for a prompt and can be kept (HOW_KEEP)?"""
    return re.search(r"Qwen[^/]*-A3B-", model["file"]) is not None


def blocks(model):
    """Is it one whose experts are in 4 and 5 bits, for which fast mode has programs of its own under test (HOW_EXPERTS)?"""
    return model["file"].startswith("gemma-4-26B") or converts(model)


def parts(model):
    """What a mixture's prompt has under test: (HOW's bit, words, the modes it is for)"""
    qwen4 = "ple" in model
    return [p for p, ok in (((KEEP, "converted rows kept", "exact"), converts(model)),
                            ((LOOK, "a prompt's rows looked at", "exact, fast"), True),
                            ((LONG, "chunks of 2,048 tokens", "exact, fast"), model["file"].startswith("NVIDIA")),
                            ((FEW, "own programs for short prompts too", "fast"), not qwen4 and (blocks(model) or oss(model)))) if ok]


def together(model, fast):
    """HOW with all of parts() that the mode has"""
    return (FAST if fast else EXACT) | sum(bit for bit, _, modes in parts(model) if ("fast" if fast else "exact") in modes)


def chunk(model, how):
    """The tokens of a prompt that the engine reads at once (gpu/arm64/cards.s)"""
    if not experts(model) or how & BEFORE and not how & LONG:
        return 512
    return 2048 if how & LONG or not any(bit == LONG and ("fast" if how & 16 else "exact") in modes for bit, _, modes in parts(model)) else 512


def play(folder, path, a):
    model, questions = model_of(path)
    need = needed(model)
    free = available()
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not right_file(path, model):
        return 6
    if not read_questions(path, questions):
        return 8
    engine = build(folder)
    if not engine:
        return 1
    if a.fast:
        return beside(engine, path, folder, questions, FAST if a.how is None else a.how | 16, model)
    prompts, profile = os.path.join(folder, "prompts"), os.path.join(folder, "launches")
    with open(prompts, "w") as f:
        for q in questions * ROUNDS:
            f.write(" ".join(map(str, [len(q["want"])] + q["ids"])) + "\n")
    lines = []
    status = job.attempt([engine, path, prompts, str(CONTEXT), str(LIMIT - 30), "-", "-", "-" if a.how is None else str(a.how), *rest(path, profile)], LIMIT, lines)
    if status:
        culprit(lines)
    else:
        started(profile, "exact mode")
    for f in prompts, profile:
        if os.path.exists(f):
            os.remove(f)
    return status or judge(questions, lines) or (0 if looked(lines, questions, model, a.how or 0, ROUNDS) else 9)


FILES = ("unsloth's Qwen3-4B-Q4_K_M.gguf (2,497,281,312 bytes), Qwen3.5-4B-Q4_K_M.gguf (2,740,937,888), "
         "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf (22,134,528,992), Qwen3.5-35B-A3B-Q4_K_M.gguf (22,016,023,168) or "
         "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf (20,516,282,464, its second file beside it), "
         "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf (16,947,541,728), ggml-org's gpt-oss-20b-MXFP4.gguf (12,109,566,624) or "
         "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf (18,898,091,616), or nvidia's "
         "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf (2,837,072,864)")
JOB = ("TIE on a DGX Spark: four questions to a model, twice", "ask",
       "Runs one of nine models on a DGX Spark's GPU and compares its answers with the recorded ones.", play,
       {0: "RIGHT: every token and its probability is exact mode's", 2: "OTHER TOKENS than the recorded ones",
        3: "NOT RUN: too little free memory", 5: "THE RIGHT TOKENS, but other probabilities", 6: "NOT RUN: another file",
        7: "FAST MODE IS FURTHER from exact mode than on the other cards", 8: "NOT RUN: the questions could not be made from the file",
        9: "THE ROWS OF THE PROMPTS were not all looked at"},
       FILES,
       options)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
