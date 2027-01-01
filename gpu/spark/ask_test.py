#!/usr/bin/env python3
"""ask_test.py -- ask.py without a GPU (make test-spark-ask): the questions are the
recorded ones, and the job's verdicts, with the engine reading a file of
Qwen3-4B's shape (its weights zeros) against the model of the driver and the GPU.
The model runs no kernel: it only writes the tokens it is told to.  Needs what
gpu/arm64/tests/engine_test.py needs, and 3 GB of disk while it runs."""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

import ask
import hello_test as t

sys.path.insert(0, os.path.join(ask.ROOT, "gpu", "arm64", "tests"))
import engine_test as e     # noqa: E402

VOCAB = 151936
TOKENS = None       # what the model writes in second(), when a job asks other questions


def second(d, program, image, job=ask, args=(), names=None, runs=1):
    """Qwen3.5-4B: its prompts' ids are the recorded ones, and the engine reads a file of its shape.  -> the job's
    status and summary, and its GPUs (pace_test.py: another job, which asks these questions)"""
    which = "qwen3.5-4b-q4_k_m"
    model, questions = ask.recorded(which)
    t.check("Qwen3.5-4B: %d questions, each prompt's ids the recorded ones" % len(questions), len(questions) == 4)
    asked = [q for n in names for q in questions if q["name"] == n] if names else questions
    file, keep = os.path.join(d, "Qwen3.5-4B-Q4_K_M.gguf"), (ask.recorded, ask.build, ask.checksum, ask.available)
    e.synth_gguf.MODELS["qwen35-4b"] = e.QWEN35_4B
    head, data, _ = e.synth_gguf.build("qwen35-4b")
    with open(file, "wb") as f:
        f.write(head)
        f.truncate(len(head) + data)
    left = [x for q in asked * (1 if "--fast" in args and job is ask else ask.ROUNDS) for x in q["want"]] * runs
    left = TOKENS or left
    work = e.giving(left)
    ids = e.synth_gguf.qwen35(dict(name="", dim=256, ff=256, heads=1, kv_heads=1, vocab=256), 0, None)[2] + len(
        e.synth_gguf.QWEN_SPECIAL + e.synth_gguf.QWEN35_SPECIAL)         # the ones after are unused: no probability
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / ids))[0]))
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    other = ask.recorded()
    ask.recorded = lambda w=None: (dict(model, bytes=os.path.getsize(file)), zeros) if w == which else other
    ask.build, ask.checksum, ask.available = lambda folder: program, lambda path: model["sha256"], lambda: 110.0
    machines = [e.Gpu(image, work) for _ in range(runs)]
    rc, out, log, more = t.job(program, list(machines), job, [file, *args], 0)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    print(out)
    os.remove(file)
    return rc if not left else -1, out, machines


def oss(d, program, image, job=ask, args=(), names=None, runs=1, sha=None):
    """gpt-oss, by a small file of its kind; its long question is cut short, which in this vocabulary takes nearly a token a
    letter.  As second()"""
    which, file = "gpt-oss-20b-mxfp4", os.path.join(d, "gpt-oss.gguf")
    model, questions = ask.recorded(which)
    e.tape.model("gptoss", file)
    key = b"gpt-oss.context_length" + struct.pack("<I", 4)
    with open(file, "r+b") as f:                        # (versus.py asks for more than the small file's 4096)
        b = f.read()
        f.seek(b.index(key + struct.pack("<I", 4096)) + len(key))
        f.write(struct.pack("<I", 8192))
    real, size, vocab = ask.words.prompts, os.path.getsize(file), len(ask.words.Words(file).id)
    ask.words.prompts = lambda path, n: {k: v[:1500] for k, v in real(path, n).items()}
    made = ask.words.prompts(file, ask.QUESTIONS)
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / vocab))[0]))

    def zeros():
        return [dict(q, ids=None, sha=sha or ask.words.digest(made[q["name"]]), want=[x % vocab for x in q["want"]],
                     lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    asked = [q for n in names for q in zeros() if q["name"] == n] if names else zeros()
    left = [x for q in asked * (1 if "--fast" in args and job is ask else ask.ROUNDS) for x in q["want"]] * runs
    left = [x % vocab for x in TOKENS] if TOKENS else left
    keep, other = (ask.recorded, ask.build, ask.checksum, ask.available), ask.recorded()
    ask.recorded = lambda w=None: (dict(model, bytes=size), zeros()) if w == which else other
    ask.build, ask.checksum, ask.available = lambda folder: program, lambda path: model["sha256"], lambda: 110.0
    work = e.giving(left)
    machines = [e.Gpu(image, work) for _ in range(runs)]
    rc, out, log, more = t.job(program, list(machines), job, [file, *args], 0)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    ask.words.prompts = real
    print(out)
    os.remove(file)
    return rc if not left else -1, out, machines


def third(d, program, image):
    """gpt-oss: what words.py makes of a text with a file's vocabulary is what the CPU engine makes of it (CPU names it); the
    job makes the questions' ids itself, and one that isn't the recorded one is found"""
    file, questions = os.path.join(d, "gpt-oss.gguf"), ask.recorded("gpt-oss-20b-mxfp4")[1]
    t.check("gpt-oss-20b: four questions without ids", [q["name"] for q in questions] == list(ask.QUESTIONS) and not any(q["ids"] for q in questions))
    if os.environ.get("CPU"):
        e.tape.model("gptoss", file)
        w = ask.words.Words(file)
        with open(ask.words.REQUESTS, encoding="utf-8") as f:
            texts = [r["body"]["messages"][-1]["content"][:3000] for n, r in json.load(f)["chat-dated"].items() if n != "sampled"]
        for text in texts + ["It's 2 a.m., I'LL  go\n\n\tNow... http://x.y/z//\n 12345 ABc don'T   "]:
            p = subprocess.run([os.environ["CPU"], "-m", file, "--raw", "-p", text, "-n", "1", "-c", "4096", "--print-tokens"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = p.stdout.decode("utf-8", "replace")
            ids = " ".join(map(str, w.ids(text)))
            t.check("%d ids of a text as the CPU engine's" % len(ids.split()), ids in re.sub(r"[\s,\[\]]+", " ", out), (ids[:300], out[:600]))
        os.remove(file)
    rc, out, _ = oss(d, program, image)
    t.check("gpt-oss: every token right, twice, the questions made from the file", rc == 0 and out.count(": right") == 8, out)
    rc, out, _ = oss(d, program, image, args=["--fast"], runs=2)
    t.check("gpt-oss, --fast: the same", rc == 0 and out.count("every token exact mode's") == 4, out)
    rc, out, m = oss(d, program, image, sha="0" * 64)
    t.check("other ids than the recorded ones: nothing is started", rc == -1 and "NOT RUN: the questions" in out and "'capital' is not" in out and not m[0].list, out)


def four(d, program, image, job=ask, args=(), names=None, runs=1, table=True):
    """Qwen4, by a small file of its kind and its table, as second(): the questions' ids are Qwen3.5's, turned"""
    which, file = "qwen4-35b-a3b-ud-iq4_xs", os.path.join(d, "Qwen4-00001-of-00002.gguf")
    model, questions = ask.recorded(which)
    e.tape.model("qwen4", file)
    os.rename(file + ".ple", ask.second_file(file))
    if not table:
        os.remove(ask.second_file(file))
    e.wider(file, 2048)
    made = ask.words.qwen4(file, {q["name"]: q["like"] for q in questions})
    t.check("Qwen4: as many ids as recorded, but for the small vocabulary's first turn", {len(made[n]) - len(made["capital"]) for n in made} == {0, 36, 5, 1647}, {n: len(i) for n, i in made.items()})
    types = e.tape.g.vocabulary(e.tape.np.random.default_rng(11), q35=True)[1]
    known = max(i for i, x in enumerate(types) if x != 5) + 1           # (the ones after are unused: no probability)
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / known))[0]))
    zeros = lambda: [dict(q, ids=None, sha=ask.words.digest(made[q["name"]]), lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    asked = [q for n in names for q in questions if q["name"] == n] if names else questions
    left = [x for q in asked * (1 if "--fast" in args and job is ask else ask.ROUNDS) for x in q["want"]] * runs
    left = list(TOKENS or left)
    keep, other = (ask.recorded, ask.build, ask.checksum, ask.available), ask.recorded()
    size = lambda p: os.path.getsize(p) if os.path.exists(p) else 1
    facts = dict(model, bytes=size(file), ple=dict(model["ple"], bytes=size(ask.second_file(file))))
    ask.recorded = lambda w=None: (facts, zeros()) if w == which else other
    ask.build, ask.available = lambda folder: program, lambda: 110.0
    ask.checksum = lambda path: (model["ple"] if path == ask.second_file(file) else model)["sha256"]
    work = e.giving(left)
    machines = [e.Gpu(image, work) for _ in range(runs)]
    rc, out, log, more = t.job(program, list(machines), job, [file, *args], 0)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    print(out)
    for f in (file, ask.second_file(file)):
        if os.path.exists(f):
            os.remove(f)
    return rc if not left else -1, out, machines


REAL = {"gemma-4-26b-a4b-it-ud-q4_k_m": "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "nemotron-3.5-lightning-30b-a3b-q4_0": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
        "nemotron-3-nano-4b-q4_k_m": "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf"}


def fifth(d, program, image, which, job=ask, args=(), names=None, runs=1):
    """Gemma 4 26B-A4B and the Nemotrons, by a file with the real one's header and zeros, with as few layers as have each kind of
    tensor once.  As second()"""
    sys.path.append(os.path.join(ask.ROOT, "tests", "exact", "gpu"))
    import test_real_files
    model, questions = ask.recorded(which)
    t.check("%s: %d questions, each prompt's ids the recorded ones" % (which, len(questions)), len(questions) == 4 and all(q["ids"] for q in questions))
    with open(os.path.join(ask.ROOT, "tests", "exact", "gpu", "real_files.json")) as f:
        head = json.load(f)[REAL[which]]
    file = os.path.join(d, REAL[which])
    test_real_files.write(file, head["keys"], head["tensors"])
    vocab = next(x[1][1] for x in head["tensors"] if x[0] == "token_embd.weight")
    flat = struct.pack("<d", math.log(1 / vocab))       # (a power of two)
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    asked = [q for n in names for q in questions if q["name"] == n] if names else questions
    left = [x for q in asked * (1 if "--fast" in args and job is ask else ask.ROUNDS) for x in q["want"]] * runs
    left = list(TOKENS or left)
    keep, other = (ask.recorded, ask.build, ask.checksum, ask.available), ask.recorded()
    ask.recorded = lambda w=None: (dict(model, bytes=os.path.getsize(file)), zeros) if w == which else other
    ask.build, ask.checksum, ask.available = lambda folder: program, lambda path: model["sha256"], lambda: 110.0
    work = e.giving(left)
    machines = [e.Gpu(image, work) for _ in range(runs)]
    rc, out, log, more = t.job(program, list(machines), job, [file, *args], 0)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    print(out)
    os.remove(file)
    return rc if not left else -1, out, machines


def main():
    model, questions = ask.recorded()                   # (it stops when an id differs from the record's)
    with open(os.path.join(ask.ROOT, "tests", "exact", "answers", "requests.json")) as f:
        chat = json.load(f)["chat"]
    t.check("%d questions, each prompt's ids the recorded ones" % len(questions), len(questions) == 4 and all(q["name"] in chat for q in questions))
    d = tempfile.mkdtemp()
    program, image = e.build(os.path.join(d, "b"))
    file = os.path.join(d, "Qwen3-4B-Q4_K_M.gguf")
    subprocess.run([sys.executable, os.path.join(ask.ROOT, "00-engine", "tools", "trace", "synth_gguf.py"), "qwen3-4b", file], check=True,
                   stdout=subprocess.DEVNULL)

    def gpu(tokens, **kw):
        return e.Gpu(image, e.giving(list(tokens)), **kw)
    # the model's scores are zeros: every token as likely as the next.  The record's sums are of the real ones
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / VOCAB))[0]))
    keep = ask.recorded, ask.build, ask.checksum
    real = [dict(q) for q in questions]
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    size = dict(model, bytes=os.path.getsize(file))
    ask.build, ask.checksum = lambda folder: program, lambda path: model["sha256"]
    tokens = [x for q in questions * ask.ROUNDS for x in q["want"]]
    free = ask.available

    def job(machines, q=zeros, facts=size, busy=0, gib=110.0, more=()):
        ask.recorded, ask.available = lambda which=None: (facts, q), lambda: gib
        return t.job(program, machines, ask, [file, *more], busy)

    m = gpu(tokens)
    rc, out, log, left = job([m])
    print(out)
    big = lambda m: {k for k, n in m.how.items() if n > 1 << 30}
    t.check("its memory: pages of 2 MiB, the GPU's own", big(m) == {(True, "own")} and "GiB taken, in the GPU's L2 cache, most of it the GPU's own" in out, (m.how, out))
    t.check("which the CPU let go of before the GPU got it", len(m.given) > 5 and m.given == m.own, (len(m.own), len(m.given)))
    t.check("but not what the two sides wait for", m.how.get((False, False), 0) >= 0x40000, m.how)
    t.check("every token right, twice", rc == 0 and out.count(": right") == 8 and "RIGHT: every token" in out and "Paris" in out and
            "tokens/s" in out and "GiB taken" in out and not left, out)
    here = {e.kernel_names()[l["at"]] for l in m.list}
    t.check("which kernels the run started, with their sums in the log", "exact mode started %d, " % len(here) in out and
            {k for k, _ in re.findall(r"(\w+)=([0-9a-f]{8})\b", log)} == here, (sorted(here), out, log[-3000:]))
    t.check("no path in the summary", d not in out + log and "[" not in out, out)
    known, ask.ran = ask.ran, lambda: known() - {k for k in known() if k.startswith("k_x_argmax_p2=")}
    rc, out, log, left = job([gpu(tokens)])
    ask.ran = known
    t.check("one that no DGX Spark has run: said by its name", rc == 0 and re.search(r"^kernels .* for the first time on a DGX Spark with these bytes: .*\bk_x_argmax_p2\b", out, re.M), out)
    rc, out, log, left = job([gpu(tokens)], real)
    t.check("the right tokens by other probabilities: said", rc == 1 and "THE RIGHT TOKENS, but other" in out and out.count("other probabilities than") == 8, out)
    t.check("its rows aren't looked at by themselves, nor does it say so", "looked at" not in out, out)
    rc, out, log, left = job([gpu(tokens)], more=["--how", str(ask.EXACT | ask.LOOK)])
    n = ask.ROUNDS * sum(-(-len(q["ids"]) // 512) for q in zeros)
    t.check("--how with HOW_LOOK: every chunk's rows looked at", rc == 0 and "%d of %d chunks looked at before the last layer, every row finite" % (n, n) in out, out)
    chunk, ask.chunk = ask.chunk, lambda model, how: 1
    rc, out, log, left = job([gpu(tokens)], more=["--how", str(ask.EXACT | ask.LOOK)])
    ask.chunk = chunk
    t.check("fewer looks than chunks: no pass", rc != 0 and "were not all looked at" in out, out)
    m = gpu(tokens)
    rc, out, log, left = job([m], more=["--how", "3"])
    t.check("--how 3: the same answers with all of it for both", rc == 0 and not m.wrong and big(m) == {(True, True)} and not m.own and "own" not in out, (m.how, out))
    for what, kw, more, want in (("--how 0", {}, ["--how", "0"], (False, False)), ("a GPU whose cache the CPU doesn't look into", {"coherent": 0}, [], (True, False))):
        m = gpu(tokens, **kw)
        rc, out, log, left = job([m], more=more)
        t.check(what + ": the same answers without the GPU's L2 cache", rc == 0 and not m.wrong and big(m) == {want} and "taken, not in the GPU's L2 cache" in out, (m.how, out))
    other = list(tokens)
    other[9] = 77
    rc, out, log, left = job([gpu(other)])
    t.check("a wrong token: where, and which", rc == 1 and "turns: 58 tokens read, 4 written: WRONG from token 2 on: 77, not 18" in out and
            "OTHER TOKENS" in out, out)
    for what, kw, at in (("refuses the launches", {"code": 0xA5}, "2 given, 1 ended"), ("stops in the middle", {"runs": 1000}, "given")):
        rc, out, log, left = job([gpu(tokens, **kw), gpu(tokens)])
        t.check("a GPU that %s: which launch it was" % what, re.search(r"the launch that did not end: %s of \d+, layer \d+, kernel 0x[0-9a-f]+, grid .*" % (
            "1" if at[0] == "2" else r"\d+"), out) and re.search(r"that kernel +k_\w+", out) and re.search(r"a large buffer: 0x10_[0-9a-f]{8} to 0x1[01]_[0-9a-f]{8}, \d+ MiB", out), out)
        t.check("a GPU that %s: said, and nothing again" % what, rc == 1 and "the GPU did not answer in time" in out and "Xid 13" in out and at in out and
                "NOT RUN TO THE END" in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], facts=model)
    t.check("another file: refused before the GPU is opened", rc == 1 and "NOT RUN: another file" in out and model["sha256"] in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], gib=12.0)
    t.check("too little memory: nothing is started", rc == 1 and "too little free memory" in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], busy=1)
    t.check("another program on the GPU: nothing is started", rc == 2 and "Stop it first" in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], busy={"error": "no answer in 20 seconds"})
    t.check("nobody can say whether there is one: nothing is started either", rc == 2 and "doesn't say" in out and len(left) == 1, out)
    # --fast: exact mode and fast mode, each question once, the scores compared
    once, names = [x for q in questions for x in q["want"]], e.kernel_names()
    m = [gpu(once), gpu(once)]
    rc, out, log, left = job(list(m), more=["--fast"])
    print(out)
    kinds = [{names[l["at"]] for l in x.list} for x in m]
    t.check("--fast: exact mode, then fast mode, the same scores", rc == 0 and not left and out.count("KL 0.0e+00, the same first choice; every token exact mode's") == 4 and
            "k_x_attn_p" in kinds[0] and "k_x_attn_p" not in kinds[1] and {"k_kq4_glu_128", "k_att128f"} <= kinds[1] and not {"k_kq4_glu_128", "k_att128f"} & kinds[0], (kinds, out))
    t.check("and its files are gone", not [f for f in os.listdir(os.path.dirname(file)) if f.startswith("scores")])
    p1, turns = next(a for a, n in names.items() if n == "k_x_argmax_p1"), []
    late = list(once)
    late[len(questions[0]["want"]) + 2] += 1
    give = e.giving(late)

    def bump(m, l):                                     # from the second question on the 6th score is 10, not 0
        if l["at"] == p1:
            turns.append(1)
            if len(turns) > len(questions[0]["want"]):
                m.wr(struct.unpack_from("<Q", l["const"], 0x160)[0] + 20, struct.pack("<f", 10))
        give(m, l)
    rc, out, log, left = job([gpu(once), e.Gpu(image, bump)], more=["--fast"])
    want = math.log(1 + (math.exp(10) - 1) / VOCAB) - 10 / VOCAB
    t.check("other scores and another token: how far, and from where", rc == 1 and "FAST MODE IS FURTHER" in out and "turns: after the prompt KL %.1e, ANOTHER first choice; "
            "another token from the 3. on" % want in out and "over 3 tokens" in out and out.count("the same first choice") == 1, out)
    rc, out, log, left = job([gpu([77] + once[1:]), gpu(once)], more=["--fast"])
    t.check("a wrong token in exact mode ends it", rc == 1 and "OTHER TOKENS" in out and len(left) == 1, out)
    ask.recorded, ask.build, ask.checksum = keep
    ask.available = free
    os.remove(file)
    third(d, program, image)
    rc, out, _ = four(d, program, image)
    t.check("Qwen4: every token right, twice, with its table", rc == 0 and out.count(": right") == 8, out)
    rc, out, _ = four(d, program, image, args=["--fast"], runs=2)
    t.check("Qwen4, --fast: the same", rc == 0 and out.count("every token exact mode's") == 4, out)
    for which in REAL:
        rc, out, _ = fifth(d, program, image, which)
        t.check("%s: every token right, twice" % which, rc == 0 and out.count(": right") == 8, out)
        rc, out, _ = fifth(d, program, image, which, args=["--fast"], runs=2)
        t.check("%s, --fast: the same" % which, rc == 0 and out.count("every token exact mode's") == 4, out)
    rc, out, m = four(d, program, image, table=False)
    t.check("Qwen4 without its table: nothing is started", rc == -1 and "NOT RUN: another file" in out and not m[0].list, out)
    rc, out, _ = second(d, program, image)
    t.check("Qwen3.5-4B: every token right, twice", rc == 0 and out.count(": right") == 8 and "RIGHT: every token" in out, out)
    rc, out, m = second(d, program, image, args=["--fast"], runs=2)
    t.check("Qwen3.5-4B, --fast: the same", rc == 0 and out.count("the same first choice; every token exact mode's") == 4 and
            any(names[l["at"]] == "k_att256" for l in m[1].list), out)
    rc, out, m = second(d, program, image, args=["--fast", "--how", "243"], runs=2)
    new = {names[l["at"]] for l in m[1].list}
    t.check("Qwen3.5-4B, --fast --how 243: every matrix of a prompt in 8 bits", rc == 0 and "fast mode, --how 243:" in out and
            {"k_att256", "k_kq5g_imma_128", "k_kq4_glu_128", "k_kq6_imma_128", "q35_k_delta_chunk_state"} <= new and not {n for n in new if "hmma_sm86" in n or "hmma_t" in n}, (new, out))
    # how far fast mode may be: the other cards' limit, and Qwen4's own, whose experts are nearly tied
    near, lone, wide, nan = [(0.01, True, 0.9)] * 3, (0.06, True, 0.9), (5.0, True, 0.9), (math.inf, False, 0.9)
    t.check("the limit: 0.05 after each prompt, and the same first choice", not ask.further(near, False) and ask.further(near + [lone], False) and
            ask.further(near + [(0.01, False, 0.4)], False) and ask.further(near + [nan], False))
    t.check("Qwen4's: a median and a largest one as on the other cards, and exact mode's word where that is sure", not ask.further(near + [lone], True) and
            not ask.further(near + [(0.4, False, 0.5)], True) and ask.further(near + [(0.4, False, 0.9)], True) and ask.further(near + [wide], True) and
            ask.further([(0.09, True, 0.9)] * 4, True) and ask.further(near + [nan], True))
    # --how: every number that the engine knows, those that a job names among them, and no other
    ap = argparse.ArgumentParser(exit_on_error=False)
    ask.options(ap)

    def takes(n):
        try:
            return ap.parse_args(["--how", str(n)]).how == n
        except argparse.ArgumentError:
            return False
    with open(ask.__file__) as f:
        named = {int(n) for n in re.findall(r"--how\s+(\d+)", f.read())}
    named |= {ask.together(ask.recorded(w)[0], x) for w in ("qwen4-35b-a3b-ud-iq4_xs", *REAL) for x in (False, True)}
    t.check("--how: takes what its own words and the jobs name", len(named) > 10 and not [n for n in named if not takes(n)], [n for n in named if not takes(n)])
    t.check("--how: refuses a bit that the engine has no name for", not takes(1 << 30) and not takes(-1))
    subprocess.run(["rm", "-r", d], check=True)
    print("ask_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
