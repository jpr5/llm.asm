#!/usr/bin/env python3
"""block.py -- a job's command block, as the job file has it, run here before it is handed out (make test-spark-block JOB=..).

    python3 gpu/spark/tests/block.py JOB.md [--repo FOLDER] [--slower 10] [--says "RIGHT RIGHT MEASURED MEASURED"] [--first "RIGHT RIGHT"]
                                            [--just "RIGHT MEASURED"] [--never PART-OF-AN-ADDRESS]

The tests beside this one prove what the scripts do.  They don't prove the line that somebody pastes into a shell: its flags, their
numbers, the paths, the commit.  So here bash runs that very line, in an empty home folder:

  - git fetches the job's commit from GitHub's address; git itself is told that the address is FOLDER (a commit that nobody has pushed
    yet can be tried), whose files as they lie there are not used
  - python3 is the real one.  A script of gpu/spark runs with the emulated driver and GPU (model.py), which take every launch and
    run no kernel: a prompt that is one of the recorded questions gets the recorded answer, any other one counts up
  - the model files are small or empty ones under the names and at the paths of the block, with the recorded sizes and sums said of them
  - curl makes an empty file, or none and waits (--never)
  - llama-bench is one that writes numbers; timeout has --slower times the seconds

A pass: the block ends with status 0, and the scripts' last words are --first and then --says, once for each model file.  Linux, an aarch64 as, qemu-aarch64."""
import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ME = os.path.abspath(__file__)
GITHUB = "https://github.com/jpr5/llm.asm"


def block(path):
    """The one ```bash block of a job file"""
    with open(path) as f:
        found = re.findall(r"^```bash\n(.*?)^```", f.read(), re.S | re.M)
    if len(found) != 1:
        sys.exit("block.py: %d command blocks in %s, one wanted" % (len(found), path))
    return found[0]


# A download: an empty file, which the script that gets it makes; one of --never doesn't come as long as anybody waits
CURL = """#!%s
import os, sys, time
a, never = sys.argv[1:], %r
print("curl: " + a[-1], flush=True)
if never and never in a[-1]:
    time.sleep(10 ** 6)
open(a[a.index("-o") + 1], "w").close()
"""


def shell(a):
    text, home = block(a.job), tempfile.mkdtemp(prefix="block-")
    bin_, models = os.path.join(home, "bin"), os.path.join(home, "tie-spark", "models")
    os.makedirs(bin_), os.makedirs(models)
    names = sorted(set(re.findall(r"[\w.-]+\.gguf", text)))
    for n in names:                                             # (made by the first script that gets them)
        open(os.path.join(models, n), "w").close()
    put = lambda path, words: (os.makedirs(os.path.dirname(path), exist_ok=True), open(path, "w").write(words), os.chmod(path, 0o755))
    put(os.path.join(bin_, "python3"), '#!/bin/sh\ncase $1 in gpu/spark/*.py) exec "%s" "%s" --script "$@" ;; esac\nexec "%s" "$@"\n' % (sys.executable, ME, sys.executable))
    put(os.path.join(bin_, "timeout"), "#!%s\nimport os, sys\na = sys.argv[1:]\ni = 2 if a[0] == '-k' else 0\na[i] = str(int(a[i]) * %d)\nos.execv(%r, ['timeout', *a])\n" % (
        sys.executable, a.slower, shutil.which("timeout")))
    put(os.path.join(bin_, "curl"), CURL % (sys.executable, a.never))
    sys.path.insert(0, os.path.dirname(HERE))
    import versus_test
    put(os.path.join(home, "tie-spark", "llama.cpp", "build", "bin", "llama-bench"), versus_test.BENCH % home)
    git = {"GIT_CONFIG_COUNT": "3", "GIT_CONFIG_KEY_0": "url.file://%s.insteadOf" % os.path.realpath(a.repo), "GIT_CONFIG_VALUE_0": GITHUB,
           "GIT_CONFIG_KEY_1": "uploadpack.allowAnySHA1InWant", "GIT_CONFIG_VALUE_1": "true", "GIT_CONFIG_KEY_2": "protocol.file.allow", "GIT_CONFIG_VALUE_2": "always"}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TIE_", "GIT_", "PYTHON"))}
    p = subprocess.run(["bash", "-c", text], cwd=home, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(
        env, HOME=home, PATH=bin_ + ":" + os.environ["PATH"], BLOCK_SLOWER=str(a.slower), **git))
    out = p.stdout.decode("utf-8", "replace")
    print(out)
    ends = re.findall(r"^([A-Z][A-Z -]+)(?::.*)?, [\d.]+ seconds$", out, re.M)
    first = [n for n in names if "-00002-of-" not in n]
    want = a.just.split() or a.first.split() + a.says.split() * len(first)
    ok = p.returncode == 0 and ends == want
    print("block.py: %s: status %d, %s; wanted %s" % ("ok" if ok else "FAILED", p.returncode, " ".join(ends) or "nothing said", " ".join(want)))
    shutil.rmtree(home)
    return 0 if ok else 1


def script(argv):
    """python3 gpu/spark/X.py ..., in the fetched checkout"""
    root, slower = os.getcwd(), int(os.environ["BLOCK_SLOWER"])
    for p in ("gpu/spark", "gpu/spark/tests", "gpu/arm64/tests", "tests/exact/gpu"):
        sys.path.insert(0, os.path.join(root, p))
    import ask
    import job
    import engine_test as e
    import spark_model as driver
    path = next(x for x in argv[1:] if x.endswith(".gguf"))
    if os.path.basename(argv[0]) == "guess.py":
        return guessing(argv, path)
    which = next((w for w in ask.MODELS if ask.recorded(w)[0]["file"].split("/")[-1] == os.path.basename(path)), None)
    if not which:
        sys.exit("block.py: ask.py has no record for a file of this name: " + os.path.basename(path))
    real, questions = ask.recorded(which)
    size = lambda p: os.path.getsize(p) if p and os.path.exists(p) else 0
    if "ple" in real:                                           # Qwen4: as ask_test.py's four()
        two = ask.second_file(path)
        if not size(path):
            e.tape.model("qwen4", path)
            os.replace(path + ".ple", two)
            e.wider(path, 2048)
        made = ask.words.qwen4(path, {q["name"]: q["like"] for q in questions})
        types = e.tape.g.vocabulary(e.tape.np.random.default_rng(11), q35=True)[1]
        known = max(i for i, x in enumerate(types) if x != 5) + 1
        facts = dict(real, bytes=size(path), ple=dict(real["ple"], bytes=size(two)))
        questions = [dict(q, ids=None, sha=ask.words.digest(made[q["name"]])) for q in questions]
        asked = {tuple(made[q["name"]]): q["want"] for q in questions}
    elif which.startswith("gpt-oss"):                           # a small file; its long question is cut short, as ask_test.py's oss()
        if not size(path):
            e.tape.model("gptoss", path)
        prompts, known = ask.words.prompts, len(ask.words.Words(path).id)
        ask.words.prompts = lambda path, n: {k: v[:1500] for k, v in prompts(path, n).items()}
        made, facts = ask.words.prompts(path, ask.QUESTIONS), dict(real, bytes=size(path))
        questions = [dict(q, ids=None, sha=ask.words.digest(made[q["name"]]), want=[x % known for x in q["want"]]) for q in questions]
        asked = {tuple(made[q["name"]]): q["want"] for q in questions}
    elif which.startswith("gemma"):                             # its header, and as few layers as have each kind of tensor once
        import ask_test
        import test_real_files
        with open(os.path.join(root, "tests", "exact", "gpu", "real_files.json")) as f:
            head = json.load(f)[ask_test.REAL[which]]
        if not size(path):
            test_real_files.write(path, head["keys"], head["tensors"])
        known, facts, asked = next(x[1][1] for x in head["tensors"] if x[0] == "token_embd.weight"), dict(real, bytes=size(path)), {tuple(q["ids"]): q["want"] for q in questions}
    elif which.startswith("qwen3-4b"):
        import ask_test
        if not size(path):
            subprocess.run([sys.executable, os.path.join(root, "00-engine", "tools", "trace", "synth_gguf.py"), "qwen3-4b", path], check=True, stdout=subprocess.DEVNULL)
        known, facts, asked = ask_test.VOCAB, dict(real, bytes=size(path)), {tuple(q["ids"]): q["want"] for q in questions}
    else:                                                       # Qwen3.6-35B-A3B or Qwen3.5-4B: a file of its shape
        shape = "qwen35-4b" if which.startswith("qwen3.5-4b") else "qwen36-35b"
        e.synth_gguf.MODELS.update({"qwen36-35b": e.QWEN36_35B, "qwen35-4b": e.QWEN35_4B})
        if not size(path):
            head, data, _ = e.synth_gguf.build(shape)
            with open(path, "wb") as f:
                f.write(head)
                f.truncate(len(head) + data)
        known = e.synth_gguf.qwen35(dict(name="", dim=256, ff=256, heads=1, kv_heads=1, vocab=256), 0, None)[2] + len(e.synth_gguf.QWEN_SPECIAL + e.synth_gguf.QWEN35_SPECIAL)
        facts = dict(real, bytes=size(path))
        asked = {tuple(q["ids"]): q["want"] for q in questions}
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / known))[0]))
    questions = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    other = ask.recorded()
    ask.recorded = lambda w=None: (facts, [dict(q) for q in questions]) if w == which else other
    ask.checksum = lambda p: (real["ple"] if "ple" in real and p == ask.second_file(path) else real)["sha256"]
    ask.available = lambda: 110.0
    folder = tempfile.mkdtemp()
    program, image = e.build(os.path.join(folder, "b"))
    ask.build = lambda folder: (os.makedirs(os.path.join(folder, "arm64"), exist_ok=True), program)[1]        # (the real one makes the folder)
    last = next(a for a, n in e.kernel_names().items() if n == "k_x_argmax_p2")

    def run(cmd, limit):
        if cmd[0] != program:
            return keep(cmd, limit)
        left = []
        with open(cmd[2]) as f:
            for l in f:
                n, *ids = map(int, l.split())
                want = asked.get(tuple(ids))
                left += want[:n] if want and len(want) >= n else [300 + i % 200 for i in range(n)]

        def work(m, l):
            getattr(m, "answer", lambda const: None)(l["const"])        # (a job's commit may be older than this)
            if l["at"] == last:
                m.wr(struct.unpack_from("<Q", l["const"], 0x168)[0] + 8, struct.pack("<I", left.pop(0)))
        gpu = e.Gpu(image, work)
        rc, text = driver.run(e.RUN + cmd, gpu, limit * slower)
        gpu.mem.forget()
        if gpu.wrong or (rc == 0 and left):
            print("block.py: the emulated GPU: %s; %d tokens that nobody asked for" % (gpu.wrong, len(left)))
            return 99, text.splitlines()
        return rc, text.splitlines()
    keep, job.run = job.run, run
    quiet()
    sys.argv = list(argv)
    part = importlib.import_module(os.path.basename(argv[0])[:-3])          # (not as __main__: that would be a second one, without what was put in here)
    if part.__name__ == "kept":                                 # it starts the engine as the server does; the recorded answer is what the stand-in writes
        import kept_test
        program = kept_test.stand_in(folder)
        q, = [q for q in questions if q["name"] == "long"]
        q["want"] = kept_test.writes(program, path, made["long"], len(q["want"]))
    try:
        return job.main(*part.JOB)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def quiet():
    """What the jobs ask of a computer, answered as a DGX Spark whose GPU nobody uses"""
    import platform
    import look
    look.exists, look.driver = lambda p: True, lambda: look.say("driver", "an emulated one")
    look.apart = lambda part: {"programs": [0, ""]}
    which, shutil.which = shutil.which, lambda t: which(t) or t
    platform.machine, platform.system = lambda: "aarch64", lambda: "Linux"


def guessing(argv, path):
    """guess.py, whose files have a guessing layer: a small one with it in the place of each, on the GPU that computes nothing"""
    import ask
    import engine_test as e
    import guess
    import job
    import kept_test
    name, folder = os.path.basename(path), tempfile.mkdtemp()
    two = ask.second_file(path)
    if two:                                                     # Qwen4: ask.py's small one is there, which has no such layer
        blob, table = e.guess_files()["qwen4"]()
        argv = [os.path.join(folder, name) if x == path else x for x in argv]
        path, two = os.path.join(folder, name), os.path.join(folder, os.path.basename(two))
        with open(two, "wb") as f:
            f.write(table)
    if not os.path.exists(path) or not os.path.getsize(path):
        with open(path, "wb") as f:
            f.write(blob if two else e.guess_files()["often"]())
    size = os.path.getsize(path)
    if name not in guess.FILES:
        sys.exit("block.py: guess.py knows no file of this name: " + name)
    print("block.py: %s, %d bytes wanted" % (name, guess.FILES[name][0]))
    guess.FILES, guess.MOST, guess.LIMIT = {name: (size, ask.checksum(path), *([dict(bytes=os.path.getsize(two), sha256=ask.checksum(two), file=os.path.basename(two))] if two else []))}, 12, guess.LIMIT * int(os.environ["BLOCK_SLOWER"])
    program = kept_test.stand_in(folder)
    ask.available, ask.build = lambda: 110.0, lambda folder: program
    quiet()
    sys.argv = list(argv)
    try:
        return job.main(*guess.JOB)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Runs a job's command block here")
    ap.add_argument("job")
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "..", ".."))
    ap.add_argument("--slower", type=int, default=10)
    ap.add_argument("--says", default="RIGHT RIGHT MEASURED MEASURED", help="each script's last word, for one model")
    ap.add_argument("--first", default="", help="... and what a part in front of that says, for all models together")
    ap.add_argument("--never", default="", help="a download whose address has this in it doesn't come")
    ap.add_argument("--just", default="", help="the scripts' last words as they come, in place of --first and --says")
    return shell(ap.parse_args())


if __name__ == "__main__":
    sys.exit(script(sys.argv[2:]) if sys.argv[1:2] == ["--script"] else main())
