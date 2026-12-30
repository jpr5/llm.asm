#!/usr/bin/env python3
"""block.py -- a job's command block, as the job file has it, run here before it is handed out (make test-spark-block JOB=..).

    python3 gpu/spark/tests/block.py JOB.md [--repo FOLDER] [--slower 10] [--says "RIGHT RIGHT MEASURED MEASURED"]

The tests beside this one prove what the scripts do.  They don't prove the line that somebody pastes into a shell: its flags, their
numbers, the paths, the commit.  So here bash runs that very line, in an empty home folder:

  - git fetches the job's commit from GitHub's address; git itself is told that the address is FOLDER (a commit that nobody has pushed
    yet can be tried), whose files as they lie there are not used
  - python3 is the real one.  A script of gpu/spark runs with the emulated driver and GPU (model.py), which take every launch and
    run no kernel: a prompt that is one of the recorded questions gets the recorded answer, any other one counts up
  - the model files are small or empty ones under the names and at the paths of the block, with the recorded sizes and sums said of them
  - llama-bench is one that writes numbers; timeout has --slower times the seconds

A pass: the block ends with status 0, and the scripts' last words are --says, once for each model file.  Linux, an aarch64 as, qemu-aarch64."""
import argparse
import hashlib
import importlib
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
    want = a.says.split() * len(first)
    ok = p.returncode == 0 and ends == want
    print("block.py: %s: status %d, %s; wanted %s" % ("ok" if ok else "FAILED", p.returncode, " ".join(ends) or "nothing said", " ".join(want)))
    shutil.rmtree(home)
    return 0 if ok else 1


def script(argv):
    """python3 gpu/spark/X.py ..., in the fetched checkout"""
    root, slower = os.getcwd(), int(os.environ["BLOCK_SLOWER"])
    for p in ("gpu/spark", "gpu/spark/tests", "gpu/arm64/tests", "tests/exact/gpu"):
        sys.path.insert(0, os.path.join(root, p))
    import platform
    import ask
    import job
    import look
    import engine_test as e
    import model as driver
    path = next(x for x in argv[1:] if x.endswith(".gguf"))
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
    else:                                                       # Qwen3.6-35B-A3B: a file of its shape
        e.synth_gguf.MODELS["qwen36-35b"] = e.QWEN36_35B
        if not size(path):
            head, data, _ = e.synth_gguf.build("qwen36-35b")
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
    look.exists, look.driver = lambda p: True, lambda: look.say("driver", "an emulated one")
    look.apart = lambda part: {"programs": [0, ""]}
    which_, shutil.which = shutil.which, lambda t: which_(t) or t
    platform.machine, platform.system = lambda: "aarch64", lambda: "Linux"
    sys.argv = list(argv)
    part = importlib.import_module(os.path.basename(argv[0])[:-3])          # (not as __main__: that would be a second one, without what was put in here)
    try:
        return job.main(*part.JOB)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Runs a job's command block here")
    ap.add_argument("job")
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "..", ".."))
    ap.add_argument("--slower", type=int, default=10)
    ap.add_argument("--says", default="RIGHT RIGHT MEASURED MEASURED", help="each script's last word, for one model")
    return shell(ap.parse_args())


if __name__ == "__main__":
    sys.exit(script(sys.argv[2:]) if sys.argv[1:2] == ["--script"] else main())
