#!/usr/bin/env python3
"""versus_test.py -- versus.py without a GPU, llama.cpp or vLLM (make
test-spark-versus): what it asks of each, what it makes of their answers, and
what it says when one is missing, fails or does not end.  And TIE's part with the
engine itself, as pace_test.py runs it: a file of Qwen3-4B's shape, the model of
the driver and the GPU, no kernel runs."""
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time

import ask
import hello_test as t
import job
import versus

BENCH = """#!/usr/bin/env python3
import json, sys
a = sys.argv[1:]
with open("%s/asked", "a") as f:
    f.write(" ".join(a) + "\\n")
v = lambda k: [int(x) for x in a[a.index(k) + 1].split(",")]
rows = [{"n_prompt": p, "n_gen": n, "n_depth": d, "n_ubatch": u, "avg_ts": 1.0, "build_number": 9000, "build_commit": "abcdef0123456789",
         "backends": "CUDA", "samples_ts": [p / 2 + u / 10 + n / 4 - d / 1000 + k - 7 * (f == 0) for k in (-3, 0, 90)], "model_filename": a[1], "flash_attn": f == 1}
        for f in v("-fa") for p in v("-p") for n in v("-n") for u in v("-ub") for d in (v("-d") if "-d" in a else [0])]
print("a word before it\\n" + json.dumps(rows))
print("a warning", file=sys.stderr)
"""
TORCH = '__version__ = "2.9.0"\n'
VLLM = """import time
__version__ = "0.30.0"
class SamplingParams:
    def __init__(self, temperature, max_tokens, ignore_eos):
        assert temperature == 0 and ignore_eos
        self.n = max_tokens
class O: pass
class LLM:
    def __init__(self, model, max_model_len, gpu_memory_utilization, kv_cache_memory_bytes, enable_prefix_caching, max_num_seqs, seed):
        import os
        if os.environ.get("HANG"):
            time.sleep(60)
        assert kv_cache_memory_bytes >= 16 * 4608 * 36 * 2 * 8 * 128 * 2 and os.environ["HF_HUB_OFFLINE"] == "1"
        assert not enable_prefix_caching and max_model_len >= 4096 + 129 and gpu_memory_utilization == 0.25 and os.environ["VLLM_NO_USAGE_STATS"] == "1"
    def generate(self, prompts, p, use_tqdm):
        time.sleep(len(prompts[0]["prompt_token_ids"]) / 512e3 + p.n / 12900)
        r = []
        for _ in prompts:
            o, c = O(), O()
            c.token_ids, o.outputs = [0] * p.n, [c]
            r.append(o)
        return r
"""

DOCKER = """#!/usr/bin/env python3
# a stand-in: one image, containers that outlive `docker run` when that is stopped
import os, signal, subprocess, sys
D, IMAGE, a = "%s", "vllm/vllm-openai@sha256:" + "ab" * 32, sys.argv[1:]
box = lambda mark: os.path.join(D, "box-" + mark)
if a[0] == "image":
    sys.exit("No such image" if a[-1] != IMAGE else print("arm64"))
if a[0] == "rm":
    open(os.path.join(D, "removed"), "a").write(" ".join(a) + "\\n")
    for i in a[2:]:
        if not i.startswith("id") or not os.path.exists(box(i[2:])):
            sys.exit("No such container")
        os.killpg(int(open(box(i[2:])).read()), signal.SIGKILL)
        os.remove(box(i[2:]))
elif a[0] == "ps":
    mark = a[-1].partition("label=tie-versus=")[2]
    print("id" + mark if mark and os.path.exists(box(mark)) else "", end="")
elif a[0] == "run" and os.environ.get("TAKEN"):
    sys.exit(125)
elif a[0] == "run":
    i = a.index(IMAGE)
    v = lambda k: [a[j + 1] for j in range(i) if a[j] == k]
    assert "--rm" in a[:i] and "--init" in a[:i] and v("--pull") == ["never"] and v("--network") == ["none"] and v("--gpus") == ["all"]
    assert v("--entrypoint") == ["timeout"] and a[i + 1:i + 3] == ["-k", "10"] and int(a[i + 3]) < 900 and a[i + 4] == "python3"
    cmd = a[i + 5:]
    for m in v("--mount"):
        kind, src, dst, ro = m.split(",")
        assert kind == "type=bind" and ro == "readonly" and os.path.exists(src[4:])
        cmd = [src[4:] if x == dst[4:] else x for x in cmd]
    assert not any(x.startswith("/versus") for x in cmd)
    env = dict([e.split("=", 1) for e in v("--env")], PATH=os.environ["PATH"], PYTHONPATH=D + "/py", HANG=os.environ.get("HANG", ""))
    p = subprocess.Popen(["timeout", a[i + 3], sys.executable] + cmd, env=env, start_new_session=True)
    open(box(v("--label")[0].partition("tie-versus=")[2]), "w").write(str(p.pid))
    p.wait()
    os.remove(box(v("--label")[0].partition("tie-versus=")[2]))
    sys.exit(p.returncode)
"""


def engine_part(d):
    sys.path.insert(0, os.path.join(ask.ROOT, "gpu", "arm64", "tests"))
    import engine_test as e
    model, questions = ask.recorded()
    program, image = e.build(os.path.join(d, "b"))
    file = os.path.join(d, "Qwen3-4B-Q4_K_M.gguf")
    subprocess.run([sys.executable, os.path.join(ask.ROOT, "00-engine", "tools", "trace", "synth_gguf.py"), "qwen3-4b", file], check=True,
                   stdout=subprocess.DEVNULL)
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / 151936))[0]))
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    size = dict(model, bytes=os.path.getsize(file))
    one = [x for n in versus.SIZES for x in list(range(n, n + versus.WRITE + 1)) * versus.ROUNDS]
    tokens = next(q["want"] for q in questions if q["name"] == "long") + one

    def gpu(tokens):
        return e.Gpu(image, e.giving(list(tokens)))
    keep = ask.recorded, ask.build, ask.checksum, ask.available
    ask.build, ask.checksum = lambda folder: program, lambda path: model["sha256"]
    ask.recorded, ask.available = lambda which=None: (size, zeros), lambda: 110.0
    m, fast = gpu(tokens), gpu(tokens)
    rc, out, log, left = t.job(program, [fast, m], versus, [file, "--how", "3"], 0)
    print(out)
    row = [l.split()[2:] for l in out.splitlines() if l.startswith("TIE exact  ")]
    names = e.kernel_names()
    t.check("fast mode first, then exact mode", [any(names[l["at"]] == "k_fused_qk_rope_gqa_f16" for l in x.list) for x in (fast, m)] == [True, False] and
            "TIE fast  " in out and "that costs, against TIE fast: " in out, out)
    t.check("TIE's engine: a recorded question, then prompts of 512 and 4,096 tokens and 128 after each, six times", rc == 0 and not left and
            "the recorded question got the recorded answer" in out and len(row) == 1 and all(float(x) > 0 for x in row[0]), out + log[-3000:])
    t.check("its memory as --how 3 has it", {k for k, n in m.how.items() if n > 1 << 30} == {(True, True)}, m.how)
    machines = [gpu(tokens) for _ in range(5)]
    rc, out, log, left = t.job(program, list(machines), versus, [file, "--next"], 0)
    has = [[any(names[l["at"]] == n for l in x.list) for x in machines] for n in ("k_att128", "k_kq4_glu_128", "k_x_attn_p")]
    t.check("--next: both modes once more as they were, exact mode's answers the same, and fast mode with small Q6_K matrices in 16 bits", rc == 0 and not left and
            has == [[False] * 5, [True, False, False, True, False], [False, True, False, False, False]] and "TIE exact, was " in out and "as the engine as it is" in out, (has, out))
    other = [x + (x == 600) for x in tokens]
    rc, out, log, left = t.job(program, [gpu(tokens), gpu(tokens), gpu(tokens), gpu(tokens), gpu(other)], versus, [file, "--next"], 0)
    t.check("--next: another token in exact mode ends it", rc == 1 and "OTHER TOKENS or probabilities than the engine as it is" in out, out)
    tokens[-7] += 1
    rc, out, log, left = t.job(program, [gpu(tokens), gpu(tokens)], versus, [file, "--how", "3"], 0)
    t.check("another token in the last round: not measured", rc == 1 and "different answers" in out, out)
    ask.recorded, ask.build, ask.checksum, ask.available = keep
    os.remove(file)
    big = third(d, program, image)
    t.check("without --how: the engine's own way", big == [{(True, "own")}] * 2, big)


def third(d, program, image):
    """Qwen3.5-4B, beside a llama.cpp that isn't there and without vLLM -> each engine's large memory"""
    import ask_test
    keep, versus.ROUNDS = versus.ROUNDS, 2
    first = ask.recorded("qwen3.5-4b-q4_k_m")[1]
    long = next(q["want"] for q in first if q["name"] == "long")
    ask_test.TOKENS = (long + [0] * (len(versus.SIZES) * versus.ROUNDS * (versus.WRITE + 1))) * 2
    rc, out, machines = ask_test.second(d, program, image, versus, (), None, 2)
    ask_test.TOKENS = None
    versus.ROUNDS = keep
    t.check("Qwen3.5-4B: measured, too", rc == 0 and "the recorded question got the recorded answer" in out and out.count("left out") == 2, out)
    rc, out, _ = ask_test.second(d, program, image, versus, ["--vllm-image", "x"], None, 1)
    t.check("Qwen3.5-4B with vLLM: refused, its checkpoint is another model's", rc == -1 and "another model's" in out and "nothing was started" in out, out)
    keep, versus.ROUNDS = versus.ROUNDS, 2
    long = next(q["want"] for q in ask.recorded("gpt-oss-20b-mxfp4")[1] if q["name"] == "long")
    ask_test.TOKENS = (long + [0] * (len(versus.SIZES) * versus.ROUNDS * (versus.WRITE + 1))) * 2
    rc, out, _ = ask_test.oss(d, program, image, versus, (), None, 2)
    t.check("gpt-oss: measured, too", rc == 0 and "the recorded question got the recorded answer" in out and out.count("left out") == 2, out)
    long = next(q["want"] for q in ask.recorded("qwen4-35b-a3b-ud-iq4_xs")[1] if q["name"] == "long")
    ask_test.TOKENS = (long + [0] * (len(versus.SIZES) * versus.ROUNDS * (versus.WRITE + 1))) * 2
    rc, out, _ = ask_test.four(d, program, image, versus, (), None, 2)
    more = []
    for which in ask_test.REAL:
        long = next(q["want"] for q in ask.recorded(which)[1] if q["name"] == "long")
        sizes, versus.SIZES = versus.SIZES, (512, 4096)
        ask_test.TOKENS = (long + [0] * (len(versus.SIZES) * versus.ROUNDS * (versus.WRITE + 1))) * 2
        more.append((which, *ask_test.fifth(d, program, image, which, versus, (), None, 2)[:2]))
        versus.SIZES = sizes
    for which, status, said in more:
        t.check("%s: measured, too" % which, status == 0 and "read 4,096" in said and "the recorded question got the recorded answer" in said, said)
    ask_test.TOKENS, versus.ROUNDS = None, keep
    t.check("Qwen4: measured with what its context holds", rc == 0 and "read 1,792" in out and "the recorded question got the recorded answer" in out, out)
    return [{k for k, n in m.how.items() if n > 1 << 30} for m in machines]


def main():
    d = tempfile.mkdtemp()
    model, questions = ask.recorded()
    texts = versus.prompts(questions)
    t.check("prompts of 512 and 4,096 ids, the long question over and over", [len(x) for x in texts.values()] == [512, 4096] and
            texts[4096][1670:1680] == texts[512][:10])
    bench, model4 = os.path.join(d, "llama-bench"), os.path.join(d, "awq")
    with open(bench, "w") as f:
        f.write(BENCH % d)
    os.chmod(bench, 0o755)
    os.makedirs(os.path.join(d, "py", "vllm")), os.makedirs(os.path.join(d, "py", "torch")), os.makedirs(model4)
    for n, x in (("vllm", VLLM), ("torch", TORCH)):
        with open(os.path.join(d, "py", n, "__init__.py"), "w") as f:
            f.write(x)
    with open(os.path.join(model4, "config.json"), "w") as f:
        json.dump({"quantization_config": {"quant_method": "awq", "bits": 4}}, f)
    python = "env PYTHONPATH=%s/py %s" % (d, sys.executable)
    with open(os.path.join(model4, "model.safetensors"), "wb") as f:
        f.write(b"weights")
    with open(os.path.join(d, "docker"), "w") as f:
        f.write(DOCKER % d)
    os.chmod(os.path.join(d, "docker"), 0o755)
    path, os.environ["PATH"] = os.environ["PATH"], d + ":" + os.environ["PATH"]
    awq, versus.AWQ = versus.AWQ, dict(versus.AWQ, bytes=7, sha256=hashlib.sha256(b"weights").hexdigest())
    image = ["--vllm-image", "vllm/vllm-openai@sha256:" + "ab" * 32, "--vllm-model", model4, "--vllm-memory", "0.25"]
    keep = ask.build, ask.right_file, ask.available, job.attempt, ask.recorded
    questions = [dict(q, lnp=ask.sums("3ff0 " * q["n"], q["n"])) for q in questions if q["name"] == "long"]
    ask.recorded = lambda which=None: (model, questions)
    ask.build, ask.right_file, ask.available = lambda folder: "tie-nv", lambda path, model: True, lambda: 110.0
    said, other = [], None

    def attempt(cmd, limit, keep=None):
        said.append(cmd)
        with open(cmd[2]) as f:
            first, *lines = [l.split() for l in f]
        want = questions[-1]["want"]
        t.check("the recorded question comes first", first == [str(x) for x in [len(want)] + questions[-1]["ids"]])
        keep += ["chip: GB20B, tie-exact/0.2: its sm_120 kernels ran right on this chip before", "prompt 1: %d tokens in 9 us" % (len(first) - 1),
                 "answer 1: %d steps in 9 us, tokens %s" % (len(want) - 1, " ".join(map(str, want[:-1] + [want[-1] + (other == "first")]))),
                 "# lnp" + " 3ff0" * len(want)]
        for i, l in enumerate(lines):
            us = 1000000 if i in (0, versus.ROUNDS) else (len(l) - 1) * 1000 + i
            keep += ["prompt %d: %d tokens in %d us" % (i + 2, len(l) - 1, us), "answer %d: %d steps in %d us, tokens 1" % (i + 2, int(l[0]) - 1, 2560000 + i),
                     "# lnp " + ("77" if i == other else "3ff0")]
        return 0
    job.attempt = attempt
    full = ["model.gguf", "--how", "3", "--llama-bench", bench, "--vllm", python, "--vllm-model", model4, "--vllm-memory", "0.25"]
    rc, out, log, left = t.job("", [], versus, full, 0)
    print(out)
    row = {l.split()[0]: l.replace(" b9000 ", " ").split()[1:] for l in out.splitlines() if l.startswith(("llama.cpp b", "vLLM  "))}
    row.update({" ".join(l.split()[:2]): l.split()[2:] for l in out.splitlines() if l.startswith(("TIE fast  ", "TIE exact  "))})
    t.check("three engines, measured", rc == 0 and out.rstrip().splitlines()[-2].startswith("MEASURED, "), out)
    t.check("TIE: fast, then exact, memory as asked for, the median without the first", [x[-1] for x in said[:2]] == ["19", "3"] and
            row.get("TIE fast") == row.get("TIE exact") == ["1000", "1000", "50.0", "50.0"] and "0% of the speed reading 512" in out, row)
    # the faster of 512 and 2,048 at once: 512 / 2 + 204.8, and written tokens 32 - depth / 1000
    t.check("llama.cpp: the faster size of pieces, the median, writing after a prompt's length", row.get("llama.cpp") == ["461", "2253", "236.3", "232.7"] and
            "b9000 (abcdef012345), CUDA" in out and "\nllama.cpp b9000 " in out, row)
    with open(os.path.join(d, "asked")) as f:
        asked = f.read()
    t.check("llama.cpp: every layer on the GPU, with and without flash attention, five rounds", asked.count("-ngl 99 -fa 0,1 -r 5") == 2 and asked.count("-ub 512,2048") == 2, asked)
    t.check("llama.cpp: which settings its numbers are from", "llama.cpp's fastest: read 512: -fa 1 -ub 2048; read 4096: -fa 1 -ub 2048; write 512: -fa 1 -ub 2048; write 4096: -fa 1 -ub 2048" in out, out)
    v = [float(x) for x in row.get("vLLM", [0] * 4)]
    t.check("vLLM: its speeds, 16 at once", 1e4 < v[0] < 512e3 and v[1] < 512e3 and 1e3 < v[2] < 2e4 and "16 requests at once" in out and
            "vLLM 0.30.0, PyTorch 2.9.0, awq, 4 bits weights" in out, (v, out))
    t.check("no path in the summary or the log", d not in out + log, [l for l in (out + log).splitlines() if d in l])
    rc, out, log, left = t.job("", [], versus, ["model.gguf"], 0)
    t.check("TIE alone: the others are said to be left out", rc == 0 and out.count("left out") == 2, out)
    asks, versus.look.apart, naps = versus.look.apart, lambda part: {"programs": [0, "Unknown Error"]}, versus.time.sleep
    versus.time.sleep = lambda s: None
    t.check("nobody can say whether the GPU is free: not started", versus.alone() is False)
    versus.look.apart, versus.time.sleep = asks, naps
    bad = os.path.join(d, "bad")
    with open(bad, "w") as f:
        f.write("#!/bin/sh\necho no such option >&2\nexit 3\n")
    os.chmod(bad, 0o755)
    rc, out, log, left = t.job("", [], versus, ["model.gguf", "--llama-bench", bad, "--vllm", python, "--vllm-model", model4] +
                               ["--vllm-memory", "0.25"], 0)
    t.check("one that fails: said, and the next goes on", rc == 1 and "ended badly: status 3" in out and "but not all of them" in out and "no such option" in log and
            "awq, 4 bits weights" in out, out)
    with open(bad, "w") as f:
        f.write('#!/bin/sh\ncase "$*" in *" -ot per_layer_token_embd=CPU"*) exec %s "$@" ;; esac\nexit 3\n' % bench)
    ask.recorded = lambda which=None: (dict(model, file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", ple={}), questions)
    rc, out, log, left = t.job("", [], versus, ["model.gguf", "--llama-bench", bad], 0)
    ask.recorded = lambda which=None: (model, questions)
    t.check("Qwen4: where llama.cpp fails, once more with the table in the CPU's part", rc == 0 and "ended badly: status 3" in out and
            "\nllama.cpp b9000 " in out and "read 1,792" in out, out)
    versus.LIMITS["llama.cpp"], t0 = 1, time.time()
    with open(bad, "w") as f:
        f.write("#!/bin/sh\nsleep 60\n")
    rc, out, log, left = t.job("", [], versus, ["model.gguf", "--llama-bench", bad], 0)
    t.check("one that does not end: stopped", rc == 1 and "no end within 1 seconds" in out and time.time() - t0 < 20, out)
    rc, out, log, left = t.job("", [], versus, full, 1)
    t.check("another program on the GPU: nothing is started", rc == 2 and "Stop it first" in out, out)

    boxes = lambda: [f for f in os.listdir(d) if f.startswith("box-")]
    rc, out, log, left = t.job("", [], versus, ["model.gguf"] + image, 0)
    t.check("vLLM in a container: measured, and it is gone", rc == 0 and "vLLM 0.30.0" in out and "its container is gone" in out and not boxes() and d not in out + log, out + log)
    os.environ["TAKEN"] = "1"
    rc, out, log, left = t.job("", [], versus, ["model.gguf"] + image, 0)
    del os.environ["TAKEN"]
    t.check("docker made no container: none is removed", rc == 1 and "status 125" in out and not os.path.exists(os.path.join(d, "removed")), out + log)
    os.environ["HANG"] = "1"
    keep_limit, versus.LIMITS["vLLM"], t0 = versus.LIMITS["vLLM"], 62, time.time()
    rc, out, log, left = t.job("", [], versus, ["model.gguf"] + image, 0)
    t.check("a container that doesn't end: its own limit stops it", rc == 1 and "status 124" in out and "its container is gone" in out and not boxes() and time.time() - t0 < 20, out + log)
    versus.LIMITS["vLLM"], limit, t0 = 2, versus.container, time.time()
    versus.container = lambda *a: limit(*a[:4], 600)
    rc, out, log, left = t.job("", [], versus, ["model.gguf"] + image, 0)
    versus.container, versus.LIMITS["vLLM"] = limit, keep_limit
    t.check("`docker run` that doesn't end: the container is stopped and removed", rc == 1 and "no end within 2 seconds" in out and "its container is gone" in out and
            not boxes() and time.time() - t0 < 30, out + log)
    there, box = os.path.join(d, "there"), versus.container

    def named(image, name, *a):
        subprocess.Popen(["sh", "-c", "while [ ! -s %s/box-%s ]; do sleep 0.1; done; cp %s/box-%s %s" % (d, name, d, name, there)])
        return box(image, name, *a)
    versus.container, t0 = named, time.time()
    t.soon(there)
    rc, out, log, left = t.job("", [], versus, ["model.gguf"] + image, 0)
    versus.container = box
    t.check("ended from outside: the container is stopped and removed", rc == 1 and "stopped from outside" in out and "its container is gone" in out and
            not boxes() and t.ended(open(there).read()) and time.time() - t0 < 30, out + log)
    del os.environ["HANG"], said[:]
    for what, more in (("no such image", ["--vllm-image", "vllm/vllm-openai:other", "--vllm-model", model4]), ("no llama-bench", ["--llama-bench", d + "/none"]),
                       ("no model", image[:2] + ["--vllm-model", "/nowhere"]), ("another model", image[:2] + ["--vllm-model", os.path.join(d, "py")])):
        with open(os.path.join(d, "py", "model.safetensors"), "wb") as f:
            f.write(b"another")
        rc, out, log, left = t.job("", [], versus, ["model.gguf"] + more, 0)
        t.check(what + ": nothing is started", rc == 1 and not said and "NOT RUN: something is missing" in out, out)
    other = "first"
    rc, out, log, left = t.job("", [], versus, ["model.gguf"], 0)
    t.check("a wrong token in the recorded answer: not measured", rc == 1 and "OTHER TOKENS" in out and "NOT MEASURED" in out, out)
    other = 3
    rc, out, log, left = t.job("", [], versus, ["model.gguf"], 0)
    t.check("other probabilities in one round: not measured", rc == 1 and "different answers" in out and "NOT MEASURED" in out, out)
    versus.AWQ, os.environ["PATH"] = awq, path
    ask.build, ask.right_file, ask.available, job.attempt, ask.recorded = keep
    engine_part(d)
    subprocess.run(["rm", "-r", d], check=True)
    print("versus_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
