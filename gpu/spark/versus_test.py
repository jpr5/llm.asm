#!/usr/bin/env python3
"""versus_test.py -- versus.py without a GPU, llama.cpp or vLLM (make
test-spark-versus): what it asks of each, what it makes of their answers, and
what it says when one is missing, fails or does not end."""
import json
import os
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
         "backends": "CUDA", "samples_ts": [p / 2 + u / 10 + n / 4 - d / 1000 + k for k in (-3, 0, 90)], "model_filename": a[1]}
        for p in v("-p") for n in v("-n") for u in v("-ub") for d in (v("-d") if "-d" in a else [0])]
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
    def __init__(self, model, max_model_len, gpu_memory_utilization, enable_prefix_caching, max_num_seqs, seed):
        import os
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
    keep = ask.build, ask.right_file, ask.available, job.attempt
    ask.build, ask.right_file, ask.available = lambda folder: "tie-nv", lambda path, model: True, lambda: 110.0
    said = []

    def attempt(cmd, limit, keep=None):
        said.append(cmd)
        with open(cmd[2]) as f:
            lines = [l.split() for l in f]
        keep += ["chip: GB20B, tie-exact/0.2: its sm_120 kernels ran right on this chip before"]
        for i, l in enumerate(lines):
            us = 1000000 if i in (0, versus.ROUNDS) else (len(l) - 1) * 1000 + i
            keep += ["prompt %d: %d tokens in %d us" % (i + 1, len(l) - 1, us), "answer %d: %d steps in %d us, tokens 1" % (i + 1, int(l[0]) - 1, 2560000 + i)]
        return 0
    job.attempt = attempt
    full = ["model.gguf", "--how", "3", "--llama-bench", bench, "--vllm", python, "--vllm-model", model4, "--vllm-memory", "0.25"]
    rc, out, log, left = t.job("", [], versus, full, 0)
    print(out)
    row = {l.split()[0]: l.split()[1:] for l in out.splitlines() if l.startswith(("TIE  ", "llama.cpp  ", "vLLM  "))}
    t.check("three engines, measured", rc == 0 and out.rstrip().splitlines()[-2].startswith("MEASURED, "), out)
    t.check("TIE: memory as asked for, the median without the first", said[0][-1] == "3" and row.get("TIE") == ["1000", "1000", "50.0", "50.0"], row)
    # the faster of 512 and 2,048 at once: 512 / 2 + 204.8, and written tokens 32 - depth / 1000
    t.check("llama.cpp: the faster size of pieces, the median, writing after a prompt's length", row.get("llama.cpp") == ["461", "2253", "236.3", "232.7"] and
            "build 9000 (abcdef012345), CUDA" in out, row)
    with open(os.path.join(d, "asked")) as f:
        asked = f.read()
    t.check("llama.cpp: every layer on the GPU, flash attention, five rounds", asked.count("-ngl 99 -fa 1 -r 5") == 2, asked)
    v = [float(x) for x in row.get("vLLM", [0] * 4)]
    t.check("vLLM: its speeds, 16 at once", 2e5 < v[0] < 512e3 and v[1] > v[0] and 9e3 < v[2] < 13e3 and "16 requests at once" in out and
            "vLLM 0.30.0, PyTorch 2.9.0, awq, 4 bits weights" in out, (v, out))
    t.check("no path in the summary or the log", d not in out + log, [l for l in (out + log).splitlines() if d in l])
    rc, out, log, left = t.job("", [], versus, ["model.gguf"], 0)
    t.check("TIE alone: the others are said to be left out", rc == 0 and out.count("left out") == 2, out)
    bad = os.path.join(d, "bad")
    with open(bad, "w") as f:
        f.write("#!/bin/sh\necho no such option >&2\nexit 3\n")
    os.chmod(bad, 0o755)
    rc, out, log, left = t.job("", [], versus, ["model.gguf", "--llama-bench", bad, "--vllm", python, "--vllm-model", "/nowhere"] +
                               ["--vllm-memory", "0.25"], 0)
    t.check("one that fails: said, and the next goes on", rc == 1 and "ended badly: status 3" in out and "but not all of them" in out and "no such option" in log and
            "unknown weights" in out, out)
    versus.LIMITS["llama.cpp"], t0 = 1, time.time()
    with open(bad, "w") as f:
        f.write("#!/bin/sh\nsleep 60\n")
    rc, out, log, left = t.job("", [], versus, ["model.gguf", "--llama-bench", bad], 0)
    t.check("one that does not end: stopped", rc == 1 and "no end within 1 seconds" in out and time.time() - t0 < 20, out)
    rc, out, log, left = t.job("", [], versus, full, 1)
    t.check("another program on the GPU: nothing is started", rc == 2 and "Stop it first" in out, out)
    ask.build, ask.right_file, ask.available, job.attempt = keep
    subprocess.run(["rm", "-r", d], check=True)
    print("versus_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
