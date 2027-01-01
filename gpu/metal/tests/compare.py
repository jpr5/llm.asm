#!/usr/bin/env python3
"""Greedy output of tie-metal against TIE's CPU engine (fast mode, in a
linux/arm64 container) and llama.cpp's Metal backend (llama-server), on the
same prompt token ids.

    compare.py --metal build/metal/tie-metal --cpu DIR/asm-llm \
               --llama-server LLAMA/build/bin/llama-server -m MODEL.gguf [-n 64]

The CPU engine tokenizes each prompt with the chat template (TIE's own
tokenizer) and prints the prompt ids; those ids go to tie-metal and to
llama.cpp as they are. For every prompt it prints how many generated tokens
agree with each reference, from the first, and whether two tie-metal runs
gave the same ids (decision 63: GPU fast mode is checked against llama.cpp
and for identical runs, not against the CPU's exact bytes).
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

PROMPTS = [
    "What is 2+2?",
    "Write a haiku about the sea.",
    "Explain in three sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    "Translate to French: The cat sleeps on the warm windowsill every afternoon.",
    "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
]

EOS = (151643, 151645)

LONG = ("The history of computing is a story of abstraction layered on abstraction. "
        "Early machines were programmed by rewiring panels; later, stored programs let "
        "the same hardware run many tasks. Assemblers turned mnemonics into machine code, "
        "compilers turned structured languages into assembly, and operating systems hid "
        "the details of devices behind files and processes. ")


def cpu_run(cpu, model, prompt, n, ctx):
    d = os.path.dirname(os.path.abspath(cpu))
    m = os.path.abspath(model)
    r = subprocess.run(["docker", "run", "--rm", "--platform", "linux/arm64", "--network", "none",
                        "-v", d + ":/e:ro", "-v", os.path.dirname(m) + ":/m:ro", "debian:bookworm-slim",
                        "/e/" + os.path.basename(cpu), "-m", "/m/" + os.path.basename(m), "-p", prompt,
                        "-n", str(n), "-c", str(ctx), "--fast", "--print-tokens"],
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    p = re.search(r"PROMPT_TOKENS:([0-9,]+)", out)
    g = re.search(r"GEN_TOKENS:([0-9,]*)", out)
    if not p:
        sys.exit("cpu engine: no PROMPT_TOKENS\n" + out[-2000:])
    gen = [int(x) for x in g.group(1).split(",") if x] if g else []
    return [int(x) for x in p.group(1).split(",")], gen


def metal_run(metal, model, ids, n, ctx):
    r = subprocess.run([metal, "-m", model, "-c", str(ctx), "--fast", "--ids", ",".join(map(str, ids)), "-n", str(n)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode:
        sys.exit("tie-metal failed:\n" + r.stderr[-2000:])
    return [int(x) for x in r.stdout.split()], r.stderr.strip().splitlines()[-1]


class Llama:
    def __init__(self, exe, model, ctx):
        self.port = free_port()
        self.p = subprocess.Popen([exe, "-m", model, "-c", str(ctx), "-ngl", "99", "--port", str(self.port),
                                   "--host", "127.0.0.1", "-np", "1", "--no-webui"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.monotonic() + 120
        while time.monotonic() < end:
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=1).read()
                return
            except Exception:
                time.sleep(0.5)
        self.close()
        sys.exit("llama-server did not start")

    def gen(self, ids, n):
        body = {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False,
                "return_tokens": True, "samplers": ["top_k"]}
        req = urllib.request.Request("http://127.0.0.1:%d/completion" % self.port, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = json.loads(urllib.request.urlopen(req, timeout=600).read())["tokens"]
        while t and t[-1] in EOS:           # llama-server sends the EOS id; the engines do not
            t = t[:-1]
        return t

    def close(self):
        self.p.terminate()
        self.p.wait()


def agree(a, b):
    k = 0
    while k < len(a) and k < len(b) and a[k] == b[k]:
        k += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("-c", "--ctx", type=int, default=4096)
    a = ap.parse_args()
    prompts = PROMPTS + ["Summarize this text in one sentence:\n" + LONG * 8,
                         "Summarize this text in one sentence:\n" + LONG * 30]
    ll = Llama(a.llama_server, a.model, a.ctx)
    tot = {"llama": 0, "cpu": 0, "n": 0, "same": 0}
    try:
        print("model %s, %d new tokens at most" % (os.path.basename(a.model), a.n))
        for p in prompts:
            ids, cpu = cpu_run(a.cpu, a.model, p, a.n, a.ctx)
            m1, stat = metal_run(a.metal, a.model, ids, a.n, a.ctx)
            m2, _ = metal_run(a.metal, a.model, ids, a.n, a.ctx)
            lc = ll.gen(ids, a.n)
            # references stop at EOS without sending it; so does tie-metal
            kl, kc = agree(m1, lc), agree(m1, cpu)
            n = max(len(m1), len(lc))
            tot["llama"] += kl; tot["cpu"] += kc; tot["n"] += n; tot["same"] += (m1 == m2)
            print("prompt %5d ids | metal %3d tokens | = llama.cpp %3d/%-3d %s | = CPU fast %3d/%-3d | rerun %s"
                  % (len(ids), len(m1), kl, len(lc), "all" if m1 == lc else "   ", kc, len(cpu),
                     "same" if m1 == m2 else "DIFFERS"), flush=True)
        print("totals: agree with llama.cpp %d of %d tokens; identical reruns %d of %d"
              % (tot["llama"], tot["n"], tot["same"], len(prompts)))
    finally:
        ll.close()


if __name__ == "__main__":
    main()
