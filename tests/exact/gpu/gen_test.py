#!/usr/bin/env python3
"""gen_test.py --cpu ASM_LLM [--cpu35 ASM_LLM_QWEN35] [--tieops TIEOPS] [--tokens N] [--refs DIR] [--xtest]
            [--prompt N] [--contexts C,C,...] MODEL.gguf ...

Exact mode on the GPU while generating: every logit of every written token against the CPU engine's bytes, after
a short chat prompt and after one of about a thousand tokens. (Prompt logits and text do not show rows that are
read only while generating: docs/EXACT.md, Q6_K.)

The CPU's logits are taken with gdb where the engine picks the token (argmax_f32), so --cpu and --cpu35 are builds
with their symbols: make inference LDFLAGS="--gc-sections -z noexecstack -z noseparate-code", and the same with
MODEL_ARCH=qwen35 (qwen35, qwen35moe, qwen3moe and qwen4exp files). Their hashes and token ids are kept in --refs (one small
file per model and prompt), so that machine needs no GPU, and the GPU's needs only them: without --tieops only the
references are made. TIEOPS is scripts/gpu/ops.sh's, on a GPU box with NVIDIA's driver. --xtest: TIE_EXACT=t, for a
GPU that a model's exact mode is not offered on (docs/GPU-OPS.md). --prompt: one prompt of N made-up ids in place of
the two. --contexts: the GPU's run once at each context (default 4096): which kernels read the cache, and how, goes
by its length. MODEL.gguf.ple, if there, is a Qwen4 file's table of n-gram rows.

Exit status 0: every step the same bytes, 1: not.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

SHORT = "Explain in a few sentences why the sky is blue at noon and red in the evening, then name three planets with the same colours."
SECTION = "Section %d: the pump at station %d ran for %d hours, and the crew of %d changed its filter on day %d. "
LONG = ("Here is a log. " + "".join(SECTION % (i, i % 7 + 1, i * 13 % 90 + 5, i % 5 + 2, i * 3 % 28 + 1) for i in range(1, 29))
        + "Write a report on the pumps, station by station.")
TAP = r"""
import gdb, hashlib
class B(gdb.Breakpoint):
    def stop(self):
        n = int(gdb.parse_and_eval("$rsi"))
        m = gdb.selected_inferior().read_memory(int(gdb.parse_and_eval("$rdi")), 4 * n)
        print("STEP %d %s" % (n, hashlib.md5(bytes(m)).hexdigest()), flush=True)
        return False
gdb.execute("set pagination off")
gdb.execute("set confirm off")
B("*argmax_f32")
gdb.execute("run")
"""


def ids(text, key):
    m = re.search(key + r":\s*([0-9, ]+)", text)
    return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", type=os.path.abspath)
    ap.add_argument("--cpu35", type=os.path.abspath)
    ap.add_argument("--tieops", type=os.path.abspath)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--refs", type=os.path.abspath)
    ap.add_argument("--xtest", action="store_true")
    ap.add_argument("--prompt", type=int)
    ap.add_argument("--contexts", default="4096")
    ap.add_argument("models", nargs="+", type=os.path.abspath)
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="gen-")
    refs = a.refs or work
    os.makedirs(refs, exist_ok=True)
    tap = os.path.join(work, "tap.py")
    with open(tap, "w") as f:
        f.write(TAP)
    bad = 0
    for m in a.models:
        name, ple = os.path.basename(m), m + ".ple" if os.path.exists(m + ".ple") else None
        for what, text in (("short", SHORT), ("long", LONG)) if not a.prompt else ((str(a.prompt), None),):
            r = os.path.join(refs, "%s-%s-%d.json" % (name, what, a.tokens))
            if not os.path.exists(r):
                with open(m, "rb") as f:
                    head = f.read(1 << 16)
                cpu = a.cpu35 if a.cpu35 and any(x in head for x in (b"qwen35", b"qwen3moe", b"qwen4exp")) else a.cpu
                made = [(i * 7919 + 1013) % 900 + 100 for i in range(a.prompt or 0)]
                ask = ["-p", text] if text else ["--tokens", ",".join(map(str, made))]
                p = subprocess.run(["gdb", "-q", "-batch", "-nx", "-x", tap, "--args", cpu, "-m", m, "-c", str(max(4096, len(made) + a.tokens + 64)),
                                    "-t", str(a.threads), "--exact", "--print-tokens", *(["--ple", ple] if ple else []), *ask, "-n", str(a.tokens)], capture_output=True, stdin=subprocess.DEVNULL)
                t = p.stdout.decode("utf-8", "replace") + "\n" + p.stderr.decode("utf-8", "replace")
                got = dict(prompt=made or ids(t, "PROMPT_TOKENS"), tokens=ids(t, "GEN_TOKENS"),
                           steps=[[int(n), h] for n, h in re.findall(r"STEP (\d+) ([0-9a-f]{32})", t)])
                if not got["prompt"] or not got["tokens"] or len(got["steps"]) < len(got["tokens"]):
                    sys.exit("gen_test: the CPU engine, %s: %s" % (name, t[-600:]))
                with open(r, "w") as f:
                    json.dump(got, f)
            with open(r) as f:
                want = json.load(f)
            head = "%s, %d ids, %d written" % (name, len(want["prompt"]), len(want["tokens"]))
            if not a.tieops:
                print("reference %s: %s" % (head, want["steps"][-1][1][:8]), flush=True)
                continue
            path, dump = os.path.join(work, "ids"), os.path.join(work, "steps.f32")
            with open(path, "w") as f:
                f.write(",".join(map(str, want["prompt"])))
            for ctx in a.contexts.split(","):
                if os.path.exists(dump):
                    os.remove(dump)
                n = len(want["tokens"])
                env = dict(os.environ, TIE_EXACT="t" if a.xtest else "1", TIE_CACHED="1", TIE_MAX_SEQ=ctx, TIE_DUMP_STEPS=dump, **(dict(TIE_PLE_PATH=ple) if ple else {}))
                p = subprocess.run([a.tieops, m, "ids", path, str(n)], env=env, capture_output=True, stdin=subprocess.DEVNULL)
                t = p.stdout.decode("utf-8", "replace") + "\n" + p.stderr.decode("utf-8", "replace")
                size = os.path.getsize(dump) if os.path.exists(dump) else 0
                toks, same = ids(t, "GEN_TOKENS") or [], 0
                row = size // n if size % n == 0 else 0
                if p.returncode == 0 and row:
                    with open(dump, "rb") as f:
                        for k in range(n):              # (the file's rows may be longer than the vocabulary)
                            b = f.read(row)
                            same += len(b) >= 4 * want["steps"][k][0] and hashlib.md5(b[:4 * want["steps"][k][0]]).hexdigest() == want["steps"][k][1]
                ok = same == n and toks[:n] == want["tokens"]
                bad += not ok
                print("%s  %s, context %s: %d of %d steps the CPU's bytes (%d logits each)%s" % (
                    "ok  " if ok else "FAIL", head, ctx, same, n, want["steps"][0][0], "" if ok else ", exit %d: %s" % (p.returncode, t.strip()[-300:])), flush=True)
    print("gen_test: %s" % ("%d WRONG" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
