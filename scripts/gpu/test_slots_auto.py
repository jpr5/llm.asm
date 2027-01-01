#!/usr/bin/env python3
"""test_slots_auto.py FOLDER -- how many requests at a time the container's engine takes with TIE_SLOTS=auto, its own setting, and why, without a GPU.

FOLDER has the container's worker on the tracing NVRM (scripts/gpu/trace/link.sh) as on cards of 58, 80, 142 and 48 SMs (tie-gpu86-58 and
so on: L4, A10G, L40S, and one that has run nothing), as on an RTX PRO 4500 (tie-gpu120-82), on Blackwell cards with as many SMs as the first three (tie-gpu120-58 and so on: they have run nothing) and on a V100 (tie-gpu70).  Files with the shape of real models and zeros
for weights: four at a time where slots.inc's sl_ran has the model and the card, else one, with a line that says so; a number that the
customer asks for wins where there are kernels for several (on a card that has run nothing there are none, and a line says that too); what each request has on a card with little memory (tie-gpu86-58-small), and that a context somebody asks for isn't made shorter for more of them; and a card whose engine has no such passes takes one whatever is asked, and says that.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

import test_slots_memory as M


def ready(prog, model, mode, slots, ctx="2048"):
    """-> requests at a time as READY says, stderr"""
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([prog, "-m", model, "-c", ctx, "-t", "1", mode, "--slots", slots, "--worker"], stdin=subprocess.DEVNULL, capture_output=True, cwd=d, timeout=300)
    b = p.stdout
    if p.returncode or len(b) < 8 or b[5] != 0x81:
        return None, p.stderr.decode("utf-8", "replace")[-500:]
    n = struct.unpack_from("<I", b)[0]
    return struct.unpack_from("<I", b, 8 + n - 8)[0], p.stderr.decode("utf-8", "replace")


def small(prog, model):
    """a card with room for four requests, with fewer than 8,192 tokens each: that many it has by itself, too, down to 4,096 each, and below
    that there are fewer.  Each time a line says how many, what each has, and what one alone would"""
    bad = 0
    for slots, asked, least in (("auto", 4, 4096), ("4", 4, 4096), ("16", 16, 4096)):
        got, t = ready(prog, model, "--fast", slots, "auto")
        m = re.search(r"^.*ops: (\d+) requests at a time, (as TIE_SLOTS asks, )?(\d+) tokens each(: not (\d+), there's no room for them with (\d+))?; TIE_SLOTS=1 gives (\d+) to one$", t, re.M)
        ok = m is not None and got == int(m[1]) and int(m[3]) >= least and int(m[7]) > int(m[3])
        if asked == 4:
            ok = ok and got == 4 and int(m[3]) < 8192 and (m[2] is None) == (slots == "auto") and not m[4]
        else:
            ok = ok and 1 < got < asked and not m[2] and (int(m[5]), int(m[6])) == (asked, least)
        bad += not ok
        print("%s  a small card, TIE_SLOTS=%s: %s at a time: %s" % ("ok  " if ok else "FAIL", slots, got, m[0] if m else t[-600:]), flush=True)
    return bad


def whole(prog, d):
    """Qwen3.6-35B-A3B as it is, over zeros, which leaves an L4 a GiB: by itself the engine has four requests with 4,096 tokens or more, and each two
    copies of its running state, in the computer's memory, so that a chat isn't read again with every message (gpu/bm/runtime/ops/copies.inc)"""
    with open(os.path.join(M.R.HERE, "real_files.json")) as f:
        x = json.load(f)["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"]
    model = os.path.join(d, "whole.gguf")
    chat = [k for k in M.read(os.path.join(d, "synth-q35moe-g4.gguf")) if k[0] == "tokenizer.chat_template"]     # (the container's program wants one)
    M.R.write(model, x["keys"] + [k for k in chat if k[0] not in {y[0] for y in x["keys"]}], x["tensors"], True, M.R.shape_of(x["keys"])[1])
    got, t = ready(prog, model, "--fast", "auto", "auto")
    two, u = ready(prog, model, "--fast", "auto", "8192")       # (a context that somebody asked for wins over the number of requests)
    os.unlink(model)
    each, n = re.search(r"ops: 4 requests at a time, (\d+) tokens each", t), re.search(r"a request can go on from: (\d+) at most", t)
    ok = got == 4 and each is not None and int(each[1]) >= 4096 and n is not None and int(n[1]) >= 2
    print("%s  an L4 with all of Qwen3.6-35B-A3B, TIE_SLOTS=auto: %s at a time: %s" % ("ok  " if ok else "FAIL", got, "; ".join(l for l in t.split("\n") if "at a time" in l or "go on from" in l)[:400] or t[-400:]), flush=True)
    line = re.search(r"ops: \d+ requests at a time, .*", u)
    fits = two == 2 and line is not None and "at a time, 8192 tokens each: not 4," in line[0]
    print("%s  the same with TIE_CTX_LEN=8192: %s at a time: %s" % ("ok  " if fits else "FAIL", two, line[0] if line else u[-400:]), flush=True)
    return (not ok) + (not fits)


def main():
    folder, bad = os.path.abspath(sys.argv[1]), 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(M.ROOT, "aarch64/tests/gen_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        src = M.read(os.path.join(d, "synth-g4-turns.gguf"))
        files = {}
        for name, width in (("Qwen3-4B", 2560), ("Qwen3-8B", 4096), ("a width that no card has run", 1024)):
            files[name] = os.path.join(d, "%d.gguf" % width)
            M.write(files[name], src, *M.qwen3(width))
        subprocess.run([sys.executable, os.path.join(M.ROOT, "tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", "synth-q35moe-g4.gguf"], check=True, stdout=subprocess.DEVNULL)
        files["Qwen3.6-35B-A3B"] = os.path.join(d, "q36.gguf")
        M.write(files["Qwen3.6-35B-A3B"], M.read(os.path.join(d, "synth-q35moe-g4.gguf")), *M.qwen35moe())
        for prog in ("tie-gpu86-58", "tie-gpu86-80", "tie-gpu86-142", "tie-gpu86-48", "tie-gpu120-82", "tie-gpu120-80", "tie-gpu120-58", "tie-gpu120-142", "tie-gpu70"):
            for name, slots, mode in (("Qwen3.6-35B-A3B", "auto", "--fast"), ("Qwen3.6-35B-A3B", "3", "--fast"), ("Qwen3-4B", "auto", "--fast"), ("Qwen3-4B", "auto", "--exact"), ("Qwen3-4B", "3", "--fast"), ("Qwen3-8B", "auto", "--fast"), ("a width that no card has run", "auto", "--fast"),
                                      ("a width that no card has run", "6", "--fast")):
                none, asked = prog == "tie-gpu70", slots != "auto"
                if prog in ("tie-gpu120-58", "tie-gpu120-142") and (asked or "width" in name):
                    continue                                            # (what these two are for: that no row of an older card is taken for theirs)
                ran = name in ("Qwen3-4B", "Qwen3.6-35B-A3B") if prog == "tie-gpu120-82" else "width" not in name and prog != "tie-gpu86-48" and "gpu120" not in prog
                never = name == "Qwen3.6-35B-A3B" and not ran           # (a running state: whoever asks, only where a card has run it)
                bare = prog == "tie-gpu86-48" and asked and not never   # (no kernels for a few rows there: slots_check.inc)
                want = 1 if none or never or bare else int(slots) if asked else 4 if ran else 1
                if none and "35B" in name:                              # (a V100 has no kernels for experts: it doesn't start, whatever is asked)
                    want = None
                line = r"not starting: the GPU has no kernel" if want is None else r"one request at a time \(this GPU's engine takes no more" if none else r"not with this model on this GPU" if never and asked else \
                    r"no kernel for so many requests in a pass .*fewer at a time: 1" if bare else "" if asked else \
                    r"up to 4 requests at a time: tested" if ran else r"one request at a time: more aren't tested"
                got, t = ready(os.path.join(folder, prog), files[name], mode, slots)
                ok = got == want and re.search(line, t) is not None
                bad += not ok
                print("%s  %-14s %s, %s, TIE_SLOTS=%s: %s at a time%s" % ("ok  " if ok else "FAIL", prog, name, mode[2:], slots, got, "" if ok else ", not %s with /%s/: %s" % (want, line, t)), flush=True)
        bad += small(os.path.join(folder, "tie-gpu86-58-small"), files["Qwen3-4B"])
        bad += whole(os.path.join(folder, "tie-gpu86-58-l4"), d)
    print("test_slots_auto: " + ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
