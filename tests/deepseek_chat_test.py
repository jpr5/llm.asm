#!/usr/bin/env python3
"""deepseek_chat_test.py --bin CMD -- DeepSeek V4.1's chat format in an engine's own command line and its READY frame.

A small generated file with the special tokens of the format and a template that has their texts. The ids of
`-p TEXT` (thinking on: the template's default; --think; --no-think) are those of the format's pieces: the text
between two special tokens is encoded on its own (--raw). READY names template 26 and its six ids. A vocabulary
where </think> isn't the id after <think> is refused, because READY leaves it out. Calls of a function, as the program for
this model's tools has them (scripts/jgram_ref.py form_dsml), are in the format and fit the schema. The server's prompts:
server/archtmpl_test.go; the no-OS images': server/chat_asm_test.go."""
import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../aarch64/tests"))
import gen_deepseek_gguf as D  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402
import gptoss_test as O  # noqa: E402
import worker_test as W  # noqa: E402
from slots_test import SlotWorker  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scripts"))
import jgram_ref as R  # noqa: E402

S = D.CHAT
EFFORT = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
TEMPLATE = D.CHAT_TEMPLATE
ID = {k: O.SPECIAL_AT + i for i, k in enumerate(S)}


def model(d, name, specials):
    path = os.path.join(d, name)
    vocab = O.vocabulary(np.random.default_rng(3), specials=specials, words=(b"user", b" the", b"Reasoning"))
    blob, rows, width = D.build(np.random.default_rng(5), vocab=vocab, template=TEMPLATE, ratios=(0, 1), kv_from=(1,), index_from=(1,), cand_from=-1, engram=(0,))
    for p, b in ((path, blob), (path + ".ple", Q.build_ple(np.random.default_rng(6), rows, width, D.T_Q8_0))):
        with open(p, "wb") as f:
            f.write(b)
    return ["-m", path, "--ple", path + ".ple", "-c", "512", "-t", "1"]


def calls(cmd, m, schema):
    """a function must be called, in 40 random answers -> what is wrong with them, and how many ended"""
    class Cfg:
        run, bin, engine_args, models, kernel, timeout = cmd[:-1], cmd[-1], " ".join(m[2:]), None, "", 120
    tag, bad, ended = S["dsml"].decode(), [], 0
    prog = R.form_dsml([(b"f", json.dumps(schema).encode(), 1), (b"g", b'{"type":"object","properties":{}}', 1)], "required", True, False)
    one = '<T invoke name="(f|g)">\\n((?:<T parameter name="[a-z]+" string="(?:true|false)">[^\uff5c]*</T parameter>\\n)+|\\n)</T invoke>'.replace("T", tag)
    w = SlotWorker(Cfg, m[1])
    for seed in range(40):
        w.send(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens([ID["bos"], ID["user"], 65, ID["asst"], ID["ethink"]])], max_tokens=250, temp=1.0, seed=seed, grammar=(3, prog))))
        text, told = b"", []
        while True:
            t, _, p = w.read()
            if t == W.T_TOKEN:
                text += p[8:]
            while t == 0x8A and p:                  # CALL
                op, n = struct.unpack_from("<2I", p)
                p = p[8:]
                if op == R.E_CALL:
                    told.append(["fg"[n], b""])
                elif op == R.E_ARGS:
                    told[-1][1] += p[:n]
                    p = p[n:]
            if t in (W.T_DONE, W.T_ERROR):
                break
        text = text.decode("utf-8", "replace")
        if t == W.T_ERROR:
            return ["a call: %r" % p], 0
        if not text.endswith("\n</" + tag + " calls>"):
            continue                    # (max_tokens)
        ended += 1
        if not re.fullmatch("\n\n<%s calls>\n%s(?:\n%s)*\n</%s calls>" % (tag, one, one, tag), text):
            bad.append("the form of %r" % text)
            continue
        said = [[name, {k: x if t == "true" else json.loads(x) for k, t, x in re.findall('name="([a-z]+)" string="(true|false)">([^\uff5c]*)</', args)}] for name, args in re.findall(one, text)]
        if said != [[n, json.loads(a)] for n, a in told]:
            bad.append("%r is told as %r" % (text, told))
        for name, v in said:
            if name == "f" and (type(v.get("n")) is not int or v.get("unit", "C") not in ("C", "F") or set(v) - {"n", "unit"}) or name == "g" and v:
                bad.append("the arguments of %r" % text)
    w.stop()
    return bad, ended


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    cmd, bad = shlex.split(ap.parse_args().bin), []

    def ids(args):
        r = subprocess.run(cmd + args + ["-n", "1", "--print-tokens"], stdin=subprocess.DEVNULL, capture_output=True)
        line = [x for x in r.stderr.split(b"\n") if x.startswith(b"PROMPT_TOKENS:")]
        return [int(x) for x in line[0].split(b":", 1)[1].replace(b",", b" ").split()] if line else r.stderr.decode(errors="replace").strip()[-300:]

    with tempfile.TemporaryDirectory() as d:
        m = model(d, "m.gguf", tuple(S.values()))
        for text in ("Hello there.", " two\n\nlines ", "<｜User｜>x</think>"):
            raw = {t: ids(m + ["--raw", "-p", t]) for t in (text, EFFORT)}
            if any(isinstance(x, str) for x in raw.values()):
                bad.append("--raw: %r" % raw)
                continue
            turn = [ID["user"], *raw[text], ID["asst"]]
            on = [ID["bos"], ID["system"], *raw[EFFORT], *turn, ID["think"]]
            for flags, want in (([], on), (["--think"], on), (["--no-think"], [ID["bos"], *turn, ID["ethink"]])):
                got = ids(m + ["-p", text] + flags)
                if got != want:
                    bad.append("%r %s: %r, not %r" % (text, flags, got, want))
        p = subprocess.run(cmd + m + ["--worker"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        ready = struct.unpack_from("<7I", p, 8 + 36) if len(p) >= 72 else p
        if ready != (26, *(ID[k] for k in ("bos", "user", "asst", "think", "eos", "system"))):
            bad.append("READY: %r" % (ready,))
        wrong, ended = calls(cmd, m, {"type": "object", "properties": {"n": {"type": "integer"}, "unit": {"enum": ["C", "F"]}}, "required": ["n"]})
        bad += wrong + ([] if ended > 5 else ["only %d answers ended" % ended])
        other = dict(S, ethink=S["think"], think=S["ethink"])
        got = ids(model(d, "o.gguf", tuple(other.values())) + ["-p", "a"])
        if not isinstance(got, str) or "error: " not in got:
            bad.append("</think> before <think> is not refused: %r" % (got,))
    for b in bad:
        print("FAIL  " + b)
    print("DeepSeek V4.1's chat format: %s" % ("%d wrong" % len(bad) if bad else "right"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
