#!/usr/bin/env python3
"""forms_test.py ENGINE -- what an engine's READY says of the chat template of Qwen3 files with a form of their own, without a server.

Small files with random weights and their makers' templates: Qwen3-4B-Instruct-2507's (a kind, 24), Qwen3-30B-A3B's (0, Qwen3's own),
2507's 30B (2: no thoughts) and Qwen3-Coder-30B's (6: no thoughts, and calls of its own).  The front end writes its prompts by these
numbers (server/protocol.go).  And a file whose template no engine knows: refused, unless the front end says the form, --chat-form N.
And on the CPU engines every number, in the line of the file and as --chat-form: a form that the engine has, or refused with a line.
ENGINE is a command: tie-metal's build without a GPU, or a CPU engine.  Needs numpy."""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_gguf as G  # noqa: E402
import gen_moe_gguf as M  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402


def template(name):
    with open(os.path.join(HERE, name + "_chat_template.jinja"), "rb") as f:
        return f.read()


def said(engine, model, more=()):
    p = subprocess.run(engine + ["-m", model, "--worker", *more], stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    n = struct.unpack_from("<I", p.stdout)[0] if len(p.stdout) >= 8 else 0
    w = struct.unpack_from("<%dI" % (n // 4), p.stdout, 8) if len(p.stdout) >= 8 + n else ()
    # nine numbers; then a kind with six ids, or eight ids, the sampling limit and the class; an engine with slots has two or three more
    return "kind %d" % w[9] if 16 <= len(w) <= 18 else "class %d" % w[18] if 19 <= len(w) <= 22 else "neither: %r %s" % (w, p.stderr[-300:])


def every_number(engine, q35):
    """-> what is wrong: each number that two digits write, and some that they don't, for a file of a family whose forms are the kinds"""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "exact"))
    import models_test
    wrong, taken = [], 0
    for name in ("qwen35",) if q35 else ("llama-f32", "gemma4"):
        whole = models_test.CASES[name]["build"]()
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f, tempfile.NamedTemporaryFile(suffix=".gguf") as marked:
            f.write(whole)
            f.flush()
            key = b"tokenizer.chat_template" + struct.pack("<I", 8)
            at = whole.index(key) + len(key)
            size, = struct.unpack_from("<Q", whole, at)
            for n in [*range(1, 100), 256, 1 << 31, 1 << 32, (1 << 32) + 1, (1 << 64) - 1]:
                ways = [("--chat-form %d" % n, f.name, ("--chat-form", str(n)))]
                line = b"{#- TIE's form: %02d #}" % n
                if n < 100 and size >= len(line) + 6:       # over the template's own first bytes, closed by a comment: the file keeps its places
                    marked.seek(0)
                    marked.write(whole[:at + 8] + line + b"{#-" + b" " * (size - len(line) - 6) + b"-#}" + whole[at + 8 + size:])
                    marked.flush()
                    ways.append(("the file's line, form %d" % n, marked.name, ()))
                for what, path, more in ways:
                    p = subprocess.run(engine + ["-m", path, "-c", "64", "--worker", *more], stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
                    ready = len(p.stdout) >= 8
                    taken += ready
                    if p.returncode not in ((0,) if ready else (1, 2)) or not ready and not p.stderr.startswith(b"error: "):
                        wrong.append("%s, %s: status %d %s" % (name, what, p.returncode, p.stderr[-120:]))
    if not taken:
        wrong.append("no number is taken")
    print("%s every number of a form, %d of them taken%s" % ("FAIL" if wrong else "ok  ", taken, "".join("\n     " + w for w in wrong)), flush=True)
    return len(wrong)


def main():
    x86 = "a64" not in sys.argv[1] and "tie-metal" not in sys.argv[1]
    vocab, bad = G.vocabulary(np.random.default_rng(1), q35=False), 0
    moe = lambda name: M.build(np.random.default_rng(1), template(name), q3m=True, vocab=vocab, E=128, used=8)
    for what, make, want in (("Qwen3-4B-Instruct-2507", lambda: G.build(np.random.default_rng(1), template("qwen3n"))[0], "kind 24"),
                             ("Qwen3-30B-A3B", lambda: moe("qwen3"), "class 0"), ("Qwen3-30B-A3B-Instruct-2507", lambda: moe("qwen3n"), "class 2"),
                             ("Qwen3-Coder-30B-A3B", lambda: moe("qwen3coder"), "class 6")):
        if x86 and what.startswith("Qwen3-4B") == ("qwen35" in sys.argv[1]):
            continue                    # (the x86 build for Qwen3.5 has the mixtures alone, the other one the rest)
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(make())
            f.flush()
            got = said(sys.argv[1].split(), f.name)
        print("%s %-28s %s%s" % ("ok  " if got == want else "FAIL", what, got, "" if got == want else ", want " + want), flush=True)
        bad += got != want
    own = b"{#- another uploader's -#}"         # (in front of a template: its text is none that an engine has)
    q35 = lambda: G.build35(np.random.default_rng(1), own + template("qwen38"))
    for what, name, make, form in (("Qwen3", "qwen3", lambda: G.build(np.random.default_rng(1), own + template("qwen3"))[0], "32"), ("Qwen3.8", "qwen35", q35, "36")):
        if x86 and (name == "qwen3") == ("qwen35" in sys.argv[1]):
            continue                    # (each of the two x86 builds has its own)
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(make())
            f.flush()
            got = said(sys.argv[1].split(), f.name), said(sys.argv[1].split(), f.name, ("--chat-form", form))
        ok = got[0].startswith("neither") and "chat template" in got[0] and "error" not in got[1] and got[1] != got[0]
        print("%s %-28s %s" % ("ok  " if ok else "FAIL", what + ", --chat-form " + form, got[1][:60] if ok else got), flush=True)
        bad += not ok
    # Qwen4's network with Qwen3.8's template, as Qwen3.8-Flash-Next's files have it: the template says how a prompt is written, not the network
    if not x86 or "qwen35" in sys.argv[1]:
        vocab35 = G.vocabulary(np.random.default_rng(1), q35=True)
        for tpl, more, want in (("qwen4", (), "kind 18"), ("qwen38", (), "class 4"), ("qwen38", ("--chat-form", "36"), "class 4"), ("qwen4", ("--chat-form", "18"), "kind 18")):
            with tempfile.NamedTemporaryFile(suffix=".gguf") as f, tempfile.NamedTemporaryFile(suffix=".ple") as t:
                blob, rows, width = Q.build(np.random.default_rng(1), template(tpl), vocab35, listed=tpl == "qwen4")
                f.write(blob)
                f.flush()
                t.write(Q.build_ple(np.random.default_rng(2), rows, width, Q.T_IQ4_NL))
                t.flush()
                got = said(sys.argv[1].split(), f.name, ("--ple", t.name) + more)
            print("%s %-28s %s%s" % ("ok  " if got == want else "FAIL", "Qwen4 with %s's template%s" % (tpl, " asked for" * bool(more)), got, "" if got == want else ", want " + want), flush=True)
            bad += got != want
    if "tie-metal" not in sys.argv[1]:
        q35 = "qwen35" in sys.argv[1]
        for both in (False, True) if not x86 else (q35,):   # (the ARM64 engine is one build for all)
            bad += every_number(sys.argv[1].split(), both)
    print("forms_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
