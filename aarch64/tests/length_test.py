#!/usr/bin/env python3
"""Prompts of exactly the context and of more than it, on every way into the engine.

The engine itself holds a prompt's length against its context: what fits runs, one token more is an
ERROR frame (or, from the command line, a line and exit status 3), and the next request is answered as
if nothing had been.  For GENERATE, SCORE, POINT and SPEC, with one slot and with four, at a small
context and at the model's own; for SPEC also a step after the context has filled; for --batch (ARM64)
the prompt and the tokens after it.  A prompt on the command line (-p) is cut, with a line that says so.

  length_test.py --bin build/a64/dual/asm-llm --models DIR [--batch] [--run "qemu-aarch64 -cpu max"]
  length_test.py --bin build/asm-llm --models DIR
"""
import argparse, os, shlex, struct, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worker_test import (frame, generate_payload, score_payload, point_payload, seg_tokens, seg_text, seg_chat,
                         T_SCORE, T_POINT, T_TOKEN, T_DONE, T_ERROR, T_SCORED, T_HIDDEN, S_CTX, E_FIELD, E_PROMPT_LEN)
from slots_test import SlotWorker

T_SPEC, T_SPECD = 5, 0x88
SF_RESET, SF_PROMPT, SF_DRAFT = 1, 4, 8
MODELS = [("synth-s1-v2.asmbin", 512), ("synth-q1-q4k.asmbin", 512)]
FAILS = []


def check(ok, what):
    print("  %s %s" % ("ok  " if ok else "FAIL", what), flush=True)
    if not ok:
        FAILS.append(what)


def ids(n, first=300):
    return [first + i % 97 for i in range(n)]


def answer(w, data):
    """the answer to one frame: (its last frame's type, stop or error code, everything before it)"""
    w.send(data)
    raw = b""
    while True:
        f = w.read()
        if f is None:
            return "gone", None, raw
        t, _, p = f
        if t in (T_TOKEN, T_SCORED, T_HIDDEN):
            raw += p
        elif t in (T_DONE, T_ERROR, T_SPECD):
            return {T_DONE: "done", T_ERROR: "error", T_SPECD: "done"}[t], struct.unpack_from("<I", p)[0], raw
        else:
            raise AssertionError("frame %#x" % t)


def spec(flags, prompt, max_tokens=4, keep=0):
    seg = seg_tokens(prompt)
    return frame(T_SPEC, struct.pack("<IIIfQII", flags, max_tokens, keep, 0.0, 0, 1, 0) + seg)


def frames(cfg, model, ctx, slots):
    tag = "%s, context %d, %s" % (model, ctx, "%d slots" % slots if slots else "one slot")
    w = SlotWorker(cfg, model, slots=slots, extra=["-c", str(ctx)])
    if slots and w.slots != slots:
        w.stop()
        print("  -    %s: this engine has %d" % (tag, w.slots))
        return
    s = slots - 1 if slots else 0
    gen = lambda n, m=2: frame(1, generate_payload([seg_tokens(ids(n))], max_tokens=m), reserved=s)
    T = seg_tokens
    first = answer(w, gen(9, 6))
    check(first[0] == "done" and len(first[2]) > 0, tag + ": a short prompt")
    fits = [("GENERATE", gen(ctx)),
            ("SCORE", frame(T_SCORE, score_payload([T(ids(ctx - 8))], [([T(ids(5))], [[T([3, 4, 5, 6])]])]), reserved=s)),
            ("POINT", frame(T_POINT, point_payload([T(ids(ctx - 5))], [[[T(ids(5))]]]), reserved=s))]
    long = [("GENERATE, one token more", gen(ctx + 1)),
            ("GENERATE, twice the context", gen(2 * ctx)),
            ("GENERATE, two segments", frame(1, generate_payload([T(ids(ctx - 3)), T(ids(4))], max_tokens=2), reserved=s)),
            ("GENERATE, text", frame(1, generate_payload([seg_text(b"q z " * ctx)], max_tokens=2), reserved=s)),
            ("GENERATE, chat text", frame(1, generate_payload([seg_chat(b"q z " * ctx)], max_tokens=2), reserved=s)),
            ("GENERATE, 8193 tokens", gen(8193)),
            ("SCORE, one token more in a candidate", frame(T_SCORE, score_payload([T(ids(ctx - 8))], [([T(ids(5))], [[T([3, 4, 5, 6, 7])]])]), reserved=s)),
            ("SCORE, one token more in a group", frame(T_SCORE, score_payload([T(ids(ctx - 8))], [([T(ids(9))], [[T([3])]])]), reserved=s)),
            ("SCORE, one token more in the second group", frame(T_SCORE, score_payload([T(ids(ctx - 8))], [([T(ids(2))], [[T([3])]]), ([T(ids(9))], [[T([3])]])]), reserved=s)),
            ("POINT, one token more", frame(T_POINT, point_payload([T(ids(ctx - 5))], [[[T(ids(6))]]]), reserved=s)),
            ("POINT, one token more in the second group", frame(T_POINT, point_payload([T(ids(ctx - 5))], [[[T(ids(2))]], [[T(ids(3))], [T(ids(3))]]]), reserved=s)),
            ("POINT, a prefix of the whole context", frame(T_POINT, point_payload([T(ids(ctx))], [[[T([3])]]]), reserved=s))]
    if not slots:
        fits.append(("SPEC", spec(SF_RESET | SF_PROMPT, ids(ctx))))
        fits.append(("SPEC, draft", spec(SF_RESET | SF_PROMPT | SF_DRAFT, ids(ctx))))
        long.append(("SPEC, one token more", spec(SF_RESET | SF_PROMPT, ids(ctx + 1))))
        long.append(("SPEC, draft, one token more", spec(SF_RESET | SF_PROMPT | SF_DRAFT, ids(ctx + 1))))
    for name, f in fits:
        a = answer(w, f)
        check(a[0] == "done", "%s: %s fills it: %s %s" % (tag, name, a[0], a[1]))
    for name, f in long:
        a = answer(w, f)
        check(a == ("error", E_PROMPT_LEN, b""), "%s: %s is refused: %s %s" % (tag, name, a[0], a[1]))
    a = answer(w, gen(ctx - 3, 50))
    check(a[:2] == ("done", S_CTX), "%s: an answer ends with the context: %s %s" % (tag, a[0], a[1]))
    if not slots:
        # a target sequence, then a request that fills the context, then the next step of the sequence
        check(answer(w, spec(SF_RESET | SF_PROMPT, ids(9), max_tokens=60))[0] == "done", tag + ": SPEC, a short prompt")
        check(answer(w, gen(ctx - 3, 50))[:2] == ("done", S_CTX), tag + ": the context is full")
        a = answer(w, spec(0, ids(15), max_tokens=60))
        check(a == ("error", E_FIELD, b""), "%s: SPEC, a step from there is refused: %s %s" % (tag, a[0], a[1]))
        # the sequence's own prompt fills the context: its next step would read a token behind it
        check(answer(w, spec(SF_RESET | SF_PROMPT, ids(ctx)))[0] == "done", tag + ": SPEC, a prompt as long as the context")
        a = answer(w, spec(0, ids(4)))
        check(a == ("error", E_FIELD, b""), "%s: SPEC, a step behind the context's end is refused: %s %s" % (tag, a[0], a[1]))
        # a draft that is fed up to the context, and past it
        check(answer(w, spec(SF_RESET | SF_PROMPT | SF_DRAFT, ids(ctx - 9), max_tokens=1))[0] == "done", tag + ": SPEC, draft, a prompt")
        a = answer(w, spec(SF_DRAFT, ids(10), max_tokens=1, keep=ctx - 9))
        check(a == ("error", E_PROMPT_LEN, b""), "%s: SPEC, draft, tokens past the context are refused: %s %s" % (tag, a[0], a[1]))
    check(answer(w, gen(9, 6)) == first, tag + ": then the first answer again")
    check(w.stop() == 0, tag + ": a clean end")


def batch(cfg, model):
    def run(*a):
        p = subprocess.run(cfg.run + [cfg.bin, "-m", os.path.join(cfg.models, model), "--temp", "0", "-t", "3"] + shlex.split(cfg.engine_args) + list(a),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=cfg.timeout)
        err = p.stderr.decode("utf-8", "replace")
        return p.returncode, [l for l in err.split("\n") if l.startswith("GEN_TOKENS")], err
    text = "Hello there, how are you today my friend"
    rc, _, err = run("-p", text, "-n", "1", "--print-tokens")
    n = len([l for l in err.split("\n") if l.startswith("PROMPT_TOKENS:")][0].split(","))
    rc, want, err = run("-p", text, "-n", "6", "--batch", "3")
    if "--batch needs" in err:
        print("  -    %s: no --batch with this engine and model" % model)
        return
    check(rc == 0 and len(want) == 3, "%s: --batch 3" % model)
    got = run("-p", text, "-n", "6", "--batch", "3", "-c", str(n + 5))
    check(got[:2] == (0, want), "%s: --batch 3 with a context for just that (%d)" % (model, n + 5))
    for what, args in (("one token less of context", ["-p", text, "-n", "6", "-c", str(n + 4)]),
                       ("a context that ends with the prompt", ["-p", text, "-n", "6", "-c", str(n)]),
                       ("a prompt longer than the context", ["-p", text, "-n", "1", "-c", str(n - 1)]),
                       ("a prompt of many contexts", ["-p", "q z " * 1500, "-n", "6"])):
        rc, gen, err = run(*args, "--batch", "3")
        check(rc == 3 and not gen and "prompt too long" in err, "%s: --batch 3, %s: refused (status %d)" % (model, what, rc))


def cut(cfg, model):
    """the command line cuts a prompt to the context, and says how much of it is gone"""
    def run(ctx, *a):
        p = subprocess.run(cfg.run + [cfg.bin, "-m", os.path.join(cfg.models, model), "--temp", "0", "-t", "2", "-n", "4", "-c", str(ctx), "--print-tokens"] + shlex.split(cfg.engine_args) + list(a),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=cfg.timeout)
        err = p.stderr.decode("utf-8", "replace").split("\n")
        return p.returncode, p.stdout, [l for l in err if l.startswith("PROMPT_TOKENS:")][0][14:].split(","), [l for l in err if "left out" in l]
    text = "Hello there, how are you today my friend"
    rc, _, toks, said = run(256, "-p", text)
    n = len(toks)
    check(rc == 0 and not said, "%s: -p of %d tokens: nothing left out" % (model, n))
    check(run(n, "-p", text)[2:] == (toks, []), "%s: -p in a context of %d: nothing left out" % (model, n))
    rc, out, got, said = run(n - 3, "-p", text)
    want = "[asm-llm] prompt too long: its last 3 tokens are left out, the context holds %d" % (n - 3)
    check(rc == 0 and got == toks[:-3] and said == [want], "%s: -p in a context of %d: %s" % (model, n - 3, said))
    check(out == run(n - 3, "--tokens", ",".join(toks[:-3]))[1], "%s: ... and the answer of the rest" % model)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--batch", action="store_true", help="the engine has --batch (ARM64)")
    ap.add_argument("--timeout", type=float, default=600.0)
    cfg = ap.parse_args()
    cfg.run, cfg.bin, cfg.models, cfg.kernel = shlex.split(cfg.run), os.path.abspath(cfg.bin), os.path.abspath(cfg.models), ""
    for model, own in MODELS:
        cut(cfg, model)
        if cfg.batch:
            batch(cfg, model)
        for ctx in (64, own):
            for slots in (None, 4):
                try:
                    frames(cfg, model, ctx, slots)
                except (AssertionError, BrokenPipeError, TimeoutError) as e:
                    check(False, "%s, context %d, slots %s: %r" % (model, ctx, slots, e))
    print("length_test: %s" % ("%d FAILED" % len(FAILS) if FAILS else "all passed"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
