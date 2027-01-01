#!/usr/bin/env python3
"""state_test.py --gpu TIE_GPU86 [--volta TIE_GPU70] [--blackwell TIE_GPU120] | --card TIE_GPU MODEL.gguf ...

The state block (a chunk's length, its first position, a step's token) and a prompt's ids from request to request, without
a GPU: the container's engine linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/test_state.sh requests).

  where     on sm86, the V100 and Blackwell the block is card memory that the CPU writes
  requests  what every launch of a request is given (its kernel, its grid, the block and the chunk's ids at that submit)
            is what a new engine gives it: after a request that was cancelled between two of its prompt's chunks or
            between two tokens, after a longer one, after several; fast and exact mode, and with drafts by Qwen4's
            own layer and by Qwen3.5's, this one on Blackwell too.  (The engine takes one request at a time; the server has the others wait.)
  owners    a prompt's start is kept for its owner (OWNER, gpu/bm/runtime/ops/prefix.inc): the same owner's next request
            leaves out what it began with too, and its DONE says how much.  Another one's, or nobody's, gets what a new
            engine gives it, launch by launch, and so does the owner's own after anybody else's: neither what runs nor
            what is said shows that something was there
  --card    on a GPU, the container's engine as it is and real files: the last request's tokens,
            sampled with a seed, are a new engine's (a file with MODEL.gguf.ple: with drafts too)
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "scripts", "gpu")]
from longer import longer  # noqa: E402
from worker_test import (T_CANCEL, T_DONE, T_ERROR, T_GENERATE, T_READY, T_SCORE, T_TOKEN, frame, generate_payload, score_payload,  # noqa: E402
                         seg_tokens)

BLOCK, IDS = 16384, 0x1000              # alloc_forms (gpu/bm/runtime/ops/prog.asm): the block, the ids
with open(os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "draft.inc")) as _f:
    LANE = int(re.search(r"^%define DR_STATE1\s+(\w+)", _f.read(), re.M).group(1), 0)     # the first drafted token's part of the block
with open(os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "ops.inc")) as _f:
    _s = _f.read()
LOOKS = int(re.search(r"^%define ST_LOOKS\s+(\d+)", _s, re.M)[1])


class Engine:
    def __init__(self, prog, model, cwd, mode, ctx, env):
        self.trace = os.path.join(cwd, "trace.bin")
        ple = ["--ple", model + ".ple"] if os.path.exists(model + ".ple") else []
        self.err = open(os.path.join(cwd, "err"), "w+b")
        self.p = subprocess.Popen([prog, "-m", model, *ple, "-c", str(ctx), "-t", "1", mode, "--slots", "4", "--worker"], cwd=cwd, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        t, self.ready = self.read()
        if t != T_READY:
            self.err.seek(0)
            sys.exit("the engine did not start: %s" % self.err.read()[-600:].decode(errors="replace"))

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            self.err.seek(0)
            sys.exit("the engine ended: %s" % self.err.read()[-600:].decode(errors="replace"))
        n, _, t, _ = struct.unpack("<IBBH", h)
        return t, self.p.stdout.read(n)

    def send(self, *frames):
        self.p.stdin.write(b"".join(frames))
        self.p.stdin.flush()

    def done(self):
        """to the end of a request: its tokens, why it stopped; self.said: the answer's frames"""
        n, self.said, self.kept = 0, [], None
        while True:
            t, p = self.read()
            if t == T_TOKEN:
                self.said.append(p)
                n += 1
            elif t == T_DONE:
                self.kept = struct.unpack_from("<I", p, 40)[0] if len(p) == 44 else None        # (an owner's alone)
                return n, struct.unpack_from("<I", p)[0]
            elif t == T_ERROR:
                return n, p[8:].decode(errors="replace")
            elif t is None:
                return n, "the engine is gone"

    def at(self):
        return os.path.getsize(self.trace)

    def close(self):
        self.p.stdin.close()
        self.p.wait(60)
        self.err.close()
        if not os.path.exists(self.trace):
            return b""
        with open(self.trace, "rb") as f:
            return f.read()


def ask(ids, n, temp=0.0, owner=None):
    p = generate_payload([seg_tokens(ids)], max_tokens=n, temp=temp, seed=1)
    if owner:
        p = struct.pack("<I", struct.unpack_from("<I", p)[0] | 128) + p[4:] + owner
    return frame(T_GENERATE, p)


def block_of(b):
    """the state block's allocation: its address and flags"""
    p = 0
    while p < len(b):
        t = b[p:p + 1]
        if t == b"L":
            p += 16 + 1024
            continue
        x, y, z = struct.unpack_from("<QQQ", b, p + 8)
        p += 32
        if t == b"A" and y == BLOCK and z & 2:
            return x, z
        p += (y + 7) & ~7 if t in b"DH" else 4 * x if t == b"S" else 0
    sys.exit("no state block in the trace")


def given(b, start, end, block):
    """per submit from START to END: the block's fields, the ids of a chunk, each launch's kernel and grid, and whether one has an address
    in the part of the block behind the first row's (1, LANE), or of the word that a look at a prompt's rows answers in (2, LOOKS)"""
    out, p = [], start
    while p < end:
        t = b[p:p + 1]
        if t == b"L":
            q = struct.unpack_from("<64I", b, p + 16)
            out[-1][1].append((q[48], q[49] & 0x1ffff, q[12], q[13] & 0xffff, q[14] & 0xffff))
            c = struct.unpack_from("<96Q", b, p + 16 + 256)     # (an address in the part of the block that later rows of a pass have)
            out[-1][2] |= any(block + LANE <= x < block + IDS for x in c) | 2 * (block + LOOKS in c)
            p += 16 + 1024
            continue
        x, y, _ = struct.unpack_from("<QQQ", b, p + 8)
        p += 32
        if t == b"S":
            out.append([b"", [], 0])
            p += 4 * x
        elif t in b"DH":
            if t == b"H" and x == block:
                out[-1][0] = b[p:p + y]
            p += (y + 7) & ~7
    return out


def differ(new, got):
    """where what a request's launches were given is not what a new engine gave them"""
    if not new:
        return "no launch"
    if len(new) != len(got):
        return "%d submits, not %d" % (len(got), len(new))
    for i, ((s0, l0, r0), (s1, l1, r1)) in enumerate(zip(new, got)):
        if l0 != l1:
            return "submit %d: other launches" % i
        # (what stands behind its ids, and in the block's part for later rows of a pass until a submit has one, is what it hasn't written: an
        # earlier request's, or what a new engine tried itself with; no launch of the submit has an address there)
        n = len(s0[IDS:].rstrip(b"\0")) + 3 & ~3            # (whole ids: the last one's upper bytes are often zeros)
        # (and that word, where no launch looks: the last look's, 1, or -2 for one that was recorded and not run; no other number)
        if not (r0 | r1) & 2 and {struct.unpack_from("<i", x, LOOKS)[0] for x in (s0, s1)} <= {0, 1, -2}:
            s0, s1 = (x[:LOOKS] + bytes(4) + x[LOOKS + 4:] for x in (s0, s1))
        if s0[:LANE] != s1[:LANE] or s0[IDS:IDS + n] != s1[IDS:IDS + n] or r0 != r1 or r0 & 1 and s0[LANE:IDS] != s1[LANE:IDS]:
            return "submit %d: another state block" % i
    return ""


def before_last(e, before):
    """BEFORE's requests: ("prompt" | "token" | "whole", ids, tokens[, owner]); what became of each"""
    notes = []
    for kind, ids, n, *owner in before:
        if kind == "score":
            e.send(frame(T_SCORE, score_payload([seg_tokens(ids)], [([], [[seg_tokens([5])]])])))
        elif kind == "prompt":                    # ended while it is read
            e.send(ask(ids, n, 0.0, *owner), frame(T_CANCEL))
        else:
            e.send(ask(ids, n, 0.0, *owner))
            if kind == "token":                 # .. after its first token
                while (t := e.read()[0]) != T_TOKEN:
                    if t in (T_DONE, T_ERROR):
                        sys.exit("a request ended without a token: frame %d" % t)
                e.send(frame(T_CANCEL))
        notes.append((kind, e.done()))
    return notes


def ways(long_):
    return (("after a request ended in its prompt", [("prompt", long_, 8)]), ("after one ended behind its first token", [("token", long_[:30], 24)]),
            ("after a longer one", [("whole", long_[:20], 9)]), ("after all three", [("token", long_[:9], 24), ("prompt", long_, 8), ("whole", long_[:20], 5)]))


def not_ended(notes):
    return any(k == "prompt" and d[0] > 1 or k == "token" and d[0] >= 24 for k, d in notes)


def on_card(prog, models):
    """--card"""
    bad = 0
    base = dict({k: v for k, v in os.environ.items() if k not in ("TIE_EXACT", "TIE_FAST")}, TIE_DRAFT="0")
    with tempfile.TemporaryDirectory() as td:
        for m in models:
            small = os.path.getsize(m) < 1 << 30            # (a made-up file with a short context)
            for draft in ((False, True) if os.path.exists(m + ".ple") else (False,)):
                for mode in ("--fast", "--exact"):
                    long_ = (list(range(300, 900)) * 3)[:40 if small else 1300]
                    ctx, env = 64 if small else 2048, dict(base, TIE_DRAFT="1") if draft else base
                    said = []
                    for what, before in (("a new engine", []), ("a new engine", [])) + ways(long_):
                        e = Engine(prog, m, td, mode, ctx, env)
                        notes = before_last(e, before)
                        e.send(ask([307, 509, 1011, 1213, 815], 12 if small else 100, 1.0))
                        end = e.done()
                        said.append(b"".join(e.said) + repr(end).encode())
                        e.close()
                        ok = said[-1] == said[0] and end[0] > 0 and not not_ended(notes)
                        bad += not ok
                        print("%s  %s%s, %s: the last request %s, %s" % ("ok  " if ok else "FAIL", os.path.basename(m), " with drafts" if draft else "", mode[2:], what, end), flush=True)
    print("state_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=os.path.abspath)
    ap.add_argument("--card", type=os.path.abspath)
    ap.add_argument("models", nargs="*", type=os.path.abspath)
    ap.add_argument("--volta", type=os.path.abspath)
    ap.add_argument("--blackwell", type=os.path.abspath)
    a = ap.parse_args()
    if a.card:
        return on_card(a.card, a.models)
    import numpy as np
    import gen_fam_gguf
    import test_draft
    bad = 0
    base = dict({k: v for k, v in os.environ.items() if k not in ("TIE_EXACT", "TIE_FAST")}, TIE_DRAFT="0")

    def check(what, why):
        nonlocal bad
        bad += bool(why)
        print("%s  %s%s" % ("FAIL" if why else "ok  ", what, "  " + why if why else ""), flush=True)

    kept = []
    with tempfile.TemporaryDirectory() as td:
        ll, q4 = os.path.join(td, "llama.gguf"), os.path.join(td, "q4.gguf")
        with open(ll, "wb") as f:
            f.write(gen_fam_gguf.build(np.random.default_rng(7), arch="llama", heads=4, kv_heads=1))
        longer(ll, 2048)
        test_draft.save(q4)
        q35 = os.path.join(td, "q35.gguf")
        test_draft.save(q35, ("q35", "fast"))

        def run(prog, model, mode, ctx, env, before, last):
            """BEFORE's requests, then LAST; what LAST's launches were given, and the block"""
            e = Engine(prog, model, td, mode, ctx, env)
            notes = before_last(e, before)
            at = e.at()
            e.send(ask(*last))
            end = e.done()
            kept.append(e.kept)
            b = e.close()
            va, flags = block_of(b)
            return given(b, at, len(b), va), flags, end, notes

        def owners():
            """a Llama's requests of 1,300 tokens, with owners"""
            one, long_ = bytes(31) + b"a", (list(range(3, 200)) * 8)[:1300]
            other, first = bytes(31) + b"b", b"a" + bytes(31)
            chat = long_[:1200] + [9, 8, 7]
            most = 1152                                                                         # (1,200 are the same: whole steps of 128)
            for mode in ("--fast", "--exact"):
                def last(what, before, owner, want, ids=chat):
                    got = run(a.gpu, ll, mode, 2048, base, before, (ids, 3, 0.0, owner))
                    new = run(a.gpu, ll, mode, 2048, base, [], (ids, 3))
                    same = differ(new[0], got[0])
                    why = "" if kept[-2] == want or callable(want) and want(kept[-2]) else "%s kept" % kept[-2]
                    why = why or (same if not kept[-2] else "" if same and len(got[0]) <= len(new[0]) else "as many launches as from the start")
                    check("an owner, %s: %s: %s kept%s" % (mode[2:], what, kept[-2], ", as a new engine" if not kept[-2] else ""), why)
                was = [("whole", long_, 3, one)]
                last("the first request", [], one, 0)
                last("the same owner's next", was, one, most)
                last("nobody's after it", was, None, None)
                last("another one's, by the last byte", was, other, 0)
                last("another one's, by the first byte", was, first, 0)
                last("the owner's after nobody's", [("whole", long_, 3)], one, 0)
                last("nobody's after nobody's", [("whole", long_, 3)], None, None)
                last("the owner's, another one's between", was + [("whole", long_[:20], 3, other)], one, 0)
                last("the owner's, nobody's between", was + [("whole", long_[:20], 3)], one, 0)
                last("the owner's, a SCORE between", was + [("score", long_[:20], 0)], one, 0)
                last("another first token", was, one, 0, [4] + chat[1:])
                last("ended in its prompt", [("prompt", long_, 3, one)], one, lambda n: n in (0, 512, 1024, most))      # (what was read by then)
                last("ended behind its first token", [("token", long_, 24, one)], one, most)
            e = Engine(a.gpu, ll, td, "--fast", 2048, base)
            check("READY: one slot, and that it keeps prompts", "" if struct.unpack("<II", e.ready[-8:]) == (1, 2) else e.ready.hex())
            for n in (0, 31):
                p = struct.pack("<IIffQII", 1 | 4 | 128, 3, 0.0, 1.0, 1, 0, 0) + bytes(n)
                e.send(frame(T_GENERATE, p))
                end = e.done()
                check("a frame with %d bytes of its owner is refused" % n, "" if isinstance(end[1], str) and end[1] != "the engine is gone" else str(end))
            e.close()

        owners()
        for card, prog, want in (("sm86", a.gpu, 16), ("a V100", a.volta, 16), ("a Blackwell card", a.blackwell, 16)):
            if prog:
                _, flags, _, _ = run(prog, ll, "--fast", 64, base, [], (list(range(5, 12)), 2))
                check("%s: the block is %s memory" % (card, "the card's" if want == 16 else "the computer's"), "" if flags & 17 == want else "flags %d" % flags)
        both, on = ("--fast", "--exact"), dict(base, TIE_DRAFT="1")
        t35 = q35, 64, dict(on, TIE_FAST="t"), ("--fast",)                               # (no card has run a file of that shape)
        for name, prog, model, ctx, env, modes in (("a Llama", a.gpu, ll, 2048, base, both), ("Qwen4", a.gpu, q4, 64, base, both), ("Qwen4 with drafts", a.gpu, q4, 64, on, both),
                                                   ("Qwen3.5 with drafts", a.gpu, *t35), ("Qwen3.5 with drafts on a Blackwell card", a.blackwell, *t35)):
            if not prog:
                continue
            long_, n = (list(range(3, 200)) * 8)[:1300 if ctx > 64 else 40], 6
            last = ([7, 9, 11, 13, 15], n)
            for mode in modes:
                new = run(prog, model, mode, ctx, env, [], last)
                for what, before in ways(long_):
                    got = run(prog, model, mode, ctx, env, before, last)
                    why = differ(new[0], got[0]) or ("ends %s, not %s" % (got[2], new[2]) if got[2] != new[2] else "")
                    if not why and not_ended(got[3]):
                        why = "the request before was not ended: %s" % (got[3],)
                    check("%s, %s: %s, as a new engine (%d submits)" % (name, mode[2:], what, len(new[0])), why)
    print("state_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
