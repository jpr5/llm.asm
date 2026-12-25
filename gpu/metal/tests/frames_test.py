#!/usr/bin/env python3
"""frames_test.py --metal TIE_METAL MODEL.gguf [--mutate N] [--seed S] -- PROMPT
frames of tie-metal's worker (replay receipts, docs/RECEIPTS.md), and frames
that somebody broke.

  prompt   the ids of the request, in order and before anything else, at most
           2000 a frame, for prompts around that size and up to the context;
           none unless asked, none from a request that is refused
  text     TEXT and CHAT segments: the ids that a second request with these
           ids as TOKENS reports, and the same answer
  mutate   N GENERATE and SCORE frames changed at random: an answer, an ERROR
           or exit 5, never a signal, never an id past the vocabulary

TIE_METAL of scripts/metal/build.sh null needs no GPU. python3 alone; MODEL: a
Qwen file with a context of 8,192 tokens (scripts/metal/test_receipt.sh makes one)."""
import argparse
import os
import random
import struct
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "aarch64", "tests"))
import worker_test as W  # noqa: E402

CTX, MOST = 8192, 2000
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[:300]), flush=True)


class Engine:
    def __init__(self, a):
        self.p = subprocess.Popen([a.metal, "-m", a.model, "-c", str(CTX), "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        t, ready = self.read()
        assert t == W.T_READY, "no READY"
        self.vocab, self.ctx = struct.unpack_from("<II", ready, 4)

    def read(self):
        """The next frame: (type, payload), or (None, b"") at the end."""
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, version, t, reserved = struct.unpack("<IBBH", h)
        assert version == 1 and reserved == 0 and n <= 65536, "a frame that breaks the protocol: %r" % h
        return t, self.p.stdout.read(n)

    def ask(self, payload, t=W.T_GENERATE):
        """Every frame up to DONE or ERROR; None at the end of its output."""
        try:
            self.p.stdin.write(W.frame(t, payload))
            self.p.stdin.flush()
        except OSError:
            pass
        out = []
        while True:
            f = self.read()
            if f[0] is None:
                return None
            out.append(f)
            if f[0] in (W.T_DONE, W.T_ERROR):
                return out

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


def ids_of(frames):
    """The ids of the PROMPT frames, and the frames after them."""
    k = 0
    while frames[k][0] == W.T_PROMPT:
        k += 1
    return [i for _, p in frames[:k] for i in struct.unpack("<%dI" % (len(p) // 4), p)], frames[k:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("model")
    ap.add_argument("--mutate", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    e = Engine(a)
    check("a context of %d tokens" % CTX, e.ctx == CTX, e.ctx)

    for n in (1, 2, MOST - 1, MOST, MOST + 1, 2 * MOST, 2 * MOST + 1, CTX):
        ids = [rng.randrange(1000) for _ in range(n)]
        cut = rng.randrange(n + 1)                          # in two segments, wherever
        f = e.ask(W.generate_payload([W.seg_tokens(ids[:cut]), W.seg_tokens(ids[cut:])], max_tokens=1, prompt_ids=True))
        got, rest = ids_of(f)
        sizes = [len(p) // 4 for t, p in f if t == W.T_PROMPT]
        check("%d ids: as sent, in %d frame(s), first" % (n, len(sizes)), got == ids and max(sizes) <= MOST and len(sizes) == -(-n // MOST)
              and rest[-1][0] == W.T_DONE and struct.unpack_from("<I", rest[-1][1], 8)[0] == n, (sizes, f[-1]))
    seg = [W.seg_tokens([5, 6, 7])]
    f = e.ask(W.generate_payload(seg, max_tokens=0, prompt_ids=True))
    check("no token asked for: the ids, then DONE", [t for t, _ in f] == [W.T_PROMPT, W.T_DONE], f)
    f = e.ask(W.generate_payload(seg, max_tokens=3))
    check("not asked for: none", W.T_PROMPT not in [t for t, _ in f] and f[-1][0] == W.T_DONE, f)

    on = W.F_RESET | W.F_PROMPT
    for what, payload, code in (
            ("no RESET", W.generate_payload(seg, flags=W.F_PROMPT), W.E_FIELD),
            ("a flag that has no meaning", W.generate_payload(seg, flags=on | 128), W.E_FIELD),
            ("the highest flag", W.generate_payload(seg, flags=on | W.F_UNASSIGNED), W.E_FIELD),
            ("LOGPROBS beside it", W.generate_payload(seg, top_n=2, prompt_ids=True), W.E_FIELD),
            ("a response format beside it", W.generate_payload(seg, grammar=(1, b""), prompt_ids=True), W.E_FIELD),
            ("an id past the vocabulary", W.generate_payload([W.seg_tokens([5, e.vocab])], prompt_ids=True), W.E_TOKEN),
            ("a segment past the payload", W.generate_payload([struct.pack("<III", W.SEG_TOKENS, 9, 1)], prompt_ids=True), W.E_SEGMENT),
            ("bytes after the last segment", W.generate_payload(seg, prompt_ids=True) + b"\0\0\0\0", W.E_SEGMENT),
            ("an empty prompt", W.generate_payload([W.seg_tokens([])], prompt_ids=True), W.E_EMPTY),
            ("one id more than the context", W.generate_payload([W.seg_tokens([1] * (CTX + 1))], prompt_ids=True), W.E_PROMPT_LEN)):
        f = e.ask(payload)
        check("refused, no ids: " + what, len(f) == 1 and f[0][0] == W.T_ERROR and struct.unpack_from("<I", f[0][1])[0] == code, f)

    for what, segs in (("TEXT", [W.seg_text("Say h\u00e9llo \U0001f600\n twice.".encode()), W.seg_tokens([198])]),
                       ("CHAT", [W.seg_chat(b"Name three rivers.")]), ("2,500 digits", [W.seg_text(b"1234567890" * 250)])):
        for how in (dict(), dict(temp=0.8, top_p=0.9, seed=11)):
            ids, rest = ids_of(e.ask(W.generate_payload(segs, max_tokens=4, prompt_ids=True, **how)))
            ids2, rest2 = ids_of(e.ask(W.generate_payload([W.seg_tokens(ids)], max_tokens=4, prompt_ids=True, **how)))
            tokens = lambda r: [p for t, p in r if t == W.T_TOKEN]
            check("%s%s: %d ids, and the same answer from them" % (what, ", sampled" if how else "", len(ids)),
                  ids and ids == ids2 and tokens(rest) == tokens(rest2) and rest[-1][0] == W.T_DONE, (ids[:9], ids2[:9]))
    check("the end of input: exit 0", e.end() == 0, e.p.returncode)

    starts, ends = 1, {}
    if a.mutate:
        e = Engine(a)
    for _ in range(a.mutate):
        segs = [rng.choice((W.seg_tokens([rng.randrange(1000) for _ in range(rng.choice((1, 5, 2100)))]), W.seg_text(b"some words "), W.seg_chat(b"hi")))
                for _ in range(rng.randrange(1, 4))]
        t = W.T_GENERATE if rng.random() < 0.8 else W.T_SCORE
        b = bytearray(W.generate_payload(segs, max_tokens=rng.randrange(4), prompt_ids=True) if t == W.T_GENERATE else
                      W.score_payload(segs, [([], [[W.seg_tokens([5])], [W.seg_tokens([6, 7])]])]))
        for _ in range(rng.randrange(1, 4)):
            k = rng.randrange(min(len(b), 60) if rng.random() < 0.7 else len(b))
            b[k] = rng.choice((0, 1, 0x40, 0x7f, 0x80, 0xff, rng.randrange(256)))
        if rng.random() < 0.3:
            b = b[:rng.randrange(len(b) + 1)]
        f = e.ask(bytes(b), t)
        if f is None:
            rc = e.p.wait()
            ends[rc] = ends.get(rc, 0) + 1
            e, starts = Engine(a), starts + 1
        else:
            ids, _ = ids_of(f)
            if len(ids) > CTX or any(i >= e.vocab for i in ids):
                check("a changed frame: ids that can't be", False, bytes(b[:64]).hex())
    if a.mutate:
        check("%d changed frames: %d starts, exits %s" % (a.mutate, starts, ends or "none"), all(rc == W.EXIT_WORKER for rc in ends), ends)
        e.end()
    print("frames_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
