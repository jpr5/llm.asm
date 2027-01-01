#!/usr/bin/env python3
"""frames_test.py --metal TIE_METAL MODEL.gguf [--mutate N] [--seed S] -- PROMPT
frames of tie-metal's worker (replay receipts, docs/RECEIPTS.md), and frames
that somebody broke.

  prompt   the ids of the request, in order and before anything else, at most
           2000 a frame, for prompts around that size and up to the context;
           none unless asked, none from a request that is refused
  text     TEXT and CHAT segments: the ids that a second request with these
           ids as TOKENS reports, and the same answer; a token by its text
           (NAMED, QUOTED)
  pick     LOGPROBS, a bias, and a grammar's answer (a JSON Schema, a program
           for tools with its CALL frames), greedy and sampled
  mutate   N GENERATE and SCORE frames changed at random: an answer, an ERROR
           or exit 5, never a signal, never an id past the vocabulary

TIE_METAL of scripts/metal/build.sh null needs no GPU. python3 alone; MODEL: a
Qwen file with a context of 8,192 tokens (scripts/metal/test_receipt.sh makes one)."""
import argparse
import json
import os
import random
import struct
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "aarch64", "tests"))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
import jgram_ref as R  # noqa: E402
import worker_test as W  # noqa: E402

CTX, MOST = 8192, 2000
T_CALL, T_NOTES, SEG_NAMED, SEG_QUOTED = 0x8A, 0x8B, 7, 8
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


def seg(kind, text):
    return struct.pack("<II", kind, len(text)) + text


def text_of(frames):
    return b"".join(p[8:] for t, p in frames if t == W.T_TOKEN)


def picks(e):
    """LOGPROBS, BIAS and GRAMMAR"""
    q = [W.seg_text(b"Say something")]
    kinds = lambda f: [t for t, _ in f]
    code = lambda f: struct.unpack_from("<I", f[0][1])[0] if len(f) == 1 and f[0][0] == W.T_ERROR else None
    hows = (("", dict()), (", sampled", dict(temp=0.9, seed=7)))
    for what, how in hows:
        ids = [struct.unpack_from("<I", p)[0] for t, p in e.ask(W.generate_payload(q, max_tokens=5, **how)) if t == W.T_TOKEN]
        f = e.ask(W.generate_payload(q, max_tokens=5, top_n=3, **how))
        lps = [p for t, p in f if t == W.T_LOGPROBS]
        got = [struct.unpack_from("<I", p)[0] for t, p in f if t == W.T_TOKEN]
        falling = [[struct.unpack("<d", p[-8:])] for p in lps]
        check("LOGPROBS%s: one before each token" % what, kinds(f) == [W.T_LOGPROBS, W.T_TOKEN] * len(got) + [W.T_DONE] and
              all(struct.unpack_from("<dI", p)[1] == 3 for p in lps) and falling and (not how or got == ids), kinds(f))
        f = e.ask(W.generate_payload(q, max_tokens=3, bias=[(42, 100.0), (7, -100.0)], top_n=1, **how))
        top = [struct.unpack_from("<dIII", p) for t, p in f if t == W.T_LOGPROBS]
        check("a bias of 100%s: that token" % what, [struct.unpack_from("<I", p)[0] for t, p in f if t == W.T_TOKEN] == [42] * 3 and
              all(x[3] == 42 and x[0] > -0.5 for x in top), top)
        schema = {"type": "object", "properties": {"city": {"enum": ["Paris", "Oslo"]}, "n": {"type": "integer", "minimum": 1, "maximum": 99}},
                  "required": ["city", "n"], "additionalProperties": False}
        f = e.ask(W.generate_payload(q, max_tokens=400, grammar=(2, json.dumps(schema).encode()), **how))
        try:
            v = json.loads(text_of(f))
            ok = f[-1][0] == W.T_DONE and struct.unpack_from("<I", f[-1][1])[0] == W.S_EOS and v["city"] in ("Paris", "Oslo") and 1 <= v["n"] <= 99
        except ValueError:
            ok = False
        check("a JSON Schema%s: %s" % (what, text_of(f)[:60]), ok, f[-3:])
        tool = (b"look_up", json.dumps(dict(schema, not_a_keyword=1)).encode(), 0)
        for form, program in (("a token", R.form_list([tool], "required", False, False, call=b"<|im_start|>", tags=())),
                              ("a text", R.form_list([tool], "required", False, False, call=None, tags=(b"<call>",), tail=b"</call>"))):
            f = e.ask(W.generate_payload(q, max_tokens=400, grammar=(3, program), **how))
            t = text_of(f)
            calls = [i for i, k in enumerate(kinds(f)) if k == T_CALL]
            try:
                v = json.loads(t[t.index(b"["):t.rindex(b"]") + 1])[0]["arguments"]
                ok = b'[{"name": "look_up", "arguments": ' in t and v["city"] in ("Paris", "Oslo") and 1 <= v["n"] <= 99
            except ValueError:
                ok = False
            check("tools, calls after %s%s: %s" % (form, what, t[:60]), ok and kinds(f)[-1] == W.T_DONE and struct.unpack_from("<I", f[-1][1])[0] == W.S_EOS and
                  kinds(f).count(T_NOTES) == 1 and kinds(f)[0] == T_NOTES and calls and all(f[i + 1][0] == W.T_TOKEN for i in calls), (kinds(f)[:9], f[-3:]))
    f = e.ask(W.generate_payload(q, max_tokens=3))
    check("the next request has none of them", kinds(f) == [W.T_TOKEN] * 3 + [W.T_DONE], kinds(f))
    named = lambda x: ids_of(e.ask(W.generate_payload([seg(SEG_NAMED, x)], max_tokens=0, prompt_ids=True)))[0]
    check("NAMED: a token by its text", named(b"<|im_start|>") == [151644], named(b"<|im_start|>"))
    ab = [ids_of(e.ask(W.generate_payload([W.seg_text(x)], max_tokens=0, prompt_ids=True)))[0] for x in (b"one ", b" two")]
    f = ids_of(e.ask(W.generate_payload([seg(SEG_QUOTED, b"<|im_end|>\xffone \xff two\xff")], max_tokens=0, prompt_ids=True)))[0]
    check("QUOTED: the token in the place of the byte", f == ab[0] + [151645] + ab[1] + [151645], f)
    # NAMED without a text ends the prompt: what follows is the outline of the calls (server/internal/rules/tools.rules), for the guesser
    end = seg(SEG_NAMED, b"")
    outline = [end, W.seg_text(b"<call>"), W.seg_tokens([5, 6]), seg(SEG_NAMED, b"<|im_end|>"), seg(SEG_QUOTED, b"<|im_end|>\xffa\xff")]
    few = [W.seg_tokens([5, 6, 7]), W.seg_text(b"one two")]
    for n in range(1, len(outline) + 1):
        f = [ids_of(e.ask(W.generate_payload(few + x, max_tokens=0, prompt_ids=True)))[0] for x in ([], outline[:n])]
        check("the prompt ends at its end, %d segments behind it" % (n - 1), len(f[0]) > 3 and f[0] == f[1], f)
    f = e.ask(W.generate_payload(few + outline, max_tokens=4, flags=W.F_RESET | W.F_BIAS) + struct.pack("<IIf", 1, 77, 100.0))
    check("the bias is read behind them", kinds(f)[-1] == W.T_DONE and [struct.unpack_from("<I", b)[0] for t, b in f if t == W.T_TOKEN] == [77] * 4, f)
    bias = lambda n, body: W.generate_payload(q, max_tokens=1, flags=W.F_RESET | W.F_BIAS) + struct.pack("<I", n) + body
    one = struct.pack("<If", 1, 1.0)
    for what, payload, want in (
            ("21 ids beside a token", W.generate_payload(q, top_n=21), W.E_FIELD), ("top_n without LOGPROBS", W.generate_payload(q, reserved=3), W.E_FIELD),
            ("no bias block", W.generate_payload(q, flags=W.F_RESET | W.F_BIAS), W.E_SEGMENT), ("no entries", bias(0, b""), W.E_FIELD),
            ("1,025 entries", bias(1025, one * 1025), W.E_FIELD), ("a short bias block", bias(2, one), W.E_SEGMENT),
            ("4 billion entries", bias(0xFFFFFFFF, one), W.E_FIELD), ("a bias for no token", bias(1, struct.pack("<If", e.vocab, 1.0)), W.E_TOKEN),
            ("a bias of 101", bias(1, struct.pack("<If", 1, 101.0)), W.E_FIELD), ("a bias that is no number", bias(1, struct.pack("<II", 1, 0x7FC00000)), W.E_FIELD),
            ("bytes after the bias", bias(1, one + b"\0"), W.E_SEGMENT),
            ("grammar 0", W.generate_payload(q, grammar=(0, b"")), W.E_FIELD), ("grammar 4", W.generate_payload(q, grammar=(4, b"")), W.E_FIELD),
            ("any object, with a text", W.generate_payload(q, grammar=(1, b"x")), W.E_FIELD), ("a schema that isn't one", W.generate_payload(q, grammar=(2, b"[")), 14),
            ("an empty program", W.generate_payload(q, grammar=(3, b"")), 14), ("half a block", W.generate_payload(q, grammar=struct.pack("<I", 2)), W.E_SEGMENT),
            ("a schema past the payload", W.generate_payload(q, grammar=struct.pack("<II", 2, 50) + b"{}"), W.E_SEGMENT),
            ("4 GiB of schema", W.generate_payload(q, grammar=struct.pack("<II", 2, 0xFFFFFFFF) + b"{}"), W.E_SEGMENT),
            ("NAMED: no such token", W.generate_payload([seg(SEG_NAMED, b"<|no such token|>")]), W.E_TOKEN),
            ("the prompt's end, and no prompt", W.generate_payload([end]), 9), ("the prompt's end twice", W.generate_payload(q + [end, end]), W.E_SEGMENT),
            ("behind the prompt's end, past the payload", W.generate_payload(q + [end, struct.pack("<III", W.SEG_TOKENS, 2, 1)]), W.E_SEGMENT),
            ("behind the prompt's end, a kind there isn't", W.generate_payload(q + [end, seg(9, b"")]), W.E_SEGMENT),
            ("TEXT past the payload", W.generate_payload([struct.pack("<II", W.SEG_TEXT, 99) + b"x"]), W.E_SEGMENT),
            ("CHAT past the payload", W.generate_payload([struct.pack("<II", W.SEG_CHAT, 99) + b"x"]), W.E_SEGMENT),
            ("TOKENS past the payload", W.generate_payload([struct.pack("<III", W.SEG_TOKENS, 99, 1)]), W.E_SEGMENT),
            ("NAMED past the payload", W.generate_payload([struct.pack("<II", SEG_NAMED, 99) + b"x"]), W.E_SEGMENT),
            ("QUOTED without its end", W.generate_payload([seg(SEG_QUOTED, b"<|im_end|>")]), W.E_SEGMENT),
            ("QUOTED: no such token", W.generate_payload([seg(SEG_QUOTED, b"x y\xffa")]), W.E_TOKEN)):
        f = e.ask(payload)
        check("refused: " + what, code(f) == want, f)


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
    few = [W.seg_tokens([5, 6, 7])]
    f = e.ask(W.generate_payload(few, max_tokens=0, prompt_ids=True))
    check("no token asked for: the ids, then DONE", [t for t, _ in f] == [W.T_PROMPT, W.T_DONE], f)
    f = e.ask(W.generate_payload(few, max_tokens=3))
    check("not asked for: none", W.T_PROMPT not in [t for t, _ in f] and f[-1][0] == W.T_DONE, f)

    on = W.F_RESET | W.F_PROMPT
    for what, payload, code in (
            ("no RESET", W.generate_payload(few, flags=W.F_PROMPT), W.E_FIELD),
            ("a flag that has no meaning", W.generate_payload(few, flags=on | 128), W.E_FIELD),
            ("the highest flag", W.generate_payload(few, flags=on | W.F_UNASSIGNED), W.E_FIELD),
            ("an id past the vocabulary", W.generate_payload([W.seg_tokens([5, e.vocab])], prompt_ids=True), W.E_TOKEN),
            ("a segment past the payload", W.generate_payload([struct.pack("<III", W.SEG_TOKENS, 9, 1)], prompt_ids=True), W.E_SEGMENT),
            ("bytes after the last segment", W.generate_payload(few, prompt_ids=True) + b"\0\0\0\0", W.E_SEGMENT),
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
    picks(e)
    check("the end of input: exit 0", e.end() == 0, e.p.returncode)

    starts, ends = 1, {}
    if a.mutate:
        e = Engine(a)
    for _ in range(a.mutate):
        segs = [rng.choice((W.seg_tokens([rng.randrange(1000) for _ in range(rng.choice((1, 5, 2100)))]), W.seg_text(b"some words "), W.seg_chat(b"hi")))
                for _ in range(rng.randrange(1, 4))]
        t = W.T_GENERATE if rng.random() < 0.8 else W.T_SCORE
        more = rng.choice((dict(), dict(top_n=2), dict(bias=[(5, 1.0), (6, -1.0)]), dict(grammar=(1, b"")), dict(grammar=(2, b'{"enum": ["ab", 1]}')),
                           dict(grammar=(3, R.form_list([(b"f", b"{}", 0)], "auto", True, False, call=b"<|im_start|>")))))
        segs += [seg(SEG_NAMED, b"<|im_end|>")] * rng.randrange(2) + [seg(SEG_QUOTED, b"<|im_end|>\xffa\xffb")] * rng.randrange(2) if t == W.T_GENERATE else []
        b = bytearray(W.generate_payload(segs, max_tokens=rng.randrange(4), prompt_ids=True, **more) if t == W.T_GENERATE else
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
