#!/usr/bin/env python3
"""test_long_text.py --bin ENGINE [--run "qemu-aarch64 -cpu max"] [--chars N] [--real GGUF TOKENIZER.json ..] [--time]

A text of 200,000 characters (--chars) gets the ids that the reference gives it: no tokenizer has a limit of its own, and a prompt is
refused for its length alone when its tokens don't fit the context.  The engine reads it as a server sends it, in one frame of the
worker protocol (aarch64/DESIGN.md), and says the prompt's ids (the PROMPT frames); the request is then cancelled.

Without --real: small files with made-up vocabularies, and the reference is a heap over the vocabulary's own merges or scores:
  gemma4   merges by pair over SentencePiece texts (aarch64/tests/gemma_test.py)
  spm      pieces with scores (tokenizer.ggml.model llama, aarch64/tests/spm_test.py)
  bpe      byte-level merges behind the pre-tokenizer (aarch64/tests/gen_gguf.py), where one word is longer than the context has tokens
For each: the text, one word of as many letters, as many spaces, as many newlines; and a context that is too short: refused (error 8),
and the next request is answered; an answer may be as long as the context, and a line of --chat as a request.
--real: a real file's vocabulary (its first megabytes do) in a small file, against Hugging Face's `tokenizers` with the model's
tokenizer.json.  --time: a frame of one MiB of each kind of text that is hard for a tokenizer, the seconds until its ids are there,
beside half of it: they have to grow with the length, not with its square.
"""
import argparse
import heapq
import json
import os
import random
import select
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "aarch64", "tests")]
GEN, CANCEL, READY, TOKEN, DONE, ERROR, PROMPT = 1, 2, 0x81, 0x82, 0x83, 0x84, 0x89
RESET, BIAS, WANT_PROMPT, TOO_LONG, FIELD, MAX_TOKENS, TOO_LARGE = 1, 16, 64, 8, 5, 2, 3
ESC = "\u2581"


class Engine:
    def __init__(self, run, path, model, ctx, more=()):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(run + [path, "-m", model, "-c", str(ctx), "-t", "1", *more, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        self.b = b""
        t, p = self.read(900)
        if t != READY:
            self.err.seek(0)
            raise SystemExit("%s: no READY: %s" % (model, self.err.read()[-400:]))
        self.ctx, _, self.most, *self.eos = struct.unpack_from("<5I", p, 8)

    def read(self, wait=900):
        while len(self.b) < 8 or len(self.b) < 8 + struct.unpack_from("<I", self.b)[0]:
            if not select.select([self.p.stdout], [], [], wait)[0]:
                raise SystemExit("no frame for %d s" % wait)
            x = os.read(self.p.stdout.fileno(), 1 << 20)
            if not x:
                return None, b""
            self.b += x
        n, _, t, _ = struct.unpack_from("<IBBH", self.b)
        p, self.b = self.b[8:8 + n], self.b[8 + n:]
        return t, p

    def send(self, t, p=b""):
        try:
            self.p.stdin.write(struct.pack("<IBBH", len(p), 1, t, 0) + p)
            self.p.stdin.flush()
        except BrokenPipeError:                 # (it says why before it ends)
            pass

    def ids(self, text, kind=2):
        """-> (the prompt's ids, or the ERROR's code), the seconds until the first of them was there"""
        data = text if isinstance(text, bytes) else text.encode()
        t0 = time.time()
        # one token at most, and a CANCEL behind it: the prompt itself needn't be read
        self.send(GEN, struct.pack("<IIffQII", RESET | WANT_PROMPT, 1, 0.0, 1.0, 1, 1, 0) + struct.pack("<II", kind, len(data)) + data)
        self.send(CANCEL)
        out, first = [], None
        while True:
            t, p = self.read()
            first = first or time.time() - t0
            if t == PROMPT:
                out += struct.unpack("<%dI" % (len(p) // 4), p)
            elif t == ERROR:
                return struct.unpack_from("<I", p)[0], first
            elif t == DONE:
                return out, first
            elif t is None:
                self.err.seek(0)
                raise SystemExit("the engine ended: %s" % self.err.read()[-400:])

    def answer(self, n):
        """n tokens asked for, none of which ends the answer -> how many came and DONE's reason, or the ERROR's code"""
        eos = sorted(set(self.eos))
        self.send(GEN, struct.pack("<IIffQII", RESET | BIAS, n, 0.0, 1.0, 1, 1, 0) + struct.pack("<II", 2, 1) + b"a" +
                  struct.pack("<I", len(eos)) + b"".join(struct.pack("<If", i, -100.0) for i in eos))
        k = 0
        while True:
            t, p = self.read()
            if t == TOKEN:
                k += 1
            elif t == ERROR:
                return struct.unpack_from("<I", p)[0]
            elif t == DONE:
                return k, struct.unpack_from("<I", p)[0]
            elif t is None:
                self.err.seek(0)
                raise SystemExit("the engine ended: %s" % self.err.read()[-400:])

    def end(self):
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        self.p.wait(60)


def merged(parts, value):
    """parts joined pair by pair, the smallest value(left, right) first, the leftmost of equal ones; None: no pair"""
    n, parts = len(parts), list(parts)
    nxt, prv, heap = list(range(1, n + 1)), list(range(-1, n - 1)), []

    def push(i):
        if i >= 0 and nxt[i] < n:
            v = value(parts[i], parts[nxt[i]])
            if v is not None:
                heapq.heappush(heap, (v, i, nxt[i], parts[i], parts[nxt[i]]))
    for i in range(n - 1):
        push(i)
    while heap:
        _, i, j, a, b = heapq.heappop(heap)
        if parts[i] != a or nxt[i] != j or parts[j] != b:
            continue
        parts[i], parts[j], nxt[i] = a + b, None, nxt[j]
        if nxt[j] < n:
            prv[nxt[j]] = i
        push(prv[i])
        push(i)
    return [p for p in parts if p is not None]


def corpus():
    d = os.path.join(HERE, "eval_texts")
    return "".join(open(os.path.join(d, f), encoding="utf-8").read() for f in sorted(os.listdir(d)))


def long_text(n):
    """n characters: prose, code, digits, other scripts, emoji, runs of spaces and of newlines, always the same ones"""
    r, prose, out, k = random.Random(20261230), corpus(), [], 0
    odd = ["def f(x):\n    return {k: v for k, v in x.items() if v > 3.14}\n", "你好,世界。這是一段很長的文字。", "日本語のテキストです。", "Привет, мир! Как дела? ", "Ünïcödé façade naïve ",
           "😀🦀✓ ", "مرحبا بالعالم ", "नमस्ते दुनिया ", "\n\n\n", "\n" * 9, " " * 7, " " * 40, "\t\t", "\r\n", "1234567890 ", "https://example.com/a?b=c&d=%20e ", "aaaaaaaaaaaaaaaaaaaaaaaa ",
           "!!!???... ", "{\"a\": [1, 2, {\"b\": null}]}"]
    while k < n:
        a = r.randrange(len(prose) - 400)
        s = prose[a:a + r.randrange(20, 400)] if r.random() < .7 else r.choice(odd) * r.choice((1, 1, 1, 2, 5))
        out.append(s)
        k += len(s)
    return "".join(out)[:n]


bad = []


def say(what, ok, info=""):
    print("%s  %-58s %s" % ("ok  " if ok else "FAIL", what, info), flush=True)
    if not ok:
        bad.append(what)


def same(what, got, want, s):
    if got == want:
        return say(what, True, "%d ids, %.2f s" % (len(want), s))
    if isinstance(got, int):
        return say(what, False, "error %d in the place of %d ids" % (got, len(want)))
    k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    say(what, False, "%d ids, not %d; from id %d on %s, not %s" % (len(got), len(want), k, got[k:k + 6], want[k:k + 6]))


def longer(b, ctx=262144):
    """a GGUF file's bytes with that context"""
    k = b".context_length" + struct.pack("<I", 4)
    assert b.count(k) == 1
    at = b.index(k) + len(k)
    return b[:at] + struct.pack("<I", ctx) + b[at + 4:]


def made(d):
    """the small files -> name, path, the reference: text -> ids"""
    import gemma_test
    import spm_test
    import gguf_to_asmbin
    voc, merges = gemma_test.vocabulary()
    path = os.path.join(d, "gemma4.gguf")
    with open(path, "wb") as f:
        f.write(gemma_test.build(np.random.default_rng(1), ctx=1 << 21))
    ids, rank = {t: i for i, (t, _) in enumerate(voc)}, {tuple(m.split(" ")): i for i, m in enumerate(merges)}

    def gemma(text):
        out, text = [], text.replace(" ", ESC)
        i = 0
        while i < len(text):                    # newline runs, and what is between them
            j, nl = i, text[i] == "\n"
            while j < len(text) and (text[j] == "\n") == nl:
                j += 1
            run = text[i:j]
            parts = [run] if nl and run in ids else merged(run, lambda a, b: rank.get((a, b)))
            for p in parts:
                out += [ids[p]] if p in ids else [ids["<0x%02X>" % x] for x in p.encode()]
            i = j
        return out
    yield "gemma4", path, gemma

    v = spm_test.made_vocab(np.random.default_rng(3))
    path = os.path.join(d, "spm.gguf")
    b = spm_test.build(v + (spm_test.MISTRAL_TEMPLATE.encode(), 1, 2, True), np.random.default_rng(4))
    with open(path, "wb") as f:
        f.write(longer(b, 1 << 21))
    sid = {t.decode(): i for i, t in enumerate(v[0])}

    def spm(text):
        out = []
        for p in merged(text.replace(" ", ESC), lambda a, b: -v[1][sid[a + b]] if a + b in sid else None):
            out += [sid[p]] if p in sid else [sid["<0x%02X>" % x] for x in p.encode()]
        return out
    yield "spm", path, spm

    subprocess.run([sys.executable, os.path.join(ROOT, "aarch64", "tests", "gen_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
    path = os.path.join(d, "synth-g1.gguf")
    b = longer(open(path, "rb").read(), 1 << 21)
    open(path, "wb").write(b)
    kv = gguf_to_asmbin.GGUF(path).kv
    tok = [t.decode() if isinstance(t, bytes) else t for t in kv["tokenizer.ggml.tokens"]]
    mer = [t.decode() if isinstance(t, bytes) else t for t in kv["tokenizer.ggml.merges"]]
    bid, brank = {t: i for i, t in enumerate(tok)}, {tuple(m.split(" ")): i for i, m in enumerate(mer)}
    by = [c for c in list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))]
    byte = {b: chr(b) for b in by}
    byte.update({b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in by)})

    def bpe(text):                              # (one piece: the texts for it are one word, or a run)
        return [bid[p] for p in merged([byte[b] for b in text.encode()], lambda a, b: brank.get((a, b)))]
    bpe.word = max((t for t in tok if t.isascii() and t.isalpha()), key=len)
    yield "bpe", path, bpe


def real(d, path, js):
    """a real file's vocabulary in a small one -> its path, the text to send it for a text, Hugging Face's ids of that text"""
    from tokenizers import Tokenizer
    import gguf_to_asmbin
    head = os.path.join(d, "head.gguf")         # (its first megabytes, and a hole for the rest)
    shutil.copyfile(path, head)
    os.truncate(head, 1 << 36)
    path = head
    kv = gguf_to_asmbin.GGUF(path).kv
    out, model = os.path.join(d, "real.gguf"), kv["tokenizer.ggml.model"]
    model = model.decode() if isinstance(model, bytes) else model
    if model == "gemma4":
        import gemma_test
        voc, merges, template = gemma_test.real_vocabulary(path)[:3]
        b = gemma_test.build(np.random.default_rng(1), vocab=voc, merges=merges, template=template, ctx=262144)
        open(out, "wb").write(b)
    elif model == "llama":
        import spm_test
        b = spm_test.build(spm_test.real_vocab(path), np.random.default_rng(4))
        open(out, "wb").write(longer(b))
    else:
        subprocess.run([sys.executable, os.path.join(ROOT, "aarch64", "tests", "gen_gguf.py"), "--out", d, "--tokenizer-from", path, "--name", "real.gguf"], check=True, stdout=subprocess.DEVNULL)
        b = longer(open(out, "rb").read())
        open(out, "wb").write(b)
    t = Tokenizer.from_file(js)
    # (the reference puts a space before a SentencePiece text that has none; the engine gets it from whoever writes the prompt)
    return out, lambda s: t.encode(s, add_special_tokens=False).ids, " " if model == "llama" else ""


HARD = {"one letter": "a", "spaces": " ", "newlines": "\n", "letters by turns": "ab", "a word and a space": "the ", "random letters": None, "random characters": None, "bytes of emoji": "🦀"}


def hard(name, n):
    r = random.Random(7)
    if HARD[name]:
        return (HARD[name] * (n // len(HARD[name].encode()) + 1)).encode()[:n - n % len(HARD[name].encode())]
    if name == "random letters":
        return "".join(r.choice("etaoinshrdlu") for _ in range(n)).encode()
    return "".join(chr(r.choice((r.randrange(33, 127), 32, r.randrange(0x4e00, 0x9fa0)))) for _ in range(n)).encode()[:n].decode("utf-8", "ignore").encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--chars", type=int, default=200000, help="60000 for an engine whose context is 65,536 tokens at most")
    ap.add_argument("--real", nargs=2, action="append", default=[], metavar=("GGUF", "TOKENIZER_JSON"))
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    run, n = shlex.split(a.run), a.chars
    with tempfile.TemporaryDirectory() as d:
        files = [(os.path.basename(g), *real(tempfile.mkdtemp(dir=d), g, j)) for g, j in a.real] or [(*f, "") for f in made(d)]
        for name, path, ref, space in files:
            e = Engine(run, a.bin, path, 262144)
            texts = {"%d characters of all kinds" % n: long_text(n), "one word of %d letters" % n: "e" * n, "%d spaces" % n: " " * n, "%d newlines" % n: "\n" * n}
            if name == "bpe":
                texts.popitem(), texts.pop("%d characters of all kinds" % n)
            for what, t in texts.items():
                same("%s: %s" % (name, what), *(lambda g, s: (g, ref(t), s))(*e.ids(t if t[0] == " " else space + t)))
            if a.time:
                for k in HARD:
                    e.ids("a")
                    (g1, t1), (g2, t2) = e.ids(hard(k, 1 << 19)), e.ids(hard(k, (1 << 20) - 64))
                    # (error 8: more tokens than the context has, and it takes the same time to find out)
                    say("%s: one MiB, %s" % (name, k), t2 < max(4 * t1, .5), "%.2f s, half of it %.2f s; %s" % (t2, t1, "too many tokens" if g2 == TOO_LONG else "%d ids" % len(g2) if isinstance(g2, list) else "error %d" % g2))
            e.end()
            if not a.real:
                # a context of 2,097,152: a request may have 16 MiB, and one word or run a MiB and more
                e, m = Engine(run, a.bin, path, 1 << 21), 1 << 20
                small = e.ctx < 1 << 17         # (a Mac's engine has 65,536 tokens at most, and so 1 MiB)
                for what, c in () if small else (("letters", getattr(ref, "word", "e")), ("spaces", " ")):
                    text = (c * (m // len(c) + 1))[:m + 1]
                    (g, t1), want = e.ids(text), ref(text)
                    if len(want) > e.ctx:       # (no more than 1,048,576 on any engine)
                        say("%s: 1,048,577 %s, %d tokens" % (name, what, len(want)), g == TOO_LONG, "refused" if g == TOO_LONG else str(g)[:80])
                    else:
                        same("%s: 1,048,577 %s" % (name, what), g, want, t1)
                    g, t16 = e.ids((c * (16 * m // len(c)))[:16 * m - 64])
                    say("%s: 16 MiB of %s" % (name, what), (g == TOO_LONG or isinstance(g, list)) and t16 < 40 * max(t1, .1),
                        "%.2f s; %s" % (t16, "too many tokens" if g == TOO_LONG else "%d ids" % len(g) if isinstance(g, list) else "error %d" % g))
                same("%s: ... and the next request" % name, *(lambda g, s: (g, ref("aaa"), s))(*e.ids("aaa")))
                e.end()
                # one byte more than a frame may have ends the engine, and --max-request gives it room
                for more, want in ([], TOO_LARGE), (["--max-request", "1048577"], TOO_LONG):
                    e = Engine(run, a.bin, path, 16384, more)
                    got, _ = e.ids("e" * (m + 1 - 32 - 8))
                    say("%s: a frame of 1,048,577 bytes, %s" % (name, " ".join(more) or "a context of 16,384"), got == want, "error %s" % str(got)[:80])
                e = Engine(run, a.bin, path, 16384)
                want = ref("e" * 40000)
                got, s = e.ids("e" * 40000)
                if len(want) <= 16384:
                    same("%s: 40,000 letters in a context of 16,384" % name, got, want, s)
                else:
                    say("%s: 40,000 letters, %d tokens, in a context of 16,384" % (name, len(want)), got == TOO_LONG, "refused" if got == TOO_LONG else str(got)[:80])
                got, _ = e.ids(long_text(60000) if name != "bpe" else "\u00a7" * 30000)
                say("%s: more tokens than a context of 16,384" % name, got == TOO_LONG, "refused" if got == TOO_LONG else str(got)[:80])
                # bytes that aren't UTF-8 (a server sends none, a pipe can): a character's first byte and a space, more characters than bytes
                got, _ = e.ids((b"the " * 200 + b"\xc3 " * m)[:m - 4096])
                say("%s: a MiB that isn't UTF-8" % name, got == TOO_LONG, "refused" if got == TOO_LONG else str(got)[:80])
                same("%s: ... and the next request" % name, *(lambda g, s: (g, ref("aaa"), s))(*e.ids("aaa")))
                # a user's turn in the chat template (SEG_CHAT): more bytes than the context has tokens, and more tokens
                word = getattr(ref, "word", " ")
                text = word * (24000 // len(word))
                want, (got, _) = ref(text), e.ids(text, 3)
                say("%s: a turn of 24,000 letters, %d tokens" % (name, len(want)), isinstance(got, list) and len(want) < 16000 and 0 <= len(got) - len(want) < 64,
                    "%d ids" % len(got) if isinstance(got, list) else "error %d" % got)
                got, _ = e.ids(text * 3, 3)
                say("%s: a turn of more tokens than the context" % name, len(ref(text * 3)) > 16384 and got == TOO_LONG or len(ref(text * 3)) <= 16384 and isinstance(got, list),
                    "refused" if got == TOO_LONG else str(got)[:80])
                got = e.most, e.answer(10000), e.answer(e.ctx + 1)
                say("%s: an answer of 10,000 tokens; more than the context is refused" % name, got == (e.ctx, (10000, MAX_TOKENS), FIELD), str(got))
                e.end()
                if os.path.basename(a.bin).startswith("asm-llm"):       # (the others have no --chat)
                    for k, want in (100000, "prompt too long"), (m + 1, "chat line too long"):
                        r = subprocess.run(run + [a.bin, "-m", path, "-c", "512", "-t", "1", "-n", "1", "--chat"], input=b"e" * k + b"\n/quit\n", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
                        said = [t for t in ("prompt too long", "chat line too long") if t.encode() in r.stderr]
                        say("%s: --chat, a line of %d letters" % (name, k), r.returncode == 0 and said == [want], "%d %s" % (r.returncode, said))
    print("test_long_text: %s" % ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
