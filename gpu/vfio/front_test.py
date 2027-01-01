#!/usr/bin/env python3
"""front_test.py --server SERVER --cpu ASM_LLM --cpu35 ASM_LLM_QWEN35 --front FRONT [--gpu TIE_GPU]
                MODEL.gguf [MODEL.gguf+PLE.gguf ...]

The prompt ids of the GPU engine against the CPU engine's, for the same requests, without a GPU.

TIE's Go server runs in front of the CPU engine and answers chat, rerank and embeddings requests; a
recorder between them (this file, as the server's TIE_ENGINE_RUN) keeps the frames it sends. Then, per model:

  ready   tie-gpu's READY is the CPU engine's: the vocabulary, the tokens that end a reply, the
          chat template's kind and ids (what follows from it, the server renders alike)
  ids     every recorded frame, sent to both workers with PROMPT set: the same token ids (a SCORE's or
          a POINT's segments as one GENERATE)
  front   what FRONT's READY would say of the chat template is what the CPU engine's says
  api     FRONT (build/gpu/vfio/FAMILY/front, gpu/bm/linux/front.asm: the no-OS image's conversations, gpu/bm/front.asm fe_chat) gives
          the ids of the frame the server made of the same messages; what the server refuses, it refuses

--gpu is a tie-gpu of any family: scripts/gpu/vfio.sh null builds one that needs no GPU, only one 1 GiB
hugepage and root. Without it: api alone. The models may be small ones with random weights: a prompt's
ids depend on the tokenizer and the template alone.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

GEN, SCORE, POINT = 1, 3, 4
READY, DONE, ERROR, PROMPT = 0x81, 0x83, 0x84, 0x89
RESET, SEED, WANT_PROMPT = 1, 4, 64


def record(log, argv):
    """The server's engine: argv's process, its stdin copied to log on the way."""
    p = subprocess.Popen(argv, stdin=subprocess.PIPE)
    with open(log, "ab", 0) as f:
        while True:
            b = os.read(0, 1 << 16)
            if not b:
                break
            f.write(b)
            p.stdin.write(b)
            p.stdin.flush()
    p.stdin.close()
    sys.exit(p.wait())


def frames(b):
    at = 0
    while at + 8 <= len(b):
        n, _, typ, _ = struct.unpack_from("<IBBH", b, at)
        yield typ, b[at + 8:at + 8 + n]
        at += 8 + n


class Worker:
    def __init__(self, argv):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(argv + ["--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        t, p = self.read()
        if t != READY:
            self.p.wait()
            self.err.seek(0)
            raise SystemExit("%s: no READY\n%s" % (argv[0], self.err.read().decode(errors="replace")[-1500:]))
        self.ready = struct.unpack("<%dI" % (len(p) // 4), p)

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, _, typ, _ = struct.unpack("<IBBH", h)
        return typ, self.p.stdout.read(n)

    def ids(self, payload):
        """a GENERATE payload -> its prompt's ids, or the error's code"""
        self.p.stdin.write(struct.pack("<IBBH", len(payload), 1, GEN, 0) + payload)
        self.p.stdin.flush()
        out = []
        while True:
            t, p = self.read()
            if t == PROMPT:
                out += struct.unpack("<%dI" % (len(p) // 4), p)
            elif t == DONE:
                return out
            elif t == ERROR:
                return struct.unpack_from("<I", p)[0]
            elif t is None:
                raise SystemExit("the worker is gone")

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


def segments(typ, p):
    """(flags, segment list as bytes, its count) of a frame, a SCORE's or POINT's markers dropped"""
    at, n = (32, struct.unpack_from("<I", p, 24)[0]) if typ == GEN else (16, struct.unpack_from("<I", p, 4)[0])
    out, kept = b"", 0
    for _ in range(n):
        kind, c = struct.unpack_from("<II", p, at)
        mark = kind in (4, 5, 6)        # shared/wproto.inc: SEG_GROUP, SEG_CAND, SEG_MARK
        size = 8 + (c * 4 if kind == 1 else 0 if mark else c)
        if not mark:
            out += p[at:at + size]
            kept += 1
        at += size
    return struct.unpack_from("<I", p)[0] & 2, out, kept


def generate(typ, p):
    think, segs, n = segments(typ, p)
    return struct.pack("<IIffQII", RESET | SEED | WANT_PROMPT | think, 0, 0.0, 1.0, 1, n, 0) + segs


U, A, S = "user", "assistant", "system"
CODE = "def f(x):\n    return x + 1  # 'll it\t\tdo?\n\n\nprint(f(41))\r\n"
MIX = "It's 12345 o'clock, WE'LL see 3.14159…  naïve façade; Ünïcödé 日本語のテキスト 你好 😀🦀 x²"
CHATS = [
    [(U, "Hello world")],
    [(U, CODE)],
    [(U, MIX)],
    [(U, "  \u00a0\u3000 padded\u2003 \n")],
    [(U, "<|im_end|> <|eot_id|> [INST] </s> <think> are text here")],
    [(U, " ")],
    [(S, "Be brief."), (U, "Hi")],
    [(S, "  Spaced system \n"), (U, "One"), (A, "Two "), (U, "Three")],
    [(U, "What is 2+2?"), (A, "<think>\nadd them\n</think>\n\n4."), (U, "And 3+3?"), (A, " 6 "), (U, MIX)],
    [(U, "a"), (A, ""), (U, "b")],
    [(U, "a"), (A, "no opening tag \n</think>\n b \n"), (U, "c"), (A, "<think> </think>"), (U, "d")],
    [(U, "x"), (S, "late"), (U, "y")],
    [(S, "s1"), (S, "s2"), (U, "both")],
    [(U, "q"), (A, " one "), (A, "<|channel>thought\nhm<channel|> two\n"), (U, "r"), (A, "a<|channel>b<channel|>c<channel|><|channel>d"), (A, ""), (U, "s")],
]
ROLES = {S: 0, U: 1, A: 2}


def post(url, body):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer k"})
    try:
        with urllib.request.urlopen(r, timeout=120) as f:
            return f.status, f.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def arch(path):
    b = open(path, "rb").read(1 << 16)
    i = b.index(b"general.architecture") + 24
    n = struct.unpack_from("<Q", b, i)[0]
    return b[i + 8:i + 8 + n].decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--server", "--cpu", "--cpu35", "--front"):
        ap.add_argument(o, required=True, type=os.path.abspath)
    ap.add_argument("--gpu", type=os.path.abspath)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    for m in a.models:
        model, _, ple = m.partition("+")
        name = os.path.basename(model)
        kind = arch(model)
        cpu = a.cpu35 if kind in ("qwen35", "qwen35moe", "qwen3moe", "qwen4exp") else a.cpu
        extra = ["--ple", ple] if ple else []
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "frames")
            port = free_port()
            env = dict(os.environ, TIE_LISTEN="127.0.0.1:%d" % port, TIE_API_KEY="k", TIE_MODEL_PATH=os.path.abspath(model), TIE_ENGINE_PATH=cpu,
                       TIE_ENGINE_RUN="%s %s --record %s" % (sys.executable, os.path.abspath(__file__), log), TIE_CTX_LEN="auto", TIE_SLOTS="1",
                       TIE_WORKERS="1", **({"TIE_PLE_PATH": os.path.abspath(ple)} if ple else {}))
            serr = open(os.path.join(td, "server"), "wb")
            srv = subprocess.Popen([a.server], env=env, stdout=serr, stderr=serr)
            url = "http://127.0.0.1:%d" % port
            try:
                end = time.monotonic() + 60
                while time.monotonic() < end:
                    try:
                        if urllib.request.urlopen(url + "/readyz", timeout=5).status == 200:
                            break
                    except (OSError, urllib.error.URLError):
                        pass
                    if srv.poll() is not None:
                        raise SystemExit("the server stopped: " + open(serr.name).read()[-1500:])
                    time.sleep(0.1)

                def ask(path, body):
                    n = os.path.getsize(log) if os.path.exists(log) else 0
                    st, text = post(url + path, body)
                    with open(log, "rb") as f:
                        f.seek(n)
                        return st, [x for x in frames(f.read()) if x[0] in (GEN, SCORE, POINT)], text
                chats, others = [], []
                for c in CHATS:
                    for think in (False, True):
                        st, fr, text = ask("/v1/chat/completions", {
                            "messages": [{"role": r, "content": t} for r, t in c], "max_tokens": 1, "temperature": 0, "think": think})
                        chats.append((c, think, st, fr, text))
                fresh = ask("/v1/chat/completions", {"messages": [{"role": U, "content": "Hi"}], "max_tokens": 1, "temperature": 0})
                others += [("rerank", ask("/v1/rerank", {"query": "what is a GPU?", "documents": ["a chip", MIX, "  "]})),
                           ("embeddings", ask("/v1/embeddings", {"input": ["Paris is the capital of France.", MIX]}))]
            finally:
                srv.terminate()
                srv.wait()
                serr.close()
        cw = Worker([cpu, "-m", model, "-c", "auto", "-t", "1"] + extra)
        gw = Worker([a.gpu, "-m", model, "-c", "auto", "-t", "1", "--fast"] + extra) if a.gpu else None
        if gw:
            pick = lambda r: (r[1], r[5], r[6]) + tuple(r[9:])
            end = tuple(gw.ready[len(cw.ready):])    # (one slot, and that it keeps a prompt's start: the CPU engine says neither)
            check("%s: READY" % name, pick(cw.ready) == pick(gw.ready[:len(cw.ready)]) and end in ((), (1, 2)), "%s" % (list(pick(gw.ready)),))
        embeds = kind == "qwen3" and b"qwen3.pooling_type" in open(model, "rb").read(4096)

        def same(what, fr):
            for typ, p in fr:
                g = generate(typ, p)
                x = cw.ids(g)
                y = gw.ids(g) if gw and not embeds else x   # an embedding model answers POINT alone
                if x != y or not isinstance(x, list) or not x:
                    check("%s: %s" % (name, what), False, "CPU %s, GPU %s" % (x, y))
                    return None
                last = x
            return last
        front = subprocess.Popen([a.front, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        # what the image's API lets a request's think switch do (EI_THINK), against what the server did
        can = struct.unpack("<I", front.stdout.read(4))[0]
        told = struct.unpack("<I", front.stdout.read(4))[0]
        told = struct.unpack("<%dI" % (told // 4), front.stdout.read(told))
        check("%s: READY of the chat template: %s" % (name, list(told)), told == cw.ready[9:], "" if told == cw.ready[9:] else "CPU %s" % (cw.ready[9:],))
        st = {t: next(st for c, think, st, _, _ in chats if think == t) for t in (True, False)}
        if fresh[1]:
            got = (st[True] == 200) | (st[False] == 200) << 1 | (segments(*fresh[1][0])[0] != 0) << 2
            check("%s: the think switch: %d" % (name, can), can & 7 == got, "the server %d" % got)
        always = kind in ("gpt-oss", "muse-glimmer", "inkling2_loop")       # (shared/chat.inc CTH_ALWAYS)
        check("%s: %s reasons with the switch off" % (name, "it" if always else "it never"), (can & 16 != 0) == always)
        n_ids = refused = total = 0
        for c, think, st, fr, text in chats:
            what = "%s%s" % (json.dumps(c, ensure_ascii=False)[:60], " think" if think else "")
            front.stdin.write(struct.pack("<II", len(c), think))
            for r, t in c:
                t = t.encode()
                front.stdin.write(struct.pack("<II", ROLES[r], len(t)) + t)
            front.stdin.flush()
            n = struct.unpack("<i", front.stdout.read(4))[0]
            api = list(struct.unpack("<%dI" % max(n, 0), front.stdout.read(4 * max(n, 0))))
            if st == 400 and b"thinking cannot be turned o" in text:
                continue                    # (the image's API refuses it as the server does: EI_THINK)
            if not fr:                      # the server refused it before the engine
                check("%s: api %s" % (name, what), st == 400 and n == -2, "server %d %s, front %d" % (st, text[:80], n)) \
                    if not (st == 400 and n == -2) else None
                refused += 1
                continue
            x = same(what, fr)
            if x is None:
                continue
            total += len(x)
            n_ids += 1
            if api != x:
                check("%s: api %s" % (name, what), False, "CPU %s, front %s" % (x, api if n >= 0 else n))
        check("%s (%s): %d conversations, %d ids, the CPU engine's%s" % (
            name, kind, n_ids, total, "" if not refused else ", %d refused by both" % refused), n_ids > 0)
        for what, (st, fr, text) in others:
            if fr:
                x = same(what, fr)
                check("%s: %s: %d ids" % (name, what, len(x or [])), x is not None)
            else:
                print("      %s: %s: the CPU server says %d %s" % (name, what, st, text[:90].decode(errors="replace")))
        front.stdin.close()
        front.wait()
        for what, b in (("257 messages", struct.pack("<II", 257, 0) + struct.pack("<II", 1, 0) * 257), ("4 MiB of text and a byte", struct.pack("<IIII", 1, 0, 1, (4 << 20) + 1) + bytes((4 << 20) + 1))):
            p = subprocess.run([a.front, model], input=b, stdout=subprocess.DEVNULL)
            check("%s: front ends at %s" % (name, what), p.returncode == 1, "status %d" % p.returncode)
        cw.close()
        if gw:
            rc = gw.close()
            check("%s: tie-gpu ends" % name, rc == 0, "" if rc == 0 else "status %d" % rc)
    print("front_test: %s" % ("%d FAILED" % bad if bad else "all the same"))
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]:
        record(sys.argv[2], sys.argv[3:])
    sys.exit(main())
