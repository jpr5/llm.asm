#!/usr/bin/env python3
"""worker_test.py TIE_GPU MODEL.gguf [--quick]

The worker protocol of tie-gpu (gpu/vfio/worker.asm) against the protocol
of the CPU engines (aarch64/DESIGN.md, "Worker mode"), on a GPU bound to
vfio-pci (as root; TIE_FIRMWARE, TIE_GPU and, on a host without an IOMMU,
TIE_GPU_FULL_HOST_ACCESS=1 from the environment; a Qwen3 or Qwen3.5 model): READY,
the Go server's template, CHAT, TEXT and token segments, PROMPT, SCORE, LOGPROBS, BIAS, GRAMMAR, max_tokens 0, every
refusal (ERROR 5 with the reason), cancel between tokens and in the prompt,
EOF idle and during a request, unexpected frames, the fatal errors, -c, the
arguments, and a short pass of mutated frames (exit 0 or 5, never a signal).
Each start boots the GPU again (vfio-pci resets it on open): about 6 s."""
import json, os, random, select, struct, subprocess, sys, time

PROG, MODEL = sys.argv[1], sys.argv[2]
QUICK = "--quick" in sys.argv
GEN, CANCEL, SCORE, POINT, SPEC = 1, 2, 3, 4, 5
READY, TOKEN, DONE, ERROR, SCORED, LOGPROB, PROMPT = 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x89
RESET, THINK, SEED, LOGPROBS, BIAS, GRAMMAR, WANT_PROMPT = 1, 2, 4, 8, 16, 32, 64
fails = []


def check(name, ok, info=""):
    print("%-58s %s %s" % (name, "ok  " if ok else "FAIL", info), flush=True)
    if not ok:
        fails.append(name)


def frame(typ, payload=b"", slot=0, ver=1):
    return struct.pack("<IBBH", len(payload), ver, typ, slot) + payload


class W:
    def __init__(self, args=("-c", "auto", "-t", "4", "--fast", "--slots", "4"), expect_ready=True):
        self.p = subprocess.Popen([PROG, "-m", MODEL, *args, "--worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.err = b""
        self.ready = None
        if expect_ready:
            t, _, p = self.read(timeout=120)
            assert t == READY, "first frame 0x%x" % t
            self.ready = p

    def send(self, b):
        self.p.stdin.write(b)
        self.p.stdin.flush()

    def read(self, timeout=60):
        h = self._exact(8, timeout)
        if len(h) < 8:
            return None, None, h
        n, ver, typ, slot = struct.unpack("<IBBH", h)
        p = self._exact(n, timeout)
        assert ver == 1 and slot == 0, "frame header %r" % h
        return typ, slot, p

    def _exact(self, n, timeout):
        b = b""
        fd = self.p.stdout.fileno()
        end = time.time() + timeout
        while len(b) < n:
            r, _, _ = select.select([fd], [], [], max(0, end - time.time()))
            if not r:
                raise TimeoutError("no output")
            c = os.read(fd, n - len(b))
            if not c:
                break
            b += c
        return b

    def until_done(self):
        """frames up to DONE or ERROR -> (tokens [(id, bytes)], done tuple or None, error (code, msg) or None)"""
        toks, self.prompt, self.scored, self.lps = [], [], [], []
        while True:
            t, _, p = self.read()
            if t == TOKEN:
                i, n = struct.unpack_from("<II", p)
                assert len(p) == 8 + n
                toks.append((i, p[8:]))
            elif t == PROMPT:
                self.prompt += struct.unpack("<%dI" % (len(p) // 4), p)
            elif t == LOGPROB:                  # {f64 ln p, u32 n, u32 0, n x {u32 id, u32 bytes, f64 ln p, text}}
                own, n = struct.unpack_from("<dI", p)
                top, at = [], 16
                for _ in range(n):
                    i, k, x = struct.unpack_from("<IId", p, at)
                    top.append((i, x))
                    at += 16 + k
                assert at == len(p)
                self.lps.append((own, top))
            elif t == SCORED:
                self.scored.append(struct.unpack("<IIIId", p))
            elif t == DONE:
                assert len(p) == 40
                return toks, struct.unpack("<IIIIQQII", p), None
            elif t == ERROR:
                c, n = struct.unpack_from("<II", p)
                return toks, None, (c, p[8:8 + n].decode())
            else:
                raise AssertionError("frame 0x%r" % t)

    def close(self, timeout=30):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            rc = self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = self.p.wait()
        self.err = self.p.stderr.read()
        return rc


def ready_info(p):
    u = struct.unpack_from("<%dI" % (len(p) // 4), p)
    names = "version vocab ctx max_prompt max_gen eos1 eos2 threads pool im_start im_end think_s think_e user assistant nl nl2 limit think".split()
    d = dict(zip(names, u))
    if len(p) in (40, 80):              # with --slots: the slots, last
        d["slots"] = u[-1]
    if len(p) in (36, 40):              # Qwen3: the ids the server has built in (template.go)
        d.update(im_start=151644, im_end=151645, think_s=151667, think_e=151668, user=872, assistant=77091, nl=198, nl2=271,
                 limit=u[1], think=0)
    elif len(p) not in (76, 80):
        sys.exit("this test renders Qwen's ChatML: give it a Qwen3 or Qwen3.5 model (front_test.py takes any)")
    return d


def seg_tokens(ids):
    return struct.pack("<II", 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids)


def seg_text(b, kind=2):
    return struct.pack("<II", kind, len(b)) + b


def chat_segments(R, msgs, think=False):
    """the Go server's rendering for a v3 READY (server/template.go)"""
    segs, toks = [], []

    def flush():
        nonlocal toks
        if toks:
            segs.append(seg_tokens(toks))
            toks = []
    for role, content in msgs:
        toks.append(R["im_start"])
        if role == "user":
            toks.append(R["user"])
        elif role == "assistant":
            toks.append(R["assistant"])
        else:
            flush()
            segs.append(seg_text(role.encode()))
        toks.append(R["nl"])
        if content:
            flush()
            segs.append(seg_text(content.encode()))
        toks += [R["im_end"], R["nl"]]
    toks += [R["im_start"], R["assistant"], R["nl"]]
    if R["think"] != 2:
        if not think:
            toks += [R["think_s"], R["nl2"], R["think_e"], R["nl2"]]
        elif R["think"] == 1:
            toks += [R["think_s"], R["nl"]]
    segs.append(seg_tokens(toks))
    return segs


def gen(segs, flags=RESET | SEED, max_tokens=16, temp=0.0, top_p=0.95, seed=42, topn=0, extra=b"", nseg=None):
    p = struct.pack("<IIffQII", flags, max_tokens, temp, top_p, seed, len(segs) if nseg is None else nseg, topn)
    return frame(GEN, p + b"".join(segs) + extra)


SHORT = "Explain in two short sentences what a GPU is."

# ---- arguments (the hugepage is taken, then they are read: no GPU boot)
for args, what in ((("--mem-share", "2"), "--mem-share"), (("--bogus",), "unknown option")):
    w = W(args, expect_ready=False)
    rc = w.close()
    check("args: %s -> exit 2, says why" % what, rc == 2 and b"tie-gpu:" in w.err, w.err.decode(errors="replace").strip().splitlines()[-1][:90])
p = subprocess.run([PROG, "-m", MODEL, "--fast", "--worker"], capture_output=True, stdin=subprocess.DEVNULL, env=dict(os.environ, TIE_EXACT="1"))
check("args: --fast with TIE_EXACT=1 -> exit 78, says why", p.returncode == 78 and b"TIE_EXACT=1 asks for exact mode" in p.stderr)
p = subprocess.run([PROG, "-m", MODEL], capture_output=True)
check("args: no --worker -> exit 2, usage", p.returncode == 2 and b"usage" in p.stdout + p.stderr)
if os.path.isdir("/dev/vfio") and any(n.startswith("noiommu-") for n in os.listdir("/dev/vfio")):
    env = {k: v for k, v in os.environ.items() if k != "TIE_GPU_FULL_HOST_ACCESS"}
    p = subprocess.run([PROG, "-m", MODEL, "--worker"], capture_output=True, env=env, stdin=subprocess.DEVNULL)
    check("no IOMMU, no TIE_GPU_FULL_HOST_ACCESS=1 -> refused, exit 2", p.returncode == 2 and b"TIE_GPU_FULL_HOST_ACCESS=1" in p.stderr
          and b"all of the host's memory" in p.stderr
          and not p.stdout, "rc %d" % p.returncode)

# ---- one worker for the non-fatal checks
t0 = time.time()
w = W()
R = ready_info(w.ready)
check("READY: 40 (Qwen3) or 80 bytes, version 1, one slot", len(w.ready) in (40, 80) and R["version"] == 1 and R.get("slots") == 1,
      "%.1f s after start" % (time.time() - t0))
check("READY: vocabulary, context, template ids", R["vocab"] > 1000 and R["ctx"] > 0 and R["max_gen"] > 0 and
      all(R[k] < R["vocab"] for k in ("im_start", "im_end", "user", "assistant", "nl")) and R["threads"] == 1,
      str({k: R[k] for k in ("vocab", "ctx", "max_gen", "im_start", "im_end", "user", "assistant", "nl", "nl2", "think")}))
segs = chat_segments(R, [("user", SHORT)])
w.send(gen(segs, max_tokens=32))
t1, d1, e1 = w.until_done()
check("GENERATE greedy: TOKENs then DONE", d1 is not None and len(t1) > 0 and d1[3] == len(t1) and d1[0] in (1, 2),
      "stop %s prompt %s gen %s" % (d1 and d1[0], d1 and d1[2], d1 and d1[3]))
check("TOKEN ids are tokens of the vocabulary", all(i < R["vocab"] for i, _ in t1))
txt1 = b"".join(b for _, b in t1)
w.send(gen(segs, max_tokens=32))
t2, d2, _ = w.until_done()
check("greedy: same bytes twice", b"".join(b for _, b in t2) == txt1, repr(txt1[:60]))
w.send(gen([seg_text(SHORT.encode(), 3)], max_tokens=32))
t3, d3, e3 = w.until_done()
check("one CHAT segment == the rendered template", b"".join(b for _, b in t3) == txt1 and d3[2] == d1[2], e3 and e3[1])
w.send(gen(chat_segments(R, [("system", "Be brief."), ("user", "Hi"), ("assistant", "Hello."), ("user", SHORT)]),
           max_tokens=8))
_, d4, e4 = w.until_done()
check("system + earlier turns: accepted", d4 is not None, e4 and e4[1])
w.send(gen(chat_segments(R, [("user", SHORT)], think=True), flags=RESET | SEED | THINK, max_tokens=8))
_, d5, e5 = w.until_done()
check("THINK with the think prompt: accepted", d5 is not None, e5 and e5[1])
w.send(gen(segs, max_tokens=0))
t6, d6, e6 = w.until_done()
check("max_tokens 0: prompt only, DONE stop 2, no TOKEN", d6 is not None and d6[0] == 2 and d6[3] == 0 and not t6 and d6[2] == d1[2],
      "prompt %s" % (d6 and d6[2]))
w.send(gen(segs, flags=RESET | SEED | WANT_PROMPT, max_tokens=32))
t7, d7, _ = w.until_done()
ids = list(w.prompt)
check("PROMPT: the prompt's ids first, the answer the same", len(ids) == d1[2] and b"".join(b for _, b in t7) == txt1)
w.send(gen([seg_tokens(ids)], max_tokens=32))
t8, d8, _ = w.until_done()
check("the ids as one TOKENS segment: the same answer", b"".join(b for _, b in t8) == txt1 and d8[2] == d1[2])
w.send(gen([seg_text(SHORT.encode())], max_tokens=4))
_, d9, e9 = w.until_done()
check("a raw TEXT prompt: served", d9 is not None and 0 < d9[2] < d1[2], e9 and e9[1])

# SCORE: one-token candidates, then the same first tokens in longer ones, two groups after a shared prefix
G, C = struct.pack("<II", 4, 0), struct.pack("<II", 5, 0)
a, b, c = t1[0][0], ids[-1], ids[0]


def score(parts):
    return frame(SCORE, struct.pack("<IIQ", 0, len(parts), 0) + b"".join(parts))


w.send(score([seg_tokens(ids), G, C, seg_tokens([a]), C, seg_tokens([b])]))
_, ds, es = w.until_done()
one = list(w.scored)
check("SCORE: two candidates, DONE stop 6", ds is not None and ds[0] == 6 and ds[2] == len(ids) and ds[3] == 2 and
      [x[:4] for x in one] == [(0, 0, 1, a), (0, 1, 1, b)], es and es[1])
check("SCORE: the greedy token is the likelier", one[0][4] <= 0 and one[0][4] >= one[1][4], str([x[4] for x in one]))
half = len(ids) // 2
w.send(score([seg_tokens(ids[:half]), G, seg_tokens(ids[half:]), C, seg_tokens([a]), C, seg_tokens([a, b]), C, seg_tokens([a, c]),
              G, seg_tokens(ids[half:]), C, seg_tokens([a, b]), C, seg_tokens([b])]))
_, ds, es = w.until_done()
two = {x[:2]: x[4] for x in w.scored}
check("SCORE: longer candidates, two groups, the prefix read again: the same numbers",
      ds is not None and len(two) == 5 and two[0, 0] == one[0][4] and two[0, 1] == two[1, 0] and two[0, 1] < two[0, 0] and
      two[0, 2] < two[0, 0], (es and es[1]) or str(two))
check("SCORE: ids read: the prefix once, each group, each further id", ds is not None and
      ds[2] == len(ids) + (len(ids) - half) + 3, str(ds and ds[2]))

# refusals: ERROR 5 with the reason, the worker serves on
refusals = [
    ("LOGPROBS of 21", gen(segs, flags=RESET | SEED | LOGPROBS, topn=21), 5, ""),
    ("BIAS over 100", gen(segs, flags=RESET | SEED | BIAS, extra=struct.pack("<IIf", 1, 5, 100.5)), 5, ""),
    ("GRAMMAR: a schema out of the subset", gen(segs, flags=RESET | SEED | GRAMMAR, extra=struct.pack("<II", 2, 7) + b'{"x":1}'), 14, "unsupported keyword"),
    ("SCORE without a group", frame(SCORE, struct.pack("<IIQ", 0, 1, 0) + seg_tokens([1])), 6, ""),
    ("SCORE with an empty candidate", score([seg_tokens([1]), G, C]), 9, ""),
    ("SCORE with a MARK", score([seg_tokens([1]), G, struct.pack("<II", 6, 0)]), 6, ""),
    ("POINT", frame(POINT, struct.pack("<IIQ", 0, 1, 0) + seg_tokens([1])), 5, "embedding model"),
    ("SPEC", frame(SPEC, b"\0" * 16), 5, "SPEC"),
    ("GENERATE without RESET (no --slots needed? slots on: accepted)", None, None, None),
    ("empty prompt", gen([seg_tokens([])]), 9, ""),
    ("temperature > 0 without SEED", gen(segs, flags=RESET, temp=0.8), 5, "seed"),
    ("token id >= vocabulary", gen([seg_tokens([R["vocab"]])]), 7, ""),
    ("flags: unknown bit", gen(segs, flags=RESET | SEED | 128), 5, ""),
    ("max_tokens 8193", gen(segs, max_tokens=8193), 5, ""),
    ("temperature NaN", gen(segs, temp=float("nan")), 5, ""),
    ("top_p 0", gen(segs, top_p=0.0), 5, ""),
    ("top_n without LOGPROBS", gen(segs, topn=3), 5, ""),
    ("no segments", gen([], nseg=0), 6, ""),
    ("bytes after the last segment", gen(segs, extra=b"\0\0\0\0"), 6, ""),
    ("segment kind 4 (GROUP) in a GENERATE", gen(segs + [struct.pack("<II", 4, 0)]), 6, ""),
    ("unknown frame type 0x09", frame(9, b""), 4, ""),
    ("slot 1 (one slot)", frame(GEN, b"\0" * 32, slot=1), 1, ""),
    ("CANCEL with a payload", frame(CANCEL, b"x"), 1, ""),
]
for name, fr, code, word in refusals:
    if fr is None:
        continue
    w.send(fr)
    toks, d, e = w.until_done()
    check("refused: %s -> ERROR %d" % (name, code), e is not None and e[0] == code and not toks and word.lower() in e[1].lower(),
          e and ("%d %s" % e)[:80])
w.send(frame(CANCEL))                   # idle: ignored
w.send(gen(segs, max_tokens=32))
t7, d7, _ = w.until_done()
check("CANCEL while idle is ignored; next request as before", b"".join(b for _, b in t7) == txt1)

# sampling
s = [None] * 3
for i, seed in enumerate((42, 42, 43)):
    w.send(gen(segs, max_tokens=24, temp=0.8, top_p=0.95, seed=seed))
    toks, d, e = w.until_done()
    s[i] = (b"".join(b for _, b in toks), e)
check("sampling: seed 42 twice the same", s[0][0] == s[1][0] and not s[0][1], repr(s[0][0][:50]))
check("sampling: seed 43 differs", s[0][0] != s[2][0])

# the host's choice over the GPU's logits: without a bias or a schema it is the GPU's own; log-probabilities, a bias, a schema
w.send(gen(segs, max_tokens=32, flags=RESET | SEED | LOGPROBS, topn=5))
toks, d, e = w.until_done()
check("LOGPROBS: the answer without them, a token's own the first of its list, in falling order", b"".join(b for _, b in toks) == txt1 and len(w.lps) == len(toks)
      and all(top[0] == (i, own) and [x for _, x in top] == sorted((x for _, x in top), reverse=True) for (i, _), (own, top) in zip(toks, w.lps)),
      str(w.lps[:1])[:80])
w.send(gen(segs, max_tokens=32, flags=RESET | SEED | BIAS, extra=struct.pack("<IIf", 1, 5, 0.0)))
toks, d, e = w.until_done()
check("BIAS of 0: the answer without it", b"".join(b for _, b in toks) == txt1)
w.send(gen(segs, max_tokens=4, flags=RESET | SEED | BIAS, extra=struct.pack("<IIf", 1, 4242, 100.0)))
toks, d, e = w.until_done()
check("BIAS of 100 on id 4242: every token", [i for i, _ in toks] == [4242] * 4, str(toks)[:80])
schema = json.dumps({"type": "object", "properties": {"city": {"type": "string", "maxLength": 20}, "big": {"type": "boolean"}, "size": {"enum": ["S", "M", "L"]}},
                     "required": ["city", "big", "size"], "additionalProperties": False}).encode()
for what, temp in (("greedy", 0.0), ("sampled", 0.9)):
    w.send(gen(segs, max_tokens=200, temp=temp, flags=RESET | SEED | GRAMMAR | LOGPROBS, topn=2, extra=struct.pack("<II", 2, len(schema)) + schema))
    toks, d, e = w.until_done()
    text = b"".join(b for _, b in toks)
    try:
        v = json.loads(text)
    except ValueError:
        v = {}
    check("GRAMMAR, %s: a value of the schema" % what, d is not None and d[0] == 1 and list(v) == ["city", "big", "size"] and v["size"] in "SML" and len(w.lps) == len(toks), repr(text[:80]))
w.send(gen(segs, max_tokens=32))
toks, d, e = w.until_done()
check("after them: the same answer", b"".join(b for _, b in toks) == txt1 and not w.lps)

# cancel between tokens
w.send(gen(segs, max_tokens=400))
n = 0
while n < 3:
    t, _, p = w.read()
    assert t == TOKEN
    n += 1
w.send(frame(CANCEL))
toks, d, e = w.until_done()
check("CANCEL between tokens: DONE stop 4", d is not None and d[0] == 4 and d[3] == n + len(toks) and d[3] < 400,
      "after %d tokens" % (d and d[3]))
# cancel with the prompt
long_text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "README.md")).read()[:6000]
w.send(gen(chat_segments(R, [("user", long_text)]), max_tokens=400) + frame(CANCEL))
toks, d, e = w.until_done()
check("CANCEL sent with a long prompt: DONE stop 4, at most 1 token", d is not None and d[0] == 4 and d[3] <= 1,
      "prompt %s, tokens %s, flags %s" % (d and d[2], d and d[3], d and d[1]))
w.send(gen(segs, max_tokens=32))
t8, _, _ = w.until_done()
check("after the cancels: the same answer", b"".join(b for _, b in t8) == txt1)
# EOF during a request: DONE stop 4, exit 0
w.send(gen(segs, max_tokens=400))
t, _, _ = w.read()
w.p.stdin.close()
toks, d, e = w.until_done()
rc = w.close()
check("EOF during a request: DONE stop 4, exit 0", d is not None and d[0] == 4 and rc == 0, "rc %s" % rc)

# ---- fatal errors: each ends the worker (exit 5)
def fatal(name, data, code, during=False):
    w = W()
    R2 = ready_info(w.ready)
    s2 = chat_segments(R2, [("user", SHORT)])
    if during:
        w.send(gen(s2, max_tokens=400))
        w.read()
        w.send(data)
        toks, d, e = w.until_done()
        ok = d is not None and d[0] == 5
        t, _, p = w.read()
        e = (struct.unpack_from("<I", p)[0], p[8:].decode()) if t == ERROR else None
    else:
        w.send(data)
        try:
            w.p.stdin.close()
        except Exception:
            pass
        t, _, p = w.read()
        ok = True
        e = (struct.unpack_from("<I", p)[0], p[8:].decode()) if t == ERROR else None
    rc = w.close()
    check("fatal: %s -> ERROR %d, exit 5" % (name, code), ok and e is not None and e[0] == code and rc == 5, "rc %s %s" % (rc, e))


if not QUICK:
    fatal("version 2", frame(GEN, b"\0" * 32, ver=2), 2)
    fatal("frame over 1 MiB", struct.pack("<IBBH", (1 << 20) + 1, 1, GEN, 0), 3)
    fatal("truncated frame", struct.pack("<IBBH", 100, 1, GEN, 0) + b"\0" * 10, 11)
    fatal("a GENERATE during a request", gen([seg_text(b"x", 3)]), 10, during=True)

# ---- EOF idle, -c
w = W(("-c", "64", "--fast"))
R3 = ready_info(w.ready)
check("-c 64: READY context 64, 36 or 76 bytes (no --slots)", R3["ctx"] == 64 and len(w.ready) in (36, 76))
check("-c 64: READY max_gen as the CPU engines'", R3["max_gen"] == 8192, R3["max_gen"])
s3 = chat_segments(R3, [("user", SHORT)])
w.send(gen(s3, max_tokens=60))
_, d, e = w.until_done()
check("-c 64: max_tokens over it: DONE stop 3 when it is full", d is not None and d[0] == 3 and d[2] + d[3] == 65, d or e)
w.send(gen(s3, max_tokens=8))
_, d, e = w.until_done()
check("-c 64: one that fits is served", d is not None, e and e[1])
w.send(gen(s3, flags=SEED, max_tokens=8))
_, d, e = w.until_done()
check("without --slots: GENERATE without RESET -> ERROR 5", e is not None and e[0] == 5 and "RESET" in e[1], e and e[1])
rc = w.close()
check("EOF at a frame boundary: exit 0", rc == 0, "rc %s" % rc)

# ---- mutated frames: exit 0 or 5, never a signal, every response well formed
if not QUICK:
    rnd = random.Random(7)
    w, deaths, sent = W(), 0, 0
    R4 = ready_info(w.ready)
    base = gen(chat_segments(R4, [("user", "Hi")]), max_tokens=2)
    for i in range(60):
        b = bytearray(base)
        for _ in range(rnd.randint(1, 4)):
            k = rnd.randrange(len(b))
            b[k] = rnd.randrange(256) if k >= 8 else b[k]
        if rnd.random() < 0.3:
            b = b[:8] + b[8:rnd.randint(9, len(b))]
            b[0:4] = struct.pack("<I", len(b) - 8)
        try:
            w.send(bytes(b))
            sent += 1
            toks, d, e = w.until_done()
        except (BrokenPipeError, TimeoutError, AssertionError, struct.error):
            rc = w.close()
            if rc not in (0, 5):
                check("mutated frame %d: exit %s" % (i, rc), False)
            deaths += 1
            w = W()
    rc = w.close()
    check("mutated frames: %d sent, the worker restarted %d times, never by a signal" % (sent, deaths), rc == 0)

print("failed:", fails)
sys.exit(1 if fails else 0)
