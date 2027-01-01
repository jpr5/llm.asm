#!/usr/bin/env python3
"""together_test.py -- requests that run at the same time, or one after the other, on every small model there is: nothing of one
gets into another.

  together_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB[,GLOB]] [--modes "--exact --fast"] [--run RUNNER] [--jobs N]
                   [--rounds N] [--seed S] [--guess N] [--guess-layer N] [--vary]   (make test-together)

--guess, --guess-layer: the engine always checks so many guesses.  In exact mode every answer has to be the one of an engine that makes none.
--vary: how long the prompts and the answers are goes by the seed, too, so that a run meets the positions where an engine goes another way.

What a request gives by itself, as the first one of an engine of its own without slots, is what it has to give in an engine with four
slots (as the server starts it), where others run beside it, came before it, or were cancelled in their prompt or while they wrote:
every token, the 20 likeliest beside it with their probabilities, scores, vectors, and how it ended. A cancelled one has to have
begun as it does by itself. Where the model has one slot, the requests come one after the other. (In fast mode what it has to give is what
it gives by itself in an engine with four slots: that one may read a prompt with other arithmetic than one without.)

The requests: prompts of 1 to 150 tokens, some that begin alike, greedy and sampled, with a bias, held to JSON and to a schema, calls of a
function (where the small model's vocabulary has the tokens), SCORE and POINT; with owners, where the engine keeps prompts (READY),
one of them a prompt_cache_key. And then a chat with a key whose messages end beside the places where the reading of a prompt is cut.

The models are those of models_test.py: every family, the weight types, caches in f32, f16 and q8. A family whose state isn't a slot's
own must have one slot. Prints how many each model has. python3 and numpy."""
import argparse
import concurrent.futures as cf
import fnmatch
import os
import queue
import random
import shutil
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import gen_gguf  # noqa: E402
import jgram_ref  # noqa: E402
import models_test as mt  # noqa: E402
import worker_test as wt  # noqa: E402
from slots_test import SlotWorker  # noqa: E402

F_OWNER, F_KEYED, FEAT_KEEPS, FEAT_KEYED = 128, 256, 2, 32
for at, more in ((151657, gen_gguf.SPECIALS), (248058, gen_gguf.SPECIALS35)):  # Qwen's vocabularies get the tokens around a call, too
    more.update({at: b"<tool_call>", at + 1: b"</tool_call>"})
TOOL = [(b"f", b'{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}', 1)]
FORMS = {"qwen3": jgram_ref.form_qwen3, "qwen35": lambda *a: jgram_ref.form_xml(*a, "qwen35"), "harmony": jgram_ref.form_harmony,
         "gemma": jgram_ref.form_gemma, "muse": jgram_ref.form_muse}
SCHEMA = b'{"type":"object","properties":{"a":{"type":"integer"},"b":{"enum":["x","yz"]}},"required":["a","b"],"additionalProperties":false}'


class Cfg:
    kernel, timeout = "", 300

    def __init__(self, a, exe, mode, folder, cpus):
        self.bin, self.run, self.engine_args, self.models = exe, cpus + a.run.split(), mode, folder


def requests(tokens, rnd, long, eos, vary=False):
    ids = lambda n: [rnd.randrange(tokens) for _ in range(n)]
    seg = wt.seg_tokens
    gen = lambda p, **kw: (wt.T_GENERATE, wt.generate_payload([seg(p)], **dict(dict(max_tokens=rnd.randrange(1, 40) if vary else 6, top_n=20), **kw)))
    start = ids(140)  # as long as what an engine keeps, and more; and a message's end in it, for the owner that is a key
    start[60] = eos if eos < tokens else start[60]
    out = [gen(ids(n)) for n in ([rnd.randrange(1, 40), rnd.randrange(1, 40), rnd.randrange(1, 150), rnd.randrange(1, 150)] if vary else (1, 2, 33, 97))] + [gen(start + ids(n)) for n in (1, 10)]
    if long:
        out.append(gen(ids(long)))
    out += [gen(ids(7), temp=0.9, seed=11, max_tokens=12), gen(ids(5), temp=1.3, top_p=0.8, seed=12),
            gen(ids(9), bias=[(t, 3.5) for t in ids(4)]),
            gen(ids(6), grammar=(1, b""), max_tokens=10), gen(ids(6), grammar=(2, SCHEMA), max_tokens=10, temp=0.8, seed=13),
            (wt.T_SCORE, wt.score_payload([seg(ids(20))], [([seg(ids(3))], [[seg(ids(1))], [seg(ids(2))], [seg(ids(3))]]), ([seg(ids(1))], [[seg(ids(1))], [seg(ids(1))]])])),
            (wt.T_POINT, wt.point_payload([seg(ids(11))], [[[seg(ids(2))], [seg(ids(1))]], [[seg(ids(4))]]]))]
    # a function that has to be called, in every model's way of writing calls: an engine takes those whose tokens it has
    out += [gen(ids(6), grammar=(3, f(TOOL, "required", False, False)), max_tokens=24) for f in FORMS.values()]
    return out


def end(t, p):
    """what DONE or ERROR says, but for the times and the position"""
    if t == wt.T_ERROR:
        return "error", struct.unpack("<I", p[:4])[0], 0, 0
    w = struct.unpack_from("<4I", p)
    return "done", w[0], w[2], w[3]


def alone(cfg, path, req, slots=None):
    """-> what it gives, how it ends, and the length of READY"""
    w = SlotWorker(cfg, path, slots)
    w.send(wt.frame(*req))
    raw = b""
    while True:
        f = w.read()
        if f is None:
            return raw, ("the engine ended", w.p.wait(), 0, 0), len(w.ready)
        t, _, p = f
        if t in (wt.T_DONE, wt.T_ERROR):
            w.stop()
            return raw, end(t, p), len(w.ready)
        raw += bytes([t]) + p


def pieces(w, cfg, path, ids, eos, rnd):
    """a chat with a key goes on from any token, but its answers are those of a prompt read whole, whose pieces are cut elsewhere: ends
    of a last message beside those cuts.  In fast mode an engine goes on behind its own answer, too, whose tokens it computed one at a time
    (server/README.md, "The next message of a chat"): such a prompt has other bytes by right, so "the one after" never begins with it there"""
    cold, wrong = SlotWorker(cfg, path, 4), []
    for at in (1, 2, 3, 126, 127, 128, 129, 130, 255, 256, 257, 258):
        head = ids(at - 1) + [eos]
        more = ids(rnd.choice((1, 1, 2, 3, 4, 129)))
        for what, start, n in (("first", head, 3), ("next", head + more, 0), ("the one after", head + more, 5)):
            tail, got = ids(n), []
            while n == 5 and "--fast" in cfg.engine_args and tail[:1] == wrote[:1]:
                tail = ids(n)
            p, wrote = start + tail, []         # (what the keeping engine writes)
            for x, owner in ((w, F_OWNER | F_KEYED), (cold, 0)):
                raw = b""
                kind, body = wt.T_GENERATE, wt.generate_payload([wt.seg_tokens(p)], max_tokens=2, top_n=20)
                if owner:
                    body = struct.pack("<I", struct.unpack_from("<I", body)[0] | owner) + body[4:] + b"k" * 32
                x.send(wt.frame(kind, body))
                while True:
                    t, _, b = x.read()
                    if t in (wt.T_DONE, wt.T_ERROR):
                        break
                    raw += bytes([t]) + b
                    if owner and t == wt.T_TOKEN:
                        wrote.append(struct.unpack_from("<I", b)[0])
                got.append((raw, end(t, b)))
            if got[0] != got[1]:
                wrong.append((at, len(more), what, "not the answer of the prompt read whole"))
    cold.stop()
    return wrong


class Fence:
    """an engine built with BUF_FENCE has 256 bytes before each of its buffers that nobody may write (make test-fence)"""

    def __init__(self, w, exe, q35):
        self.pid = w.p.pid
        at = {x.split()[2]: int(x.split()[0], 16) for x in subprocess.run(["nm", exe], capture_output=True, text=True, check=True).stdout.splitlines() if len(x.split()) == 3}
        a64 = os.uname().machine == "aarch64"
        text = open(os.path.join(HERE, "..", "..", "aarch64" if a64 else "shared", "constants.inc")).read()
        fields, now = {}, []  # (x86-64: where Qwen3.5's own engine has a buffer in g_ctx, the other one has something else)
        for line in text.splitlines():
            if line.startswith("%if"):
                now.append({"%ifdef QWEN35": q35, "%ifndef QWEN35": not q35}.get(line.strip()))
            elif line.startswith("%else") and now[-1] is not None:
                now[-1] = not now[-1]
            elif line.startswith("%endif"):
                now.pop()
            m = re.match(r"(?:%define|\.equ)\s+(CTX_BUF_\w+),?\s+(\d+)", line)
            if m and False not in now:
                fields[m[1]] = int(m[2])
        self.gaps = {}
        for n, off in fields.items():
            p = struct.unpack("<Q", self.read(at["g_ctx"] + off, 8))[0]
            b = p and n not in ("CTX_BUF_K", "CTX_BUF_V", "CTX_BUF_UP", "CTX_BUF_DN_CONV") and self.read(p - 256, 256)  # (one with the buffer before)
            if b and not any(b):
                self.gaps[n] = p - 256

    def read(self, at, n):
        with open("/proc/%d/mem" % self.pid, "rb", 0) as f:
            try:
                f.seek(at)
                return f.read(n)
            except OSError:
                return b""

    def broken(self):
        return ["something wrote before %s: %d bytes" % (n, sum(map(bool, self.read(p, 256)))) for n, p in self.gaps.items() if any(self.read(p, 256))]


def pairs(jobs):
    """a pair of CPUs for each job, as a command before the engine's.  On x86-64 an engine takes the first ones that it may use for its
    two threads: without this all engines of all jobs share those two, and the other CPUs do nothing"""
    out, cpus = queue.Queue(), sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    at = random.SystemRandom().randrange(len(cpus) or 1)  # (somewhere else than another run of this test beside it)
    for i in range(jobs):
        two = {cpus[(at + 2 * i + k) % len(cpus)] for k in (0, 1)} if len(cpus) > 1 and shutil.which("taskset") else ()
        out.put(["taskset", "-c", ",".join(map(str, sorted(two)))] if two else [])
    return out


def on_its_own(a, name, folder, cpus):
    mine = cpus.get()
    try:
        return one(a, name, folder, mine)
    finally:
        cpus.put(mine)


def one(a, name, folder, cpus):
    c = mt.CASES[name]
    path, exe = os.path.join(folder, name + ".gguf"), a.bin35 if c["q35"] and a.bin35 else a.bin
    files = c["build"]()
    for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        with open(path + tail, "wb") as f:
            f.write(b)
    g = mt.ref.ga.GGUF(path)
    ctx = 1024 if "rope_factors_long.weight" in g.tensors else min(c["ctx"], 1024)  # (Phi-3's file without them takes no more than its original context)
    said, bad, slots, fenced = [], 0, None, []
    # (Qwen's own build keeps a file's 4 to 6 bits in one more mode, the output matrix, too; the other build's exact mode reads such rows)
    for mode in a.modes.split() + (["--fast-native"] if exe == a.bin35 and "--fast" in a.modes else []):
        rnd = random.Random("%s %s %d" % (name, mode, a.seed))
        kv = ["--kv", mt.KV[c["kv"]]]
        guess = [x for n, v in (("--guess", a.guess), ("--guess-layer", a.guess_layer)) if v is not None for x in (n, str(v))]
        args = " ".join([mode, "-c", str(ctx)] + kv + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []))
        cfg = Cfg(a, exe, " ".join([args] + guess), folder, cpus)
        still = Cfg(a, exe, args + " --guess off", folder, cpus) if guess and "--fast" not in mode else cfg
        reqs = requests(len(g.kv["tokenizer.ggml.tokens"]), rnd, 530 if rnd.random() < 0.3 else 0, g.kv.get("tokenizer.ggml.eos_token_id", 1 << 31), a.vary)
        plain = wt.ready_size(alone(cfg, path, reqs[0])[2])                             # READY's length without slots
        want = [alone(still, path, r, 4 if "--fast" in mode else None) for r in reqs]
        # what an engine refuses by itself (a grammar on a vocabulary without the letters) is compared too
        taken = sum(w[1][0] == "done" for w in want)
        calls = "/".join(n for n, x in zip(FORMS, want[-len(FORMS):]) if x[1][0] == "done")
        w = SlotWorker(cfg, path, 4)
        words = struct.unpack("<%dI" % ((len(w.ready) - plain) // 4), w.ready[plain:])  # the slots, and what else it can
        assert len(words) in (1, 2) and 1 <= words[0] <= 4, "READY says %r of its slots" % (words,)
        slots, keeps, keyed = words[0], len(words) > 1 and words[1] & FEAT_KEEPS, len(words) > 1 and words[1] & FEAT_KEYED
        fence = Fence(w, exe, exe == a.bin35) if a.fence else None
        jobs = [(i, rnd.random() < 0.25, rnd.randrange(4)) for i in list(range(len(reqs))) * a.rounds]
        rnd.shuffle(jobs)
        busy, wrong, total, cancelled = {}, ["request %d by itself: %s, status %d" % (i, *x[1][:2]) for i, x in enumerate(want) if x[1][0] == "the engine ended"], len(jobs), 0

        def fill():
            for s in range(slots):
                if s not in busy and jobs:
                    i, cancel, owner = jobs.pop()
                    kind, p = reqs[i]
                    if keeps and kind == wt.T_GENERATE and owner:
                        p = struct.pack("<I", struct.unpack_from("<I", p)[0] | F_OWNER | (F_KEYED if keyed and owner == 3 else 0)) + p[4:] + bytes([owner]) * 32
                    busy[s] = [i, b"", rnd.choice((0, 0, 1, 2, 5)) if cancel else None, False]
                    w.send(wt.frame(kind, p, reserved=s))
                    if busy[s][2] == 0:
                        w.send(wt.frame(wt.T_CANCEL, reserved=s))
                        busy[s][3] = True
        fill()
        while busy:
            f = w.read()
            if f is None:
                wrong.append("the engine ended: status %s" % w.p.wait())
                break
            t, s, p = f
            b = busy[s]
            if t in (wt.T_DONE, wt.T_ERROR):
                e, full = end(t, p), want[b[0]]
                if e[:2] == ("done", wt.S_CANCEL):
                    cancelled += 1
                    if not b[3] or not full[0].startswith(b[1]):
                        wrong.append((b[0], "cancelled, and it hadn't begun as it does alone"))
                elif (b[1], e) != full[:2]:
                    wrong.append((b[0], e, full[1], "the same tokens" if b[1] == full[0] else "other tokens"))
                del busy[s]
                fill()
                continue
            b[1] += bytes([t]) + p
            if b[2] and not b[3] and t == wt.T_TOKEN:
                b[2] -= 1
                if b[2] == 0:
                    b[3] = True
                    w.send(wt.frame(wt.T_CANCEL, reserved=s))
        if fence and w.p.poll() is None:
            wrong += fence.broken()
            fenced.append(len(fence.gaps))
        if keyed and not wrong:
            n = len(g.kv["tokenizer.ggml.tokens"])
            eos = g.kv.get("tokenizer.ggml.eos_token_id", n)
            wrong = pieces(w, cfg, path, lambda k: [x if x != eos else 0 for x in (rnd.randrange(n) for _ in range(k))], eos, rnd) if eos < n else []
        if not wrong:
            w.stop()
        else:
            w.p.kill()
        bad += bool(wrong) or taken < 8
        said.append("%s %-22s %-14s %d slot%s%s: %d requests of %d kinds (%d taken, calls: %s), %d cancelled%s" % (
            "FAIL" if wrong or taken < 8 else "ok  ", name, mode, slots, "s" if slots > 1 else "", ", keeps prompts" if keeps else "", total, len(reqs), taken, calls or "none", cancelled,
            "; %d wrong: %s" % (len(wrong), str(wrong[:3])[:400]) if wrong else ""))
    for tail in ("", ".ple"):
        if os.path.exists(path + tail):
            os.unlink(path + tail)
    if a.fence and (not fenced or min(fenced) < 8):
        bad += 1
        said.append("FAIL %s: only %s fences" % (name, fenced))
    return "\n".join(said), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--only", default="*")
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--run", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--guess", type=int)
    ap.add_argument("--guess-layer", type=int)
    ap.add_argument("--vary", action="store_true")
    ap.add_argument("--fence", action="store_true", help="the engine is one with BUF_FENCE and its names")
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    names = [n for n in mt.CASES if any(fnmatch.fnmatch(n, x) for x in a.only.split(","))]
    bad, cpus = 0, pairs(a.jobs)
    with tempfile.TemporaryDirectory() as folder, cf.ThreadPoolExecutor(a.jobs) as pool:
        for f in [pool.submit(on_its_own, a, n, folder, cpus) for n in names]:
            text, b = f.result()
            bad += b
            print(text, flush=True)
    print("together_test: %s, %d models" % ("FAIL, %d" % bad if bad else "ok", len(names)))
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main())
