#!/usr/bin/env python3
"""together_test.py -- requests that run at the same time, or one after the other, on every small model there is: nothing of one
gets into another.

  together_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB] [--modes "--exact --fast"] [--run RUNNER] [--jobs N]
                   [--rounds N] [--seed S]                                  (make test-together)

What a request gives by itself, as the first one of an engine of its own without slots, is what it has to give in an engine with four
slots (as the server starts it), where others run beside it, came before it, or were cancelled in their prompt or while they wrote:
every token, the 20 likeliest beside it with their probabilities, scores, vectors, and how it ended. A cancelled one has to have
begun as it does by itself. Where the model has one slot, the requests come one after the other.

The requests: prompts of 1 to 150 tokens, some that begin alike, greedy and sampled, with a bias, held to JSON and to a schema, calls of a
function (where the small model's vocabulary has the tokens), SCORE and POINT; with owners, where the engine keeps prompts (READY).

The models are those of models_test.py: every family, the weight types, caches in f32, f16 and q8. A family whose state isn't a slot's
own must have one slot. Prints how many each model has. python3 and numpy."""
import argparse
import concurrent.futures as cf
import fnmatch
import os
import random
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import gen_gguf  # noqa: E402
import jgram_ref  # noqa: E402
import models_test as mt  # noqa: E402
import worker_test as wt  # noqa: E402
from slots_test import SlotWorker  # noqa: E402

F_OWNER, FEAT_KEEPS = 128, 2
for at, more in ((151657, gen_gguf.SPECIALS), (248058, gen_gguf.SPECIALS35)):  # Qwen's vocabularies get the tokens around a call, too
    more.update({at: b"<tool_call>", at + 1: b"</tool_call>"})
TOOL = [(b"f", b'{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}', 1)]
FORMS = {"qwen3": jgram_ref.form_qwen3, "qwen35": lambda *a: jgram_ref.form_xml(*a, "qwen35"), "harmony": jgram_ref.form_harmony,
         "gemma": jgram_ref.form_gemma, "muse": jgram_ref.form_muse}
SCHEMA = b'{"type":"object","properties":{"a":{"type":"integer"},"b":{"enum":["x","yz"]}},"required":["a","b"],"additionalProperties":false}'


class Cfg:
    kernel, timeout = "", 300

    def __init__(self, a, exe, mode, folder):
        self.bin, self.run, self.engine_args, self.models = exe, a.run.split(), mode, folder


def requests(tokens, rnd, long):
    ids = lambda n: [rnd.randrange(tokens) for _ in range(n)]
    seg = wt.seg_tokens
    gen = lambda p, **kw: (wt.T_GENERATE, wt.generate_payload([seg(p)], **dict(dict(max_tokens=6, top_n=20), **kw)))
    start = ids(140)  # as long as what an engine keeps, and more
    out = [gen(ids(n)) for n in (1, 2, 33, 97)] + [gen(start + ids(n)) for n in (1, 10)]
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


def alone(cfg, path, req):
    """-> what it gives, how it ends, and the length of a READY without slots"""
    w = SlotWorker(cfg, path)
    w.send(wt.frame(*req))
    raw = b""
    while True:
        t, _, p = w.read()
        if t in (wt.T_DONE, wt.T_ERROR):
            w.stop()
            return raw, end(t, p), len(w.ready)
        raw += bytes([t]) + p


def one(a, name, folder):
    c = mt.CASES[name]
    path, exe = os.path.join(folder, name + ".gguf"), a.bin35 if c["q35"] and a.bin35 else a.bin
    files = c["build"]()
    for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        with open(path + tail, "wb") as f:
            f.write(b)
    g = mt.ref.ga.GGUF(path)
    said, bad, slots = [], 0, None
    for mode in a.modes.split():
        rnd = random.Random("%s %s %d" % (name, mode, a.seed))
        kv = ["--kv", mt.KV[c["kv"]]]
        cfg = Cfg(a, exe, " ".join([mode, "-c", "1024"] + kv + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else [])), folder)
        reqs = requests(len(g.kv["tokenizer.ggml.tokens"]), rnd, 530 if rnd.random() < 0.3 else 0)
        want = [alone(cfg, path, r) for r in reqs]
        # what an engine refuses by itself (a grammar on a vocabulary without the letters) is compared too
        taken = sum(w[1][0] == "done" for w in want)
        calls = "/".join(n for n, x in zip(FORMS, want[-len(FORMS):]) if x[1][0] == "done")
        w = SlotWorker(cfg, path, 4)
        words = struct.unpack("<%dI" % ((len(w.ready) - want[0][2]) // 4), w.ready[want[0][2]:])  # the slots, and what else it can
        assert len(words) in (1, 2) and 1 <= words[0] <= 4, "READY says %r of its slots" % (words,)
        slots, keeps = words[0], len(words) > 1 and words[1] & FEAT_KEEPS
        jobs = [(i, rnd.random() < 0.25, rnd.randrange(4)) for i in list(range(len(reqs))) * a.rounds]
        rnd.shuffle(jobs)
        busy, wrong, total, cancelled = {}, [], len(jobs), 0

        def fill():
            for s in range(slots):
                if s not in busy and jobs:
                    i, cancel, owner = jobs.pop()
                    kind, p = reqs[i]
                    if keeps and kind == wt.T_GENERATE and owner:
                        p = struct.pack("<I", struct.unpack_from("<I", p)[0] | F_OWNER) + p[4:] + bytes([owner]) * 32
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
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    names = [n for n in mt.CASES if fnmatch.fnmatch(n, a.only)]
    bad = 0
    with tempfile.TemporaryDirectory() as folder, cf.ThreadPoolExecutor(a.jobs) as pool:
        for f in [pool.submit(one, a, n, folder) for n in names]:
            text, b = f.result()
            bad += b
            print(text, flush=True)
    print("together_test: %s, %d models" % ("FAIL, %d" % bad if bad else "ok", len(names)))
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main())
