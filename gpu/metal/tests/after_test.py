#!/usr/bin/env python3
"""after_test.py --metal TIE_METAL [--guard TIE_METAL_GUARD] [--only GLOB] [--modes "--exact --fast"] [--rounds N] [--seed S]
-- requests one after the other on a Mac's GPU: nothing of one gets into another.

What a request gives as the first one of an engine of its own is what it has to give after others, some of them cancelled
in their prompt or while they wrote: every token, every score to its last bit, and how it ended. The models are those of
tests/exact/models_test.py that tie-metal takes: every family of its, its weight types, long prompts too.

  --guard   the same requests on the engine of scripts/metal/build.sh guard: every buffer that a request writes is filled
            before it, with numbers and then with NaN, so what is read before it is written shows; and no launch touches
            memory that it wasn't given (gpu/metal/tests/ranges.py)
  --validate  instead: each model's requests with Metal's own checks on, of the calls (MTL_DEBUG_LAYER) and of what the kernels
            touch (MTL_SHADER_VALIDATION), an engine each: together they take more threadgroup memory than ke_map leaves
  --planted   with --guard, the test's own: a table that every request reads is written over, too: that has to be found
  lost      with --guard: Metal gives no command buffer or no encoder, says that one failed, or a pass's launches aren't made and
            nobody says so, at every pass of a few requests in turn: what is answered is what the request gets alone, up to
            where the engine ends or says that it has no number.  Never a token or a score of the request before
  late      a step that was queued behind an answer's last token isn't finite: the next request is as ever

Needs a GPU that runs the kernels, python3 with numpy."""
import argparse
import fnmatch
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [HERE, os.path.join(ROOT, "tests", "exact"), os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "scripts")]
import models_test as mt  # noqa: E402
import ranges  # noqa: E402
import steps_test as S  # noqa: E402
import worker_test as W  # noqa: E402

REFUSED = 78
END = 151645                                    # Qwen3's <|im_end|>
NAN = "7fc17fc1"
CTX = 1024


class Engine:
    def __init__(self, exe, path, mode, env=None, ctx=CTX, more=()):
        self.err = tempfile.TemporaryFile()
        ple = ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []
        self.p = subprocess.Popen([exe, "-m", path, "-c", str(ctx), mode] + ple + list(more) + ["--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, env=dict(os.environ, **(env or {})))
        t, self.ready = self.read()
        if t != W.T_READY:
            self.ready = None

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, b""
        n, _, t, _ = struct.unpack("<IBBH", h)
        return t, self.p.stdout.read(n)

    def ask(self, req, cancel=None):
        """-> (its frames' bytes, how it ended); cancel: after so many tokens or scores"""
        self.p.stdin.write(W.frame(*req) + (W.frame(W.T_CANCEL, b"") if cancel == 0 else b""))
        self.p.stdin.flush()
        raw, n = b"", 0
        while True:
            t, p = self.read()
            if t is None:
                return raw, ("gone", self.p.wait())
            if t == W.T_ERROR:
                return raw, ("error", struct.unpack_from("<I", p)[0])
            if t == W.T_DONE:
                w = struct.unpack_from("<4I", p)
                return raw, ("done", w[0], w[2], w[3])
            raw += bytes([t]) + p
            n += 1
            if cancel and n == cancel:
                self.p.stdin.write(W.frame(W.T_CANCEL, b""))
                self.p.stdin.flush()

    def why(self):
        self.err.seek(0)
        return self.err.read().decode(errors="replace").strip().split("\n")

    def stop(self):
        self.p.stdin.close()
        return self.p.wait(60)


def requests(tokens, ctx, rnd, few):
    ids = lambda n: [rnd.randrange(min(tokens, 1000)) for _ in range(n)]
    seg = W.seg_tokens
    gen = lambda p, **kw: (W.T_GENERATE, W.generate_payload([seg(p)], **dict(dict(max_tokens=5), **kw)))
    score = lambda pre, groups: (W.T_SCORE, W.score_payload([seg(pre)] if pre else [], [([seg(own)] if own else [], [[seg(c)] for c in cands]) for own, cands in groups]))
    out = [gen(ids(n)) for n in ((1, 40) if few else (1, 2, 33, 97, min(530, ctx - 12)))] + [gen(ids(7), temp=0.9, seed=11, max_tokens=9)]
    out += [score(ids(20), [(ids(3), [ids(1), ids(2), ids(3)]), (ids(1), [ids(1), ids(4)])]), score(ids(70), [([], [ids(1), ids(2)])]),
            score([], [(ids(5), [ids(2)]), (ids(35), [ids(1), ids(1)])])]
    return out if few else out + [gen(ids(64), max_tokens=20), score(ids(300), [(ids(40), [ids(3), ids(1)])])]


def family(a, name, folder, say):
    """a model of models_test.py in every mode -> (failures, requests), or None: tie-metal doesn't take it"""
    path, files = os.path.join(folder, name + ".gguf"), mt.CASES[name]["build"]()
    for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        with open(path + tail, "wb") as f:
            f.write(b)
    tokens, bad, total, took = len(mt.ref.ga.GGUF(path).kv["tokenizer.ggml.tokens"]), 0, 0, 0
    try:
        for mode in a.modes.split():
            e = Engine(a.metal, path, mode)
            if e.ready is None:
                rc = e.p.wait()
                if rc != REFUSED:
                    say("FAIL %s %s: status %d at the start: %s" % (name, mode, rc, e.why()[-1]))
                    bad += 1
                continue
            took += 1
            rnd = random.Random("%s %s %d" % (name, mode, a.seed))
            for exe, env, few in [(a.metal, {}, False)] + [(a.guard, {"TIE_GUARD_FILL": w, "TIE_GUARD_FILL_KV": k}, True) for w, k in (
                    ("42280000", "42280000"), (NAN, "42280000"), (NAN, NAN if mode == "--exact" else "00000000"))] * bool(a.guard):
                reqs = requests(tokens, struct.unpack_from("<I", e.ready, 8)[0], rnd, few)
                want = []
                for r in reqs:
                    f = Engine(a.metal, path, mode)
                    want.append(f.ask(r))
                    f.stop()
                jobs = [(i, rnd.choice((0, 1, 2, 3)) if rnd.random() < .25 else None) for i in list(range(len(reqs))) * (1 if few else a.rounds)]
                rnd.shuffle(jobs)
                log = path + ".log"
                f, wrong, cancelled = Engine(exe, path, mode, dict(env, TIE_GUARD_LOG=log) if few else env), [], 0
                for i, cancel in jobs:
                    raw, end = f.ask(reqs[i], cancel)
                    total += 1
                    if cancel is not None and end[:2] == ("done", 4):
                        cancelled += 1
                        if not want[i][0].startswith(raw):
                            wrong.append((i, "cancelled, and it hadn't begun as it does alone"))
                    elif (raw, end) != want[i]:
                        wrong.append((i, end, want[i][1], "the same frames" if raw == want[i][0] else "other frames"))
                    if end[0] == "gone":
                        wrong.append(f.why()[-2:])
                        break
                if f.p.poll() is None:
                    f.stop()
                done = sum(w[1][0] == "done" for w in want)
                if few:
                    c = ranges.Check(log, path, path + ".ple" if os.path.exists(path + ".ple") else None)
                    wrong += c.bad
                    os.unlink(log)
                    how = "%d launches, filled with %s" % (c.launches, " and ".join(sorted(set(env.values()))))
                else:
                    how = "%d cancelled" % cancelled
                least = 3 if name == "gpt-oss-edge" and mode == "--fast" else len(reqs)     # (its scales are past what half precision holds)
                bad += bool(wrong) or done < least
                say("%s %-22s %-8s %3d requests of %2d kinds, %s%s%s" % ("FAIL" if wrong or done < least else "ok  ", name, mode, len(jobs), len(reqs), how,
                    "" if done == len(reqs) else "; alone only %d of them have an answer" % done, "; %d wrong: %s" % (len(wrong), str(wrong[:4])[:600]) if wrong else ""))
            e.stop()
    finally:
        for tail in ("", ".ple"):
            if os.path.exists(path + tail):
                os.unlink(path + tail)
    return (bad, total) if took or bad else None


CHECKS = (("the calls", "API", {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_ERROR_MODE": "assert"}),
          ("the kernels", "GPU", {"MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1", "MTL_SHADER_VALIDATION_ABORT_ON_FAULT": "1"}))


def validate(a, name, folder, say):
    """a model's requests with Metal's checks on -> as family()"""
    path, files = os.path.join(folder, name + ".gguf"), mt.CASES[name]["build"]()
    for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        with open(path + tail, "wb") as f:
            f.write(b)
    tokens, bad, total = len(mt.ref.ga.GGUF(path).kv["tokenizer.ggml.tokens"]), 0, 0
    try:
        for mode in a.modes.split():
            e = Engine(a.metal, path, mode)
            if e.ready is None:
                e.p.wait()
                continue
            reqs = requests(tokens, struct.unpack_from("<I", e.ready, 8)[0], random.Random("%s %s %d" % (name, mode, a.seed)), False)
            want = [e.ask(r) for r in reqs]
            e.stop()
            for what, word, env in CHECKS:
                f, got = Engine(a.metal, path, mode, env), []
                for r in reqs if f.ready is not None else []:
                    got.append(f.ask(r))
                    if got[-1][1][0] == "gone":
                        break
                if f.p.poll() is None:
                    f.stop()
                said = f.why()
                on, told = any("Metal %s Validation Enabled" % word in x for x in said), [x for x in said if re.search("nvalid|failed assertion|[Ff]ault|out of bounds", x)]
                ok = on and not told and [g[1][:2] for g in got] == [w[1][:2] for w in want]
                total += len(got)
                bad += not ok
                say("%s %-22s %-8s %s checked: %d requests, %d with other bytes%s" % ("ok  " if ok else "FAIL", name, mode, what, len(got), sum(g != w for g, w in zip(got, want)),
                    "" if ok else "; %s" % (told[:2] or said[-2:] if on else "the check wasn't on")))
    finally:
        for tail in ("", ".ple"):
            if os.path.exists(path + tail):
                os.unlink(path + tail)
    return (bad, total) if total or bad else None


def late(a, folder, say):
    """the end-of-text token's row of the embedding is damaged: the step that was queued with it is nobody's, and leaves NaN in
    the caches where the next prompt's blocks reach"""
    path, bad = os.path.join(folder, "late.gguf"), 0
    blob = mt.qwen3(head=mt.Q6K, mtypes=mt.of(mt.Q4K, emb=mt.Q8), drop_key="qwen3.context_length", extra_keys=[("qwen3.context_length", mt.G.U32, 1024)])
    ask, then = (W.T_GENERATE, W.generate_payload([W.seg_tokens([5, 6, 7])], max_tokens=9)), (W.T_GENERATE, W.generate_payload([W.seg_tokens(list(range(40, 47)))], max_tokens=4))

    def write(b):
        with open(path, "wb") as f:
            f.write(b)

    def ids(raw):
        out, i = [], 0
        while i < len(raw):
            t, n = struct.unpack_from("<II", raw, i + 1)
            out.append(t)
            i += 9 + n
        return out
    write(blob)
    for mode in a.modes.split():
        write(blob)
        e = Engine(a.metal, path, mode)
        first, want = ids(e.ask(ask)[0]), e.ask(then)
        e.stop()
        x = next((t for i, t in enumerate(first) if i and t not in first[:i]), first[-1])       # it comes after another token
        head, tens = S.parse(blob)
        for t in tens:
            row, b = t[1][0] // 256 * 210, bytearray(t[3])
            if t[0] == "output.weight":                         # the end of text in its place
                b[x * row:(x + 1) * row], b[END * row:(END + 1) * row] = b[END * row:(END + 1) * row], b[x * row:(x + 1) * row]
            elif t[0] == "token_embd.weight":
                row = t[1][0] // 32 * 34
                b[END * row:(END + 1) * row] = (struct.pack("<H", 0x7E00) + bytes(32)) * (row // 34)
            t[3] = bytes(b)
        write(S.emit(head, tens))
        e = Engine(a.metal, path, mode, more=["--any-weights"])         # (it wouldn't start with such a file)
        raw, end = e.ask(ask)
        got = e.ask(then)
        ok = end[0] == "done" and end[1] == 1 and ids(raw) == first[:len(ids(raw))] and got == want
        bad += not ok
        say("%s late, %s: the answer ends after %d tokens (%s), the next request: %s" % ("ok  " if ok else "FAIL", mode, len(ids(raw)), end, "as ever" if got == want else got[1]))
        e.stop()
    return bad


def lost(a, folder, say):
    path, bad, runs = os.path.join(folder, "lost.gguf"), 0, 0
    with open(path, "wb") as f:
        f.write(mt.qwen3(drop_key="qwen3.context_length", extra_keys=[("qwen3.context_length", mt.G.U32, 1024)]))
    gen = lambda ids, **kw: (W.T_GENERATE, W.generate_payload([W.seg_tokens(ids)], **dict(dict(max_tokens=4), **kw)))
    p, q = list(range(40, 60)), list(range(200, 209))
    reqs = [gen(p), gen(q), gen(p, temp=0.8, seed=3), gen(q, temp=0.8, seed=4, top_n=2), gen(p, temp=0.8, seed=5)]
    reqs += [(W.T_SCORE, W.score_payload([W.seg_tokens(x)], [([], [[W.seg_tokens([5])], [W.seg_tokens([6, 7])]])])) for x in (p, q)]
    for mode in a.modes.split():
        want = []
        for r in reqs:
            e = Engine(a.metal, path, mode)
            want.append(e.ask(r))
            e.stop()
        assert len(set(w[0] for w in want)) == len(want) and all(w[1][0] == "done" for w in want)
        for what, env in (("no command buffer", "TIE_GUARD_NIL=1,"), ("no encoder", "TIE_GUARD_NIL=2,"), ("a failed one", "TIE_GUARD_NIL=3,"), ("launches left out", "TIE_GUARD_SKIP=")):
            for whole in ("1", "") if "NIL" in env else ("1",):
                n, step, hit, wrong = 1, 1 if whole else 37, 0, []
                while True:
                    k, v = env.split("=")
                    f = Engine(a.guard, path, mode, dict({k: v + str(n)}, **({"TIE_GUARD_WHOLE": "1"} if whole else {})))
                    got = []
                    for r in reqs if f.ready is not None else []:
                        got.append(f.ask(r))
                        if got[-1][1][0] == "gone":
                            break
                    f.stop() if f.p.poll() is None else None
                    runs += 1
                    clean = got == want
                    for i, (g, w) in enumerate(zip(got, want)):
                        if g == w:
                            continue
                        # (an engine that ends has said why; a step that is nobody's may be the one: then the answer is whole)
                        if not w[0].startswith(g[0]) or g[1][0] == "done" or g[1][0] == "gone" and g[1][1] == 0 or g[1][0] == "error" and g[1][1] != 15:
                            wrong.append((n, i, g[1], "other frames" if not w[0].startswith(g[0]) else "the same frames"))
                    hit += not clean
                    if clean and n > 5 or n > 4000:         # behind the last pass
                        break
                    n += step
                ok = not wrong and hit > 5
                bad += not ok
                say("%s lost, %s: %s, %s: %d places, %d noticed%s" % ("ok  " if ok else "FAIL", mode, what, "passes as they are" if whole else "a launch at a time", (n - 1) // step, hit, "; wrong: %s" % wrong[:4] if wrong else ""))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True, type=os.path.abspath)
    ap.add_argument("--guard", type=os.path.abspath)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--only", default="*")
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    say = lambda s: print(s, flush=True)
    if a.planted:
        with tempfile.TemporaryDirectory(prefix="metal-after-") as folder:
            clean, _ = family(a, "llama-q8", folder, say)
            os.environ["TIE_GUARD_FORGET"] = "1"
            found, _ = family(a, "llama-q8", folder, say)
        say("after_test: the planted fault: %s" % ("found: ok" if found and not clean else "FAILED: %d without it, %d with it" % (clean, found)))
        return int(bool(clean) or not found)
    bad, total, took, refused = 0, 0, 0, []
    with tempfile.TemporaryDirectory(prefix="metal-after-") as folder:
        if fnmatch.fnmatch("late", a.only) and not a.validate:
            bad += late(a, folder, say)
        if fnmatch.fnmatch("lost", a.only) and a.guard and not a.validate:
            bad += lost(a, folder, say)
        for name in mt.CASES:
            if not fnmatch.fnmatch(name, a.only) or name.startswith("ask-"):
                continue
            r = (validate if a.validate else family)(a, name, folder, say)
            if r is None:
                refused.append(name)
                continue
            took, bad, total = took + 1, bad + r[0], total + r[1]
    say("not for tie-metal: " + (" ".join(refused) or "none"))
    say("after_test: %s, %d models, %d requests" % ("%d FAILED" % bad if bad else "ok", took, total))
    return 1 if bad or not took and a.only not in ("late", "lost") else 0


if __name__ == "__main__":
    sys.exit(main())
