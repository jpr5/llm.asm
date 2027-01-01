#!/usr/bin/env python3
"""split_worker_test.py -- workers of one model over several engines (--split): kept prompts, and several requests at once.

  split_worker_test.py --bin ENGINE [--run PREFIX] [--parts "first false context slots keep room"]

Workers joined on this machine get the same frames, as behind the server.
  first   who was started with another context or other modes hears it before anybody loads the model
  false   another machine's numbers aren't finite: the engine that gets them names that machine, and ends so that it is started again, at
          a start that reads the known prompt first (TIE_PROVE=1) too
  context the memory of one machine has room for a shorter context: all of them take that one, and none refuses the others
  slots   requests side by side, of other lengths, that begin and end at other times, one cancelled: each answer is that of an engine
          alone, from every machine.  A machine that goes on with other tokens than the rest ends the group with a line
  keep    what one keeps goes by its memory and its clock, and the others' are not the same: one that has forgotten a prompt reads it
          whole while the others go on in it.  So here one machine has little memory from the start, or loses it between two requests.
          Every answer has to be that of an engine alone, from every machine, with the same number of kept tokens
  room    the kernel gives one machine no more memory while they run: it ends with a line, and the others at once, not after --split-wait
"""
import argparse
import os
import random
import resource
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import gen_gguf as G  # noqa: E402
import slots_test as st  # noqa: E402
import split_hostile_test as H  # noqa: E402
import split_test as S  # noqa: E402
from keep_test import Cold, Keeper  # noqa: E402
from worker_test import T_DONE, T_GENERATE, T_LOGPROBS, T_TOKEN, frame, generate_payload, seg_tokens  # noqa: E402

MB = 1 << 20


class Memory:
    """A container's limit, for --cgroup-root."""

    def __init__(self, tmp, name, limit):
        self.dir = os.path.join(tmp, name)
        os.mkdir(self.dir)
        for f, text in (("memory.current", "0"), ("memory.stat", "inactive_file 0\nactive_file 0")):
            with open(os.path.join(self.dir, f), "w") as o:
                o.write(text + "\n")
        self.set(limit)

    def set(self, limit):
        with open(os.path.join(self.dir, "memory.max.new"), "w") as f:
            f.write("%d\n" % limit)
        os.rename(os.path.join(self.dir, "memory.max.new"), os.path.join(self.dir, "memory.max"))


def group(a, model, memories, slots=1):
    """A worker for each container, joined."""
    n, ends, out = len(memories), {}, [None] * len(memories)
    for p in range(n):
        for q in range(p + 1, n):
            ends[p, q], ends[q, p] = S.pair()

    def one(p):
        fds = [ends[p, q].fileno() for q in range(n) if q != p]
        more = ["--cgroup-root", memories[p].dir, "--split-wait", "20", "--split", "%d/%d:%s" % (p + 1, n, ",".join(map(str, fds)))]
        out[p] = Keeper(a, model, slots=slots, threads=1 + p, extra=more, pass_fds=fds)
    ts = [threading.Thread(target=one, args=(p,)) for p in range(n)]       # (READY comes when all are there)
    [t.start() for t in ts], [t.join() for t in ts]
    for s in ends.values():
        s.close()
    return out


def ask(ws, ids, owner):
    """The same request to all: their answers, None for one that has ended."""
    return each(ws, lambda w, i: w.one(ids, owner))


def each(ws, job):
    """job(worker, its number) of all at the same time; None for one that has ended"""
    got = [None] * len(ws)

    def one(i):
        try:
            got[i] = job(ws[i], i)
        except (AssertionError, OSError, TypeError):    # (no more frames)
            pass
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(ws))]
    [t.start() for t in ts], [t.join() for t in ts]
    return got


def pair_ends(a, model, ends, more=([], []), data=b"", env=None):
    """Two workers at the ends of a line: how each ended, (status, its last line)."""
    ps = [subprocess.Popen(a.run + [a.bin, "-m", model, "-t", "1", "--worker", "--split-wait", "20", *more[p], "--split", "%d/2:%d" % (p + 1, s.fileno())], pass_fds=[s.fileno()],
                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=dict(os.environ, **env or {})) for p, s in enumerate(ends)]
    for s in ends:
        s.close()

    def one(p, _):
        p.stdin.write(data)
        p.stdin.flush()                         # (and stays open: an engine whose input has ended ends well)
        err = p.stderr.read().decode(errors="replace").strip()
        return p.wait(60), err.split("\n")[-1][-200:]
    late = threading.Timer(60, lambda: [p.kill() for p in ps])
    late.start()
    got = each(ps, one)
    late.cancel()
    return got


def said(w):
    w.p.kill()
    w.p.wait()
    w.errf.seek(0)
    return w.errf.read().decode(errors="replace").strip().split("\n")[-1][-160:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--parts", default="first false context slots keep room")
    a, bad = ap.parse_args(), []
    a.run, a.kernel, a.engine_args, a.models, a.timeout = a.run.split(), None, "--exact -c 1024", None, 60
    a.bin = os.path.abspath(a.bin)

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    with tempfile.TemporaryDirectory(prefix="split-keep-") as tmp:
        with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        once = a.parts if "qwen35" not in a.bin else ()        # (what doesn't depend on the family: with the dense model, which the other build doesn't have)
        model = os.path.join(tmp, "small.gguf")
        with open(model, "wb") as f:
            f.write(small := G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes={})[0])
        rng, much = random.Random(1), 4096 * MB
        chats = [[rng.randrange(1, 800) for _ in range(300)] for _ in range(3)]
        for what, more, line in (("another context", (["-c", "512"], ["-c", "1024"]), "another context length (-c)"), ("other modes", (["--exact"], ["--fast"]), "other modes"),
                                 ("another cache", (["--kv", "f32"], ["--kv", "f16"]), "other modes")) if "first" in once else ():
            got = pair_ends(a, os.path.join(tmp, "nowhere.gguf"), S.pair(), more)       # (no such file: whoever comes as far as that says so)
            check(all(g and g[0] == 1 and line in g[1] for g in got), "%s on one machine: both say it before they look for the model (%s)" % (what, got))
        for env in ({}, {"TIE_PROVE": "1"}) if "false" in once else ():
            def lie(k, kind, head, body):
                return H.signed(head, np.full(len(body) // 4, np.nan, "<f4").tobytes()) if kind == "rows" and body else None
            got = pair_ends(a, model, H.liar(lie), (["--exact", "-c", "512"],) * 2, frame(T_GENERATE, generate_payload([seg_tokens(chats[0])], max_tokens=4)), env)
            check(got[0] and got[0][0] == 6 and "machine 2 gave numbers" in got[0][1], "false numbers from machine 2%s: %s" % (", at a start with TIE_PROVE=1" if env else "", got[0]))
        # each machine's memory for a context of 32,768 tokens, which they were all asked for
        long, key = os.path.join(tmp, "long.gguf"), b"qwen3.context_length" + struct.pack("<I", 4)    # (4: u32)
        with open(model, "rb") as f, open(long, "wb") as g:
            head, _, rest = f.read().partition(key)
            g.write(head + key + struct.pack("<I", 32768) + rest[4:])
        a.engine_args = "--exact -c 32768"
        for what, limits in (("the second machine", (much, 200 * MB)), ("the first one", (200 * MB, much)), ("the last of three", (much, 220 * MB, 200 * MB))) if "context" in once else ():
            name = "ctx-" + what.replace(" ", "-")
            one = [Keeper(a, long, extra=["--cgroup-root", Memory(tmp, name + "-one%d" % m, m).dir]) for m in (much, min(limits))]
            ws = group(a, long, [Memory(tmp, name + str(p), m) for p, m in enumerate(limits)])
            room = [struct.unpack_from("<I", w.ready, 8)[0] if w else None for w in one + ws]
            got, want = ask([w for w in ws if w], chats[0], bytes(32)), one[0].one(chats[0])
            ok = room[0] == 32768 and 512 < room[1] < 32768 and room[2:] == room[1:2] * len(ws) and all(g and g["done"] and g["raw"] == want["raw"] for g in got)
            last = [said(w) for w in one + ws if w][2:]
            check(ok, "%s has room for a shorter context: %s of 32768 tokens alone, %s in the group%s" % (what, room[1], room[2:], "" if ok else "; %s" % last))
        a.engine_args = "--exact -c 1024"
        # x86-64 has Qwen's mixtures of experts in a build of their own
        files = {} if "qwen35" in a.bin else {"qwen3": small, "gemma4 26b": S.gemma_test.build(np.random.default_rng(7), **S.GEMMAS["gemma4 26b"])}
        if "qwen35" in a.bin or "a64" in a.bin:
            files["qwen3.6"] = S.mix(**S.MIX)
        for kind, blob in files.items():
            little = {"qwen3": 200, "qwen3.6": 400 if "a64" in a.bin else 800, "gemma4 26b": 800}[kind] * MB      # the model fits, more than one kept prompt doesn't
            model = os.path.join(tmp, kind + ".gguf")
            with open(model, "wb") as f:
                f.write(blob)
            chats = [[rng.randrange(1, 800) for _ in range(300)] for _ in range(3)]
            cold = Cold(a, model)
            # (what each machine has at the start, what the last one has from the second round on)
            for what, start, later in (("the same memory", (much, much), much), ("machine 1 has little memory", (much, little), little), ("machine 0 has little memory", (little, much), much),
                                       ("machine 1 loses its memory", (much, much), little), ("the last of three loses its memory", (much, much, much), little)) if "keep" in a.parts else ():
                memories = [Memory(tmp, kind + what.replace(" ", "-") + str(p), m) for p, m in enumerate(start)]
                ws, kept, wrong = group(a, model, memories), [], ""
                for turn in range(3):
                    for i, chat in enumerate(chats):
                        got, want = ask(ws, chat + [5 + turn], bytes([1 + i]) * 32), cold.one(chat + [5 + turn])
                        if not all(g and g["done"] and g["raw"] == want["raw"] and g["kept"] == got[0]["kept"] for g in got):
                            wrong = wrong or "turn %d, chat %d: %s" % (turn, i, [g and (g["done"], g["stop"], g["raw"] == want["raw"], g["kept"]) for g in got])
                        kept.append(got[0]["kept"] if got[0] else None)
                    if wrong:
                        break
                    memories[-1].set(later)
                last = [said(w) for w in ws]
                check(not wrong, "%s, %s: %s" % (kind, what, "kept tokens %s" % kept if not wrong else "%s; %s" % (wrong, last)))
                if start == (much, much) and later == much:
                    check(not wrong and min(kept[3:]) >= 256, kind + ", three chats in turns: each goes on from its own last prompt")
            # one machine gets no more memory from its kernel, from one of the requests on: whatever it wanted, the group goes on alike or ends with a line
            for turns in range(3) if "room" in a.parts else ():
                ws, wrong, ended = group(a, model, [Memory(tmp, "%s-room%d.%d" % (kind, turns, p), much) for p in range(2)]), "", None
                t = time.monotonic()
                for i, ids in enumerate([c + [5 + k] for k in range(3) for c in chats]):
                    if i == turns:
                        with open("/proc/%d/statm" % ws[1].p.pid) as f:
                            size = int(f.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
                        resource.prlimit(ws[1].p.pid, resource.RLIMIT_AS, (size, size))
                    got, want = ask(ws, ids, bytes([1 + i % 3]) * 32), cold.one(ids)
                    if got == [None, None]:
                        ended = i
                        break
                    if not all(g and g["done"] and g["raw"] == want["raw"] and g["kept"] == got[0]["kept"] for g in got):
                        wrong = "request %d: %s" % (i, [g and (g["done"], g["stop"], g["raw"] == want["raw"], g["kept"]) for g in got])
                        break
                took, last = time.monotonic() - t, [said(w) for w in ws]
                check(not wrong and took < 15 and (ended is None or all("error: " in x for x in last)), "%s, no more memory for machine 1 from request %d on: %s, %.0f s%s" % (
                    kind, turns, wrong or ("one engine's answers" if ended is None else "all end at request %d" % ended), took, "" if ended is None else ": %s" % last))
            cold.w.p.kill()

            # slots
            machines = (2, 3) if "slots" in a.parts else ()
            prompts = [[rng.randrange(1, 800) for _ in range(n)] for n in (5, 300, 131, 40, 200, 3, 77, 150)]
            how = [dict(max_tokens=10 + 7 * i, top_n=5, seed=i + 1, temp=0.8 * (i % 2)) for i in range(len(prompts))]
            alone = Keeper(a, model, slots=1)
            want = [alone.one(p, **k) for p, k in zip(prompts, how)]
            alone.p.kill()
            alone = Keeper(a, model, slots=4)       # (one for a family that runs one request at a time)
            slots = alone.slots
            alone.p.kill()

            def side_by_side(w, _):
                """as many at a time as there are slots: as one ends, the next one takes its slot"""
                if w.slots != slots:
                    return "%d slots" % w.slots
                left, runs, out = list(range(len(prompts))), {}, [None] * len(prompts)
                for s in range(slots):
                    runs[s] = left.pop(0)
                    w.ask(prompts[runs[s]], slot=s, **how[runs[s]])
                while runs:
                    t, s, p = w.read()
                    r = out[runs[s]] = out[runs[s]] or bytearray()
                    if t in (T_TOKEN, T_LOGPROBS):
                        r += bytes([t]) + p
                    elif t == T_DONE:
                        del runs[s]
                        if left:
                            runs[s] = left.pop(0)
                            w.ask(prompts[runs[s]], slot=s, **how[runs[s]])
                    else:
                        return "frame %#x" % t
                return out
            for n in machines:
                ws = group(a, model, [Memory(tmp, "%s-slots%d.%d" % (kind, n, p), much) for p in range(n)], slots=4)
                got = each(ws, side_by_side)
                ok = all(g is not None and not isinstance(g, str) and [bytes(x) for x in g] == [w["raw"] for w in want] for g in got)
                last = [said(w) for w in ws]
                check(ok, "%s, %d machines, eight requests, %d at a time: one engine's answers%s" % (kind, n, slots, "" if ok else ": %s; %s" % ([g if g is None or isinstance(g, str) else [bytes(x) == w["raw"] for x, w in zip(g, want)] for g in got], last)))
            # the last machine reads other tokens than the first one: each way of reading them has to see it, before an answer goes out.  Two requests
            # at once, alike in everything else, and over before one of them runs alone, where another look would find it
            middle = [prompts[1][:20] + [40 + i] + prompts[1][21:] for i in range(2)]
            for most in (1, 4) if "slots" in a.parts else ():
                for what, more in (("prompts", lambda i: ([seg_tokens(middle[i][:40])], dict(max_tokens=1))),
                                   ("the beginning of long prompts", lambda i: ([seg_tokens(middle[i])], dict(max_tokens=1))),
                                   ("written ones", lambda i: ([seg_tokens(prompts[0])], dict(max_tokens=2, bias=[(40 + i, 100.0)])))):
                    ws = group(a, model, [Memory(tmp, "%s-other%d.%s%d" % (kind, most, what[:5], p), much) for p in range(2)], slots=most)

                    def other(w, i):
                        segments, how = more(i)
                        at = range(min(w.slots, 2))
                        w.send(b"".join(frame(T_GENERATE, generate_payload(segments, **how), reserved=s) for s in at))
                        return w.answers(list(at))
                    got = each(ws, other)
                    last = [said(w) for w in ws]
                    check(got == [None, None] and any("other tokens than here" in x for x in last), "%s, a machine that reads other tokens, %s, %d slots: refused (%s)" % (
                        kind, what, most, last if got == [None, None] else "no: %s" % [g and [x["ids"] for x in g.values()] for g in got]))
    bad += [] if not st.FAILS else ["the answers of one engine"]
    print("split_worker_test: %s" % ("%d failed" % len(bad) if bad else "one engine's answers"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
