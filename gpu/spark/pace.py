#!/usr/bin/env python3
"""pace.py -- where the time goes when TIE's engine runs Qwen3-4B on a DGX
Spark's GPU, and what the way the GPU sees the computer's memory changes.

    python3 gpu/spark/pace.py /path/to/Qwen3-4B-Q4_K_M.gguf [--kernels | --fast | --own | --tiles | --next | --long | --ahead]

The file is one of ask.py's nine (it names the links, sizes and SHA-256s); nothing
is downloaded.  The engine is built as for ask.py, then started seven times, one
after the other: five times for speed, with its memory given to the GPU in four
ways (the first one once more at the end), and twice with a clock on every
launch: the first way and the fastest of the others.  --kernels: exact mode as it was before
December 28, 2026, against the engine as it is, in turn, then a clock on both.  --fast: exact mode
against fast mode in the same way, which is what exactness costs.  --own: each mode as it
is, and with all its memory for the CPU and the GPU both, none of it the GPU's own; then a
clock on fast mode and the fastest of the others.  --tiles: fast mode as it was
against the kernels and tiles that the x86-64 engine takes on Blackwell (HOW 59, as in job 10), in
turn, then a clock on both.  --next: fast mode as it was against
its newer kernels, in the same way: a prompt's attention, its matrices in 8 bits too, which is the
engine's way, and that without the Q6_K matrices of 1,024 rows.  With gpt-oss-20b --next is fast mode as it was
against its own programs for a prompt's experts and Q8_0 matrices, which the engine takes.  --long, a mixture's: fast mode as it is, with each part that is under test for its prompts,
and with all of them, exact mode as it is and with those that it takes (ask.py, parts); the second clock is on all of them.  A clock
wants one launch after the other, so nothing runs side by side under it.  --ahead, Nemotron 3.5 Lightning's alone: exact and
fast mode, each as it is and with its experts' rows fetched ahead into the L2 cache, under test.
Each run reads two of
ask.py's questions twice and must write the recorded tokens, with the recorded
probabilities; fast mode may write others, and it is said whether it did.  The first run
that does not end well, or writes anything else, ends the job.

No root, nothing installed, no setting changed, no network.  It asks nvidia-smi
ten times a second for the GPU's clocks, power and temperature.  About 5 GiB of
memory with the small files, and it does not start with less than 15 GiB free (with
gpt-oss-20b 31, with Gemma 40, with Lightning 44, with the 35Bs 50), nor while another program computes on the GPU.  It is over
within 6 minutes (usually 2), with a mixture, whose file is read anew for each run, within 20.  The log
goes to ~/tie-spark/logs.

Exit status: 0 measured, and every token was right, 1 not, 2 this can't run here.
"""
import collections
import os
import re
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time

import ask
import job
from look import note, say

LIMIT = 45          # seconds for a run (it ends itself after 40)
WHOLE = 420         # and for all of them
NAMES = ("code", "long")                    # 27 tokens read and 40 written, 1,670 and 24
PIECE = 512                                 # --long: the long one's first tokens as a prompt of their own, which nobody has recorded an answer to
HOW = ((0, "as in job 4: pages of 64 KiB, not in the GPU's L2 cache"), (3, "pages of 2 MiB, in the GPU's L2 cache"),
       (35, "the same, most of them the GPU's own: the engine's way"), (39, "the same, and light barriers between launches"), (0, "as in job 4, again"))
KERNELS = ((547, "exact mode as it was"), (35, "the engine as it is"), (547, "exact mode as it was, again"), (35, "the engine as it is, again"))
MODES = ((35, "exact mode"), (51, "fast mode"), (35, "exact mode, again"), (51, "fast mode, again"))
OWN = ((51, "fast mode"), (19, "fast mode, its memory for both"), (35, "exact mode"), (3, "exact mode, its memory for both"))
TILES = ((563, "fast mode as it was"), (59, "fast mode with the x86-64 engine's kernels and tiles"), (563, "fast mode as it was, again"), (59, "the x86-64 engine's, again"))
NEXT = ((563, "fast mode as it was"), (115, "a prompt's attention with the newer kernels"), (51, "and its matrices in 8 bits: the engine as it is"),
        (1075, "but the Q6_K matrices of 1,024 rows in 16 bits"),
        (563, "fast mode as it was, again"), (115, "the attention, again"), (51, "the engine as it is, again"), (1075, "but the Q6_K matrices of 1,024 rows, again"))
EXPERTS = ((563, "fast mode as it was"), (51, "its own programs for a prompt's experts and Q8_0 matrices: the engine as it is"), (563, "fast mode as it was, again"), (51, "the engine as it is, again"))
AHEAD = ((35, "exact mode"), (291, "exact mode, its experts' rows fetched ahead"), (51, "fast mode"), (307, "fast mode, its experts' rows fetched ahead"))


def parts(model):
    """Fast mode, with each part alone that a mixture's prompt has under test, with all of them; exact mode, and with those that it takes"""
    exact, fast = ask.together(model, False), [(ask.FAST | bit, "fast mode, " + words) for bit, words, modes in ask.parts(model) if "fast" in modes]
    return ((ask.FAST, "fast mode"), *fast, *([(ask.together(model, True), "fast mode, all of these")] if len(fast) > 1 else []), (ask.EXACT, "exact mode"), *([(exact, "exact mode, those that it takes")] if exact != ask.EXACT else []))


SMI = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "clocks_throttle_reasons.active")
RECORD = 160        # gpu/arm64/enc.s, PR_*
LATE = []           # launches whose time was not there: the next one's holds both


class Clocks:
    """What nvidia-smi says while the runs go on.  It would never end by itself, so `timeout` ends it after the
    whole job's time even if this program is killed and can't"""

    def __init__(self):
        self.seen, self.p = [], None
        try:
            self.p = subprocess.Popen(["timeout", "-k", "5", str(WHOLE), "nvidia-smi", "--query-gpu=" + ",".join(SMI), "--format=csv,noheader,nounits",
                                       "-lms", "100"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            return
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for l in self.p.stdout:
            self.seen.append((time.time(), [x.strip() for x in l.decode("utf-8", "replace").split(",")]))

    def between(self, a, b):
        """-> in words: each number's lowest and highest"""
        rows = [v for t, v in list(self.seen) if a <= t <= b and len(v) == len(SMI)]
        out = []
        for i, what in ((0, "%s MHz"), (1, "memory %s MHz"), (2, "%s W"), (3, "%s C")):
            n = [float(v[i]) for v in rows if re.match(r"[\d.]+$", v[i])]
            if n:
                out.append(what % ("%.0f" % n[0] if min(n) == max(n) else "%.0f to %.0f" % (min(n), max(n))))
        held = sorted({v[4] for v in rows} - {"0x0000000000000000", "0x0000000000000001"})
        return ", ".join(out + (["held back: " + " ".join(held)] if held else [])) or "nvidia-smi says nothing"

    def end(self):
        if self.p:
            self.p.terminate()                          # (`timeout` hands it on)
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)


def kernels():
    """offset -> name"""
    with open(os.path.join(ask.ROOT, "gpu", "arm64", "kernels120.inc")) as f:
        return {int(l.split(",")[1], 0): l.split(",")[0].split("KO_")[1] for l in f if " KO_" in l}


def right(questions, lines, how=0):
    """Did the run write what is recorded? -> [(tokens read, us, steps, us)] or None.  Fast mode: is it whole?"""
    text = "\n".join(lines)
    reads = re.findall(r"^prompt \d+: (\d+) tokens in (\d+) us", text, re.M)
    wrote = re.findall(r"^answer \d+: (\d+) steps in (\d+) us, tokens((?: \d+)+)\n# lnp((?: [0-9a-f]+)+)", text, re.M)
    if len(reads) != len(questions) or len(wrote) != len(questions):
        return None
    other = sum([int(x) for x in w[2].split()] != q["want"] for q, w in zip(questions, wrote) if not q.get("free"))
    if how & 16:
        say("  " + ("its answers are exact mode's" if not other else "%d of %d answers differ from exact mode's" % (other, sum(not q.get("free") for q in questions))))
    for q, (_, _, tokens, lnp) in zip(questions, wrote) if not how & 16 else ():
        if not q.get("free") and ([int(x) for x in tokens.split()] != q["want"] or ask.sums(lnp, q["n"]) != q["lnp"]):
            return None
    return [(int(a), int(b), int(c), int(d)) for (a, b), (c, d, _, _) in zip(reads, wrote)]


def graphs(path):
    """A profile -> its graphs: {kind, new, n, the CPU's times in us, launches: (name, ns, grid, the weights' bytes, (rows, values a
    row, the experts that a token uses))}.  A mixture's: one token reads the rows of the experts it uses, a prompt's launch those of
    all experts, each once; how many there are and how many a token uses is in the router's launch (k_x_route)"""
    name, out = kernels(), []
    with open(path, "rb") as f:
        b = f.read()
    at = 0
    while at + RECORD <= len(b):
        mark, _, start, kind, new, n, _, before, given, done, freq = struct.unpack_from("<IIQIIIIQQQQ", b, at)
        if mark != 0xFFFFFFFF or at + RECORD * (n + 1) > len(b):
            break
        g = {"kind": kind, "new": new, "n": n, "cpu": (given - before) * 1e6 / freq, "wait": (done - given) * 1e6 / freq, "launches": []}
        last, experts, used = start, 1, 1
        for i in range(n):
            at += RECORD
            code, _, end, x, y, z = struct.unpack_from("<IIQIHH", b, at)
            k = name.get(code, "0x%x" % code)
            if not end:
                end = last
                LATE.append(k)
            # one token's matrices: rows, values a row, bytes a row.  Fast mode's have them 16 bytes earlier
            rows, width, stride = struct.unpack_from("<III", b, at + 48 + (0x18 if k.startswith(("k_matvec_", "q35_k_gemv_")) else 0x28))
            if k == "k_x_route":
                experts, _, used = struct.unpack_from("<3I", b, at + 48 + 0x18)
            one, many = k.startswith(("k_x_mv_", "k_x_gr_", "k_x_ge_q80", "k_matvec_", "q35_k_gemv_")), k.startswith(("k_x_mm_", "k_x_gs_", "k_x_gd_q80", "k_fx_glu_", "k_fx_mx", "k_fx_q")) and k != "k_fx_quant"
            if k.startswith("k_fx_glu_"):                   # (gate and up in one)
                rows *= 2
            lists = many and struct.unpack_from("<Q", b, at + 48 + 0x48)[0]                      # (the experts' tokens: OP_MOE_GLU)
            each = used if lists else y if k.startswith(("k_x_gr_", "k_x_ge_q80")) else 1        # (a route in y)
            g["launches"].append((k, end - last, (x, y, z), rows * stride * (experts if lists else x if many else each) if one or many else 0,
                                  (rows, width, each) if one else None))
            if not one and ("_gemm_" in k or many):         # a chunk's: the fast ones have the tokens' tiles in x, but Qwen3.5's own in y
                f = struct.unpack_from("<4I", b, at + 48 + 0x18)
                rows = rows if many else y * 64 if k.startswith("k_gemm_") or k.endswith("_t") else x * 64
                g["launches"][-1] = g["launches"][-1][:4] + ((rows, width if many else f[3], each),)
            if k.startswith("k_kq") and "fixup" not in k:   # in 8 bits: the tiles of 128 rows are at 0x1a4 (a SwiGLU's: half gate, half up)
                f = struct.unpack_from("<I", b, at + 48 + 0x44)[0]
                g["launches"][-1] = g["launches"][-1][:4] + ((f * 128, width, 1),)
            last = end
        g["gpu"] = (last - start) / 1000
        out.append(g)
        at += RECORD
    return out


def table(title, gs, tokens=512):
    """What each kernel took, a graph"""
    t, n, w, shape = collections.Counter(), collections.Counter(), collections.Counter(), {}
    for g in gs:
        for k, ns, _, b, size in g["launches"]:
            t[k] += ns
            n[k] += 1
            w[k] += b
            if size:
                shape.setdefault((k, size), []).append((ns, b))
    total = sum(t.values())
    say("%s: %.2f ms on the GPU in %d launches; %.0f us more until the CPU saw its end" % (
        title, total / 1e6 / len(gs), gs[0]["n"], sum(g["wait"] - g["gpu"] for g in gs) / len(gs)))
    for k, ns in t.most_common():
        say("  %-14s %4.0f x  %8.3f ms  %5.1f%%%s" % (k, n[k] / len(gs), ns / 1e6 / len(gs), 100 * ns / total,
                                                      "  its weights at %.0f GB/s" % (w[k] / ns) if w[k] else ""))
        for (_, size), all_ in sorted((s for s in shape.items() if s[0][0] == k), key=lambda s: -sum(ns for ns, _ in s[1])):
            ns, b = statistics.median(ns for ns, _ in all_), all_[0][1]
            how = "%.0f GB/s" % (b / max(ns, 1)) if not gs[0]["kind"] else "%.1f T products/s" % (size[0] * size[1] * size[2] * tokens / max(ns, 1) / 1000)
            say("    %5d x %-5d %4.0f x  %8.1f us, %s%s" % (*size[:2], len(all_) / len(gs), ns / 1000, how, ", %d experts a token" % size[2] if size[2] > 1 else ""))


def play(folder, path, a):
    global LIMIT, WHOLE
    JOB[4][0] = "MEASURED: fast mode alone, so no answer here was compared with a recorded one" if a.tiles or a.next else "MEASURED: every run in exact mode wrote the right tokens"
    model, questions = ask.model_of(path)
    questions = [q for name in NAMES for q in questions if q["name"] == name] * ask.ROUNDS
    need = ask.needed(model)
    free = ask.available()
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not ask.right_file(path, model):
        return 6
    if ask.mixture(model):
        if a.kernels or a.tiles or a.next and not ask.oss(model):
            say("the kernels", "those under test are for the two Qwen 4B files, --next also for gpt-oss-20b")
            return 8
        LIMIT, WHOLE = 150, 1200
    if a.long and not ask.experts(model):
        say("--long", "that is for a mixture of experts")
        return 8
    if a.ahead and "Lightning" not in model["file"]:
        say("--ahead", "that is for Nemotron 3.5 Lightning alone")
        return 8
    if not ask.read_questions(path, questions):
        return 8
    if a.long:
        one = questions[:len(NAMES)]
        questions = [*one, dict(one[-1], name="piece", ids=one[-1]["ids"][:PIECE], want=[0], n=1, free=True)] * ask.ROUNDS
    engine = ask.build(folder)
    if not engine:
        return 1
    prompts, profile = os.path.join(folder, "prompts"), os.path.join(folder, "profile")
    with open(prompts, "w") as f:
        for q in questions:
            f.write(" ".join(map(str, [len(q["want"])] + q["ids"])) + "\n")
    clocks = Clocks()
    try:
        return runs(engine, path, prompts, profile, questions, clocks, parts(model) if a.long else KERNELS if a.kernels else MODES if a.fast else OWN if a.own else AHEAD if a.ahead else TILES if a.tiles else EXPERTS if a.next and ask.oss(model) else NEXT if a.next else HOW,
                    next(w for w in parts(model) if w[0] == ask.together(model, True)) if a.long else None, model)
    finally:
        clocks.end()
        for p in (prompts, profile):
            if os.path.exists(p):
                os.remove(p)


def runs(engine, path, prompts, profile, questions, clocks, ways, timed=None, model=None):
    """timed: which way gets the second clock, the fastest without it"""
    def go(how, *more):
        lines, t0 = [], time.time()
        status = job.attempt([engine, path, prompts, str(ask.CONTEXT), str(LIMIT - 5), "-", "-", str(how), *ask.rest(path, *more)], LIMIT, lines)
        got = right(questions, lines, how) if status == 0 else None
        if status == 0 and not got:
            say("  OTHER TOKENS or probabilities than the recorded ones")
        return status or (0 if got else 2), got, "\n".join(lines), clocks.between(t0, time.time())
    best = None
    say("")
    for i, (how, words) in enumerate(ways):
        say("run %d: %s" % (i + 1, words))
        status, got, text, seen = go(how)
        if status:
            return status
        a, b, *c = got[len(got) // ask.ROUNDS:]         # the second time round
        speed = b[0] * 1e6 / b[1], a[2] * 1e6 / a[3], b[2] * 1e6 / b[3]
        m = re.search(r"^memory: (\d+) MiB, in pages of 2 MiB: (\d+)", text, re.M)
        say("  a prompt of %d tokens at %.0f tokens/s; answers at %.1f tokens/s, after the long prompt at %.1f" % (b[0], *speed))
        say("  the one of %d tokens in %.0f ms" % (a[0], a[1] / 1000) + "".join("; the first %d of the long one at %.0f tokens/s" % (x[0], x[0] * 1e6 / x[1]) for x in c))
        say("  %s of %s MiB in pages of 2 MiB; %s" % (m.group(2), m.group(1), seen))
        for kept in re.findall(r"^kept beside the model: .*", text, re.M):
            say("  " + kept)
        if how != ways[0][0] and (best is None or speed[0] * speed[1] > best[0]):
            best = speed[0] * speed[1], how, words
    for how, words in dict.fromkeys((ways[0], timed or best[1:])):         # the first way, and the fastest of the others
        longest = ask.chunk(model, how)
        say("")
        say("with a clock on every launch: " + words)
        status, got, text, seen = go(how, profile)
        if status:
            return status
        del LATE[:]
        gs = graphs(profile)
        steps = sum(q["n"] for q in questions)
        note("%d graphs, %d bytes, %d launches without a time: %s" % (len(gs), os.path.getsize(profile), len(LATE), " ".join(LATE[:9])))
        floor = next((g for g in gs if g["n"] == 500), None)
        turns, at = [], next(i for i, g in enumerate(gs) if g is floor) + 1 if floor else 0
        for q in questions:                             # a prompt's chunks, then a graph for each token but the first
            chunks = -(-len(q["ids"]) // longest)
            turns.append((gs[at:at + chunks], gs[at + chunks:at + chunks + len(q["want"]) - 1]))
            at += chunks + len(q["want"]) - 1
        if not floor or at != len(gs) or len(LATE) > sum(g["n"] for g in gs) // 100 or not all(l[1] >= 0 for g in gs for l in g["launches"]):
            back = [(g["n"], i, l[0]) for g in gs for i, l in enumerate(g["launches"]) if l[1] < 0]
            say("  the profile is not whole: %d graphs, %d tokens, %d launches without a time, %d with a wrong one %s" % (
                len(gs), steps, len(LATE), len(back), back[:3]))
            return 4
        looks = [l[1] / 1000 for g in gs for l in g["launches"] if l[0] == "k_x_fin"]
        if how & ask.LOOK:
            say("  a prompt's rows looked at: %d launches for %d chunks, %.1f us each" % (len(looks), sum(len(c) for c, _ in turns), statistics.median(looks) if looks else 0))
            if len(looks) != sum(len(c) for c, _ in turns):
                return 4
        say("  a launch that does next to nothing: %.2f us" % statistics.median(l[1] / 1000 for l in floor["launches"][1:]))
        (_, short), (chunks, late), *piece = turns[len(turns) // ask.ROUNDS:]
        n = min(longest, len(questions[len(NAMES) - 1]["ids"]))
        table("  a prompt's chunk of %d tokens" % n, chunks[:max(len(chunks) - 1, 1)][:3], n)
        for x, _ in piece:
            table("  a prompt of %d tokens" % PIECE, x, PIECE)
        table("  a token written", short)
        table("  a token written after the long prompt", late)
        say("  the CPU, to record a chunk: %.0f us" % statistics.mean(g["cpu"] for g in chunks[1:3] or chunks))
    return 0


def options(ap):
    one = ap.add_mutually_exclusive_group()
    one.add_argument("--kernels", action="store_true", help="exact mode as it was against the engine as it is")
    one.add_argument("--fast", action="store_true", help="exact mode against fast mode")
    one.add_argument("--tiles", action="store_true", help="fast mode as it was against the x86-64 engine's kernels and tiles")
    one.add_argument("--next", action="store_true", help="fast mode as it was against its newer kernels")
    one.add_argument("--long", action="store_true", help="what is under test for a mixture's prompts, each part alone and all of them")
    one.add_argument("--ahead", action="store_true", help="both modes, and with the experts' rows fetched ahead (Nemotron 3.5 Lightning)")
    one.add_argument("--own", action="store_true", help="both modes, and with none of the memory the GPU's own")


JOB = ("TIE on a DGX Spark: where the time goes", "pace",
       "Measures TIE's engine with one of ask.py's files on a DGX Spark's GPU, run by run and launch by launch.", play,
       {0: "MEASURED: every run in exact mode wrote the right tokens", 2: "OTHER TOKENS than the recorded ones", 3: "NOT RUN: too little free memory",
        4: "NOT MEASURED: the profile is not whole", 6: "NOT RUN: another file", 8: "NOT RUN: not with this file"},
       ask.FILES,
       options)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
