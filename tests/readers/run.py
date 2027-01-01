#!/usr/bin/env python3
"""run.py [--x86 BIN --x86-35 BIN] [--a64 BIN] [--gpu TIE_GPU] [--trace TIEOPS] [--nv] [--metal TIE_METAL] [--go TIE] [--python] [--every] ...

One set of files for every reader of a model file that TIE has: cases.py's (every key that a reader reads, every kind of tensor,
the header), tests/hostile's, and with --every all of them (else those for every change). Each file goes to each reader given:

  --x86, --x86-35, --a64   the CPU engines, under scripts/guard_run.c: refused with a line, or a prompt and two tokens in exact mode
                           (their logits are the answer), then once more in fast mode with other threads
  --gpu                    the GPU containers' engine with the null family (scripts/gpu/null_linux.sh), under the same guard: its front end, which is
                           the CPU engine's loader, and the graph programs.  A container takes what this one and --trace take
  --trace                  the GPU runtime on the tracing driver (scripts/gpu/trace/link.sh ops), under the same guard
  --edges                  the same runtime linked with TRACE_DATA=1 TRACE_GUARD=1: a file that it takes fills a context of 64 tokens, and no
                           launch reads or writes outside what it asked for (scripts/gpu/xemu/edges.py).  Launches that another
                           file had, too, are looked at once.  Which files are taken is --trace's to say
  --amd                    AMD's runtime with a card that runs nothing (scripts/gpu/g11run.sh, nullamd.o), under the same guard
  --amd-edges              AMD's runtime on the emulator, as --edges (emuamd.o; gpu/bm/kernels/gfx11/tests/hw/cosim.py --edges)
  --nv                     the ARM64 engine for NVIDIA's driver, against the model of it
  --rooms                  the same engine beside the x86-64 one for its cards (scripts/gpu/trace/link120.sh): a file that both
                           take has the same launches for a prompt of 62 tokens, each buffer as large as there.  So what --edges
                           says of that engine's launches holds for this one's.  Where the two choose other kernels it says nothing
  --metal                  tie-metal, on a Mac
  --go                     tie check
  --python                 scripts/gguf_to_asmbin.py (Qwen3 and Qwen3.5 files)

It fails when
  - a reader dies, hangs, refuses without a line, or prints a control character out of the file,
  - two engines take a file and see different things: the CPU engines' logits, the vocabulary and end tokens that each engine
    says to the server, and the layers, width and heads that tie check says
  - a number changes the CPU engines' logits and nothing of what the GPU's runtime launches, or the other way round: one of them
    doesn't read what the other goes by
  - a change that says nothing about the model, as the order of the keys, makes a reader refuse the file or answer differently (cases.py SAME)
  - an engine takes a file that it did not take before, or refuses one that it took: accepted.txt has what each one takes, so that
    a check that is gone shows even where nothing dies of it. After a change on purpose: --record, and read the difference.
  - a CPU engine gives an answer for a file whose norms have a NaN for an epsilon: something hid it from the check of the logits
  - the gate for model files (tests/gate: one reference, from shared/model_rules.inc's rows) refuses a file's header, and a reader takes it or
    says another line than the gate's; or the gate lets it through, and a reader says such a line,
  - one engine takes what another one refuses, unless accepted.txt says that this is so (the engines' limits differ).
--json OUT, and later --with OUT: what a reader on another machine said. --only TEXT: cases with TEXT in their name.
--part K/N: the Kth of N shares of the files, which together have each of them once (CI runs them side by side).
"""
import argparse
import array
import concurrent.futures as cf
import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import resource
import shlex
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts")]
import cases    # noqa: E402
from cases import gate    # noqa: E402
import fuzz_gguf as fuzz    # noqa: E402
import keys     # noqa: E402

FAM, SMALL = "build/hostile-gpu/", "build/readers/"
# a file (or two, where one hasn't all of it) of every family; Qwen4's with its second file
FILES = [FAM + "synth-%s.gguf" % x for x in ("gr-g4", "phi3-g4", "gptoss", "nm-g4", "nl-g4", "gh-g4", "gm-g16", "gm-e2b", "gm-a4b", "mu-g16", "ink-gz")]
FILES += ["build/gguf/synth-y1-yarn.gguf"] + [SMALL + x + ".gguf" for x in ("llama", "qwen2", "qwen3moe", "qwen35", "qwen35moe", "qwen3next", "qwen4exp")]
FILES += [SMALL + "synth-ds-joined.gguf"]          # DeepSeek V4.1, with its table inside
FILES += ["build/asmbin/synth-s1-v2.asmbin", "build/asmbin/synth-q1-mixk.asmbin", "build/asmbin35/synth-q2-v3.asmbin"]
NUMBERS = [SMALL + "numbers-%s.gguf" % x for x in ("qwen35", "llama")]     # every number of the header, one by one: each reader serves one of the two
# how long a file takes beside the others (30), for even shares
LONG = {"qwen4exp.gguf": 180, "synth-y1-yarn.gguf": 90, "qwen35moe.gguf": 70, "qwen3moe.gguf": 65, "qwen35.gguf": 50, "synth-ink-gz.gguf": 50, "synth-ds-joined.gguf": 120}
NOT = {**dict.fromkeys(("nv", "rooms"), ("synth-gm-e2b.gguf", "synth-gm-a4b.gguf")), "metal": ("qwen4exp.gguf",)}         # of a family that a reader serves, the kinds that it has no kernels for
TABLE = FAM + "golden/qwen4-ud.gguf.ple"
MOST = 1 << 31                          # bytes of a file: what a case makes larger is no case
PROMPT = "Hello world, this is it"
# Qwen4's template with a vocabulary that has the word "user" and no merges that make it, as the small files': x86-64 takes the word's
# token, ARM64 spells it out as the tokenizer would. The real vocabularies have the merges.
RAW = ("qwen4exp",)
ACCEPTED = os.path.join(HERE, "accepted.txt")
NAN = b"the model's output is not finite"
NOTHING = "no answer"                   # what a file gives that an engine takes and that was made larger with zeros: all of its logits may be the same


def run(cmd, seconds, env=None, cwd=None):
    """run1; what takes too long among all the others gets five times as long by itself before it counts as hanging"""
    r = run1(cmd, seconds, env, cwd)
    if r[0] == "hang":
        with open(os.path.join(HAVE.get("tmp", tempfile.gettempdir()), "alone"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            r = run1(cmd, 5 * seconds, env, cwd)
    return r


def run1(cmd, seconds, env=None, cwd=None):
    """fuzz.run without a copy of this process for each program: that took longer than most programs run"""
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd)
    try:
        out, err = p.communicate(timeout=seconds); return p.returncode, out, err
    except subprocess.TimeoutExpired:
        p.kill(); return ("hang", *p.communicate())


def ready(out):
    """the numbers of the first READY frame that an engine sends the server: vocabulary, end tokens, the template's tokens"""
    if len(out) < 8 or out[5] != 0x81:
        return None
    n, = struct.unpack_from("<I", out); p = struct.unpack_from("<%dI" % (n // 4), out, 8)
    return [p[1], p[5], p[6]] + list(p[9:16 if n >= 64 else 9])


def last(err):
    lines = [x for x in err.decode("latin1").split("\n") if x.strip()]
    return next((x for x in lines if x.startswith("error")), lines[-1] if lines else "")[:300]


class Cpu:
    def __init__(self, name, bins, guard, run=""):
        self.name, self.bins, self.guard, self.run = name, bins, [guard] if guard else [], shlex.split(run)

    def serves(self, arch):
        return True

    def ask(self, arch, file, table, place):
        engine = self.guard + self.run + [self.bins[(arch in fuzz.IN_35 or arch == "asmbin35") and len(self.bins) > 1], "-m", file] + (["--ple", table] if arch == "qwen4exp" and table else [])
        logits = place + ".logits"
        rc, out, err = run(engine + ["-t", "2", "-c", "256", "-n", "2", "--exact", "-p", PROMPT, "--dump-logits", logits] + (["--raw"] if arch in RAW else []), 120)
        why = fuzz.judge(rc, b"", err)
        if why or rc and NAN not in err:
            return why and "FAIL " + why, last(err), None, None
        answer = NOTHING                                # (it took the file, and what came out is no answer)
        if not rc:
            with open(logits, "rb") as f:
                words = array.array("I", f.read())
            for i in range(len(words)):                 # (which of its NaNs a processor gives is its own business)
                if words[i] & 0x7FFFFFFF > 0x7F800000:
                    words[i] = 0x7FC00000
            answer = hashlib.sha256(out + words.tobytes()).hexdigest()[:16]
        if os.path.exists(logits):
            os.unlink(logits)
        rc, out, err = run(engine + ["-t", "3", "-c", "256", "-n", "3", "--fast", "--raw", "-p", PROMPT * 12], 120)
        why = fuzz.judge(rc, b"", err)
        if why or rc and b"--exact" not in err and NAN not in err:      # (a prompt of its own: its numbers may be none)
            return "FAIL fast mode: " + (why or last(err)), "", None, None
        rc, out, err = run(engine + ["-t", "1", "-c", "256", "--worker"], 120)
        return "runs", "", answer, ready(out)


class Gpu:
    name = "gpu"

    def __init__(self, program, guard):
        self.cmd = ([guard] if guard else []) + [program]

    # What the null family has kernels for.  Of the others it says no at the first launch: by then the front end (the CPU engine's own loader) and the
    # graph program have taken the file, and that is what "runs" says of them; what the kernels take is Trace's to say
    KERNELS = ("qwen3", "qwen35", "qwen4exp", "llama", "qwen2", "granite", "phi3", "nemotron_h")
    TOOK = re.compile(rb"ops: no kernel for an op \(ops_err 0x[0-9A-Fa-f]{6}02:")

    def serves(self, arch):
        return arch not in ("qwen3next", "deepseek41") and not arch.startswith("asmbin")

    def ask(self, arch, file, table, place):
        got = []
        for mode in ("TIE_EXACT", "TIE_FAST"):
            rc, out, err = run(self.cmd + ["-m", file] + (["--ple", table] if arch == "qwen4exp" and table else []) + ["-c", "auto", "-t", "1", "--worker"], 120, dict(os.environ, **{mode: "t"}))
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why:
                return "FAIL %s: %s" % (mode, why), last(err), None, None
            got.append(("runs", "", None, ready(out)) if b"tie-gpu: READY" in err else ("runs", "", None, None) if arch not in self.KERNELS and self.TOOK.search(err) else (None, last(err), None, None))
        return next((g for g in got if g[0]), got[0])


class Trace:
    name = "trace"

    def __init__(self, program, guard):
        self.cmd = ([guard] if guard else []) + [program]

    def serves(self, arch):
        return arch not in ("qwen3next", "deepseek41") and not arch.startswith("asmbin")

    def ask(self, arch, file, table, place):
        ids = place + ".ids"; got = []
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, 21))))
        os.makedirs(place + ".d", exist_ok=True)
        for mode in ("TIE_EXACT", "TIE_FAST"):
            env = dict(os.environ, TIE_MAX_SEQ="1024", **{mode: "t"}, **({"TIE_PLE_PATH": table} if arch == "qwen4exp" and table else {}))
            rc, out, err = run(self.cmd + [file, "ids", ids, "2"], 120, env, place + ".d")
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why:
                return "FAIL %s: %s" % (mode, why), last(err), None, None
            answer = None
            if rc == 0:
                with open(os.path.join(place + ".d", "trace.bin"), "rb") as f:
                    answer = hashlib.sha256(f.read()).hexdigest()[:16]
            got.append(("runs", "", answer, None) if rc == 0 else (None, last(err), None, None))
        return next((g for g in got if g[0]), got[0])


class Edges(Trace):
    """Whether the launches stay inside, for every file that is taken: two numbers of a file that are each allowed and don't fit each other show here"""
    CONTEXT = 64

    def ask(self, arch, file, table, place):
        folder = place + ".d"; ids = place + ".ids"; got = None, "", None, None
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, self.CONTEXT - 1))))
        os.makedirs(folder, exist_ok=True)
        for mode in ("TIE_EXACT", "TIE_FAST"):
            env = dict(os.environ, TIE_MAX_SEQ=str(self.CONTEXT), **{mode: "t"}, **({"TIE_PLE_PATH": table} if arch == "qwen4exp" and table else {}))
            rc, out, err = run(self.cmd + [file, "ids", ids, "2"], 120, env, folder)
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why or rc:
                got = ("FAIL %s: %s" % (mode, why) if why else got[0], last(err), None, None)
                if why:
                    return got
                continue
            got = "runs", "", None, None
            trace = os.path.join(folder, "trace.bin")
            with open(trace, "rb") as f:
                b = f.read()
            h, p = hashlib.sha256(), 0                  # of all but the weights and the graphs' own bytes
            while p < len(b):
                t, x = b[p:p + 1], struct.unpack_from("<Q", b, p + 8)[0]
                size = 1024 if t == b"L" else 0
                h.update(b[p:p + 16 + size] if size else b[p:p + 32] if t in b"AF" else t)
                p += 16 + size if size else 32 + (4 * x if t == b"S" else (struct.unpack_from("<Q", b, p + 16)[0] + 7 & ~7) if t in b"DH" else 0)
            try:
                os.close(os.open(os.path.join(HAVE["tmp"], "seen-" + h.hexdigest()), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            rc, out, err = run([sys.executable, os.path.join(ROOT, "scripts/gpu/xemu/edges.py"), self.cmd[-1], trace], 600)
            told = [x for x in out.decode("latin1").split("\n") if "outside" in x or "writes into" in x or "beside it" in x]
            if rc or told:
                return "FAIL %s: %s" % (mode, (told or [last(err or out)])[0][:300]), "", None, None
        return got


class Amd(Trace):
    """AMD's runtime (gfx11, gfx10 or gfx12: TIEOPS says which) on a card that runs nothing (g11run.sh, nullamd.o): what it takes, and that it ends with a line"""
    name = "amd"

    def serves(self, arch):
        return arch in ("qwen3", "llama")               # (what the packs for AMD have kernels for: families/programs.asm)

    def ask(self, arch, file, table, place):
        ids = place + ".ids"; got = []
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, 21))))
        for mode in ("TIE_EXACT", "TIE_FAST"):
            env = dict(os.environ, TIE_MAX_SEQ="1024", **{mode: "t"}, **({"TIE_PLE_PATH": table} if arch == "qwen4exp" and table else {}))
            rc, out, err = run(self.cmd + [file, "ids", ids, "2"], 120, env)
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why:
                return "FAIL %s: %s" % (mode, why), last(err), None, None
            got.append(("runs", "", None, None) if rc == 0 else (None, last(err), None, None))
        return next((g for g in got if g[0]), got[0])


class AmdEdges(Amd):
    """The same as Edges for AMD's launches: on the wave32 emulator, as the program submits them (gfx11's cosim.py --edges)"""
    name = "amd-edges"

    def __init__(self, program, guard):
        self.cmd = [program]
        self.gfx = re.search(r"ops_(gfx\d+)", program)[1]

    def ask(self, arch, file, table, place):
        folder = place + ".d"; ids = place + ".ids"; got = None, "", None, None
        os.makedirs(folder, exist_ok=True)
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, Edges.CONTEXT - 1))))
        try:                                            # (what launches go by: files that differ in the rest have the same ones, and one of them is looked at)
            g = fuzz.Gguf(file)
            h = hashlib.sha256(repr(([x for x in g.kv if not x[0].startswith(("tokenizer.", "general."))], len(g.tokens), g.tn)).encode()).hexdigest()
            os.close(os.open(os.path.join(HAVE["tmp"], "seen-" + h), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return None
        except Exception:                               # (no GGUF file for the test's reader: TIE's has the word)
            pass
        for mode in ("TIE_EXACT", "TIE_FAST"):
            env = dict(os.environ, TIE_MAX_SEQ=str(Edges.CONTEXT), TIE_CACHED="1", **{mode: "t"})
            cosim = os.path.join(ROOT, "gpu/bm/kernels", self.gfx, "tests/hw/cosim.py")
            rc, out, err = run([sys.executable, cosim, "--edges", place + ".seen", "--"] + self.cmd + [file, "ids", ids, "2"], 1200, env, folder)
            lines = err.decode("latin1").split("\n")
            told = [x for x in lines if x.startswith("cosim: ") and "; the program's exit status " not in x]
            if rc == "hang" or told or any("Traceback" in x for x in lines):
                return "FAIL %s: %s" % (mode, (told or [str(rc) + " " + last(err)])[0][:300]), "", None, None
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why:
                return "FAIL %s: %s" % (mode, why), last(err), None, None
            if rc == 0:
                got = "runs", "", None, None
        return got


class Nv:
    name = "nv"

    def __init__(self, folder):
        sys.path.append(os.path.join(ROOT, "gpu/arm64/tests"))
        import engine_test
        self.nv = engine_test; self.program, self.image = engine_test.build(folder)

    def serves(self, arch):
        return arch in ("qwen3", "qwen35", "qwen4exp", "gpt-oss", "qwen35moe", "nemotron_h", "nemotron_h_moe", "gemma4")

    def ask(self, arch, file, table, place):
        os.makedirs(place + ".d", exist_ok=True)
        if arch == "qwen4exp":                          # (it finds the table by the model's name)
            for name, of in ((place + ".nv", file), (place + ".nv.ple", table)):
                if os.path.lexists(name):
                    os.unlink(name)
                os.link(of, name)
            file = place + ".nv"
        gpu = self.nv.Gpu(self.image)
        try:
            rc, out, _ = self.nv.engine(self.program, gpu, file, [5, 6, 7], 1, 256, place + ".d", 120)
        except subprocess.TimeoutExpired:
            return "FAIL hangs", "", None, None
        except self.nv.Wrong as e:
            return "FAIL the driver's model: %s" % e, "", None, None
        if gpu.wrong:                                   # (the engine was told no, and may have ended with a line)
            return "FAIL the driver's model: %s" % gpu.wrong, "", None, None
        out = out if isinstance(out, bytes) else out.encode("latin1", "replace")
        why = fuzz.judge(rc, b"", b"error\n" + out)
        return ("FAIL " + why, "", None, None) if why else ("runs", "", None, None) if rc == 0 else (None, last(out), None, None)


class Rooms(Nv):
    name = "rooms"
    CONTEXT = 2048                                  # (memory comes in pages of 64 KiB: a cache that is too small has to be more than one)

    def __init__(self, folder, trace):
        super().__init__(folder); self.trace = trace

    def ask(self, arch, file, table, place):
        first = super().ask(arch, file, table, place)
        if first[0] != "runs":                          # (refused: which files, test-readers-nv judges; one that dies is wrong here, too)
            return first if first[0] else (None, *first[1:])
        e, folder = self.nv, place + ".d"
        file = place + ".nv" if arch == "qwen4exp" else file
        dense = arch in ("qwen3", "qwen35")
        for how in (e.EXACT if dense else e.NEW, e.FAST)[:2 if dense or arch == "gpt-oss" else 1]:
            r = e.beside(self.program, self.image, self.trace, file, list(range(1, 63)), 2, self.CONTEXT, folder, how, arch)
            if isinstance(r, str):
                return "FAIL %s mode: %s" % ("fast" if how == e.FAST else "exact", r[:300]), "", None, None
        return "runs", "", None, None


class Metal:
    name = "metal"

    def __init__(self, program):
        self.program = program

    def serves(self, arch):
        return arch not in ("deepseek41", "granitehybrid", "inkling2_loop", "qwen3next") and not arch.startswith("asmbin")

    def ask(self, arch, file, table, place):
        got = []
        for mode in ("--exact", "--fast"):
            rc, out, err = run([self.program, "-m", file, "-c", "256", mode, "--ids", "5,6,7", "-n", "2"] + (["--ple", table] if arch == "qwen4exp" and table else []), 120)
            why = fuzz.judge(rc, b"", b"error\n" + err)
            if why:
                return "FAIL %s: %s" % (mode, why), last(err), None, None
            got.append(("runs", "", None, None) if rc == 0 else (None, last(err), None, None))
        return next((g for g in got if g[0]), got[0])


class Go:
    name = "go"

    def __init__(self, tie):
        self.tie = tie

    def serves(self, arch):
        return not arch.startswith("asmbin")

    def ask(self, arch, file, table, place):
        rc, out, err = run([self.tie, "check", "--json", file] + (["--ple", table] if arch == "qwen4exp" and table else []), 120)
        if rc not in (0, 1, 2) or b"panic" in err or b"goroutine" in err:
            return "FAIL status %s: %s" % (rc, last(err)), "", None, None
        if rc:
            return None, last(err), None, None
        j = json.loads(out)
        return "runs", "", None, [j["vocab"], j["layers"], j["dim"], j["heads"], j["kv_heads"], j["head_dim"]]


class Python:
    name = "python"

    def serves(self, arch):
        return arch in ("qwen3", "qwen35")

    def ask(self, arch, file, table, place):
        out = place + ".asmbin"
        rc, _, err = run([sys.executable, os.path.join(ROOT, "scripts/gguf_to_asmbin.py"), file, out], 300)
        if rc == "hang" or rc not in (0, 1) or b"Traceback" in err and b"MemoryError" in err:
            return "FAIL status %s: %s" % (rc, last(err)), "", None, None
        if rc:
            return None, err.decode("latin1").strip().split("\n")[-1][:200], None, None
        with open(out, "rb") as f:
            h = f.read(64)
        os.unlink(out)
        dim, _, layers, heads, kv, head, vocab = struct.unpack_from("<7I", h, 8)
        return "runs", "", None, [vocab, layers, dim, heads, kv, head]


def load_file(path):
    return cases.Bin(path) if path.endswith(".asmbin") else cases.Numbers(path) if path in NUMBERS else fuzz.Gguf(path)


def the_gate(path):
    """what every reader has to say of the file's header (tests/gate, shared/model_rules.inc): yes, or no and which line"""
    (why, _, line, _), _ = gate.reference((*gate.of_file(path), 0, gate.LIMIT["GATE_MAX_TENSORS"]))
    return None if why else "runs", line.rstrip("\n"), None, None


def make(g, ops, path, place):
    """g with ops, at path; place: what fuzz_gguf.apply keeps from one call to the next"""
    if not isinstance(g, cases.Bin):
        return fuzz.apply(g, ops, path, place)
    with open(path, "r+b" if place.get("g") is g else "wb") as f:
        if place.get("g") is not g:
            f.write(g.b); place.update(g=g, was=[])
        for at, n in place["was"]:
            f.seek(at); f.write(g.b[at:at + n])
        place["was"] = []
        for at, *v in ops:
            if at == "cut":
                f.truncate(v[0]); place.clear()
            else:
                f.seek(at); f.write(bytes.fromhex(v[0])); place["was"].append((at, len(v[0]) // 2))


HAVE = {}                               # what the processes of work() have in common, by fork
MINE = {}                               # and what each has for itself


def one(job):
    """a file made and shown to every reader -> (its name, {engine: what it says} or None)"""
    what, how, ops, second = job
    name = "%s%s | %s" % ("table " if second else "", what, how)
    g = HAVE["file"]; made = HAVE["table"] if second else g
    if not MINE:
        MINE.update(at=os.path.join(HAVE["tmp"], "w%d" % os.getpid()), place={})
    file, place = MINE["at"] + ".gguf", MINE["place"]
    if place.get("g") is not made:
        place.clear()
    try:
        make(made, ops, file, place)
    except (OverflowError, struct.error, OSError):
        place.clear()
        return name, None
    if os.path.getsize(file) > MOST:
        return name, None
    model, table = (HAVE["base"], file) if second else (file, HAVE["whole"])
    said = {e.name: e.ask(g.arch, model, table, MINE["at"]) for e in HAVE["engines"] if e.serves(g.arch) and g.name not in NOT.get(e.name, ())}
    if ["fit"] not in ops:                              # without zeros put in, a number of the file did that
        said = {e: (None, "error: " + NAN.decode(), None, None) if x and x[2] == NOTHING else x for e, x in said.items()}
    if not g.arch.startswith("asmbin"):
        said["gate"] = the_gate(file)
    return name, {e: x for e, x in said.items() if x}


def work(engines, files, table, args, known):
    """{file: {"what | how": {engine: [verdict, line, answer, numbers]}}}"""
    out, n, t0 = {}, 0, time.monotonic()
    with tempfile.TemporaryDirectory(prefix="readers-", dir=args.tmp) as tmp:
        HAVE.update(table=table, engines=engines, tmp=tmp, whole=table and os.path.join(tmp, "table.gguf"))
        if table:
            fuzz.apply(table, [], HAVE["whole"])
        for path in files:
            g = HAVE["file"] = load_file(path); HAVE["base"] = os.path.join(tmp, "base.gguf"); make(g, [], HAVE["base"], {})
            todo = [(w, h, o, False) for w, h, o in (g.cases() if isinstance(g, cases.Numbers) else cases.cases_bin(g) if isinstance(g, cases.Bin) else cases.cases(g))]
            todo += [(w, h, o, True) for w, h, o in cases.cases(table)] if g.arch == "qwen4exp" and table else []
            todo = [t for t in todo if (args.every or cases.pick(t[0], t[1], g)) and any(x in "%s | %s" % t[:2] for x in args.only.split(","))]
            t1 = time.monotonic()
            with cf.ProcessPoolExecutor(args.jobs, multiprocessing.get_context("fork")) as pool:
                said = dict(pool.map(one, todo, chunksize=4))
            out[g.name] = {k: v for k, v in said.items() if v is not None}
            large = len(said) - len(out[g.name]); n += len(out[g.name])
            for f in os.listdir(tmp):                    # (the processes are gone; their copies of the file go too)
                if f.startswith("w") and f.endswith(".gguf"):
                    os.unlink(os.path.join(tmp, f))
            if args.first and judge({g.name: out[g.name]}, known, {e.name for e in engines}):
                break
            print("      %-24s %5d files in %4.0f s%s" % (g.name, len(out[g.name]), time.monotonic() - t1, ", %d too large to make" % large if large else ""), flush=True)
    print("      %d files in %.0f s" % (n, time.monotonic() - t0))
    return out


def taken(all_):
    """(file, what, engine) -> the changes that it takes"""
    out, every = {}, {}
    for file, said in all_.items():
        if file.startswith("numbers-"):             # (the gate has the word there)
            continue
        for name, by in said.items():
            what, how = name.split(" | ", 1)
            for e, (verdict, *_) in by.items():
                if e == "gate":
                    continue
                every.setdefault((file, what, e), []).append(how)
                if verdict == "runs":
                    out.setdefault((file, what, e), []).append(how)
    return {k: shorter(v, every[k]) for k, v in out.items()}


class But(frozenset):
    """all of the changes but these"""
    def __contains__(self, how):
        return not frozenset.__contains__(self, how)


def shorter(hows, every):
    """the changes that are taken, or those that are not: the shorter list"""
    hows = frozenset(hows); rest = frozenset(every) - hows
    return But(rest) if len("; ".join(rest)) + 8 < len("; ".join(hows)) else hows


def write(table, path):
    """a line for the files and readers that agree: what | files | readers | the changes that they take"""
    who = {}
    for (file, what, e), hows in table.items():
        who.setdefault((what, isinstance(hows, But), "; ".join(sorted(frozenset(hows)))), {}).setdefault(file, set()).add(e)
    rows = []
    for (what, but, hows), files in who.items():
        same = {}
        for file, es in files.items():
            same.setdefault(" ".join(sorted(es)), []).append(file)
        rows += [(what, " ".join(sorted(fs)), es, ("all but: " if but else "") + hows) for es, fs in same.items()]
    with open(path, "w") as f:
        f.write("# What each reader takes of the files that cases.py makes (run.py --every --record writes this; read what changes).\n"
                "# what is changed | in which files | readers | how. What isn't here, they refuse.\n")
        f.writelines(" | ".join(r) + "\n" for r in sorted(rows))


def load(path):
    """(file, what, reader) -> the changes that it takes"""
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    what, files, es, hows = line.rstrip("\n").split(" | ", 3)
                    hows = But(filter(None, hows[9:].split("; "))) if hows.startswith("all but: ") else frozenset(hows.split("; "))
                    out.update({(file, what, e): hows for file in files.split() for e in es.split()})
    return out


# Keys whose number the GPU's launches have and the CPU engines' logits need not show, though both read it.
OTHER = {
    "context_length": "the room for the cache: a launch has its size",
    "rope.scaling.original_context_length": "goes by the context asked for, and the two are not asked for the same",
    "attention.indexer.head_count": "nothing is left out of a prompt this short, whatever the indexer says",
    "attention.indexer.key_length": "the same", "attention.indexer.top_k": "the same",
    "attention.qk_clip": "a limit that these numbers don't reach", "attention.relative_clip": "the same",
}
NONE = dict.fromkeys(("synth-gm-g16.gguf", "synth-gm-e2b.gguf"), ("expert_used_count", "expert_feed_forward_length"))   # files without experts


# Tensors in front of a sigmoid. Read as another type or from another place, their rows have scales that are no numbers, and a sigmoid
# makes an ordinary number of those, another one on x86-64 than on ARM64: the check of the logits doesn't see it.
GATES = tuple("tensor %s.weight" % x for x in ("attn_gate", "output_hc_up", "output_hc_down", "hc_attn_up", "hc_ffn_up"))


# The files with one more tensor of the same bytes, under each of the names (cases.py of_unused)
TWINS = re.compile(r"(of (no layer|a layer too many|layer |another part|64 letters)|with (no name|a control character|a used one's name)|a used one as .*, too)(?!.*, twice)")


# What an engine says of a file with a weight that is an infinity or a NaN: a file that ran before may have one where it reads now
FINITE = re.compile(r"(?:number|value) that is not finite")


# a refusal of the gate's, whatever it is about
LINE = re.compile(r"error: model file(?:, (?:key|tensor) .*)?: (?:%s)" % "|".join(re.escape(text) for _, text in gate.WHY.values()), re.S)


def by_the_gate(file, name, by):
    """The gate has the first word: what it refuses every reader refuses, with its line, and what it lets through nobody refuses with such a line"""
    want, line = by["gate"][:2]
    for e, (verdict, said, *_) in by.items():
        said = re.sub("^tie(-nv|-metal)?: ", "error: ", said or "")            # (a program's name in front of what it says)
        if e == "gate" or verdict and verdict != "runs" or name.startswith("table ") and e == "python":     # (it reads the model alone)
            continue
        if want is None and verdict:
            yield "%s takes %s | %s, and the gate says: %s" % (e, file, name, line)
        elif want is None and said != line and e != "python" and line != "error: model file: " + gate.WHY["MAGIC"][1]:
            # (the converter's words are its own; and without GGUF's first word a file is of another kind, which some read)
            yield "%s, %s | %s: %s, and the gate says: %s" % (e, file, name, said or "no line", line)
        elif want and LINE.fullmatch(said):
            yield "%s, %s | %s: %s, and the gate lets it through" % (e, file, name, said)


def judge(all_, known, names):
    """everything that is wrong: [(kind, text)]"""
    wrong = []
    for file, said in all_.items():
        whole = said.get("file | as it is", {})
        for e, x in whole.items():
            if x[0] is None:
                wrong.append(("takes", "%s refuses %s as it is: %s" % (e, file, x[1])))
        for name, by in said.items():
            what, how = name.split(" | ", 1)
            wrong += [("gate", t) for t in by_the_gate(file, name, by)] if "gate" in by else []
            by = {e: x for e, x in by.items() if e != "gate"}
            for e, (verdict, line, answer, numbers) in by.items():
                if verdict and verdict.startswith("FAIL"):
                    wrong.append(("dies", "%s, %s | %s: %s %s" % (e, file, name, verdict[5:], line)))
                    continue
                if known is not None and e in names and not file.startswith("numbers-"):
                    was = how in known.get((file, what, e), ())
                    if was and any(FINITE.search(x[1] or "") for x in by.values()):   # (its rows are read from another place, or as another type; the trace's last line is a shorter one)
                        continue
                    if was != (verdict == "runs"):
                        wrong.append(("takes", "%s, %s | %s: %s" % (e, file, name, "refused now: " + line if was else "taken now, and wasn't")))
            for e, x in by.items() if what == "file" and how in cases.SAME else ():
                if whole.get(e, (None,))[0] == "runs" and (x[0] != "runs" or e in ("x86", "a64") and x[2] != whole[e][2]):
                    wrong.append(("sees", "%s | %s: the same model for %s, and %s" % (file, name, e, "another answer" if x[0] == "runs" else "refused: %s" % x[1])))
            runs = {e: x for e, x in by.items() if x[0] == "runs"}
            if what.endswith("_rms_epsilon") and how == "bits 7fc00000":        # every number after it is a NaN
                wrong += [("sees", "%s | %s: %s answers, out of numbers that are none" % (file, name, e)) for e in runs if e in ("x86", "a64")]
            if "x86" in runs and "a64" in runs and runs["x86"][2] != runs["a64"][2] and what not in GATES:
                wrong.append(("sees", "%s | %s: x86-64 and ARM64 compute other logits" % (file, name)))
            # (an engine may send the file's data in one piece, an unread tensor's too: what lies behind it has other addresses then.  So the launches of
            # a file with one more tensor are held against those of its twin, with the same bytes under a name that says nothing)
            twin = said.get("unused tensor | of a layer", {}).get("trace", (None,) * 4)[2]
            if what == "unused tensor" and TWINS.match(how) and "trace" in runs and twin and runs["trace"][2] != twin:
                wrong.append(("sees", "%s | %s: the GPU's runtime launches something else for the name of a tensor that nobody reads" % (file, name)))
            key = what.split(".", 1)[-1]
            if "trace" in runs and "trace" in whole and not what.startswith(("tokenizer.", "file", "tensor", "table", "unused tensor")) and key not in OTHER and key not in NONE.get(file, ()):
                for e in ("x86", "a64"):                # (the trace has every launch and its numbers, and no weights)
                    if e in runs and e in whole and (runs[e][2] != whole[e][2]) != (runs["trace"][2] != whole["trace"][2]):
                        one, other = (e, "the GPU's runtime") if runs[e][2] != whole[e][2] else ("the GPU's runtime", e)
                        wrong.append(("sees", "%s | %s: another answer for %s, and the same as before for %s" % (file, name, one, other)))
                        break
            told = {e: x[3] for e, x in runs.items() if e in ("x86", "a64", "gpu") and x[3]}
            if len({tuple(v) for v in told.values()}) > 1:
                wrong.append(("sees", "%s | %s: %s" % (file, name, ", ".join("%s says %s" % kv for kv in sorted(told.items())))))
            if "go" in runs and told and runs["go"][3][0] > max(v[0] for v in told.values()):
                wrong.append(("sees", "%s | %s: tie check says %d tokens, the engine %s" % (file, name, runs["go"][3][0], told)))
            if "go" in runs and "python" in runs and runs["go"][3] != runs["python"][3]:
                wrong.append(("sees", "%s | %s: tie check says %s, the converter %s" % (file, name, runs["go"][3], runs["python"][3])))
    return wrong


def share(files, part):
    """the Kth of N shares, by the files' names alone: every job finds the same ones"""
    k, n = map(int, part.split("/"))
    if not 1 <= k <= n:
        sys.exit("run.py: --part %s: K/N, K from 1 to N" % part)
    shares = [[0, []] for _ in range(n)]
    for f in sorted(files, key=lambda f: (-LONG.get(os.path.basename(f), 30), f)):
        least = min(shares, key=lambda s: s[0]); least[0] += LONG.get(os.path.basename(f), 30); least[1].append(f)
    return [f for f in files if f in shares[k - 1][1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("x86", "x86-35", "a64", "gpu", "trace", "edges", "rooms", "amd", "amd-edges", "metal", "go", "guard"):
        ap.add_argument("--" + x, type=os.path.abspath)
    ap.add_argument("--nv", action="store_true"); ap.add_argument("--python", action="store_true"); ap.add_argument("--every", action="store_true"); ap.add_argument("--a64-run", default="")
    ap.add_argument("--record", action="store_true"); ap.add_argument("--first", action="store_true", help="no further than the first file with something wrong"); ap.add_argument("--only", default=""); ap.add_argument("--json"); ap.add_argument("--with", dest="other", action="append", default=[])
    ap.add_argument("--part", default="1/1"); ap.add_argument("--jobs", type=int, default=os.cpu_count()); ap.add_argument("--tmp"); ap.add_argument("--most", type=int, default=40, help="lines of each kind that are shown")
    ap.add_argument("files", nargs="*", help="other files than FILES"); ap.add_argument("--also", action="append", default=[], help="and this one")
    args = ap.parse_args(); os.chdir(ROOT)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    every = args.files or [f for f in FILES + NUMBERS if os.path.exists(f)]
    gone = [f for f in FILES + NUMBERS if not os.path.exists(f)] if not args.files else []
    missing = set(keys.families()) - {load_file(f).arch for f in every}
    if not args.files and (gone or missing):
        sys.exit("run.py: no file %s, no family %s" % (", ".join(gone) or "is missing", ", ".join(sorted(missing)) or "is missing"))
    if args.part != "1/1" and args.record:
        sys.exit("run.py: --record needs all files")
    every = share(every + args.also, args.part)
    table = fuzz.Gguf(TABLE) if os.path.exists(TABLE) else None
    engines = []
    with tempfile.TemporaryDirectory(prefix="nv-") as folder:
        if args.x86:
            engines.append(Cpu("x86", [args.x86, args.x86_35], args.guard))
        if args.a64:
            engines.append(Cpu("a64", [args.a64], args.guard, args.a64_run))
        engines += [Gpu(args.gpu, args.guard)] if args.gpu else []
        engines += [Trace(args.trace, args.guard)] if args.trace else []
        engines += [Edges(args.edges, None)] if args.edges else []
        engines += [Amd(args.amd, args.guard)] if args.amd else []
        engines += [AmdEdges(args.amd_edges, None)] if args.amd_edges else []
        engines += [Nv(folder)] if args.nv else []
        engines += [Rooms(folder, args.rooms)] if args.rooms else []
        engines += [Metal(args.metal)] if args.metal else []
        engines += [Go(args.go)] if args.go else []
        engines += [Python()] if args.python else []
        if not engines and not args.other:
            ap.error("give a reader")
        known = None if args.record or args.edges or args.rooms or args.amd_edges else load(ACCEPTED)   # (--edges, --rooms, --amd-edges: other files and another context)
        all_ = work(engines, every, table, args, known) if engines else {}
    for path in args.other:
        with open(path) as f:
            for file, said in json.load(f).items():
                for name, by in said.items():
                    here = all_.setdefault(file, {}).setdefault(name, {})
                    if here.get("gate", by.get("gate")) != by.get("gate") and "gate" in by and here["gate"] != tuple(by["gate"]):
                        sys.exit("run.py: %s has other files than these: %s | %s: make it again" % (path, file, name))
                    here.update(by)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(all_, f, indent=0)
    names = {e for said in all_.values() for by in said.values() for e in by} - {"gate"}
    wrong = judge(all_, known, names)
    if args.record:
        old = {k: v for k, v in load(ACCEPTED).items() if k[2] not in names}
        write({**old, **taken(all_)}, ACCEPTED)
    for kind in ("dies", "gate", "takes", "sees"):
        lines = [t for k, t in wrong if k == kind]
        for t in lines[:args.most]:
            print("FAIL  %s" % t)
        if len(lines) > args.most:
            print("      ... and %d more of these" % (len(lines) - args.most))
    n = sum(len(by) for said in all_.values() for by in said.values()); runs = sum(x[0] == "runs" for said in all_.values() for by in said.values() for x in by.values())
    print("readers: %s; %d answers, %d of them \"runs\", %d wrong" % (" ".join(sorted(names)), n, runs, len(wrong)))
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
