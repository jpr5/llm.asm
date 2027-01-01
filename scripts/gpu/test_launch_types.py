#!/usr/bin/env python3
"""test_launch_types.py PACK=ENGINE[,SMS] .. [options] -- each launch's kernel reads the type that its matrix has: no GPU, no weights.

ENGINE is tieops linked against a driver that writes down what would start, and where each tensor of the file lies on the GPU and in what form:
the tracing NVRM with TRACE_TENSORS=1 (scripts/gpu/trace/link.sh, link120.sh), AMD's launchamd.o (scripts/gpu/g11run.sh), or tie-nv, the ARM64
engine, built with the model of a DGX Spark (gpu/spark/tests/sys_model.s).  The files are holes behind the headers of the models that people run
(tests/real-headers.json.xz, tests/exact/gpu/real_files.json), with those files' own widths, as they are and with some of their matrices in
other types (header_files.py).  Beside them small files of each family in which no two of a model's numbers are the same, as far as the kernels
let them differ (apart-gpu-* of tests/exact/models_test.py).  SMS: as on a card with so many SMs.

  kernels   every address among a launch's arguments that lies in a tensor has to be of a form that gpu/bm/kernels/reads.tsv says the kernel
            reads.  A kernel without a line there fails, and so does one that reads weights and gets none
  exact     a prompt in exact mode reads each matrix of a layer in the form that docs/EXACT.md gives it: Q4_K as it is, all else as Q8_0 rows;
            q, k and v (but for the layers of Qwen3.5, Qwen4 and Qwen's mixtures, where each goes by its own), and gate and up, are of one form, by those of them that the layer reads.  Muse Glimmer reads
            q, k, v and gate as one matrix, whose launches name its first row alone: by all four
            near-FAMILY-KIND-ODD-in-BASE: small files in which the matrices of one kind are in another type than all others of their layers
  ends      a file that the engine starts with has a launch list for every prompt: "no kernel for an op" fails

The lengths: 1 to 5, both sides of each multiple of 64 and what lies between two of them when the launches there aren't the same ones, by
halving: so both sides of every length at which a kernel changes.  (Its tiles are of 64 and 128 tokens.)

  --short          each header as it is, with a Q4_K_M file's mix, and with Q5_K in the feed-forward's or the experts' second matrices,
                   and each near-* file with Q6_K beside Q4_K
  --only REGEX     the files whose names have it          --modes fast,exact    --max N   prompts up to so many tokens (default 512)
  --save FILE      what was seen, as JSON                 --read FILE ..        judge such files again, without an engine
  --known FILE     failures that are known (launch_types_known.txt): they are printed, and don't count; one that is gone from all files does
  --plant          instead: the engines (sm86's) with the comparison left out by which a Q5_K ffn_down doesn't go to Q4_K's kernel, as up to
                   v0.9.3: has to be found, and for that reason
  --jobs N         -v   every file"""
import argparse
import bisect
import collections
import concurrent.futures
import ctypes
import functools
import json
import lzma
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(HERE, "xemu"), HERE, os.path.join(HERE, ".."), os.path.join(ROOT, "tests/exact/gpu"), os.path.join(ROOT, "tests/exact")]
import header_files  # noqa: E402
import models_test  # noqa: E402
import replay  # noqa: E402
import test_real_files  # noqa: E402
import test_real_headers as real  # noqa: E402

READS = os.path.join(ROOT, "gpu/bm/kernels/reads.tsv")
TYPE = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 21: "IQ3_S", 23: "IQ4_XS",
        30: "BF16", 39: "MXFP4", 40: "NVFP4"}
LAYOUT = {2: "Q8", 3: "Q8", 5: "Q4", 6: "Q50"}                  # (ops.inc LAY_*: rows made at load; 0 the pack's own, 1 the file's bytes, 4 in the host's memory)
OWN = {"Q8_0": "Q8", "Q4_K": "Q4", "Q6_K": "Q6"}                # the pack's own rows of these; all other types' are the file's blocks
BLOCKS = ("Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL")   # .file: a kernel reads them as the file has them


def form(kind, layout):
    """how the rows at an address look (reads.tsv)"""
    t = TYPE.get(kind, "type %d" % kind)
    if layout == 5 and t == "Q6_K":                             # (tie-nv makes the pack's own rows of these at load, too: a dense Qwen3.5's, fast mode)
        return "Q6"
    return LAYOUT.get(layout) or (OWN[t] if layout == 0 and t in OWN else t + ".file" if t in BLOCKS else t)


def kernels(gfx=False):
    """name -> (forms it reads, forms it writes at load, whether its rows may be another kernel's), or None"""
    lines = []
    with open(READS) as f:
        for l in f:
            if l.strip() and not l.startswith("#"):
                name, pack, what = l.rstrip("\n").split("\t")
                reads, _, makes = what.partition(">")
                lines.append((re.compile(name), pack, set(reads.replace("?", "").split()) - {"-"}, set(makes.split()), "?" in what))

    def find(name):
        short = re.sub("^(q35_|ma_)", "", name)
        return next((x[2:] for x in lines if x[1] in ("*", "gfx" if gfx else "") and (x[0].fullmatch(name) or x[0].fullmatch(short))), None)
    return find


SMALL = ("synth-ink-gf", "synth-ink-g3", "synth-ink-gz")
SHORT = r"^(?!whole-|near-)[^@]*(@(others-Q6_K|ffdown-Q5_K|down-Q5_K|all-Q4_K))?$|^near-.*-Q6_K-in-Q4_K$"
# near(): the families whose graph programs take a matrix in more than one type, by their files apart-gpu-NAME of tests/exact/models_test.py: the family's name
# in a file, the types that they take for each matrix, and what stays in Q8_0.  (gpt-oss, Inkling 2 and Nemotron's experts have one block type here)
Q468, Q456 = ("Q4_K", "Q6_K", "Q8_0"), ("Q4_K", "Q6_K", "Q5_K")
NEAR = {"qwen3": ("qwen3", Q468), "granite": ("granite", Q468), "phi3": ("phi3", Q456), "granite4h": ("granitehybrid", Q468), "nemotron": ("nemotron_h", Q468),
        "gemma4": ("gemma4", Q468), "gemma4-moe": ("gemma4", Q468, "ffn_down_exps"), "muse": ("muse-glimmer", Q468), "qwen35": ("qwen35", Q456),
        "qwen35-moe": ("qwen35moe", Q468), "qwen3-moe": ("qwen3moe", Q468), "qwen4": ("qwen4exp", Q468)}
RECORD = 112                    # (ops.inc TR_SIZE)


class Spark:
    """tie-nv, the ARM64 engine, against the model of a DGX Spark (gpu/arm64/tests/engine_test.py), as it starts there"""
    HOW = {"fast": "51", "exact": "35"}         # (main.s's last argument)

    def __init__(self, path):
        sys.path.insert(0, os.path.join(ROOT, "gpu/arm64/tests"))
        import engine_test
        self.test, self.path, self.names = engine_test, os.path.abspath(path), engine_test.kernel_names()
        with open(os.path.join(os.path.dirname(self.path), "src/kernels120.bin"), "rb") as f:
            self.image = f.read()

    def go(self, sms, model, mode, n, folder):
        gpu = self.test.Gpu(self.image)
        with open(folder + "/tensors", "w+b") as t:
            os.dup2(t.fileno(), 197)            # (sys_model.s writes the engine's tables there)
            try:
                code, said, _ = self.test.engine(self.path, gpu, model, [300 + i for i in range(n)], 1, 1024, folder, more=("-", self.HOW[mode]))
            finally:
                os.close(197)
            t.seek(0)
            b = t.read()
        if code or gpu.wrong or len(b) != 8192 * (48 + 64):
            return code or 1, "%s %s" % (gpu.wrong or "", said), []
        table = []
        for i in range(8192):
            rows, kind = struct.unpack_from("<QQ", b, 48 * i + 24)
            table += places(i, kind, rows, *struct.unpack_from("<QIIQII", b, 8192 * 48 + 64 * i))
        table.sort()
        return 0, said, [(self.names[l["at"]], found(table, l["const"][0x160:])) for l in gpu.list]


LIBC = ctypes.CDLL(None)


def same_places():
    """the engine's own memory where it always is: at a random address (0x7800........) two counts side by side among a launch's
    arguments would be one in Qwen4's table, once in some hundred runs"""
    LIBC.personality(0x40000)                   # (ADDR_NO_RANDOMIZE)


class Engine:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        out = subprocess.run(["nm", self.path], capture_output=True, text=True, check=True).stdout
        self.syms = sorted((int(p[0], 16), p[2].startswith(("k_", "q35_k_", "ma_k_")), p[2]) for p in map(str.split, out.splitlines()) if len(p) == 3)
        self.of = {n: a for a, _, n in self.syms}
        self.amd = next((n for n in self.of if re.fullmatch(r"gfx\d+_code_start", n)), None)
        images = {self.amd: self.amd.replace("start", "end")} if self.amd else replay.IMAGES
        self.images = [(s, self.of[e] - self.of[s]) for s, e in images.items() if s in self.of]
        self.syms = [x for x in self.syms if x[1] and not x[2].endswith("_kd")] if self.amd else self.syms
        self.at = [a for a, *_ in self.syms]

    def kernel(self, program, allocation):
        image = replay.image_in(allocation[1], self.images)
        if image is None:
            return "?"
        va = self.of[image[0]] + program - allocation[0]
        return self.syms[bisect.bisect_right(self.at, va) - 1][2]


def tensors(path):
    """[(first byte, end, type, layout, number of the tensor)], sorted"""
    b = open(path, "rb").read()
    out = []
    for i in range(0, len(b), RECORD):
        kind, _, rows = struct.unpack_from("<IQQ", b, i + 12)
        out += places(i // RECORD, kind, rows, *struct.unpack_from("<QII", b, i + 40), *struct.unpack_from("<QII", b, i + 64))
    return sorted(out)


def places(i, kind, rows, va, stride, layout, va2, layout2, stride2):
    return [(v, v + rows * s, kind, l, i) for v, l, s in ((va, layout, stride), (va2, layout2, stride2)) if v and s]


def found(table, args):
    """((the tensor's number, its form), ..) for the addresses among the arguments"""
    got = []
    for o in range(0, len(args) - 7, 8):
        v, = struct.unpack_from("<Q", args, o)
        k = bisect.bisect_right(table, (v, 1 << 62)) - 1
        if k >= 0 and v < table[k][1]:
            got.append((table[k][4], form(*table[k][2:4])))
    return tuple(got)


def launches(engine, folder):
    """[(kernel, ((where among its arguments, type, layout), ..))] of a trace"""
    b, table, known, out = open(folder + "/trace.bin", "rb").read(), tensors(folder + "/tensors.bin"), [], []
    p = 0
    while p < len(b):
        kind = b[p:p + 1]
        if kind == b"L":
            if engine.amd:
                (program,), c, size = struct.unpack_from("<Q", b, p + 8), b[p + 32:p + 544], 544
            else:
                (program,), c, size = struct.unpack_from("<Q", b, p + 16 + 192), b[p + 272 + 0x160:p + 1040], 1040
                program &= (1 << 49) - 1
            i = bisect.bisect_right(known, (program, 1 << 62)) - 1
            out.append((engine.kernel(program, known[i]), found(table, c)))
            p += size
            continue
        x, y = struct.unpack_from("<QQ", b, p + 8)
        p += 32 + (4 * x if kind == b"S" else 0)
        if kind == b"A":
            bisect.insort(known, (x, y))
    return out


def run(engine, sms, model, mode, n, folder):
    """-> status, what the engine said, its launches"""
    if isinstance(engine, Spark):
        return engine.go(sms, model, mode, n, folder)
    for x in ("trace.bin", "tensors.bin"):
        if os.path.exists(folder + "/" + x):
            os.unlink(folder + "/" + x)
    with open(folder + "/ids", "w") as f:
        f.write(",".join(str(300 + i) for i in range(n)))
    env = dict(os.environ, TIE_MAX_SEQ="1024", TIE_CHUNK="512", TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="0")
    if sms:
        env["TIE_SMS"] = sms
    if os.path.exists(model[:-5] + ".ple"):
        env["TIE_PLE_PATH"] = model[:-5] + ".ple"
    r = subprocess.run([engine.path, model, "ids", "ids", "1"], cwd=folder, env=env, capture_output=True, timeout=600, preexec_fn=same_places)
    code = r.returncode or not os.path.exists(folder + "/tensors.bin")
    return code, r.stderr.decode("utf-8", "replace"), [] if code else launches(engine, folder)


def models(only):
    """the files: (name, family, its tensors' names and types, how to write it at a path)"""
    with lzma.open(real.RECORD) as r:
        record = json.loads(r.read())
    for f in record:
        if f["arch"] == "-":
            continue
        name = os.path.basename(f["file"])[:-len(".gguf")]
        table = next((t for t in record if t["arch"] == "-" and f["arch"] == "qwen4exp" and
                      (t["repo"], os.path.dirname(t["file"])) == (f["repo"], os.path.dirname(f["file"]))), None)
        for change in [None] + header_files.CHANGES:
            full = name + ("@%s-%s" % change if change else "")
            g = re.search(only, full) and (header_files.changed(f, *change) if change else f)
            if g:
                yield full, f["arch"], None, real.write, (g,), table
    with open(os.path.join(ROOT, "tests/exact/gpu/real_files.json")) as f:
        for name, x in json.load(f).items():
            if re.search(only, "whole-" + name):
                yield "whole-" + name[:-len(".gguf")], x["keys"][0][2], None, test_real_files.write, (x["keys"], x["tensors"]) + test_real_files.shape_of(x["keys"]), None
    for name in SMALL:
        if re.search(only, name):
            yield name, "inkling", None, small, (name,), None
    for name in models_test.CASES:
        if name.startswith("apart-gpu-") and re.search(only, name):
            yield name, None, None, apart, (name,), None
    for name, (family, types, *keep) in NEAR.items() if not only or "near-" in only else ():
        for kind in kinds(name, keep):
            for base in types:
                for odd in types:
                    full = "near-%s-%s-%s-in-%s" % (name, kind, odd, base)
                    if odd != base and re.search(only, full):
                        yield full, family, None, near, (name, kind, base, odd, keep), None


def small(path, name):
    """a small model of a family that has no header in the record (Inkling 2)"""
    d = os.path.dirname(path)
    subprocess.run([sys.executable, os.path.join(ROOT, "tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", name + ".gguf"], check=True, stdout=subprocess.DEVNULL)
    os.replace("%s/%s.gguf" % (d, name), path)


def apart(path, name):
    """a case of models_test.py; Qwen4's has its table beside it"""
    made = models_test.CASES[name]["build"]()
    model, table = made if isinstance(made, tuple) else (made, None)
    with open(path, "wb") as f:
        f.write(model)
    if table:
        for p in os.path.join(os.path.dirname(path), "m.ple"), path + ".ple":      # (where engine_test.py looks for it)
            with open(p, "wb") as f:
                f.write(table)


def family_of(path):
    """general.architecture, a file's first key in all that we write"""
    with open(path, "rb") as f:
        return re.search(rb"general\.architecture\x08\0\0\0.\0{7}([a-z0-9_-]+)", f.read(4096), re.S)[1].decode()


def own_kv(path):
    """how many layers have k and v of their own: Gemma 4's last ones read an earlier one's"""
    with open(path, "rb") as f:
        said = dict(re.findall(rb"\.(block_count|attention\.shared_kv_layers)\x04\0\0\0(.{4})", f.read(1 << 16), re.S))
    return int.from_bytes(said[b"block_count"], "little") - int.from_bytes(said.get(b"attention.shared_kv_layers", b""), "little")


@functools.lru_cache(maxsize=None)
def whole(name):
    """models_test, and a file of it in parts: (its head, its tensors), and Qwen4's table"""
    sys.path[:0] = [os.path.join(ROOT, "tests/exact")]
    import models_test as m
    blob = m.CASES["apart-gpu-" + name]["build"]() if name != "nemotron" else m.nemotron(       # (its rows there are too short for these types)
        dim=256, hidden=512, pattern="MFA", heads=10, kvh=2, hd=128, H=16, P=80, N=128, G=8)
    blob, *table = blob if isinstance(blob, tuple) else (blob,)
    return m, m.S.parse(blob), table


def of_kind(m, name, tensor):
    """the kind of a layer's matrix, or None: q goes with k, and gate with up, where every engine refuses a file in which they differ"""
    n, dims, t, _ = tensor
    if not n.startswith("blk.") or len(dims) < 2 or dims[0] % 256 or t in (m.F32T, m.F16T, m.BF16T) or ".nextn." in n:
        return None
    return ({"attn_k": "attn_q", "ffn_up": "ffn_gate"} if name in m.PAIRS else {}).get(m.S.kind(n), m.S.kind(n))


def kinds(name, keep):
    m, (_, tens), _ = whole(name)
    return sorted({of_kind(m, name, t) for t in tens} - {None, *keep})


def near(path, name, kind, base, odd, keep):
    """a family's file whose matrices of one kind are in type odd, and all others of its layers in type base; its embedding and its head in Q6_K,
    which every program takes"""
    m, (head, tens), table = whole(name)
    number, out = {"Q4_K": m.Q4K, "Q5_K": m.Q5K, "Q6_K": m.Q6K, "Q8_0": m.Q8}, []
    for n, dims, t, data in tens:
        k = of_kind(m, name, (n, dims, t, data))
        if k and k not in keep or n in ("token_embd.weight", "output.weight"):
            t = number[odd if k == kind else base] if k else m.Q6K
            rows = int(math.prod(map(int, dims[1:])))
            data = bytes(rows * dims[0] // 256 * {m.Q4K: 144, m.Q5K: 176, m.Q6K: 210, m.Q8: 272}[t])
        out.append([n, dims, t, data])
    for at, b in zip((path, path[:-5] + ".ple"), [m.S.emit(head, out)] + table):
        with open(at, "wb") as f:
            f.write(b)


def lengths(ask, most):
    """ask(n) for the lengths that the head says"""
    marks = [n for n in [1, 2, 3, 4, 5] + sorted(64 * k + d for k in range(1, most // 64 + 1) for d in (0, 1)) if n <= most]
    got = {n: ask(n) for n in marks}
    todo = list(zip(marks, marks[1:]))
    while todo:
        a, b = todo.pop()
        if b - a > 1 and got[a] != got[b]:
            m = (a + b) // 2
            got[m] = ask(m)
            todo += [(a, m), (m, b)]
    return got


def names(path):
    """[(name, type)] of a file's tensors, in its order"""
    with open(path, "rb") as f:
        num = lambda c: struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]  # noqa: E731
        _, tensors_, keys = struct.unpack("<QQQ", f.read(24))
        for _ in range(keys):
            f.seek(num("Q"), 1)
            t = num("I")
            t, n = (num("I"), num("Q")) if t == 9 else (t, 1)
            if t != 8:
                f.seek(n * {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t], 1)
            else:
                for _ in range(n):
                    f.seek(num("Q"), 1)
        out = []
        for _ in range(tensors_):
            name = f.read(num("Q")).decode()
            f.seek(8 * num("I"), 1)
            out.append((name, TYPE.get(num("I"), "?")))
            f.seek(8, 1)
    return out


def one(engine, sms, model, mode, most, folder):
    """-> {(kernel, its tensors and their forms): the shortest prompt}, [(length, status)] of the runs that failed, what the engine said, lengths, changes"""
    seen, failed, said, tried = {}, [], "", 0

    def ask(n):
        nonlocal said, tried
        if tried and not seen:
            return None                         # (a file that isn't taken)
        code, words, got = run(engine, sms, model, mode, n, folder)
        said, tried = words if code or not said else said, tried + 1
        if code:
            failed.append((n, code))
            return None
        for launch in got:
            seen[launch] = min(n, seen.get(launch, n))
        return got
    got = lengths(ask, most)
    at = sorted(got)
    last = [x for x in said.splitlines() if x.startswith("ops: ")][-1:] or said.splitlines()[-1:] or [""]
    return [[k, w, n] for (k, w), n in seen.items()], failed, last[0], len(got), sum(got[a] != got[b] for a, b in zip(at, at[1:]))


def every(job):
    """one file on every pack, in every mode"""
    (name, family, _, write, what, table), packs, modes, most = job
    out = []
    with tempfile.TemporaryDirectory() as d:
        write(d + "/m.gguf", *what)
        if table:
            real.write(d + "/m.ple", table)
            os.link(d + "/m.ple", d + "/m.gguf.ple")        # (where engine_test.py looks for it)
        have, family = names(d + "/m.gguf"), family or family_of(d + "/m.gguf")
        for pack, path, sms in packs:
            for mode in modes:
                seen, failed, said, n, changes = one(ENGINES[path], sms, d + "/m.gguf", mode, most, d)
                out.append({"pack": pack, "gfx": bool(getattr(ENGINES[path], "amd", None)), "mode": mode, "file": name, "family": family, "seen": seen, "failed": failed, "said": said,
                            "lengths": n, "changes": changes, "tensors": have if seen else [], "own_kv": own_kv(d + "/m.gguf")})
    return out


GROUPS = re.compile(r"blk\.(\d+)\.(?:(attn_[qkv])|(ffn_gate|ffn_up)|(attn_output|attn_qkv|attn_gate|ffn_down))\.weight$")
SAME = {"Q4": "Q4", "Q4_K.file": "Q4", "Q8": "Q8", "Q8_0.file": "Q8"}


def judge(r, find):
    """what is wrong in one file's runs: lines"""
    out, forms = [], collections.defaultdict(dict)
    for kernel, what, n in r["seen"]:
        line = find(kernel)
        if line is None:
            out.append("%s has no line in reads.tsv" % kernel)
            continue
        reads, makes, others = line
        for i, f in what:
            name = r["tensors"][i][0] if i < len(r["tensors"]) else "tensor %d" % i
            if f not in reads | makes:
                out.append("%s reads %s, and %s is %s (%d tokens)" % (kernel, " or ".join(sorted(reads)) or "no weights", re.sub(r"blk\.\d+", "blk.*", name), f, n))
            if not makes:
                forms[i].setdefault(f, (kernel, n))
        if reads and not what and not others:
            out.append("%s reads %s and gets no matrix (%d tokens)" % (kernel, " or ".join(sorted(reads)), n))
    if r["mode"] == "exact":
        groups, muse = collections.defaultdict(list), r["family"] == "muse-glimmer"
        for i in forms:
            m = GROUPS.match(r["tensors"][i][0]) if i < len(r["tensors"]) else None
            if m:
                own = m[4] or m[2] and r["family"].startswith(("qwen35", "qwen3next", "qwen3moe", "qwen4"))
                if muse and "attn_" in m[0] and m[4] != "attn_output":
                    groups[m[1], "q, k, v and gate", ""].append(i)
                    continue
                groups[m[1], m[2] and "q, k, v" or m[3] and "gate, up" or m[4], r["tensors"][i][0] if own else ""].append(i)
        for (layer, what, own), g in groups.items():
            types = {r["tensors"][i][1] for i in g}
            if what == "q, k, v" and r["family"] == "gemma4" and int(layer) < r["own_kv"]:      # (one matrix once they are Q8_0 rows: the launches name q)
                types = {t for n, t in r["tensors"] if re.match(r"blk\.%s\.attn_[qkv]\.weight$" % layer, n)}
            if what == "q, k, v and gate":
                types = {t for n, t in r["tensors"] if re.match(r"blk\.%s\.attn_(q|k|v|gate)\.weight$" % layer, n)}
            all_of = not own and (what == "gate, up" and "ffn_(gate|up)" or what == "q, k, v" and r["file"].startswith("near-") and "attn_[qkv]")
            if all_of:                          # (such a layer reads them all, and a launch of several may name the first one's rows alone)
                types = {t for n, t in r["tensors"] if re.match(r"blk\.%s\.%s\.weight$" % (layer, all_of), n)}
            if types & {"Q4_0", "Q5_0", "MXFP4", "NVFP4"}:
                continue                        # (read as they are)
            want = "Q4" if types == {"Q4_K"} else "Q8"
            for i in g:
                for f, (kernel, n) in forms[i].items():
                    if (SAME.get(f, f) if not re.match(r"k_x_\w+_q[56]kg$", kernel) else "Q8") != want:      # (those make the Q8_0 rows as they read the blocks)
                        out.append("exact mode reads %s as %s (%s, %d tokens), not as %s: its layer reads %s in %s" % (
                            re.sub(r"blk\.\d+", "blk.*", r["tensors"][i][0]), f, kernel, n, want, what, ", ".join(sorted(types))))
    if r["seen"] and r["failed"]:
        out.append("starts, and then a prompt of %d tokens ends: %s" % (r["failed"][0][0], r["said"][:90]))
    return sorted(set(out))


def without_a_comparison(path, out):
    """the engine where q_kg_glu (kq128_args.inc) doesn't ask whether the down product's rows are Q5_K: the jump behind `cmp dword [rbx+OPA_WT],WT_Q5_K` is gone"""
    e = Engine(path)
    with open(path, "rb") as f:
        b = bytearray(f.read())
    at, n = struct.unpack_from("<Q", b, 40)[0], struct.unpack_from("<H", b, 60)[0]
    code = next(x for x in (struct.unpack_from("<IIQQQQ", b, at + 64 * i) for i in range(n)) if x[1] == 1 and x[3] <= e.of["q_kg_glu"] < x[3] + x[5])
    first = code[4] + e.of["q_kg_glu"] - code[3]
    there = list(re.finditer(rb"\x83\x7b.\x0d(\x74.|\x0f\x84....)", bytes(b[first:first + 1024]), re.S))
    if len(there) != 1:
        raise SystemExit("test_launch_types: q_kg_glu has %d such comparisons, not one" % len(there))
    a, z = (first + x for x in there[0].span(1))
    b[a:z] = b"\x90" * (z - a)
    with open(out, "wb") as f:
        f.write(b)
    os.chmod(out, 0o755)


def plant(packs):
    with tempfile.TemporaryDirectory() as d:
        bad, find = 0, kernels()
        jobs = list(models(r"^Qwen3\.(5-4B|8-27B)-Q4_K_M@ffdown-Q5_K$"))      # (a card's SMs share out the tiles of the one or the other)
        for name, path, sms in packs:
            without_a_comparison(path, d + "/" + name)
            ENGINES[d + "/" + name] = Engine(d + "/" + name)
            lines = [x for job in jobs for r in every((job, [(name, d + "/" + name, sms)], ["fast"], 512)) for x in judge(r, find)]
            ok = lines and all(re.match(r"k_kq4g_imma_128 reads Q4_K.file, and blk\.\*\.ffn_down\.weight is Q5_K.file", x) for x in lines)
            bad += not ok
            print("%s  %s without the comparison: %s" % ("ok  " if ok else "FAIL", name, "; ".join(lines) or "nothing found"))
    return 1 if bad or not packs else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="*")
    ap.add_argument("--only", default="")
    ap.add_argument("--short", action="store_const", const=SHORT, dest="only")
    ap.add_argument("--modes", default="fast,exact")
    ap.add_argument("--max", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--save")
    ap.add_argument("--read", nargs="+", default=[])
    ap.add_argument("--known")
    ap.add_argument("--plant", action="store_true")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    packs, done = [], []
    for p in a.packs:
        name, _, rest = p.partition("=")
        path, _, sms = rest.partition(",")
        ENGINES.setdefault(path, (Spark if path.endswith("tie-nv") else Engine)(path))
        packs.append((name, path, sms))
    if a.plant:
        return plant(packs)
    for f in a.read:
        with open(f) as h:
            done += json.load(h)
    if packs:
        with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
            for made in concurrent.futures.as_completed([pool.submit(every, (m, packs, a.modes.split(","), a.max)) for m in models(a.only)]):
                done += made.result()
                for r in made.result() if a.v else ():
                    print("%-7s %-5s %-62s %s" % (r["pack"], r["mode"], r["file"], "%(lengths)d lengths, %(changes)d changes" % r if r["seen"] else "not taken: " + r["said"][-120:]), flush=True)
    if a.save:
        with open(a.save, "w") as f:
            json.dump(done, f)
    known, ran_ = {}, {r["pack"] for r in done}
    if a.known:
        with open(a.known) as f:
            for l in f:
                if l.strip() and l[0] != "#":
                    where, line, why = [x.strip() for x in l.split(" | ")]
                    if ran_ & set(where.split()):
                        known[line] = [why, False]
    wrong, find = collections.defaultdict(list), {g: kernels(g) for g in (False, True)}
    for r in done:
        for line in judge(r, find[r["gfx"]]):
            wrong[line].append("%(pack)s %(mode)s %(file)s" % r)
    bad = 0
    for line, at in sorted(wrong.items()):
        k = next((k for k in known if re.search(k, line)), None)
        if k:
            known[k][1] = True
        bad += k is None
        print("%s %s\n        %d files, packs and modes: %s" % ("known (%s):" % known[k][0] if k else "FAIL ", line, len(at), "; ".join(sorted(at)[:3])))
    for k in [k for k, (_, was) in known.items() if not was and not a.only]:
        bad += 1
        print("FAIL  a known failure that is gone: %s" % k)
    taken = [r for r in done if r["seen"]]
    each = collections.Counter(r["pack"] for r in taken)
    for name, *_ in packs:
        if not each[name]:
            bad += 1
            print("FAIL  %s takes none of the files" % name)
    print("test_launch_types: %d of %d files, packs and modes taken (%s), %d lengths, %d kernels: %s" % (
        len(taken), len(done), ", ".join("%s %d" % x for x in sorted(each.items())), sum(r["lengths"] for r in taken), len({k for r in taken for k, *_ in r["seen"]}), "%d FAILED" % bad if bad else "ok"))
    return 1 if bad or not taken else 0


ENGINES = {}
if __name__ == "__main__":
    sys.exit(main())
