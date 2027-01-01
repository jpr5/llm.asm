#!/usr/bin/env python3
"""test_gguf_faults.py [--a64 BIN] [--x86 BIN --x86-35 BIN] [--with JSON] [--a64-run CMD] [--x86-run CMD] [--jobs N] [--json OUT] FILE.gguf ...

The two CPU loaders against each other on files with one fault. From every FILE (small ones, generated) it makes one file per
fault: a metadata key left out, of another type or with another number, another general.architecture, a tensor left out, twice,
of another type or shape, or past the end. Both engines load each:

A list of the family's own keys (numbers per layer and the like) also gets shorter and longer, and other numbers at its ends.

  - both refuse it with the same line, or both load it; no engine crashes,
  - what both load gives the same six tokens and the same logits in exact mode: a tensor of another type gets random rows of
    that type, every other fault leaves the data as it is. (Files over 8 MB: the key faults only; the others are sparse, zeros.)

In two halves, each on a machine of its own kind (emulating one takes hours): first one loader alone, its answers written with
--json, then the other --with them, on the same FILEs.

The x86-64 engine is two builds; the one that knows FILE's architecture is asked. Differences that are on purpose are in KNOWN,
each with its reason (shared/model_rules.inc has the rules both loaders are assembled from)."""
import argparse, concurrent.futures as cf, hashlib, json, os, random, re, shlex, struct, subprocess, sys, tempfile

FMT = {4: "I", 5: "i", 6: "I", 10: "Q", 11: "q"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
ARCHS = ("qwen3", "qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp", "llama", "qwen2", "granite", "phi3", "gemma4", "muse-glimmer", "gpt-oss", "deepseek41", "inkling2_loop",
         "granitehybrid", "nemotron_h", "nemotron_h_moe", "mamba", "qwen", "")
IN_35 = ("qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp")     # what build/asm-llm-qwen35 is for
# (architecture, fault, x86-64's line, ARM64's line): regular expressions, and why
KNOWN = [
    # builds: build/asm-llm-qwen35 does not know Gemma 4's tokenizer or the other build's keys
    (r"^qwen(35|3next|3moe|4exp)", r"^architecture", r"neither byte-level BPE nor SentencePiece", r""),
    (r"^qwen(35|3next|3moe|4exp)", r"^architecture", r"is missing or has an unexpected type", r"is missing or has an unexpected type"),
    (r"^(granitehybrid|nemotron_h|nemotron_h_moe|gemma4|muse-glimmer|gpt-oss|deepseek41|inkling2_loop|llama|qwen2|granite|phi3|qwen3)$", r"^architecture", r"error", r"error"),
    # order: a file with two faults (the number contradicts two tensors): x86-64 splits phi3's fused tensors before it looks at a layer
    (r"^phi3", r"^key phi3\.", r"attn_qkv.weight (is missing|does not have the shape)", r"attn_norm.weight (is missing|does not have the shape)"),
    # no layer with full attention: x86-64 says that it doesn't run that, ARM64 does and misses the tensors of the layers that changed their kind
    (r"^qwen35(moe)?$", r"^key \w+\.full_attention_interval = ", r"layers are all Gated DeltaNet does not run", r"blk\.\d+\.\w+\.weight is missing"),
    # kernels: the x86-64 Mamba-2 kernels take channels 32 at a time, its line says so
    (r"^(granitehybrid|nemotron_h)", r"", r"unsupported Mamba-2 shape .*, 32-channel multiples", r"unsupported Mamba-2 shape"),
    # builds: ARM64 also runs a model of Gated DeltaNet layers alone, so it goes on to the layers; this file has one with attention
    (r"^qwen35", r"^key qwen35(moe)?\.full_attention_interval = ", r"all Gated DeltaNet does not run on x86-64", r"ssm_\w+\.weight is missing"),
]


def rows(t, n, seed):
    """n weights of GGUF type t, random, scales such that the values are small: bytes, or None for a type no matrix has."""
    rnd = random.Random(seed); half = lambda x: struct.pack("<e", x)
    if t == 0:
        return struct.pack("<%df" % n, *(rnd.gauss(0, 0.05) for _ in range(n)))
    if t == 1:
        return struct.pack("<%de" % n, *(rnd.gauss(0, 0.05) for _ in range(n)))
    if t == 30:
        return b"".join(struct.pack("<f", rnd.gauss(0, 0.05))[2:] for _ in range(n))
    one = {2: lambda: half(0.01) + rnd.randbytes(16),                                                    # d, q
           8: lambda: half(0.0008) + rnd.randbytes(32),                                                  # d, q
           12: lambda: half(0.0002) + half(0.0015) + rnd.randbytes(140),                                 # d, dmin, scales, q
           13: lambda: half(0.0001) + half(0.0015) + rnd.randbytes(172),
           14: lambda: rnd.randbytes(192) + bytes(rnd.randrange(1, 100) for _ in range(16)) + half(0.00005),     # q, scales, d
           23: lambda: half(0.00002) + rnd.randbytes(134)}.get(t)
    return one and b"".join(one() for _ in range(n // (32 if t in (2, 8) else 256)))


class Gguf:
    def __init__(self, path):
        self.b = open(path, "rb").read(); self.o = 24; self.kv, self.tn = [], []
        _, nt, nk = struct.unpack_from("<IQQ", self.b, 4)
        for _ in range(nk):
            k = self.string(); at = self.o; self.value(self.u32()); self.kv.append((k, self.b[at:self.o]))
        for _ in range(nt):
            n, d = self.string(), self.u32(); dims = list(struct.unpack_from("<%dQ" % d, self.b, self.o)); self.o += 8 * d
            t = self.u32(); off, = struct.unpack_from("<Q", self.b, self.o); self.o += 8; self.tn.append([n, dims, t, off])
        self.align = dict(self.kv).get(b"general.alignment", b"\4\0\0\0\x20\0\0\0"); self.align, = struct.unpack_from("<I", self.align, 4)
        self.data = self.o + -self.o % self.align
        a = dict(self.kv)[b"general.architecture"]; self.arch = a[12:].decode()

    def u32(self):
        self.o += 4; return struct.unpack_from("<I", self.b, self.o - 4)[0]

    def string(self):
        n, = struct.unpack_from("<Q", self.b, self.o); self.o += 8 + n; return self.b[self.o - n:self.o]

    def value(self, t):
        if t == 8:
            self.string()
        elif t == 9:
            e = self.u32(); n, = struct.unpack_from("<Q", self.b, self.o); self.o += 8
            if e in SZ:
                self.o += SZ[e] * n
            else:
                for _ in range(n):
                    self.value(e)
        else:
            self.o += SZ[t]

    def write(self, path, kv, tn, real, more=b""):
        h = [b"GGUF", struct.pack("<IQQ", 3, len(tn), len(kv))]
        for k, v in kv:
            h += [struct.pack("<Q", len(k)), k, v]
        for n, d, t, o in tn:
            h += [struct.pack("<Q", len(n)), n, struct.pack("<I%dQIQ" % len(d), len(d), *d, t, o)]
        h = b"".join(h); h += b"\0" * (-len(h) % self.align)
        with open(path, "wb") as f:
            f.write(h)
            if real:
                f.write(self.b[self.data:]); f.write(b"\0" * (-(len(self.b) - self.data) % self.align) + more)
            else:
                f.truncate(len(h) + len(self.b) - self.data)


def faults(g):
    """(what, keys, tensors, the tensors' data is there, data after it)"""
    small = len(g.b) <= 8 << 20; end = len(g.b) - g.data; end += -end % g.align
    yield "none", g.kv, g.tn, True
    for i, (k, v) in enumerate(g.kv):
        def put(new):
            return g.kv[:i] + [(k, new)] + g.kv[i + 1:]
        name = k.decode(); yield "no key " + name, g.kv[:i] + g.kv[i + 1:], g.tn, True
        yield "key %s is a BOOL" % name, put(struct.pack("<IB", 7, 1)), g.tn, True
        if v[:4] == b"\4\0\0\0" and k != b"general.alignment":
            x, = struct.unpack_from("<I", v, 4)
            for y in (0, x + 1, x * 3):
                yield "key %s = %d" % (name, y), put(struct.pack("<II", 4, y)), g.tn, True
        e, = struct.unpack_from("<I", v, 4) if v[:4] == b"\11\0\0\0" else (0,)
        if e in FMT and name.startswith(g.arch + "."):
            f = FMT[e]; x = list(struct.unpack_from("<%d%s" % ((len(v) - 16) // SZ[e], f), v, 16)); top = (1 << 8 * SZ[e] - (f in "iq")) - 1
            lists = [("shorter", x[:-1]), ("longer", x + x[-1:]), ("empty", [])]
            for at in {0, len(x) - 1} if x else ():
                for y in dict.fromkeys((0, x[at] + 1, max(x) + 1, top, -1 if f in "iq" else top // 2 + 1)):
                    if y != x[at] and y <= top:
                        lists.append(("[%d] = %d" % (at, y), x[:at] + [y] + x[at + 1:]))
            for what, y in lists:
                yield "key %s %s" % (name, what), put(struct.pack("<IIQ%d%s" % (len(y), f), 9, e, len(y), *y)), g.tn, True
    for a in ARCHS:
        if a != g.arch:
            yield "architecture " + (a or "of no letters"), [(k, struct.pack("<IQ", 8, len(a)) + a.encode() if k == b"general.architecture" else v) for k, v in g.kv], g.tn, False
    for i, (n, d, t, o) in enumerate(g.tn):
        name = n.decode(); layer = re.match(r"blk\.(\d+)\.", name)
        if layer and int(layer.group(1)) > 2:
            continue
        def other(new):
            return g.tn[:i] + [new] + g.tn[i + 1:]
        yield "no tensor " + name, g.kv, g.tn[:i] + g.tn[i + 1:], small
        for y in (0, 1, 2, 8, 12, 13, 14, 23, 30, 39, 77):
            if y != t:
                w = 1
                for x in d:
                    w *= x
                data = rows(y, w, i) if small and w % 32 == 0 and (y not in (12, 13, 14, 23) or w % 256 == 0) else None
                yield ("tensor %s of type %d" % (name, y), g.kv, other([n, d, y, end if data else 0]), data is not None, data or b"")
        yield "tensor %s with longer rows" % name, g.kv, other([n, [d[0] + 32] + d[1:], t, o]), small
        yield "tensor %s with a dimension more" % name, g.kv, other([n, d + [2], t, o]), small
        yield "tensor %s past the end" % name, g.kv, other([n, d, t, 1 << 40]), small
        yield "tensor %s twice" % name, g.kv, g.tn + [g.tn[i]], small


def ask(cmd, path, real, table):
    """What an engine says of a file: its error line, or that it loads (with its answer and logits)."""
    log = path + ".logits"
    a = ["-m", path, "-t", "1", "-n", "6" if real else "1", "-p", "Hello world, this is it"] + (["--dump-logits", log] if real else [])
    a += ["--ple", table] if os.path.exists(table) else []
    try:
        p = subprocess.run(cmd + a, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    line = [x for x in p.stderr.decode("latin1").split("\n") if x.startswith("error")]
    if p.returncode < 0 or p.returncode > 128:
        return "CRASH %d" % p.returncode
    if line:
        return line[0]
    if p.returncode:
        return "exit %d without a line" % p.returncode
    if not real:
        return "loads"
    h = hashlib.sha256(p.stdout).hexdigest()[:12]
    if os.path.exists(log):
        h += " " + hashlib.sha256(open(log, "rb").read()).hexdigest()[:12]; os.unlink(log)
    return "loads: " + h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a64"); ap.add_argument("--x86"); ap.add_argument("--x86-35")
    ap.add_argument("--with", dest="other", help="what the other half wrote with --json")
    ap.add_argument("--a64-run", default=""); ap.add_argument("--x86-run", default=""); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", help="what each engine said, per fault"); ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    if not args.x86 != (not args.x86_35) or args.other and bool(args.a64) == bool(args.x86) or not (args.a64 or args.x86):
        ap.error("give --a64, or --x86 and --x86-35, or all three; --with goes with one half")
    half = not args.other and not (args.a64 and args.x86)
    other = json.load(open(args.other)) if args.other else {}
    failed = ("CRASH", "TIMEOUT", "exit")
    bad, every, used = 0, {}, set()
    with tempfile.TemporaryDirectory(prefix="faults-") as tmp, cf.ThreadPoolExecutor(args.jobs) as ex:
        for path in args.files:
            g = Gguf(path); base = os.path.basename(path); n = loads = known = 0
            same = "sha256 " + base; h = hashlib.sha256(g.b).hexdigest()
            if same in every or args.other and other.get(same) != h:
                sys.exit("%s: %s" % (path, "a second file of that name" if same in every else "not the file that the other half had"))
            every[same] = h

            def one(k, what, kv, tn, real, more=b""):
                p = os.path.join(tmp, "%d.gguf" % k); g.write(p, kv, tn, real, more)
                arch = what.split(" ")[1] if what.startswith("architecture") else g.arch
                x, a = other.get("%s: %s" % (base, what), [None, None])
                try:
                    if args.x86:
                        x = ask(shlex.split(args.x86_run) + [args.x86_35 if arch in IN_35 else args.x86], p, real, path + ".ple")
                    if args.a64:
                        a = ask(shlex.split(args.a64_run) + [args.a64], p, real, path + ".ple")
                    return what, arch, x, a
                finally:
                    os.unlink(p)
            todo, pend = enumerate(faults(g)), set()
            while True:
                for k, f in todo:
                    pend.add(ex.submit(one, k, *f))
                    if len(pend) >= 2 * args.jobs:
                        break
                if not pend:
                    break
                done, pend = cf.wait(pend, return_when=cf.FIRST_COMPLETED)
                for d in done:
                    what, arch, x, a = d.result(); n += 1; every["%s: %s" % (base, what)] = (x, a)
                    if half:
                        said = x or a; loads += said.startswith("loads")
                        if said.startswith(failed):
                            bad += 1; print("FAIL  %s, %s: %s" % (base, what, said), flush=True)
                        continue
                    if x is None or a is None:
                        bad += 1; print("FAIL  %s, %s: the other half has nothing on it" % (base, what), flush=True); continue
                    loads += x == a and x.startswith("loads")
                    if x == a and not x.startswith(failed):
                        continue
                    why = [i for i, r in enumerate(KNOWN) if all(re.search(p, s) for p, s in zip(r, (arch, what, x, a)))]
                    if why:
                        known += 1; used.add(why[0]); continue
                    bad += 1; print("FAIL  %s, %s\n      x86-64: %s\n      ARM64:  %s" % (base, what, x, a), flush=True)
            if half:
                print("      %s: %d files, it loads %d" % (base, n, loads), flush=True); continue
            print("ok    %s: %d files, both load %d, on purpose otherwise %d" % (base, n, loads, known), flush=True)
    left = set(other) - set(every)
    if left:
        bad += len(left); print("FAIL  only the other half has %s" % ", ".join(sorted(left)[:5]))
    if args.json:
        json.dump(every, open(args.json, "w"), indent=0)
    print("test_gguf_faults: %d failure(s) in %d files%s" % (bad, len(every) - len(args.files),
          ": one half, compared with nothing yet" if half else ""))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
