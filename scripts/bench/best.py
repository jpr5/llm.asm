#!/usr/bin/env python3
"""TIE beside llama.cpp at its best on this machine, and the aggregate of both (docs/REPRODUCE.md "Against llama.cpp at its best").

  best.py fetch [MODEL ...]                 the model files of COUNT (or these), from pins.tsv, checked
  best.py build                             llama.cpp in every build that may be its fastest here (machine.py)
  best.py run --tie build/asm-llm --out DIR [MODEL ...]
  best.py table DIR ...                     the medians and the aggregate; exit status 1 if an aggregate is behind, or if TIE failed at a model

`run` first looks for llama.cpp's best, for each model and each part by itself: the build, threads, memory placement, flash
attention and -ub.  Then --rounds rounds in turns, the order turned round every second time.  TIE runs in fast mode, one setting
for all, with guess-ahead off (llama-bench writes without it).  Where its server would start a model in exact mode, that is measured too and
shown beside it.  Both read the same number of random tokens.
Every run is a line of DIR/runs.jsonl, with its build and settings; a run that is started again goes on where the file ends.

TIE as a user gets it: with --real, each round also starts TIE without the guess-ahead switch (on by default) and lets it write six kinds of real
text (tests/guess/texts.py), and three of them behind a long document.  Guesses win much or nothing depending on the text, and after random tokens a model
often repeats itself, so those tokens would show too much.  A second table and a second aggregate have it, beside the same writing of llama.cpp.

Only TIE has changed: --before FILE names the runs.jsonl of an earlier run on the same kind of machine with the same llama.cpp.  The first two models
(--check N) are measured beside llama.cpp again, with the settings found then.  If its numbers are the old ones, 2% apart at most as a whole and 6% in
each part, the other models take the old ones, and only TIE runs; if not, llama.cpp runs for all of them.

The parts: reading 512, 2,048 and 8,192 tokens, writing 64 after 512, and writing 64 after 8,192.
The aggregate: the geometric mean of TIE / llama.cpp over all models and parts.  A model that isn't complete isn't in it, and is named.
"""
import argparse, hashlib, json, math, os, platform, struct, subprocess, sys, time
from collections import defaultdict
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, "../..")
sys.path.insert(0, HERE)
import machine as mach

# the models that people use, the most wanted first: the aggregate is over these
COUNT = ["gemma-4-26b-a4b-q4_k_m", "gpt-oss-20b-mxfp4", "qwen3-4b-q4_k_m", "qwen3.5-4b-q4_k_m", "llama-3.1-8b-q4_k_m", "gemma-4-12b-q4_k_m",
         "qwen4-35b-a3b-q4_k_m", "gemma-4-e4b-q4_k_m", "qwen3.5-9b-q4_k_m", "phi-4-mini-q4_k_m", "qwen3-14b-q4_k_m",
         "nemotron-3.5-lightning-30b-a3b-q4_0", "qwen3.8-27b-q4_k_m"]
PARTS = {"R512": ("R", 512), "R2048": ("R", 2048), "R8192": ("R", 8192), "W512": ("W", 512), "W8192": ("W", 8192)}
TITLES = {"R512": "reading 512", "R2048": "reading 2,048", "R8192": "reading 8,192", "W512": "writing", "W8192": "writing after 8,192"}
WRITE = 64
REAL = 128                          # tokens of an answer to a real request
CTX = 8192 + WRITE + 192
BEHIND = ("prose", "edit", "json")  # the kinds asked behind the document, which is read anew for each: one that never repeats, one that does, one between
LONG = 21000                        # bytes of the document before a real request: about 7,000 tokens with Qwen3's tokenizer, so that the answer fits behind it


def pins():
    with open(os.path.join(HERE, "pins.tsv")) as f:
        return {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in f if l[0] != "#"}


def gm(v):
    v = list(v)
    return math.exp(sum(map(math.log, v)) / len(v))


def say(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def path(a, m):
    return os.path.join(a.work, "models", os.path.basename(pins()[m][2]))


def fetch(a):
    P = pins()
    os.makedirs(os.path.join(a.work, "models"), exist_ok=True)
    for m in [x for n in a.models for x in (n, n + ".ple") if x in P or x == n]:
        repo, rev, file, size, sha = P[m]
        d = path(a, m)
        if not os.path.exists(d):
            subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", d + ".part", "%s/%s/resolve/%s/%s" % (os.environ.get("HF_ENDPOINT", "https://huggingface.co"), repo, rev, file)], check=True)
            h = hashlib.sha256()
            with open(d + ".part", "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
            if h.hexdigest() != sha:
                os.unlink(d + ".part")
                raise SystemExit("%s: not the pinned file" % m)
            os.rename(d + ".part", d)
        say("%s: here" % m)


def build(a):
    tag, commit = pins()["llama.cpp"][:2] if not a.ref else (a.ref, None)
    src = os.path.join(a.work, "llama-" + tag)
    if not os.path.isdir(src):
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/ggml-org/llama.cpp", src], check=True)
    got = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit and got != commit:
        raise SystemExit("llama.cpp %s is %s, the pin is %s" % (tag, got, commit))
    programs = ["llama-bench", *a.also]
    for name, opts in mach.builds(mach.machine()).items():
        b = os.path.join(a.work, "llama", "%s@%s" % (name, tag))
        if all(os.path.exists(os.path.join(b, "bin", p)) for p in programs):
            continue
        with open(b.replace("/llama/", "/build-") + ".log", "w") as log:
            c = ["cmake", "-S", src, "-B", b, "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                 "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", *opts.split()]
            ok = subprocess.run(c, stdout=log, stderr=log).returncode == 0 and \
                subprocess.run(["cmake", "--build", b, "-j", str(os.cpu_count()), "--target", *programs], stdout=log, stderr=log).returncode == 0
        say("llama.cpp %s, %s: %s" % (tag, name, "built" if ok else "NOT BUILT, see " + log.name))


def into_memory(file, nodes):
    """a model is read from memory, not from the disk.  With several memory nodes its pages are spread over all of them: a plain `cat` puts them on
    one, and llama.cpp, which reads matrices from there, wrote up to 13% slower for it"""
    if nodes > 1:
        with open(file, "rb") as f:                         # (pages that are there already stay where they are, so out with them first)
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    subprocess.run(["numactl", "--interleave=all"] * (nodes > 1) + ["cat", file], stdout=subprocess.DEVNULL, check=True)


def busy():
    """the share of the CPUs' time that programs took in the last half second, with ours at rest; 0 where Linux doesn't say"""
    def read():
        with open("/proc/stat") as f:
            v = list(map(int, f.readline().split()[1:9]))
        return sum(v), v[3] + v[4]
    if not os.path.exists("/proc/stat"):
        return 0.0
    a = read()
    time.sleep(0.5)
    b = read()
    return 1 - (b[1] - a[1]) / max(b[0] - a[0], 1)


def quiet(wait=60, most=0.04):
    """nothing is measured beside another program: llama.cpp's waiting threads lose nine tenths of their speed there, and that isn't its best"""
    end = time.time() + wait
    while (v := busy()) > most:
        if time.time() > end:
            raise Busy("%.0f%% of the CPU time goes to other programs: nothing is measured" % (100 * v))
        time.sleep(1)


class Busy(Exception):
    pass


class Tie:
    """TIE's engine in worker mode, as its server starts it"""
    def __init__(self, a, m, mode, log, guess=("--guess", "off")):
        sys.path.insert(0, os.path.join(TOP, "tests/guess"))
        import bench
        self.io, self.a, self.m = bench, a, m
        model = path(a, m)
        exe = a.tie
        if platform.machine() == "x86_64" and a.m["kind"] == "cpu" and mach.architecture(model) in ("qwen35", "qwen35moe", "qwen4exp") and os.path.exists(exe + "-qwen35"):
            exe += "-qwen35"            # (x86-64 has an engine of its own for these)
        ple = ["--ple", path(a, m + ".ple")] if m + ".ple" in pins() else []
        self.cmd = [exe, "-m", model, "--worker", "-c", str(CTX), mode, *guess, *ple]
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        t, p = self.read()
        if t != bench.READY:
            self.close()
            raise RuntimeError("TIE isn't ready: %r" % p[:200])
        self.threads = struct.unpack_from("<I", p, 28)[0]
        if ple and a.warm_table:
            subprocess.run(["cat", ple[1]], stdout=subprocess.DEVNULL, check=True)

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            raise RuntimeError("TIE has ended")
        n, _, t, _ = struct.unpack("<IBBH", h)
        return t, self.p.stdout.read(n)

    def ask(self, prompt, n):
        """prompt: tokens, or a user's text -> (reading, writing in tokens/s, tokens written)"""
        if isinstance(prompt, str):
            prompt = prompt.encode()
            seg = struct.pack("<II", 3, len(prompt)) + prompt
        else:
            seg = struct.pack("<II%dI" % len(prompt), 1, len(prompt), *prompt)
        p = struct.pack("<IIffQII", 1 | 4, n, 0.0, 0.95, 7, 1, 0) + seg
        self.p.stdin.write(struct.pack("<IBBH", len(p), 1, self.io.GEN, 0) + p); self.p.stdin.flush()
        got = 0
        while True:
            t, p = self.read()
            if t == self.io.TOKEN:
                got += 1
            elif t == self.io.DONE:
                r, w = struct.unpack_from("<QQ", p, 16)
                return len(prompt) / (r / 1e9), (got - 1) / (w / 1e9) if got > 1 and w else 0.0, got      # (the first token comes with the reading)
            elif t == self.io.ERROR:
                raise RuntimeError("TIE: %r" % p[:200])

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill(); self.p.wait()


def tokens(n, off):
    return [(i * 7919 + off) % 99400 + 300 for i in range(n)]


class Session:
    def __init__(self, a, m):
        self.a, self.m = a, m
        self.file = os.path.join(a.out, "runs.jsonl")
        self.old = [r for r in rows(self.file) if r.get("model") == m] if os.path.exists(self.file) else []
        self.alone = False              # llama.cpp's lines are an earlier run's

    def put(self, **k):
        k = dict(model=self.m, **k)
        with open(self.file, "a") as f:
            f.write(json.dumps(k) + "\n")
        self.old.append(k)
        return k

    def llama(self, step, part, ns, ub=(512,), fa=(0, 1), t=(0,), build="", inter=0, write=WRITE, rnd=None, only=None):
        """one start of llama-bench, for every combination of what is given -> the lines.  only: {n: the -ub whose line is wanted}"""
        a, exe = self.a, self.a.builds[build]
        c = ["numactl", "--interleave=all"] * bool(inter) + [exe, "-m", path(a, self.m), "-r", "1", "-o", "jsonl", "-fa", ",".join(map(str, fa)), "-ub", ",".join(map(str, ub))]
        n = ",".join(map(str, ns))
        c += ["-p", n, "-n", "0"] if part == "R" else ["-p", "0", "-n", str(write), "-d", n]
        c += ["-ngl", "99"] if a.m["kind"] != "cpu" else ["-ngl", "0", "-t", ",".join(map(str, t))] + ["--numa", "numactl"] * bool(inter)
        quiet()
        r = subprocess.run(c, capture_output=True, timeout=3600)
        out = []
        for l in r.stdout.decode(errors="replace").splitlines():
            if l.startswith("{"):
                w = json.loads(l)
                f, n = w.get("flash_attn", w.get("flash_attn_type")), w["n_prompt"] if part == "R" else w["n_depth"]
                if only and only[n] != w["n_ubatch"]:
                    continue
                out.append(self.put(step=step, who="llama", part=part, n=n, tok_s=w["avg_ts"], build=build, commit=w.get("build_commit"), t=w["n_threads"], inter=inter,
                                    fa=int(f in (1, True, "1", "on", "enabled")), ub=w["n_ubatch"], round=rnd))
        if not out:
            self.put(step=step, who="llama", part=part, n=ns[0], build=build, FAILED=r.stderr.decode(errors="replace")[-400:])
        return out

    def tune(self):
        """llama.cpp's best for each part -> {part: settings}"""
        done = [r["best"] for r in self.old if r.get("step") == "best"]
        if done:
            return done[-1]
        m, gpu = self.a.m, self.a.m["kind"] != "cpu"
        cores, cpus = m["cores"], m["cpus"]
        read_t = sorted({cores, cpus} | ({cores // 2} if cores >= 32 else set()))
        write_t = sorted({cores, cpus, cores // 2} | ({cores // 4, cores * 3 // 4} if cores >= 32 else set()))
        inters = (0, 1) if m["nodes"] > 1 else (0,)
        keys = ("build", "t", "inter", "fa", "ub")

        def top(v):
            v = [r for r in v if "tok_s" in r]
            if not v:
                raise RuntimeError("llama.cpp doesn't run it")
            return max(v, key=lambda r: r["tok_s"])

        def one(r, **more):             # (what is tried further, from the best so far)
            k = dict(t=(r["t"],), fa=(r["fa"],), ub=(r["ub"],), build=r["build"], inter=r["inter"])
            k.update(more)
            return k
        best = {}
        if gpu:                         # (few starts: a model that doesn't fit into the computer's memory comes from the disk each time)
            rs = [x for b in self.a.builds for x in self.llama("tune", "R", (512, 2048), build=b, ub=(512, 1024, 2048))]
            ws = [x for b in self.a.builds for x in self.llama("tune", "W", (0, 2048), build=b)]
            a512, long, w, w2 = (top([r for r in v if r["n"] == n]) for v, n in ((rs, 512), (rs, 2048), (ws, 0), (ws, 2048)))
        else:
            a512 = top([x for b in self.a.builds for i in inters for x in self.llama("tune", "R", (512,), t=read_t, build=b, inter=i)])
            long = top(self.llama("tune", "R", (2048,), **one(a512, ub=(512, 2048), fa=(0, 1))))
            w0 = [x for b in self.a.builds for i in inters for x in self.llama("tune", "W", (0,), t=write_t, build=b, inter=i, write=32)]
            w = top(w0)
            near = sorted({r["t"] for r in w0 if "tok_s" in r and (r["build"], r["inter"]) == (w["build"], w["inter"]) and r["tok_s"] > 0.93 * w["tok_s"]}) or [w["t"]]
            w2 = top(self.llama("tune", "W", (2048,), **one(w, fa=(0, 1), t=near)))
        for p, r in (("R512", a512), ("R2048", long), ("R8192", long), ("W512", w), ("W8192", w2)):
            best[p] = {k: r[k] for k in keys}
        self.put(step="best", best=best)
        say("%s, llama.cpp's best: %s" % (self.m, "; ".join("%s %s t%s%s fa%s ub%s" % (p, b["build"], b["t"], " interleaved" * b["inter"], b["fa"], b["ub"]) for p, b in best.items())))
        return best

    def tie(self, rnd, who, mode):
        with open(os.path.join(self.a.out, "tie-%s.err" % self.m), "ab") as log:
            quiet()
            e = None
            try:
                e = Tie(self.a, self.m, mode, log)
                e.ask(tokens(64, 77), 8)                    # (llama-bench warms up too)
                for n in (512, 2048, 8192):
                    for off in (1013, 3011, 7177, 15013):   # an answer may end early: then another prompt
                        r, w, got = e.ask(tokens(n, off + rnd), WRITE)
                        if got >= WRITE * 3 // 4 or n == 2048:
                            break
                    self.put(step="round", round=rnd, who=who, part="R", n=n, tok_s=r, mode=mode, t=e.threads, tie=self.a.tie_id)
                    if n != 2048 and got >= WRITE * 3 // 4:
                        self.put(step="round", round=rnd, who=who, part="W", n=n, tok_s=w, wrote=got, mode=mode, t=e.threads, tie=self.a.tie_id)
            except (RuntimeError, OSError) as x:
                self.put(step="round", round=rnd, who=who, mode=mode, FAILED=repr(x)[:300])
                say("%s, %s: FAILED: %s" % (self.m, who, x))
            finally:
                if e:
                    e.close()

    def real(self, rnd, mode):
        """TIE as it comes, on real requests: a line for each kind of text"""
        with open(os.path.join(self.a.out, "tie-%s.err" % self.m), "ab") as log:
            quiet()
            e = None
            try:
                e = Tie(self.a, self.m, mode, log, guess=())
                from texts import TEXTS                     # (beside bench.py)
                e.ask(tokens(64, 77), 8)
                with open(os.path.join(TOP, "docs/USAGE.md"), "rb") as f:
                    doc = f.read(LONG).decode(errors="ignore")
                for n, before in ((512, ""), (8192, doc + "\n\nThat was a document.  Now something else.\n\n")):
                    for k, text in TEXTS.items():
                        if n == 8192 and k not in BEHIND:
                            continue
                        _, w, got = e.ask(before + text, REAL)
                        if got >= 16:
                            self.put(step="real", round=rnd, who="tie real", part="W", n=n, kind=k, tok_s=w, wrote=got, mode=mode, t=e.threads, tie=self.a.tie_id)
            except (RuntimeError, OSError) as x:
                self.put(step="real", round=rnd, who="tie real", mode=mode, FAILED=repr(x)[:300])
                say("%s, real requests: FAILED: %s" % (self.m, x))
            finally:
                if e:
                    e.close()

    def take(self, before):
        """an earlier run's settings and lines of llama.cpp in the place of new ones"""
        if not any(r.get("step") == "best" for r in self.old):
            self.put(step="best", best=before["best"], before=True)
        if not any(r.get("who") == "llama" and r.get("step") == "round" for r in self.old):
            for r in before["rounds"]:
                self.put(**{k: v for k, v in r.items() if k != "model"}, before=True)
        self.alone = True

    def rounds(self, best):
        gpu, model = self.a.m["kind"] != "cpu", path(self.a, self.m)
        mode = self.a.mode or ("--fast" if gpu else mach.server_mode())
        beside = self.a.beside.split() + [mach.server_mode(model)] * (not gpu)
        for rnd in range(self.a.rounds):
            if any(r.get("step") == "over" and r["round"] == rnd for r in self.old):
                continue
            who = [("tie", mode)] + [("tie real", mode)] * self.a.real + [("tie " + x, x) for x in dict.fromkeys(beside) if x != mode] + [("llama", None)] * (not self.alone)
            for w, md in who[:: 1 if rnd % 2 == 0 else -1]:
                if w == "tie real":
                    self.real(rnd, md)
                elif w != "llama":
                    self.tie(rnd, w, md)
                else:
                    same = defaultdict(dict)            # the parts that one start of llama-bench can do
                    for p, (k, n) in PARTS.items():
                        b = best[p]
                        same[k, b["build"], b["inter"], b["fa"], b["t"], None if gpu else b["ub"]][n] = b["ub"]
                    for (k, b, i, fa, t, _), ub in same.items():
                        self.llama("round", k, tuple(ub), ub=sorted(set(ub.values())), fa=(fa,), t=(t,), build=b, inter=i, rnd=rnd, only=ub)
            self.put(step="over", round=rnd)


def rows(file):
    with open(file) as f:
        return [json.loads(l) for l in f if l.strip()]


def by_part(rs):
    """llama.cpp's lines -> {part: the median of its rounds}"""
    d = {p: [r["tok_s"] for r in rs if r.get("step") == "round" and r.get("who") == "llama" and "tok_s" in r and (r["part"], r["n"]) == at] for p, at in PARTS.items()}
    return {p: median(v) for p, v in d.items() if len(v) >= 2}


def earlier(files, name):
    """--before -> {model: {best, rounds}} of the models that such a machine measured in full"""
    out = {}
    for f in files:
        rs = rows(f)
        was = {r["machine"] for r in rs if r.get("step") == "machine"}
        if was != {name}:
            raise SystemExit("--before %s is from %s, this is %s (--machine)" % (f, " and ".join(sorted(was)), name))
        for m in {r["model"] for r in rs if "model" in r}:
            of = [r for r in rs if r.get("model") == m]
            b = [r["best"] for r in of if r.get("step") == "best"]
            if b and len(by_part(of)) == len(PARTS):
                out[m] = dict(best=b[-1], rounds=[r for r in of if r.get("step") == "round" and r.get("who") == "llama" and "tok_s" in r])
    return out


def same(new, old):
    """[({part: tokens/s}, the earlier run's), ..] -> (whether they are one machine's, in words)"""
    q = [a[p] / b[p] for a, b in zip(new, old) for p in PARTS if p in a and p in b]
    if len(q) < len(PARTS) * len(new) or not q:
        return False, "a part is missing"
    return abs(gm(q) - 1) <= 0.02 and all(abs(x - 1) <= 0.06 for x in q), "as a whole %.3f of the earlier run, its parts %.2f to %.2f" % (gm(q), min(q), max(q))


def run(a):
    os.makedirs(a.out, exist_ok=True)
    a.m = mach.machine()
    before = earlier(a.before, a.machine or a.m["name"])
    a.models.sort(key=lambda m: m not in before)        # (stable: what can be compared comes first)
    checks, new = [m for m in a.models if m in before][:a.check], []
    a.builds = dict(x.split("=", 1) for x in a.llama)
    d = os.path.join(a.work, "llama")
    if not a.builds and os.path.isdir(d):
        a.builds = {b: os.path.join(d, b, "bin/llama-bench") for b in sorted(os.listdir(d)) if os.path.exists(os.path.join(d, b, "bin/llama-bench"))}
    if not a.builds:
        raise SystemExit("no llama-bench: best.py build, or --llama NAME=FILE")
    with open(a.tie, "rb") as f:
        a.tie_id = a.name or hashlib.sha256(f.read()).hexdigest()[:12]
    with open(os.path.join(a.out, "runs.jsonl"), "a") as f:
        f.write(json.dumps(dict(step="machine", machine=a.machine or a.m["name"], **{k: a.m[k] for k in ("kind", "cpus", "cores", "nodes")}, builds=sorted(a.builds), models=a.models)) + "\n")
    say("%s: %d cores, %d CPUs, %d nodes; llama.cpp: %s" % (a.m["name"], a.m["cores"], a.m["cpus"], a.m["nodes"], ", ".join(a.builds)))
    bad = 0
    for m in a.models:
        if a.until and time.time() > a.until:
            say("%s: PASSED OVER, the time is up" % m); bad = 1
            continue
        for _ in range(a.wait):
            if os.path.exists(path(a, m)):
                break
            time.sleep(1)
        t = time.time()
        for x in (m, m + ".ple"):       # (from memory, not from the disk)
            if x in pins():
                into_memory(path(a, x), a.m["nodes"])
        s = Session(a, m)
        try:
            if m in checks and m in before and not any(r.get("step") == "best" for r in s.old):
                s.put(step="best", best=before[m]["best"], before=True)
            elif m in before and m not in checks:
                s.take(before[m])
            s.rounds(s.tune())
            say("%s: done in %d s" % (m, time.time() - t))
            if m in checks and m in before:
                new.append((by_part(s.old), by_part(before[m]["rounds"])))
                if len(new) == len(checks):
                    ok, why = same(*zip(*new))
                    say("llama.cpp on %s: %s: %s" % (", ".join(checks), why, "its earlier numbers hold" if ok else "it runs for every model"))
                    if not ok:
                        before = {}
        except Exception as x:
            say("%s: FAILED: %r" % (m, x)); s.put(step="failed", FAILED=repr(x)[:300]); bad = 1
            if m in checks:             # (not compared: then nothing earlier is taken)
                before = {}
        for l in one_model(m, s.old)[0]:
            print("   " + l, flush=True)
    return bad


def one_model(m, rs):
    """-> (lines of the table, {part: ratio}, what is missing, its line in the short table)"""
    lines, cells, ratio, best = [], {}, {}, next((r["best"] for r in reversed(rs) if r.get("step") == "best"), None)
    d, modes = defaultdict(dict), {}
    for r in rs:
        if r.get("step") == "round" and "tok_s" in r:
            d[r["who"], r["part"], r["n"]][r["round"]] = r["tok_s"]
            if r["who"] != "llama":
                modes[r["who"]] = r["mode"]
    ours = next((w for w in modes if modes[w] != "--exact"), "tie")        # (llama.cpp is compared with fast mode)
    for p, (k, n) in PARTS.items():
        x, y = d.get((ours, k, n)), d.get(("llama", k, n))
        if not x or not y or len(x) < 2 or len(y) < 2:
            continue
        ratio[p] = median(x.values()) / median(y.values())
        cells[p] = "%.*f / %.*f, %s%.2f%s" % (x_digits(median(x.values())), median(x.values()), x_digits(median(y.values())), median(y.values()), *(("**", ratio[p], "**") if ratio[p] < 1 else ("", ratio[p], "")))
        each = sorted(x[i] / y[i] for i in x if i in y) or [ratio[p]]
        b = best[p] if best else {}
        more = "".join(", %s %.1f" % (modes[w], median(d[w, k, n].values())) for w in modes if w != ours and d.get((w, k, n)))
        lines.append("| %s | %s | %.*f | %.*f | %s%.2f%s (%.2f to %.2f) | %s%s, flash attention %s%s%s |" % (
            m, TITLES[p], x_digits(median(x.values())), median(x.values()), x_digits(median(y.values())), median(y.values()), *(("**", ratio[p], "**") if ratio[p] < 1 else ("", ratio[p], "")), each[0], each[-1],
            b.get("build"), ", %s threads%s" % (b.get("t"), " interleaved" * b.get("inter", 0)) if b.get("t") else "", "on" if b.get("fa") else "off", ", -ub %s" % b["ub"] if k == "R" and b else "", more + ", an earlier run's" * any(r.get("before") and r.get("step") == "round" for r in rs)))
    return lines, ratio, [TITLES[p] for p in PARTS if p not in ratio], "| %s | %s |" % (m, " | ".join(cells.get(p, "") for p in PARTS))


def real_model(rs, ratio):
    """the second column: a model's ratios with TIE's writing as it comes -> ({part: ratio}, {part: {kind: tokens/s}}); reading stays as it was, and
    llama.cpp's writing is llama-bench's: as it comes it doesn't guess"""
    d, kinds, out = defaultdict(list), defaultdict(dict), dict(ratio)
    for r in rs:
        if r.get("step") == "real" and "tok_s" in r:
            d[r["n"], r["kind"]].append(r["tok_s"])
    for p, (k, n) in PARTS.items():
        y = [r["tok_s"] for r in {r["round"]: r for r in rs if r.get("step") == "round" and r.get("who") == "llama" and "tok_s" in r and (r["part"], r["n"]) == (k, n)}.values()]
        kinds[p] = {kind: median(v) for (at, kind), v in d.items() if at == n and len(v) >= 2} if k == "W" else {}
        if kinds[p] and y and p in ratio:
            out[p] = gm(kinds[p].values()) / median(y)
        elif k == "W":
            out.pop(p, None)
    return out, kinds


def x_digits(v):
    return 0 if v >= 200 else 1


def table(dirs, short=False):
    """dirs of one machine belong together (its models may be measured on two of the same kind)"""
    at = defaultdict(list)
    for d in dirs:
        rs = rows(d if d.endswith(".jsonl") else os.path.join(d, "runs.jsonl"))
        at[next(r["machine"] for r in rs if r.get("step") == "machine")] += rs
    behind = False                      # (nothing complete isn't a pass either)
    for name, rs in at.items():
        want = {m: 0 for r in rs if r.get("step") == "machine" for m in r["models"]}
        print("\n### %s\n" % name)
        print("| Model | %s |\n|---|%s" % (" | ".join(TITLES.values()), "---:|" * len(PARTS)) if short else "| Model | part | TIE | llama.cpp | ratio | llama.cpp's settings |\n|---|---|---:|---:|---:|---|")
        full, part, real = {}, {}, {}
        for m in want:
            l, ratio, missing, line = one_model(m, [r for r in rs if r.get("model") == m])
            if l:
                print(line if short else "\n".join(l))
            (part if missing else full)[m] = missing or ratio
            r2, kinds = real_model([r for r in rs if r.get("model") == m], ratio)
            if not missing and len(r2) == len(PARTS):
                real[m] = r2, kinds
        behind |= not full
        if full:
            each = {p: gm([r[p] for r in full.values()]) for p in PARTS}
            al = gm([x for r in full.values() for x in r.values()])
            behind |= al < 1
            print("\n**The aggregate over %d models: %.3f**  (%s)" % (len(full), al, "; ".join("%s %.2f" % (TITLES[p], v) for p, v in each.items())))
            slow = sorted((v, m, TITLES[p]) for m, r in full.items() for p, v in r.items() if v < 1)
            print("Behind in %d of %d: %s" % (len(slow), len(full) * len(PARTS), "; ".join("%s, %s: %.2f" % (m, p, v) for v, m, p in slow) or "none"))
        if real:
            K = list(dict.fromkeys(k for _, by in real.values() for v in by.values() for k in v))
            print("\nAs a user gets it: TIE's writing with guess-ahead as it comes, by what is written; / llama.cpp\n")
            print("| Model | part | %s | together / llama.cpp |\n|---|---|%s---:|" % (" | ".join(K), "---:|" * len(K)))
            for m, (r2, by) in real.items():
                for p in PARTS:
                    if by[p]:
                        print("| %s | %s | %s | %s%.2f%s |" % (m, TITLES[p], " | ".join("%.1f" % by[p][k] if k in by[p] else "" for k in K), *(("**", r2[p], "**") if r2[p] < 1 else ("", r2[p], ""))))
            print("\n**The aggregate as a user gets it, over %d models: %.3f**%s" % (len(real), gm(x for r2, _ in real.values() for x in r2.values()), "" if len(real) == len(full) else
                  "  (without guess-ahead the same models: %.3f)" % gm(x for m in real for x in full[m].values())))
        for m, x in part.items():
            print("Not in the aggregate: %s, without %s" % (m, ", ".join(x) if len(x) < len(PARTS) else "any part"))
        for m in want:                  # (a model that TIE can't run would only be missing: that is no pass)
            why = sorted({r["FAILED"] for r in rs if r.get("model") == m and "FAILED" in r and str(r.get("who", "")).startswith("tie")})
            if why and m in part:
                behind = True
                print("TIE FAILED: %s: %s" % (m, "; ".join(why)))
    return 1 if behind or not at else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=["fetch", "build", "run", "table"])
    ap.add_argument("models", nargs="*", help="names of pins.tsv (default: COUNT); for table: folders")
    ap.add_argument("--work", default=os.path.join(TOP, "build/best"), help="model files and llama.cpp's builds")
    ap.add_argument("--out")
    ap.add_argument("--tie", default=os.path.join(TOP, "build/asm-llm"))
    ap.add_argument("--name", help="what the engine is called in the lines (default: from its hash)")
    ap.add_argument("--machine", help="what the machine is called in the table")
    ap.add_argument("--llama", action="append", default=[], metavar="NAME=FILE", help="a llama-bench that is there already")
    ap.add_argument("--ref", help="build: another tag of llama.cpp than the pinned one, beside it")
    ap.add_argument("--also", action="append", default=[], metavar="PROGRAM", help="build: another of llama.cpp's programs in every build, e.g. llama-batched-bench")
    ap.add_argument("--short", action="store_true", help="table: one line a model, without llama.cpp's settings")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--before", action="append", default=[], metavar="FILE", help="runs.jsonl of an earlier run on this kind of machine: llama.cpp's numbers are taken from there")
    ap.add_argument("--check", type=int, default=2, help="with --before: so many models are measured beside llama.cpp again first")
    ap.add_argument("--mode", help="TIE's mode (default: the fast mode for this machine)")
    ap.add_argument("--beside", default="", help="more modes of TIE, for the table's last column")
    ap.add_argument("--real", action="store_true", help="TIE as a user gets it too: guess-ahead as it comes, on real requests, for a second aggregate")
    ap.add_argument("--warm-table", action="store_true", help="Qwen4: its table is read into memory once TIE is ready, as llama.cpp does by itself; without it TIE reads what it needs from the file")
    ap.add_argument("--until", type=int, default=0, help="Unix time after which no other model is started")
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for a model file")
    argv, i = [], 1                     # (--mode --fast: argparse takes such a value for an option)
    while i < len(sys.argv):
        two = sys.argv[i] in ("--mode", "--beside") and i + 1 < len(sys.argv)
        argv.append(sys.argv[i] + "=" + sys.argv[i + 1] if two else sys.argv[i])
        i += 1 + two
    a = ap.parse_intermixed_args(argv)
    if a.do == "table":
        return table(a.models, a.short)
    a.models = a.models or COUNT
    for m in a.models:
        if m not in pins():
            raise SystemExit("no model %s in pins.tsv" % m)
    if a.do == "run":
        if a.before and a.check < 1:
            raise SystemExit("--check: at least one model has to show that the earlier numbers hold")
        a.out = a.out or os.path.join(a.work, "out")
        a.tie = os.path.abspath(a.tie)
        return run(a)
    return (fetch if a.do == "fetch" else build)(a)


if __name__ == "__main__":
    sys.exit(main())
