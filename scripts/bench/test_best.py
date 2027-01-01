#!/usr/bin/env python3
"""best.py's own rules, without a model: the aggregate, what is left out of it, the exit status, and which builds are tried where"""
import contextlib, io, json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import best, machine

bad = 0


def check(what, ok):
    global bad
    bad |= not ok
    print(("ok   " if ok else "FAIL ") + what)


def tabled(models, speeds, exact=False, more=()):
    """speeds: {(model, who, part): [a round's tokens/s]} -> (best.py table's text, its status)"""
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/runs.jsonl", "w") as f:
            f.write(json.dumps(dict(step="machine", machine="M", models=models)) + "\n")
            for (m, who, p), v in speeds.items():
                k, n = best.PARTS[p]
                for i, x in enumerate(v):
                    f.write(json.dumps(dict(model=m, step="round", round=i, who=who, part=k, n=n, tok_s=x, mode="--exact" if who == "tie" and exact else "--fast")) + "\n")
            for r in more:
                f.write(json.dumps(r) + "\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = best.table([d])
        return out.getvalue(), rc


def even(m, tie, llama):
    return {(m, w, p): [v, v * 3, v] for w, v in (("tie", tie), ("llama", llama)) for p in best.PARTS}


one = even("a", 200, 100)
t, rc = tabled(["a", "b"], {**one, **even("b", 100, 200)})
check("twice as fast and half as fast are 1.000 together", "over 2 models: 1.000**" in t and rc == 0)
t, rc = tabled(["a", "b"], {**one, **even("b", 100, 250)})
check("an aggregate behind: status 1, and the parts named", "over 2 models: 0.894**" in t and "Behind in 5 of 10" in t and rc == 1)
part = even("b", 1, 100)
del part["b", "llama", "R8192"]
t, rc = tabled(["a", "b", "c"], {**one, **part})
check("a model without a part isn't in the aggregate, and is named", "over 1 models: 2.000**" in t and "aggregate: b, without reading 8,192" in t and "aggregate: c, without any part" in t)
t, rc = tabled(["a", "b"], {**one, **part}, more=[dict(model="b", step="round", round=0, who="tie", mode="--fast", FAILED="prompt too long")])
check("a model that TIE can't run in full isn't a pass, and the reason is said", "over 1 models: 2.000**" in t and "TIE FAILED: b: prompt too long" in t and rc == 1)
t, rc = tabled(["a", "b"], {**one, **part}, more=[dict(model="b", step="round", who="llama", part="R", n=8192, FAILED="no memory")])
check("llama.cpp failing at a model isn't TIE's fault", "TIE FAILED" not in t and rc == 0)
t, rc = tabled(["a"], {**even("a", 50, 100), **{("a", "tie --fast", p): [110, 110, 110] for p in best.PARTS}}, exact=True)
check("where the server takes exact mode, fast mode is compared and exact mode stands beside it", "over 1 models: 1.100**" in t and "--exact 50.0" in t and rc == 0)
real = [dict(model="a", step="real", round=i, who="tie real", part="W", n=n, kind=k, tok_s=v, mode="--fast") for i in range(3) for n in (512, 8192) for k, v in (("json", 800), ("prose", 200))]
t, rc = tabled(["a"], one, more=real)
check("as a user gets it: writing is the geometric mean over the kinds of text, reading stays", "over 1 models: 2.000**" in t and "gets it, over 1 models: %.3f**" % (2 ** 0.6 * 4 ** 0.4) in t and rc == 0)
t, rc = tabled(["a"], one, more=[r for r in real if r["n"] == 512])
check("without the long part there is no second aggregate", "gets it" not in t)
check("no aggregate at all isn't a pass", tabled(["a"], {})[1] == 1)

was, best.busy = best.busy, lambda: 0.5
try:
    best.quiet(wait=0)
    check("nothing is measured beside another program", False)
except best.Busy:
    check("nothing is measured beside another program", True)
best.busy = was
ran, sub = [], best.subprocess
best.subprocess = type("S", (), dict(DEVNULL=None, run=staticmethod(lambda c, **k: ran.append(c))))
had = {k: getattr(os, k, None) for k in ("posix_fadvise", "POSIX_FADV_DONTNEED")}
os.posix_fadvise, os.POSIX_FADV_DONTNEED = (lambda *x: ran.append("out")), 4
best.into_memory(__file__, 1); best.into_memory(__file__, 2)
best.subprocess = sub
for k, v in had.items():
    setattr(os, k, v) if v is not None else delattr(os, k)
check("with several memory nodes a model's pages are spread over all of them, after the old ones went", ran == [["cat", __file__], "out", ["numactl", "--interleave=all", "cat", __file__]])
pins = best.pins()
check("every model that counts is pinned", all(len(pins.get(m, [])) == 5 for m in best.COUNT))


class Uname:
    sysname, machine = "Linux", ""


def builds(cpu, flags, kind="cpu"):
    Uname.machine, os_uname = cpu, os.uname
    os.uname, machine.flags = (lambda: Uname), (lambda: set(flags.split()))
    try:
        return machine.builds(dict(kind=kind))
    finally:
        os.uname = os_uname


b = builds("aarch64", "asimd sve i8mm")
check("an ARM server with SVE also gets builds without it, and KleidiAI", any("i8mm" in o and "sve" not in o and "NATIVE=OFF" in o for o in b.values()) and any("KLEIDIAI=ON" in o for o in b.values()))
check("OpenMP and llama.cpp's own threads are both tried on a CPU", all({("OPENMP=OFF" in o) for o in builds(c, f).values()} == {True, False} for c, f in (("x86_64", "avx2"), ("aarch64", "asimd"))))
check("an AMD GPU gets ROCm and Vulkan", len(builds("x86_64", "", "rocm")) == 2)


def again(speed, machine_was="M", models=("a", "b", "c"), had="abc", fail=()):
    """best.py run --before with a llama.cpp of this speed (100 in the earlier run) -> (who ran, model by model; the lines; the table)"""
    ran = []

    class S(best.Session):
        def tie(self, rnd, who, mode):
            ran.append((self.m, "tie"))
            for p, (k, n) in best.PARTS.items():
                self.put(step="round", round=rnd, who=who, part=k, n=n, tok_s=200, mode=mode)

        def llama(self, step, part, ns, rnd=None, **k):
            ran.append((self.m, "llama"))
            if self.m in fail:
                raise RuntimeError("no")
            for n in ns:
                self.put(step=step, round=rnd, who="llama", part=part, n=n, tok_s=speed(self.m, part, n))
            return []
    old = {k: getattr(best, k) for k in ("Session", "into_memory", "pins", "path")}
    m, mode = machine.machine, machine.server_mode
    best.Session, best.into_memory, best.pins, best.path = S, lambda *x: None, lambda: {}, lambda *x: ""
    machine.machine, machine.server_mode = (lambda: dict(name="M", kind="cpu", cpus=4, cores=4, nodes=1)), (lambda *x: "--fast")
    b = {p: dict(build="B", t=4, inter=0, fa=1, ub=512) for p in best.PARTS}
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/old", "w") as f:
            f.write(json.dumps(dict(step="machine", machine=machine_was, models=list(had))) + "\n")
            for x in had:
                f.write(json.dumps(dict(model=x, step="best", best=b)) + "\n")
                for p, (k, n) in best.PARTS.items():
                    for i in range(3):
                        f.write(json.dumps(dict(model=x, step="round", round=i, who="llama", part=k, n=n, tok_s=100)) + "\n")
        a = type("A", (), dict(out=d + "/new", work=d, tie=__file__, name="t", machine=None, llama=["B=x"], models=list(models), until=0, wait=0, rounds=2, mode=None, beside="", real=False,
                               before=[d + "/old"], check=2))
        a.models = [x for x in a.models]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                best.run(a)
                best.table([a.out])
            lines = best.rows(a.out + "/runs.jsonl")
        except SystemExit as x:
            lines, ran = [], [str(x)]
        finally:
            for k, v in old.items():
                setattr(best, k, v)
            machine.machine, machine.server_mode = m, mode
    return ran, lines, out.getvalue()


def beside(ran):
    return "".join(sorted({m for m, w in ran if w == "llama"}))


ran, lines, text = again(lambda m, k, n: 101)
check("where llama.cpp is as fast as before, it runs for two models, and TIE for all", beside(ran) == "ab" and {m for m, w in ran if w == "tie"} == set("abc") and "over 3 models: " in text)
check("a number of an earlier run is marked in its line and in the table", all(r.get("before") for r in lines if r.get("model") == "c" and r.get("who") == "llama") and text.count("an earlier run's") >= 5 and
      not any(r.get("before") for r in lines if r.get("model") == "a" and r.get("who") == "llama"))
check("where it is 3% faster as a whole, it runs for all", beside(again(lambda m, k, n: 103)[0]) == "abc")
check("where one part is 8% slower, it runs for all", beside(again(lambda m, k, n: 92 if (m, k, n) == ("b", "R", 512) else 100.5)[0]) == "abc")
check("a check that fails takes nothing earlier", beside(again(lambda m, k, n: 100, fail="a")[0]) == "abc")
check("another machine's numbers aren't taken", "is from N, this is M" in again(lambda m, k, n: 100, machine_was="N")[0][0])
check("a model that the earlier run didn't have is measured in full, behind the others", again(lambda m, k, n: 100, models="cab", had="ab")[0][-1][0] == "c" and beside(again(lambda m, k, n: 100, models="cab", had="ab")[0]) == "abc")
sys.exit(bad)
