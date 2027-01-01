#!/usr/bin/env python3
"""pressure_test.py --bin ENGINE [--bin35 ENGINE] [--server SERVER --model MODEL.gguf] [--minutes N] [--seed N] [--only GLOB,..] [--out FILE]
pressure_test.py .. --first FINDING.json --good COMMIT [--minutes N]

What comes only under load: a crash, other tokens, or no answer, that a test on an idle machine sees once in a hundred runs or never.
The tests are those that there are (tests/exact/together_test.py for the engine, every family with its guesses, states and grammars;
gpu/vfio/slots_server_test.py for the server: cancelled requests, clients that leave, a full queue, a killed engine), each run with
another seed.  The load is this program's:

  - 4 of them at once on every 4 CPUs, so 8 threads that compute on 4, and none of them has its CPU for itself (more, and a model takes minutes);
  - on each CPU a thread that sleeps for 50 to 250 microseconds, computes for 20 to 120 and sleeps again: an engine's thread is
    interrupted some thousand times a second, wherever it is.

What an engine guesses goes by how long its steps took, so on another machine it guesses elsewhere: two of three runs make it check 1, 2, 3, 4 or 15
guesses of the text and 1 to 3 of the model's own layer always.  How long prompts and answers are goes by the seed.

It ends after --minutes.  --out FILE gets a line of JSON for each kind of finding (test, model, what came), the first time that it comes: the command
that shows it, the seed, how often it came in how many runs, and for a crash where, if --kernel-log is a command that prints the kernel's log.
Exit status 1 if there is one.

--first: which commit has it first.  Between --good and this checkout's commit, along the merges' first parents, in halves: each one's engine is built
in a worktree of its own beside the build folder, and this checkout's test runs with it under the same load, for as long as 5 findings took here
(a minute at least).  A commit whose engine doesn't build is passed over.  Says the first one that has it, and how many clean runs the one before had."""
import argparse
import fnmatch
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AT_ONCE, CPUS = 4, 4
ENDS = {"together": 420, "server": 600}         # seconds: longer than this is no answer
KIND = re.compile("(near|load|head|embed|apart)-")
JITTER = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
static void *one(void *p) {
    long cpu = (long)p; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    unsigned r = cpu * 7919 + 1; struct timespec a, b;
    for (;;) {
        struct timespec t = {0, 50000 + rand_r(&r) % 200000}; nanosleep(&t, 0);
        long n = 20000 + rand_r(&r) % 100000; clock_gettime(CLOCK_MONOTONIC, &a);
        do clock_gettime(CLOCK_MONOTONIC, &b); while ((b.tv_sec - a.tv_sec) * 1000000000L + b.tv_nsec - a.tv_nsec < n);
    }
}
int main(int n, char **v) {
    prctl(PR_SET_PDEATHSIG, SIGKILL); prctl(PR_SET_TIMERSLACK, 1);
    for (int i = 1; i < n; i++) { pthread_t t; if (pthread_create(&t, 0, one, (void *)atol(v[i]))) return 1; }
    pause(); return 0;
}
"""


class Load:
    """the CPUs in cells of 4, and the threads that interrupt; .run(jobs, until) keeps 4 commands at work in each cell"""

    def __init__(self, folder, cells):
        cpus = sorted(os.sched_getaffinity(0))
        self.cells = [cpus[i:i + CPUS] for i in range(0, len(cpus), CPUS)]
        if len(self.cells) > 1 and len(self.cells[-1]) < CPUS:
            self.cells.pop()
        self.cells = self.cells[:cells or max(1, len(self.cells) // 2)]
        exe = os.path.join(folder, "jitter")
        with open(exe + ".c", "w") as f:
            f.write(JITTER)
        subprocess.run([os.environ.get("CC", "cc"), "-O2", "-pthread", "-o", exe, exe + ".c"], check=True)
        self.p = subprocess.Popen([exe] + [str(c) for x in self.cells for c in x])

    def stop(self):
        self.p.kill()
        self.p.wait()

    def run(self, job, until, each):
        """job() -> (test, model, seed, argv); each(that, how it ended, what it said, when it began) as they end; none begins after `until`"""
        lock, errors = threading.Lock(), []

        def work(cell):
            try:
                while time.monotonic() < until and self.p.poll() is None:
                    with lock:
                        x = job()
                    if x is None:
                        return
                    said, begin = os.path.join(cell[0], "said-%d" % threading.get_ident()), time.clock_gettime(time.CLOCK_BOOTTIME)
                    with open(said, "w+") as f:
                        tmp = tempfile.mkdtemp(dir=cell[0])
                        p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cell[1]))] + x[3], stdout=f, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT, env=dict(os.environ, TMPDIR=tmp))
                        try:                    # (what is at work when the time is over is let go without a word)
                            rc = p.wait(min(ENDS[x[0]], max(1, until + 20 - time.monotonic())))
                        except subprocess.TimeoutExpired:
                            rc = "late" if time.monotonic() < until + 15 else None
                            if rc:
                                f.write("\n" + threads(p.pid))
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        p.wait()
                        shutil.rmtree(tmp, ignore_errors=True)
                        f.seek(0)
                        text = f.read()
                    if rc is not None:
                        with lock:
                            each(x, rc, text, begin)
            except Exception as e:              # (a thread that dies says so: fewer runs than it looks like is no result)
                errors.append(repr(e))
        with tempfile.TemporaryDirectory() as d:
            t = [threading.Thread(target=work, args=((d, c),)) for c in self.cells for _ in range(AT_ONCE)]
            [x.start() for x in t]
            [x.join() for x in t]
        if self.p.poll() is not None:
            errors.append("the threads that interrupt ended")
        if errors:
            sys.exit("pressure_test: %s" % errors[:3])


def threads(group):
    """what each program of a group does: its threads' states, where the kernel has them asleep, and the seconds that they have computed"""
    out = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.getpgid(int(pid)) != group:
                continue
            said = []
            for t in os.listdir("/proc/%s/task" % pid):
                with open("/proc/%s/task/%s/stat" % (pid, t)) as f, open("/proc/%s/task/%s/wchan" % (pid, t)) as g:
                    x = f.read().rsplit(")", 1)[1].split()
                    said.append("%s %s %.0f s" % (x[0], g.read() or "-", (int(x[11]) + int(x[12])) / os.sysconf("SC_CLK_TCK")))
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                out.append("%s: %s" % (b" ".join(f.read().split(b"\0")[:9]).decode("utf-8", "replace")[-160:], ", ".join(said)))
        except (OSError, IndexError):
            continue
    return "; ".join(out)


def found(test, rc, text):
    """-> [(model or part, what came, the line)]: what came is the same word for the same fault, whatever the seed"""
    if rc == 0:
        return []
    if rc == "late":
        return [("", "no end", "no end after %d s; its last words, and what its threads do: %s" % (ENDS[test], text[-1000:]))]
    out = []
    for line in text.splitlines():
        if test == "together" and line.startswith("FAIL"):
            m = re.search(r"the engine ended(?:'|: status|, status),? ?(-?\d+)", line)
            out.append((line.split()[1], "ended %s" % m[1] if m else "too few taken" if "wrong:" not in line else "other tokens", line))
        elif test == "server" and re.search(r"\sFAIL\b", line):
            out.append((re.split(r"\s{2,}|\sFAIL", line.strip())[0][:60], "FAIL", line))
    if not out:                                 # (an assertion, no answer in the test's own time: the test's last words)
        last = [x for x in text.splitlines() if x.strip()][-1:] or [""]
        out.append(("", re.sub(r"\d+", "N", last[0])[:80], text[-600:]))
    return out


def command(test, a, name, seed, exe=None, exe35=None):
    """(one of the two modes in a run: a finding comes sooner.  The server's part "late" wants requests that take too long: less time for it)"""
    exe, exe35 = exe or a.bin, exe35 or a.bin35
    if test == "server":
        return [sys.executable, "gpu/vfio/slots_server_test.py", "--server", a.server, "--gpu", exe, "--model", a.model, "--seconds", "15", "--slow", "4" if name == "late" else "20", "--clients", "24", "--seed", str(seed)] + (["--only", name] if name else [])
    return [sys.executable, "tests/exact/together_test.py", "--bin", exe] + (["--bin35", exe35] if exe35 else []) + ["--modes=" + ("--exact", "--fast")[seed & 1], "--jobs", "1", "--rounds", "2", "--vary", "--seed", str(seed), "--only", name] + \
        ([] if seed % 3 == 0 else ["--guess", str((1, 2, 3, 4, 15)[seed // 6 % 5]), "--guess-layer", str(seed // 30 % 3 + 1)])


def models(only):
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path[:0] = ['tests/exact', 'scripts', 'aarch64/tests']; import models_test as m; print(*m.CASES)"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [n for n in r.stdout.split() if any(fnmatch.fnmatch(n, x) for x in only.split(","))]


def jobs(a, tests, names, rnd):
    """the server's parts are a seventh of the runs; then the models in another order each time.  Those of the weight types (KIND) are as many as all
    others together, and what they differ in is no matter of time: a quarter of them each time"""
    left = []
    kinds = [x for x in names if KIND.match(x)] if len(names) > 8 else []
    rest = [x for x in names if x not in kinds]

    def job():
        if "server" in tests and (not names or rnd.randrange(7) == 0):
            part, seed = rnd.choice(("crowd", "crowd", "chats", "late", "killed", "stopped")), rnd.randrange(1, 1 << 30)
            return "server", part, seed, command("server", a, part, seed)
        if not left:
            left.extend(rest + rnd.sample(kinds, (len(kinds) + 3) // 4))
            rnd.shuffle(left)
        name, seed = left.pop(), rnd.randrange(1, 1 << 30)
        return "together", name, seed, command("together", a, name, seed)
    return job


def crash(a, since):
    """where the kernel says that an engine ended, since then: the last such line"""
    if not a.kernel_log:
        return None
    r = subprocess.run(a.kernel_log, shell=True, capture_output=True, text=True)
    names = {os.path.basename(x)[:15] for x in (a.bin, a.bin35) if x}
    for line in reversed(r.stdout.splitlines()):
        m = re.match(r"\[\s*([\d.]+)\] (.*)", line)
        if m and float(m[1]) < since:
            break
        if m and any(n + "[" in m[2] for n in names) and (" ip" in m[2] or "ip:" in m[2] or "pc " in m[2]):
            return m[2]
    return None


def search(a):
    rnd, seen, n = random.Random(a.seed), {}, {}
    tests = ["together"] + (["server"] if a.server else [])
    names = models(a.only)
    commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    begin = time.monotonic()

    def each(x, rc, text, start):
        test, name, seed, argv = x
        n[test, name] = n.get((test, name), 0) + 1
        for model, what, line in found(test, rc, text):
            key = test, model or name, what
            if key not in seen:
                seen[key] = dict(test=test, model=model or name, run=name, what=what, line=line[:1200], seed=seed, commit=commit, machine=os.uname().machine, after=round(time.monotonic() - begin),
                                 command=" ".join(argv), times=0, crash=crash(a, start) if "ended" in what else None)
                print("FOUND %s, %s: %s" % key, "\n     ", line[:600], flush=True)
            seen[key]["times"] += 1
    with tempfile.TemporaryDirectory() as d:
        load = Load(d, a.cells)
        try:
            load.run(jobs(a, tests, names, rnd), begin + a.minutes * 60, each)
        finally:
            load.stop()
    for f in seen.values():
        f["runs"], f["minutes"] = n[f["test"], f["run"]], a.minutes
        f["again"] = "python3 tests/pressure_test.py --bin %s%s --minutes 3 --only '%s'" % (a.bin, " --bin35 " + a.bin35 if a.bin35 else "", f["run"]) if f["test"] == "together" else f["command"]
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in seen.values())
    missed = [x for x in names if ("together", x) not in n]
    print("pressure_test: %s at %s, %d runs of %d models%s in %g minutes, %d CPUs%s" % (
        "FOUND %d" % len(seen) if seen else "ok", commit, sum(n.values()), len(names) - len(missed), " and the server" if a.server else "", a.minutes, len(load.cells) * CPUS, "; not reached: " + " ".join(missed) if missed else ""))
    return 1 if seen or not n else 0


def first(a):
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    with open(a.first) as f:
        want = json.loads(f.readline())
    until = time.monotonic() + a.minutes * 60
    seconds = max(60, 5 * want["minutes"] * 60 / want["times"] / 2)      # (/ 2: this model alone runs, so it comes more often)
    here = git("rev-parse", "HEAD").strip()
    line = git("rev-list", "--first-parent", "--reverse", "%s..%s" % (a.good, here)).split()
    line.insert(0, git("rev-parse", a.good).strip())
    old = os.path.join(os.path.dirname(ROOT), "pressure-old")
    git("worktree", "prune")
    if not os.path.isdir(old):
        git("worktree", "add", "--detach", "--force", old, here)
    rel = [os.path.relpath(x, ROOT) for x in (a.bin, a.bin35) if x]
    tried = {}

    def has(i):
        """True, False, or None: its engine doesn't build"""
        if i in tried:
            return tried[i][0]
        subprocess.run(["git", "checkout", "-q", "-f", "--detach", line[i]], cwd=old, check=True)
        r = subprocess.run(["make", "-s"] + rel, cwd=old, capture_output=True, text=True)
        n, hit = [0], []
        if r.returncode == 0:
            exe = [os.path.join(old, x) for x in rel] + [None]
            rnd = random.Random(line[i])

            def job():
                seed = rnd.randrange(1, 1 << 30)
                return None if hit else (want["test"], want["run"], seed, command(want["test"], a, want["run"], seed, exe[0], exe[1]))

            def each(x, rc, text, start):
                n[0] += 1
                if any((m or x[1], w) == (want["model"], want["what"]) for m, w, _ in found(x[0], rc, text)):
                    hit.append(1)
            with tempfile.TemporaryDirectory() as d:
                load = Load(d, a.cells)
                try:
                    load.run(job, time.monotonic() + seconds, each)
                finally:
                    load.stop()
        tried[i] = (None if r.returncode else bool(hit), n[0])
        print("%s %s: %s, %d runs" % (line[i][:9], git("log", "-1", "--format=%ci %s", line[i]).strip()[:90], {None: "doesn't build", True: "has it", False: "clean"}[tried[i][0]], n[0]), flush=True)
        return tried[i][0]
    lo, hi = 0, len(line) - 1
    if not has(hi):
        print("first: it didn't come again at %s in %d runs" % (here[:9], tried[hi][1]))
        return 1
    if has(lo):
        print("first: %s has it already, look further back" % line[lo][:9])
        return 1
    while hi - lo > 1 and time.monotonic() < until:
        mid = (lo + hi) // 2
        near = sorted(range(lo + 1, hi), key=lambda i: abs(i - mid))
        at = next((i for i in near if has(i) is not None), None)
        if at is None:
            break
        lo, hi = (lo, at) if tried[at][0] else (at, hi)
    said = "first: %s has it, %s was clean in %d runs%s: %s" % (line[hi][:9], line[lo][:9], tried[lo][1], "" if hi - lo == 1 else " (%d commits between them not told apart)" % (hi - lo - 1), git("log", "-1", "--format=%s", line[hi]).strip())
    print(said)
    git("worktree", "remove", "--force", old)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--server", help="the server's program: its tests, too")
    ap.add_argument("--model", help="the server's: synth-q3-tools.gguf")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=int(time.time()))
    ap.add_argument("--only", default="*", help="the models of tests/exact/models_test.py")
    ap.add_argument("--cells", type=int, help="fours of CPUs (half of the machine's)")
    ap.add_argument("--out")
    ap.add_argument("--kernel-log", help='for a crash\'s place: "sudo -n dmesg"')
    ap.add_argument("--first", metavar="FINDING.json")
    ap.add_argument("--good", help="a commit that hasn't got it")
    a = ap.parse_args()
    for x in ("bin", "bin35", "server", "model"):
        setattr(a, x, getattr(a, x) and os.path.abspath(getattr(a, x)))
    if bool(a.server) != bool(a.model) or bool(a.first) != bool(a.good):
        ap.error("--server and --model, --first and --good go together")
    return first(a) if a.first else search(a)


if __name__ == "__main__":
    sys.exit(main())
