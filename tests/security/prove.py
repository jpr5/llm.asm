#!/usr/bin/env python3
"""prove.py [check | list | run] [--turn today | --shard N/M] [--part A,B] [--only TEXT] [--jobs N] [--logs DIR] [--no-green]

Shows that each test in tests/security/cases.txt can fail.  tests/security/faults.txt has a small mistake for each of them: the
runner makes it in a copy of the tree, runs the test there, and takes it back.  A test that stays green, or that fails for another
reason than the one written down (a build that broke, a tool that isn't there, a time limit), proves nothing and is an error here.

  check   (a second) every line of the list has a mistake, on each machine that it is for, every Go test that it names is one that
          turns red, and the text that each mistake replaces is still in its file, once
  run     (the default) check, then the mistakes for this machine.  Each test runs without the mistake first: it has to pass
  list    the mistakes that would run

  plan    the jobs of the workflow as its matrix, today's with --turn today, for all machines
  reads   reads every file of the tree and plants nothing: what a job's record is made from

  --shard the part N of M   --turn today  today's: the days of a week together have them all   --on  as another machine
   --part, --only, --logs   as run.py's
  --jobs  copies of the tree, side by side   --no-green  don't run a test without its mistake first

faults.txt, for each mistake, and ===== behind it:
    fault: what is wrong now, in plain words, and no recipe
    case:  the name of the line in cases.txt
    red:   the Go tests that have to fail; for all others a regular expression that the output of the failing test has
    on:    x86, a64 or mac, if the mistake or its test is one of that machine (the others are for Linux)
    minutes: how long its test takes, if that is more than half a minute (the parts are made by it)
    run:   the command, if it isn't the line's own (a line with "inside" has none)
    --- FILE, the text that is there, ~~, the text in its place.  Nothing before the ~~: the text is added at the end of the file
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as suite  # noqa: E402  (beside this file)

HERE = "mac" if sys.platform == "darwin" else suite.HOST
FAULTS = os.path.join(suite.ROOT, "tests/security/faults.txt")
# a failure that says nothing of the thing under test
BROKEN = re.compile(r"\[build failed\]|\[setup failed\]|No rule to make target|command not found|No such file or directory: '(?:qemu|nasm|docker|gcc|as|ld)"
                    r"|^\S+: (?:fatal )?error: (?:symbol|parser|label|undefined|expression|instruction expected)|undefined reference to|Error: (?:unknown|undefined|unexpected|junk)", re.M)

# the machine ended something: that says nothing of the thing under test either, in a Go test too
MACHINE = re.compile(r"SIGKILL|\bKilled\b|signal: killed|No space left on device|Cannot allocate memory|MemoryError|fatal error: runtime: out of memory")


def killed():
    """how many programs the kernel has ended for want of memory, in this control group (a capped run's own) and on the machine"""
    n = 0
    try:
        with open("/proc/self/cgroup") as f:
            group = f.read().strip().rpartition(":")[2]
        for path, word in (("/sys/fs/cgroup" + group + "/memory.events", "oom_kill "), ("/proc/vmstat", "oom_kill ")):
            with open(path) as f:
                n += sum(int(line.split()[1]) for line in f if line.startswith(word))
    except (OSError, ValueError, IndexError):
        pass            # no Linux, or nothing to read there: MACHINE alone then
    return n


class Fault:
    def __init__(self, text, line, by_name):
        head, *edits = re.split(r"^--- ?(?=\S)", text, flags=re.M)
        self.line, fields = line, dict(re.findall(r"^(fault|case|red|on|run|minutes): *(.*\S)", head, re.M))
        for need in ("fault", "case", "red"):
            if need not in fields:
                sys.exit("faults.txt:%d: no %s:" % (line, need))
        self.name, self.red, self.on = fields["fault"], fields["red"], fields.get("on", "")
        if fields["case"] not in by_name:
            sys.exit("faults.txt:%d: no such line in cases.txt: %s" % (line, fields["case"]))
        self.case = by_name[fields["case"]]
        self.own = "run" in fields
        if self.own:                                                # the same line with another command
            self.case = suite.Case("%s | %s | - | %s" % (self.case.part + ("@" + self.case.arch if self.case.arch else ""), self.case.name, fields["run"]), line)
        if self.case.kind == "inside":
            sys.exit("faults.txt:%d: this line has no command of its own: run:" % line)
        self.arch = self.on or self.case.arch
        self.minutes = float(fields.get("minutes", 0.5))
        self.edits = []
        for e in edits:
            path, _, rest = e.partition("\n")
            old, mark, new = re.split(r"^(~~)$\n?", rest, maxsplit=1, flags=re.M) if re.search(r"^~~$", rest, re.M) else ("", "", "")
            if not mark:
                sys.exit("faults.txt:%d: %s: no ~~" % (line, path))
            self.edits.append((path.strip(), old, new))
        if not self.edits:
            sys.exit("faults.txt:%d: nothing is changed" % line)

    def here(self, on=""):
        on = on or HERE
        return self.arch == "mac" if on == "mac" else self.arch in ("", on)

    def group(self):
        """those of one test go one after the other in one copy of the tree: it is built once"""
        return (self.case.kind, self.case.command if self.case.kind != "go" else self.case.package + self.case.tags)

    def changed(self, root):
        """{path: (text, text with the mistake)}; an error if the place isn't there"""
        out = {}
        for path, old, new in self.edits:
            full = os.path.join(root, path)
            if path not in out:
                if not os.path.exists(full) and old:
                    raise ValueError("no %s" % path)
                with open(full, encoding="utf-8", errors="surrogateescape", newline="") as f:
                    text = f.read()
                out[path] = (text, text)
            was, now = out[path]
            if old and old not in now:                              # a part of a line
                old, new = old.rstrip("\n"), new.rstrip("\n")
            if old and now.count(old) != 1:
                raise ValueError("%s: the text to change is there %d times: %s" % (path, now.count(old), old.strip().split("\n")[0][:90]))
            out[path] = (was, now.replace(old, new) if old else now + new)
            if out[path][1] == was:
                raise ValueError("%s: nothing changes" % path)
        return out


def faults():
    by_name = {c.name: c for c in suite.cases()}
    with open(FAULTS, encoding="utf-8") as f:
        text = f.read()
    out, line = [], 1
    for block in re.split(r"^=====\n", text, flags=re.M):
        body = re.sub(r"\A(?:#.*\n|\s*\n)+", "", block)
        if len(re.findall(r"^fault: ", body, re.M)) > 1:
            sys.exit("faults.txt: no ===== between two mistakes, so the second one would never be made: line %d" % (line + block[:block.rindex("\nfault: ")].count("\n") + 1))
        if body.strip():
            out.append(Fault(body, line + block[:len(block) - len(body)].count("\n"), by_name))
        line += block.count("\n") + 1
    return out


def cost(some):
    return sum(f.minutes for f in some) + 1.5 * len({f.group() for f in some})      # (what a group needs is built first)


def shards(chosen, m):
    """the mistakes in m parts that take about as long as each other, the same ones every time"""
    units, groups = [], {}
    for f in chosen:
        groups.setdefault(f.group(), []).append(f)
    for g in groups.values():
        now = []
        for f in g:
            if now and cost(now + [f]) > 10:
                units.append(now)
                now = []
            now.append(f)
        units.append(now)
    out = [[] for _ in range(m)]
    for u in sorted(units, key=lambda u: (-cost(u), u[0].line)):
        min(out, key=cost).extend(u)
    return out


# the workflow's jobs for each machine (security.yml): a seventh of them each night, all of them for a release
JOBS = {"x86": 21, "a64": 14}
RUNNER = {"x86": "ubuntu-latest", "a64": "ubuntu-24.04-arm"}


def plan(day):
    """the workflow's matrix; day: 0..6, or None for all of them"""
    return [{"on": on, "runner": RUNNER[on], "shard": "%d/%d" % (i + 1, m)} for on, m in JOBS.items() for i in range(m) if day is None or i % 7 == day]


def check(all_faults):
    wrong = []
    for f in all_faults:
        try:
            f.changed(suite.ROOT)
        except (ValueError, OSError) as e:
            wrong.append("faults.txt:%d: %s: %s" % (f.line, f.name, e))
        if f.case.kind == "go":
            wrong += ["faults.txt:%d: %s is none of the line's tests" % (f.line, t) for t in f.red.split() if t not in f.case.tests]
        else:
            re.compile(f.red)
        for folder, arch in ("x86/", "x86"), ("aarch64/", "a64"):   # a test of each CPU's own part: the other's can't see it
            if "{arch}" in f.case.command and not f.arch and all(p.startswith(folder) for p, *_ in f.edits):
                wrong.append("faults.txt:%d: %s: only in %s, so it needs on: %s" % (f.line, f.name, folder, arch))
    names = [f.name for f in all_faults]
    wrong += ["faults.txt: twice: %s" % n for n in sorted({n for n in names if names.count(n) > 1})]
    for c in suite.cases():
        mine = [f for f in all_faults if f.case.name == c.name]
        if not mine:
            wrong.append("%s: no mistake shows that its test can fail" % c.name)
            continue
        for arch in ([c.arch] if c.arch else ["x86", "a64"]) if "{arch}" in c.command else []:
            if not any(f.arch in ("", arch) for f in mine):
                wrong.append("%s: no mistake on %s" % (c.name, arch))
        if c.kind == "go":
            shown = {t for f in mine for t in f.red.split()}
            wrong += ["%s: no mistake turns %s red" % (c.name, t) for t in c.tests if t not in shown]
    return wrong


def read_tree():
    """one hash of all that git has here"""
    names = subprocess.run(["git", "ls-files", "-z"], cwd=suite.ROOT, check=True, stdout=subprocess.PIPE).stdout.split(b"\0")
    h = hashlib.sha256()
    for n in names:
        path = os.path.join(os.fsencode(suite.ROOT), n)
        if n and os.path.lexists(path):
            if os.path.islink(path):
                what = os.readlink(path)
            else:
                with open(path, "rb") as f:
                    what = f.read()
            h.update(n + b"\0" + hashlib.sha256(what).digest())
    return h.hexdigest()


def copy_tree(to):
    """the files that git has, as they are now, and nothing that was built"""
    names = subprocess.run(["git", "ls-files", "-z"], cwd=suite.ROOT, check=True, stdout=subprocess.PIPE).stdout.decode().split("\0")
    for n in names:
        a, b = os.path.join(suite.ROOT, n), os.path.join(to, n)
        if n and os.path.lexists(a):
            os.makedirs(os.path.dirname(b), exist_ok=True)
            shutil.copy2(a, b, follow_symlinks=False)
    # some tests ask git which files there are, and which commit
    me = ["-c", "user.name=prove", "-c", "user.email=prove@localhost", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A", "-f"], me + ["commit", "-q", "-m", "the tree under test"]):
        subprocess.run(["git"] + args, cwd=to, check=True)


def attempt(case, logs, root, limit):
    """(failed, the whole output) of the case in the tree at root"""
    shutil.rmtree(logs, ignore_errors=True)     # (this mistake's own: another run may write beside it)
    os.makedirs(logs)
    if case.kind == "go":
        rows = suite.run_go([case], logs, root, limit)
        return rows[0][1] is not None, "\n".join(open(os.path.join(logs, n), errors="replace").read() for n in sorted(os.listdir(logs)))
    _, why, _ = suite.run_one(case, logs, root, limit)
    return why is not None, "\n".join(open(os.path.join(logs, n), errors="replace").read() for n in sorted(os.listdir(logs)))


def judge(f, failed, text):
    """None if the mistake was found for the right reason"""
    if not failed:
        return "STAYS GREEN: the test does not see it"
    if "run.py: over the time limit" in text:
        return "ran into the time limit, which proves nothing"
    if MACHINE.search(text):
        return "the machine ended something, so it proves nothing: %s" % MACHINE.search(text).group(0)
    if f.case.kind == "go":
        bad = set(re.findall(r'"Action":"fail"[^\n]*?"Test":"(\w+)"', text))
        missing = [t for t in f.red.split() if t not in bad]
        return "red, but not %s:\n%s" % (", ".join(missing), suite.tail(plain_go(text))) if missing else None
    if not re.search(f.red, text, re.M):
        return "red for another reason than the one written down (%s):\n%s" % (f.red, suite.tail(text))
    if BROKEN.search(text):
        return "something else broke, so it proves nothing: %s" % BROKEN.search(text).group(0)
    return None


def plain_go(text):
    return "".join(m.encode().decode("unicode_escape", "replace") for m in re.findall(r'"Output":"((?:[^"\\]|\\.)*)"', text))


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("what", nargs="?", default="run", choices=("check", "list", "run", "reads", "plan"))
    ap.add_argument("--turn", default="", choices=("", "today"))
    ap.add_argument("--shard", default="")
    ap.add_argument("--on", default="", choices=("", "x86", "a64", "mac"))
    ap.add_argument("--part", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 8))
    ap.add_argument("--logs", default=os.path.join(suite.ROOT, "build/security/prove"))
    ap.add_argument("--limit", type=int, default=3600)
    ap.add_argument("--no-green", action="store_true")
    a = ap.parse_args()
    every = faults()
    parts = [p for p in re.split(r"[, ]+", a.part) if p] or list(suite.PARTS)
    chosen = [f for f in every if f.case.part in parts and a.only.lower() in (f.case.name + " " + f.name).lower() and f.here(a.on)]
    today = datetime.date.today().toordinal() % 7
    if a.what == "plan":
        print(json.dumps({"include": plan(today if a.turn else None)}))
        return 0
    if a.shard:
        n, m = (int(x) for x in a.shard.split("/"))
        chosen = shards(chosen, m)[n - 1]
    elif a.turn and (a.on or HERE) in JOBS:
        chosen = [f for i, part in enumerate(shards(chosen, JOBS[a.on or HERE])) if i % 7 == today for f in part]
    if a.what == "reads":
        print("security: the tree %s" % read_tree())
        return 0
    if a.what == "list":
        for f in chosen:
            print("%-8s %4.1f %-60s %s" % (f.case.part, f.minutes, f.case.name[:60], f.name))
        return 0
    wrong = check(every)
    for w in wrong:
        print("GONE  " + w)
    lines = len({f.case.name for f in every})
    print("security: %d planted mistakes for %d lines, %s" % (len(every), lines, "%d things wrong" % len(wrong) if wrong else "all in place"))
    if a.what == "check":
        return 1 if wrong else 0
    sys.stdout.flush()
    if not chosen:
        sys.exit("prove.py: nothing to run")
    before = read_tree()
    groups = {}
    for f in chosen:
        groups.setdefault(f.group(), []).append(f)
    todo, start, seen, missed, lock = queue.Queue(), time.monotonic(), [], [], threading.Lock()
    for g in sorted(groups.values(), key=lambda g: (not g[0].case.builds, -len(g))):
        todo.put(g)

    def say(ok, seconds, f, why=""):
        with lock:
            print("%-6s %6.1f s  %-8s %s: %s%s" % ("red" if ok else "WRONG", seconds, f.case.part, f.case.name, f.name, "\n      " + why if why else ""), flush=True)
            (seen if ok else missed).append(f)

    def work(tree):
        copy_tree(tree)
        while True:
            try:
                group = todo.get_nowait()
            except queue.Empty:
                return
            green = {}
            for f in group:
                name = "%s-%d" % (re.sub(r"\W+", "-", f.name)[:80], f.line)
                began = time.monotonic()
                try:
                    if not a.no_green:
                        key = (f.case.command,)
                        if key not in green:
                            failed, text = attempt(f.case, os.path.join(a.logs, name + ".green"), tree, a.limit)
                            green[key] = suite.tail(plain_go(text) if f.case.kind == "go" else text) if failed else None
                        if green[key] is not None:
                            say(False, time.monotonic() - began, f, "fails without the mistake too, so it proves nothing:\n" + green[key])
                            continue
                    began = time.monotonic()
                    texts = f.changed(tree)
                    try:
                        for path, (_, now) in texts.items():
                            put(os.path.join(tree, path), now)
                        ended = killed()
                        why = judge(f, *attempt(f.case, os.path.join(a.logs, name), tree, a.limit))
                        if why is None and killed() != ended:
                            why = "the kernel ended a program for want of memory meanwhile, so it proves nothing: again, with fewer --jobs"
                    finally:
                        for path, (was, _) in texts.items():
                            put(os.path.join(tree, path), was)
                    say(why is None, time.monotonic() - began, f, why or "")
                except Exception as e:                              # an error here is no proof either
                    say(False, time.monotonic() - began, f, "%s: %s" % (type(e).__name__, e))

    top = tempfile.mkdtemp(prefix="prove-", dir=os.environ.get("TMPDIR") or None)
    try:
        jobs = []
        for i in range(min(max(1, a.jobs), len(groups))):
            tree = os.path.join(top, str(i))
            os.mkdir(tree)
            jobs.append(threading.Thread(target=work, args=(tree,)))
            jobs[-1].start()
        for j in jobs:
            j.join()
    finally:
        subprocess.run(["chmod", "-R", "u+w", top])
        shutil.rmtree(top, ignore_errors=True)
    for f in chosen:                                                # (whoever was to plant them ended before that: a full disk)
        if f not in seen and f not in missed:
            say(False, 0, f, "nobody planted it, so it proves nothing")
    if read_tree() != before:                                       # (a job's record says what was green: never a planted tree)
        wrong.append("the tree itself is another than before the run")
        print("GONE  " + wrong[-1])
    print("security: %d mistakes planted in %.0f s, %d seen by their tests, %d not%s" %
          (len(chosen), time.monotonic() - start, len(seen), len(missed), "; and: " + "; ".join(wrong) if wrong else ""))
    return 1 if missed or wrong else 0


def put(path, text):
    """the time of a file changes too: make goes by it"""
    was = os.stat(path).st_mtime_ns if os.path.exists(path) else 0
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write(text)
    now = max(time.time_ns(), was + 1_000_000)
    os.utime(path, ns=(now, now))
    if path.endswith(".py"):        # Python takes its compiled form for good by the second and the size alone
        folder, name = os.path.split(path)
        for old in glob.glob(os.path.join(folder, "__pycache__", name[:-3] + ".*.pyc")):
            os.remove(old)


if __name__ == "__main__":
    sys.exit(main())
