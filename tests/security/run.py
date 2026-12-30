#!/usr/bin/env python3
"""run.py [check | list | run] [--part A,B] [--only TEXT] [--rest] [--jobs N] [--logs DIR]

The tests that hold a security fault fixed, in one place: tests/security/cases.txt.  Most of them live beside the code
they test and run in a workflow of their own; the list says which.  Needs python3 alone, and what a case itself needs.

  check   (a second, no build) every test in the list is still there: the Go function, the make target, the script; and the
          workflow that is said to run it still does.  So none of them goes missing by a new name or a deleted line.
          A test that another one of the list runs has its line too (inside FILE WORD): FILE has to go on naming it.
  run     (the default) check, then the cases, side by side.  A Go test that is skipped or doesn't exist fails here, where
          `go test -run` says nothing.  Make targets run one after the other: two builds in one tree disturb each other.
  list    the cases that would run

  --part  go, scripts, engine, noos, gpu     --rest   only what no workflow runs already
  --only  cases whose name has TEXT in it    --logs   where the output goes (default: build/security)
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import platform
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIST = os.path.join(ROOT, "tests/security/cases.txt")
PARTS = ("go", "scripts", "engine", "noos", "gpu")
HOST = {"x86_64": "x86", "amd64": "x86", "aarch64": "a64", "arm64": "a64"}.get(platform.machine(), platform.machine())


class Case:
    def __init__(self, line, number):
        fields = [f.strip() for f in line.split("|")]
        if len(fields) != 4:
            sys.exit("cases.txt:%d: four fields, not %d" % (number, len(fields)))
        part, self.name, self.where, self.command = fields
        self.part, _, self.arch = part.partition("@")
        if self.part not in PARTS or self.arch not in ("", "x86", "a64"):
            sys.exit("cases.txt:%d: part %r" % (number, part))
        self.words = self.command.split()
        self.builds = self.words[0] == "make" or "null_linux.sh" in self.command or "&& make" in self.command
        self.kind = self.words[0] if self.words[0] in ("go", "make", "inside") else "sh"
        if self.kind == "go":
            self.tags = "".join(w[5:] for w in self.words[2:] if w.startswith("tags="))
            self.package = self.words[1]
            self.tests = [w for w in self.words[2:] if not w.startswith("tags=")]

    def here(self):
        return self.arch in ("", HOST)

    def shell(self):
        return self.command.replace("{arch}", HOST)


def cases():
    with open(LIST, encoding="utf-8") as f:
        return [Case(line, n) for n, line in enumerate(f, 1) if line.strip() and not line.startswith("#")]


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
        return f.read()


def lines_of(path):
    """a file's lines without its comments; a workflow's with what its make targets of mk/ci.mk run"""
    lines = [x for x in read(path).splitlines() if not x.lstrip().startswith("#")]
    if path.startswith(".github/workflows/"):
        jobs = read("mk/ci.mk")
        for t in sorted(set(re.findall(r"\bci-[a-z0-9-]+", "\n".join(lines)))):
            m = re.search(r"^%s:.*\n((?:\t.*\n)*)" % re.escape(t), jobs, re.M)
            lines += m.group(1).splitlines() if m else []
            for f in re.findall(r"\$\(CI_JOBS\)/([\w-]+\.sh)", m.group(1) if m else ""):
                lines += [x for x in read("scripts/ci/jobs/" + f).splitlines() if not x.lstrip().startswith("#")]
    return lines


def named(path, what):
    """a line of the file, and not a comment, has these words"""
    lines = lines_of(path)
    return os.path.exists(os.path.join(ROOT, path)) and re.search(r"(?<![\w-])" + re.escape(what) + r"(?![\w-])", "\n".join(lines))


def check(all_cases):
    """what of the list is gone"""
    wrong, targets = [], set(re.findall(r"^([A-Za-z0-9_.-]+)(?: [A-Za-z0-9_. -]*)?:(?!=)", "\n".join(map(read, ["Makefile", "tests/exact/exact.mk"] + sorted(glob.glob(os.path.join(ROOT, "mk", "*.mk"))))), re.M))
    names = [c.name for c in all_cases]
    for n in sorted({n for n in names if names.count(n) > 1}):
        wrong.append("%s: twice in the list" % n)
    for c in all_cases:
        if c.kind == "go":
            sources = glob.glob(os.path.join(ROOT, "server", c.package, "*_test.go"))
            there = set(re.findall(r"^func (Test\w+)\(", "\n".join(read(s) for s in sources), re.M))
            wrong += ["%s: no %s in server/%s" % (c.name, t, os.path.normpath(c.package)) for t in c.tests if t not in there]
        elif c.kind == "inside":
            if not named(c.words[1], " ".join(c.words[2:])):
                wrong.append("%s: %s doesn't run %s any more" % (c.name, c.words[1], " ".join(c.words[2:])))
        else:
            for arch in ([c.arch] if c.arch else ["x86", "a64"]) if "{arch}" in c.command else [""]:
                for part in re.findall(r"(?:^|&& )make ([^&]*)", c.command):
                    for w in part.replace("{arch}", arch).split():
                        if "=" not in w and w not in targets:
                            wrong.append("%s: no make target %s" % (c.name, w))
            for w in c.words:
                if re.search(r"/[\w.-]+\.(py|sh)$", w) and not os.path.exists(os.path.join(ROOT, w)):
                    wrong.append("%s: no %s" % (c.name, w))
            for m in re.findall(r"cd (\S+) && python3 -B -m unittest (\w+)", c.command):
                if not os.path.exists(os.path.join(ROOT, m[0], m[1] + ".py")):
                    wrong.append("%s: no %s/%s.py" % (c.name, m[0], m[1]))
        if c.where == "-":
            continue
        workflow, _, what = c.where.partition(" ")
        path = ".github/workflows/%s.yml" % workflow
        if not os.path.exists(os.path.join(ROOT, path)):
            wrong.append("%s: no %s" % (c.name, path))
        elif not named(path, what):
            wrong.append("%s: %s doesn't run %s any more" % (c.name, path, what))
    for path, arch in ((".github/workflows/ci.yml", "x86"), (".github/workflows/worker.yml", "a64")):     # the rest runs there
        run = re.search(r"^[^#\n]*\bmake:? .*?test-security-rest PART=([\w,]+)", read(path), re.M)
        for c in all_cases:
            if c.where == "-" and c.arch in ("", arch) and not (c.arch == "" and arch == "a64") and (not run or c.part not in run.group(1).split(",")):
                wrong.append("%s: %s has no make test-security-rest PART=%s" % (c.name, path, c.part))
    return wrong


def tail(text, n=25):
    lines = [x for x in text.splitlines() if x.strip()]
    return "\n".join("      " + x[:300] for x in lines[-n:])


def run_go(group, logs):
    """the Go cases of one package and one set of tags, in one go test: [(case, why it failed or None, seconds)]"""
    first = group[0]
    want = sorted({t for c in group for t in c.tests})
    command = ["go", "test", "-json", "-count=1"] + (["-tags", first.tags] if first.tags else [])
    command += ["-run", "^(%s)$" % "|".join(want), first.package]
    p = subprocess.run(command, cwd=os.path.join(ROOT, "server"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    name = re.sub(r"\W+", "-", first.package + first.tags).strip("-") or "server"
    with open(os.path.join(logs, "go-%s.log" % name), "w") as f:
        f.write(p.stdout)
    result, took, output, other = {}, {}, {}, []
    for line in p.stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            other.append(line)
            continue
        test = (e.get("Test") or "").split("/")[0]
        if e["Action"] in ("output", "build-output"):
            (output.setdefault(test, []) if test else other).append(e["Output"].rstrip("\n"))
        elif e["Action"] in ("pass", "fail", "skip") and test and e["Test"] == test:
            result[test], took[test] = e["Action"], e.get("Elapsed", 0)
    out = []
    for c in group:
        why = []
        for t in c.tests:
            if result.get(t) != "pass":
                what = {"fail": "failed", "skip": "was skipped", None: "did not run"}[result.get(t)]
                why.append("%s %s\n%s" % (t, what, tail("\n".join(output.get(t) or other))))
        out.append((c, "\n".join(why) or None, sum(took.get(t, 0) for t in c.tests)))
    return out


def run_one(c, logs):
    start = time.monotonic()
    # what the make above this script was given (PART=..) is not for the makes below it
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "MAKELEVEL", "PART", "JOBS")}
    env["MAKEFLAGS"] = "-j%d" % (os.cpu_count() or 1)
    p = subprocess.run(["sh", "-c", c.shell()], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    with open(os.path.join(logs, re.sub(r"\W+", "-", c.name) + ".log"), "w") as f:
        f.write(p.stdout)
    return c, None if p.returncode == 0 else "exit %d\n%s" % (p.returncode, tail(p.stdout)), time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("what", nargs="?", default="run", choices=("check", "list", "run"))
    ap.add_argument("--part", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--logs", default=os.path.join(ROOT, "build/security"))
    a = ap.parse_args()
    every = cases()
    parts = [p for p in re.split(r"[, ]+", a.part) if p] or list(PARTS)
    for p in parts:
        if p not in PARTS:
            sys.exit("run.py: no part %r (%s)" % (p, ", ".join(PARTS)))
    chosen = [c for c in every if c.part in parts and a.only.lower() in c.name.lower() and not (a.rest and c.where != "-")]
    elsewhere = [c for c in chosen if not c.here()]
    chosen = [c for c in chosen if c.here() and (c.kind != "inside" or a.what == "list")]
    if a.what == "list":
        for c in chosen:
            print("%-8s %-72s %s" % (c.part, c.name, c.shell()))
        return 0
    wrong = check(every)
    for w in wrong:
        print("GONE  " + w)
    print("security: %d cases in the list, %s" % (len(every), "%d things gone" % len(wrong) if wrong else "all there"))
    if a.what == "check":
        return 1 if wrong else 0
    if not chosen:
        sys.exit("run.py: nothing to run")
    os.makedirs(a.logs, exist_ok=True)
    groups = {}
    for c in chosen:
        if c.kind == "go":
            groups.setdefault((c.package, c.tags), []).append(c)
    failed, start = 0, time.monotonic()

    def say(row):
        c, why, seconds = row
        print("%-5s %6.1f s  %-8s %s%s" % ("FAIL" if why else "ok", seconds, c.part, c.name, "\n" + why if why else ""), flush=True)
        return row

    with cf.ThreadPoolExecutor(max(1, a.jobs)) as pool:
        jobs = [pool.submit(lambda: [say(run_one(c, a.logs)) for c in chosen if c.builds])]
        jobs += [pool.submit(lambda g=g: [say(r) for r in run_go(g, a.logs)]) for g in groups.values()]
        jobs += [pool.submit(lambda c=c: [say(run_one(c, a.logs))]) for c in chosen if c.kind != "go" and not c.builds]
        for j in cf.as_completed(jobs):
            failed += sum(1 for r in j.result() if r[1])
    if elsewhere:
        print("not on this machine (%s): %s" % (HOST, "; ".join(c.name for c in elsewhere)))
    print("security: %d cases ran in %.0f s, %d failed%s" % (len(chosen), time.monotonic() - start, failed, ", and the list has gaps" if wrong else ""))
    return 1 if failed or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
