#!/usr/bin/env python3
"""reads.py OUT.json JOB TARGET.. [NAME=VALUE ..] [env:NAME=VALUE ..] -- make those targets (env: a variable of the
environment, not of make's command line, which would go ahead of upstream's own Makefiles; a value may name another as
$NAME), and record what that took of ours:
the files that were read (with their contents' hashes), the folders that were listed, the names that were looked for and
weren't there, and what make itself says it would run.  needed.py skips a job later while all of that is as it was.
Written only if make ends well.  Linux, with strace; the status is make's.

What counts is what the kernel was asked by any process of the job.  Left out: what git doesn't know (build/, caches),
.git, and the Makefile, for which make's own list of commands stands (every job reads it, and few change with it)."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CALLS = "%file,fchdir,getdents,getdents64"
LINE = re.compile(r"^(\d+)(?:<([^>]*)>)? +(\w+)\((.*)$")
AT = re.compile(r'^(?:AT_FDCWD|-?\d+)(?:<((?:[^>\\]|\\.)*)>)?, "((?:[^"\\]|\\.)*)"')
PLAIN = re.compile(r'^"((?:[^"\\]|\\.)*)"')
FD = re.compile(r"^\d+<((?:[^>\\]|\\.)*)>")
MINE = "scripts/ci/needed/py/"
READS = {"open", "openat", "openat2", "execve", "execveat"}


def machine():
    """the kind of machine: another one's green says nothing about this one"""
    return "%s-%s" % (os.uname().machine, os.environ.get("ImageOS", "?"))


def text(s):
    return re.sub(r"\\(x[0-9a-f]{2}|[0-7]{1,3}|.)", lambda m: chr(int(m[1][1:], 16)) if m[1][0] == "x" else chr(int(m[1], 8)) if m[1][0].isdigit()
                  else {"n": "\n", "t": "\t", "r": "\r"}.get(m[1], m[1]), s).encode("latin-1").decode("utf-8", "surrogateescape")


class Tree:
    """what git has in the checkout: its files and folders"""

    def __init__(self, root=ROOT):
        self.root = root
        out = subprocess.run(["git", "-c", "safe.directory=" + root, "-C", root, "ls-files", "-z"], check=True, capture_output=True).stdout.decode("utf-8", "surrogateescape")
        self.files = set(out.split("\0")) - {""}
        self.dirs = {}
        for f in self.files:
            while True:
                d, n = os.path.split(f)
                if n in self.dirs.setdefault(d, set()):
                    break
                self.dirs[d].add(n)
                if not d:
                    break
                f = d
        self.memo = {}

    def file(self, f):
        """a file's contents (and a link's place, and whether it can be run), - for none"""
        if f not in self.memo:
            p = os.path.join(self.root, f)
            try:
                if os.path.islink(p):
                    b = b"link " + os.fsencode(os.readlink(p))
                else:
                    with open(p, "rb") as g:
                        b = (b"x " if os.stat(p).st_mode & 0o100 else b"f ") + g.read()
                self.memo[f] = hashlib.sha256(b).hexdigest()[:32]
            except OSError:
                self.memo[f] = "-"
        return self.memo[f]

    def all_names(self):
        return hashlib.sha256("\n".join(sorted(self.files)).encode("utf-8", "surrogateescape")).hexdigest()[:32]

    def names(self, d):
        return hashlib.sha256("\n".join(sorted(self.dirs.get(d, ()))).encode("utf-8", "surrogateescape")).hexdigest()[:32]


def split(args):
    """-> (make's arguments, the variables of the environment)"""
    return [a for a in args if not a.startswith("env:")], dict(a[4:].split("=", 1) for a in args if a.startswith("env:"))


def make_says(args, root=ROOT):
    """what make would run for these targets if nothing were built, and what it hands on to the programs' environment:
    two Makefiles that say the same are the same to the job"""
    args, more = split(args)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("MAKE", "MFLAGS", "NASM_CACHE"))}, **more}
    r = subprocess.run(["make", "-C", root, "--no-print-directory", "-Bnk"] + args, capture_output=True, env=env)
    with open(os.path.join(root, "Makefile"), "rb") as f:
        exports = b"\n".join(l for l in f.read().split(b"\n") if re.match(rb"\s*(un)?export\b|\.SHELLFLAGS|SHELL\b|\.ONESHELL", l))
    return hashlib.sha256(r.stdout.replace(os.fsencode(root), b"ROOT") + b"\0" + exports).hexdigest()[:32]


def of_history(argv):
    """does this git command read more than the checkout: earlier commits, or files out of a commit?"""
    a = [text(x) for x in re.findall(r'"((?:[^"\\]|\\.)*)"', argv)][1:]
    while a and a[0].startswith("-"):
        del a[:2 if a[0] in ("-C", "-c") else 1]
    # (Go asks for the commit's number and time, status and show -s, which go into a program and nowhere else)
    return bool(a) and a[0] not in ("rev-parse", "ls-files", "status", "check-ignore", "config", "version", "update-index", "symbolic-ref") and not (a[0] in ("show", "log") and "-s" in a)


def watch(lines, tree):
    """strace's lines -> (files, folders listed, names not there) of the repository, and the first git command that read its history"""
    history = []
    files, listed, absent, cwds = set(), set(), set(), {tree.root}
    root, elsewhere = tree.root + "/", set()

    def seen(path, call, ok):
        path = os.path.normpath(path)
        if path == tree.root:
            return
        if not path.startswith(root):
            real = os.path.realpath(path) if ok else path       # a link from elsewhere (/w -> the checkout)
            if not real.startswith(root):
                return
            path = real
        f = path[len(root):]
        if f == ".git" or f.startswith((".git/", MINE)) or f == "Makefile":
            if f == ".git/index":
                listed.add("*")
            return
        if ok:                                  # a link on the way: what it leads to counts beside it
            real = os.path.realpath(path)
            if real != path and real.startswith(root):
                g = real[len(root):]
                if g in tree.files:
                    files.add(g)
                for i in range(1, len(f.split("/"))):
                    up = "/".join(f.split("/")[:i])
                    if up in tree.files:
                        files.add(up)
        if f in tree.files:
            files.add(f)
        elif f in tree.dirs:
            return
        elif not ok or f.split("/")[0] not in ("build",):
            absent.add(f)
    for line in lines:
        m = LINE.match(line)
        if not m:
            continue
        call, rest = m[3], m[4]
        ok = not re.search(r"\) *= -1 ", rest)
        # what the job's make looks for is in what it says (make -n); but not of a make that a script starts in another folder
        if call.startswith("execve") and ok and re.match(r'"[^"]*/git", \[', rest) and of_history(rest[rest.index("["):rest.index("]")]):
            history.append(rest[rest.index("["):rest.index("]") + 1][:100])
        if m[2] == "make" and call == "chdir" and ok:
            elsewhere.add(m[1])
        if m[2] == "make" and m[1] not in elsewhere and (call not in READS or not ok):
            continue
        if call in ("getdents", "getdents64", "fchdir"):
            g = FD.match(rest)
            if g:
                p = os.path.normpath(text(g[1]))
                if call == "fchdir":
                    cwds.add(p)
                elif p == tree.root or p.startswith(root):
                    listed.add(p[len(root):] if p != tree.root else "")
                    listed.discard(MINE.rstrip("/"))
            continue
        g = AT.match(rest)
        if g:
            p = text(g[2])
            if not p:
                continue
            if p.startswith("/"):
                seen(p, call, ok)
            elif g[1]:
                seen(os.path.join(text(g[1]), p), call, ok)
            else:
                for c in list(cwds):
                    seen(os.path.join(c, p), call, ok)
            continue
        g = PLAIN.match(rest)
        if g:
            p = text(g[1])
            if call == "chdir" and ok:
                cwds.update({os.path.normpath(os.path.join(c, p)) for c in list(cwds)})
            for c in [""] if p.startswith("/") else list(cwds):
                seen(os.path.join(c, p), call, ok)
    ignored = set()
    if absent:              # (made while the job ran, or git ignores it: not a file that a commit could bring)
        r = subprocess.run(["git", "-c", "safe.directory=" + tree.root, "-C", tree.root, "check-ignore", "-z", "--stdin", "--no-index"], input="\0".join(sorted(absent)).encode("utf-8", "surrogateescape"), capture_output=True)
        ignored = set(r.stdout.decode("utf-8", "surrogateescape").split("\0"))
    absent = {a for a in absent - ignored if not os.path.lexists(os.path.join(tree.root, a))}
    return files, listed, {a for a in absent if os.path.dirname(a) not in absent}, history[:1]


def main():
    out, job, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    # what is built already would be taken as it is, and its sources never read: no record then (NVIDIA's files, fetched and
    # checked, may be there: what names them, gpu/firmware*.pins, is read by those who check)
    run, more = split(args)
    run, more = ["make"] + [os.path.expandvars(a) for a in run], {k: os.path.expandvars(v) for k, v in more.items()}
    built = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(ROOT, "build")) for f in fs]
    if [f for f in built if not f.startswith(os.path.join(ROOT, "build/gpu/firmware"))]:
        print("reads.py: something is built here already (%s): it runs, without a record" % built[0], flush=True)
        return subprocess.run(run, cwd=ROOT, env={**os.environ, **more}).returncode
    tree = Tree()
    says = make_says(args)
    with tempfile.TemporaryDirectory() as d:
        fifo = os.path.join(d, "trace")
        os.mkfifo(fifo)
        p = subprocess.Popen(["strace", "-f", "--seccomp-bpf", "-qqq", "-Y", "-y", "-s", "4096", "-e", "trace=" + CALLS, "-e", "signal=none", "-o", fifo] + run, cwd=ROOT,
                             env={**os.environ, **more, "PYTHONPATH": os.pathsep.join([os.path.join(ROOT, "scripts/ci/needed/py")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
                                  "PYTHONDONTWRITEBYTECODE": "1"})
        with open(fifo, encoding="utf-8", errors="surrogateescape") as f:
            files, listed, absent, history = watch(f, tree)
        rc = p.wait()
    print("reads.py: %s: status %d; %d files, %d folders, %d names not there" % (job, rc, len(files), len(listed), len(absent)), flush=True)
    if rc:
        return rc if rc > 0 else 128 - rc
    if history:
        print("reads.py: no record: it reads git's history: %s" % history[0])
        return 0
    r = {"job": job, "make": args, "on": machine(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "commit": os.environ.get("GITHUB_SHA", "?"), "run": os.environ.get("GITHUB_RUN_ID", "?"), "says": says, "files": {f: tree.file(f) for f in sorted(files)},
         "folders": {d: tree.all_names() if d == "*" else tree.names(d) for d in sorted(listed)},
         "absent": sorted(absent)}
    with open(out, "w") as f:
        json.dump(r, f, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
