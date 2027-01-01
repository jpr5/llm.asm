#!/usr/bin/env python3
"""reads.py OUT.json JOB TARGET.. [NAME=VALUE ..] [env:NAME=VALUE ..] [-- TARGET.. ..] -- make those targets (env: a variable of the
environment, not of make's command line, which would go ahead of upstream's own Makefiles; a value may name another as
$NAME), and record what that took of ours:
the files that were read (with their contents' hashes), the folders that were listed, the names that were looked for and
weren't there, and what make itself says it would run.  needed.py skips a job later while all of that is as it was.
Written only if make ends well.  Linux, with a C compiler (trace.c follows the processes); the status is make's.  When the
following fails, whatever the reason, the job runs without it and leaves no record: it never waits for one.

Behind a -- comes a second make, which isn't followed: a process can have one tracer only, so scripts/guard_run.c hangs under
this one.  The first make then is the same job in short without the guard: it has to read every file that the second one reads.

What counts is what the kernel was asked by any process of the job.  Left out: what git doesn't know (build/, caches),
and .git.  The Makefiles count by the commands that make would run (make_says), a workflow by the job's own entry in it (entry),
and what decides all this (RULES) is in every record as one: with another of it every job runs.  What can't be compared runs.

reads.py says TARGET..: the hash of what make says of a job (make_says), for the action, which asks before the job's packages are
there: a file that they bring (the firmware of a virtual machine) can be another word in a command, and `needed.py check` looks then
too.  NEEDED_SAYS hands it on to the record.

reads.py entry: the hash of this job's entry, for the action (GITHUB_WORKFLOW_REF, GITHUB_JOB, INPUTS), nothing if it can't be told."""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MINE = "scripts/ci/needed/py/"
READS = {"open", "openat", "openat2", "execve", "execveat"}
RULES = re.compile(r"scripts/ci/needed/.*|\.github/actions/.*")
MAKES = re.compile(r"Makefile|mk/[^/]*\.mk")          # what make reads of these counts by what it says (make_says); what a program reads, as any file
TRACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.c")
MOST = 1 << 30          # bytes of a trace: more is not looked at


def machine():
    """the kind of machine: another one's green says nothing about this one"""
    return "%s-%s" % (os.uname().machine, os.environ.get("NEEDED_ON") or os.environ.get("ImageOS", "?"))


def machines():
    """those whose green counts here: this kind, and what NEEDED_ALSO names (our own machines believe GitHub's, not the other way)"""
    return [machine()] + ["%s-%s" % (os.uname().machine, k) for k in os.environ.get("NEEDED_ALSO", "").split()]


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

    def rules(self):
        return hashlib.sha256("\n".join("%s %s" % (f, self.file(f)) for f in sorted(self.files) if RULES.fullmatch(f)).encode("utf-8", "surrogateescape")).hexdigest()[:32]

    def all_names(self):
        return hashlib.sha256("\n".join(sorted(self.files)).encode("utf-8", "surrogateescape")).hexdigest()[:32]

    def names(self, d):
        return hashlib.sha256("\n".join(sorted(self.dirs.get(d, ()))).encode("utf-8", "surrogateescape")).hexdigest()[:32]


def split(args):
    """-> (make's arguments, the variables of the environment)"""
    return [a for a in args if not a.startswith("env:")], dict(a[4:].split("=", 1) for a in args if a.startswith("env:"))


# all that make finds on the PATH while it only says something: a job is looked at before its packages and Go are there and
# recorded with them, and the kind of machine is in the record anyway
TOOLS = "make sh bash env uname cat grep sed awk tr cut head tail sort uniq wc ls dirname basename expr printf echo test find readlink realpath python3 git".split()
OPEN = re.compile(rb"\$[({](wildcard|shell|file|eval)\b")
KEYS = re.compile(r"(\s*)(?:- )?(name|runs-on|timeout-minutes|job|make|packages|go|root|kernels|before|tls|model|record):")


def entry(text, job, inputs):
    """what a workflow says of a job, without its comments, its name and the other rows of its matrix: a row's own values are
    in what the action gets (inputs) and in the kind of machine.  With a use of the matrix anywhere else, all rows count.
    None if there is no such job"""
    lines = [l.rstrip() for l in text.split("\n") if l.strip() and not l.lstrip().startswith("#")]

    def block(top, name, ls):
        """the lines of `name:` at this depth, and the others"""
        mine, rest, on = [], [], False
        for l in ls:
            if len(l) - len(l.lstrip()) <= len(top):
                on = l.startswith(top + name + ":")
            (mine if on else rest).append(l)
        return mine, rest
    body = block("  ", job, block("", "jobs", lines)[0])[0]
    if len(body) < 2:
        return None
    _, body = block("    ", "name", body)
    rows, body = block("    ", "strategy", body)
    deep, else_ = None, []
    for l in body:
        d = len(l) - len(l.lstrip())
        if deep is not None and d > deep:
            continue
        m = KEYS.match(l)
        deep = len(m[1]) if m else None
        if not m:
            else_.append(l)
    if any("matrix" in l for l in else_):
        body += rows
    said = block("", "env", lines)[0] + block("", "defaults", lines)[0] + body
    return hashlib.sha256("\n".join(said + [inputs]).encode("utf-8", "surrogateescape")).hexdigest()[:32]


def this_entry():
    m = re.search(r"\.github/workflows/[\w.-]+\.ya?ml(?=@)", os.environ.get("GITHUB_WORKFLOW_REF", ""))
    try:
        with open(os.path.join(ROOT, m[0]), encoding="utf-8", errors="surrogateescape") as f:
            return entry(f.read(), os.environ["GITHUB_JOB"], os.environ["INPUTS"]) or ""
    except (TypeError, OSError, KeyError):
        return ""


def make_says(args, root=ROOT):
    """what make would run for these targets if nothing were built, and what it hands on to the programs' environment:
    two Makefiles that say the same are the same to the job.  A line that asks for files or a program's words can say
    something else once things are built, so all of those are in it as they stand.  None if make can't tell"""
    if "--" in args:
        i = args.index("--")
        both = make_says(args[:i], root), make_says(args[i + 1:], root)
        return None if None in both else "".join(both)
    args, more = split(args)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("MAKE", "MFLAGS", "NASM_CACHE"))}, **more}
    with tempfile.TemporaryDirectory() as d:
        for t in TOOLS:
            if shutil.which(t):
                os.symlink(shutil.which(t), os.path.join(d, t))
        r = subprocess.run(["make", "-C", root, "--no-print-directory", "-Bnk"] + args, capture_output=True, env={**env, "PATH": d})
    if r.returncode:
        return None
    text = b""
    for path in [os.path.join(root, "Makefile")] + sorted(glob.glob(os.path.join(root, "mk", "*.mk"))):
        with open(path, "rb") as f:
            text += f.read() + b"\n"
    exports = b"\n".join(l for l in text.split(b"\n") if re.match(rb"\s*(un)?export\b|\.SHELLFLAGS|SHELL\b|\.ONESHELL", l))
    later = b"\n".join(l for l in re.sub(rb"\\\n", b" ", text).split(b"\n") if OPEN.search(l) and not l.startswith(b"#"))
    return hashlib.sha256(r.stdout.replace(os.fsencode(root), b"ROOT") + b"\0" + exports + b"\0" + later).hexdigest()[:32]


def of_history(argv):
    """does this git command read more than the checkout: earlier commits, or files out of a commit?"""
    a = argv[1:]
    while a and a[0].startswith("-"):
        del a[:2 if a[0] in ("-C", "-c") else 1]
    # (Go asks for the commit's number, time and version, which go into a program and nowhere else)
    return bool(a) and a[0] not in ("rev-parse", "ls-files", "status", "check-ignore", "config", "version", "update-index", "symbolic-ref") and not (a[0] in ("show", "log") and "-s" in a) and a != ["log", "-1", "--format=%H:%ct"] and a[:4] != ["describe", "--tags", "--match", "v[0-9]*"]


def events(path):
    """trace.c's file -> its events; an error if it isn't whole"""
    if os.path.getsize(path) > MOST:
        raise ValueError("the trace has %d bytes" % os.path.getsize(path))
    with open(path, "rb") as f:
        b = f.read().decode("utf-8", "surrogateescape").split("\0")
    if len(b) % 6 != 1 or b[-6:-1] != ["end", "1", "", "", ""]:
        raise ValueError("the trace has no end")
    return zip(*[iter(b[:-7])] * 6)


def watch(trace, tree):
    """the events -> (files, folders listed, names not there) of the repository, and the first git command that read its history"""
    history = []
    files, listed, absent = set(), set(), set()
    root = tree.root + "/"

    def seen(path, ok, real, who):
        path = os.path.normpath(path)
        if path == tree.root:
            return
        if not path.startswith(root):
            if not ok or not real.startswith(root):             # a link from elsewhere (/w -> the checkout)
                return
            path = real
        f = path[len(root):]
        if f == ".git" or f.startswith((".git/", MINE)) or RULES.fullmatch(f) or who == "make" and MAKES.fullmatch(f):
            if f == ".git/index":
                listed.add("*")
            return
        if ok:                                  # a link on the way: what it leads to counts beside it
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
    for who, call, ok, path, real, argv in trace:
        ok, call = ok == "1", call.split(":")[0]
        if call.startswith("exec") and ok and path.endswith("/git") and of_history(argv.split("\1")[:-1]):
            history.append(argv.replace("\1", " ")[:100])
        # what the job's make looks for is in what it says (make -n); but not of a make that a script starts in another folder
        if who == "make" and (call not in READS or not ok):
            continue
        if call.startswith("getdents"):
            if real == tree.root or real.startswith(root):
                listed.add(real[len(root):])
                listed.discard(MINE.rstrip("/"))
            continue
        # the go command opens every file of a package to see what it imports; a test's text goes into a program only when a
        # compiler or vet, programs of their own, read it too
        if who == "go" and ok and path.endswith("_test.go"):
            continue
        seen(path, ok, real, who)
    ignored = set()
    if absent:              # (made while the job ran, or git ignores it: not a file that a commit could bring)
        r = subprocess.run(["git", "-c", "safe.directory=" + tree.root, "-C", tree.root, "check-ignore", "-z", "--stdin", "--no-index"], input="\0".join(sorted(absent)).encode("utf-8", "surrogateescape"), capture_output=True)
        ignored = set(r.stdout.decode("utf-8", "surrogateescape").split("\0"))
    absent = {a for a in absent - ignored if not os.path.lexists(os.path.join(tree.root, a))}
    return files, listed, {a for a in absent if os.path.dirname(a) not in absent}, history[:1]


def main():
    if sys.argv[1:] == ["entry"]:
        print(this_entry())
        return 0
    if sys.argv[1:2] == ["says"]:
        print(make_says(sys.argv[2:]) or "")
        return 0
    out, job, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    # what is built already would be taken as it is, and its sources never read: no record then (NVIDIA's files, fetched and
    # checked, may be there: what names them, gpu/firmware*.pins, is read by those who check)
    def command(args):
        run, more = split(args)
        return ["make"] + [os.path.expandvars(a) for a in run], {k: os.path.expandvars(v) for k, v in more.items()}
    first, then = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    run, more = command(first)

    def second():
        """the make behind the --, if there is one"""
        r, m = command(then)
        return subprocess.run(r, cwd=ROOT, env={**os.environ, **m}).returncode if then else 0
    built = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(ROOT, "build")) for f in fs]
    if [f for f in built if not f.startswith(os.path.join(ROOT, "build/gpu/firmware"))]:
        print("reads.py: something is built here already (%s): it runs, without a record" % built[0], flush=True)
        return second() if then else subprocess.run(run, cwd=ROOT, env={**os.environ, **more}).returncode
    env = {**os.environ, **more, "PYTHONDONTWRITEBYTECODE": "1", "STEPS": "off",         # (a process has one tracer: scripts/ci/steps has one too)
           "PYTHONPATH": os.pathsep.join([os.path.join(ROOT, "scripts/ci/needed/py")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}

    def without(why):
        print("reads.py: %s: it runs, without a record" % why, flush=True)
        return second() if then else subprocess.run(run, cwd=ROOT, env={**os.environ, **more}).returncode
    with tempfile.TemporaryDirectory() as d:
        tracer, trace = os.path.join(d, "trace"), os.path.join(d, "events")
        try:
            tree = Tree()
            says = os.environ["NEEDED_SAYS"] if "NEEDED_SAYS" in os.environ else make_says(args)
            if not says:
                raise ValueError("make -n fails")
            subprocess.run([os.environ.get("CC") or "cc", "-O2", "-o", tracer, TRACE], check=True)
            subprocess.run([tracer, trace, ROOT, "true"], check=True, timeout=60)
            next(events(trace))
        except Exception as e:
            return without("no process can be followed here (%s)" % e)
        rc = subprocess.run([tracer, trace, ROOT] + run, cwd=ROOT, env=env).returncode
        if rc == 125 or rc < 0:
            return without("the program that follows the processes ended (%d)" % rc)
        if not rc:
            start = time.monotonic()
            try:
                files, listed, absent, history = watch(events(trace), tree)
            except Exception as e:
                print("reads.py: no record: what it read can't be told: %s: %s" % (type(e).__name__, e))
                return second()
    if rc:
        return rc
    print("reads.py: %s: %d files, %d folders, %d names not there, told in %.1f s" % (job, len(files), len(listed), len(absent), time.monotonic() - start), flush=True)
    if history:
        print("reads.py: no record: it reads git's history: %s" % history[0])
        return second()
    rc = second()
    if rc:
        return rc
    r = {"job": job, "make": args, "on": machine(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "commit": os.environ.get("GITHUB_SHA", "?"), "run": os.environ.get("GITHUB_RUN_ID", "?"), "says": says, "rules": tree.rules(), "entry": os.environ.get("NEEDED_ENTRY", ""), "files": {f: tree.file(f) for f in sorted(files)},
         "folders": {d: tree.all_names() if d == "*" else tree.names(d) for d in sorted(listed)},
         "absent": sorted(absent)}
    with open(out, "w") as f:
        json.dump(r, f, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
