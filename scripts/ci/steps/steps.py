#!/usr/bin/env python3
"""steps.py install DIR | stat [HOURS] | give SINCE | take NAME | look KEY | keep KEY DIR SECONDS LINE 0 | red KEY DIR SECONDS LINE STATUS

make runs each line of a recipe through step.c, which asks here whether the line has to run.

  install  puts a `make` into DIR that does that, and what it needs (a C compiler, Linux).  With DIR first on the PATH, every
           make in a checkout goes that way.  STEPS=off make ...: everything runs, nothing is looked up or written down;
           STEPS=why says why a line runs again; STEPS=check runs all of them, and writes down what would have been left out:
           a line that is red behind its "would be left out" is a fault of this program
  give     the records made here since SINCE (seconds since 1970), as a tar on stdout, for other machines; take: puts those of the
           machine NAME into this store.  A record says what a line took of the machine as well, so it holds wherever all of that is there
  stat     what was left out and what ran in the last HOURS (24), and why lines that took long can't be kept

A record says what a line took when it went well: files (by their contents, built ones too), names that weren't there, folders that it
listed, the commit if it asked git; and what came of it: its words, and the files that it made or removed.  A line is left out only if
all that it took is as it was.  Then its words are said again and its files put back: the tree is as if it had run.  A line leaves no
record when that can't be told: it changed a file in place, wrote into the sources, left something outside of the
checkout, made a link or a file that names this checkout by its full path (put back into another one, that would lead here), used a program that asks others (docker, a cloud, a download), or took less than two seconds.

The key is the line itself with its options, its folder, the environment, and the machine (STEPS_ON): the processor and what it can,
its cores, the kernel.  Of the machine's own programs, libraries and settings the record has what the line opened (an emulator, Python, an
assembler; by their contents), what it looked for and found, what it didn't find, and the folders that it listed.  What can't be told runs.
Not looked at: /proc, /sys, /dev, how busy the machine is, how full its disk.
A line with a clock or a random seed inside counts as green with the seed that it had: `STEPS=off` for a search.
A release's own run doesn't come here: GitHub's jobs have make as it is, and there everything runs."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time

E = os.environ.get
ROOT, STORE, BIN = E("STEPS_ROOT", "/nowhere"), E("STEPS_STORE", ""), E("STEPS_BIN", "")
HOME = os.path.expanduser("~")
WORK = os.path.normpath(E("STEPS_WORK") or HOME + "/w")       # where the checkouts of all runs are, each in a folder of its own: WORK/NAME/..
MINE = "/".join(ROOT.split("/")[:len(WORK.split("/")) + 1]) if ROOT.startswith(WORK + "/") else ROOT
PATHS = re.compile(re.escape(os.fsencode(WORK)) + rb"/[^/\0\s\"':,;)]+")
KEEP = 6                                # records of a line, the newest
MOST = 4 << 30                          # bytes on the disk that a line may have made
FREE = 15 << 30                         # bytes that stay free on the disk
SIZE = 20 << 30                         # bytes of the store
MANY = 3000                             # programs that a line may start: with more, following it costs more than it saves
ASK = {"docker", "podman", "gh", "aws", "az", "gcloud", "gsutil", "ssh", "scp", "wget", "curl", "cosign", "crane", "helm", "kubectl"}
ALONE = re.compile(r"(sudo|gdb|strace|ltrace|perf|guard_run.*|few_tokens_test\.py)$")       # can't run under a tracer
SYSTEM = re.compile(r"/(usr|lib|lib32|lib64|bin|sbin|etc|proc|sys|dev(?!/shm/)|opt|var|run|boot|snap)(/|$)|/srv/tie\.git(/|$)|.*/(__pycache__|\.git)(/|$)")
MACHINE = re.compile(r"/(usr|lib|lib32|lib64|bin|sbin|etc|opt|var|run|srv|snap|boot)/(?!.*/__pycache__(/|$)|tie\.git)|.*/\.local/")   # of those, what is in the record
# (which library a name stands for: the library itself is in the record.  The others are written all the time and say nothing to a test)
# Nor who has an account on it, and what is mounted
LOADER = re.compile(r"/etc/(ld\.so\.cache|mtab|passwd|group|nsswitch\.conf)$|/var/(log|cache|tmp|spool)(/|$)|/run/(systemd|user|utmp|udev|lock)(/|$)")
GIVE = 8 << 20                          # bytes of what a line made that go to another machine with its record
# caches that hold a thing under the hash of all that it comes from, or check it by its own: whoever takes something from there has read the
# sources himself (cache/nasm), or knows its sha256 (shared/tls/get.sh)
CACHES = re.compile("|".join([re.escape(HOME) + r"/(\.cache/go-build|go|\.config/go|\.nv|\.tls-cache|\.nasm-cache)(/|$)"] + [re.escape(os.path.normpath(E(v))) + "(/|$)" for v in ("NASM_CACHE", "TLS_CACHE") if E(v)]))


class No(Exception):
    """this line can't be kept, and why"""


def ours(p):
    return not (SYSTEM.match(p) or CACHES.match(p) or p == STORE or p.startswith((STORE + "/", BIN + "/")) or ROOT.startswith(p.rstrip("/") + "/"))


def short(p):
    up = os.path.dirname(ROOT)
    return p[len(ROOT) + 1:] or "." if p == ROOT or p.startswith(ROOT + "/") else "../" + p[len(up) + 1:] if p.startswith(up + "/") else p


def plain(p):
    """a path without . and .. and doubled slashes, those at its beginning too (normpath leaves two there)"""
    p = os.path.normpath(p)
    return p[1:] if p.startswith("//") else p


def whole(s):
    return os.path.normpath(os.path.join(ROOT, s))


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout.decode("utf-8", "surrogateescape")


class Hashes:
    """sha256 of files; what hasn't changed (size, times, inode) isn't read again"""

    def __init__(self):
        self.db = sqlite3.connect(os.path.join(STORE, "hashes.db"), timeout=60, isolation_level=None)
        self.db.execute("create table if not exists h (path text primary key, stat text, sha text)")

    def of(self, p):
        s = os.stat(p)
        k = "%d %d %d %d" % (s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)
        q = p.encode("utf-8", "surrogateescape").decode("latin-1")
        r = self.db.execute("select sha from h where path = ? and stat = ?", (q, k)).fetchone()
        if r:
            return r[0]
        h = hashlib.sha256(b"x " if s.st_mode & 0o100 else b"f ")
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        t = os.stat(p)
        if (t.st_mtime_ns, t.st_size) != (s.st_mtime_ns, s.st_size):
            raise No("%s changes" % short(p))
        if time.time_ns() - s.st_mtime_ns > 2e9:        # (younger: it could change again within the clock's tick)
            self.db.execute("insert or replace into h values (?, ?, ?)", (q, k, h.hexdigest()))
        return h.hexdigest()


class Tree:
    def __init__(self):
        self.files = set(git("ls-files", "-z").split("\0")) - {""}
        self.dirs = {}
        for f in self.files:
            while f:
                d, n = os.path.split(f)
                if n in self.dirs.setdefault(d, set()):
                    break
                self.dirs[d].add(n)
                f = d

    def names(self, p, less=(), more=()):
        """a folder's names: git's for one of the sources, else what is there"""
        s = short(p)
        s = "" if s == "." else s
        n = self.dirs[s] if s in self.dirs else (set(os.listdir(p)) - set(less) | set(more)) - {"__pycache__"}
        return hashlib.sha256("\0".join(sorted(n)).encode("utf-8", "surrogateescape")).hexdigest()


def head(how):
    """what git says of this checkout: its commit, and with "status" also what differs from it"""
    out = git("rev-parse", "HEAD")
    if how == "status":
        out += git("status", "--porcelain", "-uno") + git("diff", "HEAD")
    return hashlib.sha256(out.encode("utf-8", "surrogateescape")).hexdigest()


def leads(b):
    """the first path in these bytes that belongs to one checkout, this one or another, or None"""
    m = PATHS.search(b)
    if m:
        return os.fsdecode(m[0])
    return ROOT if os.fsencode(ROOT) in b else None


def foreign(s, line=""):
    """is this path in another run's folder?  Not if the line itself names that folder"""
    if not s.startswith(WORK + "/") or (s + "/").startswith(MINE + "/"):
        return False
    return "/".join(s.split("/")[:len(WORK.split("/")) + 1]) not in line


def link(p):
    return "link " + os.readlink(p)


# ---- what a line took and made

def to_itself(argv):
    """a curl that asks only a server on this machine, which the test has started"""
    a = (argv or "").split("\1")[1:-1]
    to = [x for x in a if "://" in x]
    return bool(to) and all(re.match(r"https?://(127\.0\.0\.1|localhost|\[::1\])[:/]", x) for x in to) and not any(re.match(r"-(-config|-proxy|-preproxy|-socks|-connect-to|-resolve|[a-zA-Z]*[Kx]$)", x) for x in a)


def follow(events):
    """trace.c's events, in their order -> {path: how the line met it first}, what it wrote, folders it made, what it removed,
    folders it listed, how it asked git, what of the machine it opened, what else"""
    first, wrote, made, gone, lists, asks, machine, opened = {}, set(), set(), set(), set(), None, {}, set()
    rank = {"absent": 0, "there": 1, "names": 2, "file": 3}

    def mine(p):
        """in a folder that the line made itself?"""
        while len(p) > 1:
            p = os.path.dirname(p)
            if p in made:
                return True
        return False
    for who, call, ok, path, real, argv in events:
        ok, (call, _, how) = ok == "1", call.partition(":")
        real = plain(real) if real.startswith("/") else real
        p = plain(path)
        if call.startswith("exec") and ok:
            name = os.path.basename(p)
            if ALONE.match(name):
                raise No("it runs %s" % name)
            if name in ASK and not ours(p) and not (name == "curl" and to_itself(argv)):       # (and not a stand-in for it, which a test has written)
                raise No("it asks others: %s" % name)
            if name == "git" and argv:
                a = argv.split("\1")[1:-1]
                while a and a[0].startswith("-"):
                    del a[:2 if a[0] in ("-C", "-c") else 1]
                if a and a[0] in ("status", "diff", "stash", "add", "commit", "checkout", "reset", "apply"):
                    asks = "status"
                elif a and a[0] not in ("ls-files", "check-ignore", "config", "version") and "--show-toplevel" not in a:
                    asks = asks or "head"
        if not ours(p):
            if MACHINE.match(p) and not LOADER.match(p):
                k = "absent" if not ok else "names" if call.startswith("getdents") else "file" if call.startswith(("open", "exec")) else "there"
                for q in {p, real} if ok and real.startswith("/") and MACHINE.match(real) and not LOADER.match(real) else {p}:
                    if rank[k] >= rank.get(machine.get(q), -1):
                        machine[q] = k
            continue
        if call.startswith("getdents"):
            if p not in made and not mine(p):
                lists.add(p)
        elif call.startswith(("unlink", "rmdir")) or call.startswith("rename") and how != "to":
            if p not in wrote and p not in made and not mine(p):
                if ok and call.startswith("rename"):
                    raise No("it moves %s" % short(p))
                gone.add(p)             # (also when it wasn't there: one that is there now would have gone)
                first.setdefault(p, "gone")
        elif how == "to" or call.startswith("mkdir"):
            if ok:
                (made if call.startswith("mkdir") else wrote).add(p)
                first.setdefault(p, "wrote")
        elif call.startswith(("open", "creat")) and how:
            if ok:
                if p not in first and not mine(p):
                    first[p] = "both" if how == "rw" else "wrote"
                wrote.add(p)
        elif call.startswith(("chmod", "fchmod", "chown", "lchown", "fchown", "utime", "futime", "truncate", "mknod")):
            if ok and p not in wrote and p not in made and not mine(p):
                raise No("it changes %s" % short(p))
        else:
            if not mine(p):
                first.setdefault(p, "read" if ok else "absent")
                if ok and call.startswith(("open", "exec")):
                    opened.add(p)
            if ok and real and real != p and ours(real) and not mine(real) and not real.endswith(" (deleted)"):     # (a file without a name)
                first.setdefault(real, "read")
                opened.add(real)
    return first, wrote, made, gone, lists, asks, machine, opened


def took(events, start):
    """the events -> a record's files, absent, dirs, lists, git, gone, made; or No"""
    first, wrote, made, gone, lists, asks, machine, opened = follow(events)
    tree, hashes, out = Tree(), Hashes(), set()
    for p in sorted(wrote | made):
        if not os.path.lexists(p):
            continue
        s = short(p)
        if s.startswith(("../", "/")):
            raise No("it leaves %s" % s)
        if s in tree.files or s in tree.dirs or s == ".":
            raise No("it writes %s" % s)
        if os.path.isdir(p) and not os.path.islink(p) and p in wrote:       # a folder that was moved here
            for d, ds, fs in os.walk(p):
                out.update(os.path.join(d, x) for x in ds + fs)
        out.add(p)
    above = set()
    for p in out:
        while len(p) > 1 and p not in above:
            above.add(p)
            p = os.path.dirname(p)
    files, absent, dirs, there = {}, set(), set(), set()
    for p, k in first.items():
        s = short(p)
        if k in ("wrote", "gone"):
            continue
        if k == "both":                 # opened to read and write: its own new file, or one that was there?
            b = subprocess.run(["stat", "-c", "%.9W", p], capture_output=True, text=True).stdout.strip()
            if os.path.lexists(p) and not (re.fullmatch(r"[1-9]\d*\.\d+", b) and float(b) >= start):
                raise No("it changes %s" % s)
            absent.add(p)
        elif k == "absent":
            if p in above or p in wrote or p in made:
                continue
            if not os.path.lexists(p):
                absent.add(p)
                continue
            if os.lstat(p).st_ctime >= start and s not in tree.files and not os.path.isdir(p):
                raise No("%s appeared" % s)
            k = "read"                  # (it was there, and the call failed for another reason: a folder opened as a file)
        if k == "read" and p not in opened and (p in out or p in gone and not os.path.lexists(p)):
            there.add(s)                # (looked for, not into, and then removed or made anew)
            continue
        if k == "read" and not os.path.lexists(p):
            raise No("%s has gone" % s)
        if k == "read":
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                files[s] = link(p)
            elif stat.S_ISDIR(st.st_mode):
                if s not in tree.dirs and s != ".":
                    dirs.add(s)
            elif stat.S_ISREG(st.st_mode):
                if p in out:
                    raise No("it reads %s and writes it" % s)
                if st.st_ctime >= start:
                    raise No("%s changed meanwhile" % s)
                files[s] = hashes.of(p)
    seen, new, old = {}, {}, {}             # (by folder: a build has thousands of files and of folders)
    for o in out:
        new.setdefault(os.path.dirname(o), set()).add(os.path.basename(o))
    for g in gone:
        if first.get(g) == "read":
            old.setdefault(os.path.dirname(g), set()).add(os.path.basename(g))
    for d in sorted(lists):
        if not os.path.isdir(d):
            raise No("%s has gone" % short(d))
        seen[short(d)] = tree.names(d, new.get(d, ()), old.get(d, ()))
    for g in gone:
        s = short(g)
        if s.startswith(("../", "/")) or s in tree.files or s in tree.dirs or s == ".":
            raise No("it removes %s" % s)
    result, size = {}, 0
    for p in sorted(out):
        st, s = os.lstat(p), short(p)
        if stat.S_ISLNK(st.st_mode):
            if os.readlink(p).startswith("/") and ours(plain(os.readlink(p))):
                raise No("it makes a link by its full path: %s" % s)
            result[s] = [0, link(p)]
        elif stat.S_ISDIR(st.st_mode):
            result[s] = [0, "dir"]
        elif stat.S_ISREG(st.st_mode):
            size += st.st_blocks * 512
            if size > MOST:
                raise No("it makes more than %d MB" % (MOST >> 20))
            result[s] = [stat.S_IMODE(st.st_mode), keep_blob(p, s)]
    return {"files": files, "absent": sorted(short(a) for a in absent if os.path.dirname(a) not in absent), "dirs": sorted(dirs), "there": sorted(there), "lists": seen,
            "git": [asks, head(asks)] if asks else None, "gone": sorted(short(g) for g in gone), "made": result,
            "machine": {p: [k, form(p, k, hashes)] for p, k in sorted(machine.items())}}


def form(p, how, hashes):
    """what is at a path of the machine's: file: its contents; names: a folder's; there: that it is; - for nothing"""
    try:
        if how == "names":
            return hashlib.sha256("\0".join(sorted(set(os.listdir(p)) - {"__pycache__"})).encode("utf-8", "surrogateescape")).hexdigest()
        s = os.stat(p)
        if how == "file" and stat.S_ISREG(s.st_mode):
            return hashes.of(p)
        return "a folder" if stat.S_ISDIR(s.st_mode) else "there"
    except PermissionError:
        return "closed"
    except OSError:
        return "-"


def blob(sha):
    return os.path.join(STORE, "b", sha[:2], sha)


def copy(p, t, s=""):
    """p's bytes into t, holes as holes -> their sha256.  s: what it is in the checkout, which may name none by its full path"""
    h, zero, last = hashlib.sha256(), bytes(1 << 20), b""
    with open(p, "rb") as f, open(t, "wb") as o:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
            to = leads(last + b) if s and b != zero else None
            if to:
                raise No("%s has the path of a checkout in it: %s" % (s, to))
            last = b[-4096:]
            if b == zero:
                o.seek(len(b), 1)
            else:
                o.write(b)
        o.truncate()
    return h.hexdigest()


def keep_blob(p, s=""):
    if shutil.disk_usage(STORE).free < FREE:
        raise No("the disk is nearly full")
    t = os.path.join(STORE, "tmp", "%d.new" % os.getpid())
    try:
        sha = copy(p, t, s)
        if os.path.exists(blob(sha)):
            os.utime(blob(sha))
        else:
            os.makedirs(os.path.dirname(blob(sha)), exist_ok=True)
            os.replace(t, blob(sha))
    finally:
        if os.path.exists(t):
            os.unlink(t)
    return sha


def sound(sha):
    """what is kept under its sha256"""
    with open(blob(sha), "rb") as f:
        b = f.read()
    if hashlib.sha256(b).hexdigest() != sha:
        os.unlink(blob(sha))
        raise No("what is kept of its words is damaged")
    os.utime(blob(sha))
    return b


def differs(r, hashes, tree):
    """what isn't as the record has it, or None"""
    for s in [*r["files"], *r["lists"]]:
        if foreign(s, r["line"]):
            return "it was green with another run's " + s
    for s in r["absent"]:
        if os.path.lexists(whole(s)):
            return s + " is there"
    for p, (how, was) in r["machine"].items():
        if form(p, how, hashes) != was:
            return p
    for s in r["there"]:
        if not os.path.lexists(whole(s)):
            return s + " isn't there"
    for s in r["dirs"]:
        if not os.path.isdir(whole(s)):
            return s + " isn't there"
    for s, was in sorted(r["files"].items(), key=lambda x: x[0].startswith("build/")):
        p = whole(s)
        try:
            now = link(p) if os.path.islink(p) else hashes.of(p)
        except (OSError, No):
            now = None
        if now != was:
            return s
    for s, was in r["lists"].items():
        if not os.path.isdir(whole(s)) or tree().names(whole(s)) != was:
            return "the names in " + s
    if r["git"] and head(r["git"][0]) != r["git"][1]:
        return "what git says"
    for sha in [x[1] for x in r["made"].values()] + [r["out"], r["err"]]:
        if sha and sha != "dir" and not sha.startswith("link ") and not os.path.exists(blob(sha)):
            return "what it made isn't kept any more"
    return None


def away(p):
    if os.path.isdir(p) and not os.path.islink(p):
        shutil.rmtree(p)
    elif os.path.lexists(p):
        os.unlink(p)


def same(sha, t, s):
    try:
        return copy(blob(sha), t, s) == sha
    except No:
        os.unlink(t)
        raise


def put_back(r):
    for s in r["gone"]:
        away(whole(s))
    for s, (mode, what) in sorted(r["made"].items()):
        p = whole(s)
        if what == "dir":
            if os.path.islink(p) or not os.path.isdir(p):
                away(p)
            os.makedirs(p, exist_ok=True)
            continue
        t = "%s.%d.new" % (p, os.getpid())
        if what.startswith("link "):
            if what[5:].startswith("/") and ours(plain(what[5:])):       # (a record of before December 31, 2026)
                raise No("a link by its full path: %s" % s)
            os.symlink(what[5:], t)
        elif same(what, t, s):
            os.chmod(t, mode)
            os.utime(blob(what))
        else:
            os.unlink(t)
            os.unlink(blob(what))
            raise No("what is kept of %s is damaged" % s)
        if os.path.isdir(p) and not os.path.islink(p):
            away(p)
        os.replace(t, p)


def note(what, secs, line, why=""):
    clean = lambda s, n: " ".join(s.split())[:n]
    with open(os.path.join(STORE, "log.tsv"), "a") as f:
        f.write("\t".join([time.strftime("%Y-%m-%dT%H:%M:%S"), what, "%.1f" % secs, os.path.basename(os.path.dirname(ROOT)), clean(line, 160), clean(why, 200)]) + "\n")


def records(key):
    d = os.path.join(STORE, "k", key)
    out = []
    for n in sorted(os.listdir(d), reverse=True):
        if n.endswith(".json"):
            try:
                with open(os.path.join(d, n)) as f:
                    out.append((os.path.join(d, n), json.load(f)))
            except (OSError, ValueError):
                pass
    return out


def look(key):
    if os.path.exists(os.path.join(STORE, "k", key, "alone")):
        return 4
    hashes, trees, why, line = Hashes(), [], "", ""

    def tree():
        trees[:] = trees or [Tree()]
        return trees[0]
    for path, r in records(key):
        t0, line = time.time(), r["line"]
        d = differs(r, hashes, tree)
        why = why or d or ""
        if d:
            continue
        if E("STEPS") == "check":
            note("would be left out", r["secs"], line)
            return 3
        try:
            said = [(fd, sound(r[n])) for fd, n in ((1, "out"), (2, "err")) if r[n]]
            put_back(r)
        except (No, OSError) as e:
            why = str(e)
            continue
        for fd, b in said:
            while b:
                b = b[os.write(fd, b):]
        print("steps: not run again: green on %s (%s, %.0f s) with the same input" % (r["commit"][:9], r["where"], r["secs"]), file=sys.stderr)
        note("left out", r["secs"] - (time.time() - t0), line)
        return 0
    if E("STEPS") == "why" and line:
        print("steps: it runs: %s" % why, file=sys.stderr)
    note("other input", 0, line, why)
    return 3


def events(d):
    sys.path.insert(0, BIN)
    import reads
    return reads.events(os.path.join(d, "events"))


def alone(key, secs, line, why):
    """from now on this line runs as it is"""
    os.makedirs(os.path.join(STORE, "k", key), exist_ok=True)
    with open(os.path.join(STORE, "k", key, "alone"), "w") as f:
        f.write(line)
    note("alone", secs, line, why)
    return 4


def keep(key, d, secs, line):
    try:
        if sum(e[1].startswith("exec") and e[2] == "1" for e in events(d)) > MANY:
            return alone(key, secs, line, "more than %d programs" % MANY)
        r = took(events(d), os.stat(os.path.join(d, "start")).st_ctime)
        for n in "out", "err":
            p = os.path.join(d, n)
            r[n] = keep_blob(p) if os.path.exists(p) and os.path.getsize(p) else ""
    except (No, OSError, ValueError, subprocess.CalledProcessError) as e:
        return note("not kept", secs, line, str(e))
    r.update(line=line, secs=secs, commit=git("rev-parse", "HEAD").strip(), where=os.path.basename(os.path.dirname(ROOT)))
    k = os.path.join(STORE, "k", key)
    os.makedirs(k, exist_ok=True)
    t = os.path.join(k, ".%d" % os.getpid())
    with open(t, "w") as f:
        json.dump(r, f)
    os.replace(t, os.path.join(k, "%d.json" % time.time_ns()))
    for path, _ in records(key)[KEEP:]:
        os.unlink(path)
    note("kept", secs, line)
    tidy()


def give(since):
    """the records that were made here since then, with what their lines said and made, unless that is large"""
    import tarfile
    t = tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz", compresslevel=1)
    root, given = os.path.join(STORE, "k"), set()
    for key in os.listdir(root):
        for n in os.listdir(os.path.join(root, key)):
            p = os.path.join(root, key, n)
            try:
                if n == "alone" and os.stat(p).st_mtime >= since:
                    t.add(p, "k/%s/%s" % (key, n))
                if not re.fullmatch(r"\d+\.json", n) or os.stat(p).st_mtime < since:
                    continue
                with open(p) as f:
                    r = json.load(f)
                if r.get("from"):
                    continue
                blobs = {x[1] for x in r["made"].values() if re.fullmatch("[0-9a-f]{64}", x[1])} | ({r["out"], r["err"]} - {""})
                if sum(os.stat(blob(b)).st_blocks * 512 for b in blobs) > GIVE:
                    continue
                for b in blobs - given:
                    t.add(blob(b), "b/%s/%s" % (b[:2], b))
                given |= blobs
                t.add(p, "k/%s/%s" % (key, n))
            except (OSError, ValueError):
                continue
    t.close()


def take(name):
    """another machine's records from stdin: only names of the store's own form, and each thing by its sha256"""
    import tarfile
    n = 0
    os.makedirs(os.path.join(STORE, "tmp"), exist_ok=True)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as t:
        for m in t:
            b = re.fullmatch(r"b/([0-9a-f]{2})/([0-9a-f]{64})", m.name)
            k = re.fullmatch(r"k/([0-9a-f]{32})/(\d+\.json|alone)", m.name)
            if not m.isreg() or not (b or k) or m.size > GIVE * 4:
                continue
            to, data = os.path.join(STORE, m.name), t.extractfile(m).read()
            if os.path.exists(to) or shutil.disk_usage(STORE).free < FREE:
                continue
            if b and hashlib.sha256(data).hexdigest() != b[2]:
                continue
            if k and k[2] != "alone":
                r = json.loads(data)
                r["from"] = name
                r["where"] = "%s on %s" % (r["where"], name)
                data, n = json.dumps(r).encode(), n + 1
            os.makedirs(os.path.dirname(to), exist_ok=True)
            with open(os.path.join(STORE, "tmp", "%d.take" % os.getpid()), "wb") as f:
                f.write(data)
            os.replace(f.name, to)
    print("%d records from %s" % (n, name))


def red(key, d, secs, line, status):
    """a line that failed: because it was followed?"""
    try:
        for who, call, ok, path, real, argv in events(d):
            if call.startswith("exec") and ok == "1" and ALONE.match(os.path.basename(path)):
                return alone(key, secs, line, os.path.basename(path))
    except (OSError, ValueError):
        pass
    note("red", secs, line, "status " + status)
    return 0


def tidy():
    """the oldest things go when the store is full"""
    with open(os.path.join(STORE, "tidy.lock"), "w") as l:
        try:
            fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        all_ = []
        for d, _, fs in os.walk(os.path.join(STORE, "b")):
            for f in fs:
                s = os.stat(os.path.join(d, f))
                all_.append((s.st_mtime, s.st_blocks * 512, os.path.join(d, f)))
        size = sum(x[1] for x in all_)
        for _, n, p in sorted(all_):
            if size <= SIZE and shutil.disk_usage(STORE).free >= FREE:
                break
            os.unlink(p)
            size -= n


def stats(hours):
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - hours * 3600))
    n, why = {}, {}
    with open(os.path.join(STORE, "log.tsv")) as f:
        for l in f:
            when, what, secs, where, line, reason = (l.rstrip("\n") + "\t" * 5).split("\t")[:6]
            if when >= since:
                x = n.setdefault(what, [0, 0.0])
                x[0] += 1
                x[1] += float(secs)
                if what == "not kept":
                    y = why.setdefault(re.sub(r"[\w./-]*/[\w./-]+", "FILE", reason), [0, 0.0, line])
                    y[0] += 1
                    y[1] += float(secs)
    for what, (a, b) in sorted(n.items()):
        print("%-12s %6d lines %8.1f min" % (what, a, b / 60))
    for reason, (a, b, line) in sorted(why.items(), key=lambda x: -x[1][1])[:20]:
        print("  not kept, %d, %.1f min: %s   such as: %s" % (a, b / 60, reason, line[:90]))


MAKE = r"""#!/bin/sh
# make, with each line of a recipe through step.c (scripts/ci/steps).  STEPS=off: plain
if [ "$STEPS" = off ] || [ -n "$NEEDED_STEP$STEPS_ROOT" ]; then exec /usr/bin/make "$@"; fi
r=$(git rev-parse --show-toplevel 2> /dev/null) && [ -f "$r/scripts/ci/needed/reads.py" ] || exec /usr/bin/make "$@"
STEPS_ROOT=$(realpath "$r") STEPS_BIN=@BIN@ STEPS_STORE=${STEPS_STORE:-@STORE@}
STEPS_ON=$({ echo "2 $STEPS_CPU"; uname -mr; nproc; grep -m1 "model name\|CPU part" /proc/cpuinfo; grep -m1 "^flags\|^Features" /proc/cpuinfo; cat /usr/local/go/VERSION; } 2> /dev/null | sha256sum | cut -c1-16)
export STEPS_ROOT STEPS_BIN STEPS_STORE STEPS_ON
mkdir -p "$STEPS_STORE/k" "$STEPS_STORE/b" "$STEPS_STORE/tmp"
exec /usr/bin/make SHELL=@BIN@/step "$@"
"""


def install(to):
    here = os.path.dirname(os.path.realpath(__file__))
    to = os.path.realpath(to)
    os.makedirs(to, exist_ok=True)

    def place(name, do, mode=0o755):
        t = os.path.join(to, name + ".new")
        do(t)
        os.chmod(t, mode)
        os.replace(t, os.path.join(to, name))
    for src, name in ("step.c", "step"), ("../needed/trace.c", "trace"):
        place(name, lambda t: subprocess.run([E("CC") or "cc", "-O2", "-Wall", "-o", t, os.path.join(here, src)], check=True))
    for src in "steps.py", "../needed/reads.py":
        place(os.path.basename(src), lambda t: shutil.copyfile(os.path.join(here, src), t))
    text = MAKE.replace("@BIN@", to).replace("@STORE@", E("STEPS_STORE") or os.path.join(HOME, ".steps"))

    def shim(t):
        with open(t, "w") as f:
            f.write(text)
    place("make", shim)
    print("steps.py: put %s first on the PATH" % to)


def main():
    global STORE
    what, a = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    sys.dont_write_bytecode = True
    if what == "install" and len(a) == 1:
        return install(a[0])
    if what == "stat":
        STORE = STORE or os.path.join(HOME, ".steps")
        return stats(float(a[0]) if a else 24)
    if what in ("give", "take") and len(a) == 1:
        STORE = STORE or os.path.join(HOME, ".steps")
        return give(float(a[0])) if what == "give" else take(a[0])
    if what == "look":
        return look(a[0])
    if what in ("keep", "red"):
        try:
            return keep(a[0], a[1], float(a[2]), a[3]) if what == "keep" else red(a[0], a[1], float(a[2]), a[3], a[4])
        finally:
            shutil.rmtree(a[1], ignore_errors=True)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
