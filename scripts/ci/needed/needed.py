#!/usr/bin/env python3
"""needed.py -- which jobs can come out differently on this checkout than they did when they were last green.

  needed.py check RECORDS JOB TARGET.. [NAME=VALUE ..]    this one job: status 0 if it has to run, 3 if not
  needed.py plan RECORDS [-v]                             every job there is a record of, and why it would run
  needed.py fetch OUT NAME [N]                            the records of the newest N runs (default 8), any branch, from GitHub
  needed.py merge OUT IN..                                those, and what the jobs of this run left (files and folders)

OUT is a folder: records.json, and memo/ with what runs on the emulator came to (scripts/gpu/xemu/memo.py).

A record (reads.py) is what a job read when it was green.  A job is left out only if there is one whose files, folders,
missing names and make commands are all as they are here: then every byte of ours that went into it is the same.  Without a
record, with one that can't be read, with NEEDED_ALL=1 (a release, the nightly run): it runs.  What isn't ours (the runner's
packages) isn't in it: the nightly run is for that."""
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reads  # noqa: E402

KEEP = 6                # records of a job, the newest
DAYS = 14               # a memo that no run has used for so long goes
MEMO = re.compile(r"[0-9a-f]{64}")


def load(path):
    try:
        with open(path) as f:
            r = json.load(f)
        return r if isinstance(r, list) else [r]
    except (OSError, ValueError):
        return []


def other(r, tree, says):
    """what is not as it was when this record was made; None if nothing"""
    for f, h in r["files"].items():
        if tree.file(f) != h:
            return f
    for d, h in r["folders"].items():
        if (tree.all_names() if d == "*" else tree.names(d)) != h:
            return "the names in %s/" % d
    for a in r["absent"]:
        if a in tree.files or a in tree.dirs:
            return a + " (new)"
    if says(r["make"]) != r["says"]:
        return "what make runs for it"
    return None


def why(records, job, args, tree, says):
    """(None, the record) if the job can be left out, else (the reason, None)"""
    mine = [r for r in records if r.get("job") == job and r.get("make") == args and r.get("on") == reads.machine()]
    if not mine:
        return "no record", None
    reason = None
    for r in sorted(mine, key=lambda r: r.get("when", ""), reverse=True):
        d = other(r, tree, says)
        if d is None:
            return None, r
        reason = reason or d
    return reason, None


def tidy(records):
    """each different record once, the newest KEEP of a job"""
    out, seen = {}, set()
    for r in sorted(records, key=lambda r: r.get("when", ""), reverse=True):
        k = json.dumps([r[x] for x in ("job", "make", "on", "says", "files", "folders", "absent")], sort_keys=True)
        of = out.setdefault((r["job"], r["on"], tuple(r["make"])), [])
        if k not in seen and len(of) < KEEP:
            seen.add(k)
            of.append(r)
    return [r for of in out.values() for r in of]


class Out:
    """the folder that fetch and merge make"""

    def __init__(self, path):
        self.path, self.records, self.memo, self.when = path, [], {}, {}
        self.today = int(time.time() // 86400)

    def add(self, name, b):
        """a file of an artifact, by its name there"""
        d, f = os.path.split(name)
        d = os.path.basename(d)
        if d == "memo" and f == "when":
            for k, day in json.loads(b).items():
                if MEMO.fullmatch(k) and isinstance(day, int):
                    self.when[k] = max(self.when.get(k, 0), min(day, self.today))
        elif d == "memo" and MEMO.fullmatch(f):
            self.memo[f] = b
        elif f.endswith(".json"):
            r = json.loads(b)
            self.records += r if isinstance(r, list) else [r]

    def write(self):
        os.makedirs(os.path.join(self.path, "memo"), exist_ok=True)
        with open(os.path.join(self.path, "records.json"), "w") as f:
            json.dump(tidy(self.records), f)
        # (what a job of this run used or made has no day yet: today)
        when = {k: self.when.get(k, self.today) for k in self.memo}
        when = {k: d for k, d in when.items() if d > self.today - DAYS}
        for k in when:
            with open(os.path.join(self.path, "memo", k), "wb") as f:
                f.write(self.memo[k])
        with open(os.path.join(self.path, "memo", "when"), "w") as f:
            json.dump(when, f)
        print("needed.py: %d records of %d jobs, %d memos of the emulator" % (len(self.records), len({r["job"] for r in self.records}), len(when)))


def fetch(out, name, n):
    out = Out(out)
    out.write()                 # (whatever happens below, there is a folder without records: everything runs)
    repo = os.environ["GITHUB_REPOSITORY"]

    def api(path, raw=False):
        b = subprocess.run(["gh", "api", path], capture_output=True, check=True).stdout
        return b if raw else json.loads(b)
    repo_id = api("repos/" + repo)["id"]
    for a in api("repos/%s/actions/artifacts?name=%s&per_page=%d" % (repo, name, n))["artifacts"]:
        # (a fork's run may write what it likes into its own: only this repository's branches count)
        if a["expired"] or a["workflow_run"]["head_repository_id"] != repo_id:
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(api("repos/%s/actions/artifacts/%d/zip" % (repo, a["id"]), True)))
            for f in z.namelist():
                out.add(f, z.read(f))
        except (subprocess.CalledProcessError, zipfile.BadZipFile, ValueError) as e:
            print("needed.py: an artifact can't be read: %s" % e)
    out.write()


def merge(out, parts):
    """what the jobs of this run used of the memo counts as used today"""
    out, used = Out(out), set()
    for p in parts:
        for f in sorted(os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else [p]:
            with open(f, "rb") as g:
                b = g.read()
            try:
                out.add(os.path.relpath(f, os.path.dirname(p) or "."), b)
            except (ValueError, AttributeError, UnicodeDecodeError) as e:
                print("needed.py: %s can't be read: %s" % (f, e))
            if not os.path.exists(os.path.join(os.path.dirname(f), "when")):
                used.add(os.path.basename(f))
    for k in used:
        out.when.pop(k, None)
    out.write()


def main():
    what, args = sys.argv[1], sys.argv[2:]
    if what == "fetch":
        return fetch(args[0], args[1], int(args[2]) if len(args) > 2 else 8)
    if what == "merge":
        return merge(args[0], args[1:])
    records, tree, memo = load(args[0]), reads.Tree(), {}

    def says(a):
        if tuple(a) not in memo:
            memo[tuple(a)] = reads.make_says(a)
        return memo[tuple(a)]
    if what == "check":
        if os.environ.get("NEEDED_SAYS"):       # for reads.py: later, with the job's packages there, make can say something else
            with open(os.environ["NEEDED_SAYS"], "w") as f:
                f.write(says(args[2:]))
        if os.environ.get("NEEDED_ALL"):
            print("needed.py: %s runs: everything does" % args[1])
            return 0
        reason, r = why(records, args[1], args[2:], tree, says)
        if reason:
            print("needed.py: %s runs: %s" % (args[1], reason if reason == "no record" else "changed since it was last green: " + reason))
            return 0
        print("needed.py: %s was green on %s (%s), and nothing that it reads has changed since: not run again" % (args[1], r.get("commit", "?")[:8], r.get("run", "?")))
        return 3
    if what == "plan":
        run = 0
        jobs = sorted({(r["job"], tuple(r["make"])) for r in records})
        for job, a in jobs:
            reason, _ = why(records, job, list(a), tree, says)
            run += bool(reason)
            if reason or "-v" in args:
                print("%-5s %s%s" % ("run" if reason else "-", job, ": " + reason if reason else ""))
        print("%d of %d jobs" % (run, len(jobs)))
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
