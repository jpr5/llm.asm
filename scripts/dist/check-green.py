#!/usr/bin/env python3
"""check-green.py COMMIT -- whether a commit is tested as a release has to be: every job has run on it, and is green.  The
release workflow's plan job asks before anything is built.  Which workflows and jobs those are comes out of this checkout's
workflow files (own-run.py), and it is the commit's own checkout.

It stops (status 1, the reasons in words) unless both are true for exactly this commit:
  - every workflow that a push to main starts has run on GitHub, and the newest run of each workflow that ran is a success.
    One that isn't over yet stops it too
  - every job of the workflows that can run "every job" has run.  An ordinary run doesn't show that: it leaves out what reads
    nothing that has changed, and is green all the same (docs/TESTING.md).  What shows it, for each workflow: a green run of
    GitHub's with the name "every job", or a run on machines of our own.  That one has all the jobs of all these workflows, and
    the commit has the status "own-run" for it (success), set by the repository's owner, with own-run.py's line as its
    description.  Without either, it names the jobs that nothing shows

With our own run, GitHub's run of a workflow that no push has to start needn't be over, and may have been cancelled.  One that
failed stops the release all the same, and so does one in which a job has failed by now.
GH_REPO=OWNER/NAME; needs gh with a token that reads Actions and commit statuses, and python3-yaml.  An answer that doesn't come
stops it."""
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("own_run", os.path.join(HERE, "own-run.py"))
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

NOT_CHECKS = {"release.yml", "gpu-amis.yml", "gpu-container.yml"}      # they publish, or need the release
CONTEXT = "own-run"


def name(run):
    return os.path.basename(run["path"].split("@")[0])


def said(run):
    return run["conclusion"] if run["status"] == "completed" else "not over yet (%s)" % run["status"].replace("_", " ")


def flow(job):
    """the workflow of a job of own-run.py's names"""
    return job.split(": ", 1)[0]


def few(jobs):
    return ", ".join(jobs[:3]) + (" and %d more" % (len(jobs) - 3) if len(jobs) > 3 else "")


def own(statuses, owner, line):
    """(whether our own machines ran every job on this commit, what to say of it).  The newest status counts"""
    s = next((s for s in statuses if s["context"] == CONTEXT), None)
    if not s:
        return False, None
    who, what = (s.get("creator") or {}).get("login"), s.get("description")
    why = ("it was set by %s" % who if who != owner else "it says %s: %s" % (s["state"], what) if s["state"] != "success"
           else "it is for %s, and this commit has %s" % (what, line) if what != line else None)
    return not why, "the run on machines of our own doesn't count: " + why if why else "every job ran on machines of our own: " + line


def judge(runs, statuses, owner, always, full, names, red=lambda run: []):
    """runs of this commit, its statuses (the newest first), the repository's owner, the workflows that every push starts, those
    that can run every job, the jobs of these, what gives the names of a run's failed jobs -> (reasons to stop, what else to say)"""
    stop, newest = [], {}
    ours, words = own(statuses, owner, O.line(names))
    say = [words] if words and ours else []
    for r in sorted(runs, key=lambda r: (r["created_at"], r["id"])):
        if name(r) not in NOT_CHECKS and r["event"] != "pull_request_target":
            newest[name(r)] = r
    for w in always:
        if w not in newest:
            stop.append("%s didn't run on this commit. Start it: gh workflow run %s --ref BRANCH, with this commit at the branch's end" % (w, w))
    for w, r in sorted(newest.items()):
        if ours and w in full and w not in always and (r["status"] != "completed" or r["conclusion"] in ("cancelled", "skipped")):
            bad = red(r)
            if bad:
                stop.append("%s: failed on GitHub: %s: %s" % (w, few(bad), r["html_url"]))
            continue
        if r["status"] != "completed" or r["conclusion"] != "success":
            stop.append("%s: %s: %s" % (w, said(r), r["html_url"]))
    # a push has its commit's title for a name, and anybody can write that one
    whole = {name(r) for r in runs if r["display_title"] == O.EVERY and r["event"] in ("schedule", "workflow_dispatch") and r["status"] == "completed" and r["conclusion"] == "success"}
    if not ours:
        left = [n for n in names if not any(w.rsplit(".", 1)[0] == flow(n) for w in whole)]
        if left:
            stop.append("%d of %d jobs aren't shown to have run on this commit%s: %s" % (len(left), len(names), " (%s)" % words if words else "", few(left)))
            say += ["not shown to have run: " + n for n in left]
        else:
            say.append("every job ran on this commit, on GitHub")
    return stop, say


def ask(path):
    r = subprocess.run(["sh", os.path.join(HERE, "../ci/retry.sh"), "gh", "api", path], stdout=subprocess.PIPE, check=True)
    return json.loads(r.stdout)


def pages(path, key):
    out, page = [], 1
    while True:
        a = ask("%s%sper_page=100&page=%d" % (path, "&" if "?" in path else "?", page))
        out += a[key]
        if len(out) >= a["total_count"] or not a[key]:
            return out
        page += 1


def main():
    if len(sys.argv) != 2 or not os.environ.get("GH_REPO"):
        sys.exit(__doc__)
    sha, repo = sys.argv[1], "repos/" + os.environ["GH_REPO"]
    flows = O.workflows()
    runs = pages("%s/actions/runs?head_sha=%s" % (repo, sha), "workflow_runs")
    if [r for r in runs if r["head_sha"] != sha]:
        sys.exit("check-green.py: GitHub gave runs of another commit than %s" % sha)
    stop, say = judge(runs, ask("%s/commits/%s/statuses?per_page=100" % (repo, sha)), os.environ["GH_REPO"].split("/")[0], O.always(flows), O.full(flows), O.names(flows),
                      lambda r: [j["name"] for j in pages("%s/actions/runs/%d/jobs" % (repo, r["id"]), "jobs") if j["conclusion"] not in (None, "success", "skipped", "cancelled", "neutral")])
    for s in say:
        print("note: " + s)
    for s in stop:
        print("STOP: " + s)
    if not stop:
        print("every job has run on %s, and is green" % sha)
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
