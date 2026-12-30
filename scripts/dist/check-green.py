#!/usr/bin/env python3
"""check-green.py COMMIT -- whether a commit is tested as a release has to be.  The release workflow's plan job asks before
anything is built.

It stops (status 1, the reasons in words) unless GitHub's checks are green on exactly this commit: every workflow of ALWAYS ran
on it, and the newest run of each workflow that ran on it was a success.  A run that isn't over yet stops it too.

It only says so, and doesn't stop, where
  - a workflow of SOMETIMES didn't run on this commit, because the commit changed nothing that it looks at or because it isn't
    started by a push: with its newest run on the default branch
  - no run of all jobs is known for this commit (docs/TESTING.md: a job is left out while nothing that it reads has changed).
    A fix that can't wait goes out without one.  What counts as one: each workflow of FULL ran under the name "every job", or
    the commit has a status "full-run", which whoever ran it on machines of our own can set (state success, the number of jobs as its description)
GH_REPO=OWNER/NAME; needs gh with a token that reads Actions and commit statuses.  An answer that doesn't come stops it."""
import json
import os
import subprocess
import sys

# started by every push to main, without a list of paths (release_test.py holds this against the workflow files)
ALWAYS = ["ci.yml", "baremetal.yml", "models.yml", "worker.yml", "exact-contract.yml", "holes.yml"]
SOMETIMES = ["gpu.yml", "suites.yml"]
FULL = ["ci.yml", "suites.yml", "gpu.yml", "baremetal.yml", "models.yml", "worker.yml", "exact-contract.yml"]
EVERY = "every job"                 # run-name of those workflows when nothing is left out
NOT_CHECKS = {"release.yml", "gpu-amis.yml", "gpu-container.yml"}      # they publish, or need the release


def name(run):
    return os.path.basename(run["path"].split("@")[0])


def said(run):
    return run["conclusion"] if run["status"] == "completed" else "not over yet (%s)" % run["status"].replace("_", " ")


def judge(runs, statuses, before):
    """runs of this commit, its statuses, {workflow: its newest run on the default branch} -> (reasons to stop, what else to say)"""
    stop, say, newest = [], [], {}
    for r in sorted(runs, key=lambda r: (r["created_at"], r["id"])):
        if name(r) not in NOT_CHECKS and r["event"] != "pull_request_target":
            newest[name(r)] = r
    for w in ALWAYS:
        if w not in newest:
            stop.append("%s didn't run on this commit. Start it: gh workflow run %s --ref BRANCH, with this commit at the branch's end" % (w, w))
    for w, r in sorted(newest.items()):
        if r["status"] != "completed" or r["conclusion"] != "success":
            stop.append("%s: %s: %s" % (w, said(r), r["html_url"]))
    for w in SOMETIMES:
        if w not in newest:
            b = before.get(w)
            say.append("%s didn't run on this commit%s" % (w, ". Its newest run on the main branch was of %s: %s: %s" % (b["head_sha"][:8], said(b), b["html_url"]) if b else ", nor is there an earlier run"))
    whole = {name(r) for r in runs if r["display_title"] == EVERY and r["status"] == "completed" and r["conclusion"] == "success"}
    ours = [s for s in statuses if s["context"] == "full-run"]          # (the newest first, as GitHub gives them)
    if ours and ours[0]["state"] == "success":
        say.append("all jobs ran on this commit, on machines of our own: %s" % (ours[0].get("description") or ours[0].get("target_url") or "no details"))
    elif whole >= set(FULL):
        say.append("all jobs ran on this commit")
    else:
        more = "" if not ours else ", and the one on machines of our own says %s" % ours[0]["state"]
        say.append("no run of all jobs is known for this commit%s: only what its changes can reach was tested on it (missing: %s)" % (more, ", ".join(w for w in FULL if w not in whole)))
    return stop, say


def ask(path):
    r = subprocess.run(["sh", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ci/retry.sh"), "gh", "api", path], stdout=subprocess.PIPE, check=True)
    return json.loads(r.stdout)


def main():
    if len(sys.argv) != 2 or not os.environ.get("GH_REPO"):
        sys.exit(__doc__)
    sha, repo = sys.argv[1], "repos/" + os.environ["GH_REPO"]
    runs, page = [], 1
    while True:
        a = ask("%s/actions/runs?head_sha=%s&per_page=100&page=%d" % (repo, sha, page))
        runs += a["workflow_runs"]
        if len(runs) >= a["total_count"] or not a["workflow_runs"]:
            break
        page += 1
    if [r for r in runs if r["head_sha"] != sha]:
        sys.exit("check-green.py: GitHub gave runs of another commit than %s" % sha)
    before, main_ = {}, ask(repo)["default_branch"]
    for w in SOMETIMES:
        if w not in {name(r) for r in runs}:
            b = ask("%s/actions/workflows/%s/runs?branch=%s&per_page=1" % (repo, w, main_))["workflow_runs"]
            before.update({w: b[0]} if b else {})
    stop, say = judge(runs, ask("%s/commits/%s/statuses?per_page=100" % (repo, sha)), before)
    for s in say:
        print("note: " + s)
    for s in stop:
        print("STOP: " + s)
    if not stop:
        print("GitHub's checks are green on %s" % sha)
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
