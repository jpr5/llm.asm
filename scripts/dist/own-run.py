#!/usr/bin/env python3
"""own-run.py [names | line] -- every job that has to have run on the commit that a release is made of, out of this checkout's
workflow files: nobody keeps a list.

  names   one a line, "WORKFLOW: the job's name"
  line    how many they are and a sum over their names.  A run of all of them on machines of our own says with it what it ran:
          it is the description of the commit's status "own-run" (check-green.py).  A job that was left out, or files that have
          another one by now, give another line

They are the jobs of each workflow that can run "every job" (its run-name), also those that only such a run has.  Left out: what
fetches and keeps the records for the others and does nothing else, and what needs a Mac: that has to be green on GitHub.
Needs python3-yaml; a matrix that it doesn't understand is an error."""
import glob
import hashlib
import itertools
import json
import os
import re
import sys

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.github/workflows")
EVERY = "every job"                 # run-name of a workflow's run in which nothing is left out
# a matrix's list that is longer when every job runs: this very form, and its first list counts
LONGER = re.compile(r"""\$\{\{ fromJSON\(\(inputs\.full \|\| github\.event_name == 'schedule'\) && '(\[[^']*\])' \|\| '\[[^']*\]'\) \}\}""")
RECORDS = {"./.github/actions/records", "./.github/actions/record"}


def workflows(folder=FOLDER):
    """{file name: what is in it}"""
    import yaml
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.yml")) + glob.glob(os.path.join(folder, "*.yaml"))):
        with open(f, encoding="utf-8") as g:
            out[os.path.basename(f)] = yaml.safe_load(g)
    if not out:
        raise ValueError("no workflows in " + folder)
    return out


def full(all_):
    """the workflows that can run every job"""
    return [w for w, d in all_.items() if "'%s'" % EVERY in str(d.get("run-name", ""))]


def always(all_):
    """the workflows that every push to main starts"""
    out = []
    for w, d in all_.items():
        on = d.get(True, d.get("on"))               # (YAML takes the word on for a yes)
        push = on.get("push", 0) if isinstance(on, dict) else None if on == "push" or isinstance(on, list) and "push" in on else 0
        if push is None or isinstance(push, dict) and not {"paths", "paths-ignore", "tags"} & set(push) and set(push.get("branches", ["main"])) & {"main", "**"}:
            out.append(w)
    return out


def jobs(d):
    """[(name, whether it needs a Mac)] of a workflow, without what only keeps records"""
    out = []
    for key, j in d["jobs"].items():
        steps = j.get("steps") or []
        uses = {s["uses"].split("@")[0] for s in steps if "uses" in s} - {"actions/checkout"}
        if uses and uses <= RECORDS and not any("run" in s for s in steps):
            continue
        m = (j.get("strategy") or {}).get("matrix") or {}
        if isinstance(m, dict):
            m = {k: json.loads(LONGER.fullmatch(v)[1]) if isinstance(v, str) and LONGER.fullmatch(v) else v for k, v in m.items()}
        if not isinstance(m, dict) or "exclude" in m or ("include" in m and len(m) > 1) or not all(isinstance(v, list) for v in m.values()):
            raise ValueError("the matrix of %s isn't one of the two kinds that this reads" % key)
        for row in m["include"] if "include" in m else [dict(zip(m, v)) for v in itertools.product(*m.values())]:
            name = re.sub(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", lambda x: str(row[x[1]]), str(j.get("name", key)))
            if "${{" in name:
                raise ValueError("the name of %s has more in it than its matrix" % key)
            out.append((name, "macos" in str(j.get("runs-on")) + str(row)))
    return out


def names(all_):
    """every job that has to have run, "WORKFLOW: name", sorted"""
    out = ["%s: %s" % (w.rsplit(".", 1)[0], n) for w in full(all_) for n, mac in jobs(all_[w]) if not mac]
    twice = sorted({n for n in out if out.count(n) > 1})
    if not out or twice:
        raise ValueError("two jobs of one name: %s" % ", ".join(twice) if twice else "no jobs")
    return sorted(out)


def line(names_):
    return "%d jobs, names %s" % (len(names_), hashlib.sha256("\n".join(names_).encode()).hexdigest()[:32])


def main():
    if sys.argv[1:] not in (["names"], ["line"]):
        sys.exit(__doc__)
    n = names(workflows())
    print("\n".join(n) if sys.argv[1] == "names" else line(n))


if __name__ == "__main__":
    main()
