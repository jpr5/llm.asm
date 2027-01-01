#!/usr/bin/env python3
"""changelog.py check [BASE] | show | fold vVERSION "Month D, YYYY"

A branch writes what it changes into changelog.d/BRANCH.md, not into
CHANGELOG.md, so that two branches never edit the same lines.

check   every file in changelog.d/ has the form below.  With BASE (a commit or
        branch) also: nothing since the merge base edits CHANGELOG.md, except a
        change that takes files out of changelog.d/, as fold does.
show    what the next version's entry would be.
fold    writes that entry into CHANGELOG.md, above the newest version, and
        deletes the files that it came from.  Commit both together.

A file has one or more of the headings in SECTIONS, each once, and under each a
list as CHANGELOG.md has it.  Links are written as from CHANGELOG.md."""
import os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atomic_output import atomic_output  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the heading in a branch's file, and the one in CHANGELOG.md, in its order
SECTIONS = [("Upgrade notes", "Before you upgrade"), ("Security", "Security"), ("Added", "New"),
            ("Changed", "Changed"), ("Faster", "Faster"), ("Fixed", "Fixed"),
            ("Building", "If you build it yourself")]


class Bad(Exception):
    pass


def parse(name, text):
    """{heading: its lines} of one branch's file"""
    known, out, at = [s for s, _ in SECTIONS], {}, None
    for n, line in enumerate(text.split("\n"), 1):
        if line.startswith("#"):
            at = line[3:].strip() if line.startswith("## ") else None
            if at not in known:
                raise Bad("%s:%d: a heading is one of: %s" % (name, n, ", ".join("## " + s for s in known)))
            if at in out:
                raise Bad("%s:%d: '%s' is there twice" % (name, n, at))
            out[at] = []
        elif line.strip():
            if at is None:
                raise Bad("%s:%d: text before the first heading" % (name, n))
            if not line.startswith("- " if not out[at] else ("- ", "  ")):
                raise Bad("%s:%d: a line begins with '- ', or with two spaces if it goes on" % (name, n))
            out[at].append(line.rstrip())
    if not out or not all(out.values()):
        raise Bad("%s: %s" % (name, "nothing in it" if not out else "a heading with nothing under it"))
    return out


def entries(root):
    d = os.path.join(root, "changelog.d")
    names = sorted(f for f in os.listdir(d) if f != "README.md") if os.path.isdir(d) else []
    out = []
    for f in names:
        if not f.endswith(".md"):
            raise Bad("changelog.d/%s: a branch's file is BRANCH.md" % f)
        with open(os.path.join(d, f), encoding="utf-8") as h:
            out.append((f, parse("changelog.d/" + f, h.read())))
    return out


def merged(files):
    parts = []
    for name, title in SECTIONS:
        lines = [line for _, e in files for line in e.get(name, [])]
        if lines:
            parts.append("**%s**\n%s\n" % (title, "\n".join(lines)))
    return "\n".join(parts)


def fold(root, version, date):
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version) or not re.fullmatch(r"[A-Z][a-z]+ \d{1,2}, \d{4}", date):
        raise Bad('usage: changelog.py fold vVERSION "Month D, YYYY"')
    files, path = entries(root), os.path.join(root, "CHANGELOG.md")
    if not files:
        raise Bad("changelog.d has no entries")
    with open(path, encoding="utf-8") as h:
        text = h.read()
    if re.search(r"^## (Unreleased|%s\b)" % re.escape(version), text, re.M):
        raise Bad("CHANGELOG.md has '## Unreleased' or %s already: give that entry its version first" % version)
    first = re.search(r"^## ", text, re.M)
    if not first:
        raise Bad("CHANGELOG.md has no version to go above")
    with atomic_output(path) as h:
        h.write(("%s## %s (%s)\n\n%s\n%s" % (text[:first.start()], version, date, merged(files), text[first.start():])).encode())
    for f, _ in files:
        os.remove(os.path.join(root, "changelog.d", f))


def check(root, base):
    entries(root)
    if base:
        def git(*a):
            return subprocess.run(("git", "-C", root) + a, check=True, stdout=subprocess.PIPE, text=True).stdout
        since = git("merge-base", base, "HEAD").strip()
        changed = [l.split("\t") for l in git("diff", "--no-renames", "--name-status", since, "HEAD", "--",
                                              "CHANGELOG.md", "changelog.d").splitlines()]
        if any(p == "CHANGELOG.md" for _, p in changed) and not any(s == "D" for s, _ in changed):
            raise Bad("this branch edits CHANGELOG.md: put its lines into changelog.d/BRANCH.md (changelog.d/README.md)")


def main(a):
    if a[:1] == ["check"] and len(a) <= 2:
        check(ROOT, a[1] if len(a) == 2 else None)
    elif a == ["show"]:
        sys.stdout.write(merged(entries(ROOT)))
    elif a[:1] == ["fold"] and len(a) == 3:
        fold(ROOT, a[1], a[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Bad as e:
        sys.exit("changelog.py: %s" % e)
