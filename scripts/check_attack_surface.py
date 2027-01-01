#!/usr/bin/env python3
"""check_attack_surface.py [--list [SECTION]]

docs/ATTACK-SURFACE.md lists every place where something from outside comes in, or where TIE runs or
asks something outside, with the test that attacks it. This looks through the source for such places
and stops (exit 1) when

  - one is in the source and not in the list, or in the list and no longer in the source
  - a line of the list names a test that does not exist, or names none and doesn't say why
  - a workflow that can write or sign breaks one of the rules at the end of the list

A new route, setting, driver, client, download or signing job therefore needs a line there, in the
same change. --list prints what the source has. Python's standard library only.
"""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = "docs/ATTACK-SURFACE.md"


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
        return f.read()


def files(*patterns, skip=()):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(os.path.join(ROOT, p), recursive=True)):
            f = os.path.relpath(f, ROOT)
            if os.path.isfile(os.path.join(ROOT, f)) and not any(s in f for s in skip):
                out.append(f)
    return out


def go_files(*dirs):
    return [f for d in dirs for f in files(d + "/**/*.go") if not f.endswith("_test.go") and "/nitrotest/" not in f]


def code(text, mark="//"):
    """Without whole-line comments."""
    return "\n".join(l for l in text.split("\n") if not l.lstrip().startswith(mark))


# ---- what the source has: section -> set of names ----

def server_routes():
    return set(re.findall(r'HandleFunc\("(?:[A-Z]+ )?(/[^"]*)"', read("server/api.go")))


def server_settings():
    names = set(re.findall(r'\("?[^"\n]*"[a-z0-9-]+", "([A-Z][A-Z0-9_]+)"', read("server/main.go")))
    for f in files("server/*.go"):
        if not f.endswith("_test.go"):
            names |= set(re.findall(r'\b(?:env|envTrue|envFalse|Getenv|LookupEnv|settings\.Get)\("([A-Z0-9_]+)"', read(f)))
    if len(names) < 30:
        sys.exit("check_attack_surface: only %d settings found in server/: has main.go another form now?" % len(names))
    return names


def image_routes():
    n = set()
    for f in files("x86/baremetal/platform/*.asm", "aarch64/baremetal/platform/*.s"):
        n |= set(re.findall(r'^s_p_\w+:\s+(?:db|\.asciz)\s+"(/[^"]*)"', read(f), re.M))
    return n


def image_settings():
    n = set()
    t = read("aarch64/baremetal/platform/cfg.s")
    keys = re.findall(r'^\s+\.asciz\s+"([a-z0-9_]+)"', t, re.M)
    n |= {k + "=" for k in keys}
    for f in files("x86/baremetal/platform/*.asm", "aarch64/baremetal/platform/*.s", "gpu/vfio/*.asm", "gpu/bm/**/*.asm"):
        n |= set(re.findall(r'(?:db|\.ascii|\.asciz)\s+"(TIE_[A-Z0-9_]+=)', read(f)))
    return n


def image_sources():
    """Every file of the no-OS platforms, without the architecture's ending."""
    return {os.path.splitext(os.path.basename(f))[0] for f in
            files("x86/baremetal/platform/*.asm", "aarch64/baremetal/platform/*.s", "gpu/vfio/*.asm", "gpu/bm/cc/*.asm")}


def go_outside():
    """Go files that listen, ask somebody over the network, or run a program."""
    n = set()
    for f in go_files("server", "gpu"):
        t = code(read(f))
        if re.search(r"\bnet\.(Listen|Dial)|\bexec\.Command|\bos\.StartProcess|\bhttp\.(Get|Post|DefaultClient)\b|\bhttp\.Client\{|syscall\.Exec\(", t):
            n.add(f)
    return n


def downloads():
    """Hosts that scripts, workflows and image builds fetch from."""
    n = set()
    for f in files(".github/**/*.yml", "scripts/**/*", "docker/**/*", "Dockerfile", "shared/tls/build.sh", skip=(".md", "scripts/site/", "/test", "test_", "scripts/calib/", "check_attack_surface")):
        for l in code(read(f), "#").split("\n"):
            if not re.search(r"\bcurl\b|\bwget\b|urlopen|urlretrieve|git (-c \S+ )?clone|_URL=|url=|\bu=|Request\(|\bget \"", l):
                continue
            for h in re.findall(r"https?://([A-Za-z0-9.-]+\.[a-z]{2,})(?=[/\"'}): ?]|$)", l):
                if not re.search(r"example\.|\.test$|\.tie$|\.invalid$|w3\.org|spdx|slsa", h):
                    n.add(h)
    return n


def jobs(path):
    """(job, its lines) of a workflow, and the lines before its jobs."""
    head, out, cur = [], [], None
    seen = False
    for l in read(path).split("\n"):
        if re.match(r"jobs:\s*$", l):
            seen = True
            continue
        if seen and re.match(r"\S", l) and not l.startswith("#"):
            seen = False
        m = re.match(r"  ([A-Za-z0-9_-]+):\s*(#.*)?$", l) if seen else None
        if m:
            cur = (m.group(1), [])
            out.append(cur)
        elif seen and cur:
            cur[1].append(l)
        elif not seen:
            head.append(l)
    return head, out


WRITES = re.compile(r"^\s+(contents|packages|id-token|actions|attestations|pages|pull-requests|issues): write\b|permissions: write-all", re.M)


def signing_jobs():
    """Jobs that can write to GitHub or a registry, or sign."""
    n = set()
    for f in files(".github/workflows/*.yml"):
        head, js = jobs(f)
        if WRITES.search("\n".join(head)):
            n.add("%s: every job" % os.path.basename(f))
        for name, ls in js:
            if WRITES.search("\n".join(ls)):
                n.add("%s: %s" % (os.path.basename(f), name))
    return n


SECTIONS = {
    "server-routes": server_routes,
    "server-settings": server_settings,
    "image-routes": image_routes,
    "image-settings": image_settings,
    "image-sources": image_sources,
    "go-outside": go_outside,
    "downloads": downloads,
    "signing-jobs": signing_jobs,
    "formats": None,        # by hand: what reads a file somebody else made
}


# ---- the workflows' rules ----

def workflow_rules():
    bad = []
    for f in files(".github/workflows/*.yml"):
        head, js = jobs(f)
        text = read(f)
        if not re.search(r"^permissions:", text, re.M):
            bad.append("%s: no permissions: at the top, so its token can do what the repository's default says" % f)
        if re.search(r"^\s*pull_request_target:|^\s*workflow_run:", text, re.M):
            bad.append("%s: pull_request_target or workflow_run: somebody else's change would run with this repository's rights" % f)
        for name, ls in js:
            t = "\n".join(l for l in ls if not l.lstrip().startswith("#"))
            # an expression of the event's inside a script is code for whoever wrote the event
            in_run, ind = False, 0
            for l in ls:
                i = len(l) - len(l.lstrip())
                m = re.match(r"\s*(?:- )?run:\s*(.*)", l)
                if m:
                    in_run, ind = True, i
                elif in_run and l.strip() and i <= ind:
                    in_run = False
                if in_run and re.search(r"\$\{\{[^}]*(github\.(event\.|head_ref|ref_name)|inputs\.)", l):
                    bad.append("%s: %s: an input or a name from the event inside a script: %s" % (f, name, l.strip()[:90]))
            if not WRITES.search("\n".join(ls)) and not WRITES.search("\n".join(head)):
                continue
            for l in ls:
                m = re.match(r"\s*(?:- )?uses:\s*(\S+)", l)
                if m and not m.group(1).startswith("./") and not re.search(r"@[0-9a-f]{40}$", m.group(1)):
                    bad.append("%s: %s: %s is not named by its commit, in a job that can write or sign" % (f, name, m.group(1)))
            for step in re.split(r"\n(?=      - )", "\n" + t):
                if re.search(r"uses: actions/setup-go@", step) and "cache: false" not in step:
                    bad.append("%s: %s: setup-go takes a cache that other runs can write (cache: false)" % (f, name))
                if re.search(r"uses: imjasonh/setup-crane@", step):
                    bad.append("%s: %s: setup-crane takes the newest crane there is, unchecked (scripts/ci/crane.sh)" % (f, name))
                if re.search(r"uses: actions/cache", step):
                    bad.append("%s: %s: a cache that other runs can write, in a job that can write or sign" % (f, name))
                if re.search(r"uses: actions/checkout@", step) and "persist-credentials: false" not in step and "ref: gh-pages" not in step:
                    bad.append("%s: %s: the checkout keeps the token (persist-credentials: false)" % (f, name))
    # what builds the images we ship is named by its digest
    for f in ("Dockerfile", "docker/import/Dockerfile", "scripts/dist/raw-tools.Dockerfile", "scripts/gpu/container.sh"):
        stages = {"scratch"}
        for l in read(f).split("\n"):
            m = re.match(r"(?:FROM\s+(?:--platform=\S+\s+)?|ARG\s+\w+_IMAGE=|# syntax=)(\S+)(?:\s+AS\s+(\S+))?", l)
            if not m:
                continue
            if "@sha256:" not in m.group(1) and m.group(1) not in stages and not re.fullmatch(r"\$\{\w+_IMAGE\}|\$(goimage|debian)", m.group(1)):
                bad.append("%s: %s is not named by its digest" % (f, m.group(1)))
            stages.add(m.group(2))
    return bad


# ---- the list ----

def tests():
    """Names of tests there are: Go functions, make targets, python files."""
    n = set()
    for f in files("server/**/*_test.go"):
        n |= set(re.findall(r"^func ((?:Test|Fuzz)\w+)\(", read(f), re.M))
    n |= set(re.findall(r"^((?:test|fuzz)-[A-Za-z0-9_-]+)(?:\s[^:=]*)?:(?!=)", "\n".join(map(read, ["Makefile", "tests/exact/exact.mk"] + files("mk/*.mk"))), re.M))
    return n


def table():
    """section -> [(names, tests cell, line number)]"""
    out, sec = {}, None
    for i, l in enumerate(read(DOC).split("\n"), 1):
        m = re.match(r"<!-- checked: ([a-z-]+) -->", l)
        if m:
            sec = m.group(1)
            if sec not in SECTIONS:
                sys.exit("%s:%d: no section %s" % (DOC, i, sec))
            out.setdefault(sec, [])
        elif l.startswith("#"):
            sec = None
        elif sec and l.startswith("|"):
            cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", l)[1:-1]]
            names = re.findall(r"`([^`]+)`", cells[0])
            if names:
                out[sec].append((names, cells[-1], i))
    return out


def main():
    if sys.argv[1:2] == ["--list"]:
        for s, f in SECTIONS.items():
            if f and (len(sys.argv) < 3 or sys.argv[2] == s):
                print("%s: %s" % (s, " ".join("`%s`" % n for n in sorted(f()))))
        return 0
    bad, have, doc, rows = [], tests(), table(), 0
    for s, f in SECTIONS.items():
        if s not in doc:
            bad.append("%s has no section \"%s\"" % (DOC, s))
            continue
        listed = {}
        for names, cell, line in doc[s]:
            rows += 1
            for n in names:
                if n in listed:
                    bad.append("%s:%d: `%s` is there twice" % (DOC, line, n))
                listed[n] = line
            named = re.findall(r"`([^`]+)`", cell)
            if not named and not re.search(r"\bnone: \w", cell):
                bad.append("%s:%d: %s: no test, and no reason (none: ...)" % (DOC, line, names[0]))
            for t in named:
                t = t[5:] if t.startswith("make ") else t
                if t in have:
                    continue
                path, _, case = t.partition(": ")
                if "/" in path and os.path.isfile(os.path.join(ROOT, path)) and (not case or case in read(path)):
                    continue
                bad.append("%s:%d: there is no test `%s`" % (DOC, line, t))
        if f:
            real = f()
            for n in sorted(real - set(listed)):
                bad.append("`%s` is in the source and not in %s (%s): add it, with the test that attacks it" % (n, DOC, s))
            for n in sorted(set(listed) - real):
                bad.append("%s:%d: `%s` is no longer in the source (%s)" % (DOC, listed[n], n, s))
    bad += workflow_rules()
    for b in bad:
        print("FAIL " + b)
    print("%d lines of %s, %d tests known: %s" % (rows, DOC, len(have), "%d wrong" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
