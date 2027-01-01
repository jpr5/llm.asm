#!/usr/bin/env python3
"""test_copied_sources.py [--self-test] -- a container stage that copies some of the sources has all that it builds from.

A stage that copies server/ whole can't lack one.  One that names its folders (for a smaller cache key) breaks when a package gets
a new import, and only a container's build would say so: here go's own imports are read out of the files, for every COPY and go build.
A stage that makes an engine: make -n, in a folder that has what the stage copies and nothing else.  And .dockerignore lets in what
the Dockerfile beside it copies."""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = "llm-asm/server/"


def needs(cmd):
    """the folders under server/ that the program in folder cmd is made of"""
    seen, todo = set(), [cmd]
    while todo:
        d = todo.pop()
        if d in seen:
            continue
        seen.add(d)
        at = os.path.join(ROOT, "server", d)
        for f in os.listdir(at):
            if f.endswith(".go") and not f.endswith("_test.go"):
                with open(os.path.join(at, f), encoding="utf-8") as g:
                    todo += re.findall(r'^\s*(?:import\s+)?(?:[\w.]+\s+)?"%s([^"]+)"' % MOD, g.read(), re.M)
    return seen


def look(name, text):
    """-> how many stages build a program out of named folders, what they lack"""
    n, bad = 0, []
    for stage in re.split(r"(?m)^FROM ", text)[1:]:
        copied = re.findall(r"^COPY (?:--\S+ )*server/(\S*)/ ", stage, re.M)
        if re.search(r"^COPY (?:--\S+ )*server/ ", stage, re.M) or not copied:
            continue
        for cmd in re.findall(r"\bgo build\b[^\n&|;]* \./(\S+)", stage):
            n += 1
            for d in sorted(needs(cmd)):
                if not any(d == c or d.startswith(c + "/") for c in copied):
                    bad.append("%s: the stage that builds %s lacks server/%s" % (name, cmd, d))
    return n, bad


def makes(name, text):
    """-> how many engines the stages make, what make says that they lack"""
    n, bad = 0, []
    for stage in re.split(r"(?m)^FROM ", text)[1:]:
        copied = [c for c in re.findall(r"^COPY (\S+) /src/\S*$", stage, re.M) if not c.startswith("--")]
        for call in sorted(set(re.findall(r"\bmake (inference\S*(?: (?:BUILD=\$B|\w+=[\w-]+)(?=\s))*)", stage))):
            call, n = call.replace(" BUILD=$B", ""), n + 1
            with tempfile.TemporaryDirectory() as d:
                for c in copied:
                    c = c.rstrip("/")
                    os.makedirs(os.path.dirname(os.path.join(d, c)), exist_ok=True)
                    if not os.path.lexists(os.path.join(d, c)):
                        os.symlink(os.path.join(ROOT, c), os.path.join(d, c))
                r = subprocess.run(["make", "-n", *call.split()], cwd=d, capture_output=True, text=True, stdin=subprocess.DEVNULL, env={k: v for k, v in os.environ.items() if "MAKE" not in k and k != "MFLAGS"})
            if r.returncode:
                bad.append("%s: make %s, in the stage that has only what it copies: %s" % (name, call, (r.stderr.strip().splitlines() or ["it fails"])[-1]))
    return n, bad


def kept_out(text, ignore):
    """what the Dockerfile copies and .dockerignore, which begins with *, doesn't let in"""
    let = [p.rstrip("/") for p in re.findall(r"^!(\S+)", ignore, re.M)]
    return ["Dockerfile: .dockerignore keeps out %s, which a stage copies" % c for l in re.findall(r"^COPY (?!--)(.*) \S+$", text, re.M) for c in l.split()
            if not any((c.rstrip("/") + "/").startswith(p + "/") for p in let)]


def main():
    files = subprocess.run(["git", "grep", "-lE", "^COPY .*server/"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    n, bad = 0, []
    for p in files:
        with open(os.path.join(ROOT, p), encoding="utf-8") as f:
            text = f.read()
        k, b = look(p, text)
        n, bad = n + k, bad + b
        k2, b = makes(p, text)
        n, bad = n + k2, bad + b
        if k2 and "--self-test" in sys.argv and not makes(p, re.sub(r"(?m)^COPY (?:shared/|\S+\.asm) .*\n", "", text))[1]:
            bad.append("%s: not seen that an engine's stage lacks its sources" % p)
        if k and "--self-test" in sys.argv:      # without any one of its folders, a stage has to be told off
            for line in re.findall(r"^COPY server/(?:internal|cmd)/.*\n", text, re.M):
                if not look(p, text.replace(line, ""))[1] and not makes(p, text.replace(line, ""))[1]:      # (go build, or make)
                    bad.append("%s: not seen that it lacks: %s" % (p, line.strip()))
    with open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8") as f, open(os.path.join(ROOT, ".dockerignore"), encoding="utf-8") as g:
        text, ignore = f.read(), g.read()
    bad += kept_out(text, ignore)
    if "--self-test" in sys.argv:
        bad += ["Dockerfile: not seen that .dockerignore lacks %s" % l for l in re.findall(r"^!\S+$", ignore, re.M) if not kept_out(text, ignore.replace(l + "\n", ""))]
    if not n:
        bad.append("no stage found that builds a program out of named folders: this test reads nothing any more")
    print("\n".join(bad + ["test_copied_sources: %d stages, %d wrong" % (n, len(bad))]))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
