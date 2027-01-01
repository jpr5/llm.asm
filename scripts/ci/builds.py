#!/usr/bin/env python3
"""builds.py [--list] [-j N] -- makes every program that the Makefile and mk/ can make on this machine, and runs none.

Two branches that are right by themselves can break a build together, in a program that only one test makes.  So this
goes after every merge (make test-builds).  The programs come from make's own list of rules, so a new one is in it by
itself: every target under build/ with a recipe that is an object, a program or an image, and no model file, no test's
result and nothing that is downloaded.  A Mac makes the Metal engine in all its forms, a Linux machine the rest and the
GPU engine for the containers, and, where docker is, the containers (scripts/ci/container.sh); the Go programs are compiled with their tests, for every set of tags.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MACHINE = {"arm64": "aarch64", "amd64": "x86_64"}.get(platform.machine(), platform.machine())
# what isn't a program, or takes a download or a model: by path
NOT = re.compile(r"\.(gguf|asmbin|json|stamp|txt|log|md|inc|img|raw|tar|tgz|gz|pins|npz?|bin|cfg|CFG|py|h|a|d|sum|npy)$|/tls/|/\.|/models?/|bm-big|/synth|/corpus")
OTHER = {"x86_64": re.compile(r"^build/(a64|bm)/"), "aarch64": re.compile(r"^build/(?!a64/|bm/|server/|tie)")}.get(MACHINE)
TAGS = ["", "attest", "gpu", "tpmsim", "nofetch", "hopper", "ccengine", "tpmsim,ccimage", "tielive", "nosteer", "attest,nosteer", "attest,noreceipts", "splitting", "nosteer,splitting"]      # (the //go:build lines of server/)
with open(os.path.join(ROOT, "server/internal/modules/modules.tsv"), encoding="utf-8") as _f:
    TAGS += [t for t in (x.split("\t")[3].lstrip("+") for x in _f.read().splitlines()[1:]) if t not in TAGS + ["-"]]        # (each module the other way round)
CONTAINER = "attest,nofetch,nocvm"      # the ARM64 container's server
# not ours: the systems and processors, and the race detector's
SYSTEMS = {"linux", "darwin", "unix", "windows", "amd64", "arm64", "race", "ignore", "cgo"}


def unbuilt(root=ROOT):
    """the tags of server/'s //go:build lines that no build here has: a file behind such a one is compiled by nobody"""
    found = {}
    for d, _, fs in os.walk(os.path.join(root, "server")):
        for f in fs:
            if f.endswith(".go"):
                with open(os.path.join(d, f), encoding="utf-8") as g:
                    for line in g:
                        if line.startswith("//go:build "):
                            for t in re.findall(r"\w+", line[len("//go:build "):]):
                                found.setdefault(t, os.path.relpath(os.path.join(d, f), root))
                        elif line.startswith("package "):
                            break
    have = {t for x in TAGS + [CONTAINER] for t in x.split(",")}
    return sorted((t, f) for t, f in found.items() if t not in have | SYSTEMS)


def programs():
    """the targets that make's own list has: under build/, with a recipe"""
    out = subprocess.run(["make", "-pnqrR"], cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    out = out[out.index("\n# Files"):] if "\n# Files" in out else out
    found = set()
    for block in out.split("\n\n"):
        if "# Not a target" in block or "recipe to execute" not in block:
            continue
        m = re.search(r"^([^\s#:][^:\s]*):", block, re.M)
        if m:
            t = os.path.relpath(m.group(1), ROOT) if m.group(1).startswith("/") else m.group(1)
            if t.startswith("build/") and not NOT.search(t) and not (OTHER and OTHER.search(t)):
                found.add(t)
    return sorted(found)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("-j", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2 if hasattr(os, "sched_getaffinity") else 4))
    a = p.parse_args()
    jobs = []
    if sys.platform == "darwin":
        jobs += [("the Metal engine, %s" % (w or "as released"), ["sh", "scripts/metal/build.sh"] + ([w] if w else [])) for w in ("trace", "guard", "null", "")]
        jobs.append(("the exact contract's Metal programs", ["env", "BUILD_ONLY=1", "sh", "tests/exact/metal.sh"]))
    else:
        all_ = programs()
        if a.list:
            print("\n".join(all_))
            return 0
        if len(all_) < 50:
            print("builds.py: make's list has only %d programs: this script doesn't read it any more" % len(all_))
            return 1
        jobs.append(("the TLS library's sources", ["make", "tls-sources"]))
        jobs.append(("%d programs of the Makefile" % len(all_), ["make", "-k", "-Otarget", "-j%d" % a.j, *all_]))
        # the CPU engine without the module that it has (docs/STEERING.md), and with the one that it hasn't (docs/MODELS.md)
        for v, to in (("STEERING=0", "plain"), ("SPLITTING=1", "split"), ("STEERING=0 SPLITTING=1", "plain/split")):
            jobs.append(("the CPU engine, " + v, ["make", "-Otarget", "-j%d" % a.j, *v.split(), *(("inference", "inference-qwen35") if MACHINE == "x86_64" else ("build/%s/a64/dual/asm-llm" % to,))]))
        if MACHINE == "x86_64":
            jobs += [("the CPU engine for older processors, " + v, ["make", "-Otarget", "-j%d" % a.j, "BUILD=build/older/" + v.split("=")[0], v, *what]) for v, *what in (("AVX1=1", "inference", "os"), ("SSE2=1", "os"), ("FAST_Q8=0", "inference", "os"))]
            jobs += [("the GPU engine, " + f, ["sh", "scripts/gpu/vfio.sh", f]) for f in ("nvidia-linux", "nvidia-ga10x", "amd-v710", "null")]
            jobs.append(("the no-OS GPU image, null", ["sh", "scripts/gpu/bm.sh", "null"]))
            # for cards in confidential mode.  The tags ccengine and hopper take the engine and an H100's launch page into a program
            # (an H100's kernels take minutes, and test-gpu-hopper makes them)
            jobs.append(("the GPU engine in confidential mode", ["sh", "scripts/gpu/cc.sh"]))
            jobs.append(("an H100's launch page", ["env", "HOPPER=1", "sh", "scripts/gpu/cc_page.sh"]))
    for t, f in unbuilt():
        jobs.append(("tag " + t, ["sh", "-c", "echo '%s has the tag %s, which is in no build of scripts/ci/builds.py (TAGS)'; exit 1" % (f, t)]))
    for t in TAGS:
        cmd = ["go", "-C", "server", "vet"] + (["-tags", t] if t else []) + ["./..."]
        if t == "ccengine" and MACHINE == "x86_64":     # (cc.sh takes the engine away again)
            to = "server/cmd/tie-gpu-cc/tie-gpu"
            cmd = ["sh", "-ec", "trap 'rm -f %s' EXIT; cp build/gpu/vfio/nvidia-cc/tie-gpu %s; %s" % (to, to, " ".join(cmd))]
        jobs.append(("Go with its tests" + (", tags " + t if t else ""), cmd))
    jobs.append(("the ARM64 container's server", ["go", "-C", "server", "vet", "-tags", CONTAINER, ".", "./internal/attest"]))
    docker = next((d for d in ("docker", "sudo -n docker") if subprocess.run(d.split() + ["info"], capture_output=True).returncode == 0), None) if shutil.which("docker") else None
    if docker and sys.platform != "darwin":
        jobs.append(("the containers, started once", ["env", "DOCKER=" + docker, "sh", "scripts/ci/container.sh"]))
    bad = 0
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    for i, (name, cmd) in enumerate(jobs):
        t0, log = time.time(), os.path.join(ROOT, "build", "builds.%d.log" % i)
        with open(log, "wb") as f:
            r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
        print("%-4s  %4.0f s  %s" % ("ok" if r == 0 else "FAIL", time.time() - t0, name), flush=True)
        if r:
            bad += 1
            with open(log, errors="replace") as f:
                said = [x.rstrip() for x in f]
            lines = [x for x in said if re.search(r"error|Error|\*\*\*|undefined|FAIL|fatal", x) and "not remade" not in x] or said[-8:]
            print("\n".join("      " + x[:220] for x in lines[:25]) + "\n      all of it: " + os.path.relpath(log, ROOT))
    print("builds: %s" % ("%d of %d FAILED" % (bad, len(jobs)) if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
