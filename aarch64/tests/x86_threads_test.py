#!/usr/bin/env python3
"""Default thread count of the x86 engine (x86_64 host).

  x86_threads_test.py --bin build/asm-llm --model <synth .asmbin> [--run "..."]

Without -t (or with -t 0) the x86 engine runs one thread per usable CPU,
min(64, U), with U = CPUs in the affinity mask capped by the cgroup CPU quota
(shared/threads.asm, tp_init, tp_auto_threads); the decode statistics line
reports the pool size as threads=<T>. Checked against the harness copy of
the rule (e2e.cgroup_cpu_limit, e2e.x86_default_threads) with fake cgroup
trees and /proc/self/cgroup files (--cgroup-root, --proc-cgroup), --cpus
(replaces U), and taskset (when available and the host has more than one
CPU). With -t N > 0 the pool has N threads (clamped to [1, 64]) whatever the
quota or mask. stdout is the same in every run.

Thread placement (tp_plan): over fake topologies (--sysfs-cpu, with
--placement-test printing the plan for CPUs 0..n-1) the pool's CPUs go
round-robin over the L3 domains, first hardware threads of cores before
siblings (as many threads as CPUs too); there is no plan with one L3
domain and no SMT, with more threads than CPUs, or when the topology files
are missing.  Then real runs on
fake topologies: each thread may run on those CPUs of its L3 domain that are first
(or second) hardware threads, beginning with where the engine was started. With -t 0,
--placement-test also prints the automatic count over those CPUs ("auto:
<n>"): one per CPU, 64 at most, or one per core with more CPUs than 64 on
fewer cores.

Memory policy (shared/numa.inc): the model is loaded interleaved over the
memory nodes, by itself with two nodes or more and three threads or more
(--numa-online: a node list in place of the kernel's), and the kernel's own
policy is set again after it (set_mempolicy calls, by strace or qemu-x86_64).
python3 stdlib only. Exit 0 if every check passes.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

X86_MAX_DEFAULT = 64
fails = 0
checks = 0


def check(cond, what):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL:", what)


def write(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def affinities(cmd, want):
    """the CPUs that each thread of a running engine may use, once they are one of want (or after 5 s)"""
    proc, got = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), None
    try:
        end = time.monotonic() + 5
        while got not in want and proc.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
            try:
                got = [os.sched_getaffinity(int(t)) for t in sorted(os.listdir("/proc/%d/task" % proc.pid), key=int)]
            except OSError:
                pass
    finally:
        proc.kill()
        proc.wait()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--gguf", default="", help="a small GGUF file: the memory policy refused")
    a = ap.parse_args()
    run = shlex.split(a.run)
    aff = len(os.sched_getaffinity(0))

    def llm(*args, pre=()):
        cmd = list(pre) + run + [a.bin, "-m", a.model, "-n", "6", "-p", "hello"] + [str(x) for x in args]
        p = subprocess.run(cmd, capture_output=True, timeout=300)
        check(p.returncode == 0, "%s: exit %d %r" % (cmd, p.returncode, p.stderr[-200:]))
        m = re.search(rb"threads=([0-9]+)", p.stderr)
        return p.stdout, int(m.group(1)) if m else None

    ref, t = llm("-t", "1")
    check(t == 1, "-t 1: threads=%r" % t)

    # (name, files, proc text or None, cgroup limit)
    cases = [
        ("missing", {}, "0::/\n", 0),
        ("v2-root", {"cpu.max": "100000 100000\n"}, "0::/\n", 1),
        ("v2-max", {"cpu.max": "max 100000\n"}, "0::/\n", 0),
        ("v2-frac", {"cpu.max": "150000 100000\n"}, "0::/\n", 2),
        ("v2-garbage", {"cpu.max": "x 100000\n"}, "0::/\n", 0),
        ("v2-leaf", {"a/b/cpu.max": "100000 100000\n"}, "0::/a/b\n", 1),
        ("v2-parent-only", {"a/cpu.max": "100000 100000\n", "a/b/cpu.max": "max 100000\n"}, "0::/a/b\n", 1),
        ("v2-deep-min", {"a/cpu.max": "500000 100000\n", "a/b/c/cpu.max": "100000 100000\n"},
         "0::/a/b/c\n", 1),
        ("v2-missing-dirs", {}, "0::/no/such\n", 0),
        ("v1-root", {"cpu/cpu.cfs_quota_us": "100000\n", "cpu/cpu.cfs_period_us": "100000\n"}, "", 1),
        ("v1-unlimited", {"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, "", 0),
        ("v1-nested", {"cpu,cpuacct/s/cpu.cfs_quota_us": "100000\n",
                       "cpu,cpuacct/s/cpu.cfs_period_us": "100000\n"}, "3:cpu,cpuacct:/s/t\n0::/\n", 1),
        ("v1-no-period", {"cpu/s/cpu.cfs_quota_us": "100000\n"}, "4:cpu:/s\n", 0),
        ("no-proc", {"a/cpu.max": "100000 100000\n"}, None, 0),
        ("big", {"cpu.max": "9900000 100000\n"}, "0::/\n", 99),
    ]
    # the engine takes 63 bytes of --sysfs-cpu's path and leaves the threads unplanned beyond that: names from the folder itself
    a.bin, a.model, a.gguf = (x and os.path.abspath(x) for x in (a.bin, a.model, a.gguf))
    with tempfile.TemporaryDirectory(prefix="x86_threads.") as tmp:
        os.chdir(tmp)
        for name, files, proc_text, want in cases:
            root = os.path.join(tmp, name)
            os.makedirs(root, exist_ok=True)
            write(root, files)
            proc = os.path.join(tmp, name + ".proc")
            if proc_text is not None:
                with open(proc, "w") as f:
                    f.write(proc_text)
            lim = e2e.cgroup_cpu_limit(root, proc) or 0
            check(lim == want, "%s: harness limit %d, want %d" % (name, lim, want))
            u = min(aff, want) if want else aff
            exp = e2e.auto_threads(u)
            check(exp == e2e.x86_default_threads(root, proc), "%s: harness default differs" % name)
            out, t = llm("--cgroup-root", root, "--proc-cgroup", proc)
            check(t == exp, "%s: threads=%r want %d" % (name, t, exp))
            check(out == ref, "%s: stdout differs from -t 1" % name)
            # explicit -t wins over the quota
            out, t = llm("-t", "3", "--cgroup-root", root, "--proc-cgroup", proc)
            check(t == 3 and out == ref, "%s -t 3: threads=%r" % (name, t))

        q1 = ["--cgroup-root", os.path.join(tmp, "v2-root"), "--proc-cgroup", os.path.join(tmp, "v2-root.proc")]
        # --cpus stands for usable CPUs and cores alike
        for args, want in [(["--cpus", "1"], 1), (["--cpus", "2"], 2), (["--cpus", "5"], 5),
                           (["--cpus", "32"], 32), (["--cpus", "33"], 33), (["--cpus", "1000"], 64),
                           (["--cpus", "7", "-t", "2"], 2), (["--cpus", "6", "-t", "0"], 6),
                           (["--cpus", "6"] + q1, 6),
                           (["-t", "0"], e2e.x86_default_threads()), (["-t", "64"], 64),
                           (["-t", "100"], 64), (["-t", "18446744073709551615"], 1),
                           ([], e2e.x86_default_threads())]:
            out, t = llm(*args)
            check(t == want, "%s: threads=%r want %d" % (args, t, want))
            check(out == ref, "%s: stdout differs" % (args,))

        if shutil.which("taskset") and aff > 1:
            cpu = sorted(os.sched_getaffinity(0))[0]
            out, t = llm(pre=("taskset", "-c", str(cpu)))
            check(t == 1 and out == ref, "taskset 1 CPU: threads=%r" % t)
            out, t = llm("-t", "4", pre=("taskset", "-c", str(cpu)))
            check(t == 4 and out == ref, "taskset 1 CPU, -t 4: threads=%r" % t)
            two = ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:2])
            want2 = 2
            out, t = llm(pre=("taskset", "-c", two))
            check(t == want2 and out == ref, "taskset 2 CPUs: threads=%r want %d" % (t, want2))
            out, t = llm("--cpus", "3", pre=("taskset", "-c", two))
            check(t == 3 and out == ref, "taskset 2 CPUs, --cpus 3: threads=%r" % t)
            out, t = llm("--cgroup-root", os.path.join(tmp, "v2-root"), "--proc-cgroup",
                         os.path.join(tmp, "v2-root.proc"), pre=("taskset", "-c", two))
            check(t == 1, "taskset 2 CPUs, quota 1: threads=%r" % t)
        else:
            print("x86_threads_test: taskset checks skipped (no taskset or one CPU)")

        # thread placement over fake topologies
        def topo(name, cpus):  # cpus: (l3, package, core) per CPU
            for i, (l3, pkg, core) in enumerate(cpus):
                write(os.path.join(tmp, name), {
                    "cpu%d/cache/index3/id" % i: "%d\n" % l3,
                    "cpu%d/topology/core_id" % i: "%d\n" % core,
                    "cpu%d/topology/physical_package_id" % i: "%d\n" % pkg})
            return os.path.join(name, "cpu")

        topos = {
            "amd16": topo("amd16", [(i // 8, 0, i) for i in range(16)]),
            "smt16": topo("smt16", [(0, 0, i % 8) for i in range(16)]),
            "flat8": topo("flat8", [(0, 0, i) for i in range(8)]),
            "dual16": topo("dual16", [(p, p, c) for p in (0, 1) for c in range(4)] * 2),
        }
        write(tmp, {"broken/cpu0/topology/core_id": "0\n"})
        topos["broken"] = os.path.join("broken", "cpu")
        cases = [("amd16", 16, 8, "0,8,1,9,2,10,3,11"), ("amd16", 16, 4, "0,8,1,9"),
                 ("amd16", 16, 15, "0,8,1,9,2,10,3,11,4,12,5,13,6,14,7"), ("amd16", 16, 16, "0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15"),
                 ("amd16", 16, 1, "0"), ("smt16", 16, 8, "0,1,2,3,4,5,6,7"),
                 ("smt16", 16, 12, "0,1,2,3,4,5,6,7,8,9,10,11"), ("flat8", 8, 4, "none"),
                 ("dual16", 16, 4, "0,4,1,5"), ("dual16", 16, 10, "0,4,1,5,2,6,3,7,8,12"),
                 ("broken", 2, 1, "none")]
        for name, ncpu, nthr, want in cases:
            p = subprocess.run(run + [a.bin, "--sysfs-cpu", topos[name], "--placement-test", str(ncpu),
                                      "-t", str(nthr)], capture_output=True, timeout=60)
            got = p.stderr.decode(errors="replace").strip()
            check(p.returncode == 0 and got == "placement: " + want,
                  "placement %s %d CPUs -t %d: %r, want %r" % (name, ncpu, nthr, got, want))
        topos["big40"] = topo("big40", [(0, 0, i) for i in range(40)])
        topos["smt96"] = topo("smt96", [(0, 0, i % 48) for i in range(96)])
        topos["smt192"] = topo("smt192", [(0, 0, i % 96) for i in range(192)])
        topos["flat96"] = topo("flat96", [(0, 0, i) for i in range(96)])
        seq = lambda n: ",".join(map(str, range(n)))  # noqa: E731
        for name, ncpu, want in [("amd16", 16, "auto: 16\nplacement: 0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15"),
                                 ("smt16", 16, "auto: 16\nplacement: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"),
                                 ("smt16", 6, "auto: 6\nplacement: none"),
                                 ("dual16", 16, "auto: 16\nplacement: 0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15"),
                                 ("smt16", 12, "auto: 12\nplacement: 0,1,2,3,4,5,6,7,8,9,10,11"),
                                 ("flat8", 8, "auto: 8\nplacement: none"),
                                 ("big40", 40, "auto: 40\nplacement: none"),
                                 ("smt96", 96, "auto: 48\nplacement: " + seq(48)),
                                 ("smt96", 60, "auto: 60\nplacement: " + seq(60)),
                                 ("smt192", 192, "auto: 64\nplacement: " + seq(64)),
                                 ("flat96", 96, "auto: 64\nplacement: none")]:
            p = subprocess.run(run + [a.bin, "--sysfs-cpu", topos[name], "--placement-test", str(ncpu),
                                      "-t", "0"], capture_output=True, timeout=60)
            got = p.stderr.decode(errors="replace").strip()
            check(p.returncode == 0 and got == want,
                  "auto %s %d CPUs: %r, want %r" % (name, ncpu, got, want))
        if not run and len(os.sched_getaffinity(0)) >= 4 and shutil.which("taskset"):
            # real runs on four CPUs: two L3 domains of two cores, one of two cores with two threads each
            cpus = sorted(os.sched_getaffinity(0))[:4]
            half = [set(cpus[:2]), set(cpus[2:])]
            turned = lambda sets: [sets[i:] + sets[:i] for i in range(len(sets))]  # noqa: E731
            for name, l3, core, cases in (("caches", (0, 0, 1, 1), (0, 1, 2, 3), {1: [[h] for h in half], 2: turned(half), 4: turned(half * 2)}),
                                          ("cores", (0, 0, 0, 0), (0, 1, 0, 1), {1: [[h] for h in half], 2: [[h, h] for h in half], 4: [[h, h, g, g] for h, g in turned(half)]})):
                for i, c in enumerate(cpus):
                    write(os.path.join(tmp, name), {"cpu%d/cache/index3/id" % c: "%d\n" % l3[i], "cpu%d/topology/core_id" % c: "%d\n" % core[i],
                                                    "cpu%d/topology/physical_package_id" % c: "0\n"})
                for t, want in cases.items():
                    got = affinities(["taskset", "-c", ",".join(map(str, cpus)), a.bin, "-m", a.model, "-p", "Hi", "-n", "4000",
                                      "-t", str(t), "--sysfs-cpu", os.path.join(name, "cpu")], want)
                    check(got in want, "-t %d, %s: the threads may run on %r, want one of %r" % (t, name, got, want))
        else:
            print("x86_threads_test: pinning check skipped (needs taskset, four CPUs, no runner)")

        # where the model goes in memory
        # (a program has one tracer: under scripts/ci/needed/trace.c, as in CI, strace can't trace)
        strace = shutil.which("strace") and subprocess.run(["strace", "-f", "-e", "trace=set_mempolicy", "true"], capture_output=True).returncode == 0
        tracer = (["strace", "-f", "-e", "trace=set_mempolicy"] if strace else
                  ["qemu-x86_64", "-strace"] if shutil.which("qemu-x86_64") else None)
        if run or not tracer:
            print("x86_threads_test: memory policy checks skipped (a runner, or neither a strace that may trace nor qemu-x86_64)")
        else:
            for opts, t, want in ((["--numa-online", "0"], 8, False), (["--numa-online", "0-1"], 1, False),
                                  (["--numa-online", "0-1"], 2, False), (["--numa-online", "0-1"], 3, True),
                                  (["--numa-online", "0,2-3"], 8, True), (["--numa-online", "1"], 8, False),
                                  (["--numa-online", ""], 8, False), (["--numa-online", "x"], 8, False),
                                  (["--numa-online", "0-1", "--numa-interleave=0"], 8, False),
                                  (["--numa-online", "0", "--numa-interleave=1"], 1, True)):
                p = subprocess.run(tracer + [a.bin, "-m", a.model, "-p", "Hi", "-n", "4", "-t", str(t)] + opts,
                                   capture_output=True, timeout=120)
                got = [re.sub(rb"MPOL_INTERLEAVE", b"3", re.sub(rb"MPOL_DEFAULT", b"0", x)).decode()
                       for x in re.findall(rb"set_mempolicy\((\w+)", p.stdout + p.stderr)]
                check(p.returncode == 0 and got == (["3", "0"] if want else []),
                      "memory policy -t %d %s: calls %r, rc %d" % (t, opts, got, p.returncode))
            if tracer[0] == "strace" and a.gguf:   # refused, as with Docker's default rights: the loader goes from node to node
                p = subprocess.run(["strace", "-f", "-e", "trace=set_mempolicy,sched_setaffinity", "-e",
                                    "inject=set_mempolicy:error=EPERM", a.bin, "-m", a.gguf, "-p", "Hi", "-n", "32",
                                    "-t", "3", "--numa-online", "0-1"], capture_output=True, timeout=120)
                plain = subprocess.run([a.bin, "-m", a.gguf, "-p", "Hi", "-n", "32", "-t", "3"], capture_output=True, timeout=60)
                calls = re.findall(rb"(set_mempolicy|sched_setaffinity)\(", p.stderr)
                check(p.returncode == 0 and p.stdout == plain.stdout and calls[:3] ==
                      [b"set_mempolicy", b"sched_setaffinity", b"sched_setaffinity"],
                      "memory policy refused: rc %d, calls %r" % (p.returncode, calls[:6]))

        # usage text names the default
        p = subprocess.run(run + [a.bin], capture_output=True, timeout=60)
        check(e2e.X86_USAGE_T in p.stderr, "usage text: -t line %r" % p.stderr)

    print("x86_threads_test: %d checks, %d failed" % (checks, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
