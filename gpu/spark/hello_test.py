#!/usr/bin/env python3
"""hello_test.py -- job 2 (hello.py, hello.s, nvrm.s) without a DGX Spark
(make test-spark-hello): the ARM64 program runs, on ARM64 Linux or under
qemu-aarch64, against tests/spark_model.py, a model of NVIDIA's driver and of the
GPU.  Needs aarch64 binutils (TOOL=prefix), python3; with nasm and ld for
x86-64 it also compares the launch descriptor with upstream's own code.

Checked: every request to the driver byte for byte, both layouts of a queue's
parameters, the shader model's number, each step refused in turn, a GPU that
stops, wrong numbers, too little memory, and what the summary says."""
import contextlib
import io
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

import gen_sm120 as gen
import hello
import job as jobs
import look

sys.path.insert(0, os.path.join(jobs.HERE, "tests"))
import spark_model as model    # noqa: E402

NATIVE = platform.machine() == "aarch64"
TOOL = os.environ.get("TOOL", "" if NATIVE else "aarch64-linux-gnu-")
RUN = [] if NATIVE else ["qemu-aarch64"]
KERNEL = [{"code": model.kernel("k_hello"), "regs": 16, "run": model.hello}]
bad = []


def check(name, good, more=""):
    print("%s  %s" % ("ok  " if good else "FAIL", name) + ("" if good else "\n" + str(more)))
    bad.extend([] if good else [name])


def once(program, words=(), **kw):
    m = model.Model(KERNEL, **kw)
    rc, out = model.run(RUN + [program] + list(words), m)
    return m, rc, out


def job(program, machines, part=hello, args=(), busy=1):
    """The job PART (hello.py, steps.py, ask.py), its runs on the machines in turn -> status, summary, log.  busy: the programs on the GPU, or
    the library's whole answer"""
    look.LOG, out, logs, left = [], io.StringIO(), tempfile.mkdtemp(), list(machines)

    def run(cmd, limit):
        m = left.pop(0)
        rc, text = model.run(RUN + [program] + cmd[1:], m)
        m.mem.forget()                                  # (a model's weights: gigabytes of disk)
        if m.wrong:
            check("the model takes every request", False, m.wrong)
        return rc, text.splitlines()
    keep = jobs.run, jobs.build, look.exists, look.apart, look.driver, sys.argv, shutil.which
    jobs.run, jobs.build, look.exists = run, lambda *a: None, lambda p: True
    look.apart, look.driver = lambda part: busy if isinstance(busy, dict) else {"programs": [busy, ""]}, lambda: look.say("driver", "580.196.07, the open kernel module")
    sys.argv, shutil.which = ["hello.py", "--logs", logs, "--build", logs] + list(args), lambda t: t
    m, s, platform.machine, platform.system = platform.machine, platform.system, lambda: "aarch64", lambda: "Linux"
    try:
        with contextlib.redirect_stdout(out):
            rc = jobs.main(*part.JOB)
    finally:
        jobs.run, jobs.build, look.exists, look.apart, look.driver, sys.argv, shutil.which = keep
        platform.machine, platform.system = m, s
    log = "".join(open(os.path.join(logs, f)).read() for f in os.listdir(logs))
    shutil.rmtree(logs)
    return rc, out.getvalue(), log, left


def alive(pid):
    """Does the process still run?  (one that has ended and that nobody asked about counts as gone)"""
    try:
        with open("/proc/%d/stat" % int(pid)) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def ended(pid):
    """Has it ended, within five seconds?"""
    for _ in range(50):
        if not alive(pid):
            return True
        time.sleep(0.1)
    return False


def soon(there):
    """As `timeout` does it: SIGTERM for this program, once the file THERE has something in it"""
    def wait():
        while not (os.path.exists(there) and os.path.getsize(there)):
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=wait, daemon=True).start()


def upstream(d, m):
    """The descriptor and the constants as nvrm.asm writes them, for the addresses of the model's last launch"""
    for src, obj in ((os.path.join(gen.DENSE, "nvrm.asm"), "nvrm.o"), (os.path.join(jobs.HERE, "tests", "qmd_x86.asm"), "q.o")):
        subprocess.run(["nasm", "-f", "elf64", "-DSASS_SM120", "-I" + gen.DENSE + "/", "-o", os.path.join(d, obj), src], check=True)
    exe = os.path.join(d, "qmd_x86")
    subprocess.run([os.environ.get("LD", "ld"), "-o", exe, os.path.join(d, "q.o"), os.path.join(d, "nvrm.o")], check=True)
    q = int.from_bytes(m.last[0], "little")
    code, const = (q >> 1024 & (1 << 53) - 1) << 4, (q >> 1344 & (1 << 51) - 1) << 6
    sem = q >> 480 & (1 << 40) - 1
    say = struct.pack("<6Q", code, len(KERNEL[0]["code"]), const, m.code, sem, m.launches)
    out = subprocess.run([exe], input=say, stdout=subprocess.PIPE, check=True).stdout
    return out[:384], out[384 + 0x18:384 + 0x30]


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "hello")
    said = jobs.build(["tests/sys_model.s"] + jobs.CLIENT[1:] + ["hello.s"], p, TOOL)
    if said:
        sys.exit("hello_test.py: not built:\n" + said)

    m, rc, out = once(p)
    check("R580, shader model 0xa04: 100 launches, 25600 numbers right", rc == 0 and not m.wrong and m.launches == 100 and
          "launches: 100, 25600 numbers right" in out and "queue: 101 given, 101 ended, read pointer 0" in out and "48 cores, shader model 0xa04, launched as 0xa4" in out, (rc, m.wrong, out))
    if platform.machine() == "x86_64" and shutil.which("nasm"):
        check("sm120.s is what the sources give", open(gen.OUT).read() == gen.text())
        want = upstream(d, m)
        check("the launch descriptor is upstream's, byte for byte", m.last[0] == want[0],
              [(i, "%02x %02x" % (a, b)) for i, (a, b) in enumerate(zip(m.last[0], want[0])) if a != b])
        check("the windows in the constants are upstream's", m.last[1][0x18:0x30] == want[1])
    m, rc, out = once(p, params=376, sm=0xA05)
    check("R610's queue parameters, shader model 0xa05", rc == 0 and not m.wrong and m.launches == 100 and "launched as 0xa5" in out, (m.wrong, out))
    m, rc, out = once(p, get=True)
    check("a GPU that writes its read pointer back", rc == 0 and "101 ended, read pointer 101" in out and not m.wrong, (m.wrong, out))
    m, rc, out = once(p, ["a5"], code=0xA5)
    check("a shader model given by hand", rc == 0 and "shader model 0xa04, launched as 0xa5" in out, (m.wrong, out))
    m, rc, out = once(p, dma_map=0x40)
    check("the client's own space takes no mapping: noted, and on", rc == 0 and "took no mapping: 0x40" in out and not m.wrong, (m.wrong, out))
    m, rc, out = once(p, free_kib=(8 << 20) - 1)
    check("under 8 GiB free: nothing is opened", rc == 3 and "nothing was opened" in out and not m.objects and len(m.files) == 0 and m.nfile == 1001, out)
    for what, where, refuse in (
            ("no driver", "opening the driver: system error 2", {"/dev/nvidiactl": 2}),
            ("no right to the GPU", "opening the GPU: system error 13", {"/dev/nvidia0": 13}),
            ("the memory half", "the memory half's start: the driver's status 0x56", {0x30000001: 0x56}),
            ("the doorbell", "the doorbell: the driver's status 0x1f", {0xC661: 0x1F}),
            ("the GPU at the memory half", "the GPU at the memory half: the driver's status 0x2a", {0x25: 0x2A}),
            ("system memory", "memory: the driver's status 0x51", {0x3E: 0x51}),
            ("a mapping", "memory: the driver's status 0x1f", {0x21: 0x1F}),
            ("the queue", "a queue: the driver's status 0x22", {0xC56F: 0x22}),
            ("the class", "the compute class CEC0: the driver's status 0x56", {0xCEC0: 0x56}),
            ("the queue's state", "the queue at the memory half: the driver's status 0x1e", {0x1B: 0x1E}),
            ("the schedule", "the queue's turn on the GPU: the driver's status 0x40", {0xA06C0101: 0x40})):
        m, rc, out = once(p, refuse=refuse)
        check("refused: %s" % what, rc == 1 and "stopped at: " + where in out and not m.wrong, (rc, m.wrong, out))

    new = lambda **k: model.Model(KERNEL, **k)
    rc, out, log, left = job(p, [new(), new()])
    print(out)
    check("the job: right, twice, and done", rc == 0 and "RIGHT: this GPU runs our code" in out and "a second time" in out and not left, out)
    check("the log has the steps", "# opening the driver's memory half" in log and "# opening" not in out, log)
    rc, out, log, left = job(p, [new(runs=0), new(), new()])
    check("a GPU that refuses the kernel: said, status 1, and nothing is tried again", rc == 1 and len(left) == 2 and
          "stopped at: the kernel: the GPU did not answer in time" in out and "Xid 13" in out and "2 given, 1 ended" in out and
          "NOT RUN TO THE END" in out, (out, left))
    rc, out, log, left = job(p, [new(spoil=3)])
    check("a wrong number: said, status 1", rc == 1 and "launch 3 gave 255 right of 256" in out and "WRONG NUMBERS" in out, out)
    rc, out, log, left = job(p, [new(free_kib=5 << 20)])
    check("too little memory: said, status 1", rc == 1 and "too little free memory" in out, out)
    t = time.time()
    st, lines = jobs.run([sys.executable, "-c", "import time; print('# the kernel', flush=True); time.sleep(60)"], 1)
    check("a program that hangs: not waited for", st is None and lines == ["# the kernel"] and time.time() - t < 10, (st, lines))
    there, kept = os.path.join(d, "there"), jobs.run

    def hangs(folder):
        soon(there)
        return kept(["sh", "-c", "echo $$ > %s; exec sleep 60" % there], 50)
    play, hello.JOB = hello.JOB, hello.JOB[:3] + (hangs,) + hello.JOB[4:]
    t = time.time()
    rc, out, log, left = job(p, [])
    hello.JOB = play
    check("ended from outside: its program is stopped, and the summary and the log say so", rc == 1 and time.time() - t < 20 and
          "stopped from outside" in out and "NOT RUN TO THE END" in log and ended(open(there).read()), out)
    shutil.rmtree(d)
    print("hello_test: " + ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
