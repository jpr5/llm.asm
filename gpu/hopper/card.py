#!/usr/bin/env python3
"""TIE on an NVIDIA H100 or H200: does it run there, and are its answers the right ones?

    python3 hopper-card.pyz                    everything; 20 minutes at most
    python3 hopper-card.pyz --model FILE       with Qwen3-4B-Q4_K_M.gguf already here
    python3 hopper-card.pyz --no-model         the kernels one by one alone, no download

One file to copy to an ordinary Linux machine (x86-64) with NVIDIA's driver.  No root, nothing installed, no CUDA, no
container.  It needs Python 3.8, /dev/nvidia*, 6 GB of disk under --dir and, for the model (2.5 GB, from Hugging Face),
the network.  The GPU has to be free: the job starts nothing on a card that another program uses.

  1  the machine: the card, the driver, MIG, confidential mode
  2  one launch by itself
  3  three small models, launch by launch, every byte compared: exact mode's older and newer kernels
  4  Qwen3-4B in exact mode behind TIE's server: the five recorded answers, with every probability
  5  its speed: fast mode, exact mode with the older kernels, and with the newer ones
  6  one file to send back: hopper-card-DATE.tgz.  It holds the logs, the card's name and the driver's version, and
     no host name, address, serial number or key

The first step that fails is the last one that uses the card.  Exit status: 0 all right, 1 something was not, 2 this
machine can't run it.
"""
import argparse
import atexit
import hashlib
import json
import lzma
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile

START = time.time()
LIMIT = 19 * 60
LOG = None
FAKE = ""                       # a rehearsal: the checkout with gpu/hopper/tests/emu.py
CHILD = []


def say(s=""):
    print(s, flush=True)
    LOG.write("%6.1f  %s\n" % (time.time() - START, s))
    LOG.flush()


def left():
    return LIMIT - (time.time() - START)


def clean(s):
    """without what names the machine: UUIDs, serial numbers"""
    return re.sub(r"(GPU|MIG)-[0-9a-f]{8}-[0-9a-f-]+", r"\1-...", s)


def run(what, command, seconds, env=None, cwd=None, show=()):
    """-> (status, output); the output goes into a log of its own.  A program that doesn't end is stopped: status None"""
    if FAKE and command[0].endswith(("/play", "/tieops")):
        command = [sys.executable, os.path.join(FAKE, "gpu/hopper/tests/emu.py")] + REHEARSE.split() + command
        seconds *= 60
    t = time.time()
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})), cwd=cwd, start_new_session=True)
    CHILD.append(p)
    try:
        out = p.communicate(timeout=max(seconds, 1))[0]
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, rc = p.communicate()[0], None
    CHILD.remove(p)
    out = clean(out.decode(errors="replace"))
    with open(os.path.join(LOGS, re.sub(r"\W+", "-", what) + ".log"), "a") as f:
        f.write("$ %s\n%s\nstatus %s, %.1f s\n" % (" ".join(os.path.basename(x) for x in command), out, rc, time.time() - t))
    lines = [x.strip() for x in out.split("\n") if x.strip()]
    said = [x for x in lines if any(re.search(y, x) for y in show)]
    for line in said + ([x for x in lines[-4:] if x not in said] if rc not in (0, 2) else []):
        say("    " + line[:240])
    if rc is None:
        say("    no end after %d seconds: stopped" % seconds)
    return rc, out


def machine():
    say("1  the machine")
    if os.uname().machine != "x86_64" or os.uname().sysname != "Linux":
        say("   not an x86-64 Linux")
        return False
    if FAKE:
        say("   a rehearsal: no card")
        return True
    smi = shutil.which("nvidia-smi")
    if smi:
        fields = "name,driver_version,vbios_version,memory.total,memory.used,mig.mode.current,compute_mode,ecc.mode.current,clocks.max.sm,power.limit,pcie.link.gen.current,pcie.link.width.current"
        rc, out = run("nvidia-smi", [smi, "--query-gpu=" + fields, "--format=csv"], 60, show=(r"\S",))
        used = [int(x) for x in re.findall(r"(?:MiB, )(\d+) MiB", out)]
        run("nvidia-smi", [smi, "conf-compute", "-f"], 60, show=(r"status|ON|OFF",))
        run("nvidia-smi", [smi, "-q", "-d", "MEMORY,CLOCK,PERFORMANCE"], 60)
        if "Enabled" in out.split("\n", 1)[-1].split(",")[5:6]:
            say("   MIG is on: TIE needs the whole card (nvidia-smi -mig 0, as root)")
            return False
        if used and used[0] > 2000 and not ARGS.busy:
            say("   another program uses the first GPU: %d MiB.  Stop it, or --busy" % used[0])
            return False
    else:
        say("   no nvidia-smi here: going on without it")
    try:
        with open("/proc/driver/nvidia/version") as f:
            say("   " + f.readline().strip())
    except OSError:
        pass
    for d in ("/dev/nvidiactl", "/dev/nvidia-uvm"):
        try:
            os.close(os.open(d, os.O_RDWR))
        except OSError as e:
            say("   %s: %s%s" % (d, e.strerror, " (nvidia-modprobe -u -c 0, or any CUDA program once, makes it)" if "uvm" in d else ""))
            return False
    m = shutil.disk_usage(ARGS.dir).free
    say("   %d CPUs, %.0f GB of memory, %.0f GB of disk free" % (os.cpu_count(), os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, m / 1e9))
    return True


def kernel_log():
    """what the driver said about the GPU, if we may read it"""
    for c in (["dmesg"], ["journalctl", "-k", "-n", "2000", "--no-pager", "-o", "cat"]):
        if shutil.which(c[0]):
            r = subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            x = [clean(line) for line in r.stdout.decode(errors="replace").split("\n") if re.search(r"NVRM|Xid", line)]
            if x:
                with open(os.path.join(LOGS, "driver.log"), "w") as f:
                    f.write("\n".join(x[-200:]) + "\n")
                for line in [y for y in x if "Xid" in y][-6:]:
                    say("    " + line)
                return
    say("    (the kernel's log can't be read without root: sudo dmesg | grep NVRM, please, if a step failed)")


def tape(name):
    p = os.path.join(WORK, name + ".tape")
    if not os.path.exists(p):
        with lzma.open(os.path.join(WORK, "tapes", name + ".xz")) as f, open(p, "wb") as o:
            shutil.copyfileobj(f, o)
    return p


def one():
    say("2  one launch")
    show = (r"^GPU:", r"^stopped", r"^other", r"^launches", r"^\[FAIL\]", r"^emu: \w+:")
    rc, _ = run("one launch", [PLAY, tape("qwen3"), "1", "10", "4", "1"], 90, show=show)
    if rc == 0:
        return True
    say("   it failed.  Once more with the older launch descriptor, only to know:")
    rc, _ = run("one launch v3", [PLAY, tape("qwen3"), "1", "10", "3", "1"], 90, show=show)
    say("   QMD version 03_00: %s" % ("the card takes it" if rc == 0 else "neither"))
    return False


def steps():
    say("3  launch by launch")
    good = True
    for name, what in (("qwen3", "Qwen3's kind"), ("qwen35", "Qwen3.5's kind"), ("qwen3-new", "Qwen3's kind, long prompts")):
        say("   " + what)
        rc, _ = run("steps " + name, [PLAY, tape(name), "1" if FAKE else "50", "600" if FAKE else "10", "4"], 150, show=(r"^stopped", r"^other", r"^launches", r"^WRONG", r"^emu: \w+:"))
        good &= rc == 0
        if rc not in (0, 2):                    # (other bytes: the rest is worth knowing.  No answer: it isn't)
            break
        if rc == 2 and name != "qwen3-new":
            say("   (the next one all the same)")
    return good


class Model(threading.Thread):
    """the file: here already, or fetched while the first steps run"""

    def __init__(self, want):
        super().__init__(daemon=True)
        self.want, self.path, self.why, self.got = want, None, "", 0
        self.start()

    def run(self):
        try:
            to = os.path.join(WORK, self.want["file"])
            h = hashlib.sha256()
            if ARGS.model:
                with open(ARGS.model, "rb") as f:
                    for b in iter(lambda: f.read(1 << 22), b""):
                        h.update(b)
                        self.got += len(b)
                to = os.path.abspath(ARGS.model)
            else:
                url = "https://huggingface.co/%s/resolve/%s/%s" % (self.want["repo"], self.want["revision"], self.want["file"])
                for go in range(5):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=%d-" % self.got}), timeout=60) as r, open(to, "ab") as f:
                            if self.got and r.status != 206:
                                raise OSError("no part of the file to be had")
                            for b in iter(lambda: r.read(1 << 22), b""):
                                f.write(b)
                                h.update(b)
                                self.got += len(b)
                        if self.got >= self.want["bytes"]:
                            break
                    except OSError as e:
                        self.why = str(e)
                        time.sleep(3)
            if h.hexdigest() != self.want["sha256"]:
                self.why = "%d of %d bytes, or another file: %s" % (self.got, self.want["bytes"], self.why)
            else:
                self.path = to
        except Exception as e:                  # (a thread of its own: it has to say so)
            self.why = "%s: %s" % (type(e).__name__, e)


def answers(path, name):
    say("4  Qwen3-4B, exact mode: the recorded answers")
    d = os.path.join(WORK, "models")
    os.makedirs(d, exist_ok=True)
    link = os.path.join(d, os.path.basename(path))
    if not os.path.exists(link):
        os.symlink(path, link)
    rc, out = run("answers", [sys.executable, os.path.join(WORK, "tests/exact/answers.py"), "run", "--server", os.path.join(WORK, "bin/server"),
                              "--engine", ENGINE, "--models", d, "--only", name], 36000 if FAKE else min(300, left()), env={"TIE_HOPPER": "t"}, show=(r"\S",))
    return rc == 0


def bench(path):
    say("5  speed%s: a prompt of 512 tokens, 128 written; tokens a second, the median of the runs after the first" % (" (the emulator's, so no speed at all)" if FAKE else ""))
    good = True
    for mode, env in (("fast", {}), ("exact, older kernels", {"TIE_EXACT": "1"}), ("exact, newer kernels", {"TIE_EXACT": "t"})):
        if left() < 60:
            say("   no time for the rest")
            break
        pp, tg = ("16", "2") if FAKE else ("512", "128")
        rc, out = run("speed " + mode, [os.path.join(WORK, "bin/tieops"), path, "bench", pp, tg, "1" if FAKE else "5"], 90, env=dict(env, TIE_CACHED="1", TIE_MAX_SEQ="1024" if not FAKE else "256"))
        runs = [[int(y) for y in x] for x in re.findall(r"bench: prefill (\d+) tokens us (\d+); decode (\d+) tokens us (\d+)", out)]
        runs = runs[1:] or runs                         # (the first one warms up)
        if rc != 0 or not runs:
            say("   %s: status %s, %d runs: %s" % (mode, rc, len(runs), out.strip().split("\n")[-1][:200]))
            good = False
            break
        r, w = (sorted(1e6 * x[n] / max(x[n + 1], 1) for x in runs)[len(runs) // 2] for n in (0, 2))
        say("   %-22s reads %9.1f, writes %7.1f" % (mode, r, w))
    if good and not FAKE and left() > 90:
        rc, _ = run("kernels exact", [os.path.join(WORK, "bin/tieops"), path, "bench", "512", "32", "2"], 90,
                    env={"TIE_EXACT": "t", "TIE_PROF": os.path.join(LOGS, "prof-exact.bin"), "TIE_CACHED": "1", "TIE_MAX_SEQ": "1024"})
        rc, _ = run("kernels fast", [os.path.join(WORK, "bin/tieops"), path, "bench", "512", "32", "2"], 90,
                    env={"TIE_PROF": os.path.join(LOGS, "prof-fast.bin"), "TIE_CACHED": "1", "TIE_MAX_SEQ": "1024"})
    return good


def pack():
    to = os.path.join(os.getcwd(), time.strftime("hopper-card-%Y%m%d-%H%M%S.tgz", time.gmtime(START)))
    LOG.flush()
    with tarfile.open(to, "w:gz") as t:
        for n in sorted(os.listdir(LOGS)):
            i = t.gettarinfo(os.path.join(LOGS, n), "hopper-card/" + n)
            i.uid = i.gid = 0
            i.uname = i.gname = ""
            with open(os.path.join(LOGS, n), "rb") as f:
                t.addfile(i, f)
    print("6  send this back: %s (%d KB)" % (to, os.path.getsize(to) // 1000 + 1), flush=True)


def main():
    global ARGS, LOG, LOGS, WORK, PLAY, ENGINE, FAKE, REHEARSE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Qwen3-4B-Q4_K_M.gguf (unsloth's)")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--dir", default=".", help="where to work (a folder of its own is made and removed)")
    ap.add_argument("--busy", action="store_true", help="also when another program uses the card")
    ap.add_argument("--emu", default="", help=argparse.SUPPRESS)        # a rehearsal: emu.py's options
    ARGS = ap.parse_args()
    REHEARSE = ARGS.emu
    WORK = os.path.abspath(os.path.join(ARGS.dir, "hopper-card-work-%d" % os.getpid()))
    LOGS = os.path.join(WORK, "logs")
    os.makedirs(LOGS)
    atexit.register(shutil.rmtree, WORK, True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    LOG = open(os.path.join(LOGS, "summary.log"), "w")
    with zipfile.ZipFile(sys.argv[0] if zipfile.is_zipfile(sys.argv[0]) else os.path.dirname(os.path.abspath(__file__))) as z:
        z.extractall(WORK)
    for n in os.listdir(os.path.join(WORK, "bin")):
        os.chmod(os.path.join(WORK, "bin", n), 0o755)
    PLAY, ENGINE = os.path.join(WORK, "bin/play"), os.path.join(WORK, "bin/tie-gpu")
    commit, FAKE = open(os.path.join(WORK, "commit")).read().split("\n")[:2]
    say("TIE %s on an H100 or H200%s" % (commit, ": a REHEARSAL" if FAKE else ""))
    if FAKE:                                    # the server starts the engine: that one under emu.py too
        ENGINE = os.path.join(WORK, "bin/engine")
        with open(ENGINE, "w") as f:
            f.write("#!/bin/sh\nexec %s %s %s %s \"$@\"\n" % (sys.executable, os.path.join(FAKE, "gpu/hopper/tests/emu.py"), REHEARSE, os.path.join(WORK, "bin/tie-gpu")))
        os.chmod(ENGINE, 0o755)
    rc = 2
    try:
        if machine():
            d = os.path.join(WORK, "tests/exact/answers/recorded")
            name = os.path.splitext(os.listdir(d)[0])[0]        # (there is one)
            with open(os.path.join(d, name + ".json")) as f:
                want = json.load(f)["model"]
            model = None if ARGS.no_model else Model(want)
            ok = one() and steps()
            if ok and model:
                while model.is_alive() and left() > 240:
                    model.join(5)
                if model.path is None:
                    say("   the model isn't here: %s" % (model.why or "%d of %d bytes in this time" % (model.got, want["bytes"])))
                    ok = False
                else:
                    ok = answers(model.path, name)
                    ok = bench(model.path) and ok
            rc = 0 if ok else 1
            say("ALL RIGHT" if ok else "NOT ALL RIGHT")
            if not FAKE:
                kernel_log()
    except KeyboardInterrupt:
        say("stopped by hand")
        rc = 1
    finally:
        for p in CHILD:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
        say("%.0f minutes" % ((time.time() - START) / 60))
        pack()
    return rc


if __name__ == "__main__":
    sys.exit(main())
