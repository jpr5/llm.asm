"""job.py -- what the jobs for a DGX Spark that start something on its GPU
share (hello.py, steps.py): building with the system's as and ld, running with
a time limit, the summary and the log.  A run that fails is not repeated.
A job that is ended from outside (SIGTERM, as `timeout` does it, or Ctrl-C) stops
what it started first.
Nothing private is in either: every line goes through look.py's clean()."""
import argparse
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time

import look
from look import note, say

HERE = os.path.dirname(os.path.abspath(__file__))
CLIENT = ["sys.s", "say.s", "start.s", "nvrm.s", "sm120.s"]
WHERE = os.path.expanduser("~/tie-spark")
XID = {13: "the GPU's graphics engine refused something", 31: "the GPU read or wrote where nothing is mapped",
       32: "the GPU could not read the commands", 43: "the GPU stopped this queue", 69: "the GPU refused a command of its compute class"}


def build(sources, out, tool=""):
    """as and ld (TOOLas, TOOLld) -> None, or what they said"""
    d = os.path.dirname(out)
    os.makedirs(d, exist_ok=True)
    objects, cmds = [], []
    for s in sources:
        objects.append(os.path.join(d, os.path.splitext(os.path.basename(s))[0] + ".o"))
        cmds.append([tool + "as", "-I", HERE, "-o", objects[-1], os.path.join(HERE, s)])
    for c in cmds + [[tool + "ld", "-o", out] + objects]:
        p = subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
        if p.returncode:
            return p.stdout.decode("utf-8", "replace").strip() or "%s ended with status %d" % (c[0], p.returncode)
    return None


def run(cmd, limit):
    """-> status (None: it had to be stopped), its lines.  A program that is stuck in the driver is not waited for."""
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        end = time.time() + limit
        try:
            while p.poll() is None and time.time() < end:
                time.sleep(0.02)
        finally:
            if p.poll() is None:                        # its time is over, or this program's
                p.kill()
        text = os.pread(out.fileno(), 1 << 24, 0)       # (not read(): the place in the file is the program's too)
    return p.returncode, text.decode("utf-8", "replace").splitlines()


def attempt(cmd, limit, keep=None):
    """One run, its lines said or noted -> status.  keep: a list that gets them; then a run that went well is only noted"""
    status, lines = run(cmd, limit)
    if keep is not None:
        keep += lines
    told(lines, status, keep is not None and status == 0, limit)
    return status


def told(lines, status, well, limit):
    """What a run said, into the summary or, where it went well and somebody else sums it up, only into the log"""
    steps = [l[2:] for l in lines if l.startswith("# ")]
    for l in lines:
        m = re.match(r"error: Xid (\d+)", l)
        if m:
            l += ": " + XID.get(int(m.group(1)), "see NVIDIA's list of Xid errors")
        (note if l.startswith("#") or well or (status == 0 and re.match("queue:|error:|free:", l)) else say)(l.lstrip("# "))
    if status is None or status < 0:
        say("stopped: no end within %d seconds, at: %s" % (limit, steps[-1] if steps else "the start"))
    note("status %s" % status)


def main(title, log, about, play, words, file=None, options=None):
    """A job: play(the build's folder) -> status; words: what a status means, for the summary's last line.  file: what
    the job is given a path to; then play(folder, path), and nothing else may compute on the GPU.
    options(parser): adds arguments; then they are play's last argument"""
    ap = argparse.ArgumentParser(description=about)
    if file:
        ap.add_argument("file", help=file)
    ap.add_argument("--logs", default=os.path.join(WHERE, "logs"), help="where the log goes")
    ap.add_argument("--build", default=os.path.join(WHERE, "build"), help="where the program is built")
    if options:
        options(ap)
    a = ap.parse_args()
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        print("This is for Linux on ARM64 (a DGX Spark), not for %s on %s." % (platform.system(), platform.machine()))
        return 2
    look.stoppable()
    t0 = time.time()
    say(title)
    missing = [t for t in ("as", "ld") if not shutil.which(t)] + [n for n in ("/dev/nvidiactl",) if not look.exists(n)]
    if missing:
        say("can't run here: there is no " + " and no ".join(missing))
        return 2
    look.driver()
    ml = look.apart("nvml")
    n, why = look.computing(ml)
    say("in use", "%d program(s) compute on the GPU now" % n if not why else "not said: " + why)
    if file and why:
        say("NVIDIA's library doesn't say whether another program computes on the GPU, so nothing is started.  Does nvidia-smi answer?")
        return 2
    if file and n:
        say("Another program computes on the GPU.  Stop it first (llama.cpp, vLLM; nvidia-smi lists it), then start this again.")
        return 2
    try:
        status = play(a.build, *([a.file] if file else []), *([a] if options else []))
    except look.Stopped:
        say("stopped from outside: what this job had started is stopped too")
        status = "stopped"
    say("")
    say(words.get(status, "NOT RUN TO THE END") + ", %.1f seconds" % (time.time() - t0))
    try:
        os.makedirs(a.logs, exist_ok=True)
        path = os.path.join(a.logs, "%s-%s.txt" % (log, time.strftime("%Y%m%d-%H%M%S")))
        with open(path, "w") as f:
            f.write("\n".join(look.LOG) + "\n")
        print("log: " + look.clean(path))
    except OSError as e:
        print("no log written: " + look.clean(e))
    return 0 if status == 0 else 1


def built(name, folder):
    """Builds NAME.s with the client -> the program, or None with the reason said"""
    program = os.path.join(folder, name)
    bad = build(CLIENT + [name + ".s"], program)
    if bad:
        say("the program could not be built:")
        for l in bad.splitlines()[:20]:
            say("  " + l)
        return None
    return program
