#!/usr/bin/env python3
"""
wd_test.py -- the watchdog of the no-OS images (platform/watchdog.s and
watchdog.asm) under QEMU, with the echo engine, which hangs when it is asked
to:

  long     a step of 8 s that keeps counting, with watchdog=3: answered, no
           restart; then an idle machine is left alone for longer than that
  hang     "#hang", with watchdog=3: the console says so, the machine restarts,
           the next start says that and how often, /v1/internal/boot has it,
           and it serves again; a restart asked for by the owner starts the
           count anew
  busy     "#busy" with watchdog=1: counts for ever, stopped at 30 times as long
  limit    "#hang" after every start: the third restart in a row is the last
  off      watchdog=0: "#hang" stays
  one      one core: the console says that nothing watches
  bad      watchdog=2m: the default, with a note

With --model-efi and --model, the real engine:

  model    a prompt whose chunk takes longer than watchdog=1 (a slow machine,
           a large model): answered, no restart.  The layers count.

With --gpu-efi and --model, the no-OS GPU image without a GPU (scripts/gpu/bm.sh
null, built with BM_FAMFLAGS=-DNULL_HANG_AT=100):

  gpu      a kernel that never ends: as hang

With --measured-efi, the confidential VM image and swtpm as its TPM (x86):

  measured  "#hang": what the firmware and the image measure is the same after
            the watchdog's restart as before it, in every PCR
"""

import argparse
import http.client
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test  # noqa: E402

TOKEN = "wd-test"
CFG = "mode=server\ntoken=%s\nonexit=reboot\n" % TOKEN
FIRED = b"watchdog: the engine has made no step for "
AGAIN = b"watchdog: restarting the machine, restart in a row: "
SAID = b"watchdog: this machine was restarted because the engine stood still"
LISTEN = b"http: listening on "


class Fail(Exception):
    pass


def check(ok, what):
    if not ok:
        raise Fail(what)


class Box:
    def __init__(self, args, cfg, smp=2, model=None, tpm=False):
        self.port = bm_test.free_port()
        self.tpm = None
        if tpm:             # a TPM 2.0 that logs every command it gets
            self.dir = tempfile.mkdtemp(prefix="wd-tpm-")
            sock, self.tpm_log = os.path.join(self.dir, "sock"), os.path.join(self.dir, "log")
            self.tpm = subprocess.Popen(["swtpm", "socket", "--tpm2", "--tpmstate", "dir=" + self.dir,
                                         "--ctrl", "type=unixio,path=" + sock, "--log", "level=20,file=" + self.tpm_log])
            while not os.path.exists(sock) and self.tpm.poll() is None:
                time.sleep(0.1)
            args = argparse.Namespace(**vars(args))
            args.qemu += (" -chardev socket,id=tpm0,path=%s -tpmdev emulator,id=t0,chardev=tpm0"
                          " -device tpm-crb,tpmdev=t0" % sock)
            args.start = CFG.replace("token=%s\n" % TOKEN, "")     # (that image takes none from the file)
        if model:
            cfg += "model=model.bin\n"
        self.echo = not model
        self.m = bm_test.Machine(args, (args.start if tpm else CFG) + cfg, smp, model, args.machine, net_port=self.port, reboot=True,
                                 timeout=args.timeout)

    def close(self):
        self.m.close()
        if self.tpm:
            if self.tpm.poll() is None:
                self.tpm.kill()
            self.tpm.wait()
            shutil.rmtree(self.dir, ignore_errors=True)

    def extends(self):
        """What was put into the PCRs: a list of commands for each start of the TPM."""
        with open(self.tpm_log) as f:
            log = f.read()
        starts = []
        for block in re.findall(r"SWTPM_IO_Read: length \d+\n((?:[ \t]*(?:[0-9A-Fa-f]{2}[ \t]*)+\n)+)", log):
            c = bytes.fromhex("".join(block.split()))
            code = struct.unpack(">I", c[6:10])[0] if len(c) >= 12 else 0
            if code == 0x144:           # TPM2_Startup
                starts.append([])
            elif code == 0x182:         # TPM2_PCR_Extend
                starts[-1].append((struct.unpack(">I", c[10:14])[0], c[14:].hex()))
        return starts

    def request(self, method, path, body=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, body, {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def answer(self, text, n=50, timeout=60):
        s, b = self.request("POST", "/v1/chat/completions",
                            json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": n,
                                        "temperature": 0}), timeout)
        check(s == 200, "chat answered %d: %r" % (s, b[:200]))
        return json.loads(b)

    def chat(self, text, timeout=60):
        return self.answer(text, 50, timeout)["choices"][0]["message"]["content"]

    def hang(self, text="#hang"):
        """Sends it and does not wait for the answer that never comes."""
        def go():
            try:
                self.answer(text, 5000, 5)
            except (OSError, http.client.HTTPException):
                pass
        threading.Thread(target=go, daemon=True).start()

    def count(self, marker, n, seconds):
        """Waits until the console has shown the marker n times."""
        end = time.time() + seconds
        while time.time() < end:
            s = self.m.serial()
            if s.count(marker) >= n and b"\n" in s[s.rfind(marker):]:
                return s
            if self.m.proc.poll() is not None:
                break
            time.sleep(0.2)
        raise Fail("the console never showed %r %d times:\n%s" %
                   (marker, n, self.m.serial().decode("latin1")[-3000:]))

    def serving(self, n):
        """The n-th start listens, and answers."""
        self.count(LISTEN, n, self.m.timeout)
        end = time.time() + 60
        while True:
            try:
                if self.echo:
                    check(self.chat("hello") == "HELLO", "a wrong answer after start %d" % n)
                else:
                    self.answer("hello", 2)
                return
            except (OSError, http.client.HTTPException):
                if time.time() > end:
                    raise Fail("no answer after start %d" % n)
                time.sleep(0.5)

    def boot(self):
        s, b = self.request("GET", "/v1/internal/boot")
        check(s == 200, "/v1/internal/boot answered %d" % s)
        return json.loads(b)["watchdog"]


def t_long(b):
    b.serving(1)
    check(b"watchdog: the machine restarts when the engine stands still for 3 s" in b.m.serial(), "no line at the start")
    t = time.time()
    check(b.chat("#long") == "#LONG", "a wrong answer to the long step")
    check(time.time() - t > 6, "the long step was not long")
    time.sleep(8)
    check(b.chat("idle") == "IDLE", "a wrong answer after a pause")
    check(FIRED not in b.m.serial(), "it fired without a hang")
    w = b.boot()
    check(w == {"seconds": 3, "restarts_in_a_row": 0, "restarted_at": 0, "served_s": 0}, "boot says %r" % w)


def t_hang(b):
    b.serving(1)
    t = time.time()
    b.hang()
    s = b.count(AGAIN, 1, 60)
    took = time.time() - t
    check(2.5 < took < 20, "fired after %.1f s" % took)
    check(re.search(re.escape(FIRED) + rb"[3-5] s\r?\n", s), "it said another time")
    b.serving(2)
    s = b.m.serial()
    year = time.strftime("%Y", time.gmtime()).encode()
    check(re.search(re.escape(SAID) + b" on " + year + rb"-\d\d-\d\d at \d\d:\d\d:\d\d UTC; restarts in a row: 1\r?\n", s),
          "the second start did not say why: %s" % s[-1500:].decode("latin1"))
    w = b.boot()
    check(w["restarts_in_a_row"] == 1 and abs(w["restarted_at"] - time.time()) < 600 and w["served_s"] < 600,
          "boot says %r" % w)
    b.request("POST", "/v1/internal/reboot")
    b.serving(3)
    check(b.boot()["restarts_in_a_row"] == 0, "the owner's restart did not start the count anew")


def t_busy(b):
    b.serving(1)
    t = time.time()
    b.hang("#busy")
    b.count(AGAIN, 1, 90)
    check(time.time() - t > 25, "it fired while the engine still counted")
    b.serving(2)


def t_limit(b):
    for n in (1, 2, 3):
        b.serving(n)
        b.hang()
        s = b.count(AGAIN, n, 60)
        check(re.search(re.escape(AGAIN) + (b"%d" % n) + rb"\r?\n", s), "restart %d has another number" % n)
    b.serving(4)
    b.hang()
    b.count(b"watchdog: not restarted: it was already restarted 3 times in a row", 1, 60)
    time.sleep(12)
    s = b.m.serial()
    check(s.count(LISTEN) == 4 and s.count(b"watchdog: not restarted") == 1, "it went on after the limit")


def t_off(b):
    b.serving(1)
    check(b"watchdog: off (watchdog=0)" in b.m.serial(), "no line at the start")
    check(b.boot()["seconds"] == 0, "boot does not say off")
    b.hang()
    time.sleep(12)
    s = b.m.serial()
    check(FIRED not in s and s.count(LISTEN) == 1, "it fired although it is off")


def t_one(b):
    b.serving(1)
    check(b"watchdog: off: this machine has one core" in b.m.serial(), "no line at the start")


def t_bad(b):
    b.serving(1)
    s = b.m.serial()
    check(b"watchdog: watchdog= in LLM.CFG is not 0 to 86400" in s and b"stands still for 120 s" in s,
          "no note about the setting")


def t_model(b):
    b.serving(1)
    t = time.time()
    used = b.answer("word " * 20, 8, 600)["usage"]
    print("     %d prompt tokens, %d tokens in %.0f s" % (used["prompt_tokens"], used["completion_tokens"], time.time() - t))
    check(FIRED not in b.m.serial(), "it fired without a hang")


def t_measured(b):
    b.serving(1)
    b.hang()
    b.count(AGAIN, 1, 60)
    b.serving(2)
    check(b.boot()["restarts_in_a_row"] == 1, "the second start does not say why")
    s = b.extends()
    check(len(s) == 2 and len(s[0]) > 5 and {0, 4, 15} <= {p for p, _ in s[0]}, "the TPM saw %r" % [len(x) for x in s])
    check(s[0] == s[1], "the measurements differ:\n%r\n%r" % ([x for x in s[0] if x not in s[1]], [x for x in s[1] if x not in s[0]]))
    print("     %d measurements in PCRs %s, the same both times" % (len(s[0]), sorted({p for p, _ in s[0]})))


CASES = [("long", t_long, "watchdog=3\n", 2), ("hang", t_hang, "watchdog=3\n", 2), ("busy", t_busy, "watchdog=1\n", 2),
         ("limit", t_limit, "watchdog=2\n", 4), ("off", t_off, "watchdog=0\n", 2), ("one", t_one, "", 1),
         ("bad", t_bad, "watchdog=2m\n", 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", help="the echo engine's image")
    ap.add_argument("--model-efi", help="the real engine's image")
    ap.add_argument("--gpu-efi", help="the GPU image without a GPU")
    ap.add_argument("--measured-efi", help="the confidential VM image with the echo engine")
    ap.add_argument("--model", help="a model file for these two")
    ap.add_argument("--arch", choices=("a64", "x86"), default="a64")
    ap.add_argument("--fw")
    ap.add_argument("--machine", default="virt", help="aarch64: QEMU's machine; virt,virtualization=on starts at EL2")
    ap.add_argument("--qemu", help="default qemu-system-aarch64, or qemu-system-x86_64 with --arch x86")
    ap.add_argument("--mem")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args()
    fails = 0
    args.mem = args.mem or "1G"
    args.qemu = args.qemu or ("qemu-system-x86_64" if args.arch == "x86" else "qemu-system-aarch64")
    cases = [c + (args.efi, None) for c in CASES if args.efi]
    if args.model_efi:
        cases.append(("model", t_model, "watchdog=1\n", 2, args.model_efi, args.model))
    if args.gpu_efi:
        cases.append(("gpu", t_hang, "watchdog=3\n", 2, args.gpu_efi, args.model))
    if args.measured_efi:
        cases.append(("measured", t_measured, "watchdog=3\n", 2, args.measured_efi, None))
    for name, fn, cfg, smp, efi, model in cases:
        if args.cases and name not in args.cases:
            continue
        args.efi = efi
        b = Box(args, cfg, smp, model, name == "measured")
        try:
            fn(b)
            print("ok   " + name)
        except (Fail, RuntimeError, OSError, http.client.HTTPException) as e:
            print("FAIL %s: %s\n--- console\n%s" % (name, e, b.m.serial().decode("latin1")[-2500:]))
            fails += 1
        finally:
            b.close()
        sys.stdout.flush()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
