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
  ends     "#ends": the engine's program has ended.  That request and every later
           one ends with an error, /readyz says 503, the machine restarts and
           serves again; the fourth time in a row it stays, and says so once
  endsone  the same on one core, where nothing else watches: it restarts
  endsoff  the same with watchdog=0: no restart, an error for each, /readyz 503

With --model-efi and --model, the real engine:

  model    a prompt whose chunk takes longer than watchdog=1 (a slow machine,
           a large model): answered, no restart.  The layers count.
  refused  (--gguf) a token whose embedding is infinite: the image doesn't start, and says which tensor it is.  The next
           two take that file all the same (engine_args=--any-weights)
  finite   a token whose embedding is infinite: the request that reads
           it ends with the error of docs/EXACT.md, streamed or not; the one
           beside it and those after it get their answers, and no restart
  damaged  the same file with a row of the LM head that gives a NaN: the first
           request ends with that error, a known prompt is wrong too, so the
           engine ends and the machine restarts; the engine proves itself then,
           is wrong again, and the machine stops with that on the console
  pooled   (--tabled) a table of n-gram rows without a finite number, whose rows the engine's other threads read: they
           end the engine.  An error for that request, the machine restarts, the known prompt ends the engine again, and the
           machine stops with that on the console

With --gpu-efi and --model, the no-OS GPU image without a GPU (scripts/gpu/bm.sh
null, built with BM_FAMFLAGS=-DNULL_HANG_AT=100):

  gpu      a kernel that never ends: as hang

With --lost-efi and --model, the same image built with -DNULL_LOST_AT=100 in its place:

  lost     a wait for the GPU that runs out of time: that request and every
           later one ends with an error, the machine restarts and serves again
  lostoff  the same with watchdog=0: no restart, and an error for each

With --wrong-efi and --model, the same image, whose GPU gives no numbers from some token on (scripts/gpu/hang.sh odd):

  wrong    that request ends with an error, a prompt that is known to be sound gives no numbers either: the console says so, and
           the rest is as with lost
  wrongoff the same with watchdog=0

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
CFG = "mode=server\napi_key=%s\nonexit=reboot\n" % TOKEN
FIRED = b"watchdog: the engine has made no step for "
AGAIN = b"watchdog: restarting the machine, restart in a row: "
SAID = b"watchdog: this machine was restarted because the engine stood still, or was lost"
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
            args.start = CFG.replace("api_key=%s\n" % TOKEN, "")     # (that image takes none from the file)
        if model:
            cfg += "model_path=model.bin\n"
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


LOST = b"watchdog: the GPU did not say in time that its work is over"
WRONG = b"watchdog: the GPU computes wrongly"


def refused(b, n=200):
    s, t = b.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": n, "temperature": 0}))
    return s


def until_lost(b):
    for _ in range(100):
        s = refused(b)
        if s != 200:
            check(s == 500, "the request that lost the GPU: status %d" % s)
            return
    raise Fail("no request ended with an error")


def stays(b, seconds):
    """A lost engine whose machine isn't restarted: each request gets an error, and a load balancer is told."""
    for _ in range(seconds):
        check(refused(b) == 500, "an answer after the engine was lost")
        s, t = b.request("GET", "/readyz")
        check(s == 503 and t.startswith(b"not ready"), "/readyz says %d %r" % (s, t))
        check(b.request("GET", "/healthz")[0] == 200, "/healthz does not answer")
        time.sleep(1)


def lost(b, n, line, lose):
    """The n-th start loses its engine: said once, an error for each request, the restart, and why."""
    lose(b)
    b.count(line, n, 5)
    try:
        check(b.request("GET", "/readyz")[0] == 503, "/readyz does not say that the engine is lost")
        for _ in range(3):
            check(refused(b) != 200, "an answer after the engine was lost")
    except (OSError, http.client.HTTPException):    # (it restarts)
        pass
    s = b.count(AGAIN, n, 20)
    check(FIRED not in s, "the console says that the engine stood still")


def said(b, n):
    line, end = re.compile(re.escape(SAID) + b" on .*; restarts in a row: %d\r?\n" % n), time.time() + 20      # (behind "listening on")
    while not line.search(b.m.serial()) and time.time() < end:
        time.sleep(0.2)
    check(line.search(b.m.serial()), "start %d did not say why" % (n + 1))
    check(b.boot()["restarts_in_a_row"] == n, "boot does not count it")


def t_lost(b, line=LOST):
    b.serving(1)
    lost(b, 1, line, until_lost)
    b.serving(2)
    said(b, 1)
    check(refused(b, 2) == 200, "no answer after the restart")    # (few passes: the 100th since that start is lost again)


def t_wrong(b):
    t_lost(b, WRONG)


def t_lostoff(b, line=LOST):
    b.serving(1)
    until_lost(b)
    b.count(line, 1, 5)
    b.count(b"watchdog: not restarted: watchdog=0", 1, 5)
    stays(b, 5)
    check(AGAIN not in b.m.serial(), "it restarted")


def t_wrongoff(b):
    t_lostoff(b, WRONG)


ENDED = b"watchdog: the engine has ended"


def ends(b):
    s, t = b.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "#ends"}]}))
    check(s == 500, "the request that the engine ended under: %d %r" % (s, t))


def t_ends(b):
    for n in (1, 2, 3):
        b.serving(n)
        lost(b, n, ENDED, ends)
        b.count(LISTEN, n + 1, b.m.timeout)
        said(b, n)
    b.serving(4)
    ends(b)
    b.count(b"watchdog: not restarted: it was already restarted 3 times in a row", 1, 20)
    stays(b, 5)
    s = b.m.serial()
    check(s.count(LISTEN) == 4 and s.count(b"watchdog: not restarted") == 1 and s.count(ENDED) == 4, "it went on after the limit, or says it again and again")


def t_endsone(b):
    b.serving(1)
    lost(b, 1, ENDED, ends)
    b.serving(2)
    said(b, 1)


def t_endsoff(b):
    b.serving(1)
    ends(b)
    b.count(b"watchdog: not restarted: watchdog=0", 1, 5)
    stays(b, 5)
    check(AGAIN not in b.m.serial() and b.m.serial().count(ENDED) == 1, "it restarted, or says it again and again")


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
    check(b"watchdog: off (set to 0)" in b.m.serial(), "no line at the start")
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


POISON = 77             # the token whose embedding is infinite; a bias picks it, and the pass that reads it has no answer


def poisoned(path, out, every):
    """The file at `path` (its embedding Q8_0) with that embedding; every: with an LM head that has a NaN for every prompt."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tests/exact"))
    import finite_test      # (needs numpy)
    with open(path, "rb") as f:
        blob = finite_test.with_rows(f.read(), **({"head": finite_test.np.zeros(1 << 16)} if every else {"emb": POISON}))
    with open(out, "wb") as f:
        f.write(blob)


def t_refused(b):
    b.count(b"token_embd.weight has a number that is not finite: the file is damaged", 1, b.m.timeout)
    time.sleep(5)
    check(LISTEN not in b.m.serial(), "it serves all the same")


def t_finite(b):
    b.serving(1)

    def body(**kw):
        return json.dumps(dict({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 12, "temperature": 0}, **kw))

    def ask(**kw):
        return b.request("POST", "/v1/chat/completions", body(**kw))

    def words():
        s, t = ask()
        check(s == 200, "an ordinary request: %d %r" % (s, t))
        return json.loads(t)["choices"]

    want, bad = words(), {"logit_bias": {str(POISON): 100}}
    for n in range(3):
        s, t = ask(**bad)
        check(s == 500 and json.loads(t)["error"]["code"] == "output_not_finite", "a result that is not finite: %d %r" % (s, t))
        s, t = ask(stream=True, **bad)
        check(b"output_not_finite" in t and b'"finish_reason":"' not in t, "the same, streamed: %d %r" % (s, t))
        beside = threading.Thread(target=ask, kwargs=bad)
        beside.start()
        check(words() == want, "the request beside it or after it has another answer")
        beside.join()
    check(b.request("GET", "/readyz")[0] == 200, "/readyz does not say ready")
    check(ENDED not in b.m.serial() and b.m.serial().count(LISTEN) == 1, "it restarted")


def t_damaged(b):
    b.count(LISTEN, 1, b.m.timeout)
    s, t = b.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hello"}]}))
    check(s == 500 and json.loads(t)["error"]["code"] == "output_not_finite", "a result that is not finite: %d %r" % (s, t))
    b.count(b"error: a known prompt gives no finite result either", 1, 30)
    b.count(ENDED, 1, 10)
    b.count(AGAIN, 1, 20)
    b.count(b"error: a known prompt gives no finite result right after a new start", 1, b.m.timeout)
    time.sleep(15)
    s = b.m.serial()
    check(s.count(LISTEN) == 1 and s.count(AGAIN) == 1, "it went on")


def tabled(path, out):
    """The file at `path`, every byte of its table of n-gram rows 0xFF."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tests/exact"))
    import steps_test       # (needs numpy)
    with open(path, "rb") as f:
        head, tens = steps_test.parse(f.read())
    tens = [(n, d, t, b"\xff" * len(x) if n == "per_layer_token_embd.weight" else x) for n, d, t, x in tens]
    with open(out, "wb") as f:
        f.write(steps_test.emit(head, tens))


def t_pooled(b):
    why = b"error: the PLE table has a row with a number that is not finite: the file is damaged"
    b.count(LISTEN, 1, b.m.timeout)
    lost(b, 1, ENDED, lambda b: check(refused(b) == 500, "an answer from rows that are not finite"))
    check(why in b.m.serial(), "the console doesn't say why")
    b.count(why, 1 + b.m.serial().count(why), b.m.timeout)      # the known prompt after the restart reads such rows, too
    time.sleep(10)
    s = b.m.serial()
    check(s.count(LISTEN) == 1 and s.count(AGAIN) == 1, "it went on")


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
         ("bad", t_bad, "watchdog=2m\n", 2), ("ends", t_ends, "watchdog=60\n", 2), ("endsone", t_endsone, "watchdog=60\n", 1),
         ("endsoff", t_endsoff, "watchdog=0\n", 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", help="the echo engine's image")
    ap.add_argument("--model-efi", help="the real engine's image")
    ap.add_argument("--gguf", help="and a GGUF file of Qwen3 with a Q8_0 embedding")
    ap.add_argument("--tabled", help="and a GGUF file of DeepSeek V4.1 with its table of n-gram rows inside")
    ap.add_argument("--gpu-efi", help="the GPU image without a GPU")
    ap.add_argument("--lost-efi", help="the GPU image without a GPU, one of whose waits runs out of time")
    ap.add_argument("--wrong-efi", help="the GPU image without a GPU, whose logits are no numbers from some token on")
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
    if args.gguf:
        cases += [("refused", t_refused, "onexit=halt\n", 2, args.model_efi, args.gguf), ("finite", t_finite, "engine_args=--any-weights\n", 2, args.model_efi, args.gguf), ("damaged", t_damaged, "onexit=halt\nengine_args=--any-weights\n", 2, args.model_efi, args.gguf)]
    if args.tabled:
        cases.append(("pooled", t_pooled, "onexit=halt\n", 4, args.model_efi, args.tabled))
    if args.gpu_efi:
        cases.append(("gpu", t_hang, "watchdog=3\n", 2, args.gpu_efi, args.model))
    if args.lost_efi:
        cases += [("lost", t_lost, "watchdog=60\n", 2, args.lost_efi, args.model), ("lostoff", t_lostoff, "watchdog=0\n", 2, args.lost_efi, args.model)]
    if args.wrong_efi:
        cases += [("wrong", t_wrong, "watchdog=60\n", 2, args.wrong_efi, args.model), ("wrongoff", t_wrongoff, "watchdog=0\n", 2, args.wrong_efi, args.model)]
    if args.measured_efi:
        cases.append(("measured", t_measured, "watchdog=3\n", 2, args.measured_efi, None))
    for name, fn, cfg, smp, efi, model in cases:
        if args.cases and name not in args.cases:
            continue
        args.efi, tmp = efi, None
        if model and model in (args.gguf, args.tabled):
            tmp = tempfile.mkdtemp(prefix="wd-finite-")
            if name == "pooled":
                tabled(model, os.path.join(tmp, "model.gguf"))
            else:
                poisoned(model, os.path.join(tmp, "model.gguf"), name == "damaged")
            model = os.path.join(tmp, "model.gguf")
        b = Box(args, cfg, smp, model, name == "measured")
        try:
            fn(b)
            print("ok   " + name)
        except (Fail, RuntimeError, OSError, http.client.HTTPException) as e:
            print("FAIL %s: %s\n--- console\n%s" % (name, e, b.m.serial().decode("latin1")[-2500:]))
            fails += 1
        finally:
            b.close()
            if tmp:
                shutil.rmtree(tmp)
        sys.stdout.flush()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
