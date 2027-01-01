#!/usr/bin/env python3
"""odd_test.py TIE_GPU MODEL.gguf -- a request whose result is no number, or all of whose numbers are the same: is it that request, or the GPU?
(gpu/bm/prove.inc)  Without a GPU: TIE_GPU's logits are a test's model's, and file descriptor 9 says which are to be odd and for how
long (runtime/ops/null_model.inc nm_odd; scripts/gpu/test_odd.sh).  In exact and in fast mode, with one request at a time and four,
with a NaN, with numbers that are all the same, and where the GPU says that there is no token (a row before the head wasn't finite), whoever chooses the token (a temperature: the host), at the first token and at the fourth:

  request  one row alone is odd: that request ends with ERROR 15 (output_not_finite), and with the tokens before that row; the same
           worker answers the next one as it did before, and does so when it happens again within the minute
  GPU      every row from then on is odd: ERROR 15, and the worker ends by itself with status 6, for the server to start another one
  again    that one is told to prove itself (TIE_PROVE=1): it ends with status 78 and a line while the GPU is so, and starts where it isn't;
           a worker that isn't told so starts either way"""
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_slots_test as t  # noqa: E402

NOT_FINITE, WRONG, REFUSED, EVER = 15, 6, 78, 0xFFFFFFFF
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-400:]), flush=True)


class Worker(t.Worker):
    def __init__(self, prog, model, slots, mode, odd, **env):
        self.at = os.memfd_create("odd")
        self.say(*odd)
        self.p = subprocess.Popen(["sh", "-c", 'exec "$@" 9<&%d' % self.at, "sh", prog, "-m", model, "-c", "2048", "-t", "1", mode, "--slots", str(slots), "--worker"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=[self.at], env=dict(os.environ, **env))
        self.b, self.log = b"", []
        self.started = self.read(300)[0] == t.READY

    def say(self, kind, behind, rows):
        os.pwrite(self.at, struct.pack("<3I", kind, behind, rows), 0)

    def ask(self, ids, n, temp):
        got = {0: t.Got()}
        self.send(t.gen(0, ids, n, temp=temp))
        self.take(got, got[0].over)
        return got[0]

    def end(self):
        """-> its status, what it said; it is told to end if it doesn't by itself within two seconds"""
        try:
            self.p.wait(2)
        except subprocess.TimeoutExpired:
            self.p.stdin.close()
        status = self.p.wait(30)
        said = self.p.stderr.read().decode("latin1")
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            f.close()
        os.close(self.at)
        return status, said


def main():
    prog, model = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    ids, other = [1100 + i * 7 % 60 for i in range(40)], [1100 + i * 11 % 60 for i in range(33)]
    for mode in ("--exact", "--fast"):
        for slots in (1, 4):
            for kind, what in ((1, "a NaN"), (2, "all the same"), (3, "no token by the GPU's word")):
                for temp, who in ((0.0, "the GPU"), (0.8, "the host")):
                    name = "%s, %d at a time, %s, %s chooses" % (mode[2:], slots, what, who)
                    w = Worker(prog, model, slots, mode, (0, 0, 0))
                    whole, next_ = w.ask(ids, 12, temp), w.ask(other, 12, temp)
                    ends = []
                    for behind in (0, 3):
                        w.say(kind, behind, 1)
                        g = w.ask(ids, 12, temp)
                        after = w.ask(other, 12, temp)
                        ends.append(g.error == NOT_FINITE and g.ids == whole.ids[:behind] and after.done and after.ids == next_.ids)
                    status, said = w.end()
                    check("%s: one row: its request alone" % name, len(whole.ids) > 4 and all(ends) and status == 0, (ends, whole.ids, status, said))
                    w = Worker(prog, model, slots, mode, (kind, 2, EVER))
                    g = w.ask(ids, 12, temp)
                    status, said = w.end()
                    check("%s: every row: the worker ends" % name, g.error == NOT_FINITE and g.ids == whole.ids[:2] and status == WRONG and "computes wrongly" in said, (g.error, g.ids, status, said))
                name = "%s, %d at a time, %s" % (mode[2:], slots, what)
                for odd, env, starts in ((EVER, "1", False), (0, "1", True), (EVER, "", True)):
                    w = Worker(prog, model, slots, mode, (kind, 0, odd), **({"TIE_PROVE": env} if env else {}))
                    status, said = w.end()
                    check("%s: a new worker %s, the GPU %s: %s" % (name, "that is to prove itself" if env else "as any", "still so" if odd else "sound", "starts" if starts else "does not start"),
                          w.started == starts and status == (0 if starts else REFUSED) and (starts or "still computes wrongly" in said), (w.started, status, said))
    print("odd_test: " + ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
