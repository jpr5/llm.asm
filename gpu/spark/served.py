"""served.py -- the engine as TIE's server starts it (--worker), for the jobs that ask it in that way: every frame of its answers is kept, and it is
ended when it takes longer than its time."""
import os
import struct
import subprocess
import sys
import tempfile
import threading

import ask

sys.path.append(os.path.join(ask.ROOT, "tests", "guess"))
import bench    # noqa: E402

TOKENS, RESET, LOGPROBS, OWNER = 1, 1, 8, 128          # (a segment of ids; a request's flags: aarch64/DESIGN.md)


class Engine(bench.Engine):
    def __init__(self, program, path, args, limit):
        self.said = tempfile.TemporaryFile()
        self.p = subprocess.Popen([program, "-m", path, "--worker", "-c", str(ask.CONTEXT), "--slots", "1", *args],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.said, start_new_session=True)
        self.late = threading.Timer(limit, self.p.kill)
        self.late.daemon = True
        self.late.start()

    def ready(self):
        if self.read()[0] != bench.READY:
            raise SystemExit("the engine did not start")

    def tokens(self, ids, most, owner, top=20):
        """A prompt of ids for OWNER (32 bytes: what is kept is that one's) -> its frames, DONE's times left out; how many of its tokens were kept"""
        p = struct.pack("<IIffQII", RESET | LOGPROBS | OWNER, most, 0.0, 0.95, 0, 1, top) + struct.pack("<II", TOKENS, len(ids)) + struct.pack("<%dI" % len(ids), *ids) + owner
        self.p.stdin.write(struct.pack("<IBBH", len(p), 1, bench.GEN, 0) + p)
        self.p.stdin.flush()
        out = []
        while True:
            t, _, p = self.read()
            if t == bench.ERROR:
                raise SystemExit("the engine's error %d" % struct.unpack_from("<I", p))
            if t == bench.DONE:
                return out, struct.unpack("<%dI" % (len(p) // 4), p)[10]
            out.append((t, p))

    def end(self):
        """-> its status and what it said"""
        try:
            self.close()
        except BrokenPipeError:
            self.p.wait()
        finally:
            self.late.cancel()
            if self.p.poll() is None:
                self.p.kill()
        self.said.seek(0)
        return self.p.returncode, self.said.read().decode("utf-8", "replace").splitlines()
