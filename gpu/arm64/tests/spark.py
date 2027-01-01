#!/usr/bin/env python3
"""spark.py -m MODEL.gguf ... --worker -- a DGX Spark for the tests of a worker, without one.

It takes tie-nv's arguments and is an engine to whoever starts it: TIE's Go server (TIE_ENGINE_PATH), or a test
that has a --gpu.  Behind it the program itself runs, built with the tests' way to the system
(gpu/spark/tests/sys_model.s; `spark.py --build` makes it, and names this script build/arm64/model/tie-gpu), against the model of NVIDIA's driver and of a
Spark's GPU (gpu/spark/tests/model.py, engine_test.py's Gpu), which looks at every request and every launch.

SPARK_GPU in the environment says what the GPU computes:

  made-up   (as if it weren't set) nothing: the last launch of a pass gets a token that hangs on the one before it
            and its place alone, never one of the first 1 or behind the 1,000th, and scores that are 1 there and 0
            elsewhere.  A pass takes milliseconds; the answers mean nothing
  emulated  every kernel, on the SASS emulator (engine_test.py emulator): the real numbers, some minutes a pass

SPARK_LAST_FIRST=1: of two launches that can run at the same time the other one goes first.  SPARK_TOUCH=FILE, emulated: it ends with a word
when two such launches touch the same memory and one of them writes it (engine_test.py, Gpu.apart).
SPARK_FREE: how many GiB of memory are free (100; 9.5 is a number, too).  SPARK_LOSE=N: the Nth pass's end is never written, as from a GPU
that hangs.  SPARK_WAIT=MS: a made-up pass takes so long.  It ends with the program's status, or with 99 and a line when the
model found something that a real driver or GPU would not take."""
import os
import signal
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FOLDER = os.environ.get("SPARK_BUILD", os.path.join(ROOT, "build", "arm64", "model"))
sys.path.insert(0, HERE)
import engine_test as E  # noqa: E402


class MadeUp:
    """What the argmax of a pass would have written, had the pass computed anything"""

    def __init__(self):
        self.names, self.wait = E.kernel_names(), float(os.environ.get("SPARK_WAIT", 0)) / 1000
        self.scores, self.rows = {}, os.environ.get("SPARK_ROWS")
        self.began, self.ran, self.first = None, [], None       # the graph at hand; how many tokens the running state has seen after each token of it
        self.layer, self.cached = False, []             # the guessing layer's launches; where its keys and values lie that somebody wrote

    def keys(self, m, l, name):
        """The guessing layer (gpu/arm64/draft_nv.inc) keeps the keys and values of a request, which nobody else may find: they are written here, and are zeros
        again when the next prompt is read, and at the end"""
        if name.startswith(("k_x_embed", "q35_k_embed")):   # a graph's first launch
            self.layer = False
            if l["grid"][1] > 1 or l["grid"][2] > 1:
                self.gone(m)
        self.layer |= name == "k_q4_hc_cat"
        if name == "k_x_rope35":
            keys, values = struct.unpack_from("<2Q", l["const"], 0x178)
            state, = struct.unpack_from("<Q", l["const"], 0x198)
            heads, stride = struct.unpack_from("<2I", l["const"], 0x1AC)
            if struct.unpack("<I", m.rd(state + 4, 4))[0] * 1024 >= stride:
                raise E.Wrong("a token at position %d, and the keys have room for %d" % (struct.unpack("<I", m.rd(state + 4, 4))[0], stride // 1024))
        if self.layer and name == "k_x_rope35":
            for va in (keys, values):
                for h in range(heads):
                    at = va + h * stride + 1024 * struct.unpack("<I", m.rd(state + 4, 4))[0]            # (256 values a position)
                    m.wr(at, b"\x5A" * 1024)
                    self.cached.append(at)

    def gone(self, m):
        left = [at for at in self.cached if any(m.rd(at, 1024))]
        if left:
            raise E.Wrong("%d of the %d keys and values that the guessing layer kept of a request are there after it" % (len(left), len(self.cached)))
        self.cached = []

    def state(self, m, l, name):
        """Qwen3.5's running states: the first layer's counts the tokens that it has seen, and the choice of a token hangs on it.  So a token that was guessed
        wrong and not taken back shows, and so does a request that begins with another one's state"""
        if m.began != self.began:
            self.began, self.ran, self.first = m.began, [], None
        if name in ("k_x_cstate35", "q35_k_conv4_l2_fused"):
            at, = struct.unpack_from("<Q", l["const"], 0x170)
            self.first = self.first or at
            if at == self.first:
                self.ran.append(struct.unpack("<I", m.rd(at, 4))[0] + struct.unpack_from("<I", l["const"], 0x1A0)[0])
                m.wr(at, struct.pack("<I", self.ran[-1]))
        if name in ("q35_k_vram_copy_128", "k_x_copy"):         # (a copy's beginning is enough)
            to, at, words = struct.unpack_from("<2QI", l["const"], 0x160)
            m.wr(to, bytes(m.rd(at, min(4 * words, 64))))

    def work(self, m, l):
        name = self.names[l["at"]]
        self.state(m, l, name)
        self.keys(m, l, name)
        if self.rows and name == "q35_k_vram_copy_128":     # (for a test: the n-gram table's rows, which the program itself reads and writes there)
            va, n = struct.unpack_from("<Q", l["const"], 0x168)[0], struct.unpack_from("<I", l["const"], 0x170)[0]
            with open(self.rows, "ab") as f:
                f.write(struct.pack("<I", 4 * n) + bytes(m.rd(va, 4 * n)))
        if name == "k_x_argmax_p1":                     # {scores, scratch, how many}
            va, scratch = struct.unpack_from("<2Q", l["const"], 0x160)
            self.scores[scratch] = va, struct.unpack_from("<I", l["const"], 0x170)[0]
        if name != "k_x_argmax_p2":
            return
        time.sleep(self.wait)
        at = struct.unpack_from("<Q", l["const"], 0x168)[0] + 8         # the state block's place for the token
        page = at & ~0x3FF                              # (a pass over several tokens has a block for each: draft_nv.inc)
        q35 = at - page != 8                            # (pack.s, pack_state: Qwen3.5's block has the rows before the place)
        token, start = struct.unpack("<II", m.rd(page, 8))
        rows = struct.unpack("<I", m.rd(page + (8 if q35 else 16), 4))[0]
        if rows > 1 or not token:                       # a prompt's chunk: the ids lie a page on (prog_nv.inc, S_IDS)
            token = struct.unpack("<I", m.rd((page & ~0xFFF) + 0x1000 + 4 * (rows - 1), 4))[0]
        va, n = self.scores[struct.unpack_from("<Q", l["const"], 0x160)[0]]
        seen = self.ran[(at & 0xFFF) >> 10] if self.ran else 0
        t = 1 + (31 * token + (7 * (start + rows - 1) + 13 * seen if token % 2 else 0)) % min(999, n - 1)      # (behind every second token always the same one, so that a guess can be right)
        m.wr(va, bytes(4 * n))
        m.wr(va + 4 * t, struct.pack("<f", 1.0))
        m.wr(at, struct.pack("<I", t))


def picks(work, path):
    """work, and into a file each token that an argmax chose, behind the number of scores that it had"""
    names, many = E.kernel_names(), {}
    open(path, "wb").close()

    def both(m, l):
        work(m, l)
        name = names[l["at"]]
        if name == "k_x_argmax_p1":
            many[struct.unpack_from("<Q", l["const"], 0x168)[0]] = struct.unpack_from("<I", l["const"], 0x170)[0]
        if name == "k_x_argmax_p2":
            scratch, state = struct.unpack_from("<2Q", l["const"], 0x160)
            with open(path, "ab") as f:
                f.write(struct.pack("<I", many[scratch]) + bytes(m.rd(state + 8, 4)))
    both.computes = getattr(work, "computes", False)
    return both


def patient(program):
    """Beside it a copy that waits for a pass as long as it takes, for the emulator (enc.s, g_run_ms)"""
    sys.path.append(os.path.join(ROOT, "tests", "exact", "gpu"))
    from test_packregs import Program
    p = Program(program)
    at = p.at(p.syms["g_run_ms"])
    assert struct.unpack_from("<Q", p.b, at)[0] == 30000
    with open(program + "-patient", "wb") as f:
        f.write(p.b[:at] + struct.pack("<Q", 10 ** 9) + p.b[at + 8:])
    os.chmod(program + "-patient", 0o755)


def build():
    os.environ["TOOL"] = E.TOOL
    patient(E.build(FOLDER)[0])
    name = os.path.join(FOLDER, "tie-gpu")              # (what the server knows a GPU's engine by: server/main.go, engineArgvModel)
    me = os.path.relpath(os.path.realpath(__file__), os.path.realpath(FOLDER))     # (not by its full path: a copy of the tree runs its own)
    if not os.path.islink(name) or os.readlink(name) != me:
        if os.path.lexists(name):
            os.remove(name)
        os.symlink(me, name)
    print(name)


def main():
    if sys.argv[1:] == ["--build"]:
        return build()
    with open(os.path.join(FOLDER, "src", "kernels120.bin"), "rb") as f:
        image = f.read()
    how = os.environ.get("SPARK_GPU", "made-up")
    if how not in ("made-up", "emulated"):
        sys.exit("spark.py: SPARK_GPU=%s?" % how)
    os.dup2(2, 9)                                       # (the emulator says how it gets on: not on the protocol's file)
    out, sys.stdout = os.dup(1), os.fdopen(9, "w")
    made = MadeUp()
    gpu = E.Gpu(image, E.emulator() if how == "emulated" else made.work)
    if os.environ.get("SPARK_PICKS"):
        gpu.work = picks(gpu.work, os.environ["SPARK_PICKS"])
    gpu.last_first = bool(os.environ.get("SPARK_LAST_FIRST"))
    if os.environ.get("SPARK_TOUCH"):
        gpu.touch = os.environ["SPARK_TOUCH"]
        open(gpu.touch, "wb").close()
    gpu.free_kib = int(float(os.environ.get("SPARK_FREE", 100)) * (1 << 20))
    lose = int(os.environ.get("SPARK_LOSE", 0))
    if lose:
        passes, launch = [0], gpu.launch

        def lost(va):
            passes[0] += 1
            if passes[0] != lose:
                launch(va)
        gpu.launch = lost
    a, b = os.pipe(), os.pipe()
    files = {198: a[1], 199: b[0], 200: gpu.mem.file.fileno(), 1: out}
    dies = __import__("ctypes").CDLL(None).prctl

    def child():
        dies(1, signal.SIGKILL)                         # (PR_SET_PDEATHSIG: whoever ends this program ends that one)
        got = {k: os.dup(v) for k, v in files.items()}
        for k, v in got.items():
            os.dup2(v, k)
    program = os.path.join(FOLDER, "tie-nv" + "-patient" * (how == "emulated"))
    p = subprocess.Popen(E.RUN + [program] + sys.argv[1:], preexec_fn=child, close_fds=False)
    os.close(a[1]), os.close(b[0])
    for f in (0, 1, out):                               # the program's alone from here on: whoever reads them sees their end
        os.close(f)
    for t in (lambda: gpu.serve(a[0], b[1]), gpu.watch, lambda: E.model.ends(p, gpu)):
        threading.Thread(target=t, daemon=True).start()
    while p.poll() is None:                             # (the patient program waits for a pass that will never end)
        if gpu.wrong and how == "emulated":
            time.sleep(1)
            p.kill()
        time.sleep(0.01)
    rc = p.wait()
    gpu.stop = True
    if how == "made-up" and not gpu.wrong and not rc and not lose:
        try:
            made.gone(gpu)
        except E.Wrong as e:
            gpu.wrong = str(e)
    if "SPARK_TAKEN" in os.environ:                     # (for a test: how many bytes it had of the driver)
        with open(os.environ["SPARK_TAKEN"], "w") as f:
            f.write(str(gpu.mem.next))
    if gpu.wrong:
        print("spark.py: a DGX Spark would not have taken this: %s" % gpu.wrong, flush=True)
        rc = 99
    os._exit(rc if rc >= 0 else 128 - rc)


if __name__ == "__main__":
    main()
