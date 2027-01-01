#!/usr/bin/env python3
"""fail_test.py --elf TOPS_ELF [--server SERVER --gpu TIE_GPU] [--efi BOOTX64.EFI] MODEL.gguf ...

A request the GPU cannot compute ends in an error, never in an answer, without a GPU (scripts/gpu/test_fail.sh).
TIE_GPU and BOOTX64.EFI are the null family's, whose engine runs every graph and computes nothing. Copies of them get
a fault in the op runtime inside (TOPS_ELF has its symbols):

  kernel  the pack has none of its kernels for several tokens at once, so no prompt has a graph
  time    the graph that starts at one position of the context never ends, as on a GPU that hangs

Per model and mode through TIE's Go server, and with --efi through the no-OS image's own API under QEMU:

  error   status 500 with a code, no answer in it; a stream ends in the same error, after the tokens that came before,
          with no finish_reason; no receipt; sampled or not; when a chunk in the middle of a prompt failed too
  scores  /v1/decide, the server's alone: the same error, no score
  after   the next request that the engine can compute is answered: by the same engine where a kernel is missing, and by a
          new one after a graph that never ended, which may still be at it (the server starts it; an image restarts)
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "gpu", "vfio"), os.path.join(ROOT, "aarch64", "baremetal", "tests")]
from receipt_test import Server, U  # noqa: E402

OP_QUANT, PE_BCLASS, PB_MANY, PE_SIZE = 9, 80, 2, 96   # gpu/bm/runtime/ops/ops.inc
AT = 140                                # the position whose graph never ends, and one in the middle of a long prompt
CHUNK = 512                             # (in models with a context of 2,048 alone)


class Fault:
    """copies of a program with an op runtime inside, broken"""

    def __init__(self, elf, prog):
        self.sym = {}
        for line in subprocess.run(["nm", "--defined-only", elf], capture_output=True, text=True, check=True).stdout.splitlines():
            va, _, name = line.split()
            self.sym.setdefault(name, int(va, 16))
        with open(prog, "rb") as f:
            self.prog = f.read()
        b = open(elf, "rb").read()              # its code and data, as they are in the program
        off, n = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
        seg = [struct.unpack_from("<IIQQQQ", b, off + 56 * i) for i in range(n)]
        self.seg = [(v, fs, b[o:o + fs]) for t, _, o, v, _, fs in seg if t == 1 and fs]

    def find(self, name, size):
        va = self.sym[name]
        v, _, data = next(s for s in self.seg if s[0] <= va < s[0] + s[1])
        want = data[va - v:va - v + size]
        assert self.prog.count(want) == 1, "%s: %d times in the program" % (name, self.prog.count(want))
        return self.prog.index(want)

    def write(self, out, patches):
        b = bytearray(self.prog)
        for at, new in patches:
            b[at:at + len(new)] = new
        with open(out, "wb") as f:
            f.write(b)
        os.chmod(out, 0o755)
        return out

    def kernel(self, out):
        s, e = self.sym["pack_table"], self.sym["pack_table_end"]
        v, _, data = next(x for x in self.seg if x[0] <= s < x[0] + x[1])
        rows = [data[a - v:a - v + PE_SIZE] for a in range(s, e, PE_SIZE)]
        first = self.table(rows)
        gone = [i for i, r in enumerate(rows) if struct.unpack_from("<I", r)[0] != OP_QUANT and struct.unpack_from("<I", r, PE_BCLASS)[0] == PB_MANY]
        assert gone
        return self.write(out, [(first + i * PE_SIZE + PE_BCLASS, bytes(4)) for i in gone])

    def table(self, rows):
        """the pack's table in the program: its rows but for their addresses, which were moved"""
        fixed = [r[:24] + r[32:48] for r in rows]
        for m in re.finditer(re.escape(rows[0][:24]), self.prog):
            at = m.start()
            if all(self.prog[at + i * PE_SIZE:at + i * PE_SIZE + 24] + self.prog[at + i * PE_SIZE + 32:at + i * PE_SIZE + 48] == f
                   for i, f in enumerate(fixed)):
                return at
        raise AssertionError("no kernel table in the program")

    def time(self, out, pos):
        run, cave, go, g_pos = (self.sym[x] for x in ("ops_run", "lo_commit", "enc_run", "g_pos"))
        # ops_run: jmp cave;  cave (a call the server's engine never makes): cmp dword [g_pos],pos; jne enc_run; no
        code = b"\x81\x3d" + struct.pack("<iI", g_pos - (cave + 10), pos) + b"\x0f\x85" + struct.pack("<i", go - (cave + 16)) + b"\x31\xc0\xc3"
        assert cave + len(code) <= self.sym["lo_commit.r"] + 1
        at = self.find("lo_commit", 256)
        return self.write(out, [(at + run - cave, b"\xe9" + struct.pack("<i", cave - (run + 5))), (at, code)])


def post(url, q):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(q).encode()), timeout=300) as f:
            return f.status, f.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def context(model):
    with open(model, "rb") as f:
        b = f.read(1 << 16)
    return struct.unpack_from("<I", b, b.index(b".context_length") + 19)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", required=True, type=os.path.abspath)
    for o in ("--server", "--gpu", "--efi"):
        ap.add_argument(o, type=os.path.abspath)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    def failed(what, ask, body, tokens=None, streams=(False, True)):
        for stream in streams:
            info = ""
            s, t = ask(dict(body, stream=stream))
            ok = '"code":"engine_error"' in t and '"finish_reason":"' not in t and '"receipt":{' not in t
            if stream and s == 200:             # (an error before the first token may still have its own status)
                text = "".join(c["delta"].get("content", "") for e in t.split("\n\n") if e.startswith("data: {")
                               for c in json.loads(e[6:]).get("choices", []))
                ok = ok and (tokens is None or bool(text) == tokens)
                info = "after %d characters" % len(text)
            else:
                ok = ok and s == 500 and '"choices"' not in t
            check("%s%s" % (what, ", streamed" if stream else ""), ok, info if ok else "%d %s" % (s, t[-400:]))

    def answered(what, ask, body):
        s, t = ask(body)
        check(what, s == 200 and '"finish_reason":"' in t, "" if s == 200 else "%d %s" % (s, t[:300]))

    short, long = [U("Hi")], [U("1234567890" * 120)]
    greedy = {"messages": short, "temperature": 0, "seed": 1}
    drawn = dict(greedy, temperature=0.9)

    def scored(what, ask, good):
        s, t = ask({"input": "Is it on?", "questions": [{"type": "bool"}]}, "/v1/decide")
        ok = s == 200 and '"decisions"' in t if good else s == 500 and '"code":"engine_error"' in t and '"decisions"' not in t
        check("%s: a decision" % what, ok, "" if ok else "%d %s" % (s, t[:300]))

    def cases(name, kind, rcpt, ask, model):
        ctx, server = context(model), "no-OS" not in name
        text = None if "q35" in model else True     # (what this file draws is no text)
        more = {"receipt": True} if rcpt else {}
        if kind == "kernel":
            failed(name + ": no kernel for the prompt", ask, dict(greedy, max_tokens=4, **more), False)
            failed(name + ": no kernel for the prompt, sampled", ask, dict(drawn, max_tokens=4, **more), False)
            if server:
                scored(name + ": no kernel for the prompt", ask, False)
        elif kind == "time":
            answered(name + ": an answer that ends before", ask, dict(greedy, max_tokens=2, **more))
            # (once: no kernel of the null family's writes a token, so the one that ended this turn stays)
            if "synth-gr" not in model:         # (its token 0, the null family's only one, ends the answer)
                failed(name + ": a token's graph never ends", ask, dict(greedy, max_tokens=200, **more), streams=(False,))
            failed(name + ": a token's graph never ends, sampled", ask, dict(drawn, max_tokens=200, **more), text)
            answered(name + ": the next answer", ask, dict(greedy, max_tokens=2, **more))
            if server:
                scored(name + ": the next request", ask, True)
        elif ctx == 2048:
            failed(name + ": a chunk inside the prompt never ends", ask, dict(greedy, messages=long, max_tokens=4, **more), False)
            answered(name + ": the next answer", ask, dict(greedy, max_tokens=2, **more))

    with tempfile.TemporaryDirectory() as td:
        build = os.path.join(td, "BUILD.JSON")
        with open(build, "w") as f:
            json.dump({"engine": {"version": "1.2.3", "revision": "abc"}}, f)

        def copies(prog, name):
            f = Fault(a.elf, prog)
            return [("kernel", f.kernel(os.path.join(td, name + "-kernel"))), ("time", f.time(os.path.join(td, name + "-time"), AT)),
                    ("chunk", f.time(os.path.join(td, name + "-chunk"), CHUNK))]
        progs = copies(a.gpu, "tie-gpu") if a.gpu else []
        for m in a.models if a.gpu else []:
            for mode in ("--exact", "--fast"):
                for kind, prog in progs:
                    try:
                        s = Server(a.server, prog, m, mode, build)
                    except SystemExit as e:             # exact mode is for some models alone; experts need the kernels at the start
                        why = str(e).rstrip().split("not starting: ")[-1]
                        none = mode == "--exact" and kind == "kernel" and "exact mode" in why
                        check("%s %s: %s: does not start" % (os.path.basename(m), mode[2:], kind),
                              none or kind == "kernel" and "no kernel for one of its operations" in why, why)
                        if none:
                            break
                        continue
                    try:
                        def ask(q, path="/v1/chat/completions"):
                            time.sleep(0.3)             # (a request that comes while the old one ends gets an error, too)
                            end = time.monotonic() + 120
                            while time.monotonic() < end:       # (a new engine is starting)
                                log = os.pread(s.log.fileno(), 1 << 26, 0)
                                try:
                                    if log.count(b"this worker ends") > log.count(b"restarting engine"):
                                        raise OSError
                                    urllib.request.urlopen(s.url + "/readyz", timeout=5).close()
                                    break
                                except OSError:
                                    time.sleep(0.1)
                            return post(s.url + path, q)
                        cases("%s %s" % (os.path.basename(m), mode[2:]), kind, mode == "--exact", ask, m)
                        s.log.seek(0)
                        log = s.log.read()
                        new = b"restarting" in log
                        if kind == "kernel":
                            check("%s %s: %s: one engine" % (os.path.basename(m), mode[2:], kind), not new)
                        elif kind == "time" or context(m) == 2048:
                            check("%s %s: %s: a new engine" % (os.path.basename(m), mode[2:], kind), new and b"this worker ends" in log)
                    finally:
                        s.close()
        if a.efi:
            import bm_test
            args = types.SimpleNamespace(arch="x86", efi=None, qemu=None, fw=None, run=None, mem="4G", timeout=400, linux=None)
            bm_test.fix_arch_args(args)
            for kind, args.efi in copies(a.efi, "image"):
                port, m = bm_test.free_port(), next(m for m in a.models if kind != "chunk" or context(m) == 2048)
                vm = bm_test.Machine(args, "mode=server\nmodel_path=model.bin\nport=8080\nmodel_name=m\nengine_args=--exact\n", 1, m, "virt", net_port=port, reboot=True)
                try:
                    vm.wait_for(b"http: listening")

                    def ask(q, path="/v1/chat/completions"):
                        for _ in range(4000):           # (the machine is restarting)
                            c = vm.serial()
                            if c.count(b"http: listening") > c.count(b"watchdog: the GPU did not say in time"):
                                break
                            time.sleep(0.1)
                        s, _, t = bm_test.post(port, path, q)
                        return s, t.decode()
                    cases("the no-OS image", kind, False, ask, m)
                    check("the no-OS image: %s: no fault" % kind, b"*** " not in vm.serial())
                    check("the no-OS image: %s: %s" % (kind, "no restart" if kind == "kernel" else "restarted"),
                          (b"watchdog: restarting the machine" in vm.serial()) == (kind != "kernel"))
                finally:
                    vm.close()
    print("fail_test: %s" % ("%d FAILED" % bad if bad else "all right"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
