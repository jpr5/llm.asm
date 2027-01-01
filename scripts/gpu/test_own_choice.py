#!/usr/bin/env python3
"""test_own_choice.py TIE_GPU -- the token that the GPU chooses and the one that the host chooses are chosen by the same rules: no GPU.

TIE_GPU is the container's worker on the tracing NVRM (scripts/gpu/trace/link.sh gpu86), which writes the launches down and runs none:
every logit is 0, and so is every token.

  unused   a file whose last ids are UNUSED entries: nobody writes them, so the GPU's own choice (k_x_argmax_p1) goes over the ids before
           them alone, as pick_token does: Qwen3.5's, whose requests take turns, in both modes, and Qwen3-MoE's side by side.  With the
           last id a token it goes over all
  damaged  a file with a damaged row in its embedding is refused at the start, whatever tokens a request would read"""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../gpu/vfio"), os.path.join(HERE, "../../tests/exact/gpu")]
import gpu_slots_test as t  # noqa: E402
import test_finite_fast as f  # noqa: E402

UNUSED = 5
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-300:]), flush=True)


def unused(blob, n):
    """the file with its last n ids UNUSED -> it, its ids"""
    b, k = bytearray(blob), b"tokenizer.ggml.token_type" + struct.pack("<II", 9, 5)
    p = b.index(k) + len(k)
    ids, p = struct.unpack_from("<Q", b, p)[0], p + 8
    struct.pack_into("<%di" % ids, b, p, *([1] * (ids - n) + [UNUSED] * n))
    return bytes(b), ids


def ask(prog, model, mode, frames, slots):
    """the requests side by side: {slot: Got}, the ids that the choices behind the first one went over"""
    with tempfile.TemporaryDirectory() as d:
        was = os.getcwd()
        os.chdir(d)
        w = t.Worker(prog, model, slots, mode)
        os.chdir(was)
        got = {s: t.Got() for s in range(len(frames))}
        w.send(frames[0])
        rest = False
        while not rest or not all(g.over() for g in got.values()):
            typ, slot, p = w.read()
            if typ is None:
                raise SystemExit("test_own_choice: the worker ended")
            got[slot].add(typ, p)
            if not rest and (got[0].ids or got[0].over()):
                rest = True                     # (beside one that writes)
                for x in frames[1:]:
                    w.send(x)
        w.close()
        with open(os.path.join(d, "trace.bin"), "rb") as h:
            b = h.read()
    p, over = 0, []
    while p < len(b):
        if b[p:p + 1] == b"L":
            over.append((struct.unpack_from("<3I", b, p + 16 + 48), struct.unpack_from("<Q", b, p + 16 + 192)[0], struct.unpack_from("<I", b, p + 16 + 256 + 0x170)[0]))
            p += 16 + 1024
        else:
            p += 32 + (4 * struct.unpack_from("<Q", b, p + 8)[0] if b[p:p + 1] == b"S" else 0)
    return got, over


def main():
    prog = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        files = {}
        subprocess.run([sys.executable, os.path.join(HERE, "../../aarch64/tests/gen_gguf.py"), "--out", d], stdout=subprocess.DEVNULL, check=True)
        for name in ("synth-q35-g4", "synth-q3moe-g4", "synth-g4-turns"):
            if name != "synth-g4-turns":
                subprocess.run([sys.executable, os.path.join(HERE, "../../tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", name + ".gguf"], stdout=subprocess.DEVNULL, check=True)
            with open("%s/%s.gguf" % (d, name), "rb") as h:
                files[name] = h.read()
        for name, mode, k in (("synth-q35-g4", "--exact", 1), ("synth-q35-g4", "--fast", 1), ("synth-q3moe-g4", "--exact", 1), ("synth-q3moe-g4", "--exact", 3)):
            for last in (100, 0):
                b, ids = unused(files[name], last)
                with open(d + "/some.gguf", "wb") as h:
                    h.write(b)
                _, over = ask(prog, d + "/some.gguf", mode, [t.gen(s, list(range(300 + s, 340 + s)), 8) for s in range(k)], k)
                # the argmax: its kernel is the one that a launch of 64 workgroups over all or over these many has
                seen = {m for g, _, m in over if g == (64, 1, 1) and m in (ids, ids - 100)}
                check("%s, %s, %d at a time, the last %d UNUSED: the GPU chooses among %d of %d" % (name, mode[2:], k, last, ids - last, ids), seen == {ids - last}, seen)
        with open(d + "/bad.gguf", "wb") as h:
            h.write(f.damage(f.untie(files["synth-g4-turns"]), "token_embd.weight", row=f.BAD))
        for mode in ("--exact", "--fast"):
            r = subprocess.run([prog, "-m", d + "/bad.gguf", "-c", "256", mode, "--worker"], stdin=subprocess.DEVNULL, capture_output=True)
            check("a damaged row in the embedding, %s: the engine doesn't start" % mode[2:], r.returncode == 78 and b"not finite in token_embd.weight" in r.stderr and b"READY" not in r.stderr, (r.returncode, r.stderr))
    print("test_own_choice: " + ("FAILED" if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
