#!/usr/bin/env python3
"""embed_width_test.py TIE_GPU [--guard build/guard_run] | TIE_GPU --copied

How long an embedding model's vectors may be, on the GPU containers' engine without a GPU (TIE_GPU:
scripts/gpu/null_linux.sh; the no-OS GPU images have the same check in the same engine):

  too long   a model whose vectors don't fit the worker's frame (65,536 bytes: 16,380 values) is refused, exit 78,
             before the GPU is touched, and the last line says how many values are the most.  And one that the file's
             keys alone don't show, once the model is loaded
  two ways   a file that two readers take for different models (a key twice): refused, before anything is asked of it
  as long    the longest that the kernels' shapes allow under that starts, and a POINT gets its HIDDEN, whole
  --copied   TIE_GPU is scripts/gpu/test_choice.sh's, whose GPU has a file's numbers where the engine copies the head's from: HIDDEN has
             those, bit for bit.  (A kernel that is told to write into the computer's memory reaches it on some cards alone.)

The null family's memory is made larger in a copy of the program, for a file of 2.5 GB.  The files are Qwen3-Embedding's kind with weights of zero, as holes: they take no room on the disk.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "scripts")]
import fuzz_gguf  # noqa: E402
import gen_gguf as g  # noqa: E402

REFUSED, READY, DONE, ERROR, HIDDEN, POINT = 78, 0x81, 0x83, 0x84, 0x87, 4
FF, HEADS, KV_HEADS, HEAD = 512, 2, 1, 128


def write(path, small, dim, pooling=(3,), more=()):
    """SMALL's keys and tensors with rows of DIM, Q8_0; a pooling_type key for each of POOLING, and the keys MORE"""
    s = fuzz_gguf.Gguf(small)
    new = {"qwen3.embedding_length": dim, "qwen3.feed_forward_length": FF, "qwen3.attention.head_count": HEADS,
           "qwen3.attention.head_count_kv": KV_HEADS, "qwen3.attention.key_length": HEAD, "qwen3.attention.value_length": HEAD}
    kv = [(k, struct.pack("<II", 4, new[k]) if k in new else v) for k, v in s.kv] + [("qwen3.pooling_type", struct.pack("<II", 4, x)) for x in pooling] + list(more)
    q, kvd = HEADS * HEAD, KV_HEADS * HEAD
    shapes = {"output_norm": [dim], "token_embd": [dim, len(s.tokens)], "attn_k": [dim, kvd], "attn_v": [dim, kvd], "attn_q": [dim, q], "attn_output": [q, dim],
              "attn_k_norm": [HEAD], "attn_q_norm": [HEAD], "attn_norm": [dim], "ffn_norm": [dim], "ffn_down": [FF, dim], "ffn_gate": [dim, FF], "ffn_up": [dim, FF]}
    infos, at = b"", 0
    for name, _, t, _ in s.tn:
        d = shapes[name.split(".")[-2]]
        infos += g.s(name.encode()) + struct.pack("<I%dQIQ" % len(d), len(d), *d, t, at)
        at += fuzz_gguf.size(d, t)
        at += -at % 32
    b = b"GGUF" + struct.pack("<IQQ", 3, len(s.tn), len(kv)) + b"".join(g.s(k.encode()) + v for k, v in kv) + infos
    with open(path, "wb") as f:
        f.write(b)
        f.truncate(len(b) + -len(b) % 32 + at)


def ask(cmd, frame, fds=()):
    """(status, its frames up to the DONE or the ERROR of FRAME, its log): with nothing to answer, up to its end"""
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, pass_fds=fds)
        try:
            p.stdin.write(frame)
            p.stdin.flush()
        except BrokenPipeError:
            pass
        frames = []
        while not frames or frames[-1][0] not in (DONE, ERROR):
            h = p.stdout.read(8)
            if len(h) < 8:
                break
            n, _, t, _ = struct.unpack("<IBBH", h)
            frames.append((t, p.stdout.read(n)))
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        rc = p.wait(60)
        log.seek(0)
        return rc, frames, log.read().decode(errors="replace").rstrip("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", type=os.path.abspath)
    ap.add_argument("--guard", type=os.path.abspath)
    ap.add_argument("--copied", action="store_true")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s  %s" % ("ok  " if ok else "FAIL", what, info), flush=True)

    # a POINT of three segments: GROUP, three tokens, MARK
    seg = struct.pack("<II", 4, 0) + struct.pack("<II3I", 1, 3, 9707, 11, 1879) + struct.pack("<II", 6, 0)
    point = struct.pack("<IBBH", 16 + len(seg), 1, POINT, 0) + struct.pack("<IIQ", 0, 3, 0) + seg
    with tempfile.TemporaryDirectory() as td:
        small, p, gpu = (os.path.join(td, f) for f in ("small.gguf", "m.gguf", "tie-gpu"))
        with open(a.gpu, "rb") as f:
            b = f.read()
        at = b.find(b"NULLVRAM") + 8                    # (gpu/bm/null/family.asm)
        if at < 8:
            sys.exit("%s isn't an engine with the null family" % a.gpu)
        with open(gpu, "wb") as f:
            f.write(b[:at] + struct.pack("<Q", 4 << 30) + b[at + 8:])
        os.chmod(gpu, 0o755)
        with open(small, "wb") as f:
            f.write(g.build(np.random.default_rng(7), open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb").read())[0])
        if a.copied:
            write(p, small, 1024)
            for mode in ("--fast", "--exact"):
                row = np.random.default_rng(3).normal(size=1024).astype("<f4").tobytes()
                with tempfile.TemporaryFile() as f:         # {u64 the next row, rows from 4096 on}
                    f.write(bytes(4096) + row)
                    f.flush()
                    os.dup2(f.fileno(), 9)
                    rc, frames, err = ask([gpu, "-m", p, "-c", "512", "-t", "1", mode, "--worker"], point, (9,))
                hidden = [b[16:] for t, b in frames if t == HIDDEN]
                check("%s: the vector is what the GPU has" % mode[2:], rc == 0 and hidden == [row], "%d: %s" % (rc, "zeros" if hidden and not any(hidden[0]) else err.split("\n")[-1]))
            sys.exit(bool(bad))
        for mode in ("--fast", "--exact"):
            for dim, fits in ((16128, True), (16384, False), (32768, False)):
                write(p, small, dim)
                rc, frames, err = ask(([a.guard] if a.guard else []) + [gpu, "-m", p, "-c", "512", "-t", "1", mode, "--worker"], point)
                last = err.split("\n")[-1]
                if fits:
                    hidden = [b for t, b in frames if t == HIDDEN]
                    check("%s: vectors of %d: a whole HIDDEN" % (mode[2:], dim), rc == 0 and [t for t, _ in frames] == [READY, HIDDEN, DONE] and
                          len(hidden[0]) == 16 + 4 * dim and struct.unpack_from("<4I", hidden[0]) == (0, 0, dim, 2), "%d: %s %s" % (rc, [hex(t) for t, _ in frames], last))
                else:
                    check("%s: vectors of %d are refused" % (mode[2:], dim), rc == REFUSED and "16380 values at most" in last and not frames, "%d: %s" % (rc, last))
                    check("%s: ... before the GPU" % mode[2:], "model engine blob" not in err and "null family" not in err)
            # a file that says it twice: the op runtime takes the first, and its answer is asked for the length again
            write(p, small, 16384, (3, 0))
            rc, frames, err = ask([gpu, "-m", p, "-c", "512", "-t", "1", mode, "--worker"], point)
            last = err.split("\n")[-1]
            check("%s: a pooling_type of 3 and one of 0, vectors of 16384: refused" % mode[2:], rc == REFUSED and not frames, "%d: %s" % (rc, last))
            # what the file is, said twice: a chat model to one reader and an embedding model to the other
            write(p, small, 1024, (0, 3))
            rc, frames, err = ask([gpu, "-m", p, "-c", "512", "-t", "1", mode, "--worker"], point)
            check("%s: a pooling_type of 0 and one of 3: refused" % mode[2:], rc == REFUSED and not frames, "%d: %s" % (rc, err.split("\n")[-1]))
            # and a second, shorter vocabulary in a file without a pooling_type
            kv = dict(map(tuple, fuzz_gguf.Gguf(small).kv))
            toks = kv["tokenizer.ggml.tokens"]
            n = struct.unpack_from("<Q", toks, 8)[0] - 128
            ends = fuzz_gguf.Gguf.strings(toks)
            short = [("tokenizer.ggml.tokens", toks[:8] + struct.pack("<Q", n) + toks[16:ends[n][0]]),
                     ("tokenizer.ggml.token_type", kv["tokenizer.ggml.token_type"][:8] + struct.pack("<Q", n) + kv["tokenizer.ggml.token_type"][16:16 + 4 * n])]
            write(p, small, 1024, (), short)
            rc, frames, err = ask([gpu, "-m", p, "-c", "512", "-t", "1", mode, "--worker"], point)
            check("%s: two vocabularies: refused" % mode[2:], rc == REFUSED and not frames, "%d: %s %s" % (rc, [hex(t) for t, _ in frames], err.split("\n")[-1]))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
