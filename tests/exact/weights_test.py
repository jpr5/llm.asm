#!/usr/bin/env python3
"""weights_test.py -- a GGUF file with one number that is an infinity or a NaN doesn't start (docs/EXACT.md).

  weights_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB] [--flags "--exact"] [--run RUNNER] [--jobs N] [--gpu]
                                                                                          (make test-weights)

Every small model of models_test.py, and two with the types that those don't have (CASES): each family, each weight type. In a copy of the file one number of one tensor becomes +inf, -inf or a
NaN: the first one there is, one in the middle, or the last one. For each kind of tensor and type, in the first and the last layer that has it. The engine has to refuse the
file with a line that names the tensor; and it has to start with the file as it is. A file that starts in spite of it has to have the
number in rows that this engine doesn't read (UNREAD), and to answer as the sound one, byte for byte, when all the rows are bad. The places are written down here a second time
(PLACES), not taken from the engines' table (shared/finite_rules.inc). python3 and numpy."""
import argparse
import concurrent.futures as cf
import fnmatch
import multiprocessing
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import models_test as mt  # noqa: E402
import gen_gguf as gg  # noqa: E402
import gen_synth_model as synth  # noqa: E402
import gguf_to_asmbin as to_asmbin  # noqa: E402
import steps_test as steps  # noqa: E402
import worker_test as W  # noqa: E402

# type: bytes of a block, weights in it, where its numbers are, their form
PLACES = {0: (4, 1, (0,), "f"), 1: (2, 1, (0,), "h"), 30: (2, 1, (0,), "b"), 39: (17, 32, (0,), "x"),
          2: (18, 32, (0,), "h"), 3: (20, 32, (0, 2), "h"), 6: (22, 32, (0,), "h"), 7: (24, 32, (0, 2), "h"), 8: (34, 32, (0,), "h"), 20: (18, 32, (0,), "h"),
          10: (84, 256, (80, 82), "h"), 11: (110, 256, (108,), "h"), 12: (144, 256, (0, 2), "h"), 13: (176, 256, (0, 2), "h"), 14: (210, 256, (208,), "h"),
          21: (110, 256, (0,), "h"), 23: (136, 256, (0,), "h"), 16: (66, 256, (0,), "h"), 17: (74, 256, (0,), "h"), 18: (98, 256, (0,), "h"),
          19: (50, 256, (0,), "h"), 22: (82, 256, (0,), "h"), 29: (56, 256, (52,), "m"), 41: (18, 128, (0,), "h"), 42: (18, 64, (0,), "h")}
BAD = {"f": (0x7F800000, 0xFF800000, 0x7FC00001, 0xFF800001), "h": (0x7C00, 0xFC00, 0x7E00, 0xFC01), "b": (0x7F80, 0xFF80, 0x7FC0, 0xFF81), "x": (255,),
       "m": (0x7000C000, 0xF000C000, 0x7123CFFF, 0xF000FFFF)}          # IQ1_M: a number in the highest four bits of four words
FORM = {"m": "<I", "f": "<I", "h": "<H", "b": "<H", "x": "<B"}
TEXT = "has a number that is not finite: the file is damaged"
NEVER = {"rope_factors_long.weight"}    # tensors that no engine reads


# what no engine reads, or one that has no use for it, and why
UNREAD = [("qwen4.*|.*-qwen4", r"blk\.LAST\..*", "the file's last layer, which only makes drafts"),
          ("(apart-(gpu-)?)?gemma4-.*|ask-gemma.*", r"blk\.\d+\.attn_(k|v|k_norm)", "a layer that reads the keys and values of an earlier one"),
          (".*deepseek.*", r"blk\.\d+\.exp_probs_b_vl", "it is for images, which the engines don't read"),
          (".*inkling.*", "token_embd|output", "rows behind vocab_size_unpadded: no token has them")]


def few_bits(seed, **types):
    """a small Qwen3 file with matrices in types that models_test.py's have none of: the loaders make Q8_0 rows of them"""
    names = {k + ".weight": v for k, v in types.items()}
    return dict(q35=False, kv=0, build=lambda: gg.build(mt.np.random.default_rng(seed), mt.template("qwen3"), shape=(256, 512, 3, 2, 1, 128), mtypes=names)[0])


CASES = dict(mt.CASES, **{
    "types-iq": few_bits(31, attn_q=gg.T_IQ1_S, attn_k=gg.T_IQ1_M, attn_v=gg.T_IQ2_XXS, attn_output=gg.T_IQ2_XS, ffn_gate=gg.T_IQ2_S, ffn_up=gg.T_IQ3_XXS,
                         ffn_down=gg.T_IQ3_S, token_embd=gg.T_IQ1_M),
    "types-few": few_bits(32, attn_q=gg.T_Q1_0, attn_k=gg.T_Q2_0, attn_v=gg.T_Q4_1, attn_output=gg.T_MXFP4, ffn_gate=gg.T_Q1_0, ffn_up=gg.T_Q2_0,
                          ffn_down=gg.T_Q4_1, token_embd=gg.T_Q2_0)})


def answers(cmd, path, more, last):
    """a prompt's tokens, the 20 likeliest beside each, and how it ends; with the last token of the vocabulary too: refused, or the same"""
    out = []
    for ids in list(range(3, 40)), [5, last, 6], [9, 8, 7, 20], list(range(60, 30, -1)):
        p = subprocess.Popen(cmd + ["-m", path, "--worker"] + more, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(ids)], max_tokens=6, top_n=20)))
        p.stdin.flush()
        kind = 0
        while kind not in (W.T_DONE, W.T_ERROR):
            h = p.stdout.read(8)
            if len(h) < 8:
                out.append("it ended")
                break
            n, kind = struct.unpack("<IxBxx", h)
            b = p.stdout.read(n)
            out.append((kind, b if kind != W.T_DONE else b[:8]))    # (DONE has the times)
        p.stdin.close()
        p.stdout.close()
        p.wait()
    return out


def starts(cmd, path, more):
    p = subprocess.run(cmd + ["-m", path, "--worker"] + more, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    return len(p.stdout) > 8, p.returncode, p.stderr.decode(errors="replace").strip()


def one(a, name, folder):
    c = CASES[name]
    path = os.path.join(folder, name + ".gguf")
    cmd = a.run.split() + [a.bin35 if c["q35"] and a.bin35 else a.bin]
    files = c["build"]()
    more = a.flags.split() + ["-c", "256"] + ([] if a.gpu else ["--kv", mt.KV[c["kv"]]])
    if isinstance(files, tuple):
        with open(path + ".ple", "wb") as f:
            f.write(files[1])
        files, more = files[0], more + ["--ple", path + ".ple"]
    with open(path, "wb") as f:
        f.write(files)
    ok, code, said = starts(cmd, path, more)
    if not ok and a.gpu and TEXT not in said:
        return name, 0, [], []
    if not ok:
        return name, 0, ["%s doesn't start as it is: %s" % (name, said)], []
    head, tens = steps.parse(files)
    files = steps.emit(head, tens)          # (only the number at hand is written into it: thousands of files, else)
    at_end = len(files)
    places = {}
    for tn, _, _, data in reversed(tens):
        at_end -= len(data) + -len(data) % 32
        places[tn] = at_end
    with open(path, "wb") as f:
        f.write(files)
    layers = max(int(x.split(".")[1]) for x in places if x.startswith("blk."))
    last = {}
    for i, (tn, dims, t, data) in enumerate(tens):
        last.setdefault((re.sub(r"^blk\.\d+\.", "", tn), t), []).append(i)
    wrong, tried, unread, sound = [], 0, {}, None
    for (kind, t), those in last.items():
        if t not in PLACES or kind in NEVER:
            if t not in PLACES and t != 40:
                wrong.append("%s: %s has type %d: where are its numbers?" % (name, kind, t))
            continue
        size, weights, at, form = PLACES[t]
        for k, i in enumerate(dict.fromkeys((those[0], those[-1]))):
            tn, dims, _, data = tens[i]
            n = 1
            for d in dims:
                n *= d
            blocks = n // weights
            for w, (b, p) in enumerate(((0, at[0]), (blocks // 2, at[-1]), (blocks - 1, at[-1]))):
                x, where = struct.pack(FORM[form], BAD[form][(w + 3 * k + i) % len(BAD[form])]), places[tn] + b * size + p
                with open(path, "r+b") as f:
                    f.seek(where)
                    f.write(x)
                tried += 1
                ok, code, said = starts(cmd, path, more)
                with open(path, "r+b") as f:
                    f.seek(where)
                    f.write(files[where:where + len(x)])
                if ok and any(re.fullmatch(m, name) and re.fullmatch(r.replace("LAST", str(layers)), re.sub(r"\.(weight|bias)$", "", tn)) for m, r, _ in UNREAD):
                    unread.setdefault(tn, (t, n, []))[2].append(b)
                elif ok:
                    wrong.append("%s: starts with a bad number in block %d of %d of %s (type %d, %s)" % (name, b, blocks, tn, t, dims))
                elif code <= 0 or TEXT not in said or "tensor %s has" % tn not in said:
                    wrong.append("%s: %s, block %d of %d: status %d, %r" % (name, tn, b, blocks, code, said[-300:]))
    vocab = next(dims for tn, dims, _, _ in tens if tn == "token_embd.weight")[1]
    for tn, (t, n, those) in unread.items():
        size, weights, at, form = PLACES[t]
        x = bytearray(files)
        for b in range(n // weights) if len(those) == 3 else those:
            for p in at:
                struct.pack_into(FORM[form], x, places[tn] + b * size + p, BAD[form][0])
        sound = sound or answers(cmd, path, more, vocab - 1)
        with open(path, "wb") as f:
            f.write(x)
        said = answers(cmd, path, more, vocab - 1)
        with open(path, "wb") as f:
            f.write(files)
        if len([x for x in sound if x[0] == W.T_TOKEN]) < 2:
            wrong.append("%s: the file as it is answers with fewer than 2 tokens, which shows nothing of %s" % (name, tn))
        elif said != sound:
            wrong.append("%s: %s is read: other answers when it's bad (%d frames)" % (name, tn, len(sound)))
    for f in os.listdir(folder):
        if f.startswith(name + ".gguf"):
            os.unlink(os.path.join(folder, f))
    return name, tried, wrong, sorted(unread)


def overlaid(a, folder):
    """a tensor of float32 that lies where one of 8-bit rows is, whose NaN would be an ordinary code of the other one's: no two may (shared/model_gate.inc)"""
    cmd, path = a.run.split() + [a.bin], os.path.join(folder, "overlaid.gguf")
    upper, lower = b"blk.0.attn_q.weight", b"blk.0.attn_k.weight"
    blob = gg.build(mt.np.random.default_rng(33), mt.template("qwen3"), shape=(256, 512, 2, 4, 1, 64), mtypes={"attn_q.weight": gg.T_Q8_0, "attn_k.weight": gg.T_F32})[0]
    head, tens = steps.parse(blob)
    blob = bytearray(steps.emit(head, tens))
    at = {n: blob.index(gg.s(n)) + 8 + len(n) for n in (upper, lower)}      # the number of dimensions, two of them, the type, the place
    _, k, m, t, off = struct.unpack_from("<IQQIQ", blob, at[upper])
    _, k2, m2, t2, _ = struct.unpack_from("<IQQIQ", blob, at[lower])
    size = k * m // 32 * 34
    if (t, t2) != (8, 0) or 4 * k2 * m2 > size:
        return ["overlaid: the file has other tensors than this test needs"]
    struct.pack_into("<Q", blob, at[lower] + 24, off)
    data = len(blob) - sum(len(x[3]) + -len(x[3]) % 32 for x in tens) + off
    row = struct.pack("<e", 0.0008) + bytes(range(1, 33))                   # small numbers, read as either type
    blob[data:data + size] = row * (size // 34)
    with open(path, "wb") as f:
        f.write(blob)
    ok, code, said = starts(cmd, path, a.flags.split() + ["-c", "256"])
    os.unlink(path)
    if ok or code <= 0 or "its data lies over that of another tensor" not in said:
        return ["a tensor over another one: %s, status %d, %r" % ("it starts" if ok else "refused", code, said[-200:])]
    return []


def widened(folder, made):
    """a Q4_K_M file's .asmbin as the x86-64 engine reads it (gguf_to_asmbin.py --widen): some layers have a group in Q4_K that the others have in Q8_0"""
    proj = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
    types = dict({p + ".weight": gg.T_Q4_K for p in proj}, **{"token_embd.weight": gg.T_Q6_K, "blk.0.attn_v.weight": gg.T_Q6_K, "blk.0.ffn_down.weight": gg.T_Q6_K})
    src = os.path.join(folder, "widened.gguf")
    with open(src, "wb") as f:
        f.write(gg.build(mt.np.random.default_rng(6), mt.template("qwen3"), head=gg.T_Q6_K, shape=(256, 512, 3, 2, 1, 128), mtypes=types)[0])
    g = to_asmbin.GGUF(src)
    to_asmbin.convert(g, os.path.join(folder, "synth-widened-v4.asmbin"), widen=True)
    for name, (dims, t, _) in g.tensors.items():
        for q8 in (False, True) if len(dims) == 2 else ():
            rows, kind = to_asmbin.rows_for(g, name, dims[1], dims[0], 0, None, q8)
            n = dims[0] // 2 if kind == 2 else dims[0]
            made.append((rows[0].tobytes()[:n], dims[1], n, dims[0] // 16, "h", 16 if kind == 2 else 0))
    os.unlink(src)


def asmbins(folder):
    """small .asmbin files of every version: {name: [(what, offset, format)]}, where their numbers are.  A matrix is found again by its codes"""
    made = []

    def seen(f, codes, size, form, step):
        def g(rng, M, K, *a, **kw):
            out = f(rng, M, K, *a, **kw)
            fp32 = form == "h" and size(K) == K // 16 and len(out) == M * (K + K // 8)
            made.append((out[:codes(K)], M, codes(K), size(K) * (2 if fp32 else 1), "f" if fp32 else form, step))
            return out
        return g
    old = synth.q8_matrix, synth.q4_0_matrix, synth.q4k_matrix
    synth.q8_matrix = seen(old[0], lambda K: K, lambda K: K // 16, "h", 0)
    synth.q4_0_matrix = seen(old[1], lambda K: K // 2, lambda K: K // 16, "h", 0)
    synth.q4k_matrix = seen(old[2], lambda K: K // 2, lambda K: K // 16, "h", 16)
    try:
        argv = sys.argv
        for arch in ["--arch", "qwen35", "--shapes", "q1,q2"], ["--shapes", "s1,s2", "--q4", "q0-q40e,q1-mixk,q2-mix0"]:
            sys.argv = ["", "--out", folder] + arch
            synth.main()
    finally:
        sys.argv = argv
        synth.q8_matrix, synth.q4_0_matrix, synth.q4k_matrix = old
    widened(folder, made)
    files = {}
    for name in sorted(x for x in os.listdir(folder) if x.startswith("synth-")):
        with open(os.path.join(folder, name), "rb") as f:
            b = f.read()
        at = []
        for codes, M, n, size, form, step in made:
            p = b.find(codes)
            if p >= 0 and (form == "f") == ("-v1" in name or "fp32" in name):    # (both kinds have the same codes)
                row = n + size
                for r, k in (0, 0), (M // 2, size - (4 if form == "f" else 2) if not step else 2), (M - 1, 0 if not step else size - step + 2):
                    at.append(("a matrix of %d x %d, row %d" % (M, row, r), p + r * row + n + k, form))
        stride, norm = struct.unpack_from("<QQ", b, 88)
        dim, layers = struct.unpack_from("<I", b, 8)[0], struct.unpack_from("<I", b, 16)[0]
        at += [("the last norm", norm, "f"), ("the last norm's end", norm + 4 * dim - 4, "f")]
        if stride:
            first, = struct.unpack_from("<Q", b, 80)
            at += [("layer %d's norms" % l, first + l * stride + 4 * k, "f") for l in (0, layers - 1) for k in (0, dim - 1, dim)]
        else:
            table, = struct.unpack_from("<Q", b, 128)
            for l in range(layers):
                slots = struct.unpack_from("<12Q", b, table + l * synth.DESC_STRIDE + 8)
                at += [("layer %d's vector %d" % (l, s), o, "f") for s, o in enumerate(slots) if o and not 2 <= s <= 5]
        files[name] = at
    if len(files) < 12:
        sys.exit("weights_test: %d .asmbin files were made, not 12" % len(files))
    return files


def one_asmbin(a, folder, name, places):
    path, wrong = os.path.join(folder, name), []
    cmd = a.run.split() + [a.bin35 if a.bin35 and "-v3" in name else a.bin]
    ok, _, said = starts(cmd, path, ["--exact"])
    if not ok:
        return ["%s doesn't start as it is: %s" % (name, said)]
    with open(path, "r+b") as f:
        for i, (what, at, form) in enumerate(places):
            f.seek(at)
            was = f.read(4 if form == "f" else 2)
            f.seek(at)
            f.write(struct.pack(FORM[form], BAD[form][i % len(BAD[form])]))
            f.flush()
            ok, code, said = starts(cmd, path, ["--exact"])
            if ok or code <= 0 or "the model file has a number that is not finite" not in said:
                wrong.append("%s: %s at %d: %s, status %d, %r" % (name, what, at, "it starts" if ok else "refused", code, said[-200:]))
            f.seek(at)
            f.write(was)
            f.flush()
    return wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--only", default="*")
    ap.add_argument("--flags", default="--exact")
    ap.add_argument("--run", default="")
    ap.add_argument("--gpu", action="store_true", help="a GPU's engine: the models that it takes")
    try:                                                # a start of the largest takes 0.9 GB, and it and its file stand in memory
        with open("/proc/meminfo") as f:
            fit = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) >> 21
    except (OSError, StopIteration):
        fit = os.cpu_count()
    ap.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count(), fit)))
    a = ap.parse_args()
    mt.ref.load(build_dir="build/exact/ref", cc=os.environ.get("CC", "cc"))
    names = [n for n in CASES if fnmatch.fnmatch(n, a.only)]
    total, bad, took, skipped = 0, 0, 0, 0
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as folder, cf.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("fork")) as ex:
        for name, tried, wrong, unread in ex.map(one, [a] * len(names), names, [folder] * len(names)):
            total += tried
            took += bool(tried)
            skipped += len(unread)
            bad += len(wrong)
            for w in wrong[:12]:
                print("FAIL", w, flush=True)
        if not a.gpu and a.only == "*":
            for w in overlaid(a, folder):
                bad += 1
                print("FAIL", w, flush=True)
            files = asmbins(folder)
            for wrong in ex.map(one_asmbin, [a] * len(files), [folder] * len(files), files, files.values()):
                bad += len(wrong)
                for w in wrong[:12]:
                    print("FAIL", w, flush=True)
            print("weights_test: %d .asmbin files, %d bad numbers in them" % (len(files), sum(map(len, files.values()))))
    print("weights_test: %d models, %d files with one bad number, %d tensors of them with rows that aren't read, %d wrong" % (took, total, skipped, bad))
    return 1 if bad or not total else 0


if __name__ == "__main__":
    sys.exit(main())
