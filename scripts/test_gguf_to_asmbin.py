#!/usr/bin/env python3
"""test_gguf_to_asmbin.py [FILE.gguf] -- scripts/gguf_to_asmbin.py takes no file whose tensors or keys it would only half read:
a tensor that lies outside the file, wholly or with its last bytes, a file that ends in its header, a key or a tensor that is
there twice.  The converter ends with a line and writes nothing.  FILE: a small Qwen3 file (default: gen_gguf.py's).

Then files that somebody made to break it: the ones below by name, and CASES of fuzz_gguf.py's for a Qwen3, a Qwen3.5 and
export_gguf_qwen3.py each.  The converter has to end within its time and memory, with a file or with one line and none."""
import concurrent.futures, os, random, resource, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import fuzz_gguf  # noqa: E402


CASES, SECONDS, MEMORY = int(os.environ.get("CASES", "60")), 120, 4 << 30


def raw(kind, *values):
    return (struct.pack("<I", kind) + b"".join(values)).hex()


def named(g):
    """(what, changes) that a converter has to refuse"""
    q, words = lambda n: struct.pack("<Q", n), lambda n, w: struct.pack("<IQ", 8, n) + (struct.pack("<Q", len(w)) + w) * n
    a = g.arch + "."
    (at, n), v = g.merges[0], dict(g.kv)["tokenizer.ggml.merges"]
    yield "more merges than the table has room for", [["raw", "tokenizer.ggml.merges", raw(9, words(530000, v[at + 8:at + 8 + n]))]]
    yield "a merge without a space", [["raw", "tokenizer.ggml.merges", raw(9, words(1, b"ab"))]]
    yield "no alignment", [["raw", "general.alignment", raw(4, struct.pack("<I", 0))]]
    yield "an alignment that is a text", [["raw", "general.alignment", raw(8, q(1), b"x")]]
    yield "a list of lists", [["raw", "x", raw(9, struct.pack("<I", 9), q(1), struct.pack("<IQ", 4, 0))]]
    yield "lists in lists, 5,000 deep", [["raw", "x", raw(9, (struct.pack("<I", 9) + q(1)) * 5000)]]
    yield "a value of an unknown kind", [["raw", "x", raw(77, q(1))]]
    yield "a list of 2^60 numbers", [["raw", "x", raw(9, struct.pack("<I", 4), q(1 << 60))]]
    yield "2^40 keys", [["nk", 1 << 40]]
    yield "2^40 tensors", [["nt", 1 << 40]]
    yield "fewer types than tokens", [["short", "tokenizer.ggml.token_type", 5]]
    yield "no tokens", [["short", "tokenizer.ggml.tokens", 0]]
    for k in ("embedding_length", "feed_forward_length", "block_count", "attention.head_count", "attention.head_count_kv", "attention.key_length"):
        yield "%s 0" % k, [["num", a + k, 0]]
        yield "%s 2^32 - 1" % k, [["num", a + k, (1 << 32) - 1]]
        yield "%s a text" % k, [["raw", a + k, raw(8, q(1), b"x")]]
    first, second = [t[0] for t in g.tn if len(t[1]) == 2][:2]
    yield "two tensors in one place", [["toff", second, next(t[3] for t in g.tn if t[0] == first)]]
    yield "a tensor of 2^31 dimensions", [["tdims", first, [1] * 5]]


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def hostile(tmp, i, g, program, what, ops, must):
    """-> what is wrong, how it ended"""
    src, out = os.path.join(tmp, "h%d.gguf" % i), os.path.join(tmp, "h%d.asmbin" % i)
    try:
        try:
            fuzz_gguf.apply(g, ops, src)
        except (OverflowError, struct.error):                               # (a file that can't be written)
            return "", "left out"
        args = [src, out] if program == "gguf_to_asmbin.py" else ["--gguf", src, "--out", out]
        try:
            r = subprocess.run([sys.executable, os.path.join(HERE, program)] + args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=SECONDS,
                               preexec_fn=limits if sys.platform == "linux" else None, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
        except subprocess.TimeoutExpired:
            return "%s: no end after %d s" % (what, SECONDS), ""
        err = r.stderr.decode(errors="replace").strip()
        if r.returncode == 0:
            return ("%s: taken" % what if must or not os.path.exists(out) else ""), "taken"
        ok = r.returncode in (1, 2) and err and "\n" not in err and "Traceback" not in err and not os.path.exists(out)
        return ("" if ok else "%s: status %d: %s" % (what, r.returncode, err[-300:])), "refused"
    finally:
        for f in (src, out):
            if os.path.exists(f):
                os.unlink(f)


def many(tmp, g, program):
    cases = [(what, ops, True) for what, ops in named(g)] + [("case %d" % i, fuzz_gguf.mutate(g, random.Random(i)), False) for i in range(CASES)]
    with concurrent.futures.ThreadPoolExecutor(min(12, os.cpu_count() or 1)) as pool:
        got = list(pool.map(lambda c: hostile(tmp, c[0], g, program, *c[1]), enumerate(cases)))
    for bad, _ in got:
        if bad:
            print("FAIL %s, %s, %s" % (program, g.arch, bad))
    ends = [how for _, how in got]
    print("%s %s, %s: %d hostile files, %d refused, %d taken" % ("ok  " if not any(b for b, _ in got) else "FAIL", program, g.arch,
                                                               len(got) - ends.count("left out"), ends.count("refused"), ends.count("taken")))
    return sum(bool(b) for b, _ in got) + (ends.count("refused") < 20)


def main():
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) > 1:
            g = fuzz_gguf.Gguf(sys.argv[1])
        else:
            import numpy as np
            import gen_gguf
            small = os.path.join(tmp, "small.gguf")
            with open(small, "wb") as f:
                f.write(gen_gguf.build(np.random.default_rng(7), open(os.path.join(gen_gguf.HERE, "qwen3_chat_template.jinja"), "rb").read())[0])
            g = fuzz_gguf.Gguf(small)
        src, out = os.path.join(tmp, "m.gguf"), os.path.join(tmp, "m.asmbin")
        end = len(g.b) - g.data
        norm = next(t for t in g.tn if t[0] == "blk.0.attn_norm.weight")
        for what, ops, line in (
                ("the file as it is", [], None),
                ("a vector whose last 4 bytes are missing", [["toff", norm[0], end - 4 * norm[1][0] + 4]], "outside the file"),
                ("a vector behind the end", [["toff", norm[0], end + 4096]], "outside the file"),
                ("a vector at 2^63", [["toff", norm[0], 1 << 63]], "outside the file"),
                ("a file that ends too early", [["cut", 64]], "outside the file"),
                ("a key twice", [["dup", "qwen3.attention.layer_norm_rms_epsilon"]], "there twice"),
                ("a tensor twice", [["tdup", norm[0]]], "there twice")):
            fuzz_gguf.apply(g, ops, src)
            if os.path.exists(out):
                os.unlink(out)
            r = subprocess.run([sys.executable, os.path.join(HERE, "gguf_to_asmbin.py"), src, out], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            err = r.stderr.decode(errors="replace").strip()
            ok = r.returncode == 0 and os.path.exists(out) if line is None else \
                r.returncode != 0 and line in err and "Traceback" not in err and not os.path.exists(out)
            fails += not ok
            print("%s %s: %s" % ("ok  " if ok else "FAIL", what, err.split("\n")[-1] or "status %d" % r.returncode))
        fuzz_gguf.apply(g, [], src)                     # the output is a second name of the input
        if os.path.exists(out):
            os.unlink(out)
        os.link(src, out)
        before = open(src, "rb").read()
        r = subprocess.run([sys.executable, os.path.join(HERE, "gguf_to_asmbin.py"), src, out], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ok = r.returncode == 0 and open(src, "rb").read() == before and open(out, "rb").read(4) != before[:4] and sorted(os.listdir(tmp)) == sorted({"m.gguf", "m.asmbin"} | ({"small.gguf"} if len(sys.argv) < 2 else set()))
        fails += not ok
        print("%s the output a second name of the input: the input stays as it is" % ("ok  " if ok else "FAIL"))
        fails += many(tmp, g, "gguf_to_asmbin.py") + many(tmp, g, "export_gguf_qwen3.py")
        if len(sys.argv) < 2:
            with open(src, "wb") as f:
                f.write(gen_gguf.build35(np.random.default_rng(7), open(os.path.join(gen_gguf.HERE, "qwen3_chat_template.jinja"), "rb").read()))
            g = fuzz_gguf.Gguf(src)
            fails += many(tmp, g, "gguf_to_asmbin.py")
    print("test_gguf_to_asmbin: %d failure(s)" % fails)
    return fails != 0


if __name__ == "__main__":
    sys.exit(main())
