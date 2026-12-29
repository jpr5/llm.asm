#!/usr/bin/env python3
"""test_gguf_to_asmbin.py [FILE.gguf] -- scripts/gguf_to_asmbin.py takes no file whose tensors or keys it would only half read:
a tensor that lies outside the file, wholly or with its last bytes, a file that ends in its header, a key or a tensor that is
there twice.  The converter ends with a line and writes nothing.  FILE: a small Qwen3 file (default: gen_gguf.py's)."""
import os, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import fuzz_gguf  # noqa: E402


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
    print("test_gguf_to_asmbin: %d failure(s)" % fails)
    return fails != 0


if __name__ == "__main__":
    sys.exit(main())
