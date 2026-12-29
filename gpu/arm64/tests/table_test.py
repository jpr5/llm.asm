#!/usr/bin/env python3
"""table_test.py -- tie-nv takes Qwen4's second file (--ple) as one table of rows and nothing else.  A small file of
every tensor kind on the model of NVIDIA's driver (engine_test.py's; no kernel is computed):
  - the table as it is: it runs;
  - a table that is declared with other than two dimensions, or with an empty one, or that is there twice: refused;
  - rows that the model file's keys name and the table doesn't have: refused;
  - a weight of the model in the second file, which the GPU would look for in its own memory: refused, as missing;
    a tensor that no one asks for beside the table: it runs.
Needs numpy, nasm, aarch64 binutils and, on x86-64, qemu-aarch64."""
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine_test as e     # noqa: E402
sys.path.append(os.path.join(e.ROOT, "aarch64", "tests"))
import gen_qwen4_gguf as q4     # noqa: E402

TABLE, NORM = "per_layer_token_embd.weight", "output_hc_norm.weight"


def main():
    t, rng = e.tape.g, e.tape.np.random.default_rng(13)
    with open(os.path.join(e.ROOT, "aarch64", "tests", "qwen4_chat_template.jinja"), "rb") as f:
        text = f.read()
    types = {"ffn_gate_exps": q4.T_IQ4_XS, "ffn_up_exps": q4.T_IQ4_XS, "ffn_down_exps": t.T_Q4_K, "attn_qkv_gate": t.T_Q5_K, "hc_attn_up": t.T_Q6_K,
             "hc_ffn_up": t.T_Q6_K, "ple_key": t.T_BF16, "ple_value": t.T_BF16, "token_embd": t.T_Q5_K, "output": t.T_Q6_K}
    whole, rows, width = q4.build(rng, text, t.vocabulary(rng, q35=True), dim=512, layers=4, heads=8, kv_heads=1, head_dim=256, rot=64,
                                  per=2, top_k=64, mtypes={k + ".weight": v for k, v in types.items()})
    data = q4.iq4nl_tensor(rng, rows, width)
    with tempfile.TemporaryDirectory(prefix="table-") as d:
        program, image = e.build(os.path.join(d, "nv"))
        file, model = os.path.join(d, "m.gguf"), os.path.join(d, "whole.gguf")
        with open(model, "wb") as f:
            f.write(whole)
        g = e.fuzz_gguf.Gguf(model)
        dims, _, off = next(x[1:4] for x in g.tn if x[0] == NORM)
        norm = whole[g.data + off:g.data + off + 4 * dims[0]]

        def one(what, says, tensors, ops=()):
            e.fuzz_gguf.apply(g, list(ops), file)
            with open(file + ".ple", "wb") as f:
                f.write(q4.gguf(b"", 0, [x[:3] for x in tensors], None, lambda name, ty, dm: next(x[3] for x in tensors if x[:3] == (name, ty, dm))))
            rc, out, _ = e.engine(program, e.Gpu(image), file, [5, 6, 7], 1, 256, d, 300)
            out = out.decode("latin1") if isinstance(out, bytes) else out
            last = out.strip().split("\n")[-1][:300]
            e.check(what + (": refused" if says else ": it runs"), rc == 1 and says in out if says else rc == 0, "status %s, %s" % (rc, last))
        table = (TABLE, q4.T_IQ4_NL, [width, rows], data)
        shape = "is not one table of rows"
        one("the table as it is", "", [table])
        one("three dimensions, the last 1", shape, [(TABLE, q4.T_IQ4_NL, [width, rows, 1], data)])
        one("2^63 rows, none of them", shape, [(TABLE, q4.T_IQ4_NL, [width, 1 << 63, 0], data)])
        one("the same, and a row far behind the end", shape, [(TABLE, q4.T_IQ4_NL, [width, 1 << 63, 0], data)], [["elem", "qwen4exp.ple.head_offsets", 0, 1 << 30]])
        one("no rows", shape, [(TABLE, q4.T_IQ4_NL, [width, 0], b"")])
        one("one dimension", shape, [(TABLE, q4.T_IQ4_NL, [width * rows], data)])
        one("the table twice", shape, [table, (TABLE, q4.T_IQ4_NL, [width, 1], data[:72])])
        one("a row less than the keys name", "keys", [(TABLE, q4.T_IQ4_NL, [width, rows - 1], data[:-72])])
        one("a row behind the end, in an offset of 64 bits", "keys", [table], [["elem", "qwen4exp.ple.head_offsets", 0, (1 << 64) - 8]])
        one("a weight in the second file", NORM, [table, (NORM, t.T_F32, dims, norm)], [["tdel", NORM]])
        one("a tensor that no one asks for beside the table", "", [("other.weight", t.T_F32, [8], struct.pack("<8f", *range(8))), table])
    print("table_test.py: %s" % ("%d FAILED" % e.bad if e.bad else "ok"))
    return bool(e.bad)


if __name__ == "__main__":
    sys.exit(main())
