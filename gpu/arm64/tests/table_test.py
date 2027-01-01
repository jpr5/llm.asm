#!/usr/bin/env python3
"""table_test.py [--trace TIEOPS] [--metal TIE_METAL] [--cpu ASM_LLM] -- every engine takes Qwen4's second file (--ple) as one table of rows and nothing else.  A small file of
every tensor kind on the model of NVIDIA's driver (engine_test.py's; no kernel is computed):
Without an option tie-nv is built here; with one, the engine named, in both modes: tieops on the tracing driver
(scripts/gpu/trace/link.sh ops, link120.sh for Blackwell's), tie-metal, a CPU engine that has Qwen4.
  - the table as it is: it runs;
  - a table that is declared with other than two dimensions, or with an empty one, or that is there twice: refused;
  - rows that the model file's keys name and the table doesn't have: refused;
  - a weight of the model in the second file, which the GPU would look for in its own memory: refused, as missing;
    a tensor that no one asks for beside the table: it runs;
  - (the GPU engines) a tensor of either file that isn't at a multiple of 16 bytes, which a kernel's loads of 16 bytes need: refused,
    whatever the file says of its alignment; one at 16 bytes behind a multiple of 32: it runs.
Needs numpy, nasm, aarch64 binutils and, on x86-64, qemu-aarch64."""
import argparse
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
PLACE = "its data does not begin at a multiple of 16 bytes"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=os.path.abspath)
    ap.add_argument("--metal", type=os.path.abspath)
    ap.add_argument("--cpu", type=os.path.abspath)
    a = ap.parse_args()
    t, rng = e.tape.g, e.tape.np.random.default_rng(13)
    with open(os.path.join(e.ROOT, "aarch64", "tests", "qwen4_chat_template.jinja"), "rb") as f:
        text = f.read()
    types = {"ffn_gate_exps": q4.T_IQ4_XS, "ffn_up_exps": q4.T_IQ4_XS, "ffn_down_exps": t.T_Q4_K, "attn_qkv_gate": t.T_Q5_K, "hc_attn_up": t.T_Q6_K,
             "hc_ffn_up": t.T_Q6_K, "ple_key": t.T_BF16, "ple_value": t.T_BF16, "token_embd": t.T_Q5_K, "output": t.T_Q6_K}
    whole, rows, width = q4.build(rng, text, t.vocabulary(rng, q35=True), dim=512, layers=4, heads=8, kv_heads=1, head_dim=256, rot=64,
                                  per=2, top_k=64, mtypes={k + ".weight": v for k, v in types.items()})
    data = q4.iq4nl_tensor(rng, rows, width)
    with tempfile.TemporaryDirectory(prefix="table-") as d:
        program = image = None
        if not (a.trace or a.metal or a.cpu):
            program, image = e.build(os.path.join(d, "nv"))
        file, model = os.path.join(d, "m.gguf"), os.path.join(d, "whole.gguf")
        with open(model, "wb") as f:
            f.write(whole)
        g = e.fuzz_gguf.Gguf(model)
        dims, _, off = next(x[1:4] for x in g.tn if x[0] == NORM)
        norm = whole[g.data + off:g.data + off + 4 * dims[0]]
        name, shape_of, kind, off = next(x for x in g.tn if x[0].startswith("blk.0.") and len(x[1]) == 2)
        matrix = (name, kind, shape_of, whole[g.data + off:g.data + off + e.fuzz_gguf.size(shape_of, kind)])

        def others(what, says):
            """the same two files, by the engines that were named"""
            second, ids = file + ".ple", os.path.join(d, "ids")
            with open(ids, "w") as f:
                f.write("5,6,7")
            env = {k: v for k, v in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}
            for mode in ("fast", "exact"):
                for engine, cmd, more in (("tieops", a.trace and [a.trace, file, "ids", ids, "2"], {"TIE_%s" % mode.upper(): "t", "TIE_PLE_PATH": second, "TIE_MAX_SEQ": "256"}),
                                        ("tie-metal", a.metal and [a.metal, "-m", file, "--ple", second, "-c", "256", "--" + mode, "--ids", "5,6,7", "-n", "2"], {}),
                                        ("the CPU engine", a.cpu and [a.cpu, "-m", file, "--ple", second, "--" + mode, "-p", "a b", "-n", "2"], {})):
                    if not cmd:
                        continue
                    rc, out, err = e.fuzz_gguf.run(cmd, 300, dict(env, **more), d)
                    ok = rc == 0 if not says else isinstance(rc, int) and 0 < rc < 128 and (not says.endswith(".weight") or says.encode() in err or b"ops: a tensor is missing" in err) and (says != PLACE or PLACE.encode() in out + err or b"TIE_PLE_PATH: cannot map" in err)
                    e.check("%s, %s mode, %s%s" % (engine, mode, what, ": refused" if says else ": it runs"), ok, "status %s, %s" % (rc, " / ".join(err.decode("latin1").strip().split("\n")[-3:])[-400:]))

        def one(what, says, tensors, ops=(), at=0, table_at=0):
            """at, table_at: the norm, the table so many bytes behind a multiple of 32"""
            end = len(whole) - g.data
            end += -end % 32 + at
            e.fuzz_gguf.apply(g, list(ops) + ([["toff", NORM, end]] if at else []), file)
            if at:                                  # (the norm's bytes once more, at the file's end)
                with open(file, "r+b") as f:
                    f.truncate(f.seek(0, 2) - (len(whole) - g.data) + end)
                    f.seek(0, 2)
                    f.write(norm)
            second = q4.gguf(b"", 0, [x[:3] for x in tensors], None, lambda name, ty, dm: next(x[3] for x in tensors if x[:3] == (name, ty, dm)))
            if table_at:
                was = struct.pack("<IQ", q4.T_IQ4_NL, 0)
                assert second.count(was, 0, 256) == 1
                head = second[:len(second) - len(data)]
                second = head.replace(was, struct.pack("<IQ", q4.T_IQ4_NL, table_at)) + bytes(table_at) + data
            with open(file + ".ple", "wb") as f:
                f.write(second)
            if program is None:
                return others(what, says)
            rc, out, _ = e.engine(program, e.Gpu(image), file, [5, 6, 7], 1, 256, d, 300)
            out = out.decode("latin1") if isinstance(out, bytes) else out
            last = out.strip().split("\n")[-1][:300]
            e.check(what + (": refused" if says else ": it runs"), rc == 1 and says in out if says else rc == 0, "status %s, %s" % (rc, last))
        table = (TABLE, q4.T_IQ4_NL, [width, rows], data)
        shape, none = "is not one table of rows", "a dimension of 0"
        one("the table as it is", "", [table])
        one("three dimensions, the last 1", shape, [(TABLE, q4.T_IQ4_NL, [width, rows, 1], data)])
        one("2^63 rows, none of them", none, [(TABLE, q4.T_IQ4_NL, [width, 1 << 63, 0], data)])
        one("the same, and a row far behind the end", none, [(TABLE, q4.T_IQ4_NL, [width, 1 << 63, 0], data)], [["elem", "qwen4exp.ple.head_offsets", 0, 1 << 30]])
        one("no rows", none, [(TABLE, q4.T_IQ4_NL, [width, 0], b"")])
        one("one dimension", shape, [(TABLE, q4.T_IQ4_NL, [width * rows], data)])
        one("the table twice", "the tensor is there twice", [table, (TABLE, q4.T_IQ4_NL, [width, 1], data[:72])])
        one("a row less than the keys name", "keys", [(TABLE, q4.T_IQ4_NL, [width, rows - 1], data[:-72])])
        one("a row behind the end, in an offset of 64 bits", "keys", [table], [["elem", "qwen4exp.ple.head_offsets", 0, (1 << 64) - 8]])
        one("a weight in the second file", NORM, [table, (NORM, t.T_F32, dims, norm)], [["tdel", NORM]])
        one("a matrix in the second file", name.split(".", 2)[2], [table, matrix], [["tdel", name]])
        one("a tensor that no one asks for beside the table", "", [("other.weight", t.T_F32, [8], struct.pack("<8f", *range(8))), table])
        for by in () if a.cpu else (4, 8, 16):
            for what, more in ("a norm", {"at": by}), ("the table", {"table_at": by}):
                one("%s at %d bytes behind a multiple of 32" % (what, by), PLACE if by < 16 else "", [table], **more)
    print("table_test.py: %s" % ("%d FAILED" % e.bad if e.bad else "ok"))
    return bool(e.bad)


if __name__ == "__main__":
    sys.exit(main())
