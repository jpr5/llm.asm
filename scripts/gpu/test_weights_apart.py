#!/usr/bin/env python3
"""test_weights_apart.py TIEOPS -- what the NVIDIA engine makes of a model file's weights when it starts, without a GPU: TIEOPS is linked
against the tracing NVRM (scripts/gpu/trace/link.sh ops), which writes the launches down and runs none.

  unused   a tensor that the graph program doesn't read is left alone: with one more in the file, the launches are those without it,
           in a file whose rows are packed and in one that lies on the card as it is; if its bytes are another tensor's, the file is refused
  shared   two tensors with the same bytes are refused
  places   a tensor that doesn't begin at a multiple of 16 bytes, whatever the file says of its alignment: refused
  grids    a launch with more workgroups in y or z than a card reads of them isn't started, since it would run a part of its rows: a
           prompt is read in shorter chunks then
  context  Qwen4 with an indexer that chooses fewer cells than a tile has, in a shape that has no kernels for its choice: refused in
           exact mode; fast mode has a context up to where every cell is read"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, x) for x in ("../../tests/exact/gpu", "../../tests/exact", "../../tests/exact/ref", "../../aarch64/tests", "..", ".")]
import gen_fam_gguf as fam  # noqa: E402
import gen_gguf as g  # noqa: E402
import steps_test as S  # noqa: E402

bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-300:]), flush=True)


def emit(head, tens, more=(), align=0):
    """a GGUF file of S.parse's parts and of more: [(name, dims, type, what is at its offset: a tensor's name, or bytes of its own)];
    align: what the file says of its alignment.  -> the file, {name: its descriptor's offset field}"""
    (nk, kv), at, off, body = head, {}, 0, []
    for name, _, _, data in tens:
        at[name] = off
        body += [data, b"\0" * (-len(data) % 32)]
        off += len(data) + -len(data) % 32
    rows = [(n, d, t, at[n]) for n, d, t, _ in tens]
    for n, d, t, where in more:
        if isinstance(where, str):
            rows.append((n, d, t, at[where]))
        else:
            rows.append((n, d, t, off))
            body += [where, b"\0" * (-len(where) % 32)]
            off += len(where) + -len(where) % 32
    if align:
        nk, kv = nk + 1, kv + g.s(b"general.alignment") + struct.pack("<II", 4, align)
    out, field = [b"GGUF" + struct.pack("<IQQ", 3, len(rows), nk) + kv], {}
    n = len(out[0])
    for name, dims, t, o in rows:
        out.append(g.s(name.encode()) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<I", t))
        n += len(out[-1])
        field[name] = n
        out.append(struct.pack("<Q", o))
        n += 8
    return b"".join(out + [b"\0" * (-n % (align or 32))] + body), field


def run(tie, d, blob, n=6, **env):
    """-> does it start, what it says, its launches (kernel, grid, arguments)"""
    with open(d + "/m.gguf", "wb") as f:
        f.write(blob)
    with open(d + "/ids", "w") as f:
        f.write(",".join(str(5 + i) for i in range(n)))
    e = dict(os.environ, TIE_MAX_SEQ="64", **env)
    r = subprocess.run([tie, "m.gguf", "ids", "ids", "2"], cwd=d, env={k: v for k, v in e.items() if v}, capture_output=True, text=True)
    with open(d + "/trace.bin", "rb") as f:
        b = f.read()
    at, out = 0, []
    while at < len(b):
        if b[at:at + 1] == b"L":
            q = struct.unpack_from("<64I", b, at + 16)
            out.append((q[48], q[12:15], b[at + 16 + 256 + 0x160:at + 16 + 256 + 0x260]))
            at += 16 + 1024
        else:
            at += 32 + (4 * struct.unpack_from("<Q", b, at + 8)[0] if b[at:at + 1] == b"S" else 0)
    return r.returncode == 0, r.stdout + r.stderr, out


def q8(rows, k=256, code=1):
    return np.concatenate([np.full((rows * k // 32, 2), [0, 0x3c], np.uint8), np.full((rows * k // 32, 32), code, np.uint8)], axis=1).tobytes()


def unused(tie, d, rng):
    for name, only in (("packed rows (Granite, Q4_K)", "synth-gr-g4.gguf"), ("the file's own rows (Qwen3.5, Q4_K)", "synth-q35-g4.gguf")):
        subprocess.run([sys.executable, os.path.join(HERE, "../../tests/exact/gpu/gen_fam_gguf.py"), "--out", d, "--only", only], stdout=subprocess.DEVNULL, check=True)
        with open(os.path.join(d, only), "rb") as f:
            head, tens = S.parse(f.read())
        for mode in ("1", "0"):
            ok, said, want = run(tie, d, emit(head, tens)[0], TIE_EXACT=mode)
            check("%s, %s: starts" % (name, "exact" if mode == "1" else "fast"), ok and len(want) > 20, said)
            for what, t, where in (("Q6_K, with bytes of its own", 14, bytes(208) + b"\0\x3c"), ("Q8_0, with bytes of its own", 8, q8(1)), ("Q8_0, with a norm's bytes", 8, "blk.0.attn_norm.weight"),
                                   ("Q8_0, 65,537 rows", 8, q8(65537)),
                                   ("Q4_K, with a matrix's", 12, "token_embd.weight")):
                ok, said, got = run(tie, d, emit(head, tens, [("blk.0.extra.weight", [256, 65537 if "rows" in what else 1], t, where)])[0], TIE_EXACT=mode)
                if isinstance(where, str):
                    check("  an unused tensor more, %s: refused" % what, not ok and "its data lies over that of another tensor" in said, said)
                    continue
                # (a tensor's own bytes make the data longer, and what is behind it lies further on: the kernels and grids alone)
                key = lambda x: x[:2]  # noqa: E731
                check("  an unused tensor more, %s: nothing is made of it" % what, ok and list(map(key, got)) == list(map(key, want)), "%s %d launches, not %d" % (said if not ok else "", len(got), len(want)))


def shared(tie, d, rng):
    head, tens = S.parse(fam.build_moe(rng, False, True, {k + "_exps.weight": g.T_Q8_0 for k in ("ffn_gate", "ffn_up", "ffn_down", "blk.0.ffn_down", "blk.1.ffn_down")}))
    a, b = "blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight"
    dims = next(t[1] for t in tens if t[0] == a)
    ok, said, _ = run(tie, d, emit(head, [t for t in tens if t[0] != b], [(b, dims, g.T_Q8_0, a)])[0], TIE_EXACT="t")
    check("two Q8_0 matrices with the same bytes, laid out in place: refused", not ok and "its data lies over that of another tensor" in said, said)


def grids(tie, d):
    """no file that starts has a launch of 65,536 in y or z, so the encoder's limit is another in copies of the program: the most that a
    file has, and one less"""
    from test_packregs import Program
    p = Program(tie)
    at = p.at(p.syms["enc_grid_max"])
    with open(d + "/synth-q35-g4.gguf", "rb") as f:
        blob = f.read()
    ok, said, got = run(tie, d, blob, 40, TIE_EXACT="0", TIE_CHUNK="40")
    most = max(max(q[1:]) for _, q, _ in got)
    check("launches of %d at most in y and z, of the 65,535 that a card reads" % most, ok and 1 < most and struct.unpack_from("<I", p.b, at)[0] == 65535, said)
    for limit in (most, most - 1):
        with open(d + "/limit", "wb") as f:
            f.write(p.b[:at] + struct.pack("<I", limit) + p.b[at + 4:])
        os.chmod(d + "/limit", 0o755)
        ok, said, some = run(d + "/limit", d, blob, 40, TIE_EXACT="0", TIE_CHUNK="40")
        high = max(max(q[1:]) for _, q, _ in some)
        if limit == most:
            check("  where one may have %d: the same launches" % limit, some == got, "%d, not %d" % (len(some), len(got)))
        else:
            # (found before the engine is ready: the prompt is read in shorter chunks, runtime/ops/prompt_check.inc)
            check("  where one may have %d: none has more, and the prompt is read in shorter chunks" % limit, ok and high <= limit and len(some) > len(got), "%d, %d launches, not %d" % (high, len(some), len(got)))


def places(tie, d, rng):
    with open(d + "/synth-q35-g4.gguf", "rb") as f:
        head, tens = S.parse(f.read())
    norm = next(t for t in tens if t[0] == "blk.0.attn_norm.weight")
    for align, by, takes in ((0, 0, True), (0, 1, False), (0, 4, False), (0, 16, True), (8, 8, False), (16, 16, True)):
        rest = [t for t in tens if t is not norm]
        blob, field = emit(head, rest, [(norm[0], norm[1], norm[2], bytes(by) + norm[3])], align)
        blob = bytearray(blob)
        o = struct.unpack_from("<Q", blob, field[norm[0]])[0]
        struct.pack_into("<Q", blob, field[norm[0]], o + by)
        ok, said, _ = run(tie, d, bytes(blob), TIE_EXACT="1")
        check("alignment %s, a norm %d bytes behind a multiple of 32: %s" % (align or "not said (32)", by, "starts" if takes else "refused"), ok == takes, said)


def context(tie, d):
    import models_test as m
    for top_k, ih, takes in ((64, 2, True), (16, 2, False)):
        blob, ple = m.qwen4(shape=dict(dim=512, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=top_k, ih=ih), table=m.IQ4NL, ffn_gate_exps=m.IQ4XS, ffn_up_exps=m.IQ4XS,
                            ffn_down_exps=m.Q4K, attn_qkv_gate=m.Q5K, hc_attn_up=m.Q6K, hc_ffn_up=m.Q6K, ple_key=m.BF16T, ple_value=m.BF16T, token_embd=m.Q5K, output=m.Q6K)
        with open(d + "/ple", "wb") as f:
            f.write(ple)
        ok, said, _ = run(tie, d, blob, 19, TIE_EXACT="1", TIE_PLE_PATH="ple")
        check("Qwen4, exact, %d cells of %d index heads: %s" % (top_k, ih, "starts" if takes else "a context of one position, and no launch without a kernel"), ok == takes and (takes or "do not fit the context" in said), said)


def main():
    tie = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(5)
        unused(tie, d, rng)
        places(tie, d, rng)
        shared(tie, d, rng)
        grids(tie, d)
        context(tie, d)
    print("test_weights_apart: " + ("FAILED" if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
