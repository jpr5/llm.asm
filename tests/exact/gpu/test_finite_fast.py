#!/usr/bin/env python3
"""test_finite_fast.py [--cosim COSIM_PY] [--q35] [--gemma] [--nemotron] [--gptoss] TIEOPS -- fast mode and a model file with values that are not
finite (gpu/bm/runtime/ops/finite.inc), for one kernel pack, without a GPU

TIEOPS is a pack's tieops linked against the tracing NVRM (scripts/gpu/trace/link.sh, link120.sh), which runs no
kernel, or, with --cosim (gpu/bm/kernels/gfx*/tests/hw/cosim.py), an AMD one that runs on the wave32 emulator.
Small files with random weights, one value of each damaged:

  a token's embedding   (+inf, -inf, NaN as the scale of its first, a middle or its last block, and as its second
                        scale) a prompt that reads that token, alone, first, in the middle, last or in a second
                        chunk, gives no token (tieops prints 4294967295) and NaN logits; every other prompt gives
                        the whole file's token
  any other weight      a matrix of each type the file has, a norm, the LM head, an embedding that is the head too:
                        no prompt gives a token
  not damaged           the largest finite scale, and one below 0: nothing is said, and a token comes
  exact mode            looks, too: no token for a prompt with the damaged one

An engine refuses such files at the start (test_gate_weights.py); TIE_ANY_WEIGHTS=1 starts it in spite of it.

--q35: also a Qwen3.5 file, which goes to the GPU in the file's own layout. --nemotron: also two Nemotron files,
with Q5_0 and Q4_0 rows, which the pack stores as others. --gptoss: also a gpt-oss one, whose
experts are MXFP4 (a scale is a byte, and 0xff is the NaN; 0xfe is the largest scale). With --cosim, where a run takes a minute,
only six runs: the whole file, the damaged token in a prompt and not in it, a damaged matrix; and in exact mode
the whole file and the damaged token in the middle of a prompt, whose row the look at the last layer finds too (k_fin).
--gemma: also a file of Gemma 4 26B-A4B's shapes, with Q5_0, Q5_1 and stacks of experts; its embedding is the LM head.
--show: prints the tokens of the whole file and of the damaged one, and judges nothing (another build's).
Exit status 1: something was wrong."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "ref"), os.path.join(HERE, "../../../aarch64/tests"), os.path.join(HERE, "../../../scripts")]
import gen_fam_gguf  # noqa: E402
import gen_gguf  # noqa: E402
import steps_test as S  # noqa: E402

NONE = "4294967295"
ROW = "a prompt's row was not finite"
# type: bytes and values a block, the FP16 scales' offsets
BLOCK = {2: (18, 32, (0,)), 6: (22, 32, (0,)), 7: (24, 32, (0, 2)), 8: (34, 32, (0,)), 12: (144, 256, (0, 2)), 13: (176, 256, (0, 2)), 14: (210, 256, (208,)), 20: (18, 32, (0,)), 23: (136, 256, (0,)),
         39: (17, 32, (0,))}
MXFP4 = 39
BAD = 700                       # the damaged token
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info and not ok else ""), flush=True)


def untie(blob):
    head, tens = S.parse(blob)
    if "output.weight" not in [t[0] for t in tens]:
        e = next(t for t in tens if t[0] == "token_embd.weight")
        tens.append(["output.weight", e[1], e[2], bytes(e[3])])
    return S.emit(head, tens)


def damage(blob, name, row=0, block=0, scale=0, value=0x7c00):
    """The file with one FP16 scale (one value of an F32, F16 or BF16 tensor) of that row changed."""
    head, tens = S.parse(blob)
    t = next(x for x in tens if x[0] == name)
    b, cols, typ = bytearray(t[3]), t[1][0], t[2]
    if typ in BLOCK:
        size, n, at = BLOCK[typ]
        blocks = cols // n
        off = (row * blocks + block % blocks) * size + at[scale % len(at)]
        if typ == MXFP4:
            b[off] = 0xfe if value & 0x7c00 != 0x7c00 else 0xff
        else:
            b[off:off + 2] = struct.pack("<H", value)
    else:
        w = {0: 4, 1: 2, 30: 2}[typ]
        off = (row * cols + (cols - 1 if block else 0)) * w
        b[off:off + w] = np.array([value], "<u2").view("<f2").astype("<f4").tobytes()[4 - w if typ == 30 else 0:][:w] if typ != 1 else struct.pack("<H", value)
    t[3] = bytes(b)
    return S.emit(head, tens)


def main():
    ap = argparse.ArgumentParser(usage=__doc__.split("\n")[0])
    ap.add_argument("tieops", type=os.path.abspath)
    ap.add_argument("--cosim", type=os.path.abspath)
    ap.add_argument("--looks", type=int, help="with --cosim: 1 if this pack's card looks at a prompt's rows by itself, 0 if not")
    ap.add_argument("--q35", action="store_true")
    ap.add_argument("--gemma", action="store_true")
    ap.add_argument("--nemotron", action="store_true")
    ap.add_argument("--gptoss", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    pre = [sys.executable, a.cosim, "--max-groups", "64", "--"] if a.cosim else []
    said = [""]
    with tempfile.TemporaryDirectory() as td:
        def run(path, ids, exact="0", chunk=512, fast="t"):
            with open(os.path.join(td, "ids"), "w") as f:
                f.write(",".join(map(str, ids)))
            dump = os.path.join(td, "logits")
            r = subprocess.run(pre + [a.tieops, path, "ids", "ids", "1"], cwd=td, capture_output=True, text=True, errors="replace", timeout=900,
                               env=dict(os.environ, TIE_MAX_SEQ="64", TIE_CHUNK=str(chunk), TIE_EXACT=exact, TIE_FAST=fast, TIE_ANY_WEIGHTS="1", **({"TIE_DUMP_LOGITS": dump} if a.cosim else {})))
            tok = next((x.split(":")[1].split(",")[0] for x in r.stdout.splitlines() if x.startswith("GEN_TOKENS:")), "nothing: " + r.stderr[-300:])
            said[0] = r.stderr
            if r.returncode:
                tok += ", then exit status %d" % r.returncode
            if a.cosim and tok == NONE and np.isfinite(np.fromfile(dump, "<f4")).all():
                tok = "no token, but finite logits"
            return tok, "damaged" in r.stderr

        def save(blob):
            p = os.path.join(td, "m.gguf")
            with open(p, "wb") as f:
                f.write(blob)
            return p

        files = [("Qwen3", untie(gen_gguf_mix()))]
        if a.q35:
            files.append(("Qwen3.5", untie(gen_fam_gguf.build_q35(np.random.default_rng(7)))))
        if a.gemma:                         # (its kernels: under test, TIE_FAST=t)
            files.append(("Gemma 4", gen_fam_gguf.build_gemma_moe(np.random.default_rng(7))))
        if a.nemotron:
            files.append(("Nemotron 3 Nano 4B", untie(gen_fam_gguf.build_nemotron(np.random.default_rng(7)))))
            files.append(("Nemotron 3.5 Lightning", untie(gen_fam_gguf.build_nemotron_moe(np.random.default_rng(7), True))))
        if a.gptoss:
            files.append(("gpt-oss", gen_fam_gguf.build_gptoss(np.random.default_rng(7))))
        few = [[5, 6, 7], [9]] if not a.cosim else [[5, 6, 7]]
        if a.show:
            for what, b in (("whole", files[0][1]), ("damaged", damage(files[0][1], "token_embd.weight", BAD))):
                print("%s: a prompt with the token: %s" % (what, run(save(b), [5, BAD, 6])[0]))
            return 0
        for fam, blob in files:
            tens = S.parse(blob)[1]
            whole = {tuple(p): run(save(blob), p) for p in few}
            check("%s: the whole file gives tokens and no warning" % fam, all(t.isdigit() and t != NONE and not s for t, s in whole.values()), repr(whole))
            tied = "output.weight" not in [t[0] for t in tens]
            token = BAD
            values = () if tied else ((0x7c00, 0, 0), (0xfc00, 1, 1), (0x7e00, -1, 0)) if not a.cosim else ((0x7c00, 0, 0),)
            for value, block, scale in values:
                p = save(damage(blob, "token_embd.weight", token, block, scale, value))
                got = [run(p, x) for x in (([token], [token, 5, 6], [5, token, 6], [5, 6, token]) if not a.cosim else ([5, token, 6],))]
                got += [run(p, x, chunk=3) for x in (([5, 6, 7, token, 8], [5, 6, token, 7, 8]) if not a.cosim else ())]
                check("%s: embedding of a token, scale %04x: no token for a prompt with it" % (fam, value), all(g == (NONE, True) for g in got), repr(got))
                got = {tuple(x): run(p, x) for x in few}
                check("%s:     the other prompts as from the whole file" % fam, all(got[k] == (whole[k][0], True) for k in got), repr((got, whole)))
            seen = set()
            for t in tens:                      # one tensor of each type and kind
                kind = (t[0].split(".")[-2] if t[0].startswith("blk.") else t[0], t[2])
                if t[0] == "token_embd.weight" or kind in seen or (a.cosim and t[0] != "blk.0.attn_v.weight"):
                    continue
                seen.add(kind)
                p = save(damage(blob, t[0], row=(int(np.prod(t[1])) // t[1][0]) - 1, block=-1, value=0x7e00))
                got = [run(p, x) for x in few]
                check("%s: %s (type %d): no token for any prompt" % (fam, t[0], t[2]), all(g == (NONE, True) for g in got), repr(got))
                if t[2] == MXFP4:
                    got = run(save(damage(blob, t[0], value=0x7bff)), few[0])
                    check("%s: %s, the largest finite scale: a token" % (fam, t[0]), got[0] != NONE and got[0].isdigit() and not got[1], repr(got))
            if a.cosim:
                got = run(save(blob), [5, token, 6], exact="t")
                check("%s: exact mode, the whole file: a token, and nothing said of its rows" % fam, got[0].isdigit() and got[0] != NONE and ROW not in said[0], repr((got, said[0][-300:])))
                most = int(whole[tuple(few[0])][0])                     # (as if this id and those behind it had no token: TIE_PICK)
                for mode in ("0", "t"):
                    os.environ["TIE_PICK"] = str(most)
                    tok = run(save(blob), few[0], exact=mode)[0]
                    del os.environ["TIE_PICK"]
                    x = np.fromfile(os.path.join(td, "logits"), "<f4")
                    check("%s: %s mode, the largest logit is an UNUSED id's: the largest of the others" % (fam, "exact" if mode == "t" else "fast"),
                          most > 0 and tok == str(x[:most].argmax()) and x.argmax() >= most, repr((tok, most, int(x.argmax()))))
                got = run(save(damage(blob, "token_embd.weight", token, 0, 0, 0x7e00)), [5, token, 6], exact="t")
                check("%s: exact mode, a row that isn't finite: no token, and it is said" % fam, got == (NONE, True) and ROW in said[0], repr((got, said[0][-300:])))
                got = run(save(damage(blob, "token_embd.weight", token)), [5, token, 6], fast="1")      # without a test's switch
                check("%s: by itself %s at a prompt's rows, as runtime/ops/look_cards.inc says" % (fam, "it looks" if a.looks else "it doesn't look"), got == (NONE, True) and (ROW in said[0]) == bool(a.looks),
                      repr((got, said[0][-300:])))
                continue
            for what, b, code in (("the whole file: a speed", blob, 0), ("a result that isn't finite: no speed", damage(blob, "output_norm.weight", value=0x7e00), 1)):
                r = subprocess.run([a.tieops, save(b), "bench", "8", "3", "1"], cwd=td, capture_output=True, text=True, errors="replace", timeout=900,
                                   env=dict(os.environ, TIE_MAX_SEQ="64", TIE_FAST="t", TIE_ANY_WEIGHTS="1"))
                check("%s: measured, %s" % (fam, what), r.returncode == code and ("no speed to measure" in r.stderr) == bool(code) == ("; decode " not in r.stderr), repr((r.returncode, r.stderr[-300:])))
            head, tens = S.parse(damage(blob, "token_embd.weight", token))
            p = save(S.emit(head, [t for t in tens if t[0] != "output.weight"]))
            got = [run(p, x) for x in few]
            check("%s: an embedding that is the LM head too: no token for any prompt" % fam, all(g == (NONE, True) for g in got), repr(got))
            for value in (0x7bff, 0xfbff):
                got = run(save(damage(blob, "token_embd.weight", token, 0, 0, value)), [5, token, 6])
                check("%s: the largest finite scale, %04x: a token" % (fam, value), got[0] != NONE and got[0].isdigit() and not got[1], repr(got))
            p = save(damage(blob, "token_embd.weight", token))
            got = [run(p, x, exact="t") for x in ([5, token, 6], few[0])]
            check("%s: exact mode looks, too: no token for a prompt with the damaged one" % fam, got[0] == (NONE, True), repr(got))
            check("%s:     and %s" % (fam, "none for any other, for the rows are the LM head's" if tied else "one for another prompt"),
                  got[1][1] and got[1][0].isdigit() and (got[1][0] == NONE) == tied, repr(got))
    print("test_finite_fast: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


def gen_gguf_mix():
    p = os.path.join(HERE, "../../../build/gguf/synth-g4-mix.gguf")
    if not os.path.exists(p):
        subprocess.run([sys.executable, gen_gguf.__file__, "--out", os.path.dirname(p)], check=True, stdout=subprocess.DEVNULL)
    with open(p, "rb") as f:
        return f.read()


if __name__ == "__main__":
    sys.exit(main())
