#!/usr/bin/env python3
"""test_gate_weights.py TIEOPS -- a weight in front of a sigmoid gate that is not finite: the GPU runtime finds it as the file is
uploaded, in exact mode too, and gives no answer (gpu/bm/runtime/ops/finite.inc).  TIEOPS: the runtime on the tracing driver
(scripts/gpu/trace/link.sh ops), so no GPU is needed.  Exit status 1 on a failure."""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "../../../aarch64/tests"), os.path.join(HERE, "../../../scripts")]
import steps_test as S  # noqa: E402

# a scale in FP16 of the last row's last block, by type: a block's bytes and where the scale is
SCALE = {8: (34, 0), 12: (144, 0), 13: (176, 0), 14: (210, 208)}
FILES = {"synth-mu-g16.gguf": ["attn_gate"], "synth-ink-g3.gguf": ["attn_gate"], "synth-q35-g4.gguf": ["attn_q", "ssm_beta"]}
SAYS = b"the model file is damaged: a value that is not finite in "


def main():
    ops, bad = os.path.abspath(sys.argv[1]), 0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", tmp], check=True, stdout=subprocess.DEVNULL)
        ids = os.path.join(tmp, "ids")
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, 21))))

        def said(blob, mode):
            path = os.path.join(tmp, "m.gguf")
            with open(path, "wb") as f:
                f.write(blob)
            r = subprocess.run([ops, path, "ids", ids, "2"], cwd=tmp, env=dict(os.environ, TIE_MAX_SEQ="1024", **{mode: "t"}), capture_output=True, timeout=120)
            return [x[len(b"ops: " + SAYS):].decode() for x in r.stderr.split(b"\n") if x.startswith(b"ops: " + SAYS)], r.stderr

        for name, gates in FILES.items():
            with open(os.path.join(tmp, name), "rb") as f:
                blob = f.read()
            head, tens = S.parse(blob)
            for mode in "TIE_EXACT", "TIE_FAST":
                got, err = said(blob, mode)
                if got or b"ops: ready" not in err:
                    bad += 1
                    print("FAIL %s, %s, sound: %r" % (name, mode, err[-300:]))
            for gate in gates:
                i = next(i for i, t in enumerate(tens) if t[0].endswith("." + gate + ".weight") and t[2] in SCALE)
                size, at = SCALE[tens[i][2]]
                for what in 0x7C00, 0xFC00, 0x7E00:
                    b = bytearray(tens[i][3])
                    end = len(b) - len(b) % size
                    b[end - size + at:end - size + at + 2] = struct.pack("<H", what)
                    for mode in "TIE_EXACT", "TIE_FAST":
                        got, err = said(S.emit(head, tens[:i] + [tens[i][:3] + [bytes(b)]] + tens[i + 1:]), mode)
                        if got != [tens[i][0]]:
                            bad += 1
                            print("FAIL %s, %s, %04x in %s: %r" % (name, mode, what, tens[i][0], got or err[-300:]))
    print("%s: weights in front of a gate" % ("%d failures" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
