#!/usr/bin/env python3
"""test_gate_weights.py TIEOPS [FILE ...] -- a weight that is not finite: the GPU runtime finds it as the file is uploaded, says which tensor
has it, and doesn't start, in exact mode and in fast mode (gpu/bm/runtime/ops/finite.inc).  TIEOPS: the runtime on the tracing driver
(scripts/gpu/trace/link.sh ops), so no GPU is needed.  FILE: names of gen_fam_gguf.py's files, or all that start.  Every kind of tensor and
weight type of each: the first number and the last one, in the last layer that has it; +inf, -inf and a NaN by turns.  Exit status 1 on a
failure."""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "../../../aarch64/tests"), os.path.join(HERE, "../../../scripts")]
import steps_test as S  # noqa: E402
from weights_test import BAD, FORM, NEVER, PLACES  # noqa: E402

# files and tensors of theirs that the runtime neither uploads nor runs, and why: the file has to start
UNREAD = [(r"synth-q35-(27b|ud)\.gguf", r"blk\.\d+\.nextn\..*", "Qwen3.5's layer for drafts isn't run (families/qwen35.asm nlayer)")]
SAYS = "ops: the model file is damaged: a value that is not finite in "


def main():
    ops, bad, tried, files = os.path.abspath(sys.argv[1]), 0, 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", tmp], check=True, stdout=subprocess.DEVNULL)
        ids = os.path.join(tmp, "ids")
        with open(ids, "w") as f:
            f.write(",".join(map(str, range(1, 21))))

        def run(blob, mode):
            path = os.path.join(tmp, "m.gguf")
            with open(path, "wb") as f:
                f.write(blob)
            r = subprocess.run([ops, path, "ids", ids, "2"], cwd=tmp, env=dict(os.environ, TIE_MAX_SEQ="1024", **{mode: "t"}), capture_output=True, timeout=120)
            err = r.stderr.decode(errors="replace")
            return [x[len(SAYS):] for x in err.split("\n") if x.startswith(SAYS)], "ops: ready" in err, err

        for name in sys.argv[2:] or sorted(x for x in os.listdir(tmp) if x.endswith(".gguf")):
            with open(os.path.join(tmp, name), "rb") as f:
                blob = f.read()
            modes = []
            for mode in "TIE_EXACT", "TIE_FAST":
                got, ready, err = run(blob, mode)
                if ready:
                    modes.append(mode)
                if got or sys.argv[2:] and not ready:
                    bad += 1
                    print("FAIL %s, %s, sound: %r" % (name, mode, err[-300:]))
            files += bool(modes)
            head, tens = S.parse(blob)
            last = {(re.sub(r"^blk\.\d+\.", "", t[0]), t[2]): i for i, t in enumerate(tens)}
            for (kind, t), i in last.items() if modes else ():
                if t not in PLACES or kind in NEVER:
                    continue
                size, weights, at, form = PLACES[t]
                n = 1
                for d in tens[i][1]:
                    n *= d
                for w, place in enumerate((at[0], (n // weights - 1) * size + at[-1])):
                    b = bytearray(tens[i][3])
                    struct.pack_into(FORM[form], b, place, BAD[form][(w + i) % len(BAD[form])])
                    mode = modes[(w + i) % len(modes)]
                    got, ready, err = run(S.emit(head, tens[:i] + [tens[i][:3] + [bytes(b)]] + tens[i + 1:]), mode)
                    tried += 1
                    unread = any(re.fullmatch(f, name) and re.fullmatch(x, tens[i][0]) for f, x, _ in UNREAD)
                    if (got, ready) != (([], True) if unread else ([tens[i][0]], False)):
                        bad += 1
                        print("FAIL %s, %s, %s in %s (type %d): %r, %r" % (name, mode, ("the first", "the last")[w], tens[i][0], t, got, err[-300:]))
    print("%s: %d files, %d with a weight that is not finite" % ("%d failures" % bad if bad else "ok", files, tried))
    return bad != 0 or not tried


if __name__ == "__main__":
    sys.exit(main())
