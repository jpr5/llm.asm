#!/usr/bin/env python3
"""test_contexts.py [TIEOPS]: every graph can be recorded at every context size, without a GPU.

A kernel can have a longest cache it reads; a pack whose rows all stop there has no kernel for the attention of a
longer one, and the model does not start on a card with room for it (Qwen3.5-35B-A3B in exact mode on an L40S, from
65,536 on, when 24 GB cards never got there). For small files of each family's types (gen_fam_gguf.py), their
context_length made 262,144: tieops with no GPU behind it (its "null" commands) records the decode graph and a
prompt's at each context, in fast and in exact mode. The context may come out smaller, and the engine then says so.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONTEXTS = [1 << k for k in range(9, 19)] + [4992, 65024, 99968]    # (the exact kernels of groups of 8 want a multiple of 32)


def main():
    tieops = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/gpu/ops/tieops"))
    bad = n = 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(HERE, "gen_fam_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        ids = os.path.join(d, "ids")
        with open(ids, "w") as f:
            f.write(",".join(str(300 + i) for i in range(40)))
        for name in sorted(x for x in os.listdir(d) if x.endswith(".gguf")):
            path = os.path.join(d, name)
            with open(path, "r+b") as f:
                b = f.read(1 << 16)
                at = b.index(b".context_length") + len(b".context_length")
                assert struct.unpack_from("<I", b, at)[0] == 4          # a u32
                f.seek(at + 4)
                f.write(struct.pack("<I", 1 << 18))
            # t: whatever GPU this is not. Fast mode's experts take the real files' shapes, not these
            for exact in ("t",) if "moe" in name else ("", "t"):
                wrong, less = [], set()
                for c in CONTEXTS:
                    env = dict(os.environ, TIE_MAX_SEQ=str(c), **({"TIE_EXACT": exact} if exact else {}))
                    r = subprocess.run([tieops, path, "nullids", ids, "2"], env=env, capture_output=True, timeout=300)
                    t = r.stderr.decode("utf-8", "replace")
                    n += 1
                    if r.returncode or "ops: ready" not in t or "no kernel" in t or "out of" in t:
                        wrong.append("%d: exit %d, %s" % (c, r.returncode, " ".join(re.findall(r"^ops: (?:no|out).*", t, re.M))[:90]))
                    less |= set(re.findall(r"^ops: context (\d+), the most", t, re.M))
                bad += bool(wrong)
                print("%s  %-22s %s%s%s" % ("FAIL" if wrong else "ok  ", name, "exact" if exact else "fast ",
                                            "  at most " + ", ".join(sorted(less)) if less else "", "  " + "; ".join(wrong) if wrong else ""), flush=True)
    print("test_contexts: %s (%d starts)" % ("%d FAILED" % bad if bad else "ok", n))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
