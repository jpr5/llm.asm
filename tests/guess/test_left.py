#!/usr/bin/env python3
"""test_left.py --bin ASM-LLM [--model FILE ..] [--alone FILE ..] [--nm NM]: a request leaves nothing in the memory of the guessing layer (mtp.inc).

The engine (one with its symbols: mk/ways.mk) answers a request with the layer's guesses, and a shorter one behind it; and then so with four at the
same time, each in its slot.  After each, the layer's outputs, inputs, scores, keys and values are read out of the running engine (/proc/PID/mem), of every slot
(its record, mtp_rec or the one in mtp_recs): every byte is 0.
Then the same with a copy of the engine whose mtp_wipe returns at once: what is left there has to show, or this test would see nothing.
Linux, an engine for this machine (no emulator)."""
import argparse
import os
import struct
import sys
import tempfile
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
from planted_engine import planted, symbols  # noqa: E402

TEXT = "one two three one two three one two three "


def look(engine, model, sym, halves, fault, at):
    bad = 0
    size = sym["mtp_rec_end"] - sym["mtp_rec"]
    for mode, slots in ((m, s) for m in ("--exact", "--fast") for s in at):
        e = bench.Engine(types.SimpleNamespace(run="", engine=engine, model=model, ctx=512, threads=2), mode + " --guess auto --guess-layer 3", slots)
        with open("/proc/%d/mem" % e.p.pid, "rb", 0) as m:
            def read(at, n):
                m.seek(at)
                b = b""
                while len(b) < n:
                    b += m.read(n - len(b))
                return b

            def parts():
                """what the layer has: {name: bytes}"""
                kvb, = struct.unpack("<Q", read(sym["mtp_kvb"], 8))
                hand, = struct.unpack("<I", read(sym["mtp_slot"], 4))
                out = {}
                for s in range(slots):
                    rec = read(sym["mtp_rec"] if s == hand else sym["mtp_recs"] + s * size, size)
                    h, eh, lg, kv = (struct.unpack_from("<Q", rec, sym[n] - sym["mtp_rec"])[0] for n in ("mtp_h", "mtp_eh", "mtp_lg", "mtp_kv"))
                    if h:
                        out.update({"slot %d's outputs" % s: read(h, eh - h), "slot %d's inputs" % s: read(eh, lg - eh), "slot %d's scores" % s: read(lg, 98304 * 4),
                                    "slot %d's keys and values" % s: read(kv, halves * kvb), "slot %d's tokens" % s: rec[sym["mtp_t"] - sym["mtp_rec"]:][:128]})
                return out

            for n, most in ((1, 40), (2, 7)):
                e.ask([TEXT * n + "four " * i for i in range(slots)], most, 0)
                left, end = parts(), time.monotonic() + 3
                while any(map(any, left.values())) and time.monotonic() < end:      # (the engine clears up behind the answer's last frame)
                    time.sleep(0.05)
                    left = parts()
                dirty = ["%s (%d of %d bytes)" % (k, len(v) - v.count(0), len(v)) for k, v in left.items() if any(v)]
                ok = len(left) == 5 * slots and bool(dirty) == fault        # (each slot had the layer)
                bad += not ok
                print("%s %s, %d at a time%s, request %d: %s" % ("ok  " if ok else "FAIL", mode, slots, ", mtp_wipe does nothing" if fault else "", n, "the layer never ran" if not left else "left: " + ", ".join(dirty) if dirty else
                                                 "nothing left in %d bytes" % sum(map(len, left.values()))), flush=True)
        e.p.stdin.close()
        e.p.wait()
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", default=[], action="append")
    ap.add_argument("--alone", default=[], action="append", help="a model that runs one request at a time, whatever the slots")
    ap.add_argument("--nm", default="nm")
    a = ap.parse_args()
    sym = symbols(a.nm, a.bin)
    halves = 1 if "mtp_tab" in sym else 2       # (mtp_kvb: x86-64's is keys and values together, ARM64's one of the two)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="left-") as tmp:
        dumb = planted(a.bin, sym["mtp_wipe"], os.path.join(tmp, "engine"))
        for model, at in [(m, (1, 4)) for m in a.model] + [(m, (1,)) for m in a.alone]:
            print(os.path.basename(model))
            bad += look(a.bin, model, sym, halves, False, at) + look(dumb, model, sym, halves, True, at)
    print("test_left: %s" % ("%d wrong" % bad if bad else "nothing of a request stays with the layer"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
