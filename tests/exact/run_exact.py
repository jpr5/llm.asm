#!/usr/bin/env python3
"""run_exact.py -- the exact-contract golden suite's harness (docs/EXACT.md).

Feeds the golden records (tests/exact/exc_proto.h, written by exact_gen from
the reference) to one family's driver, once per kernel variant, and requires
the driver's output bytes to equal the reference's, record by record.

  run_exact.py --golden DIR --driver NAME=CMD[@SELECT] [--driver ...]
               [--groups GLOB,GLOB] [--skip-groups GLOB] [--require-bits N] [--skips]

SELECT is a comma-separated list of EXC_SELECT arguments (a0,a1,...): the
record is put first, its 8-byte status is checked (x86: matmul_isa_init's
bits, which must include --require-bits / the variant's own mask after a
colon, e.g. 2:3 = mode 2 and bits 0|1; arm64: 0, or -1 = not available on
this CPU, reported as SKIP). --skips: the driver takes a file name as its last
argument and writes there the numbers of the records it has no kernel for; they
are counted, not compared, and a group of nothing else is a SKIP.
Exit status 1 if any record differs, if a driver doesn't answer when it is asked for its
selection (that is no "not on this CPU"), if there are no groups, or if nothing passed.
Python 3 standard library only.
"""
import argparse, fnmatch, os, shlex, struct, subprocess, sys, tempfile

HDR = 128
EXC_SELECT = 30
EDGE = ("edge_",)


def load_group(gdir, name):
    with open(os.path.join(gdir, name + ".bin"), "rb") as f:
        blob = f.read()
    with open(os.path.join(gdir, name + ".exp"), "rb") as f:
        exp = f.read()
    recs = []
    with open(os.path.join(gdir, name + ".idx")) as f:
        for line in f:
            label, op, olen = line.rstrip("\n").split("\t")
            recs.append((label, int(op), int(olen)))
    return blob, exp, recs


def select_record(args):
    a = [int(x, 0) for x in args]
    a += [0] * (12 - len(a))
    rec = bytearray(HDR + 64)
    struct.pack_into("<QQQQ", rec, 0, EXC_SELECT, len(rec), HDR, 8)
    struct.pack_into("<12q", rec, 32, *a[:12])
    return bytes(rec)


def first_diff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


def describe(label, op, got, want):
    i = first_diff(got, want)
    w = i // 4 * 4
    g4, e4 = got[w:w + 4], want[w:w + 4]
    msg = "byte %d of %d" % (i, len(want))
    if len(g4) == 4 and len(e4) == 4:
        gf, ef = struct.unpack("<f", g4)[0], struct.unpack("<f", e4)[0]
        msg += ", f32 #%d got %r (%08x) want %r (%08x)" % (
            w // 4, gf, struct.unpack("<I", g4)[0], ef, struct.unpack("<I", e4)[0])
    nd = sum(1 for k in range(0, min(len(got), len(want)) - 3, 4) if got[k:k + 4] != want[k:k + 4])
    return "%s: %s; %d words differ" % (label, msg, nd)


def run_one(cmd, sel, blob, timeout):
    data = (select_record(sel) if sel else b"") + blob
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--driver", action="append", required=True)
    ap.add_argument("--run", default="", help="prefix command (e.g. qemu-x86_64)")
    ap.add_argument("--groups", default="")
    ap.add_argument("--skip-groups", default="")
    ap.add_argument("--edge", choices=["report", "require", "skip"], default="report",
                    help="edge_* groups (outside the contract's domain or documented gaps): "
                         "report differences without failing (default), require them, or skip")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-show", type=int, default=5)
    ap.add_argument("--skips", action="store_true", help="the driver says which records it has no kernel for")
    a = ap.parse_args()

    names = sorted(f[:-4] for f in os.listdir(a.golden) if f.endswith(".bin"))
    if a.groups:
        want = a.groups.split(",")
        names = [n for n in names if any(fnmatch.fnmatchcase(n, w) for w in want)]
    skip = [s for s in a.skip_groups.split(",") if s]
    names = [n for n in names if not any(fnmatch.fnmatchcase(n, s) for s in skip)]
    if a.edge == "skip":
        names = [n for n in names if not n.startswith(EDGE)]
    if not names:
        print("FAIL no group of %s is left to compare" % a.golden)
        return 1
    groups = {n: load_group(a.golden, n) for n in names}

    fails = skips = passes = 0
    edge_notes = []
    for spec in a.driver:
        name, _, rest = spec.partition("=")
        cmdstr, _, selstr = rest.partition("@")
        sel, need = None, 0
        if selstr:
            s, _, nb = selstr.partition(":")
            sel = s.split(",")
            need = int(nb, 0) if nb else 0
        cmd = shlex.split(a.run) + shlex.split(cmdstr)
        if sel:
            rc, out, err = run_one(cmd, sel, b"", a.timeout)
            if rc != 0 or len(out) != 8:
                print("FAIL %-22s select %s: no answer, %d bytes (rc %d) %s" % (name, ",".join(sel), len(out), rc, err.decode(errors="replace").strip()[:200]))
                fails += 1
                continue
            st = struct.unpack("<q", out)[0]
            if st < 0 or (st & need) != need:
                print("SKIP %-22s select %s -> %s (needs bits 0x%x)" % (name, ",".join(sel), st, need))
                skips += 1
                continue
            print("     %-22s select %s -> 0x%x" % (name, ",".join(sel), st))
        for g in names:
            blob, exp, recs = groups[g]
            none = set()
            if a.skips:
                with tempfile.NamedTemporaryFile("r") as f:
                    rc, out, err = run_one(cmd + [f.name], sel, blob, a.timeout)
                    none = {int(x) - bool(sel) for x in open(f.name).read().split()}
            else:
                rc, out, err = run_one(cmd, sel, blob, a.timeout)
            if sel:
                out = out[8:]
            bad, pos = [], 0
            if not recs or none - set(range(len(recs))):
                bad.append("records without a kernel: %s, of %d" % (sorted(none), len(recs)))
            for i, (label, op, olen) in enumerate(recs):
                got, w = out[pos:pos + olen], exp[pos:pos + olen]
                if got != w and i not in none:
                    bad.append(describe(label, op, got, w) if len(got) == len(w) else "%s: output missing (driver rc %d)" % (label, rc))
                pos += olen
            if len(out) != pos and not bad:
                bad.append("%d bytes of output, not %d" % (len(out), pos))
            edge = g.startswith(EDGE)
            if rc != 0 and not bad:
                bad.append("driver exit %d: %s" % (rc, err.decode(errors="replace").strip()[:200]))
            if not bad and len(none) == len(recs):
                print("SKIP %-22s %-18s no kernel" % (name, g))
                skips += 1
                continue
            if not bad:
                print("PASS %-22s %-18s %4d records%s" % (name, g, len(recs) - len(none), ", %d without a kernel" % len(none) if none else ""))
                passes += 1
                continue
            tag = "NOTE" if edge and a.edge == "report" else "FAIL"
            print("%s %-22s %-18s %d of %d records differ" % (tag, name, g, len(bad), len(recs)))
            for b in bad[:a.max_show]:
                print("       " + b)
            if tag == "FAIL":
                fails += 1
            else:
                edge_notes.append((name, g, len(bad)))
    print("exact contract: %d passed, %d failed, %d variants skipped%s" % (
        passes, fails, skips, ", %d edge groups differ (reported, not failed)" % len(edge_notes) if edge_notes else ""))
    if not passes:
        print("FAIL nothing was compared")
    return 1 if fails or not passes else 0


if __name__ == "__main__":
    sys.exit(main())
