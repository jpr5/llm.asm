#!/usr/bin/env python3
"""cert_test.py -- exact mode selects exact-certified kernels only.

Builds the family's test driver (tests/exact/drv) with one kernel's
certification flag cleared (XC_<NAME>=0, docs/EXACT.md "Certification") and
runs the engine's own start-up selection through EXC_CERT: with exact output
asked for, a kernel the user forces is refused (-2) and an automatic choice
falls back to a certified kernel; without it (fast mode) nothing changes.
Then the engine binary itself: --kernel with an uncertified kernel and exact
output exits 1 with the error line before reading the model.

  cert_test.py --arch aarch64|x86_64 [--keep]
Python 3 standard library only.
"""
import argparse, os, shutil, struct, subprocess, sys, tempfile

HDR = 128
EXC_CERT = 29


def rec(args, out_len, data=b""):
    body = bytearray(HDR)
    off = 0
    if data:
        off = len(body)
        body += data + b"\0" * (-len(data) % 64)
    out_off = len(body)
    body += b"\xA5" * out_len
    body += b"\0" * (-len(body) % 64)
    a = list(args) + [0] * (12 - len(args))
    if data:
        a[2] = off
    struct.pack_into("<QQQQ", body, 0, EXC_CERT, len(body), out_off, out_len)
    struct.pack_into("<12q", body, 32, *a)
    return bytes(body)


def run_cert(drv, recs, sizes):
    p = subprocess.run([drv], input=b"".join(recs), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if p.returncode:
        raise SystemExit("driver %s exit %d: %s" % (drv, p.returncode, p.stderr.decode()))
    out, pos, res = p.stdout, 0, []
    for n in sizes:
        res.append(struct.unpack("<%dq" % (n // 8), out[pos:pos + n]))
        pos += n
    return res


def build(src, work, arch, xflags, what):
    tree = os.path.join(work, what)
    os.mkdir(tree)
    shutil.copy2(os.path.join(src, "Makefile"), tree)
    for d in ("shared", "aarch64", "tests/exact", "01-qwen3-inference"):       # (as plant.py: not what lies beside it)
        shutil.copytree(os.path.join(src, d), os.path.join(tree, d), symlinks=True, ignore=lambda at, names: {"aarch64": ("baremetal",), "tests/exact": ("gpu",)}.get(os.path.relpath(at, src), ()))
    shutil.copytree(os.path.join(src, "server", "internal", "modules"), os.path.join(tree, "server", "internal", "modules"))    # (the Makefile reads its list)
    b = os.path.join(tree, "build")
    if arch == "aarch64":
        tgt = [b + "/exact/a64/kx_a64-rt"]
        if what == "engine":
            tgt = [b + "/a64/dual/asm-llm"]
        flags = ["EXACT_A64_XFLAGS=" + xflags, "A64_MARCH=-march=armv8.2-a+dotprod+lse " + xflags]
    else:
        tgt = [b + "/exact/x86/kx_x86"]
        if what == "engine":
            tgt = [b + "/asm-llm"]
        flags = ["EXACT_X86_XFLAGS=" + xflags, "NASM=nasm " + xflags]
    p = subprocess.run(["make", "-s", "BUILD=" + b] + flags + tgt, cwd=tree,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3600)
    if p.returncode:
        raise SystemExit("build failed (%s %s):\n%s" % (what, xflags, p.stdout.decode()[-3000:]))
    return tgt[0]


def check(results, name, ok, detail):
    results.append(ok)
    print("%s %-62s %s" % ("PASS" if ok else "FAIL", name, detail))


def a64(src, work, results):
    WHY_TABLE, WHY_FORCED, WHY_EXACT = 0, 2, 7
    apple = b"0x610F0000\0"
    base = build(src, work, "aarch64", "", "base")
    r = run_cert(base, [rec([-1, -1, 1, 1, 1], 32, apple)], [32])[0]
    check(results, "all certified, exact, Apple row: il16sdot + q4il from the table",
          r == (0, 3, 1, WHY_TABLE), r)
    drv = build(src, work, "aarch64", "--defsym XC_IL16SDOT=0 --defsym XC_Q6I=0", "uncert")
    cases = [
        ("exact, --kernel il16sdot (uncertified): refused", [3, -1, 0, 1, 1], None, lambda r: r[0] == -2),
        ("fast, --kernel il16sdot (uncertified): selected", [3, -1, 0, 1, 0], None, lambda r: r[:2] == (0, 3)),
        ("exact, Apple row (il16sdot, q4il): falls back to r2pf512 + q4r1", [-1, -1, 1, 1, 1], apple,
         lambda r: r == (0, 2, 0, WHY_EXACT)),
        ("fast, Apple row: the table's il16sdot + q4il", [-1, -1, 1, 1, 0], apple, lambda r: r == (0, 3, 1, WHY_TABLE)),
        ("exact, --q4-kernel q4il (its Q6_K kernel q6i uncertified): refused", [-1, 1, 0, 1, 1], None,
         lambda r: r[0] == -2),
        ("exact, --kernel r2pf512 (certified): selected", [2, 0, 0, 1, 1], None, lambda r: r == (0, 2, 0, WHY_FORCED)),
    ]
    for name, args, data, ok in cases:
        r = run_cert(drv, [rec(args, 32, data or b"")], [32])[0]
        check(results, name, ok(r), r)
    eng = build(src, work, "aarch64", "--defsym XC_IL16SDOT=0 --defsym XC_IL8MMLA=0", "engine")
    for argv, want_rc, want in [
        (["--exact", "--kernel", "il16sdot", "-m", "/nonexistent"], 1, "not certified for exact mode"),
        (["--exact-q6", "--kernel", "il16sdot", "-m", "/nonexistent"], 1, "not certified for exact mode"),
        (["--fast", "--kernel", "il16sdot", "--cpu-info"], 0, "il16sdot"),
        (["--cpu-info", "--midr", "0x610F0000"], 0, "(exact mode: certified kernels)"),
    ]:
        p = subprocess.run([eng] + argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        out = p.stdout.decode(errors="replace").strip()
        check(results, "engine " + " ".join(argv), p.returncode == want_rc and want in out,
              "rc %d: %s" % (p.returncode, out.splitlines()[-1][:110] if out else ""))


def x86(src, work, results):
    vnni = "avx512_vnni" in open("/proc/cpuinfo").read()
    drv = build(src, work, "x86_64", "-DXC_AVX2=0", "noavx2")
    r = run_cert(drv, [rec([1], 8), ], [8])[0]
    check(results, "AVX2 rows uncertified: exact output refused (-2)", r[0] == -2, r)
    base = build(src, work, "x86_64", "", "base")
    r = run_cert(base, [rec([1], 8)], [8])[0]
    check(results, "all certified, --kernel avx2: AVX2 rows", r[0] == 0, r)
    if not vnni:
        print("SKIP the VNNI cases: this CPU has no AVX-512 VNNI")
    else:
        r = run_cert(base, [rec([2], 8)], [8])[0]
        check(results, "all certified, --kernel vnni: VNNI paths", r[0] >= 0 and (r[0] & 7) == 7, hex(r[0]))
        drv = build(src, work, "x86_64", "-DXC_VNNI1=0", "novnni1")
        r = run_cert(drv, [rec([2], 8)], [8])[0]
        check(results, "q8v_range uncertified, --kernel vnni: refused", r[0] == -2, r)
        r = run_cert(drv, [rec([0], 8)], [8])[0]
        check(results, "q8v_range uncertified, automatic: VNNI chunks, no q8v_range", r[0] >= 0 and r[0] & 5 == 5 and not r[0] & 2, hex(r[0]))
        drv = build(src, work, "x86_64", "-DXC_VNNI=0", "novnni")
        r = run_cert(drv, [rec([0], 8)], [8])[0]
        check(results, "VNNI kernels uncertified, automatic: AVX2 only", r[0] == 0, hex(r[0]))
    eng = build(src, work, "x86_64", "-DXC_VNNI=0 -DXC_VNNI1=0", "engine")
    for argv, want_rc, want in [
        (["--exact", "--kernel", "vnni", "--cpu-info"], 1 if vnni else 0, "not certified" if vnni else ""),
        (["--fast-prompt", "--kernel", "vnni", "--cpu-info"], 0, ""),
    ]:
        p = subprocess.run([eng] + argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        out = p.stdout.decode(errors="replace").strip()
        check(results, "engine " + " ".join(argv), p.returncode == want_rc and want in out,
              "rc %d: %s" % (p.returncode, out.splitlines()[-1][:110] if out else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["x86_64", "aarch64"])
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    work = tempfile.mkdtemp(prefix="exact-cert-")
    results = []
    try:
        (a64 if a.arch == "aarch64" else x86)(src, work, results)
    finally:
        if a.keep:
            print("kept " + work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    print("certification: %d passed, %d failed" % (sum(results), len(results) - sum(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
