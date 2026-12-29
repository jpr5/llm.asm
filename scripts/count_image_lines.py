#!/usr/bin/env python3
"""How many lines of code the CPU images without an operating system are made of.

  python3 scripts/count_image_lines.py            both images: ARM64 and x86-64
  python3 scripts/count_image_lines.py --files    with every file and its lines
  python3 scripts/count_image_lines.py --tree DIR another source tree, such as the Linux kernel's

A line counts when it has code on it: blank lines and lines with only a comment don't.  The assembly is
what `make -n` says goes into the image, and every file that those include.  Files that the build writes
are left out (there are a few, all tables).  The HTTPS code is Rust and C from other projects, which
`make tls-sources` fetches and checks by sha256 (Linux only); without it only the assembly is counted.
Nothing is built.  Needs GNU make 4.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = [("ARM64", "aarch64", ["baremetal-a64-tls", "BM_ENGINE=asmllm"]),
          ("x86-64", "x86_64", ["baremetal-x86-nitro-tls", "BMX_ENGINE=asmllm"])]
INCLUDE = ["", "aarch64/baremetal/platform", "aarch64", "shared", "x86/baremetal/platform", "01-qwen3-inference",
           "aarch64/baremetal/engine", "x86/baremetal/engine"]
TREE = (".c", ".h", ".S", ".s", ".rs", ".py", ".sh", ".pl", ".dts", ".dtsi", ".y", ".l")


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def lines(text, marks):
    return sum(1 for l in text.split("\n") if l.strip() and not l.strip().startswith(marks))


def no_blocks(text):
    return re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def asm_lines(path):
    text = read(os.path.join(ROOT, path))
    if path.startswith("aarch64") or path.endswith(".s"):
        return lines(no_blocks(text), ("//", "#"))
    if re.search(r"^\s*//", text, re.M):
        return lines(text, ("//", ";"))
    return lines(text, (";",))


def c_lines(path):
    return lines(no_blocks(read(path)), ("//",))


def rust_lines(path):
    """without the tests at a file's end"""
    return lines(re.split(r"\n#\[cfg\(test\)\]\nmod \w+ \{", no_blocks(read(path)))[0], ("//",))


def includes(path, seen):
    if path in seen:
        return
    seen.add(path)
    for name in re.findall(r"""^\s*(?:%include|\.include)\s+["']([^"']+)""", read(os.path.join(ROOT, path)), re.M):
        for d in [os.path.dirname(path)] + INCLUDE:
            p = os.path.normpath(os.path.join(d, name))
            if os.path.isfile(os.path.join(ROOT, p)):
                includes(p, seen)
                break


def assembly(target):
    r = subprocess.run(["make", "-n", "-B"] + target, cwd=ROOT, capture_output=True, text=True)
    seen = set()
    for p in sorted(set(re.findall(r"(?<![\w./-])([\w./-]+\.(?:s|S|asm))(?=\s)", r.stdout))):
        p = os.path.normpath(p)
        if not p.startswith("build") and os.path.isfile(os.path.join(ROOT, p)):
            includes(p, seen)
    if not seen:
        sys.exit("make -n %s names no assembly:\n%s" % (" ".join(target), r.stderr[-600:]))
    return {p: asm_lines(p) for p in seen}


def crates(arch):
    """the crates that the image links, as cargo names them, from what make tls-sources fetched"""
    tls = os.path.join(ROOT, "build/tls")
    version = re.search(r"^rust\s+(\S+)", read(os.path.join(ROOT, "shared/tls/sources.pins")), re.M).group(1)
    cargo = "%s/rust-%s-%s/bin/cargo" % (tls, version, os.uname().machine)
    if not os.path.isfile(cargo):
        return None
    target = {"x86_64": "x86_64-unknown-none", "aarch64": "aarch64-unknown-none-softfloat"}[arch]
    env = dict(os.environ, CARGO_HOME=tls + "/cargo", PATH=os.path.dirname(cargo) + ":" + os.environ["PATH"])
    out = subprocess.run([cargo, "tree", "--offline", "--locked", "--manifest-path", ROOT + "/shared/tls/Cargo.toml",
                          "--target", target, "-e", "normal", "--prefix", "none"],
                         cwd="/", env=env, capture_output=True, text=True, check=True).stdout
    return sorted({"%s-%s" % (l.split()[0], l.split()[1].lstrip("v")) for l in out.splitlines() if len(l.split()) > 1})


def https(arch):
    """{part: {file: lines}}: the crates (their files for other cryptography libraries left out), HACL*, and ours"""
    names = crates(arch)
    if names is None:
        return None
    rust, hacl, ours = {}, {}, {}
    registry = os.path.join(ROOT, "build/tls/cargo/registry/src")
    for index in sorted(os.listdir(registry)):
        for name in names:
            for d, _, files in os.walk(os.path.join(registry, index, name, "src")):
                for f in files:
                    p = os.path.join(d, f)
                    q = os.path.relpath(p, os.path.join(registry, index))
                    if f.endswith(".rs") and "test" not in f and not re.search(r"/(tests?|ring|aws_lc_rs)(/|$)", os.path.dirname(q)):
                        rust[q] = rust_lines(p)
    for p in re.findall(r"^h\s+\S+\s+(\S+\.[ch])$", read(os.path.join(ROOT, "shared/tls/sources.pins")), re.M):
        hacl[p] = c_lines(os.path.join(ROOT, "build/tls/hacl", p))
    for d, _, files in os.walk(os.path.join(ROOT, "shared/tls")):
        for f in files:
            p = os.path.relpath(os.path.join(d, f), ROOT)
            if "/tests" not in p and "test" not in f and f.endswith((".rs", ".c", ".h")):
                ours[p] = (rust_lines if f.endswith(".rs") else c_lines)(os.path.join(ROOT, p))
    return {"Rust crates": rust, "HACL*, C": hacl, "TIE's own Rust and C": ours}


def tree(top):
    total = 0
    for d, _, files in os.walk(top):
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(TREE) and not os.path.islink(p):
                total += lines(read(p), ("#",)) if f.endswith((".py", ".sh", ".pl")) else c_lines(p)
    print("%s: %s lines" % (top, format(total, ",")))


def main(args):
    if args[:1] == ["--tree"] and len(args) == 2:
        return tree(args[1])
    if args not in ([], ["--files"]):
        sys.exit(__doc__)
    for name, arch, target in IMAGES:
        parts = assembly(target)
        platform = {p: n for p, n in parts.items() if "/platform/" in p}
        engine = {p: n for p, n in parts.items() if p not in platform}
        rows = {"engine": engine, "boot, drivers, TCP/IP, HTTP": platform}
        asm = sum(parts.values())
        web = https(arch)
        print("%s image: %s lines of assembly" % (name, format(asm, ",")))
        for part, files in list(rows.items()) + list((web or {}).items()):
            print("  %-29s %8s" % (part, format(sum(files.values()), ",")))
            if args:
                for p in sorted(files, key=lambda p: (-files[p], p)):
                    print("    %8s  %s" % (format(files[p], ","), p))
        if web:
            print("  %-29s %8s" % ("everything", format(asm + sum(sum(f.values()) for f in web.values()), ",")))
        else:
            print("  HTTPS not counted: run `make tls-sources` first, on Linux")


if __name__ == "__main__":
    main(sys.argv[1:])
