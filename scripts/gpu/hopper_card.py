#!/usr/bin/env python3
"""hopper_card.py [--rehearse] [--out FILE]: the one file that tries TIE on an H100 or H200 (gpu/hopper/card.py)

FILE (build/gpu/hopper-card.pyz) is a Python program with all that it runs inside: the step player with its tapes, the
engine and its test program, the server, and Qwen3-4B's recorded answers.  Nothing of NVIDIA's, and no model.

The tapes are the DGX Spark's (gpu/spark/tapes) with Hopper's kernels in the place of Blackwell's, which have to be the
same instructions (tests/exact/gpu/test_sm90.py says it of the whole images; here of each kernel on a tape).

--rehearse: build/gpu/hopper-rehearsal.pyz, whose programs are linked with gpu/hopper/tests/fake_gpu.c and run under
gpu/hopper/tests/emu.py; it needs this checkout, build/asm-llm (make inference) and numpy.

Needs HOPPER=1 scripts/gpu/vfio.sh nvidia-linux first (what it built is packed), gcc, nasm, GNU ld, Go; x86-64 Linux."""
import argparse
import hashlib
import json
import lzma
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, *p.split("/")) for p in ("scripts/gpu/xemu", "tests/exact/gpu")]
G = os.path.join(ROOT, "build", "gpu")
H = os.path.join(ROOT, "gpu", "hopper")
NV = os.path.join(G, "ops_sm90-src", "00-engine", "kernels", "sm86", "dense", "build")
ANSWERS = "qwen3-4b-q4_k_m"


def run(*a, **k):
    subprocess.run([str(x) for x in a], check=True, **k)


def tape(path, image, syms):
    """A tape with Hopper's kernels: the same file but for the bytes of its code"""
    import test_sm90
    b = bytearray(lzma.open(path).read())
    codes, names, p = {}, {}, 64
    while p < len(b):
        kind, _, va, n, _ = struct.unpack_from("<IIQQQ", b, p)
        p += 32
        if kind == 1:
            codes.setdefault(va, []).append((p, n))
            p += n + 7 & ~7
        elif kind == 2:
            q = p + 32
            code = struct.unpack_from("<Q", b, q + 192)[0] & (1 << 49) - 1
            names[code] = bytes(b[p:p + 32]).rstrip(b"\0").decode()
            p += 288
        elif kind == 4:
            p += 64
    for va, name in names.items():
        for at, n in codes[va]:
            new = image[syms[name]:syms[name] + n]
            for i in range(0, n - 15, 16):
                x, y = (int.from_bytes(z[i:i + 16], "little") for z in (new, b[at:at + n]))
                if not test_sm90.same(x, y):
                    raise SystemExit("%s: %s is not today's kernel: %#x" % (path, name, i))
            b[at:at + n] = new
    return bytes(b), len(names)


def small(w):
    d = os.path.join(w, "tests", "exact", "answers")
    gguf = os.path.join(ROOT, "build", "gguf", "synth-g4-mix.gguf")
    blob = open(gguf, "rb").read()
    say = lambda t, n, **k: {"path": "/v1/chat/completions", "body": dict({"messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0}, **k)}
    with open(os.path.join(d, "requests.json"), "w") as f:
        json.dump({"chat": {"short": say("Hi", 2), "sampled": say("One, two", 2, temperature=0.8, top_p=0.9, seed=1234)}}, f)
    os.remove(os.path.join(d, "recorded", ANSWERS + ".json"))
    m = {"family": "qwen3", "arithmetic": "tie-exact/" + open(os.path.join(ROOT, "server", "exact.version")).read().strip(),
         "model": {"repo": "-", "revision": "-", "file": os.path.basename(gguf), "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()},
         "requests": "chat", "answers": {}, "engines": []}
    with open(os.path.join(d, "recorded", "synth.json"), "w") as f:
        json.dump(m, f)
    run(sys.executable, os.path.join(w, "tests", "exact", "answers.py"), "record", "--server", os.path.join(w, "bin", "server"), "--engine",
        os.path.join(ROOT, "build", "asm-llm"), "--models", os.path.dirname(gguf), "--add", "x86-64", "--where", "a rehearsal", "--only", "synth")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    import elfimg
    if not os.path.exists(os.path.join(G, "bm", "nvidia-linux", "nvrm_v90.o")):
        sys.exit("hopper_card.py: the engine has no kernels for Hopper: HOPPER=1 sh scripts/gpu/vfio.sh nvidia-linux first")
    out = a.out or os.path.join(G, "hopper-rehearsal.pyz" if a.rehearse else "hopper-card.pyz")
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "w")
        os.makedirs(os.path.join(w, "bin"))
        o = lambda n: os.path.join(d, n)
        run("gcc", "-O2", "-Wall", "-c", os.path.join(H, "play.c"), "-o", o("play.o"))
        run("nasm", "-Werror", "-f", "elf64", "-I" + os.path.join(ROOT, "gpu/bm/runtime/ops/encoders") + "/", "-o", o("qmd.o"), os.path.join(H, "qmd.asm"))
        fake = []
        if a.rehearse:
            run("gcc", "-O2", "-Wall", "-ffreestanding", "-fno-stack-protector", "-fno-pic", "-mno-red-zone", "-mgeneral-regs-only",
                "-c", os.path.join(H, "tests", "fake_gpu.c"), "-o", o("fake.o"))
            fake = ["-z", "muldefs", o("fake.o")]
        run("gcc", "-static", "-no-pie", "-s", "-z", "noexecstack", "-o", os.path.join(w, "bin", "play"), o("play.o"), o("qmd.o"), *fake,
            os.path.join(NV, "nvrm.o"), os.path.join(NV, "syscalls.o"))
        env = dict(os.environ, NVRM_OBJ=o("fake.o"))
        for name, built, link in (("tieops", "ops_sm90/tieops", ("link120.sh", "ops90")), ("tie-gpu", "vfio/nvidia-linux/tie-gpu", ("link.sh", "gpu90"))):
            to = os.path.join(w, "bin", name)
            if a.rehearse:
                run("sh", os.path.join(ROOT, "scripts/gpu/trace", link[0]), link[1], to, env=env, stdout=subprocess.DEVNULL)
            else:
                shutil.copy(os.path.join(G, *built.split("/")), to)
                run("strip", to)
        run("go", "build", "-trimpath", "-ldflags=-s -w", "-o", os.path.join(w, "bin", "server"), ".", cwd=os.path.join(ROOT, "server"), env=dict(os.environ, CGO_ENABLED="0"))
        image, syms = elfimg.load(os.path.join(G, "ops_sm90", "ops_pack.o"))
        os.makedirs(os.path.join(w, "tapes"))
        for name in ("qwen3", "qwen35", "qwen3-new"):
            b, n = tape(os.path.join(ROOT, "gpu", "spark", "tapes", name + ".xz"), image, syms)
            with open(os.path.join(w, "tapes", name + ".xz"), "wb") as f:
                f.write(lzma.compress(b))
            print("%s: %d kernels are Hopper's" % (name, n))
        for f in ("tests/exact/answers.py", "tests/exact/answers/families.json", "tests/exact/answers/requests.json",
                  "tests/exact/answers/recorded/%s.json" % ANSWERS, "server/exact.version", "LICENSE"):
            os.makedirs(os.path.dirname(os.path.join(w, f)), exist_ok=True)
            shutil.copy(os.path.join(ROOT, f), os.path.join(w, f))
        if a.rehearse:                          # a small model in its place, with two short answers of the CPU engine's
            small(w)
        commit = subprocess.run(["git", "-C", ROOT, "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
        with open(os.path.join(w, "commit"), "w") as f:
            f.write("%s\n%s\n" % (commit, ROOT if a.rehearse else ""))
        shutil.copy(os.path.join(H, "card.py"), os.path.join(w, "__main__.py"))
        with open(out, "wb") as f:
            f.write(b"#!/usr/bin/env python3\n")
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
                for base, _, files in sorted(os.walk(w)):
                    for n in sorted(files):
                        p = os.path.join(base, n)
                        z.write(p, os.path.relpath(p, w))
        os.chmod(out, 0o755)
    print("%s: %d bytes, commit %s" % (out, os.path.getsize(out), commit))


if __name__ == "__main__":
    main()
