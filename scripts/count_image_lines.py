#!/usr/bin/env python3
"""How many lines of code the CPU images without an operating system are made of, layer by layer, as they are
built with HTTPS and without.

  python3 scripts/count_image_lines.py            the images of ARM64 and of x86-64
  python3 scripts/count_image_lines.py --files    with every file and its lines
  python3 scripts/count_image_lines.py --tree DIR another source tree, such as the Linux kernel's

A line counts when it has code on it: blank lines and lines with only a comment don't.  The assembly is
what `make -n` says goes into the image, and every file that those include, where the assembler looks for
it.  A file counts whole, also what only another build of it uses (%ifdef, features of a crate).  Every
file is in LAYERS below; one that isn't is an error, and so is one there that no image has.  Files that
the build writes are left out (there are a few, all tables).  The HTTPS code is Rust and C from other
projects, which `make tls-sources` fetches and checks by sha256 (Linux only); without it only the assembly
is counted.  Nothing is built.  Needs GNU make 4.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# with HTTPS, without
IMAGES = [("ARM64", "aarch64", ["baremetal-a64-tls", "BM_ENGINE=asmllm"], ["baremetal-a64", "BM_ENGINE=asmllm"]),
          ("x86-64", "x86_64", ["baremetal-x86-nitro-tls", "BMX_ENGINE=asmllm", "HOST_ARCH=x86_64"],
           ["baremetal-x86", "BMX_ENGINE=asmllm", "HOST_ARCH=x86_64"])]
# layer: directory: files.  .s is ARM64's, .asm x86-64's, .inc of either
A64, X86 = "aarch64/baremetal/platform", "x86/baremetal/platform"
LAYERS = {
    "engine, for every model": {
        "aarch64": """main.s transformer.s loader.s model_gate.s model_gate.inc gguf.s gguf_iq.inc gguf_what.s tokenizer.s pretok.s math.s matmul.s mmdual.s threads.s
            syscalls.s constants.inc keep.inc keep_state.inc pick.inc jgpick.inc logprobs.inc state.inc split.inc chat.inc jgfind.inc q8il.inc q8sel.inc q4.inc q40.inc q4ck.inc q4cm.inc q4g.inc q4il.inc
            q4kb.inc q6k.inc mx.inc nv.inc gablock.inc guess.s guess.inc
            guess_rows.inc""",
        "aarch64/baremetal/engine": "asmllm.s linux_abi.s",
        "01-qwen3-inference": "main.asm",
        "shared": """transformer.asm model_gate.asm model_gate.inc gguf.asm gguf_rows.inc gguf_iq.inc gguf_what.asm gguf_what.inc tokenizer.asm pretok.asm unicode.inc math.asm matmul.asm threads.asm syscalls.asm
            constants.inc limits.inc isa.inc state.inc split.inc wproto.inc pick.inc jgmake.inc jgpick.inc pickrec.inc keep.inc keep_state.inc keep_same.inc keep_rules.inc chat.inc jgfind.inc model_rules.inc finite_rules.inc iq3s_grid.inc iq_grids.inc ht_runs.inc matmul_fast.inc
            matmul_mx.inc matmul_nv.inc matmul_q40.inc matmul_q4g.inc matmul_q4k1v.inc matmul_q4k8.inc matmul_q4ka.inc
            matmul_q4kf.inc matmul_q4kf2.inc matmul_q4kfa.inc matmul_q4kv.inc matmul_q4x.inc matmul_q6k.inc matmul_q8e.inc
            q4ksel.inc guess.asm guess.inc guess_rows.inc guess_rules.inc""",
        "x86/baremetal/engine": "asmllm.asm linux_abi.asm"},
    # what single families add to it, and all their chat templates
    "model families": {
        "aarch64": "arch.s moe.inc gemma.inc gptoss.inc inkling.inc qwen4.inc ple.inc deepseek.inc gguf_ds.inc",
        "shared": "arch.asm yarn.inc nemoe.inc granite.inc gemma.inc gptoss.inc inkling.inc ple.inc deepseek.inc ds_rules.inc gguf_ds.inc chat_rules.inc"},
    "JSON answers": {"aarch64": "jgram.s", "shared": "jgram.asm"},
    # with PCI, Hyper-V's bus, the model check, the watchdog and the prompt on the serial console
    "boot and hardware": {
        A64: """pe.s efi.s cfg.s util.s acpi.s console.s kernel.s mmu.s smp.s main.s boot.s power.s pci.s smmu.s hv_call.s vmbus.s
            hv_ic.s verify.s parts.s watchdog.s bm.inc hv.inc date.inc""",
        X86: """efi.asm cfg.asm util.asm acpi.asm console.asm kernel.asm mmu.asm clock.asm clock_pick.asm clock_src.inc smp.asm
            boot.asm main.asm pci.asm pci_assign.asm hv_call.asm vmbus.asm hv_ic.asm power.asm verify.asm parts.asm watchdog.asm
            bm.inc hv.inc date.inc"""},
    # the cards, TCP/IP, and the clouds' metadata
    "network": {
        A64: "nic.s virtio_net.s ena.s ena_mmio.s gvnic.s gvnic_mmio.s netvsc.s net.s tcp.s siphash.s metadata.s",
        X86: """nic.asm virtio_net.asm ena.asm ena_mmio.asm gvnic.asm gvnic_mmio.asm netvsc.asm net.asm tcp.asm siphash.asm
            metadata.asm"""},
    "HTTP and API": {A64: "http.s api.s job.inc msgs.s tools.s rulevm.s vec.s embed.inc decide.s fmt.s keep.s", X86: "http.asm api.asm job.inc msgs.asm tools.asm rulevm.asm vec.asm embed.inc decide.asm fmt.asm keep.asm",
                     "shared": "decide_rules.inc pow10.inc request_fields.inc tool_rules.inc"},
    "proof and receipts": {A64: "receipt.s sha256.s tpm.s nitro.s",
                           X86: "receipt.asm sha256.asm tpm.asm evidence.asm evidence.inc nitro.asm"},
    "HTTPS": {A64: "tls.s", X86: "tls.asm"},
}
LAYER = {"%s/%s" % (d, f): layer for layer, dirs in LAYERS.items() for d, files in dirs.items() for f in files.split()}
# only another build includes them: for CPUs without AVX2; the x86-64 engine's Qwen3.5 build and GPUs
OTHER_BUILD = {"shared/sse2_compat.inc", "shared/moe.inc", "shared/qwen4.inc"}
NOTES = ("MR_NOTE", "CT_NOTE", "TR_NOTE", "IQ3_NOTE", "UC_NOTE", "P10_NOTE", "GR_NOTE")      # a comment that both assemblers read
TREE = (".c", ".h", ".S", ".s", ".rs", ".py", ".sh", ".pl", ".dts", ".dtsi", ".y", ".l")


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def lines(text, marks):
    return sum(1 for l in text.split("\n") if l.strip() and not l.strip().startswith(marks + NOTES))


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


def includes(path, dirs, seen):
    if path in seen or path in OTHER_BUILD:
        return
    seen.add(path)
    for name in re.findall(r"""^\s*(?:%include|\.include)\s+["']([^"']+)""", read(os.path.join(ROOT, path)), re.M):
        for d in [""] + dirs:                   # as both assemblers look for it
            p = os.path.normpath(os.path.join(d, name))
            if os.path.isfile(os.path.join(ROOT, p)):
                if not p.startswith("build"):
                    includes(p, dirs, seen)
                break


def assembly(target):
    r = subprocess.run(["make", "-n", "-B"] + target, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit("make -n %s:\n%s" % (" ".join(target), r.stderr[-600:]))
    seen = set()
    for command in r.stdout.replace("\\\n", " ").split("\n"):
        dirs = re.findall(r"(?<=\s)-I\s*(\S+)", command)
        for p in re.findall(r"(?<![\w./-])([\w./-]+\.(?:s|S|asm))(?=\s)", command):
            p = os.path.normpath(p)
            if not p.startswith("build") and os.path.isfile(os.path.join(ROOT, p)):
                includes(p, dirs, seen)
    if not seen:
        sys.exit("make -n %s names no assembly:\n%s" % (" ".join(target), r.stderr[-600:]))
    without = sorted(p for p in seen if p not in LAYER)
    if without:
        sys.exit("no layer in LAYERS (scripts/count_image_lines.py) for: " + " ".join(without))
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
    """{part: {file: lines}}: rustls and the crates it needs (their files for other cryptography libraries left
    out), HACL*, and ours"""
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
    own = {p: n for p, n in rust.items() if re.match(r"rustls-\d", p)}
    return {"rustls": own, "the crates that rustls needs": {p: n for p, n in rust.items() if p not in own},
            "HACL*": hacl, "TIE's own Rust and C": ours}


def number(n):
    return format(n, ",") if n else "-"


def row(name, full, plain, end=""):
    print("  %-38s %12s %12s%s" % (name, number(full), number(plain), end))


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
    images = [(name, arch, assembly(full), assembly(plain)) for name, arch, full, plain in IMAGES]
    unused = sorted(set(LAYER) - {p for _, _, full, plain in images for p in list(full) + list(plain)})
    if unused:
        sys.exit("in LAYERS (scripts/count_image_lines.py), but in no image: " + " ".join(unused))
    for name, arch, full, plain in images:
        web = https(arch)
        print("%-40s %12s %12s" % (name + " image, lines of code", "with HTTPS", "without"))
        for layer in LAYERS:
            files = sorted((p for p in {**full, **plain} if LAYER[p] == layer), key=lambda p: (-{**full, **plain}[p], p))
            row(layer + (", assembly" if layer == "HTTPS" else ""), sum(full.get(p, 0) for p in files), sum(plain.get(p, 0) for p in files))
            for p in files if args else []:
                row("", full.get(p, 0), plain.get(p, 0), "  " + p)
        row("all of the assembly", sum(full.values()), sum(plain.values()))
        for part, files in (web or {}).items():
            row("HTTPS: " + part, sum(files.values()), 0)
            for p in sorted(files, key=lambda p: (-files[p], p)) if args else []:
                row("", files[p], 0, "  " + p)
        if web:
            row("everything", sum(full.values()) + sum(sum(f.values()) for f in web.values()), sum(plain.values()))
        else:
            print("  the rest of HTTPS isn't counted: run `make tls-sources` first, on Linux")


if __name__ == "__main__":
    main(sys.argv[1:])
