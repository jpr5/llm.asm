#!/usr/bin/env python3
"""plant.py GROUP [--before] [--only TEXT] [--list] -- would the tests of this folder see the next mistake?

Each line of PLANTS takes one check out of a reader, or gives a product too few bits, in this checkout: so run it in a copy that
nobody else builds in, after make test-readers-cpu test-readers-gpu there, which make the files. The group's tests run on it and have to fail; the source is put back. A plant whose text is no longer in
the source is an error: give it the new text, or another check. --before: the tests that were there before this folder (in a copy of the commit before it).

  x86, a64     the CPU engines, on a machine of that kind       go      tie check (either machine)
  gpu          the GPU engines without a GPU (x86-64)           nv      the ARM64 engine for NVIDIA's driver
  noos-x86, noos-a64   what the no-OS images make of the firmware, the network and requests       net   the GPU images' network
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN = "python3 tests/readers/run.py --first --guard build/guard_run "
FUZZ = "make test-hostile-files && make -j4 fuzz-files FUZZ_FILES_SECONDS=${PLANT_SECONDS:-120}"
GROUPS = {                              # group: (its tests, those before this folder)
    "x86": ("make -s -j4 build/asm-llm build/asm-llm-qwen35 || exit 99; " + RUN + "--x86 build/asm-llm --x86-35 build/asm-llm-qwen35 && make test-hostile-files", FUZZ),
    "a64": ("make -s -j4 build/a64/dual/asm-llm || exit 99; " + RUN + "--a64 build/a64/dual/asm-llm && make test-hostile-files", FUZZ),
    "gpu": ("{ sh scripts/gpu/null_linux.sh && sh scripts/gpu/ops.sh && sh scripts/gpu/trace/link.sh ops build/hostile-gpu/tieops-trace; } > /dev/null || exit 99; " + RUN +
            "--gpu build/gpu/vfio/null-linux/tie-gpu --trace build/hostile-gpu/tieops-trace --with build/readers/cpu.json", "make test-gpu-hostile-files HOSTILE_SECONDS=${PLANT_SECONDS:-0} && make test-gpu-widths"),
    "nv": (RUN + "--nv", "make test-gpu-hostile-nv"),
    "go": ("make -s build/tie || exit 99; python3 tests/readers/run.py --first --go build/tie", "cd server && go test ./internal/imagebuild ./cmd/tie"),
    "noos-x86": ("make test-firmware-x86 test-input-attack-x86", "make test-firmware-x86 test-vec-attack-x86 test-baremetal-net-x86"),
    "noos-a64": ("make test-firmware-a64 test-input-attack-a64", "make test-firmware-a64 test-vec-attack-a64 test-baremetal-net-a64"),
    "net": ("make fuzz-net fuzz-net-run FUZZ_SECONDS=30",) * 2,
}
G86, G64, GPU, MTL, RT = "shared/gguf.asm", "aarch64/gguf.s", "shared/model_gate.asm", "gpu/metal/gguf.s", "gpu/bm/runtime/ops/"
P86, P64 = "x86/baremetal/platform/", "aarch64/baremetal/platform/"
PLANTS = [  # group, name, file, the text, what takes its place (then more files, where several checks do the same). Not here, for
# nothing comes of them: the ARM64 loader's looks at a tensor's end and a text's length (it reads files, and a read past the end fails), and
# gpu/arm64/q4.s's at the table's rows (the graph program has looked before).
    ("x86", "Qwen4: heads times width in 32 bits", G86, "    imul    rcx, rdx\n    mov     edx, r14d\n    cmp     rcx, rdx\n", "    imul    ecx, edx\n    mov     edx, r14d\n    cmp     ecx, edx\n"),
    ("x86", "Gemma 4: any number of experts a token", G86, "    cmp     rax, GM_MAX_K\n    ja      .moe\n", ""),
    ("x86", "Gemma 4: experts of any width", G86, "    cmp     rax, MODEL_MAX_K / 2\n    ja      .moe\n", ""),
    ("x86", "a tensor that ends behind the file", G86, "    sub     rcx, rax\n    cmp     r8, rcx\n    ja      .range\n", ""),
    ("x86", "a key twice", G86, "    jc      .kv_twice\n", ""),
    ("x86", "KV heads in the low byte", G86, "    cmp     rax, 255                    ; (a byte each)\n    ja      .shape\n", ""),
    ("x86", "a vocabulary of any size", G86, "    cmp     eax, GG_MAX_VOCAB\n    jae     .vocab\n", ""),
    ("x86", "Gemma 4: a cap that hides a NaN", "shared/gemma.inc", "    vsubps  ymm2, ymm6, ymm6            ; no bit of a finite v; an infinity or a NaN stays one\n    vorps   ymm1, ymm1, ymm2            ; (NaN), for the check of the logits\n", ""),
    ("a64", "Gemma 4: a cap that hides a NaN", "aarch64/gemma.inc", "        fsub    v5.4s, v20.4s, v20.4s           // no bit of a finite v; an infinity or a NaN stays\n        fsub    v4.4s, v21.4s, v21.4s           // one (NaN), for the check of the logits\n        orr     v2.16b, v2.16b, v5.16b\n        orr     v3.16b, v3.16b, v4.16b\n", ""),
    ("a64", "an array's bytes in 64 bits, unseen", G64, "        umulh   x10, x0, x9\n        cbnz    x10, 8f\n", ""),
    ("a64", "a stack's product in 64 bits, unseen", G64, "        umulh   x12, x11, x13\n        cbnz    x12, 8f\n", ""),
    ("a64", "Qwen's mixtures: any number of experts a token", G64, "        sub     x13, x10, #1\n        cmp     x13, #MOE_MAX_K\n        b.hs    2f\n        cmp     x10, x9\n        b.hi    2f\n        cbz     x11, 2f\n        tst     x11, #255\n", "        cmp     x10, x9\n        b.hi    2f\n        cbz     x11, 2f\n        tst     x11, #255\n"),
    ("a64", "Gemma 4: any number of experts a token", G64, "        cmp     x11, #GM_MAX_K\n        b.hi    92f\n", ""),
    ("a64", "Gemma 4: any number of experts", G64, "        cmp     x10, #GM_MAX_E\n        b.hi    92f\n", ""),
    ("a64", "KV heads in the low byte", G64, "        cmp     x14, #255                       // (a byte each)\n        b.hi    93f\n", ""),
    ("gpu", "a tensor that ends behind the file", GPU, "    cmp     rsi, rcx\n    ja      gt_out\n", ""),
    ("gpu", "a tensor's bytes in 64 bits, unseen", GPU, "    mul     rdi\n    jc      .size\n", "    mul     rdi\n"),
    ("gpu", "Qwen4: rows that the table doesn't have", RT + "families/qwen4.asm", " && rows(ptab) >= ends(@ple.head_offsets, @ple.head_vocab_sizes)", ""),
    ("gpu", "Qwen4: n-gram rows of any width", RT + "families/qwen4.asm", " && ple_w == dim", ""),
    ("gpu", "Qwen3.5's mixture: any number of experts", RT + "families/qwen35moe.asm", " && nexp <= 512", ""),
    ("gpu", "Qwen4: any low rank", RT + "families/qwen4.asm", " && lr <= 4096", ""),
    ("gpu", "Gemma 4: heads of any width", RT + "families/gemma4.asm", " && hds <= 512", ""),
    ("gpu", "Muse: the other layers' base", RT + "families/muse.asm", "metaf_or(@rope.freq_base_swa, metaf(@rope.freq_base))", "metaf(@rope.freq_base)"),
    ("gpu", "Nemotron's mixture: any convolution", RT + "families/nemotronh.asm", "%ifdef NM_MOE\n; (files name no gating function: it is the sigmoid)\nrequires meta(@ssm.conv_kernel) == 4 && ", "%ifdef NM_MOE\n; (files name no gating function: it is the sigmoid)\nrequires "),
    ("gpu", "Gemma 4: values of another width", RT + "families/gemma4.asm", "meta_or(@attention.value_length, hdg) == hdg && ", ""),
    ("nv", "a tensor that ends behind the file", "aarch64/model_gate.s", "        cmp     x12, x13\n        b.hi    .Lg_outside\n", ""),
    ("nv", "Qwen4: a context of no tile at all", "gpu/arm64/prog_nv.inc", "        b.eq    91f                             // (not one tile)\n", ""),
    ("go", "a string that is longer than the file", "server/internal/imagebuild/gguf.go", "\tif n > uint64(h.size) {\n\t\treturn nil, refuse(\"a string longer than the file\")\n\t}\n", ""),
    ("go", "an alignment that is no power of two", "server/internal/imagebuild/gguf.go", " || n&(n-1) != 0", ""),
    ("go", "a key twice", "server/internal/imagebuild/gguf.go", "\t\tif _, twice := g.kv[key]; twice {", "\t\tif _, twice := g.kv[key]; twice && false {"),
    ("go", "a query width in 64 bits", "server/internal/imagebuild/check.go", "new(big.Int).Mul(big.NewInt(nh), big.NewInt(hd))", "big.NewInt(int64(int32(nh * hd)))"),
    ("noos-x86", "a table shorter than what is read of it", P86 + "acpi.asm", "    cmp     [rax + 4], edx\n    jb      .none\n", ""),
    ("noos-x86", "a core's entry past the table", P86 + "smp.asm", "    cmp     rdx, r14                    ; all of it in the table\n    ja      .end\n", ""),
    ("noos-x86", "a list of buses past the table", P86 + "pci.asm", "    lea     rdi, [rsi + 16]\n    cmp     rdi, r9\n", "    lea     rdi, [rsi]\n    cmp     rdi, r9\n"),
    ("noos-x86", "buses that end before they begin", P86 + "pci.asm", "    cmp     edx, ecx                    ; a range that ends before it begins is none\n    jb      .none\n", ""),
    ("noos-x86", "a digest past the event log", P86 + "tdx.asm", "    lea     r11, [r10 + 2 + 64 + 4]     ; the largest digest and the data's size\n    cmp     r11, rdx\n    ja      .r\n", ""),
    ("noos-x86", "a packet longer than its frame", P86 + "net.asm", "    cmp     rbp, r14\n    ja      .drop\n", ""),
    ("noos-x86", "a DHCP option past the message", P86 + "net.asm", "    lea     rdx, [rsi + rcx]\n    cmp     rdx, r12\n    ja      .opts_done\n", "    lea     rdx, [rsi + rcx]\n"),
    ("noos-x86", "a TCP header longer than its segment", P86 + "tcp.asm", "    cmp     rax, r15\n    ja      .ret\n    mov     [rsp + TI_HLEN], rax\n", "    mov     [rsp + TI_HLEN], rax\n"),
    ("noos-x86", "a body that isn't all there yet", P86 + "http.asm", "    lea     rax, [r14 + r15]\n    cmp     r13, rax\n    jae     .have\n", "    lea     rax, [r14 + r15]\n    cmp     r13, rax\n    jmp     .have\n"),
    ("noos-x86", "a metadata answer without its end", P86 + "metadata.asm", "    lea     rcx, [rsi - 3]              ; find CR LF CR LF\n", "    lea     rcx, [rsi + 1]\n"),
    ("noos-a64", "a core's entry past the table", P64 + "smp.s", "        cmp     x14, x9                         // all of it in the table\n        b.hi    8f\n", ""),
    ("noos-a64", "an interrupt controller's entry past the table", P64 + "gvnic.s", "        add     x11, x9, x13\n        cmp     x11, x10\n        b.hi    8f\n        cmp     w12, #15\n        b.ne    2f\n        cmp     w13, #20\n        b.lo    2f\n",
     "        add     x11, x9, x13\n        cmp     w12, #15\n        b.ne    2f\n"),
    ("noos-a64", "a DHCP option past the message", P64 + "net.s", "        add     x12, x9, x11\n        cmp     x12, x20\n        b.hi    3f\n", "        add     x12, x9, x11\n"),
    ("net", "a DHCP option past the message", "shared/net/dhcp.asm", "    add     r9d, r10d                   ; next option\n    cmp     r9d, edx\n    ja      .done\n", "    add     r9d, r10d                   ; next option\n"),
]


def by3(edits):
    return [edits[i:i + 3] for i in range(0, len(edits), 3)]


def text(path):
    with open(path) as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", nargs="?", choices=sorted(GROUPS)); ap.add_argument("--before", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--list", action="store_true")
    ap.add_argument("--logs", default="build/plants")
    a = ap.parse_args(); os.chdir(ROOT)
    todo = [p for p in PLANTS if (not a.group or p[0] == a.group) and a.only in p[1]]
    gone = 0
    for group, name, *edits in list(todo):
        there = [text(path).count(old) for path, old, _ in by3(edits)]
        if any(n != 1 for n in there) and a.before:             # a check that is as new as this folder: nothing asked for it
            print("missed  %s, %s: there was no such check" % (group, name)); todo = [p for p in todo if p[1] != name or p[0] != group]
        elif any(n != 1 for n in there):
            print("GONE  %s, %s: its texts are there %s times" % (group, name, there)); gone += 1
    if a.list or gone or not a.group:
        print("plants: %d, %d without their place" % (len(todo), gone)); return bool(gone)
    os.makedirs(a.logs, exist_ok=True); missed = 0
    if todo:                                                    # a test that fails without a mistake, too, sees none
        p = subprocess.run(["sh", "-c", GROUPS[a.group][a.before]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if p.returncode:
            print(p.stdout.decode("latin1")[-1500:]); print("plants: these tests fail without a mistake, too (status %d): nothing was tried" % p.returncode); return 2
    for i, (group, name, *edits) in enumerate(todo):
        was = {path: text(path) for path, _, _ in by3(edits)}
        t0 = time.time()
        try:
            for path, old, new in by3(edits):
                now = text(path).replace(old, new)
                with open(path, "w") as f:
                    f.write(now)
            p = subprocess.run(["sh", "-c", GROUPS[group][a.before]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        finally:
            for path, old in was.items():
                with open(path, "w") as f:
                    f.write(old)
        out = p.stdout.decode("latin1")
        with open(os.path.join(a.logs, "%s-%d%s.log" % (group, i, "-before" if a.before else "")), "w") as f:
            f.write(out)
        lines = [x for x in out.split("\n") if x.startswith(("FAIL", "     ")) and ("FAIL" in x or "memory outside" in x or "fault" in x)]
        missed += p.returncode in (0, 99)
        print("%-7s %s, %s (%.0f s)%s" % ("missed" if p.returncode == 0 else "NO TEST" if p.returncode == 99 else "caught", group, name, time.time() - t0, ": " + lines[0].strip()[:230] if lines else ""), flush=True)
    print("plants: %d of %d caught" % (len(todo) - missed, len(todo)))
    return missed != 0


if __name__ == "__main__":
    sys.exit(main())
