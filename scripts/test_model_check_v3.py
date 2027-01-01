#!/usr/bin/env python3
"""
Load checks of the qwen35 kernel (model_check on .asmbin v3), on the bare-metal kernel under QEMU.
Boots the file as it is, which must pass the checks, then damaged copies of it (reflink copies where the
filesystem supports them, else full copies, one at a time, next to the model): every copy must stop with its
own error line and power off, not fault or hang. Exit 0 = all cases passed.
Without --model the file is a small generated one (aarch64/tests/gen_synth_model.py, needs numpy).
usage: python3 scripts/test_model_check_v3.py [--model FILE.asmbin] [--accel kvm|tcg] [--no-build]
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ELF = ROOT / "build/asm-llm-os-qwen35.elf"
DESC_STRIDE, DESC_OFFS = 136, 8

E = {
    "trunc": "error: model file is shorter than its header says (truncated or incomplete copy)",
    "nohead": "error: model header has neither tied embeddings nor an lm_head",
    "q4": "error: Qwen3.5 model file with Q4 flags, which is not supported",
    "flags": "error: model header sets a flag that this engine does not know",
    "mul32": "error: dim and hidden_dim must be multiples of 32",
    "maxk": "error: dim, hidden_dim and n_heads*head_dim must be at most 32768",
    "layers": "error: model has more than 255 layers",
    "rot": "error: rotary dims per head must be a multiple of 16 and at most head_dim",
    "tokid": "error: a token id or the sampling limit in the model header is outside the vocabulary",
    "lin": "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of them per key head, "
           "head dim 128, conv kernel 4)",
    "ltype": "error: unknown layer type in the layer table",
    "slot": "error: a layer tensor is missing from the layer table",
    "range": "error: a tensor in the model header lies outside the file",
    "tok": "error: a tokenizer table lies outside the file",
    "qtype": "error: descriptor weight types need flags2 EXT_QUANT, Q8_0 or Q4_0 on slots 2..5, and K a multiple of 64",
}


def u32(b, off, v=None):
    if v is None:
        return struct.unpack_from("<I", b, off)[0]
    struct.pack_into("<I", b, off, v)


def u64(b, off, v):
    struct.pack_into("<Q", b, off, v)


def cases(hdr):
    """(name, expected error, truncate-to or None, patch(bytearray of the first 1 MiB))"""
    size = struct.unpack_from("<Q", hdr, 104)[0]
    tok = struct.unpack_from("<Q", hdr, 64)[0]
    table = struct.unpack_from("<Q", hdr, 128)[0]
    n_layers = u32(hdr, 16)
    mask = struct.unpack_from("<Q", hdr, 136)[0]
    lin = next(l for l in range(n_layers) if mask >> l & 1)
    full = next(l for l in range(n_layers) if not mask >> l & 1)
    desc = lambda l, slot: table + DESC_STRIDE * l + DESC_OFFS + 8 * slot
    qtypes = lambda l, v, ext=True: lambda b: (u32(b, table + DESC_STRIDE * l + 4, v),
                                               ext and u32(b, 168, u32(b, 168) | 4))
    return [
        ("truncated to 200 B", E["trunc"], 200, None),
        ("truncated by 4 KiB", E["trunc"], size - 4096, None),
        ("dim 1 << 20", E["maxk"], None, lambda b: u32(b, 8, 1 << 20)),
        ("dim not a multiple of 32", E["mul32"], None, lambda b: u32(b, 8, u32(b, 8) + 8)),
        ("256 layers", E["layers"], None, lambda b: u32(b, 16, 256)),
        ("descriptor table past the end", E["range"], None, lambda b: u64(b, 128, size - 64)),
        ("descriptor table offset huge", E["range"], None, lambda b: u64(b, 128, 1 << 63)),
        ("full-attn o_proj past the end", E["range"], None, lambda b: u64(b, desc(full, 3), size - 1024)),
        ("DeltaNet W_a past the end", E["range"], None, lambda b: u64(b, desc(lin, 11), size - 64)),
        ("down_proj offset wraps", E["range"], None, lambda b: u64(b, desc(lin, 5), (1 << 64) - 64)),
        ("embedding past the end", E["range"], None, lambda b: u64(b, 72, size - 4096)),
        ("a tensor left out", E["slot"], None, lambda b: u64(b, desc(full, 2), 0)),
        ("tokenizer table past the end", E["tok"], None, None if tok + 32 > len(hdr) else lambda b: u64(b, tok, size)),
        ("Q4 flag", E["q4"], None, lambda b: u32(b, 60, u32(b, 60) | 8)),
        ("a flag without a meaning", E["flags"], None, lambda b: u32(b, 60, u32(b, 60) | 1 << 20)),
        ("a second one without a meaning", E["flags"], None, lambda b: u32(b, 168, u32(b, 168) | 1 << 20)),
        ("tied flag cleared", E["nohead"], None, lambda b: u32(b, 60, u32(b, 60) & ~1)),
        ("rot_dim > head_dim", E["rot"], None, lambda b: u32(b, 164, 272)),
        ("im_end id >= vocab", E["tokid"], None, lambda b: u32(b, 184, u32(b, 32))),
        ("unknown layer type", E["ltype"], None, lambda b: u32(b, table + DESC_STRIDE * full, 7)),
        ("DeltaNet Dk 64", E["lin"], None, lambda b: u32(b, 152, 64)),
        ("Q4_0 slot without EXT_QUANT", E["qtype"], None, qtypes(full, 1 << 4, ext=False)),
        ("weight type 2 on a slot", E["qtype"], None, qtypes(lin, 2 << 10)),
        ("weight type on a norm slot", E["qtype"], None, qtypes(full, 1)),
    ]


def boot(model, ram, timeout, accel):
    cpu = ["-enable-kvm", "-cpu", "host"] if accel == "kvm" else ["-accel", "tcg", "-cpu", "max"]
    cmd = ["qemu-system-x86_64", *cpu, "-m", ram, "-smp", "1", "-no-reboot",
           "-kernel", str(ELF), "-initrd", str(model), "-append", "prompt=Hello max_tokens=1 shutdown=1", "-nographic"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=ROOT, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout.decode("utf-8", "replace")


def main():
    global ELF
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="a real or generated .asmbin v3 file (default: a small one is made)")
    ap.add_argument("--kernel", type=Path, default=ELF)
    ap.add_argument("--accel", choices=["kvm", "tcg"], default="kvm" if os.access("/dev/kvm", os.W_OK) else "tcg")
    ap.add_argument("--ram", default="4G")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    ELF = args.kernel.resolve()
    if not args.no_build:
        subprocess.run(["make", "-C", str(ROOT), "os-qwen35"], check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as made:
        if args.model:
            model = (ROOT / args.model).resolve()
        else:
            subprocess.run([sys.executable, str(ROOT / "aarch64/tests/gen_synth_model.py"), "--arch", "qwen35", "--fp16-only",
                            "--out", made], check=True, stdout=subprocess.DEVNULL)
            model = min((m for m in Path(made).glob("synth-*-v3.asmbin") if usable(m)), key=lambda m: m.stat().st_size)
        sys.exit(0 if check(model, args) else 1)


def usable(path):
    """An undamaged v3 file with both kinds of layers."""
    with open(path, "rb") as f:
        h = f.read(256)
    if len(h) < 256 or u32(h, 4) != 3 or struct.unpack_from("<Q", h, 88)[0]:
        return False
    mask = struct.unpack_from("<Q", h, 136)[0]
    return 0 < bin(mask).count("1") < u32(h, 16)


def check(model, args):
    out = boot(model, args.ram, args.timeout, args.accel)
    ok = out is not None and "error:" not in out and "FATAL" not in out and "decode" in out
    print(f"{'the file as it is':32s} {'OK' if ok else 'FAIL'}" + ("" if ok or out is None else f"\n{out[-600:]}"), flush=True)
    with open(model, "rb") as f:
        hdr = f.read(1 << 20)  # header + descriptor table
    tmp = model.with_name(f".{model.name}.damaged{os.getpid()}")
    try:
        for name, want, trunc, patch in cases(hdr):
            if trunc is None and patch is None:
                continue  # the place is past the part read here
            subprocess.run(["cp", "--reflink=auto", str(model), str(tmp)], check=True)
            if trunc is not None:
                os.truncate(tmp, trunc)
            if patch:
                b = bytearray(hdr)
                patch(b)
                with open(tmp, "r+b") as f:
                    f.write(b)
            out = boot(tmp, args.ram, args.timeout, args.accel)
            got = "timeout (hang)" if out is None else ("OK" if want in out else "FAIL")
            ok &= got == "OK"
            print(f"{name:32s} {got}" + ("" if got == "OK" or out is None else f"\n{out[-600:]}"), flush=True)
            tmp.unlink()
    finally:
        tmp.unlink(missing_ok=True)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
