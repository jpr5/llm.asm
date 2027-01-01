"""One program looks at a model file's header, for all engines: model_gate (shared/model_gate.asm, aarch64/model_gate.s).

Who asks for the file's first word or for general.alignment goes through a header by himself, and reckons where the tensors are: a second reader,
who can take what the first one refuses.  Behind the gate a tensor's place, bytes, type and dimensions are in its record (GR_...)."""
import re

from base import asm, planted, rule

FILES = (r"^(?!.*/tests/)(shared|aarch64|01-qwen3-inference|gpu/bm(?!/kernels)|gpu/vfio|gpu/metal|gpu/arm64|gpu/spark|x86/baremetal|aarch64/baremetal)/"
         r"(?!model_rules\.inc).*\.(asm|inc|s)$")
# the magic, as one number, as its two halves or as letters, compared; the key that says where the data begins
HEADER = re.compile(r"0x46554747|cmp\s.*('GGUF'|\bGGUF_MAGIC\b)|#0x4655\b|general\.alignment|'alignmen'")


@rule("two-readers", "why does this read a model file's header, and not the gate (model_gate) alone?", FILES, exact=True)
def file_header(path, text):
    for number, function, _, code in asm(path, text):
        if HEADER.search(code):
            yield number, function or "-"


planted("file-header", "gpu/bm/new.asm", ["f:\n    cmp     dword [rdi], 'GGUF'\n    jne     .no\n", "s_key: db \"general.alignment\"\n", "f:\n    mov     eax, 0x46554747\n",
                                             "f:\n    movk    w10, #0x4655, lsl #16\n"],
        "f:\n    call    gate_memory\n    test    rax, rax ; general.alignment\n")
