"""The kind fixed-limit: a number that says how much of a request, a prompt or an answer a program takes.  What a request may have follows the
context (shared/limits.inc, server/limits.go), so a number that doesn't has its reason in limits.txt, and the number stands in front of it:
who changes one looks at the reason again.  Looked at are the names with MAX, MOST, LIMIT, CAP or ROOM from 256 on, in the CPU engines with their
loaders and kernels, the GPU engines, the images and the server.  Left out by their files: network cards, disks, firmware and what proves the
machine in the images, whose numbers are the hardware's; and gpu/upstream, which isn't ours.  What a model file may have
stands in shared/model_rules.inc alone (MR_LIMIT)."""
import re

import base
from base import planted, rule

HARDWARE = r"(?:ena|gvnic|netvsc|virtio\w*|vmbus|nvme|pci|acpi|efi|cvm\w*|tdx|google|nitro|attest|evidence|metadata|tpm|pager|verify|mmu|smp|smmu|hyperv)\."
FILES = (r"^(?!.*/tests?/|.*_test\.|gpu/upstream/)(?:(?:shared|aarch64)/\w+\.(?:inc|asm|s)|(?:x86|aarch64)/baremetal/(?:engine|platform)/(?!%s)\w+\.(?:inc|asm|s)"
         r"|01-qwen3-inference/main\.asm|gpu/(?:vfio|metal|arm64|bm)/(?:\w+/)*\w+\.(?:inc|asm|s)|server/\w+\.go)$") % HARDWARE
NUMBER = re.compile(r"\s*(?:%define\s+|\.equ\s+|\.set\s+|[A-Z]+_NUM\s+|const\s+)?([A-Za-z]\w*)(?:\s*,\s*|\s*=\s*|\s+)([(\d][\w <*+()-]*)")
IS_ONE = re.compile(r"\s*(?:%define|\.equ|\.set|[A-Z]+_NUM|const|[a-z]\w*\s*=)\s")
NAME = re.compile(r"(?:^|_)(?:MAX|MOST|LIMIT|CAP|ROOM)|(?:MAX|MOST|LIMIT|CAP|ROOM)(?:$|_)|^(?:max|most|least|limit)[A-Z]|(?:Max|Most|Limit|Cap|Room)$")


def value(text):
    text = re.sub(r"\b0+(?=\d)", "", text.strip())
    if not re.fullmatch(r"(?:0x[0-9A-Fa-f]+|\d+|<<|[*+() -])+", text):
        return 0
    try:
        return eval(text, {"__builtins__": {}})         # (numbers and signs alone)
    except (SyntaxError, TypeError):
        return 0


def numbers(path, text):
    """(line, name, value)"""
    for n, line in enumerate(text.split("\n"), 1):
        code = re.split(r"//" if path.endswith((".s", ".go")) or path.startswith("aarch64/") else r";", line)[0].rstrip()
        m = IS_ONE.match(code) and NUMBER.match(code)
        if m and NAME.search(m[1]) and value(m[2]) >= 256:
            yield n, m[1], value(m[2])


def in_front(path, name, why, tree):
    said = {int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", (re.match(r"([\d, and]+): ", why) or [""])[0])}
    wrong = [v for _, k, v in numbers(path, tree[path]) if k == name and v not in said]
    return "the number is %s" % format(wrong[0], ",") if wrong else None


@rule("fixed-limit", "why doesn't this number follow the context (shared/limits.inc)?", FILES, exact=True, holds=in_front)
def limits(path, text):
    for n, name, _ in numbers(path, text):
        yield n, name


planted("limits", "x86/baremetal/platform/api.asm", ["%define TIE_MAX_MESSAGES 256\n", "TEXT_CAP equ 1\n%define TEXT_CAP  (32 << 10) ; bytes\n", "LM_NUM REQ_MOST, 0x10000\n"], "%define J_MAX 8\n%define OUT_AT 65536\n; MAX_IN 300\n")
base.IN_THE_TREE += [("limits", "shared/matmul.asm", "%define Q8_MAX_K 32768\n", "%define Q8_BATCH_MOST 4096\n"), ("limits", "aarch64/mx.inc", "        .equ    MXB_MAXK, 4096\n", "        .equ    MXB_MOST, 512\n"),
                     ("limits", "shared/gguf.asm", None, "%define GG_NAME_MOST 4096\n"),
                     ("limits", "gpu/bm/kernels/sm86/moe_args.inc", "%define MOE_MAX_E ", "%define MOE_ROWS_MOST 4096\n%define MOE_MAX_E ")]
