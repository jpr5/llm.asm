#!/usr/bin/env python3
"""addresses.py [--root DIR] [--self-test] -- every place where a no-OS image takes an address from outside itself.

The firmware's tables and LLM.CFG name addresses, and the image reads and writes there.  Whoever writes them, a cloud's host
for example, could name an address in the image's own memory, after that was measured.  So each such place is in the list below
with what keeps it from that.  A new one (a table that is asked for, a hexadecimal setting) fails here until somebody has
thought about it; so does one that is gone.  Where the list says fw_device or none-in-a-CVM, that is looked at too.

The registers of PCI devices name addresses as well, and whoever plays the device chooses them.  They have two ways into an
image, and both ask the memory map (fw_regs): x86-64's plat_map_mmio, without which no driver touches a register, and
ARM64's pci_bar.  Every file that takes one is in BARS; in the GPU images, too.
Python's standard library only.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAP = "fw_device"        # the function asks the firmware's memory map whether a device is there
CVM = "none in a CVM"    # acpi_find gives a confidential VM no such table; elsewhere the host is trusted with the machine anyway
REGS = "fw_regs"         # ... whether it is memory that the image has or could get
READ = "only read"       # what is taken is a flag, a number or a port, no address in memory
SHOWN = "only shown"     # printed before the start
PLACES = {
    # x86-64
    "x86 acpi.asm FACP": READ, "x86 clock.asm FACP": READ, "x86 clock.asm HPET": CVM,
    "x86 console.asm SPCR": MAP, "x86 console.asm setting": MAP,
    "x86 efi.asm FACP": SHOWN, "x86 efi.asm HPET": SHOWN, "x86 efi.asm MCFG": SHOWN, "x86 efi.asm SPCR": SHOWN,
    "x86 google.asm FACP": READ, "x86 gvnic.asm MCFG": CVM,
    "x86 kernel.asm FACP": "the DSDT: tables stay inside what the firmware says is theirs (firmware_test.c)",
    "x86 nitro.asm FACP": READ, "x86 pci.asm MCFG": CVM, "x86 pci_assign.asm MCFG": CVM,
    "x86 power.asm FACP": "a port, not memory", "x86 power.asm setting": "a port, not memory",
    "x86 smp.asm APIC": "core numbers; a TD wakes its cores through tdx.asm", "x86 tdx.asm APIC": "the mailbox has to lie in the firmware's memory (tdx_fw_mem)",
    "x86 tdx.asm CCEL": "the log has to lie in the firmware's memory (tdx_fw_mem)", "x86 tpm.asm TPM2": "not asked in a CVM (BM_CVM)",
    # ARM64: no image of ours for a confidential VM
    "aarch64 acpi.s FACP": READ, "aarch64 console.s SPCR": MAP, "aarch64 console.s setting": MAP,
    "aarch64 efi.s IORT": SHOWN, "aarch64 efi.s MCFG": SHOWN, "aarch64 efi.s SPCR": SHOWN, "aarch64 efi.s TPM2": SHOWN,
    "aarch64 gvnic.s APIC": REGS, "aarch64 nitro.s FACP": READ,
    "aarch64 pci.s MCFG": REGS, "aarch64 power.s FACP": MAP, "aarch64 power.s setting": MAP,
    "aarch64 smmu.s IORT": REGS, "aarch64 smp.s FACP": READ, "aarch64 smp.s APIC": READ,
    "aarch64 tpm.s TPM2": REGS, "aarch64 vmbus.s FACP": READ,
}
FILES = {"x86": "x86/baremetal/platform", "aarch64": "aarch64/baremetal/platform"}
# the files that take an address out of a PCI device's register, and what they do before they go there
MAPPED = "plat_map_mmio"
BARS = {"x86/baremetal/platform/ena.asm": MAPPED, "x86/baremetal/platform/gvnic.asm": MAPPED, "x86/baremetal/platform/nvme.asm": MAPPED, "x86/baremetal/platform/virtio_net.asm": MAPPED,
        "gpu/bm/gb20x/family.asm": MAPPED, "gpu/bm/nvidia/gsp.inc": MAPPED, "gpu/bm/null/family.asm": MAPPED,
        "x86/baremetal/platform/pci.asm": "gives it on", "x86/baremetal/platform/pci_assign.asm": "looks whether there is one, and places those that have none",
        "aarch64/baremetal/platform/pci.s": "gives it on: pci_bar asks", "aarch64/baremetal/platform/ena.s": "pci_bar_fix asks", "aarch64/baremetal/platform/gvnic.s": "pci_bar asks", "aarch64/baremetal/platform/virtio_net.s": "pci_bar asks"}
BAR = re.compile(r"\b(?:call|bl)\s+(?:pci_bar|pci_bar_fix)\b")
# the two ways in, each with the function that has to ask
WAYS = (("x86/baremetal/platform/mmu.asm", "plat_map_mmio"), ("aarch64/baremetal/platform/pci.s", "pci_bar"), ("aarch64/baremetal/platform/pci.s", "pci_bar_fix"))


def word(n):
    return n.to_bytes(4, "little").decode("latin-1")


def places(arch, name, text):
    """what one source file asks for: set of names as in PLACES"""
    out = set()
    lines = [re.split(r"//|;", x)[0] for x in text.split("\n")]
    for i, x in enumerate(lines):
        if re.search(r"\b(call|bl)\s+k_atox\b", x):
            out.add("%s %s setting" % (arch, name))
        if not re.search(r"\b(call|bl)\s+acpi_find\b", x):
            continue
        sig, low = None, None
        for y in lines[max(0, i - 6):i]:
            m = re.search(r"mov\s+edi,\s*'(....)'", y)
            sig = m.group(1) if m else sig
            m = re.search(r"ldr\s+w0,\s*=0x([0-9A-Fa-f]+)", y)
            sig = word(int(m.group(1), 16)) if m else sig
            m = re.search(r"mov[zk]\s+w0,\s*#0x([0-9A-Fa-f]+)(,\s*lsl)?", y)
            if m and not m.group(2):
                low = int(m.group(1), 16)
            elif m and low is not None:
                sig = word(low | int(m.group(1), 16) << 16)
        out.add("%s %s %s" % (arch, name, sig or "a table that this test can't name"))
    return out


def look(tree):
    """tree: {(arch, file): text}; what is wrong, as lines"""
    found, wrong = set(), []
    for (arch, name), text in sorted(tree.items()):
        here = places(arch, name, text)
        found |= here
        for p in here:
            if PLACES.get(p) == MAP and not re.search(r"\b(call|bl)\s+(fw_device|uart_set)\b", text):
                wrong.append("%s: the list says that it asks fw_device, and %s doesn't" % (p, name))
            if PLACES.get(p) == REGS and not re.search(r"\bbl\s+fw_regs\b", text):
                wrong.append("%s: the list says that it asks fw_regs, and %s doesn't" % (p, name))
    for p in sorted(found - set(PLACES)):
        wrong.append("%s: new. Can the address be in the image's own memory? Then into PLACES, with the answer" % p)
    for p in sorted(set(PLACES) - found):
        wrong.append("%s: in PLACES, and nowhere in the source" % p)
    acpi = tree.get(("x86", "acpi.asm"), "")
    body = acpi[acpi.find("acpi_find:"):].split(".any:")[0]
    for p, why in PLACES.items():
        if why == CVM and "'%s'" % p.split()[-1] not in body:
            wrong.append("%s: acpi_find gives this table to a confidential VM too" % p)
    return wrong


def bars(files):
    """files: {path: text} of both platforms and the GPU images; what is wrong, as lines"""
    code = {p: "\n".join(re.split(r"//|;", x)[0] for x in t.split("\n")) for p, t in files.items()}
    here, wrong = {p for p, t in code.items() if BAR.search(t)}, []
    wrong += ["%s: takes an address out of a PCI register. What keeps it out of the image's own memory? Then into BARS, with the answer" % p for p in sorted(here - set(BARS))]
    wrong += ["%s: in BARS, and takes none" % p for p in sorted(set(BARS) - here)]
    wrong += ["%s: the list says that it goes through plat_map_mmio, and it doesn't" % p for p in sorted(here) if BARS.get(p) == MAPPED and not re.search(r"\bcall\s+plat_map_mmio\b", code[p])]
    for p, f in WAYS:
        m = re.search(r"^%s:(.*?)(?=^[a-z_]\w*:|\Z)" % f, code.get(p, ""), re.M | re.S)
        if not m or not re.search(r"\b(?:call|bl)\s+fw_regs\b", m.group(1)):
            wrong.append("%s: %s doesn't ask fw_regs" % (p, f))
    return wrong


def files_of(root):
    out = {}
    for d in (*FILES.values(), "gpu/bm"):
        for at, dirs, names in os.walk(os.path.join(root, d)):
            dirs[:] = [x for x in dirs if x != "tests"]
            for n in names:
                if n.endswith((".asm", ".s", ".inc")):
                    p = os.path.join(at, n)
                    with open(p, encoding="utf-8", errors="replace") as h:
                        out[os.path.relpath(p, root)] = h.read()
    return out


def tree_of(root):
    tree = {}
    for arch, d in FILES.items():
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.endswith((".asm", ".s", ".inc")):
                with open(os.path.join(root, d, f), encoding="utf-8", errors="replace") as h:
                    tree[(arch, f)] = h.read()
    return tree


def self_test(tree, files):
    """planted mistakes in a copy of the source"""
    def with_(key, change):
        t = dict(tree)
        t[key] = change(t.get(key, ""))
        return look(t)
    new = with_(("x86", "smp.asm"), lambda s: s + "\n    mov     edi, 'DMAR'\n    call    acpi_find\n")
    unasked = with_(("aarch64", "power.s"), lambda s: re.sub(r"bl\s+fw_device", "nop", s))
    given = with_(("x86", "acpi.asm"), lambda s: s.replace("cmp     edi, 'HPET'", "cmp     edi, 'XXXX'", 1))
    ok = True
    def in_files(p, change):
        return bars({**files, p: change(files.get(p, ""))})
    bar = in_files("x86/baremetal/platform/tpm.asm", lambda s: s + "\n    call    pci_bar\n")
    bare = in_files("x86/baremetal/platform/nvme.asm", lambda s: s.replace("plat_map_mmio", "plat_nothing"))
    way = in_files("x86/baremetal/platform/mmu.asm", lambda s: s.replace("call    fw_regs", "nop"))
    for what, wrong, word_ in (("a file that takes a PCI register's address", bar, "tpm.asm"), ("a driver that goes there unasked", bare, "nvme.asm"), ("the way in without a look", way, "plat_map_mmio doesn't"), ("a new table", new, "DMAR"), ("an address without a look at the map", unasked, "fw_device"), ("a table for a confidential VM", given, "HPET")):
        hit = any(word_ in w for w in wrong)
        ok = ok and hit
        print("%-5s planted: %s" % ("ok" if hit else "FAIL", what))
    return ok


def main():
    args = sys.argv[1:]
    root = args[args.index("--root") + 1] if "--root" in args else ROOT
    tree, files = tree_of(root), files_of(root)
    wrong = look(tree) + bars(files)
    for w in wrong:
        print(w)
    if "--self-test" in args and not self_test(tree, files):
        return 1
    print("addresses.py: %d places, %d files with a PCI register's, %d wrong" % (len(PLACES), len(BARS), len(wrong)))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
