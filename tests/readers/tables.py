#!/usr/bin/env python3
"""tables.py -- every ACPI table that a no-OS image asks the firmware for has its case in x86/baremetal/tests/firmware_test.c
(TABLES: cut off at every byte, and with other bytes), and every source that asks for one is in that test or below."""
import re
import sys

from keys import code, read, some

ASKS = {                                # sources that are not linked there, and why not
    "x86/baremetal/platform/efi.asm": "prints what the tables say, before the image starts",
    "x86/baremetal/platform/gvnic.asm": "asks only whether there is an MCFG",
    "x86/baremetal/platform/pci_assign.asm": "asks only whether there is an MCFG",
    "x86/baremetal/platform/nitro.asm": "compares six bytes of the FADT's head, as acpi_google does",
    "aarch64/baremetal/platform/efi.s": "prints what the tables say, before the image starts",
    "aarch64/baremetal/platform/nitro.s": "compares six bytes of the FADT's head, as acpi_google does",
}


def names(text, path):
    """the signatures before each call of acpi_find"""
    out = set()
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not re.search(r"\b(call|bl)\s+acpi_find\b", line):
            continue
        before = "\n".join(lines[max(0, i - 6):i])
        if path.endswith(".asm"):
            found = re.findall(r"mov\s+edi, '(....)'", before)[-1:]
        else:
            whole = re.findall(r"ldr\s+w0, =0x([0-9A-Fa-f]{8})", before)
            half = re.findall(r"movz\s+w0, #0x([0-9A-Fa-f]{4})\s+movk\s+w0, #0x([0-9A-Fa-f]{4}), lsl #16", before)
            found = [bytes.fromhex(x)[::-1].decode() for x in (whole or [b + a for a, b in half])[-1:]]
        if not found:
            sys.exit("tables.py: %s: which table does line %d ask for?" % (path, i + 1))
        out.add(found[0])
    return out


def main():
    test = read("x86/baremetal/tests/firmware_test.c"); wrong = []
    have = set(re.findall(r'\{ "(\w{4})", [\d +]+, of_\w+', test))
    linked = " ".join(re.findall(r"^\$\((?:BMX?_BUILD)\)/firmware_test:.*?(?=\n\t)", read("Makefile").replace("\\\n", " "), re.M))
    n = 0
    for path in some("x86/baremetal/platform/*.asm", "aarch64/baremetal/platform/*.s"):
        asked = names(code(path), path); n += len(asked)
        for sig in sorted(asked - have):
            wrong.append("%s asks for %s, which has no case in firmware_test.c (TABLES)" % (path, sig))
        name = re.sub(r".*/(\w+)\.\w+", r"\1", path)
        if asked and path not in ASKS and not re.search(r"\b%s\b" % name, linked):
            wrong.append("%s reads %s and is not linked with firmware_test" % (path, ", ".join(sorted(asked))))
    for w in wrong:
        print("FAIL  " + w)
    print("tables: %d tables of the firmware in %d places, %d without a test" % (len(have), n, len(wrong)))
    return bool(wrong) or n < 20


if __name__ == "__main__":
    sys.exit(main())
