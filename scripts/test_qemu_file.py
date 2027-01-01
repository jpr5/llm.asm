"""test_qemu_file.py -- a disk's file name sets nothing in QEMU's options but the file (make test-eval)."""
import argparse
import os
import unittest

import test_qemu_boot
from qemu_file import qemu_file


def options(text):
    """what QEMU makes of an option's text (util/keyval.c): a comma ends a value, and two of them are one of the value's"""
    out, at = {}, 0
    while at < len(text):
        key, _, rest = text[at:].partition("=")
        value, i = "", 0
        while i < len(rest):
            if rest[i] == ",":
                if rest[i + 1:i + 2] != ",":
                    break
                i += 1
            value += rest[i]
            i += 1
        out.setdefault(key, []).append(value)
        at += len(key) + 1 + i + 1
    return out


NAMES = ["a.img", "a,b.img", "a.img,file=b.img,snapshot=off", "a,,b", ",", "nbd:127.0.0.1:1", "a b=c.img", "json:{}"]


class Names(unittest.TestCase):
    def test_every_name(self):
        for n in NAMES:
            self.assertEqual(options("if=none,file=%s,format=raw" % qemu_file(n)), {"if": ["none"], "file": [os.path.abspath(n)], "format": ["raw"]}, n)
            self.assertTrue(options("file=" + qemu_file(n))["file"][0].startswith("/"), n)

    def test_the_boot_test(self):
        for n in NAMES:
            a = argparse.Namespace(accel="tcg", cpu=None, ram="1G", smp=1, uefi_disk=n, ovmf_code=n, ovmf_vars_copy=n, mode="banner", iso=None, kernel=None, model=None)
            cmd = test_qemu_boot.build_cmd(a)
            drives = [options(cmd[i + 1]) for i, x in enumerate(cmd) if x == "-drive"]
            self.assertEqual([d["file"] for d in drives], [[os.path.abspath(n)]] * 3, n)
            self.assertEqual(drives[2]["snapshot"], ["on"], n)


if __name__ == "__main__":
    unittest.main()
