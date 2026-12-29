#!/usr/bin/env python3
"""unused.py ELF [ELF ...] -- none of these programs has the parts of 00-engine that TIE doesn't harden.

00-engine/ is upstream's engine. TIE links its kernels, its drivers and its Qwen3.5 engine, and has a network stack, an
HTTP server and limits of its own around them. Upstream's own network stack, HTTP server and app compiler
(00-engine/baremetal/net, os) trust what they are sent, and must not get into an image or a container by an include.
Each is known by functions that are in no other source; that they still have these names is checked too.
Needs nm.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARTS = {
    "net/tcp.inc": ("net_tcp_rx", "tcp_flush_and_close"),
    "net/http_openai.inc": ("http_send_simple", "json_escape_append"),
    "net/eth_arp.inc": ("net_arp_lookup", "net_arp_refresh"),
    "os/tiny_c.inc": ("tc_emit", "tc_alloc_static"),
}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    wrong = 0
    for part, names in PARTS.items():
        with open(os.path.join(ROOT, "00-engine/baremetal", part), encoding="utf-8", errors="replace") as f:
            source = f.read()
        for name in names:
            if not re.search(r"^%s:" % name, source, re.M):
                print("unused.py: %s has no %s any more: give this test another name for it" % (part, name))
                wrong = 1
    for elf in sys.argv[1:]:
        out = subprocess.run(["nm", elf], check=True, capture_output=True, text=True).stdout
        symbols = {line.split()[-1] for line in out.splitlines() if line.strip()}
        if len(symbols) < 100:
            print("unused.py: %s has no symbols to look at" % elf)
            wrong = 1
        for part, names in PARTS.items():
            for name in symbols.intersection(names):
                print("unused.py: %s has %s, of 00-engine/baremetal/%s" % (elf, name, part))
                wrong = 1
    if not wrong:
        print("unused.py: ok, %d programs" % (len(sys.argv) - 1))
    return wrong


if __name__ == "__main__":
    sys.exit(main())
