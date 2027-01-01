#!/usr/bin/env python3
"""off_test.py --efi BOOTX64.EFI [--mem 4G] MODEL.gguf

TIE_OFF_AFTER in the user data, in the no-OS GPU image (md_gpu in x86/baremetal/platform/metadata.asm, power.asm), under
QEMU without a GPU, with md_test.py's stand-in for AWS's metadata service: the machine serves, and switches itself off
after the minutes asked for; a value that is no such number is said and ignored.  scripts/gpu/test_receipt.sh runs it.
"""
import argparse
import http.server
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aarch64", "baremetal", "tests"))
import bm_test  # noqa: E402
import md_test  # noqa: E402


def boot(a, port, value, seconds):
    """-> what the console says, whether it served, and after how long it was off (None: it was still on). 0 seconds: until it serves"""
    md_test.Meta.userdata = b"TIE_API_KEY=tok-1\nTIE_OFF_AFTER=" + value + b"\n"
    m = bm_test.Machine(a, "mode=server\nmodel_path=model.bin\nport=8080\nmetadata=aws\nmetadata_addr=10.0.2.2:%d\n" % port, 1, a.model,
                        net_port=bm_test.free_port())
    t, served = time.time(), False
    try:
        while time.time() - t < (seconds or 100) and m.proc.poll() is None and (seconds or not served):
            served = served or b"http: listening" in m.serial()
            time.sleep(0.2)
        off = None if m.proc.poll() is None else time.time() - t
        return m.serial(), served, off
    finally:
        m.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--efi", required=True)
    p.add_argument("--mem", default="4G")
    p.add_argument("--qemu", default="qemu-system-x86_64")
    p.add_argument("--fw", default="/usr/share/OVMF/OVMF_CODE_4M.fd")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("model")
    a = p.parse_args()
    a.arch = "x86"
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), md_test.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    bad = 0
    for value, seconds in ((b"1", 200), (b"0", 80), (b"1h", 0), (b"99999", 0)):
        s, served, off = boot(a, srv.server_address[1], value, seconds)
        if value == b"1":
            good = served and off is not None and off > 55 and b"power: TIE_OFF_AFTER: stop requested" in s
        else:
            good = served and off is None and b"TIE_OFF_AFTER in the user data is not 1 to 9999 minutes: ignored" in s
        bad += not good
        print("%s  TIE_OFF_AFTER=%s: %s" % ("ok  " if good else "FAIL", value.decode(), "off after %d s" % off if off else "still on after %d s" % seconds if seconds else "it serves")
              + ("" if good else "\n" + s.decode("latin1")[-1500:]), flush=True)
    print("off_test: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
