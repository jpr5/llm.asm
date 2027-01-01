#!/usr/bin/env python3
"""The image without a network (make baremetal-min-a64 / -x86): what is linked, a prompt typed at the
console, and a network card beside it that nothing touches.

  min_test.py [--arch x86 --fw OVMF_CODE.fd] --efi min/BOOT*.EFI --full-efi BOOT*.EFI --linux asm-llm --model FILE

  links     no symbol and no text of the network, HTTP, API, proof or grammar code in it (nm on the
            image.elf beside --efi); the ordinary image has them all, which shows that the look finds them
  typed     prompts typed over the serial line: the bytes of the engine under Linux in exact mode, and of the
            ordinary image at the same prompt; Ctrl-D and the power button turn the machine off
  card      with mode=server and a virtio card: not one frame sent, no port answers, the card's driver bit is
            never set.  The ordinary image does all of that (the control)
  check     a model with a damaged byte is refused, as in the ordinary image
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm_test

SYMBOLS = """nic_init nic_tx nic_rx virtio_net_probe virtio_net_tx ena_probe ena_tx gvnic_probe gvnic_tx netvsc_probe netvsc_tx
net_poll ip_send tcp_init tcp_input tcp_write http_reply http_error api_chat api_vec md_tcp_input
sha256_update rc_begin rc_write tpm_nv_read attest_http jg_feed_bytes jg_can_finish jg_reset""".split()
TEXTS = [b"HTTP/1.1", b"/v1/chat/completions", b"virtio", b"DHCP", b"gvnic: ", b"169.254.169.254", b"response_format must",
         b"receipt\""]
PROMPTS = ["hello world", "The quick brown fox", "Erkl\u00e4re \u00fcber die Sonne"]
FAILS = []


def say(name, ok, info=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, ": " + str(info) if info not in ("", []) else ""), flush=True)
    if not ok:
        FAILS.append(name)


def symbols(efi):
    out = subprocess.run(["nm", os.path.join(os.path.dirname(efi), "image.elf")], stdout=subprocess.PIPE, check=True,
                         universal_newlines=True).stdout
    return {l.split()[-1] for l in out.splitlines()}


def links(args):
    small, full = symbols(args.efi), symbols(args.full_efi)
    known = [s for s in SYMBOLS if s in full]
    say("links: the ordinary image has network, HTTP, proof and grammar code", len(known) == len(SYMBOLS), sorted(set(SYMBOLS) - set(known)))
    say("links: none of it here", not [s for s in known if s in small], [s for s in known if s in small])
    a, b = open(args.efi, "rb").read(), open(args.full_efi, "rb").read()
    texts = [t for t in TEXTS if t in b]
    say("links: nor its texts", len(texts) >= 4 and not [t for t in texts if t in a], [t for t in texts if t in a] or len(texts))
    print("     image %d bytes, the ordinary one %d" % (len(a), len(b)))


class Console:
    """a machine whose serial line is a socket (and serial.log)"""

    def __init__(self, args, efi, cfg, more=(), **kw):
        a = argparse.Namespace(**vars(args))
        a.efi = efi
        self.path = "/tmp/bm-min-%d-%d.sock" % (os.getpid(), id(self) % 100000)
        # the log's file is in the machine's folder, which it makes itself: a chardev of our own here
        self.logf = self.path + ".log"
        chardev = "socket,id=con,path=%s,server=on,wait=on,logfile=%s" % (self.path, self.logf)
        self.m = bm_test.Machine(a, cfg, 2, args.model, qmp=True, more=["-chardev", chardev] + list(more),
                                 serial="chardev:con", tcp_peer_conns=None, **kw)
        self.m.log = self.logf
        self.s = socket.socket(socket.AF_UNIX)
        for _ in range(100):
            try:
                self.s.connect(self.path)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("no serial socket")
        threading.Thread(target=self.drain, daemon=True).start()

    def drain(self):
        """what the machine writes is read all the time (the log has it): with a full socket QEMU stands still"""
        try:
            while self.s.recv(65536):
                pass
        except OSError:
            pass

    def upto(self, marker, start=0):
        """the console's bytes up to the marker after start"""
        end = time.time() + self.m.timeout
        while time.time() < end:
            t = self.m.serial()
            i = t.find(marker, start)
            if i >= 0:
                return i + len(marker)
            if self.m.proc.poll() is not None or b"*** " in t:
                break
            time.sleep(0.05)
        raise RuntimeError("the console never showed %r:\n%s" % (marker, self.m.serial().decode("latin1")[-1500:]))

    def type(self, text):
        for b in text:                          # one at a time: a UART holds 16
            self.s.sendall(bytes([b]))
            time.sleep(0.02)

    def ask(self, prompt):
        at = self.upto(b"> ", self.at)
        self.type(prompt.encode() + b"\r")
        a = self.upto(prompt.encode() + b"\r\n", at)
        b = self.upto(b"\r\n[done status=0 ", a)
        self.at = self.upto(b"]\r\n", b)
        return self.m.serial()[a:b - len(b"\r\n[done status=0 ")]

    def close(self):
        self.s.close()
        self.m.close()
        for p in (self.path, self.logf):
            if os.path.exists(p):
                os.unlink(p)


def cfg(mode, extra=""):
    return "mode=%s\nmodel_path=model.bin\nthreads=2\ndefault_max_tokens=24\nengine_args=--exact\n%s" % (mode, extra)


def typed(args):
    answers = {}
    for name, efi, mode in (("minimal", args.efi, "server"), ("ordinary", args.full_efi, "console")):
        c = Console(args, efi, cfg(mode))
        try:
            c.at = c.upto(b"Ctrl-D to stop\r\n")
            if name == "minimal":
                say("typed: mode=server goes to the console", b"built without a network" in c.m.serial())
            answers[name] = [c.ask(p) for p in PROMPTS]
            c.upto(b"> ", c.at)
            c.type(b"\x04")
            say("typed: %s image, Ctrl-D powers off" % name, c.m.off_within(60) is not None and b"[exit 0]" in c.m.serial())
        finally:
            c.close()
    for i, p in enumerate(PROMPTS):
        want = bm_test.linux_cli(args, args.model, p, 24, 2, "--exact")
        # (the console sends a line's end as CR LF)
        got = answers["minimal"][i].replace(b"\r\n", b"\n")
        say("typed: %r: the bytes of the engine under Linux, exact mode" % p, got == want[:-1], (got, want) if got != want[:-1] else len(got))
        say("typed: %r: and of the ordinary image" % p, answers["minimal"][i] == answers["ordinary"][i])
    c = Console(args, args.efi, cfg("console"))
    try:
        c.at = c.upto(b"Ctrl-D to stop\r\n")
        c.upto(b"> ", c.at)
        c.m.powerdown()
        say("typed: the power button powers off", c.m.off_within(60) is not None and b"power: off" in c.m.serial())
    finally:
        c.close()


class Qmp:
    """questions to QEMU"""

    def __init__(self, m):
        self.c = socket.socket(socket.AF_UNIX)
        self.c.settimeout(60)
        self.c.connect(m.qmp)
        self.f = self.c.makefile("rw")
        self.f.readline()
        self.ask("qmp_capabilities")

    def ask(self, cmd, **kw):
        self.f.write(json.dumps({"execute": cmd, "arguments": kw}) + "\n")
        self.f.flush()
        while True:
            r = json.loads(self.f.readline())
            if "error" in r:
                raise RuntimeError("QEMU refused %s: %s" % (cmd, r["error"]))
            if "return" in r:
                return r["return"]


def card(args):
    seen = {}
    for name, efi in (("ordinary", args.full_efi), ("minimal", args.efi)):
        port = bm_test.free_port()
        pcap = "/tmp/bm-min-%d-%s.pcap" % (os.getpid(), name)
        c = Console(args, efi, cfg("server"), net_port=port,
                    more=["-object", "filter-dump,id=f0,netdev=n0,file=" + pcap])
        try:
            if name == "minimal":
                c.at = c.upto(b"Ctrl-D to stop\r\n")
                c.ask(PROMPTS[0])
            else:
                c.upto(b"listening")
            try:
                s = socket.create_connection(("127.0.0.1", port), 5)
                s.settimeout(10)
                s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                answer = s.recv(4096)
                s.close()
            except OSError:
                answer = b""
            q = Qmp(c.m)
            path = [d["path"] for d in q.ask("x-query-virtio") if d["name"] == "virtio-net"][0]
            st = q.ask("x-query-virtio-status", path=path)
            flags = json.dumps(st["status"])
        finally:
            c.close()
        with open(pcap, "rb") as f:
            d = f.read()
        os.unlink(pcap)
        i, sent = 24, 0
        while i + 16 <= len(d):                 # frames whose source is the card (52:54:00:12:34:56)
            n = int.from_bytes(d[i + 8:i + 12], "little")
            sent += d[i + 22:i + 28] == bytes.fromhex("525400123456")
            i += 16 + n
        seen[name] = (sent, answer[:15], "DRIVER_OK" in flags)
        print("     %s image: frames sent %d, answer on the port %r, driver running %s" % (name, sent, answer[:15], "DRIVER_OK" in flags))
    say("card: the ordinary image uses it (the control)", seen["ordinary"][0] > 0 and seen["ordinary"][1][:8] == b"HTTP/1.1" and seen["ordinary"][2], seen["ordinary"])
    say("card: the minimal image sends no frame", seen["minimal"][0] == 0, seen["minimal"][0])
    say("card: no port answers", seen["minimal"][1] == b"", seen["minimal"][1])
    say("card: no driver of the card runs: no queue, so no DMA and no interrupt of it", not seen["minimal"][2])


def check(args):
    d = "/tmp/bm-min-%d" % os.getpid()
    os.makedirs(d)
    try:
        crc = os.path.join(d, "model.crc")
        args.tie_crc = None
        bm_test.make_crc(args, args.model, crc)
        data = bytearray(open(args.model, "rb").read())
        data[len(data) // 2] ^= 1
        bad = os.path.join(d, "bad.bin")
        with open(bad, "wb") as f:
            f.write(data)
        for name, model in (("whole", args.model), ("damaged", bad)):
            m = bm_test.Machine(args, cfg("console", "prompt=hello world\n"), 2, model, crc=crc, tcp_peer_conns=None)
            try:
                s = m.wait_exit()
            finally:
                m.close()
            ok = b"[done status=0 " in s if name == "whole" else b"model check failed" in s and b"[generate]" not in s
            say("check: a %s model" % name, ok, s.decode("latin1")[-800:])
    finally:
        shutil.rmtree(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="*", help="links typed card check (default: all)")
    ap.add_argument("--efi", required=True)
    ap.add_argument("--full-efi", required=True)
    ap.add_argument("--linux", required=True, help="the engine under Linux")
    ap.add_argument("--run", default="", help="what runs that (qemu-aarch64 on another machine)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--qemu")
    bm_test.add_arch_args(ap)
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    args.efi, args.full_efi = os.path.abspath(args.efi), os.path.abspath(args.full_efi)
    for f in (links, typed, card, check):
        if not args.cmd or f.__name__ in args.cmd:
            f(args)
    print("%d failed" % len(FAILS) if FAILS else "all passed")
    return bool(FAILS)


if __name__ == "__main__":
    sys.exit(main())
