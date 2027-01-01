#!/usr/bin/env python3
"""
hv_test.py -- check platform/vmbus.s, netvsc.s and hv_ic.s without Hyper-V;
with --arch x86 the x86 image's vmbus.asm, netvsc.asm and hv_ic.asm.

hv_mock (tests/hv_mock.s; x86/baremetal/tests/hv_mock.asm) links the driver
objects against a hypercall entry that forwards every hypercall to this
script (on x86 also every rdmsr and wrmsr of a synthetic register), and
takes its memory from a file both sides map. This script is the host: the hypervisor's synthetic
registers and message page, the VMBus control protocol, the two ring buffers
of each channel, the NVSP and RNDIS side of a synthetic network card and the
shutdown channel. It checks what the guest sends field by field, and feeds
it frames, back pressure and malformed input; the fuzz mode then writes
seeded random packets, transfers, RNDIS messages, shutdown-channel messages,
channel messages and ring indexes where the host writes them, checking after
each batch that the guest still receives and that the shutdown channel still
works (--seed, --fuzz-iters). Several shutdown channels, and one rescinded and
offered again after start, are cases of their own.
--tdx is the confidential VM image as an Azure guest on Intel
TDX under a paravisor: the host reaches only the pages the guest made visible,
and the SynIC, HvPostMessage and HvSignalEvent are the hypervisor's, asked for by
TDCALL (hv_mock.asm; [linux] v6.12 arch/x86/hyperv/ivm.c, drivers/hv).

Layouts are transcribed from Linux v6.6: include/asm-generic/hyperv-tlfs.h
(hv_message, hv_input_post_message, synthetic registers in
arch/arm64/include/asm/hyperv-tlfs.h), include/linux/hyperv.h (channel
messages, hv_ring_buffer, vmpacket_descriptor, vmtransfer_page_packet_header,
vmbus_channel_packet_page_buffer, icmsg_hdr, icmsg_negotiate,
shutdown_msg_data), drivers/net/hyperv/hyperv_net.h (nvsp_message and its
members, rndis_message) and include/linux/rndis.h.

The model is written from the same sources as the driver, by the same hand.
It shows that the driver is consistent with that reading over many packets
and ring wraps and survives bad input. What it cannot show: that a real
Hyper-V host agrees.
"""

import argparse
import mmap
import os
import random
import shlex
import struct
import subprocess
import sys
import tempfile

MEM_BASE = 0x20000000
MEM_SIZE = 16 << 20
SCRATCH = MEM_BASE + 0x1000
PAGE = 4096
CALL_NEXT = 0xFFFF0001
CALL_RDMSR, CALL_WRMSR = 0xFFFF0002, 0xFFFF0003      # x86: a synthetic register
CALL_TDCALL = 0xFFFF0004
VTOM = 1 << 47                      # --tdx: the bit that says shared
SIMP_PAGE, SIEFP_PAGE = MEM_BASE + 0x4000, MEM_BASE + 0x5000    # --tdx: the hypervisor's own
U64 = (1 << 64) - 1

REG_VERSION, REG_GUEST_OSID, REG_VP_INDEX = 0x100, 0x00090002, 0x00090003
REG_SINT0, REG_SCONTROL, REG_SIEFP, REG_SIMP, REG_EOM = 0x000A0000, 0x000A0010, 0x000A0012, 0x000A0013, 0x000A0014
# x86: the same registers as MSRs ([linux] asm/hyperv-tlfs.h); the hypercall
# page MSR has no ARM counterpart
MSR_HYPERCALL = 0x40000001
MSR_REGS = {0x40000000: REG_GUEST_OSID, 0x40000002: REG_VP_INDEX, 0x40000080: REG_SCONTROL,
            0x40000082: REG_SIEFP, 0x40000083: REG_SIMP, 0x40000084: REG_EOM}
MSR_REGS.update({0x40000090 + i: REG_SINT0 + i for i in range(16)})
X86_VECTOR = 0xF3

NIC_GUID = bytes.fromhex("635161f83edfc546913ff2d2f965ed0e")
SHUTDOWN_GUID = bytes.fromhex("31600b0e13523449818b38d90ced39db")
HEARTBEAT_GUID = bytes.fromhex("394f16571591784eab55382f3bd5422d")
MAC = bytes.fromhex("000d3a112233")

PKT_INBAND, PKT_XFER, PKT_GPA, PKT_COMP = 6, 7, 9, 11
NVSP_INIT, NVSP_INIT_DONE = 1, 2
NVSP_NDIS_VER, NVSP_RECV_BUF, NVSP_RECV_BUF_DONE = 100, 101, 102
NVSP_SEND_BUF, NVSP_SEND_BUF_DONE, NVSP_RNDIS, NVSP_RNDIS_DONE = 104, 105, 107, 108
NVSP_NDIS_CONFIG, NVSP_VF_ASSOC = 125, 128


class Failure(Exception):
    pass


def check(cond, what):
    if not cond:
        raise Failure(what)


class Mem:
    def __init__(self, path):
        self.f = open(path, "r+b")
        self.m = mmap.mmap(self.f.fileno(), MEM_SIZE)
        self.visible = None             # --tdx: the frames the host can reach

    def off(self, gpa, n):
        check(MEM_BASE <= gpa and gpa + n <= MEM_BASE + MEM_SIZE, "guest address %#x+%d outside its memory" % (gpa, n))
        if self.visible is not None:
            for p in range(gpa // PAGE, (gpa + max(n, 1) - 1) // PAGE + 1):
                check(p in self.visible, "the host is given %#x, a private page" % (p * PAGE))
        return gpa - MEM_BASE

    def guest(self, gpa, n):
        """the guest's own memory, which the test looks into"""
        check(MEM_BASE <= gpa and gpa + n <= MEM_BASE + MEM_SIZE, "guest address %#x+%d outside its memory" % (gpa, n))
        return bytes(self.m[gpa - MEM_BASE:gpa - MEM_BASE + n])

    def rd(self, gpa, n):
        o = self.off(gpa, n)
        return bytes(self.m[o:o + n])

    def wr(self, gpa, data):
        o = self.off(gpa, len(data))
        self.m[o:o + len(data)] = data

    def u32(self, gpa):
        return struct.unpack("<I", self.rd(gpa, 4))[0]

    def set32(self, gpa, v):
        self.wr(gpa, struct.pack("<I", v))


class Ring:
    """One hv_ring_buffer: header page {write_index, read_index, interrupt_mask,
    pending_send_sz, reserved[12], feature_bits}, then the data area."""

    def __init__(self, mem, gpa, pages):
        self.mem, self.hdr, self.data, self.size = mem, gpa, gpa + PAGE, (pages - 1) * PAGE
        self.idx = 0                    # the host's own index (read or write)
        self.wraps = 0

    def get(self, at, n):
        at %= self.size
        first = min(n, self.size - at)
        return self.mem.rd(self.data + at, first) + (self.mem.rd(self.data, n - first) if n > first else b"")

    def put(self, at, data):
        at %= self.size
        first = min(len(data), self.size - at)
        self.mem.wr(self.data + at, data[:first])
        if first < len(data):
            self.mem.wr(self.data, data[first:])

    # guest -> host
    def read_packets(self):
        out = []
        while True:
            w = self.mem.u32(self.hdr)
            check(w < self.size, "guest write index %d outside the ring" % w)
            avail = (w - self.idx) % self.size
            if avail == 0:
                break
            check(avail >= 24, "ring holds %d bytes, less than a packet" % avail)
            typ, off8, len8, flags, trans = struct.unpack("<HHHHQ", self.get(self.idx, 16))
            total = len8 * 8
            check(total >= 16 and total + 8 <= avail, "packet length %d does not fit the %d bytes written" % (total, avail))
            check(off8 * 8 >= 16 and off8 * 8 <= total, "payload offset %d" % (off8 * 8))
            pkt = self.get(self.idx, total)
            trailer = struct.unpack("<Q", self.get(self.idx + total, 8))[0]
            check(trailer == self.idx << 32, "packet trailer %#x, expected the old write index %d << 32" % (trailer, self.idx))
            if self.idx + total + 8 >= self.size:
                self.wraps += 1
            self.idx = (self.idx + total + 8) % self.size
            self.mem.set32(self.hdr + 4, self.idx)
            out.append((typ, flags, trans, pkt[:off8 * 8], pkt[off8 * 8:]))
        return out

    # host -> guest
    def room(self):
        r = self.mem.u32(self.hdr + 4)
        check(r < self.size, "guest read index %d outside the ring" % r)
        free = (r - self.idx) % self.size
        return free if free else self.size

    def write_packet(self, pkt):
        pkt += bytes(-len(pkt) % 8)
        if self.room() <= len(pkt) + 8:
            return False
        self.put(self.idx, pkt + struct.pack("<Q", self.idx << 32))
        if self.idx + len(pkt) + 8 >= self.size:
            self.wraps += 1
        self.idx = (self.idx + len(pkt) + 8) % self.size
        self.mem.set32(self.hdr, self.idx)
        return True


def descriptor(typ, off, total, flags, trans):
    return struct.pack("<HHHHQ", typ, off // 8, (total + 7) // 8, flags, trans)


class Channel:
    def __init__(self, host, offer, out_ring, in_ring):
        self.host, self.offer, self.out, self.inn = host, offer, out_ring, in_ring
        self.queue = []                 # packets waiting for room in the ring to the guest
        self.signals = 0
        self.signals_when_blocked = 0

    def send(self, pkt):
        self.queue.append(pkt)
        self.flush()

    def flush(self):
        while self.queue and self.inn.write_packet(self.queue[0]):
            self.queue.pop(0)
        # pending_send_sz: the host waits for this much room and wants a signal
        self.host.mem.set32(self.inn.hdr + 12, len(self.queue[0]) + 8 if self.queue else 0)


class Host:
    def __init__(self, mem, opt):
        self.mem, self.opt = mem, opt
        self.regs = {REG_VP_INDEX: 0, REG_VERSION: (10 << 48) | (0 << 32) | 26100}
        self.hypercall_msr = 0
        self.tdx = opt.get("tdx")
        if self.tdx:
            mem.visible = {SIMP_PAGE // PAGE, SIEFP_PAGE // PAGE}
            self.regs[REG_SIMP], self.regs[REG_SIEFP] = SIMP_PAGE | VTOM, SIEFP_PAGE | VTOM
            self.proxied = set()        # SINTs the paravisor was told of
            self.told = False           # the hypervisor has the guest OS id
        self.msgs = []                  # channel messages waiting for the message slot
        self.connected = None           # negotiated version
        self.conn_id = None
        self.int_page = None
        self.gpadls = {}                # handle -> {"relid", "want", "pfns"}
        self.channels = {}              # relid -> Channel
        self.post_fail = opt.get("busy", 0)
        self.posts = 0
        self.eoms = 0
        self.delivered = 0
        self.held = False               # True: the host does not look at its rings
        self.offers = [
            dict(guid=HEARTBEAT_GUID, relid=2, conn=0x2002, sub=0),
            dict(guid=SHUTDOWN_GUID, relid=3, conn=0x2003, sub=0),
            dict(guid=NIC_GUID, relid=9, conn=0x2009, sub=1),      # a sub-channel must not be picked
            dict(guid=NIC_GUID, relid=10, conn=0x200A, sub=0),
        ]
        self.nic = Nic(self)
        self.ic = Shutdown(self)
        self.seen = []                  # channel message types from the guest, in order
        self.offers += opt.get("more_offers", [])
        if "relids" in opt:             # {the usual number: another}
            for o in self.offers:
                o["relid"] = opt["relids"].get(o["relid"], o["relid"])
        self.rescinded = set()          # relids taken back, not yet released by the guest
        self.released = []

    # ---- hypercalls -----------------------------------------------------------
    def hypercall(self, x):
        control, code = x[0], x[0] & 0xFFFF
        fast = (control >> 16) & 1
        if self.tdx:                    # through the hypercall page, so to the paravisor
            check(code == 0xDB and self.hypercall_msr & 1, "hypercall %#x to the paravisor" % control)
            n, start = control >> 32 & 0xFFF, control >> 48 & 0xFFF
            check(not fast and 0 < n <= 510 and start < n, "visibility call %#x" % control)
            part, vis, zero = struct.unpack("<QII", self.mem.guest(x[1], 16))
            check((part, vis, zero) == (U64, 3, 0), "visibility call: partition %#x, visibility %d, %d" % (part, vis, zero))
            done = min(n, start + 100)  # a part at a time, as the hypervisor may
            for p in struct.unpack("<%dQ" % done, self.mem.guest(x[1] + 16, 8 * done))[start:]:
                check(MEM_BASE <= p * PAGE < MEM_BASE + MEM_SIZE and p not in self.mem.visible, "page %#x made visible, again or outside" % p)
                self.mem.visible.add(p)
            return (done << 32, 0, 0)
        if code in (0x50, 0x51):
            check(fast and (control >> 32) & 0xFFF == 1, "register hypercall control %#x: fast with one element expected" % control)
            check(x[1] == U64 and x[2] == 0xFFFFFFFE, "register hypercall for partition %#x vp %#x" % (x[1], x[2]))
            if code == 0x50:
                v = self.regs.get(x[3], 0)
                return (0, v & U64, v >> 64)
            return (self.set_reg(x[3], x[5]), 0, 0)
        if code == 0x5C:
            check(not fast, "HvPostMessage must not be a fast call")
            return (self.post(x[1]), 0, 0)
        if code == 0x5D:
            check(fast, "HvSignalEvent is a fast call")
            return (self.signal(x[1] & 0xFFFFFFFF), 0, 0)
        raise Failure("unknown hypercall %#x" % control)

    def tdcall(self, r10, r11, rdx, r8, r12, r13):
        """TDG.VP.VMCALL, which passes the paravisor by (-> r10, r11)"""
        if r10 == 0:
            check(r11 in (31, 32) and rdx == 0 and r8 == 0, "TDVMCALL %d" % r11)
            check(REG_SINT0 <= MSR_REGS.get(r12, 0) <= REG_EOM or r12 == 0x40000000, "MSR %#x asked of the hypervisor" % r12)
            if r12 == 0x40000000:
                check(r11 == 32 and r13 >> 63, "guest OS id")
                self.told = True
                return (0, 0)
            check(r11 == 32 or r13 == 0, "a value with a read")
            v = self.msr(r11 == 32, r12, r13, hypervisor=True)
            return (v, 0) if r11 == 32 else (0, v & U64)
        check(self.told and (r11, r8, r12, r13) == (0, 0, 0, 0), "hypercall %#x by TDCALL: r11 %#x r8 %#x r12 %#x r13 %#x" % (r10, r11, r8, r12, r13))
        if r10 == 0x5C:
            check(rdx & VTOM == 0, "HvPostMessage input with the vTOM bit")
            return (0, self.post(rdx))
        check(r10 == 0x1005D, "hypercall %#x by TDCALL" % r10)
        check(rdx >> 32 == 0, "HvSignalEvent flags")
        return (0, self.signal(rdx))

    def msr(self, write, msr, value, hypervisor=False):
        """x86: rdmsr (-> the value) or wrmsr (-> 0, or nonzero for a value refused)"""
        if self.tdx and not hypervisor and REG_SINT0 <= MSR_REGS.get(msr, 0) <= REG_EOM:
            sint = MSR_REGS[msr] - REG_SINT0
            check(write and sint < 16 and value == self.regs.get(MSR_REGS[msr], 0) | 1 << 20, "the paravisor's SynIC MSR %#x: %#x" % (msr, value))
            self.proxied.add(sint)
            return 0
        if msr == MSR_HYPERCALL:
            if write:
                check(value & 1 and value & ~0xFFF, "hypercall MSR %#x: page and enable bit" % value)
                self.hypercall_msr = value
                return 0
            return self.hypercall_msr
        check(msr in MSR_REGS, "%s of MSR %#x, not a synthetic register" % ("wrmsr" if write else "rdmsr", msr))
        reg = MSR_REGS[msr]
        if write:
            return self.set_reg(reg, value)
        check(reg != REG_EOM, "rdmsr of EOM")
        return self.regs.get(reg, 1 << 16 if REG_SINT0 <= reg < REG_SINT0 + 16 else 0)

    def set_reg(self, reg, value):
        if reg == REG_SINT0 + 2 and self.opt.get("nopoll") and value & (1 << 18):
            return 5                    # this hypervisor has no polling mode
        if reg == REG_EOM:
            self.eoms += 1
            self.deliver()
            return 0
        self.regs[reg] = value
        if reg == REG_GUEST_OSID:
            check(value >> 63 == 1 and value != 0, "guest OS id %#x" % value)
        self.deliver()
        return 0

    def deliver(self):
        simp, sint = self.regs.get(REG_SIMP, 0), self.regs.get(REG_SINT0 + 2, 1 << 16)
        if not self.msgs or not simp & 1 or not self.regs.get(REG_SCONTROL, 0) & 1 or sint & (1 << 16):
            return
        if self.opt.get("deaf") and sint & (1 << 18):
            return                      # a hypervisor that takes the polling bit and delivers nothing
        if self.tdx:
            check(simp & ~0xFFF & ~VTOM == SIMP_PAGE, "SIMP %#x: not the page the hypervisor named" % simp)
            if 2 not in self.proxied:
                return
        slot = (simp & ~0xFFF & ~VTOM) + 2 * 256
        if self.mem.u32(slot) != 0:
            return                      # the guest has not taken the last one
        m = self.msgs.pop(0)
        size = len(m)
        if isinstance(m, tuple):        # (payload, the size the header claims): fuzz
            m, size = m
        self.delivered += 1
        self.mem.wr(slot + 4, struct.pack("<BBHQ", size, 1 if self.msgs else 0, 0, 0) + m + bytes(240 - len(m)))
        self.mem.set32(slot, 1)

    def message(self, m):
        self.msgs.append(m)
        self.deliver()

    def post(self, gpa):
        check(gpa % PAGE == 0, "HvPostMessage input at %#x is not page aligned" % gpa)
        conn, _, mtype, size = struct.unpack("<IIII", self.mem.rd(gpa, 16))
        check(mtype == 1 and size <= 240, "posted message type %d size %d" % (mtype, size))
        m = self.mem.rd(gpa + 16, size)
        typ = struct.unpack("<I", m[:4])[0]
        self.posts += 1
        if typ == 14:
            version = struct.unpack("<I", m[8:12])[0]
            want = 4 if version >= 0x50000 else 1
            if self.opt.get("maxver", 0x50003) < 0x50000 and conn == 4:
                return 18               # an old host has no connection 4
            check(conn == want, "INITIATE_CONTACT for %#x on connection %d" % (version, conn))
        else:
            check(self.connected is not None, "message %d before the connection" % typ)
            check(conn == self.conn_id, "message %d on connection %d, expected %d" % (typ, conn, self.conn_id))
            if self.post_fail and self.posts % 3 != 0:
                self.post_fail -= 1
                return 19               # insufficient buffers: the guest must try again
        self.seen.append(typ)
        self.channel_message(typ, m)
        return 0

    def signal(self, conn):
        relids = []
        if conn == 2:                   # shared connection: the interrupt page says which channels
            check(self.int_page is not None, "signal on the shared connection without an interrupt page")
            bits = int.from_bytes(self.mem.rd(self.int_page + 2048, 2048), "little")
            self.mem.wr(self.int_page + 2048, bytes(2048))
            relids = [r for r in self.channels if bits >> r & 1]
            check(relids, "signal on the shared connection with no channel bit set")
        else:
            relids = [r for r, c in self.channels.items() if c.offer["conn"] == conn]
            check(relids, "signal on unknown connection %#x" % conn)
        for r in relids:
            ch = self.channels[r]
            ch.signals += 1
            if ch.queue:
                ch.signals_when_blocked += 1
            self.service(ch)
        return 0

    def service(self, ch):
        if self.held:
            return
        ch.flush()
        for pkt in ch.out.read_packets():
            (self.nic if ch.offer["guid"] == NIC_GUID else self.ic).packet(ch, *pkt)
        ch.flush()

    def release(self):
        self.held = False
        for ch in self.channels.values():
            self.service(ch)

    # ---- VMBus control messages ---------------------------------------------
    def channel_message(self, typ, m):
        if typ == 14:                   # INITIATE_CONTACT
            check(len(m) == 40, "INITIATE_CONTACT of %d bytes" % len(m))
            _, _, version, vcpu, word, mon1, mon2 = struct.unpack("<IIIIQQQ", m)
            check(vcpu == self.regs[REG_VP_INDEX], "target_vcpu %d" % vcpu)
            if self.tdx:
                check(mon1 & VTOM and mon2 & VTOM, "monitor pages %#x %#x without the vTOM bit" % (mon1, mon2))
                mon1, mon2 = mon1 & ~VTOM, mon2 & ~VTOM
                self.mem.off(mon1, PAGE), self.mem.off(mon2, PAGE)
            check(mon1 and mon2 and mon1 != mon2 and mon1 % PAGE == 0 and mon2 % PAGE == 0, "monitor pages %#x %#x" % (mon1, mon2))
            ok = version <= self.opt.get("maxver", 0x50003) and version not in self.opt.get("refuse", ())
            if ok:
                self.connected = version
                if version >= 0x50000:
                    check(word == 2, "msg_sint / msg_vtl word %#x, expected SINT 2 at VTL 0" % word)
                    self.conn_id = 0x1234
                else:
                    check(word and word % PAGE == 0, "interrupt page %#x" % word)
                    self.int_page, self.conn_id = word, 1
            self.message(struct.pack("<IIBBHI", 15, 0, 1 if ok else 0, 0, 0, self.conn_id or 0))
        elif typ == 3:                  # REQUESTOFFERS
            check(len(m) == 8, "REQUESTOFFERS of %d bytes" % len(m))
            dedicated = 0 if self.connected < 0x50000 else 1
            for o in self.offers:
                o["dedicated"] = dedicated
                self.message(self.offer_msg(o))
            rng = self.opt.get("junk")
            if rng:                     # fuzz: offers no driver wants, and messages nobody waits for
                for _ in range(rng.randrange(48)):
                    if rng.random() < 0.5:
                        guid = rng.choice([rng.randbytes(16), NIC_GUID, SHUTDOWN_GUID])
                        sub = rng.randrange(1, 65536) if guid in (NIC_GUID, SHUTDOWN_GUID) else rng.randrange(65536)
                        self.message(self.offer_msg(dict(guid=guid, relid=rng.randrange(11, 256), conn=rng.randrange(1 << 32),
                                                         sub=sub, dedicated=rng.randrange(2))))
                    else:
                        self.message(junk_message(rng))
            self.message(struct.pack("<II", 4, 0))
        elif typ == 8:                  # GPADL_HEADER
            _, _, relid, handle, buflen, ranges, count, offset = struct.unpack("<IIIIHHII", m[:28])
            n = count // PAGE
            check(ranges == 1 and offset == 0 and count % PAGE == 0 and buflen == 8 + 8 * n, "GPADL header: ranges %d offset %d bytes %d buflen %d" % (ranges, offset, count, buflen))
            check(relid in [o["relid"] for o in self.offers], "GPADL for unknown channel %d" % relid)
            check(handle not in self.gpadls, "GPADL handle %#x used twice" % handle)
            k = (len(m) - 28) // 8
            check(len(m) == 28 + 8 * k and k == min(n, 26), "GPADL header of %d bytes for %d pages" % (len(m), n))
            self.gpadls[handle] = dict(relid=relid, want=n, pfns=list(struct.unpack("<%dQ" % k, m[28:])))
            self.gpadl_done(handle)
        elif typ == 9:                  # GPADL_BODY
            handle = struct.unpack("<I", m[12:16])[0]
            check(handle in self.gpadls, "GPADL body for unknown handle %#x" % handle)
            g = self.gpadls[handle]
            k = (len(m) - 16) // 8
            check(len(m) == 16 + 8 * k and 0 < k <= 28 and len(g["pfns"]) + k <= g["want"], "GPADL body of %d bytes" % len(m))
            g["pfns"] += struct.unpack("<%dQ" % k, m[16:])
            self.gpadl_done(handle)
        elif typ == 5:                  # OPENCHANNEL
            check(len(m) == 148, "OPENCHANNEL of %d bytes" % len(m))
            _, _, relid, openid, handle, vp, down = struct.unpack("<IIIIIII", m[:28])
            check(m[28:] == bytes(120), "OPENCHANNEL user data not zero")
            g = self.gpadls.get(handle)
            check(g and g["relid"] == relid and len(g["pfns"]) == g["want"], "OPENCHANNEL with GPADL %#x" % handle)
            check(vp == self.regs[REG_VP_INDEX] and 2 <= down <= g["want"] - 2, "OPENCHANNEL target_vp %d, ring split at page %d" % (vp, down))
            offer = [o for o in self.offers if o["relid"] == relid][0]
            base = g["pfns"][0] * PAGE
            out_ring, in_ring = Ring(self.mem, base, down), Ring(self.mem, base + down * PAGE, g["want"] - down)
            for r in (out_ring, in_ring):
                check(self.mem.u32(r.hdr) == 0 and self.mem.u32(r.hdr + 4) == 0, "ring indices not zero at open")
                check(self.mem.u32(r.hdr + 64) == 1, "ring feature bits %#x" % self.mem.u32(r.hdr + 64))
            check(relid not in self.channels and relid not in self.rescinded, "OPENCHANNEL for channel %d, open or rescinded" % relid)
            ch = self.channels[relid] = Channel(self, offer, out_ring, in_ring)
            self.message(struct.pack("<IIIII", 6, 0, relid, openid, 0))
            if offer["guid"] == SHUTDOWN_GUID:
                self.ic.opened(ch)
        elif typ == 13:                 # RELID_RELEASED
            check(len(m) == 12, "RELID_RELEASED of %d bytes" % len(m))
            relid = struct.unpack("<I", m[8:12])[0]
            check(relid in self.rescinded, "RELID_RELEASED for channel %d, not rescinded" % relid)
            self.rescinded.discard(relid)
            self.released.append(relid)
        else:
            raise Failure("unexpected channel message %d" % typ)

    def rescind(self, relid):
        """take an open channel back ([linux] vmbus_onoffer_rescind's message)"""
        self.channels.pop(relid, None)
        self.offers = [o for o in self.offers if o["relid"] != relid]
        self.rescinded.add(relid)
        self.message(struct.pack("<III", 2, 0, relid))

    def offer_late(self, o):
        self.offers.append(o)
        self.message(self.offer_msg(o))

    def offer_msg(self, o):
        return struct.pack("<II16s16sQQHH120sHHIBBHI", 1, 0, o["guid"], bytes([o["relid"] & 0xFF]) * 16, 0, 0, 0, 0,
                           bytes(120), o["sub"], 0, o["relid"], 0, 0, o.get("dedicated", 1), o["conn"])

    def gpadl_done(self, handle):
        g = self.gpadls[handle]
        if len(g["pfns"]) == g["want"]:
            p = g["pfns"]
            check(all(p[i] == p[0] + i for i in range(len(p))), "GPADL %#x: frame numbers not in order" % handle)
            self.mem.off(p[0] * PAGE, len(p) * PAGE)
            self.message(struct.pack("<IIIII", 10, 0, g["relid"], handle, 0))


# channel message types a driver waits for at some point: never sent as junk
AWAITED = (4, 6, 10, 15)


def junk_message(rng):
    """a channel message of a random type and size, or one whose header claims more than the slot holds"""
    typ = rng.choice([0, 2, 3, 5, 7, 8, 9, 11, 12, 13, 14, 16, 17, 22, 24, 0xFFFFFFFF, rng.randrange(1 << 32)])
    if typ in AWAITED:
        typ = 0x7777
    m = struct.pack("<II", typ, 0) + rng.randbytes(rng.randrange(233))
    if rng.random() < 0.2:
        return (m, rng.randrange(len(m), 256))
    return m


class Nic:
    """The host side of netvsc: NVSP messages, the two shared buffers, RNDIS."""

    SUB = 1728                          # receive buffer sub-allocation

    def __init__(self, host):
        self.host, self.mem, self.opt = host, host.mem, host.opt
        self.ch = None
        self.nvsp = None
        self.inits = []
        self.config = None
        self.ndis = None
        self.recv = None                # (gpa, bytes)
        self.send = None
        self.section = self.opt.get("section", 6144)
        self.free = []                  # free receive sub-allocations
        self.out = {}                   # transaction id -> sub-allocations of a transfer in flight
        self.next_trans = 0x100
        self.backlog = []               # (RNDIS messages, control) waiting for sub-allocations
        self.tx = []                    # frames the guest sent
        self.tx_hold = False            # True: completions for sent frames are kept back
        self.tx_held = []
        self.rndis_seen = []
        self.filter = None
        self.bad_completions = 0
        self.completions = 0

    def nvsp_msg(self, typ, body=b""):
        return (struct.pack("<I", typ) + body).ljust(40, b"\0")

    def complete(self, trans, typ, body=b"", size=None):
        m = self.nvsp_msg(typ, body)
        if size:
            m = m[:size]
        self.ch.send(descriptor(PKT_COMP, 16, 16 + len(m), 0, trans) + m)

    def buffer(self, handle, what):
        g = self.host.gpadls.get(handle)
        check(g and len(g["pfns"]) == g["want"] and g["relid"] == self.ch.offer["relid"], "%s buffer GPADL %#x" % (what, handle))
        return g["pfns"][0] * PAGE, g["want"] * PAGE

    def packet(self, ch, typ, flags, trans, head, body):
        self.ch = ch
        if typ == PKT_COMP:
            check(len(body) == 8, "receive completion of %d bytes" % len(body))
            t, status = struct.unpack("<II", body)
            check(t == NVSP_RNDIS_DONE and status == 1, "receive completion type %d status %d" % (t, status))
            check(trans in self.out, "completion for unknown transfer %#x" % trans)
            self.free += self.out.pop(trans)
            self.completions += 1
            self.pump()
            return
        if typ == PKT_GPA:
            check(len(head) == 40 and flags == 1, "page-buffer packet header %d bytes, flags %d" % (len(head), flags))
            _, n, length, offset, pfn = struct.unpack("<IIIIQ", head[16:])
            check(n == 1 and offset + length <= PAGE, "page buffer: %d ranges, offset %d length %d" % (n, offset, length))
            check(len(body) == 40, "NVSP message of %d bytes" % len(body))
            t, chan, index, size = struct.unpack("<IIII", body[:16])
            check(t == NVSP_RNDIS and chan == 1 and index == 0xFFFFFFFF and size == 0, "RNDIS control send: type %d channel %d section %#x size %d" % (t, chan, index, size))
            self.rndis_control(self.mem.rd(pfn * PAGE + offset, length))
            self.complete(trans, NVSP_RNDIS_DONE, struct.pack("<I", 1))
            return
        check(typ == PKT_INBAND, "packet type %d from the guest" % typ)
        check(len(body) == 40, "NVSP message of %d bytes" % len(body))
        t = struct.unpack("<I", body[:4])[0]
        if t == NVSP_INIT:
            lo, hi = struct.unpack("<II", body[4:12])
            check(lo == hi and flags == 1, "NVSP INIT %#x..%#x flags %d" % (lo, hi, flags))
            self.inits.append(lo)
            ok = lo <= self.opt.get("nvsp", 0x60001)
            if ok:
                self.nvsp = lo
            self.complete(trans, NVSP_INIT_DONE, struct.pack("<III", lo, 34, 1 if ok else 3), self.opt.get("short"))
        elif t == NVSP_NDIS_CONFIG:
            check(flags == 0 and self.nvsp and self.nvsp > 2, "NDIS config: flags %d, NVSP %s" % (flags, self.nvsp))
            self.config = struct.unpack("<IIQ", body[4:20])
        elif t == NVSP_NDIS_VER:
            check(flags == 0, "NDIS version with a completion requested")
            self.ndis = struct.unpack("<II", body[4:12])
        elif t == NVSP_RECV_BUF:
            handle, ident = struct.unpack("<IH", body[4:10])
            check(ident == 0xCAFE and flags == 1 and self.ndis, "receive buffer id %#x flags %d" % (ident, flags))
            self.recv = self.buffer(handle, "receive")
            n = self.recv[1] // self.SUB
            self.free = list(range(n))
            self.complete(trans, NVSP_RECV_BUF_DONE, struct.pack("<IIIIII", 1, 1, 0, self.SUB, n, n * self.SUB), self.opt.get("short") and 28)
        elif t == NVSP_SEND_BUF:
            handle, ident = struct.unpack("<IH", body[4:10])
            check(ident == 0 and flags == 1 and self.recv, "send buffer id %#x flags %d" % (ident, flags))
            self.send = self.buffer(handle, "send")
            self.complete(trans, NVSP_SEND_BUF_DONE, struct.pack("<II", 1, self.section), self.opt.get("short") and 12)
        elif t == NVSP_RNDIS:
            chan, index, size = struct.unpack("<III", body[4:16])
            check(chan == 0 and flags == 1 and self.send, "frame send: channel %d flags %d" % (chan, flags))
            check(index < self.send[1] // self.section and 44 + 60 <= size <= self.section, "frame send: section %d size %d" % (index, size))
            check(trans not in [t for t, _ in self.tx_held], "transaction id %#x in flight twice" % trans)
            m = self.mem.rd(self.send[0] + index * self.section, size)
            mt, mlen, doff, dlen, o1, o2, o3, p1, p2, vc, res = struct.unpack("<11I", m[:44])
            check(mt == 1 and mlen == size and doff == 36 and dlen == size - 44, "RNDIS packet: type %d length %d data at %d + %d in a section of %d" % (mt, mlen, doff, dlen, size))
            check((o1, o2, o3, p1, p2, vc, res) == (0,) * 7, "RNDIS packet header: unused fields not zero")
            self.tx.append((index, m[44:]))
            if self.tx_hold:
                self.tx_held.append((trans, index))
            else:
                self.complete(trans, NVSP_RNDIS_DONE, struct.pack("<I", 1))
        else:
            raise Failure("NVSP message %d from the guest" % t)

    def release_tx(self):
        self.tx_hold = False
        for trans, _ in self.tx_held:
            self.complete(trans, NVSP_RNDIS_DONE, struct.pack("<I", 1))
        self.tx_held = []

    def rndis_control(self, m):
        typ, length, ident = struct.unpack("<III", m[:12])
        check(length == len(m), "RNDIS message length %d in %d bytes" % (length, len(m)))
        self.rndis_seen.append(typ)
        if typ == 2:
            major, minor, xfer = struct.unpack("<III", m[12:24])
            check(length == 24 and (major, minor) == (1, 0) and xfer >= 0x4000, "RNDIS INITIALIZE %d.%d max %#x" % (major, minor, xfer))
            r = struct.pack("<IIIIIIIIIIIII", 0x80000002, 52, ident, 0, 1, 0, 1, 0, 8, 0x4000, 3, 0, 0)
        elif typ == 4:
            oid, blen, boff, vc = struct.unpack("<IIII", m[12:28])
            check(length == 28 and oid in (0x01010101, 0x00010114) and blen == 0 and boff == 20, "RNDIS QUERY oid %#x buffer %d at %d" % (oid, blen, boff))
            if oid == 0x01010101:
                r = struct.pack("<IIIIII", 0x80000004, 24 + 12 + 6, ident, 0, 6, 16 + 12) + bytes(12) + MAC
            else:                       # media connect state: 0 = connected
                r = struct.pack("<IIIIII", 0x80000004, 24 + 4, ident, 0, 4, 16) + struct.pack("<I", 0)
        elif typ == 5:
            oid, blen, boff, vc = struct.unpack("<IIII", m[12:28])
            check(length == 32 and oid == 0x0001010E and blen == 4 and boff == 20, "RNDIS SET oid %#x buffer %d at %d" % (oid, blen, boff))
            self.filter = struct.unpack("<I", m[28:32])[0]
            r = struct.pack("<IIII", 0x80000005, 16, ident, 0)
        else:
            raise Failure("RNDIS control message %d" % typ)
        self.deliver([r], control=1)

    # ---- host -> guest ---------------------------------------------------------
    def rndis_packet(self, frame, ppi=0):
        """RNDIS_MSG_PACKET with ppi bytes of per-packet information in front of the data."""
        return struct.pack("<11I", 1, 44 + ppi + len(frame), 36 + ppi, len(frame), 0, 0, 0, 36 if ppi else 0, ppi, 0, 0) + bytes(ppi) + frame

    def deliver(self, msgs, control=0):
        self.backlog.append((msgs, control))
        self.pump()

    def pump(self):
        while self.backlog and len(self.free) >= len(self.backlog[0][0]):
            msgs, control = self.backlog.pop(0)
            slots = [self.free.pop(0) for _ in msgs]
            ranges = b""
            for s, m in zip(slots, msgs):
                check(len(m) <= self.SUB, "test: message of %d bytes" % len(m))
                self.mem.wr(self.recv[0] + s * self.SUB, m)
                ranges += struct.pack("<II", len(m), s * self.SUB)
            self.raw_transfer(ranges, len(msgs), slots, control)

    def raw_transfer(self, ranges, count, slots=(), control=0, pageset=0xCAFE, nvsp=NVSP_RNDIS):
        trans = self.next_trans
        self.next_trans += 1
        self.out[trans] = list(slots)
        head = struct.pack("<HBBI", pageset, 0, 0, count) + ranges
        body = self.nvsp_msg(nvsp, struct.pack("<III", control, 0xFFFFFFFF, 0))
        self.ch.send(descriptor(PKT_XFER, 16 + len(head), 16 + len(head) + len(body), 1, trans) + head + body)


class Shutdown:
    """The host side of the shutdown channel."""

    def __init__(self, host):
        self.host = host
        self.ch = None
        self.answers = []
        self.lenient = False            # fuzz: answers to malformed requests are not held to the format

    def message(self, typ, body, tid):
        hdr = struct.pack("<HHHHHHIBBBB", 3, 0, typ, 3, 0, len(body), 0, tid, 3, 0, 0)     # transaction | request
        m = struct.pack("<II", 0, len(hdr) + len(body)) + hdr + body
        self.ch.send(descriptor(PKT_INBAND, 16, 16 + len(m), 1, 0x5000 + tid) + m)

    def opened(self, ch):
        self.ch = ch
        versions = [(1, 0), (3, 0), (1, 0), (3, 0), (3, 1), (3, 2)]
        self.message(0, struct.pack("<HHI", 2, 4, 0) + b"".join(struct.pack("<HH", *v) for v in versions), 1)

    def shutdown(self, flags, tid):
        self.message(3, struct.pack("<III", 0, 0, flags) + bytes(2048), tid)

    def packet(self, ch, typ, flags, trans, head, body):
        check(typ == PKT_INBAND and flags == 0, "shutdown channel: packet type %d flags %d" % (typ, flags))
        if self.lenient:
            check(len(body) >= 28 and body[25] == 5, "shutdown channel: answer of %d bytes, icflags %s" % (len(body), body[25:26].hex()))
            self.answers.append((struct.unpack("<H", body[12:14])[0], struct.unpack("<I", body[20:24])[0], body[28:28 + 16]))
            return
        _, size = struct.unpack("<II", body[:8])
        fw, mtype, mv, msize, status, tid, icflags = struct.unpack("<IHIHIBB", body[8:26])
        check(trans == 0x5000 + tid, "answer under transaction id %#x for request %d" % (trans, tid))
        check(icflags == 5, "icflags %d, expected transaction | response" % icflags)
        self.answers.append((mtype, status, body[28:28 + 16]))


class Guest:
    def __init__(self, args, opt):
        fd, self.path = tempfile.mkstemp(prefix="hv-mem-")
        os.ftruncate(fd, MEM_SIZE)
        os.close(fd)
        self.mem = Mem(self.path)
        self.host = Host(self.mem, opt)
        cmd = shlex.split(args.run) + [args.bin, self.path] + (["1"] if args.trace else [])
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE if not args.trace else None)
        self.calls = 0
        self.x86 = args.arch == "x86"
        self.last = self.run()

    def run(self):
        """Serve hypercalls until the guest asks for its next command."""
        while True:
            raw = self.p.stdout.read(56)
            if len(raw) != 56:
                err = self.p.stderr.read().decode(errors="replace") if self.p.stderr else ""
                raise Failure("the guest program ended (status %s)\n%s" % (self.p.wait(), err))
            x = struct.unpack("<7Q", raw)
            if x[0] == CALL_NEXT:
                return x[1], x[2]
            self.calls += 1
            try:
                if x[0] in (CALL_RDMSR, CALL_WRMSR):
                    check(self.x86, "a register call from the ARM mock")
                    r = (self.host.msr(x[0] == CALL_WRMSR, x[1], x[2]) & U64, 0, 0)
                elif x[0] == CALL_TDCALL:
                    r = self.host.tdcall(*x[1:]) + (0,)
                else:
                    r = self.host.hypercall(x)
            except Failure:
                self.close()
                raise
            self.p.stdin.write(struct.pack("<3Q", *r))
            self.p.stdin.flush()

    def cmd(self, c, a=0, b=0):
        self.p.stdin.write(struct.pack("<3Q", c, a, b))
        self.p.stdin.flush()
        if c == 0:
            self.p.wait()
            return None
        self.last = self.run()
        return self.last

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.mem.m.close()
        self.mem.f.close()
        if os.path.exists(self.path):
            os.unlink(self.path)

    # ---- commands ----------------------------------------------------------------
    def probe(self):
        r, mac = self.cmd(1)
        return r, mac.to_bytes(8, "little")[:6]

    def rx(self):
        n, buf = self.cmd(2)
        return self.mem.guest(buf, n) if n else None

    def tx(self, frame):
        self.mem.m[SCRATCH - MEM_BASE:SCRATCH - MEM_BASE + len(frame)] = frame
        return self.cmd(3, SCRATCH, len(frame))[0]


def frame(rng, n):
    return bytes([0xFF] * 6) + MAC + b"\x08\x00" + rng.randbytes(n - 14)


MODES = {
    "v53": {},
    "v40": {"maxver": 0x40000, "power": 1},                      # shared event connection, interrupt page
    "refuse": {"refuse": (0x50003, 0x50002), "nvsp": 0x50000},   # versions the host answers "not supported"
    "nopoll": {"nopoll": 1, "nvsp": 2, "short": 16},             # SINT polling refused; NVSP 1; short completions
    "busy": {"busy": 40, "section": 2048, "power": 1},           # HvPostMessage "insufficient buffers"
    "deaf": {"deaf": 1},                                         # no message while SINT2 is in polling mode
}
# x86 has no polling mode (nopoll, deaf); its NVSP 1 / short-completion case
X86_MODES = {k: v for k, v in MODES.items() if k not in ("nopoll", "deaf")}
X86_MODES["short"] = {"nvsp": 2, "short": 16}


def run_mode(args, name, opt):
    g = Guest(args, opt)
    host, nic, ic = g.host, g.host.nic, g.host.ic
    rng = random.Random(1)
    n = {}
    try:
        # ---- bus, shutdown channel --------------------------------------------
        # (through power_init / power_poll of power.s in the modes that say so)
        power = opt.get("power")

        def stop_poll():
            if not power:
                return g.cmd(5)[0]
            return max(g.cmd(7)[0] for _ in range(8))            # power_poll looks every 5 ms

        check(g.cmd(6 if power else 4)[0] == 0, "hv_ic_init failed")
        want = min(opt.get("maxver", 0x50003), 0x50003)
        while want in opt.get("refuse", ()):
            want -= 1
        check(host.connected == want, "VMBus version %#x negotiated, expected %#x" % (host.connected or 0, want))
        sint = host.regs.get(REG_SINT0 + 2, 0)
        if g.x86:                       # Linux's vector, unmasked, no polling mode (a #GP on x86 if refused)
            check(sint & 0xFF == X86_VECTOR and not sint & ((1 << 16) | (1 << 18)), "SINT2 %#x: vector 0xF3, unmasked" % sint)
            check(host.hypercall_msr & 1, "hypercall page not enabled")
        else:
            check(sint & 0xFF == 21 and not sint & (1 << 16), "SINT2 %#x: vector 21 from the DSDT, unmasked" % sint)
            check(bool(sint & (1 << 18)) == (not opt.get("nopoll") and not opt.get("deaf")), "SINT2 %#x polling bit" % sint)
        check(host.regs.get(REG_SIMP, 0) & 1 and host.regs.get(REG_SIEFP, 0) & 1 and host.regs.get(REG_SCONTROL, 0) & 1, "SynIC not enabled")
        check(3 in host.channels and len(host.channels) == 1, "channels open after hv_ic_init: %s" % list(host.channels))
        check(stop_poll() == 0, "a stop reported before any was sent")
        check(len(ic.answers) == 1, "no answer to the version negotiation")

        def power_json():
            n_, at = g.cmd(9)
            return __import__("json").loads(g.mem.guest(at, n_))

        if power:
            j = power_json()
            check(j["source"] == "hyperv" and j["request"] == "none" and j["action"] == "none" and "address" not in j,
                  "power_json before a request: %s" % j)
        mtype, status, body = ic.answers[0]
        check(mtype == 0 and struct.unpack("<HHIHHHH", body) == (1, 1, 0, 3, 0, 3, 2), "negotiation answer %s" % body.hex())

        # ---- network card -------------------------------------------------------
        r, mac = g.probe()
        check(r == 0, "netvsc_probe returned %d" % r)
        check(mac == MAC, "MAC %s" % mac.hex())
        check(10 in host.channels and 9 not in host.channels, "network channel opened: %s" % list(host.channels))
        top = opt.get("nvsp", 0x60001)
        check(nic.nvsp == top and nic.inits[0] == 0x60001, "NVSP %#x after tries %s" % (nic.nvsp, [hex(v) for v in nic.inits]))
        if top > 2:
            check(nic.config == (1514, 0, 8), "NDIS config %s: mtu 1514, 802.1Q only (SR-IOV bit clear)" % (nic.config,))
        check(nic.ndis == ((6, 30) if top > 0x40000 else (6, 1)), "NDIS version %s" % (nic.ndis,))
        check(nic.recv[1] == 2 << 20 and nic.send[1] == 512 << 10, "buffer sizes %d %d" % (nic.recv[1], nic.send[1]))
        check(nic.rndis_seen == [2, 4, 5, 4] and nic.filter == 0xD, "RNDIS messages %s filter %s" % (nic.rndis_seen, nic.filter))
        nsect = min(nic.send[1] // nic.section, 128)
        n["messages"] = len(host.seen)

        # ---- frames out: every length class, enough to wrap the ring twice ----
        sent = 0
        lengths = [14, 15, 59, 60, 61, 64, 590, 1500, 1513, 1514]
        while host.channels[10].out.wraps < 2:
            f = frame(rng, lengths[sent % len(lengths)])
            check(g.tx(f) == 0, "netvsc_tx refused frame %d" % sent)
            check(len(nic.tx) == sent + 1, "frame %d did not reach the host" % sent)
            got = nic.tx[-1][1]
            check(got == f.ljust(60, b"\0"), "frame %d of %d bytes arrived as %d bytes" % (sent, len(f), len(got)))
            sent += 1
        check(g.tx(bytes(1515)) == 1 and g.tx(bytes(13)) == 1 and len(nic.tx) == sent, "an oversized or undersized frame was sent")
        n["sent"] = sent

        # ---- frames in: single, batched, with per-packet information ----------
        rcvd = 0
        start = host.channels[10].inn.wraps
        while host.channels[10].inn.wraps < start + 2:
            batch = [frame(rng, rng.choice(lengths[3:])) for _ in range(rng.choice([1, 1, 2, 5, 17]))]
            nic.deliver([nic.rndis_packet(f, ppi=rng.choice([0, 12, 32])) for f in batch])
            for f in batch:
                got = g.rx()
                check(got == f, "received frame %d differs (%s bytes)" % (rcvd, len(got) if got else "no"))
                rcvd += 1
            check(g.rx() is None, "a frame nobody sent")
            check(not nic.out, "transfer not completed after its last frame")
        n["received"] = rcvd

        # ---- more frames than the receive buffer holds: the host waits for
        # completions; more packets than the ring holds: it waits for room ----
        flood = [frame(rng, 60 + i % 200) for i in range(3000)]
        for f in flood:
            nic.deliver([nic.rndis_packet(f)])
        check(nic.backlog, "test: the receive buffer did not fill")
        for i, f in enumerate(flood):
            check(g.rx() == f, "flood frame %d differs" % i)
        check(g.rx() is None and not nic.backlog and not nic.out, "flood: something left behind")
        junk = descriptor(PKT_INBAND, 16, 16 + 40, 0, 0) + nic.nvsp_msg(133, bytes(36))
        ch = host.channels[10]
        for i in range(6000):
            ch.send(junk)
        check(ch.queue, "test: the ring to the guest did not fill")
        f = frame(rng, 777)
        nic.deliver([nic.rndis_packet(f)])
        check(g.rx() == f and not ch.queue, "frame behind 6000 unknown packets")
        check(ch.signals_when_blocked > 0, "the host waited for room and was never signalled")
        n["signals"] = ch.signals

        # ---- completions for sent frames kept back: the sections run out ------
        nic.tx_hold = True
        base = len(nic.tx)
        for i in range(nsect):
            check(g.tx(frame(rng, 100)) == 0, "netvsc_tx %d of %d refused while sections were free" % (i, nsect))
        check(sorted(i for i, _ in nic.tx[base:]) == list(range(nsect)), "sections used: %s" % sorted(i for i, _ in nic.tx[base:]))
        check(g.tx(frame(rng, 100)) == 1, "netvsc_tx accepted a frame with every section in flight")
        nic.release_tx()
        check(g.tx(frame(rng, 100)) == 0, "netvsc_tx refused after the completions arrived")     # taken by netvsc_tx itself
        n["sections"] = nsect

        # ---- the host stops reading: the ring to it fills, sends are refused --
        host.held = True
        nic.tx_hold = True
        k = 0
        while g.tx(frame(rng, 64)) == 0:
            k += 1
            check(k <= nsect, "netvsc_tx never refused while the host was not reading")
        nic.release_tx()
        host.release()
        nic.release_tx()
        check(g.rx() is None, "a frame nobody sent")
        check(g.tx(frame(rng, 64)) == 0, "netvsc_tx refused after the host read its ring")

        # ---- malformed input: each is dropped, the transfer still completed ---
        good = frame(rng, 300)
        gm = nic.rndis_packet(good)
        bad = [
            struct.pack("<II", 100, nic.recv[1] - 50),                          # range runs past the buffer
            struct.pack("<II", 0xFFFFFFF0, 0x20),                               # length wraps
            struct.pack("<II", 4, 0),                                           # shorter than a header
        ]
        for rg in bad:
            nic.raw_transfer(rg, 1)
            check(g.rx() is None and not nic.out, "bad range %s" % rg.hex())
        nic.raw_transfer(struct.pack("<II", len(gm), 0), 1, pageset=0xBEEF)
        check(g.rx() is None and not nic.out, "transfer for another page set")
        nic.raw_transfer(struct.pack("<II", len(gm), 0), 1, nvsp=NVSP_NDIS_VER)
        check(g.rx() is None and not nic.out, "transfer with another NVSP message")
        nic.raw_transfer(struct.pack("<II", len(gm), 0), 0x10000000)
        check(g.rx() is None and not nic.out, "transfer with a range count beyond the packet")
        for m in (
            struct.pack("<II", 1, 5000) + gm[8:],                               # message longer than its range
            gm[:8] + struct.pack("<II", 36, 2000) + gm[16:],                    # data longer than the message
            gm[:8] + struct.pack("<II", 0xFFFFFFF8, 300) + gm[16:],             # data offset wraps
            gm[:8] + struct.pack("<II", 36, 0) + gm[16:],                       # no data
            struct.pack("<II", 7, len(gm)) + gm[8:],                            # status indication
            struct.pack("<II", 1, 40) + gm[8:40],                               # header cut short
        ):
            nic.deliver([m, gm])
            check(g.rx() == good, "frame after a bad RNDIS message %s" % m[:16].hex())
            check(g.rx() is None and not nic.out, "bad RNDIS message %s" % m[:16].hex())
        big = nic.rndis_packet(bytes(1600))                                      # longer than a frame, fits the buffer
        nic.deliver([big])
        check(len(g.rx() or b"") == 1600, "1600-byte frame")
        # a VF is announced: nothing changes
        ch.send(descriptor(PKT_INBAND, 16, 16 + 40, 0, 0) + nic.nvsp_msg(NVSP_VF_ASSOC, struct.pack("<II", 1, 7)))
        nic.deliver([gm])
        check(g.rx() == good, "frame after a VF association")
        check(g.tx(good) == 0 and nic.tx[-1][1] == good, "send after a VF association")

        # ---- stop request ----------------------------------------------------------
        check(stop_poll() == 0, "a stop reported before any was sent")
        ic.shutdown(7, 9)                                                         # not a flag value
        check(stop_poll() == 0 and ic.answers[-1][:2] == (3, 0x80004005), "unknown shutdown flags: %s" % (ic.answers[-1][:2],))
        restart = name in ("v40", "refuse")
        ic.shutdown(2 if restart else 1, 10)
        r = stop_poll()
        check(r == (1 if power or not restart else 2), "after a %s request the poll returned %d" % ("restart" if restart else "shutdown", r))
        check(ic.answers[-1][:2] == (3, 0), "shutdown answer %s" % (ic.answers[-1][:2],))
        check(host.eoms == host.delivered and not host.msgs, "%d messages delivered, EOM written %d times" % (host.delivered, host.eoms))
        if power:                       # what /v1/internal/power and its event route answer
            j = power_json()
            want_j = ("Hyper-V restart", "reset") if restart else ("Hyper-V shutdown", "poweroff")
            check((j["source"], j["request"], j["action"]) == ("hyperv",) + want_j, "power_json after the request: %s" % j)
        if power and g.x86:             # power_off: plat_exit with onexit= reboot after a restart request, else poweroff
            how = g.cmd(8)[0]
            check(how == (2 if restart else 1), "plat_exit asked for %s after a %s request" % ({1: "poweroff"}.get(how, "reboot"), "restart" if restart else "shutdown"))
        elif power:                     # power_off: PSCI SYSTEM_RESET after a restart request, else SYSTEM_OFF
            psci = g.cmd(8)[0]
            check(psci == (0x84000009 if restart else 0x84000008), "PSCI call %#x after a %s request" % (psci, "restart" if restart else "shutdown"))
            g.p.stdin.write(struct.pack("<3Q", 0, 0, 0))
            g.p.stdin.flush()
            g.p.wait()
        else:
            g.cmd(0)
        print("ok   %-7s vmbus %d.%d, nvsp %#x, %d channel messages, %d frames out, %d in, %d sections, %d hypercalls"
              % (name, want >> 16, want & 0xFFFF, nic.nvsp, n["messages"], len(nic.tx), n["received"] + 3000, nsect, g.calls))
        return True
    except Failure as e:
        print("FAIL %-7s %s" % (name, e))
        return False
    finally:
        g.close()


def run_relid(args, name, opt):
    """The host gives its channels numbers of its choice. One that has no bit in the
    interrupt page is not used: with the shared event connection the guest
    would set a bit in other memory of its own."""
    try:
        for relid in (16383, 16384, 0x20000, 0x100000, 0x7FFFFFFF, 0xFFFFFFFF):
            fits = relid < 2048 * 8
            for usual, what in ((10, "network"), (3, "shutdown")):
                o = dict(opt, relids={usual: relid})
                if not args.tdx:
                    o["maxver"] = 0x40000       # channels without an interrupt of their own
                g = Guest(args, o)
                try:
                    r = g.probe()[0] if usual == 10 else g.cmd(4)[0]
                    check((r == 0) == fits and (relid in g.host.channels) == fits,
                          "%s channel %#x: result %d, channels open %s" % (what, relid, r, sorted(g.host.channels)))
                    if fits and usual == 10:
                        check(g.tx(bytes(range(64))) == 0 and len(g.host.nic.tx) == 1, "a frame on channel %d" % relid)
                    g.cmd(0)
                finally:
                    g.close()
        print("ok   %-7s channel numbers past the interrupt page are not used" % name)
        return True
    except Failure as e:
        print("FAIL %-7s %s" % (name, e))
        return False


CHANNEL_MODES = {
    # two channels of the shutdown type: both opened, the stop comes on the second
    "multi": {"power": 1, "more_offers": [dict(guid=SHUTDOWN_GUID, relid=4, conn=0x2004, sub=0)]},
    # after start the host rescinds the shutdown channel and offers another
    "late": {"power": 1},
}


def run_channels(args, name, opt):
    """Shutdown channels that come and go."""
    g = Guest(args, opt)
    host, ic = g.host, g.host.ic
    try:
        check(g.cmd(6)[0] == 0, "power_init")
        r, mac = g.probe()
        check(r == 0 and mac == MAC, "netvsc_probe returned %d" % r)
        poll = lambda: max(g.cmd(7)[0] for _ in range(8))           # power_poll looks every 5 ms
        if name == "multi":
            check(3 in host.channels and 4 in host.channels, "shutdown channels open: %s" % sorted(host.channels))
            check(poll() == 0 and len(ic.answers) == 2, "negotiations answered: %d" % len(ic.answers))
            ic.ch = host.channels[4]
            ic.shutdown(1, 21)
        else:
            check(3 in host.channels and poll() == 0 and len(ic.answers) == 1, "shutdown channel at start")
            host.rescind(3)
            check(poll() == 0, "a stop reported after a rescind")
            check(host.released == [3] and 3 not in host.channels, "relids released: %s" % host.released)
            host.offer_late(dict(guid=SHUTDOWN_GUID, relid=5, conn=0x2005, sub=0, dedicated=1))
            check(poll() == 0, "a stop reported after a late offer")
            check(5 in host.channels and len(ic.answers) == 2, "late shutdown channel: open %s, answers %d" % (sorted(host.channels), len(ic.answers)))
            # an offer of a channel nobody takes, and one of another shutdown
            # channel's sub-channel, after start: neither is opened
            host.offer_late(dict(guid=HEARTBEAT_GUID, relid=6, conn=0x2006, sub=0, dedicated=1))
            host.offer_late(dict(guid=SHUTDOWN_GUID, relid=7, conn=0x2007, sub=1, dedicated=1))
            check(poll() == 0 and sorted(host.channels) == [5, 10], "channels open: %s" % sorted(host.channels))
            for n in range(40):         # again and again: more often than there is room for offers
                host.rescind(5 if n == 0 else 0x40 + n - 1)
                check(poll() == 0, "a stop reported after rescind %d" % n)
                host.offer_late(dict(guid=SHUTDOWN_GUID, relid=0x40 + n, conn=0x2040 + n, sub=0, dedicated=1))
                check(poll() == 0 and 0x40 + n in host.channels, "shutdown channel offered again, %d times: not opened" % (n + 1))
            ic.shutdown(1, 22)
        check(poll() == 1 and ic.answers[-1][:2] == (3, 0), "the stop request: answers %s" % ic.answers[-1:])
        check(host.eoms == host.delivered and not host.msgs, "%d messages delivered, EOM written %d times" % (host.delivered, host.eoms))
        check(g.cmd(8)[0] == (1 if g.x86 else 0x84000008), "no poweroff was asked for")
        g.p.stdin.write(struct.pack("<3Q", 0, 0, 0))
        g.p.stdin.flush()
        g.p.wait()
        print("ok   %-7s shutdown channels %s, released %s, %d hypercalls" % (name, sorted(c for c, ch in host.channels.items() if ch.offer["guid"] == SHUTDOWN_GUID), host.released, g.calls))
        return True
    except Failure as e:
        print("FAIL %-7s %s" % (name, e))
        return False
    finally:
        g.close()


def fuzz_ic(rng, ic):
    """a shutdown-channel message with random header fields and body, as the host would frame it"""
    typ = rng.choice([0, 0, 3, 3, 1, 2, 4, rng.randrange(65536)])
    if typ == 0 and rng.random() < 0.7:     # NEGOTIATE: counts that may not fit what follows
        nf, nm = rng.choice([(rng.randrange(4), rng.randrange(6)), (rng.randrange(65536), rng.randrange(65536)), (0, 0)])
        body = struct.pack("<HHI", nf, nm, 0) + b"".join(struct.pack("<HH", rng.randrange(5), rng.randrange(4))
                                                       for _ in range(rng.randrange(12)))
    elif typ == 3 and rng.random() < 0.7:   # SHUTDOWN: flags of any value, a body cut short or not
        body = struct.pack("<III", 0, 0, rng.choice([0, 1, 2, 3, 4, 5, rng.randrange(1 << 32)]))[:rng.choice([12, 12, 8, 4, 0])]
    else:
        body = rng.randbytes(rng.randrange(300))
    tid = rng.randrange(256)
    hdr = struct.pack("<HHHHHHIBBBB", rng.randrange(65536), rng.randrange(65536), typ, rng.randrange(65536),
                      rng.randrange(65536), rng.randrange(65536), rng.randrange(1 << 32), tid, rng.randrange(256), 0, 0)
    m = struct.pack("<II", 0, len(hdr) + len(body)) + hdr + body
    if rng.random() < 0.1:
        m = m[:rng.randrange(len(m))]        # shorter than the headers
    kind = PKT_INBAND if rng.random() < 0.9 else rng.choice([PKT_XFER, PKT_GPA, PKT_COMP, 1, 0xFFFF])
    ic.ch.send(descriptor(kind, 16, 16 + len(m), 1, 0x5000 + tid) + m)


def run_fuzz(args, name, opt):
    """Seeded random input wherever the host writes, after a normal bring-up:
    packets on the network channel with any type, payload offset and NVSP
    content; transfer-page packets with any ranges, counts, page sets and
    NVSP types; RNDIS messages taken apart and put back wrong; messages on
    the shutdown channel with any header and body; ring indexes outside the
    ring and pending_send_sz of any value; channel messages in the message
    slot; and at bring-up, offers no driver wants and messages nobody waits
    for. The guest must not fault (the mock ends with status 5 if it does),
    every 50 inputs a frame must still arrive and a frame still go out, and
    at the end a real stop request must still reach power_poll."""
    rng = random.Random(args.seed)
    g = Guest(args, dict(opt, junk=random.Random(args.seed + 1)))
    host, nic, ic = g.host, g.host.nic, g.host.ic
    kinds = ["nvsp", "comp", "xfer", "xfer", "rndis", "rndis", "type", "ic", "ic", "index", "pending", "slot"]
    seen = dict.fromkeys(kinds, 0)
    stops = 0
    try:
        check(g.cmd(6)[0] == 0 and 3 in host.channels, "power_init did not open the shutdown channel")
        check(g.cmd(7)[0] == 0 and len(ic.answers) == 1, "negotiation not answered")
        ic.lenient = True
        r, mac = g.probe()
        check(r == 0 and mac == MAC and 10 in host.channels, "netvsc_probe returned %d" % r)
        ch, ich = host.channels[10], host.channels[3]

        def drain(n=64):
            for _ in range(n):
                if g.rx() is None:
                    return

        def alive(tag):
            f = frame(rng, rng.choice([60, 333, 1514]))
            nic.deliver([nic.rndis_packet(f)])
            for _ in range(256):
                got = g.rx()
                if got == f:
                    break
                check(got is not None, "%s: a frame sent did not arrive" % tag)
            else:
                raise Failure("%s: the frame never came out" % tag)
            drain()
            check(g.tx(f) == 0 and nic.tx[-1][1] == f.ljust(60, b"\0"), "%s: a frame did not go out" % tag)

        alive("before the fuzz pass")
        for i in range(args.fuzz_iters):
            k = rng.choice(kinds)
            seen[k] += 1
            if k == "nvsp":             # in-band NVSP of any type, length and payload offset
                body = struct.pack("<I", rng.choice([1, 2, 100, 101, 102, 104, 105, 107, 108, 125, 128, 133, rng.randrange(1 << 32)]))
                body += rng.randbytes(rng.randrange(120))
                total = 16 + len(body)
                off = rng.choice([16, 16, 0, 8, total, total + 8, rng.randrange(0, total + 64)]) & ~7
                ch.send(descriptor(PKT_INBAND, off, total, 0, rng.randrange(1 << 64)) + body)
            elif k == "comp":           # completions nobody asked for
                body = struct.pack("<I", rng.choice([2, 102, 105, 108, rng.randrange(1 << 32)])) + rng.randbytes(rng.randrange(60))
                ch.send(descriptor(PKT_COMP, 16, 16 + len(body), 0, rng.randrange(1 << 64)) + body)
            elif k == "xfer":           # transfer-page packets: ranges anywhere, counts that fit or not
                n = rng.choice([1, 1, 2, 5, 0, rng.randrange(1 << 32)])
                ranges = b""
                for _ in range(min(n, rng.randrange(1, 9))):
                    ln, at = rng.choice([(rng.randrange(1, 2000), rng.randrange(nic.recv[1])),
                                         (rng.randrange(1 << 32), rng.randrange(1 << 32)),
                                         (rng.randrange(60), nic.recv[1] - rng.randrange(60))])
                    if at + 64 <= nic.recv[1] and rng.random() < 0.5:
                        nic.mem.wr(nic.recv[0] + at, rng.randbytes(min(64, nic.recv[1] - at)))
                    ranges += struct.pack("<II", ln, at)
                nic.raw_transfer(ranges, n, control=rng.randrange(2),
                                 pageset=rng.choice([0xCAFE, 0xCAFE, 0xCAFE, rng.randrange(65536)]),
                                 nvsp=rng.choice([NVSP_RNDIS, NVSP_RNDIS, NVSP_RNDIS, rng.randrange(1 << 32)]))
                drain()
            elif k == "rndis":          # an RNDIS packet with fields or bytes changed, or random bytes
                m = bytearray(nic.rndis_packet(frame(rng, rng.choice([60, 200, 1514])), ppi=rng.choice([0, 12])))
                if rng.random() < 0.3:
                    m = bytearray(rng.randbytes(rng.randrange(1, nic.SUB)))
                else:
                    for _ in range(rng.randrange(1, 5)):
                        at = rng.choice([0, 4, 8, 12, 28, 32, rng.randrange(len(m))]) & ~3
                        if at + 4 <= len(m):
                            m[at:at + 4] = struct.pack("<I", rng.choice([0, 1, 7, 0xFFFFFFFF, rng.randrange(1 << 32), rng.randrange(4096)]))
                nic.deliver([bytes(m)] + ([nic.rndis_packet(frame(rng, 64))] if rng.random() < 0.3 else []),
                            control=rng.choice([0, 0, 0, 1]))
                drain()
            elif k == "type":           # packet types the driver does not take
                body = rng.randbytes(rng.randrange(8, 100))
                ch.send(descriptor(rng.choice([0, 1, 5, 8, 10, 12, 0xFFFF, rng.randrange(65536)]), 16, 16 + len(body), 0, 0) + body)
            elif k == "ic":
                fuzz_ic(rng, ic)
                for _ in range(4):
                    stops += g.cmd(5)[0] != 0
            elif k == "index":          # ring indexes outside the ring: nothing to read, no room to write
                r_ = rng.choice([ch.inn, ich.inn])
                bad = rng.choice([r_.size, r_.size + 8, 0xFFFFFFFF, rng.randrange(r_.size, 1 << 32)])
                r_.mem.set32(r_.hdr, bad)
                check(g.rx() is None, "a frame read from a ring whose write index is %#x" % bad)
                g.cmd(5)
                r_.mem.set32(r_.hdr, r_.idx)
                o = ch.out
                keep = o.mem.u32(o.hdr + 4)
                bad = rng.choice([o.size, o.size + 8, 0xFFFFFFFF, rng.randrange(o.size, 1 << 32)])
                o.mem.set32(o.hdr + 4, bad)
                check(g.tx(frame(rng, 64)) == 1, "a frame written to a ring whose read index is %#x" % bad)
                o.mem.set32(o.hdr + 4, keep)
            elif k == "pending":        # the host wants a signal for any amount of room
                r_ = rng.choice([ch.inn, ich.inn])
                r_.mem.set32(r_.hdr + 12, rng.choice([0, 1, r_.size, 0xFFFFFFFF, rng.randrange(1 << 32)]))
                drain(4)
                g.cmd(5)
                r_.mem.set32(r_.hdr + 12, 0)
            elif k == "slot":           # channel messages after start
                host.message(junk_message(rng))
                g.cmd(5)
            if i % 50 == 49:
                alive("after input %d (%s)" % (i, k))
        alive("after the fuzz pass")

        # a real stop request still arrives, and is acted on
        ic.lenient = False
        ic.answers = []
        ic.shutdown(1, 200)
        r = max(g.cmd(7)[0] for _ in range(8))
        check(r == 1 and ic.answers and ic.answers[-1][:2] == (3, 0), "the stop request after the fuzz pass: poll %d, answers %s" % (r, ic.answers[-1:]))
        if g.x86:
            check(g.cmd(8)[0] == 1, "plat_exit did not ask for poweroff")
        else:
            check(g.cmd(8)[0] == 0x84000008, "PSCI SYSTEM_OFF expected")
        g.p.stdin.write(struct.pack("<3Q", 0, 0, 0))
        g.p.stdin.flush()
        g.p.wait()
        print("ok   %-7s seed %d, %d inputs (%s), %d frames in, %d out, %d stop answers, %d hypercalls"
              % (name, args.seed, args.fuzz_iters, " ".join("%s %d" % kv for kv in seen.items()),
                 nic.completions, len(nic.tx), stops, g.calls))
        return True
    except Failure as e:
        print("FAIL %-7s seed %d: %s" % (name, args.seed, e))
        return False
    finally:
        g.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--mode", action="append")
    ap.add_argument("--trace", action="store_true", help="trace=1 in the guest, its console on stderr")
    ap.add_argument("--arch", choices=("a64", "x86"), default="a64")
    ap.add_argument("--tdx", action="store_true", help="the same objects as an Azure guest on Intel TDX (hv_mock_tdx)")
    ap.add_argument("--seed", type=int, default=1, help="fuzz mode: the random seed")
    ap.add_argument("--fuzz-iters", type=int, default=4000, help="fuzz mode: inputs written")
    args = ap.parse_args()
    modes = dict(X86_MODES if args.arch == "x86" else MODES)
    modes["relid"] = {}
    modes["fuzz"] = {"power": 1}
    modes.update(CHANNEL_MODES)
    if args.tdx:                        # no interrupt page the host can read, so no version before 5.0
        del modes["v40"]
        modes = {k: dict(v, tdx=1) for k, v in modes.items()}
    ok = True
    for name in args.mode or list(modes):
        run = run_fuzz if name == "fuzz" else run_relid if name == "relid" else run_channels if name in CHANNEL_MODES else run_mode
        ok &= run(args, name, modes[name])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
