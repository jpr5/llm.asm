#!/usr/bin/env python3
"""look.py -- what a DGX Spark has that TIE's GPU engine needs to know.

    python3 gpu/spark/look.py

It only reads.  It needs no root, installs nothing, changes no setting, starts
nothing on the GPU, uses no network, and ends within a minute.  It writes one
file, its log, in ~/tie-spark/logs (--logs DIR: elsewhere).

What it prints is meant to be passed on: no host name, user name, address,
serial number or UUID.  It asks for none of them, and what it prints and logs
goes through clean() as well, which takes out anything that looks like one.

Where the facts come from:
  /proc and /sys       the system, the CPU, the memory, the GPU's PCI entry,
                       the TPM, Secure Boot
  /dev/nvidiactl       NVIDIA's kernel driver, asked as nvidia-smi asks it:
                       which GPU this is, its compute classes, where its memory
                       is.  (Requests and layouts: NVIDIA's open-gpu-kernel-
                       modules, the same from 580.126.09 to 621.73.07.)
  libnvidia-ml.so.1    NVIDIA's management library, for two questions: how the
                       GPU addresses memory, and whether it gives a signed
                       report about itself

Exit status: 0 the summary is complete, 1 the driver did not answer (the
summary says where it stopped), 2 this is not Linux on ARM64.
"""
import argparse
import ctypes
import glob
import json
import os
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time

LIMIT = 20          # seconds for each of the two parts that ask the driver
ROOT = ""           # --root DIR: read /proc, /sys, /etc and /dev under DIR (look_test.py)
LOG = []

CLASSES = {         # what an engine on NVIDIA's driver opens, and what for
    0xCEC0: ("BLACKWELL_COMPUTE_B", "our Blackwell kernels"),
    0xCAB5: ("BLACKWELL_DMA_COPY_B", "copies"),
    0xC661: ("HOPPER_USERMODE_A", "the doorbell"),
    0xC56F: ("AMPERE_CHANNEL_GPFIFO_A", "the work queue"),
}
CHIPS = {(0x1A0, 0x0): "GB100", (0x1A0, 0x2): "GB102", (0x1A0, 0xB): "GB10B", (0x1B0, 0x2): "GB202",
         (0x1B0, 0x3): "GB203", (0x1B0, 0x5): "GB205", (0x1B0, 0x6): "GB206", (0x1B0, 0x7): "GB207",
         (0x1B0, 0xB): "GB20B", (0x1B0, 0xC): "GB20C"}
EVERYDAY = {"root", "home", "user", "admin", "ubuntu", "linux", "localhost", "nvidia", "spark", "dgx", "dgx-spark", "gpu", "tie"}
CORES = {0xD85: "Cortex-X925", 0xD87: "Cortex-A725"}


# ------------------------------------------------------------ what may leave --
def private():
    """This machine's own names, as clean() looks for them."""
    names = {socket.gethostname(), platform.node(), os.environ.get("USER", ""), os.environ.get("LOGNAME", ""),
             os.path.basename(os.path.expanduser("~"))}
    names |= {n.split(".")[0] for n in names}
    # (a short or an everyday name would take out ordinary words)
    return sorted((n for n in names if len(n) > 2 and n.lower() not in EVERYDAY),
                  key=len, reverse=True)


def clean(s, names=None):
    s = str(s)
    home = os.path.expanduser("~")
    if len(home) > 1:
        s = s.replace(home, "~")
    s = re.sub(r"/home/[^/\s]+", "~", s)
    s = re.sub(r"\b(GPU-|MIG-)?[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", "[uuid]", s)
    s = re.sub(r"\b[0-9a-fA-F]{2}([:-][0-9a-fA-F]{2}){5}\b", "[mac]", s)
    s = re.sub(r"\S+@\S+", "[name@host]", s)
    s = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[address]", s)
    s = re.sub(r"\b(?:[0-9a-fA-F]{1,4}:){4,7}[0-9a-fA-F]{0,4}\b", "[address]", s)
    s = re.sub(r"(?i)(?<![\w:])(?=[0-9a-f:]*::)[0-9a-f:]{4,39}(?![\w:])", "[address]", s)
    s = re.sub(r"(?i)\b(serial\S*)(\s*[:=]\s*|\s+)\S+", r"\1\2[serial]", s)
    s = re.sub(r"\b\d{10,}\b", "[number]", s)
    for n in private() if names is None else names:
        s = re.sub(r"(?i)(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", "[name]", s)
    return s


def say(key="", val=""):
    line = clean(("%-13s %s" % (key, val)).rstrip() if val != "" else key)
    LOG.append(line)
    print(line, flush=True)


def note(line):
    LOG.append(clean("  # " + line))


class Stopped(SystemExit):
    """Somebody ends this program: a time limit around it, Ctrl-C, a closed terminal"""


def stoppable():
    """From here on SIGTERM, SIGINT and SIGHUP end this program the way an error does: every `finally` still
    runs, and what it started is stopped with it.  A second one doesn't disturb that"""
    def stop(number, _):
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        raise Stopped(128 + number)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stop)


# ------------------------------------------------------------------- reading --
def read(path, binary=False):
    try:
        with open(ROOT + path, "rb") as f:
            b = f.read()
    except OSError as e:
        note("%s: %s" % (path, e.strerror))
        return None
    return b if binary else b.decode("utf-8", "replace").strip("\0\n ")


def find(pattern):
    return [p[len(ROOT):] for p in sorted(glob.glob(ROOT + pattern))]


def exists(path):
    return os.path.exists(ROOT + path)


def gib(kib):
    return "%.1f GiB" % (kib / 1048576.0)


def may(path):
    """Can this user open the device? (asked, not tried)"""
    return "you may open it" if os.access(ROOT + path, os.R_OK | os.W_OK) else "you may NOT open it"


# --------------------------------------------------------- the system, by /proc --
def system():
    rel = dict(re.findall(r'^(\w+)="?(.*?)"?$', read("/etc/os-release") or "", re.M))
    dgx = read("/etc/dgx-release") or ""
    name = re.search(r'^DGX_PRETTY_NAME="?([^"\n]*)', dgx, re.M)
    ota = re.findall(r'^DGX_(?:OTA|SWBUILD)_VERSION="?([\w.]+)', dgx, re.M)
    say("system", "%s; %s %s" % (rel.get("PRETTY_NAME", "?"), name.group(1) if name else "no /etc/dgx-release",
                                 ota[-1] if ota else ""))
    say("kernel", "%s, %s, pages of %d" % (platform.release(), platform.machine(), os.sysconf("SC_PAGE_SIZE")))


def cpu():
    n = {}
    for p in find("/sys/devices/system/cpu/cpu[0-9]*/regs/identification/midr_el1"):
        try:
            m = int(read(p), 16)
        except (TypeError, ValueError):
            continue
        k = "%s (0x%02x/0x%03x)" % (CORES.get(m >> 4 & 0xFFF, "?") if m >> 24 == 0x41 else "?", m >> 24, m >> 4 & 0xFFF)
        n[k] = n.get(k, 0) + 1
    feat = re.search(r"^Features\s*:\s*(.*)$", read("/proc/cpuinfo") or "", re.M)
    have = set(feat.group(1).split()) if feat else set()
    say("cpu", (", ".join("%d x %s" % (v, k) for k, v in n.items()) or "%d cores" % (os.cpu_count() or 0)) + "; " +
        " ".join(f for f in ("asimddp", "i8mm", "bf16", "sve2", "atomics") if f in have))


def memory():
    m = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)", read("/proc/meminfo") or "", re.M)}
    say("memory", "%s in all, %s available now, swap %s free of %s; %d NUMA node(s)" % (
        gib(m.get("MemTotal", 0)), gib(m.get("MemAvailable", 0)), gib(m.get("SwapFree", 0)), gib(m.get("SwapTotal", 0)),
        len(find("/sys/devices/system/node/node[0-9]*"))))
    thp = re.search(r"\[(\w+)\]", read("/sys/kernel/mm/transparent_hugepage/enabled") or "")
    say("", "huge pages %s, overcommit %s, %s reserved in pages of %d kB" % (
        thp.group(1) if thp else "?", read("/proc/sys/vm/overcommit_memory") or "?", m.get("HugePages_Total", 0),
        m.get("Hugepagesize", 0)))
    for p in find("/sys/firmware/efi/efivars/NvidiaDispFrmStatus-*"):
        b = read(p, True)                   # 4 bytes of attributes, then the mode and the size in MiB
        if b and len(b) >= 9:
            say("", "the firmware keeps %d MiB for the display" % struct.unpack_from("<I", b, 5)[0])
    return m


def pci():
    """The GPU's PCI entry, or None."""
    for d in find("/sys/bus/pci/devices/*"):
        if read(d + "/vendor") != "0x10de" or not (read(d + "/class") or "").startswith("0x03"):
            continue
        ids = [(read(d + "/" + f) or "?").replace("0x", "") for f in
               ("vendor", "device", "subsystem_vendor", "subsystem_device")]
        bars = []
        for i, l in enumerate((read(d + "/resource") or "").splitlines()[:6]):
            a, b, _ = (int(x, 16) for x in l.split())
            if b > a:
                bars.append("BAR%d %s" % (i, "%d MiB" % ((b - a + 1) >> 20) if b - a >= 1 << 20 else "%d kB" % ((b - a + 1) >> 10)))
        drv = os.path.basename(os.path.realpath(ROOT + d + "/driver")) if exists(d + "/driver") else "none"
        say("gpu", "%s:%s, board %s:%s, %s; driver %s, %s" % (
            ids[0], ids[1], ids[2], ids[3], ", ".join(bars) or "no BAR", drv, read(d + "/power/runtime_status") or "?"))
        if ids[1] != "2e12":
            say("", "NOTE: a DGX Spark's GPU is 10de:2e12; this is another one")
        return d
    say("gpu", "no NVIDIA GPU among the PCI devices")
    return None


def driver():
    v = read("/proc/driver/nvidia/version") or ""
    ver = re.search(r"\b(\d{3}\.\d+(?:\.\d+)?)\b", v)
    say("driver", "%s%s" % (ver.group(1) if ver else "not loaded",
                            (", the open kernel module" if "Open Kernel Module" in v else ", NOT the open kernel module") if ver else ""))
    nodes = []
    for n in ["/dev/nvidiactl"] + find("/dev/nvidia[0-9]*") + ["/dev/nvidia-uvm"]:
        nodes.append("%s %s" % (n, may(n) if exists(n) else "is not there"))
    say("", "; ".join(nodes))
    for p in find("/sys/module/nvidia_uvm/parameters/*"):
        if re.search(r"ats|hmm|page|coherent|cache", os.path.basename(p)):
            note("uvm %s = %s" % (os.path.basename(p), read(p)))
    for p in find("/sys/module/nvidia/parameters/*"):
        note("nvidia %s = %s" % (os.path.basename(p), read(p)))
    return bool(ver)


# ------------------------------------------------ NVIDIA's kernel driver (RM) --
class RM:
    """A client of the kernel driver: it gets handles and asks. Closing the file gives them back."""

    def __init__(self):
        import fcntl
        self.io = fcntl.ioctl
        self.ctl = os.open(ROOT + "/dev/nvidiactl", os.O_RDWR | os.O_CLOEXEC)
        self.root = 0
        self.root = self.alloc(0, 0x41, b"")

    def alloc(self, parent, cls, params):       # NVOS21_PARAMETERS
        p = ctypes.create_string_buffer(params, max(len(params), 1))
        a = bytearray(struct.pack("<IIIIQII", self.root, parent, 0, cls, ctypes.addressof(p) if params else 0, len(params), 0))
        self.io(self.ctl, 0xC020462B, a, True)
        new, status = struct.unpack_from("<I", a, 8)[0], struct.unpack_from("<I", a, 28)[0]
        if status:
            raise OSError("the driver refused an object of class 0x%x: status 0x%x" % (cls, status))
        return new

    def ask(self, obj, cmd, params):            # NVOS54_PARAMETERS
        p = ctypes.create_string_buffer(bytes(params), len(params))
        a = bytearray(struct.pack("<IIIIQII", self.root, obj, cmd, 0, ctypes.addressof(p), len(params), 0))
        self.io(self.ctl, 0xC020462A, a, True)
        status = struct.unpack_from("<I", a, 28)[0]
        return status, p.raw


def ask_rm():
    """(in a process of its own) what the kernel driver says, as JSON on stdout"""
    out = {"step": "opening /dev/nvidiactl"}
    try:
        rm = RM()
        out["step"] = "listing the GPUs"
        cards = bytearray(72 * 64)              # nv_ioctl_card_info_t[64]
        rm.io(rm.ctl, 0xD20046C8, cards, True)
        got = [(struct.unpack_from("<I", cards, i + 16)[0], struct.unpack_from("<I", cards, i + 56)[0])
               for i in range(0, len(cards), 72) if cards[i]]
        out["gpus"] = len(got)
        gpu_id, minor = got[0]
        out["step"] = "opening /dev/nvidia%d" % minor
        fd = os.open(ROOT + "/dev/nvidia%d" % minor, os.O_RDWR | os.O_CLOEXEC)
        rm.io(fd, 0xC00446C9, bytearray(struct.pack("<I", rm.ctl)), True)
        out["step"] = "the GPU's number"
        st, b = rm.ask(rm.root, 0x205, struct.pack("<I28x", gpu_id))
        flags, inst = struct.unpack_from("<II", b, 4)
        out["id"] = [st, flags, struct.unpack_from("<i", b, 28)[0]]
        out["step"] = "opening the GPU"
        dev = rm.alloc(rm.root, 0x80, struct.pack("<II48x", inst, rm.root))
        sub = rm.alloc(dev, 0x2080, bytes(4))
        out["step"] = "its architecture"
        st, b = rm.ask(sub, 0x20801701, bytes(16))
        out["arch"] = [st] + list(struct.unpack_from("<III", b))
        out["step"] = "its classes"
        st, b = rm.ask(dev, 0x800292, bytes(4 + 4 * 200))
        n = min(struct.unpack_from("<I", b)[0], 200)
        out["classes"] = [st] + sorted(struct.unpack_from("<%dI" % n, b, 4))
        out["step"] = "its cores"
        out["gr"] = {}
        for i in (0x07, 0x09, 0x0C, 0x0D, 0x0E, 0x20):
            item = ctypes.create_string_buffer(struct.pack("<II", i, 0), 8)
            st, _ = rm.ask(sub, 0x20801201, struct.pack("<I4xQ16x", 1, ctypes.addressof(item)))
            out["gr"][i] = None if st else struct.unpack("<II", item.raw)[1]
        out["step"] = "its memory"
        out["fb"], out["bus"] = {}, {}
        for i in (0x05, 0x08, 0x09, 0x0B, 0x0D, 0x17, 0x18, 0x1B, 0x36, 0x3A, 0x3B):
            st, b = rm.ask(sub, 0x20801303, struct.pack("<III", 1, i, 0) + bytes(8 * 127))
            out["fb"][i] = None if st else struct.unpack_from("<I", b, 8)[0]
        for i in (0x02, 0x0B, 0x13, 0x33):
            st, b = rm.ask(sub, 0x20801823, struct.pack("<III", 1, i, 0) + bytes(8 * 51))
            out["bus"][i] = None if st else struct.unpack_from("<I", b, 8)[0]
        out["step"] = "confidential mode"
        try:
            cc = rm.alloc(rm.root, 0xCB33, struct.pack("<I", rm.root))
            st, b = rm.ask(cc, 0xCB330101, bytes(6))
            out["cc"] = [st] + list(b[:6])
        except OSError as e:
            out["cc_error"] = str(e)
        out["step"] = ""
    except (OSError, IndexError) as e:
        out["error"] = "it lists no GPU" if isinstance(e, IndexError) else e.strerror or str(e)
    print(json.dumps(out))


def ask_nvml():
    """(in a process of its own) what NVIDIA's management library says, as JSON on stdout"""
    out = {}
    try:
        ml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        print(json.dumps({"error": "libnvidia-ml.so.1 is not there"}))
        return
    ml.nvmlErrorString.restype = ctypes.c_char_p

    def call(name, *a):
        f = getattr(ml, name, None)
        if f is None:
            return "this library has no such call"
        r = f(*a)
        return "" if r == 0 else ml.nvmlErrorString(r).decode()

    out["init"] = call("nvmlInit_v2")
    if not out["init"]:
        h = ctypes.c_void_p()
        out["handle"] = call("nvmlDeviceGetHandleByIndex_v2", 0, ctypes.byref(h))
        a = (ctypes.c_uint * 2)(8 | 1 << 24, 0)
        out["addressing"] = [call("nvmlDeviceGetAddressingMode", h, a), a[1]]
        n = ctypes.c_uint(0)
        r = call("nvmlDeviceGetComputeRunningProcesses_v3", h, ctypes.byref(n), None)
        out["programs"] = [n.value, r]
        caps = (ctypes.c_uint * 2)()
        out["cc_caps"] = [call("nvmlSystemGetConfComputeCapabilities", caps), caps[0], caps[1]]
        # the certificate and the report hold this GPU's identity: only their sizes leave this process
        buf = ctypes.create_string_buffer(65536)
        out["cert"] = [call("nvmlDeviceGetConfComputeGpuCertificate", h, buf), struct.unpack_from("<I", buf)[0]]
        buf = ctypes.create_string_buffer(bytes(12) + bytes(range(32)), 65536)
        out["report"] = [call("nvmlDeviceGetConfComputeGpuAttestationReport", h, buf), struct.unpack_from("<I", buf, 4)[0]]
        call("nvmlShutdown")
    print(json.dumps(out))


def apart(part):
    """Runs --rm or --nvml in a process of its own: a driver that hangs does not hang this program."""
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "--part", part] + (["--root", ROOT] if ROOT else [])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, start_new_session=True)
    end = time.time() + LIMIT
    try:
        while p.poll() is None and time.time() < end:   # (the output is a few kB: less than a pipe holds)
            time.sleep(0.05)
    finally:
        if p.poll() is None:
            p.kill()                                    # not waited for: it may be stuck in the driver
    if p.returncode is None:
        return {"error": "no answer in %d seconds" % LIMIT}
    o, e = p.communicate()
    note("%s: %s" % (part, o.decode().strip()))
    try:
        return json.loads(o.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        note(e.decode("utf-8", "replace")[-600:])
        return {"error": "ended with status %d" % p.returncode}


def computing(ml):
    """How many programs compute on the GPU, from ask_nvml's answer -> (their number, "") or (None, why nobody can say): no answer isn't nobody"""
    n, said = ml.get("programs") or (0, ml.get("error") or ml.get("init") or "it gave no answer")
    return (n, "") if said in ("", "Insufficient Size") else (None, said)       # (that size: its ordinary answer when there are some)


def val(d, i):
    return (d or {}).get(str(i))


def gpu(rm, ml):
    """The driver's answers in words. -> what the engine can count on"""
    ok = {}
    if rm.get("error"):
        say("the driver", "stopped at: %s: %s" % (rm.get("step") or "the start", rm["error"]))
    a = rm.get("arch")
    if a and not a[0]:
        chip = CHIPS.get((a[1], a[2]), "?")
        ok["chip"] = chip == "GB20B"
        say("chip", "%s (architecture 0x%x, implementation 0x%x, revision 0x%x)" % (chip, a[1], a[2], a[3]))
    g = rm.get("gr")
    if g:
        tpc, per, sm = val(g, 9), val(g, 0x20), val(g, 0x0C)
        say("cores", "%s SMs (%s x %s), shader model %s, %s warps of %s threads" % (
            tpc * per if tpc and per else "?", tpc, per, "%d.%d (0x%x)" % (sm >> 8, sm & 0xFF, sm) if sm else "?",
            val(g, 0x0D), val(g, 0x0E)))
    c = rm.get("classes")
    if c and not c[0]:
        have = set(c[1:])
        ok["classes"] = all(k in have for k in CLASSES)
        say("classes", ", ".join("%04X %s (%s)" % (k, "yes" if k in have else "NO", what) for k, (_, what) in CLASSES.items()))
        note("every class: " + " ".join("%04x" % k for k in c[1:]))
    f, b = rm.get("fb"), rm.get("bus")
    if f:
        zero, coh, l2 = val(f, 0x36), val(f, 0x3A), val(f, 0x1B)
        ok["shared"], ok["coherent"] = zero == 1, coh == 1
        yes = {0: "no", 1: "yes"}
        say("gpu memory", "it shares the computer's: %s; fully coherent with the CPU: %s; L2 %s; link to memory: %s" % (
            yes.get(zero, "not said"), yes.get(coh, "not said"), "%.0f MiB" % (l2 / 1048576.0) if l2 else "?",
            {0: "PCIe", 1: "NVLink", 2: "C2C"}.get(val(b, 0x33), "not said")))
    if ml.get("error") or ml.get("init"):
        say("library", ml.get("error") or ml["init"])
    else:
        r, v = ml["addressing"]
        say("addressing", r or {0: "no shared page tables", 1: "HMM (the driver copies the CPU's page tables)",
                                2: "ATS (the GPU uses the CPU's page tables)"}.get(v, "mode %d" % v))
        n, why = computing(ml)
        say("in use", "%d program(s) compute on the GPU now" % n if not why else "not said: " + why)
    return ok


# ----------------------------------------------------- can it prove what it runs --
def trust(rm, ml):
    sb = None
    for p in find("/sys/firmware/efi/efivars/SecureBoot-*"):
        b = read(p, True)
        sb = b[4] if b and len(b) > 4 else None
    setup = None
    for p in find("/sys/firmware/efi/efivars/SetupMode-*"):
        b = read(p, True)
        setup = b[4] if b and len(b) > 4 else None
    lock = re.search(r"\[(\w+)\]", read("/sys/kernel/security/lockdown") or "")
    say("secure boot", "%s%s; kernel lockdown %s" % ({1: "on", 0: "off"}.get(sb, "not readable" if exists("/sys/firmware/efi") else "no UEFI here"),
                                                     ", in setup mode" if setup == 1 else "", lock.group(1) if lock else "not readable"))
    t = "/sys/class/tpm/tpm0"
    if not exists(t):
        say("tpm", "none (no /sys/class/tpm/tpm0); the firmware %s one" % (
            "describes" if exists("/sys/firmware/acpi/tables/TPM2") else "does not describe"))
    else:
        drv = os.path.basename(os.path.realpath(ROOT + t + "/device/driver")) if exists(t + "/device/driver") else "?"
        banks = [os.path.basename(p)[4:] for p in find(t + "/pcr-*")]
        used = [i for i in (0, 1, 4, 7, 8, 9, 10) if (read(t + "/pcr-sha256/%d" % i) or "0").strip("0")]
        say("tpm", "version %s, driver %s, banks %s; boot measured into PCRs %s; /dev/tpmrm0 %s" % (
            read(t + "/tpm_version_major") or "?", drv, " ".join(banks) or "?", " ".join(map(str, used)) or "none",
            may("/dev/tpmrm0") if exists("/dev/tpmrm0") else "is not there"))
        say("", "event log %s" % ("there" if exists("/sys/kernel/security/tpm0/binary_bios_measurements") else "not visible without root"))
    cc = rm.get("cc")
    mode = "not asked"
    if cc:
        mode = "status 0x%x" % cc[0] if cc[0] else "%s, %s" % ("the GPU has one" if cc[2] else "the GPU has none", "on" if cc[4] else "off")
    said = [("%d bytes" % ml[k][1] if not ml[k][0] else ml[k][0]) if k in ml else "not asked" for k in ("cert", "report")]
    say("gpu proof", "confidential mode: %s; certificate: %s; signed report: %s" % (rm.get("cc_error") or mode, *said))


def tools():
    say("tools", " ".join("%s:%s" % (t, "yes" if shutil.which(t) else "no") for t in
                          ("git", "make", "gcc", "as", "ld", "nasm", "docker", "nvidia-ctk")))
    groups = set()
    try:
        import grp
        groups = {grp.getgrgid(g).gr_name for g in os.getgroups()}
    except (ImportError, KeyError):
        pass
    d = shutil.disk_usage(os.path.expanduser("~"))
    say("", "in group docker: %s; container device file (CDI): %s; %d GB free on the disk" % (
        "yes" if "docker" in groups else "no",
        "yes" if exists("/etc/cdi/nvidia.yaml") or exists("/var/run/cdi/nvidia.yaml") else "no", d.free // 10 ** 9))


def main():
    global ROOT
    ap = argparse.ArgumentParser(description="Reads what a DGX Spark has that TIE's GPU engine needs to know.")
    ap.add_argument("--logs", default=os.path.expanduser("~/tie-spark/logs"), help="where the log goes")
    ap.add_argument("--root", default="", help=argparse.SUPPRESS)
    ap.add_argument("--part", help=argparse.SUPPRESS)
    a = ap.parse_args()
    ROOT = a.root
    if a.part:
        return ask_rm() if a.part == "rm" else ask_nvml()
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        print("look.py is for Linux on ARM64 (a DGX Spark); this is %s on %s." % (platform.system(), platform.machine()))
        return 2
    stoppable()
    t0 = time.time()
    say("TIE on a DGX Spark, job 1: look (reads only)")
    system()
    cpu()
    mem = memory()
    pci()
    loaded = driver()
    rm = apart("rm") if exists("/dev/nvidiactl") else {"error": "there is no /dev/nvidiactl"}
    ml = apart("nvml") if exists("/dev/nvidiactl") else {"error": "not asked"}
    ok = gpu(rm, ml)
    trust(rm, ml)
    tools()
    say("")
    word = lambda k: {True: "yes", False: "NO"}.get(ok.get(k), "not known")
    say("for TIE", "the chip we expect (GB20B): %s; every class we open: %s; memory shared: %s, coherent: %s" % (
        word("chip"), word("classes"), word("shared"), word("coherent")))
    free = mem.get("MemAvailable", 0)
    say("", "free memory: %s, %s for the next jobs (they need 8 GiB)" % (gib(free), "enough" if free >= 8 << 20 else "NOT enough"))
    done = loaded and not rm.get("error")
    say("", "%s, %.1f seconds" % ("complete" if done else "INCOMPLETE: the driver did not answer", time.time() - t0))
    try:
        os.makedirs(a.logs, exist_ok=True)
        path = os.path.join(a.logs, "j1-look-%s.txt" % time.strftime("%Y%m%d-%H%M%S"))
        with open(path, "w") as f:
            f.write("\n".join(LOG) + "\n")
        print("log: " + clean(path))
    except OSError as e:
        print("no log written: " + clean(e))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
