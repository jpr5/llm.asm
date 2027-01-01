#!/usr/bin/env python3
"""look_test.py -- look.py on a made-up DGX Spark, without one (make test-spark-look).

A tree with a Spark's /proc, /sys and /etc, private data planted in every file
that has some on a real machine; the driver's answers as NVIDIA's source gives
them for the GB10 (GB20B). Checked: the summary, that nothing private is in it
or in the log, that nothing under the tree changed, a driver that hangs, one
that refuses, and a machine without a GPU."""
import atexit
import contextlib
import hashlib
import io
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import uuid

import look

HOST, USER = "planted-host-7f3a", "planted.user"
PRIVATE = [HOST, "planted-host", USER, "0000000000001", "SN-448812", "02:00:5e:01:02:03", "192.0.2.21", "fe80::5eff:fe01:203",
           "8d1f0c2e-1111-2222-3333-444455556666", "buildd@"]
RM = {"step": "", "gpus": 1, "id": [0, 420, -1], "arch": [0, 0x1B0, 0xB, 0xA1], "classes": [0, 0xC56F, 0xC661, 0xCAB5, 0xCEC0],
      "gr": {"7": 4, "9": 24, "12": 0xA05, "13": 64, "14": 32, "32": 2},
      "fb": {"27": 24 << 20, "54": 1, "58": 1}, "bus": {"51": 2}, "cc": [0, 0, 0, 0, 0, 0, 0]}
ML = {"init": "", "handle": "", "addressing": ["", 2], "programs": [2, "Insufficient Size"], "cc_caps": ["", 0, 0],
      "cert": ["Not Supported", 0], "report": ["Not Supported", 0]}


def folder():
    d = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, d, True)
    return d


def tree(d, gpu=True):
    def put(path, s):
        os.makedirs(os.path.dirname(d + path), exist_ok=True)
        with open(d + path, "wb") as f:
            f.write(s if isinstance(s, bytes) else s.encode())
    put("/etc/os-release", 'PRETTY_NAME="Ubuntu 24.04.5 LTS"\nNAME="Ubuntu"\n')
    put("/etc/dgx-release", 'DGX_NAME="DGX Spark"\nDGX_PRETTY_NAME="NVIDIA DGX Spark"\nDGX_SWBUILD_VERSION="7.2.3"\n'
        'DGX_SERIAL_NUMBER="0000000000001"\nDGX_OTA_VERSION="7.6.0"\n')
    put("/proc/meminfo", "MemTotal: 127598636 kB\nMemAvailable: 11257360 kB\nSwapTotal: 16777212 kB\nSwapFree: 16000000 kB\nHugepagesize: 2048 kB\n")
    put("/proc/cpuinfo", "processor : 0\nFeatures : fp asimd atomics asimddp sve2 i8mm bf16\nSerial : SN-448812\n")
    for i in range(20):
        put("/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1" % i, "0x00000000410fd8%s1\n" % ("5" if i % 10 > 4 else "7"))
    put("/sys/devices/system/node/node0/cpulist", "0-19\n")
    put("/sys/kernel/mm/transparent_hugepage/enabled", "always [madvise] never\n")
    put("/proc/sys/vm/overcommit_memory", "0\n")
    put("/sys/firmware/efi/efivars/SecureBoot-8be4df61", b"\6\0\0\0\1")
    put("/sys/firmware/efi/efivars/NvidiaDispFrmStatus-1", bytes.fromhex("060000000000020000"))
    put("/sys/class/tpm/tpm0/tpm_version_major", "2\n")
    for i in range(24):
        put("/sys/class/tpm/tpm0/pcr-sha256/%d" % i, ("AB" if i < 10 else "00") * 32 + "\n")
    put("/dev/tpmrm0", "")
    if gpu:
        p = "/sys/bus/pci/devices/000f:01:00.0/"
        for f, v in (("vendor", "0x10de"), ("device", "0x2e12"), ("class", "0x030000"), ("subsystem_vendor", "0x10de"),
                     ("subsystem_device", "0x21ec"), ("power/runtime_status", "active"),
                     ("resource", "0x24000000 0x27ffffff 0x14220c\n0x0 0x0 0x0\n")):
            put(p + f, v + "\n")
        put("/proc/driver/nvidia/version", "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  610.57.04  Release Build  (buildd@%s)\n" % HOST)
        put("/sys/module/nvidia/parameters/NVreg_RegistryDwords", "peer=192.0.2.21 mac=02:00:5e:01:02:03 fe80::5eff:fe01:203 "
            "GPU-8d1f0c2e-1111-2222-3333-444455556666 by %s on %s /home/%s/x serial: SN-448812\n" % (USER, HOST, USER))
        for n in ("nvidiactl", "nvidia0", "nvidia-uvm"):
            put("/dev/" + n, "")


def state(d):
    h = hashlib.sha256()
    for r, ds, fs in sorted(os.walk(d)):
        for f in sorted(fs):
            h.update(os.path.join(r, f).encode() + open(os.path.join(r, f), "rb").read() + str(os.stat(os.path.join(r, f)).st_mtime_ns).encode())
    return h.hexdigest()


def run(d, answers=None):
    """look.py's main on the tree d; answers: what the driver parts say, or None: as they are"""
    look.LOG, out, logs = [], io.StringIO(), folder()
    keep, argv = look.apart, sys.argv
    sys.argv = ["look.py", "--root", d, "--logs", logs]
    if answers:
        def told(part):
            look.note("%s: %s" % (part, answers[part]))
            return answers[part]
        look.apart = told
    try:
        with contextlib.redirect_stdout(out):
            rc = look.main()
    finally:
        look.apart, sys.argv = keep, argv
    return rc, out.getvalue(), "".join(open(os.path.join(logs, f)).read() for f in os.listdir(logs))


def main():
    bad = []

    def check(name, good, more=""):
        print("%s  %s" % ("ok  " if good else "FAIL", name) + ("" if good else "\n" + more))
        bad.extend([] if good else [name])
    look.socket.gethostname = platform.node = lambda: HOST + ".local"
    platform.machine, platform.system = lambda: "aarch64", lambda: "Linux"
    os.environ["USER"] = os.environ["LOGNAME"] = USER
    d = folder()
    tree(d)
    before = state(d)
    rc, out, log = run(d, {"rm": RM, "nvml": ML})
    print(out)
    for want in ("NVIDIA DGX Spark 7.6.0", "10 x Cortex-A725", "10 x Cortex-X925", "10de:2e12, board 10de:21ec, BAR0 64 MiB",
                 "610.57.04, the open kernel module", "GB20B", "48 SMs (24 x 2), shader model 10.5 (0xa05)", "CEC0 yes", "CAB5 yes", "C661 yes",
                 "it shares the computer's: yes; fully coherent with the CPU: yes; L2 24 MiB; link to memory: C2C", "ATS", "keeps 512 MiB for the display",
                 "secure boot   on", "version 2", "PCRs 0 1 4 7 8 9;", "confidential mode: the GPU has none, off", "signed report: Not Supported",
                 "every class we open: yes; memory shared: yes, coherent: yes", "10.7 GiB, enough", "complete, "):
        check("says: " + want, want in out)
    check("status 0", rc == 0)
    for name, ml, n in (("nobody", {"programs": [0, ""]}, 0), ("two programs, in NVML's ordinary way", {"programs": [2, "Insufficient Size"]}, 2), ("the library is missing", {"error": "libnvidia-ml.so.1 is not there"}, None),
                        ("no answer in time", {"error": "no answer in 20 seconds"}, None), ("it doesn't start", {"init": "Driver Not Loaded"}, None), ("the call fails", {"programs": [0, "Unknown Error"]}, None),
                        ("an answer without it", {}, None)):
        got = look.computing(ml)
        check("who computes on the GPU: " + name, got[0] == n and bool(got[1]) == (n is None), str(got))
    for name, text in (("the summary", out), ("the log", log)):
        left = [p for p in PRIVATE if p.lower() in text.lower()]
        check("nothing private in " + name, not left, str(left))
    check("the log has more than the summary", "NVreg_RegistryDwords" in log and "[serial]" in log)
    check("nothing in the tree changed", state(d) == before)
    u = str(uuid.uuid4())
    check("a UUID goes", u not in look.clean("x %s y" % u))
    check("an IPv6 address goes, short or long", not re.search("fe80|2001|beef", look.clean("fe80::1 2001:db8:1:2:3:4:5:beef a 2001:db8::beef, ::beef")))
    check("versions and ids stay", look.clean("610.43.02 7.0.0-1027-nvidia 10de:2e12 0xa05") == "610.43.02 7.0.0-1027-nvidia 10de:2e12 0xa05")
    # the real parts against files that are no driver: refused, not a crash
    rc, out, _ = run(d)
    check("a driver that does not answer: said, status 1", rc == 1 and "stopped at" in out and "INCOMPLETE" in out, out)
    look.LIMIT, popen = 1, look.subprocess.Popen
    look.subprocess.Popen = lambda cmd, **k: popen([sys.executable, "-c", "import time; time.sleep(60)"], **k)
    t = time.time()
    rc, out, _ = run(d)
    look.subprocess.Popen = popen
    check("a driver that hangs: said within the limit", rc == 1 and "no answer in 1 seconds" in out and time.time() - t < 10, out)
    d = folder()
    tree(d, gpu=False)
    rc, out, _ = run(d)
    check("no GPU: said, status 1", rc == 1 and "no NVIDIA GPU" in out and "there is no /dev/nvidiactl" in out, out)
    print("look_test: " + ("%d FAILED" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
