#!/usr/bin/env python3
"""test_pick_vfio.py -- which GPU the engine takes that drives one through VFIO (gpu/vfio/plat.asm: AMD's container), without a GPU: a folder in
place of / with two GPUs of AMD's and one of another maker's bound to vfio-pci.  VFIO opens a group for one program at a time, so a group that
doesn't open is another engine's: the next GPU is taken then.  The program ends behind the choice: there is no /dev/vfio/vfio here.
Needs nasm and GNU ld; x86-64 Linux."""
import os
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPUS = {"0000:00:1d.0": ("0x10de", "7"), "0000:00:1e.0": ("0x1002", "8"), "0000:00:1f.0": ("0x1002", "9")}
bad = 0


def build(d, root, name, *more):
    subprocess.run(["nasm", "-f", "elf64", "-DVFIO_ROOT='%s'" % root, *more, *("-I%s/%s/" % (TOP, p) for p in ("gpu/vfio", "gpu/bm", "x86/baremetal/platform", "shared")),
                    TOP + "/scripts/gpu/trace/pick_vfio.asm", "-o", d + "/t.o"], check=True)
    subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-e", "pick_start", "--unresolved-symbols=ignore-all", "-o", d + "/" + name, d + "/t.o"], check=True, stderr=subprocess.DEVNULL)
    return d + "/" + name


def says(prog, **env):
    r = subprocess.run([prog], env=env, capture_output=True, timeout=20)
    return (r.stdout + r.stderr).decode(errors="replace")


def check(what, ok, got):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + got), flush=True)


with tempfile.TemporaryDirectory() as d:
    root = d + "/root"
    group = {b: "%s/dev/vfio/%s" % (root, n) for b, (_, n) in GPUS.items()}
    os.makedirs(root + "/dev/vfio")
    for b, (vendor, n) in GPUS.items():
        os.makedirs("%s/sys/bus/pci/drivers/vfio-pci/%s" % (root, b))
        open("%s/sys/bus/pci/drivers/vfio-pci/%s/vendor" % (root, b), "w").write(vendor + "\n")
        os.makedirs("%s/sys/bus/pci/devices/%s" % (root, b))
        os.symlink("../../../../kernel/iommu_groups/" + n, "%s/sys/bus/pci/devices/%s/iommu_group" % (root, b))
        open(group[b], "w").close()
    prog, amd = build(d, root, "pick"), [b for b in GPUS if GPUS[b][0] == "0x1002"]
    t = says(prog)
    first = next((b for b in amd if "no VFIO container for " + b in t), None)
    check("one of AMD's two GPUs is taken", first is not None, t)
    if first:
        other = amd[1 - amd.index(first)]
        os.unlink(group[first])                     # (another program's: opening it fails, for root too, whom no file's mode stops)
        os.mkdir(group[first])
        t = says(prog)
        check("its group is another program's: the other GPU", "no VFIO container for " + other in t, t)
        t = says(prog, TIE_GPU=first)
        check("TIE_GPU names that one: no other is taken", "cannot open the VFIO group of " + first in t and other not in t, t)
        os.unlink(group[other])
        t = says(prog)
        check("neither opens: said, and nothing taken", "each GPU that is bound to vfio-pci is another program's" in t and "no VFIO container" not in t, t)
print("test_pick_vfio: %s" % ("%d FAILED" % bad if bad else "ok"))
sys.exit(1 if bad else 0)
