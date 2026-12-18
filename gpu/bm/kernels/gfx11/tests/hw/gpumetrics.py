#!/usr/bin/env python3
"""gpumetrics.py -- amdgpu's gpu_metrics on the V710 VF, sampled and decoded:
a measurement instrument beside kfdrun.py (amdgpu is never in TIE's path).

  gpumetrics.py sample OUT SECS [CARD]   every 20 ms: "t <epoch> <gpu_metrics hex>"
  gpumetrics.py show OUT [--from T0] [--to T1]          one line a sample
  gpumetrics.py windows OUT WINDOWS                     a summary a window

WINDOWS holds lines "<label> <epoch start> <epoch end>" (kfdrun.py's [LOOP]
lines are read as they are: the case, then its epochs). A window's summary
is over its second half (the clocks settled): the samples, gfx activity,
the current gfxclk, socket power and VDDGFX medians (10th-90th percentile),
the hotspot temperature, and how many samples had each throttler bit.

gpu_metrics v1.3 (SMU 13.0.x, kgd_pp_interface.h): temperatures at 4..15,
gfx / umc / mm activity at 16..21, socket power (W) at 22, the average
clocks at 40.., the current gfxclk, socclk, uclk at 54, 56, 58, throttle
status at 68 (ASIC bits), VDDSOC, VDDGFX, VDDMEM (mV) at 104..109, and the
independent throttle status (SMU_THROTTLER_*_BIT) at 112.
"""
import struct
import sys
import time

IND = {0: "PPT0", 1: "PPT1", 2: "PPT2", 3: "PPT3", 4: "SPL", 5: "FPPT", 6: "SPPT", 7: "SPPT_APU",
       16: "TDC_GFX", 17: "TDC_SOC", 18: "TDC_MEM", 19: "TDC_VDD", 20: "TDC_CVIP", 21: "EDC_CPU", 22: "EDC_GFX",
       23: "APCC", 32: "T_GPU", 33: "T_CORE", 34: "T_MEM", 35: "T_EDGE", 36: "T_HOTSPOT", 37: "T_SOC",
       38: "T_VR_GFX", 39: "T_VR_SOC", 40: "T_VR_MEM0", 41: "T_VR_MEM1", 42: "T_LIQ0", 43: "T_LIQ1",
       44: "VRHOT0", 45: "VRHOT1", 46: "PROCHOT_CPU", 47: "PROCHOT_GFX", 56: "PPM", 57: "FIT"}


def dec(b):
    if len(b) < 120 or b[2] != 1 or b[3] != 3:
        return None
    t = struct.unpack_from("<6H", b, 4)
    act, umc, _, pw = struct.unpack_from("<4H", b, 16)
    g, soc, u = struct.unpack_from("<3H", b, 54)
    vsoc, vgfx, vmem = struct.unpack_from("<3H", b, 104)
    return dict(edge=t[0], hot=t[1], mem=t[2], act=act, umc=umc, pw=pw, g=g, soc=soc, u=u,
                thr=struct.unpack_from("<I", b, 68)[0], vgfx=vgfx, ind=struct.unpack_from("<Q", b, 112)[0])


def bits(v):
    return "+".join(IND.get(i, str(i)) for i in range(64) if v >> i & 1) or "-"


def load(path):
    rows = []
    for ln in open(path):
        p = ln.split()
        if len(p) == 3 and p[0] == "t":
            d = dec(bytes.fromhex(p[2]))
            if d:
                d["t"] = float(p[1])
                rows.append(d)
    return rows


def sample(out, secs, card):
    path = "/sys/class/drm/%s/device/gpu_metrics" % card
    end = time.time() + secs
    with open(out, "w") as f:
        while time.time() < end:
            try:
                with open(path, "rb") as g:
                    b = g.read()
                f.write("t %.4f %s\n" % (time.time(), b.hex()))
            except OSError as e:
                f.write("# %s\n" % e)
            time.sleep(0.02)


def summary(rows):
    if not rows:
        return "no samples"

    def q(k, f):
        v = sorted(r[k] for r in rows)
        return v[min(len(v) - 1, int(f * len(v)))]
    c = {}
    for r in rows:
        for i in range(64):
            if r["ind"] >> i & 1:
                c[IND.get(i, str(i))] = c.get(IND.get(i, str(i)), 0) + 1
    thr = " ".join("%s %d" % kv for kv in sorted(c.items(), key=lambda x: -x[1])) or "none"
    return ("n %d act %d%% umc %d%% gfxclk %d (%d-%d) MHz power %d (%d-%d) W vddgfx %d (%d-%d) mV uclk %d hot %d C "
            "throttle: %s" % (len(rows), q("act", .5), q("umc", .5), q("g", .5), q("g", .1), q("g", .9), q("pw", .5),
                              q("pw", .1), q("pw", .9), q("vgfx", .5), q("vgfx", .1), q("vgfx", .9), q("u", .5),
                              q("hot", .5), thr))


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    if a[0] == "sample":
        sample(a[1], float(a[2]), a[3] if len(a) > 3 else "card0")
    elif a[0] == "show":
        t0 = float(a[a.index("--from") + 1]) if "--from" in a else 0
        t1 = float(a[a.index("--to") + 1]) if "--to" in a else 1e30
        rows = [r for r in load(a[1]) if t0 <= r["t"] <= t1]
        for r in rows:
            print("%.3f act %3d umc %3d gfx %4d W %3d mV %4d uclk %4d hot %3d thr %x %s" % (
                r["t"], r["act"], r["umc"], r["g"], r["pw"], r["vgfx"], r["u"], r["hot"], r["thr"], bits(r["ind"])))
    elif a[0] == "windows":
        rows = load(a[1])
        for ln in open(a[2]):
            p = ln.split()
            if p and p[0] == "[LOOP]":
                lab, t0, t1 = p[1], float(p[-2]), float(p[-1])
            elif len(p) == 3:
                try:
                    lab, t0, t1 = p[0], float(p[1]), float(p[2])
                except ValueError:
                    continue
            else:
                continue
            m = (t0 + t1) / 2
            print("%-28s %s" % (lab, summary([r for r in rows if m <= r["t"] <= t1])))


main()
