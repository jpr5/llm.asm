#!/usr/bin/env python3
"""fuzz_steer.py --tie build/tie --bin ENGINE [--guard build/guard_run] [--seconds N] [--seed N] [--jobs N] [--keep DIR]
fuzz_steer.py ... --replay CASE.gguf ...

A steering file is somebody else's. Good files (every version, place and mode) are changed at one to four places: keys (values, types,
missing, twice, unknown), tensors (names, shapes, types, places, numbers), the counts, bytes, the end. Most get the hash that fits
them, so that the checks after it are reached. Then:

  tie steer   takes the file or refuses it with one line and status 2. It never panics, takes more than SECONDS or MEMORY, or prints a
              character out of the file that a terminal would act on. A file that it takes has to be good by a second set of rules, which
              is written here from docs/STEERING.md and shares nothing with the reader.
  the engine  runs with the plan of a file that was taken, or says that the output isn't finite. The plan itself changed at random, cut
              off or without an end, from a file or a pipe: it runs, or refuses with one line and status 78.

With --guard (scripts/guard_run.c) a read or write behind a memory block is a signal. --keep DIR gets the file, or the plan, of each
failure; --replay asks both programs about kept ones. Linux, numpy; the models are small ones of tests/exact/models_test.py."""
import argparse
import concurrent.futures as cf
import hashlib
import math
import os
import pathlib
import random
import re
import resource
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../tests/steer"), os.path.join(HERE, "../tests/exact"), HERE]
import models_test as mt  # noqa: E402
import second  # noqa: E402
import steer_test as st  # noqa: E402

SECONDS, MEMORY = 20, 400 << 20  # of tie, for a file of at most 64 MiB
MODELS = {"qwen3-f16": "qwen3", "nemotron": "nemotron_h", "gemma4": "gemma4"}
FMT = {4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
NAN, INF = float("nan"), float("inf")
NUMBERS = (0, 1, 2, 3, 4, 5, 31, 32, 33, 254, 255, 256, 4095, 4096, 1 << 16, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 61, (1 << 64) - 1)
FLOATS = (0.0, -0.0, 1.0, -1.0, 0.5, 4.0, 99.9, 100.0, 100.1, -100.0, 1e6, 1.1e6, 1e30, 3.4e38, 1e-40, NAN, -NAN, INF, -INF)
TEXTS = ("", " ", "0", "-1", "1e999", "NaN", "inf", "0x10", "1_0", "true", "\x1b[2J", "a\nb", "\u202e", "x" * 65536, "x" * 65537, ",", ":", "1:", ":1", "9" * 400, "project ", "ADD")
LISTS = ("1:1", "1:1,1:1", "1:nan", "1:inf", "1:-1", "1:1e7", "1:0", "300:1", "-1:1", "1.0:1", "1.1:1", "1.0:1,1.1:1", "1.99:1", "01:1", "1:1,", "1:1,2:2", "2:1,1:1", "1 : 1", "1:1:1", "1:0x1p3")
CHOICES = {"glp.mode": ("project", "add", "multiply"), "glp.hook_point": tuple(st.PLACES.values()) + ("hc_fold_pre_engram", "somewhere"), "glp.clamp": ("none", "relu", "gelu"),
           "glp.stream_convention": ("single", "mean", "per_stream", "concat", "sum"), "controlvector.model_hint": ("qwen3", "Qwen3", "llama", "gemma4"),
           "general.architecture": ("controlvector", "llama")}
LISTED = ("glp.layer_scales", "glp.layer_biases", "glp.layer_taus", "glp.orientation_margin", "glp.dir_scales", "glp.layer_ids_zero_based")
COUNTED = ("glp.spec_version", "glp.rank", "controlvector.layer_count", "general.alignment")
MEASURED = ("glp.alpha_default", "glp.clamp_tau")
OTHERS = ("glp.probe_sha256", "glp.content_sha256", "glp.orthonormal", "glp.derived_at", "glp.base_model", "glp.apply_scope", "general.tags", "\x1b[31mkey")


def text(s):
    b = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<Q", len(b)) + b


class File:
    """keys [name, type, value] and tensors [name, dims, type, offset or None, bytes]"""

    def __init__(self, s):
        self.kv = [[k, 7 if isinstance(v, bool) else 4 if isinstance(v, int) else 6 if isinstance(v, float) else 8, v] for k, v in s.meta.items()]
        self.tn = [[n, [t.size], 0, None, t.tobytes()] for n, t in s.tensors.items()]
        self.nk = self.nt = None
        self.hash, self.after = True, []

    def bytes(self):
        if self.hash:
            data = sorted(self.tn, key=lambda t: (not t[0].startswith("direction"), [int(x) if x.isdigit() and len(x) < 9 else 0 for x in t[0].split(".")[1:]] + [0]))
            for k in self.kv:
                if k[0] == "glp.content_sha256" and k[1] == 8:
                    k[2] = hashlib.sha256(b"".join(t[4] for t in data)).hexdigest()
        out = struct.pack("<4sIQQ", b"GGUF", 3, len(self.tn) if self.nt is None else self.nt, len(self.kv) if self.nk is None else self.nk)
        for k, t, v in self.kv:
            out += text(k) + struct.pack("<I", t)
            if t == 8:
                out += text(v if isinstance(v, (str, bytes)) else str(v))
            elif t == 9:
                out += v if isinstance(v, bytes) else b""
            elif t in FMT:
                try:
                    out += struct.pack(FMT[t], v if t in (6, 12) else int(v))
                except (struct.error, ValueError, OverflowError, TypeError):
                    out += b"\xff" * struct.calcsize(FMT[t])
        at, infos, data = 0, b"", b""
        for n, dims, t, off, b in self.tn:
            at = (at + 31) // 32 * 32
            data += b"\0" * (at - len(data)) + b
            infos += text(n) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d & (1 << 64) - 1) for d in dims) + struct.pack("<IQ", t, (at if off is None else off) & (1 << 64) - 1)
            at += len(b)
        out += infos
        out += b"\0" * (-len(out) % 32) + data
        for op, a, b in self.after:
            if op == "cut":
                out = out[:a % (len(out) + 1)]
            elif op == "more":
                out += b
            elif out:
                a %= len(out)
                out = out[:a] + bytes([b]) + out[a + 1:]
        return out


def mutate(f, rnd, layers):
    """layers: the model's"""
    keys = {k[0]: k for k in f.kv}
    asked = set()
    for _ in range(rnd.choice((0, 1, 1, 1, 2, 3, 4))):
        r = rnd.random()
        if r < 0.45:  # a key that has a meaning gets another value, or comes in
            key = rnd.choice(tuple(CHOICES) + LISTED * 2 + COUNTED * 2 + MEASURED * 3)
            if key in CHOICES:
                new = (8, rnd.choice(CHOICES[key] * 3 + TEXTS))
            elif key in LISTED:
                there = sorted({t[0].split(".", 1)[1] for t in f.tn if t[0].startswith("direction.")})
                few = ",".join("%s:%s" % (n if n.count(".") or rnd.random() < 0.7 else n + ".0", rnd.choice(("1", "0.5", "1", "2", "0", "-1", "-0.25", "1e6", "1e7", "nan", "200"))) for n in there if rnd.random() < 0.9)
                new = (8, few if rnd.random() < 0.6 else rnd.choice(LISTS * 2 + TEXTS + (",".join("%d:1" % i for i in range(rnd.choice((3, 300, 5000)))),)))
            elif key in COUNTED:
                new = rnd.choice(((4, rnd.choice(NUMBERS)), (4, rnd.choice((1, 2, 3, 4, 5, 8, 64))), (10, rnd.choice(NUMBERS)), (11, -1), (6, 1.5), (8, rnd.choice(TEXTS))))
            else:
                new = rnd.choice(((6, rnd.choice(FLOATS)), (6, rnd.uniform(-120, 120)), (12, rnd.choice(FLOATS)), (12, 1e300), (8, rnd.choice(TEXTS))))
            asked.add(key)
            if key in keys:
                keys[key][1:] = new
            else:
                f.kv.append([key, *new])
                keys[key] = f.kv[-1]
                version = keys.get("glp.spec_version")
                if version and rnd.random() < 0.7:
                    version[1:] = 4, 4
        elif r < 0.55:
            key = rnd.choice(OTHERS)
            f.kv.insert(rnd.randrange(len(f.kv) + 1), [key, *rnd.choice(((8, rnd.choice(TEXTS)), (7, rnd.choice((0, 1, 2))), (9, struct.pack("<IQ", rnd.choice((0, 8, 9, 10, 77)), rnd.choice(NUMBERS))), (8, b"\xff\xfe")))])
        elif r < 0.62 and f.kv:
            i = rnd.randrange(len(f.kv))
            if rnd.random() < 0.5:
                f.kv.pop(i)
            else:
                f.kv.append(list(f.kv[i]))
        elif r < 0.82 and f.tn:
            t = rnd.choice(f.tn)
            kind = rnd.choice(("name", "layer", "layer", "dims", "type", "offset", "pop", "twice", "numbers", "numbers", "numbers", "size", "probe", "infinite", "infinite"))
            if kind == "name":
                t[0] = rnd.choice(("direction.%d" % rnd.choice((0, 1, 2, 7, 254, 255, 1 << 40, -1)), "direction.1.%d" % rnd.choice((0, 1, 31, 32, 1 << 70)), "direction.01", "direction.", "probe.1", "Direction.1", "blk.0.x\x1b[2J", "d" * 70000, b"\xff"))
                t[0] = t[0].decode("latin1") if isinstance(t[0], bytes) else t[0]
            elif kind == "layer":  # a whole layer moves
                old, new = t[0].split(".")[1:2], rnd.choice((0, 1, layers - 1, layers, layers, layers + 1, 254, 255))
                for x in f.tn:
                    p = x[0].split(".")
                    if p[1:2] == old:
                        x[0] = ".".join([p[0], str(new), *p[2:]])
            elif kind == "dims":
                t[1] = rnd.choice(([], [0], [31], [32], [rnd.choice(NUMBERS)], [32768], [1 << 62], [t[1][0] if t[1] else 1, 1], [1] * 9))
            elif kind == "type":
                t[2] = rnd.choice((1, 2, 8, 24, 28, 0xffffffff))
            elif kind == "offset":
                t[3] = rnd.choice((0, 1, 4, 32, 64, 1 << 20, 1 << 62, (1 << 64) - 32, (1 << 64) - 1))
            elif kind == "pop":
                f.tn.remove(t)
            elif kind == "twice":
                f.tn.append(list(t))
            elif kind == "probe":
                f.tn.append([t[0].replace("direction", "probe"), list(t[1]), 0, None, t[4]])
            elif kind == "infinite":  # one value that isn't finite
                v = np.frombuffer(t[4], "<u4").copy()
                if len(v):
                    v[rnd.randrange(len(v))] = rnd.choice((0x7fc00000, 0xffc00000, 0x7f800001, 0x7f800000, 0xff800000))
                t[4] = v.tobytes()
            elif kind == "size":  # a tensor of another width, whole
                n = rnd.choice((32, 64, 96, 4096))
                t[1], t[4] = [n], np.resize(np.frombuffer(t[4], "<f4"), n).tobytes()
            else:
                v = np.frombuffer(t[4], "<f4").copy()
                q = rnd.random()
                if not len(v):
                    pass
                elif q < 0.4:
                    v[rnd.randrange(len(v))] = rnd.choice(FLOATS)
                elif q < 0.7:
                    with np.errstate(all="ignore"):
                        v *= np.float32(rnd.choice((0, -1, 1.0004, 1.01, 0.5, 2, 1e6, 1e30, 1e-30)))
                else:
                    v[:] = np.resize(np.frombuffer(rnd.choice([x[4] for x in f.tn if x[4]]), "<f4"), len(v))
                t[4] = v.tobytes()
        elif r < 0.86:
            setattr(f, rnd.choice(("nk", "nt")), rnd.choice(NUMBERS))
        elif r < 0.92:
            f.hash = False
        else:
            f.after.append(rnd.choice((("cut", rnd.randrange(1 << 20), 0), ("more", 0, rnd.choice((b"\0", b"\0" * 32, b"x" * 9))), ("flip", rnd.choice((rnd.randrange(24), rnd.randrange(1200), rnd.randrange(1 << 20))), rnd.randrange(256)))))
    if rnd.random() < 0.85:
        fit(f, asked)


def fit(f, asked):
    """the two keys that repeat which layers there are, unless they are what was changed"""
    there = sorted({int(t[0].split(".")[1]) for t in f.tn if re.fullmatch(r"direction\.\d{1,9}(\.\d{1,9})?", t[0])})
    for k in f.kv:
        if k[0] not in asked and k[0] == "glp.layer_ids_zero_based":
            k[1:] = 8, ",".join(map(str, there))
        elif k[0] not in asked and k[0] == "controlvector.layer_count":
            k[1:] = 4, len(there)


def wrong(path, model):
    """what docs/STEERING.md refuses and this file has, or None: rules of their own, for files that were taken"""
    b = open(path, "rb").read()
    m, t = second.read(path)
    v = float(m.get("glp.spec_version", 1))
    rows, reads = {}, {}
    for n, x in t.items():
        k = re.fullmatch(r"(direction|probe)\.(0|[1-9]\d*)(?:\.([1-9]\d*))?", n)
        if not k or len(x) != model["width"] or not np.isfinite(x).all():
            return "tensor " + n
        (rows if k[1] == "direction" else reads)[int(k[2]), int(k[3] or 0)] = x
    rank, layers = int(float(m.get("glp.rank", 1))), sorted({l for l, _ in rows})
    num = lambda k, d: float(m.get(k, d))
    project, relu = m.get("glp.mode") == "project", m.get("glp.clamp") == "relu"
    listed = {k: second.pairs(m.get(k)) for k in ("glp.layer_scales", "glp.layer_biases", "glp.layer_taus", "glp.orientation_margin")}
    alpha = float(np.float32(num("glp.alpha_default", 1)))
    scales = [float(x) for x in m["glp.dir_scales"].split(",")] if "glp.dir_scales" in m else [1.0] * rank
    newer = [k for k in m if k in ("glp.clamp", "glp.stream_convention", "glp.orientation_margin", "glp.layer_biases", "glp.probe_sha256", "glp.clamp_tau", "glp.layer_taus")] + list(reads)
    checks = {
        "version": v in (1, 2, 3, 4) and (v == 4 or not newer) and (v >= 2 or rank == 1 and not {"glp.dir_scales", "glp.layer_scales"} & m.keys()),
        "mode": m.get("glp.mode") in ("project", "add"), "place": m.get("glp.hook_point", st.PLACES["out"] if not project else None) in st.PLACES.values(),
        "keys twice": len(re.findall(rb"glp\.mode", b)) >= 1, "layers": layers and layers[-1] < model["layers"] and layers[0] >= 0,
        "rank": 1 <= rank <= 32 and rows.keys() == {(l, j) for l in layers for j in range(rank)}, "probes": not reads or project and reads.keys() == rows.keys(),
        "layer 0": 0 not in layers or m.get("glp.hook_point", st.PLACES["out"]) == st.PLACES["out"],
        "clamp": m.get("glp.clamp", "none") in ("none", "relu") and (not relu or project), "biases": "glp.layer_biases" not in m or project,
        "thresholds": relu or not {"glp.clamp_tau", "glp.layer_taus"} & m.keys(), "one kind of threshold": not {"glp.clamp_tau", "glp.layer_taus"} <= m.keys(),
        "thresholds from 0": all(0 <= x <= 1e6 for x in [num("glp.clamp_tau", 0), *listed["glp.layer_taus"].values()]),
        "margins": all(x > 0 for x in listed["glp.orientation_margin"].values()), "biases finite": all(abs(x) <= 1e6 for x in listed["glp.layer_biases"].values()),
        "layers that are there": all(int(k.split(".")[0]) in layers for x in listed.values() for k in x),
        "scales": len(scales) == rank and all(math.isfinite(alpha * d * s) and abs(alpha * d * s) <= 100.001 for d in scales for s in [1.0, *listed["glp.layer_scales"].values()] if s in listed["glp.layer_scales"].values() or len(listed["glp.layer_scales"]) < len(layers)),
        "alpha": abs(alpha) <= 100, "hint": m.get("controlvector.model_hint", "").lower().replace("_", "").replace("-", "") in ("", model["arch"].replace("_", "")),
        "convention": m.get("glp.stream_convention", "single") in ("single", "mean", "per_stream", "concat"),
        "hash": m.get("glp.content_sha256", "").lower() in ("", hashlib.sha256(b"".join(d[k].astype("<f4").tobytes() for d in (rows, reads) for k in sorted(d))).hexdigest()),
        "keys": all(k in KEYS or k.startswith("general.") for k in m)}
    for what, ok in checks.items():
        if not ok:
            return what
    for l in layers:
        w = np.stack([rows[l, j] for j in range(rank)])
        r = np.stack([reads[l, j] for j in range(rank)]) if reads else w
        if project and (np.abs(w @ w.T - np.eye(rank)).max() > 1.01e-3 or np.abs(r @ w.T - np.eye(rank)).max() > 1.01e-3):
            return "directions of layer %d" % l
        if max(np.linalg.norm(w, axis=1).max(), np.linalg.norm(r, axis=1).max()) > 1.001e6 or np.linalg.norm(w, axis=1).min() == 0:
            return "lengths of layer %d" % l
    return None


KEYS = set(CHOICES) | set(LISTED) | set(COUNTED) | set(MEASURED) | {
    "glp.probe_sha256", "glp.content_sha256", "glp.orthonormal", "glp.derived_at", "glp.base_model"}


def run(cmd, plan=None, seconds=SECONDS):
    """-> status, stdout, stderr, the most memory; plan: bytes through a pipe as descriptor 3, or a number of zeros"""
    fds = os.pipe() if plan is not None else None
    with tempfile.TemporaryFile() as o, tempfile.TemporaryFile() as e:
        def child():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if fds:
                os.close(fds[1])
                os.dup2(fds[0], 3)
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=e, preexec_fn=child, close_fds=not fds, env={"PATH": "/usr/bin:/bin"})
        late = threading.Timer(seconds, p.kill)
        late.start()
        if fds:
            os.close(fds[0])
            try:
                with os.fdopen(fds[1], "wb") as w:
                    if isinstance(plan, bytes):
                        w.write(plan)
                    else:
                        for _ in range(plan >> 20):
                            w.write(b"\0" * (1 << 20))
            except BrokenPipeError:
                pass
        _, status, use = os.wait4(p.pid, 0)
        hung = not late.is_alive() and os.WIFSIGNALED(status)
        late.cancel()
        p.returncode = os.waitstatus_to_exitcode(status)
        o.seek(0)
        e.seek(0)
        return "hang" if hung else p.returncode, o.read(), e.read(), use.ru_maxrss << 10


def plain(b):
    """no character that a terminal would act on"""
    return b.isascii() and all(c >= 32 or c in (9, 10) for c in b) or not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", b.decode("utf-8", "replace"))


def asks_tie(a, path, model, plan):
    """-> what is wrong, was it taken"""
    rc, out, err, mem = run([a.tie, "steer", path, "--model", model["path"], "--plan", plan])
    lines = err.decode("utf-8", "replace").strip().split("\n")
    if rc == "hang" or mem > MEMORY:
        return "tie: %s, %d MiB" % (rc, mem >> 20), False
    if rc not in (0, 2) or b"goroutine" in err or b"panic" in err:
        return "tie: status %s: %s" % (rc, lines[0][:200]), False
    if not plain(out) or not plain(err):
        return "tie: a control character: %r" % (out + err)[:300], False
    if rc and (len(lines) != 1 or not lines[0] or len(lines[0]) > 1000):
        return "tie: %d lines: %s" % (len(lines), lines[0][:200]), False
    if rc == 0:
        why = wrong(path, model)
        if why:
            return "tie takes a bad file: " + why, True
    return None, rc == 0


def asks_engine(a, model, plan, good, pipe):
    """plan: a path, or bytes or a length for a pipe"""
    cmd = ([a.guard, "-s", "0"] if a.guard else []) + [a.bin, "-m", model["path"], "--tokens", "40,41,42,7,9", "-n", "2", "-c", "64", "-t", "2", "--exact", "--steer", "/proc/self/fd/3" if pipe else plan]
    rc, out, err, mem = run(cmd, plan if pipe else None, 60)
    last = err.decode("utf-8", "replace").strip().split("\n")[-1]
    if rc == "hang" or mem > MEMORY + model["size"]:
        return "the engine: %s, %d MiB" % (rc, mem >> 20)
    if b"guard_run: signal" in err or rc < 0 or rc > 128:
        return "the engine dies: %s %s" % (rc, last[:200])
    if rc == 0 or "not finite" in last or not good and rc == 78 and last.startswith("error: --steer: "):
        return None
    return "the engine: status %s: %s" % (rc, last[:200])


def break_plan(b, rnd):
    if rnd.random() < 0.1:
        return rnd.choice((0, 1 << 20, 256 << 20))
    b = bytearray(b)
    for _ in range(rnd.choice((1, 1, 2, 3))):
        q = rnd.random()
        rows = struct.unpack_from("<I", b, 16)[0] if len(b) >= 64 else 0
        if q < 0.45 and rows and len(b) >= 64 + 32 * min(rows, 9999):
            struct.pack_into("<I", b, 64 + 32 * rnd.randrange(min(rows, 9999)) + rnd.choice((0, 4, 8, 12, 16, 20, 24, 28)), rnd.choice((0, 1, 2, 3, 32, 33, 255, 256, 0x7fc00000, 0x7f800000, 0xff800000, 0x42c80000, 0xffffffff)))
        elif q < 0.65 and len(b) >= 64:
            struct.pack_into("<I", b, rnd.randrange(16) * 4, rnd.choice((0, 1, 2, 4, 5, 32, 64, 256, 512, 768, 4095, 4096, 0x8000000, 0xffffffff)))
        elif q < 0.8:
            del b[rnd.randrange(len(b) + 1):]
        elif q < 0.9:
            b += bytes(rnd.choice((1, 4, 64, 4096)))
        elif b:
            b[rnd.randrange(len(b))] = rnd.randrange(256)
    return bytes(b)


def shapes(rnd, model):
    place = rnd.choice(("out", "ffn", "att"))
    layers = sorted(rnd.sample(model["places"][place], rnd.randrange(1, len(model["places"][place]) + 1)))
    if rnd.random() < 0.2:
        return dict(layers=layers, place=place, add=True)
    relu = rnd.random() < 0.5
    rank = rnd.choice((1, 1, 2, 3))
    return dict(layers=layers, place=place, rank=rank, relu=relu, probes=rnd.random() < 0.4, biases=rnd.random() < 0.4, scales=rank > 1 and rnd.random() < 0.5,
                taus=relu and rnd.choice((False, True, "layers")), alpha=rnd.choice((1.0, 0.5, -2.0, 4.0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tie", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--guard")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--keep")
    ap.add_argument("--replay", nargs="+", default=[])
    a = ap.parse_args()
    if a.keep:
        os.makedirs(a.keep, exist_ok=True)
    kinds, count, lock = {}, {"files": 0, "taken": 0, "plans": 0}, threading.Lock()
    with tempfile.TemporaryDirectory(prefix="fuzz-steer-") as t:
        models = []
        for name, arch in MODELS.items():
            path = os.path.join(t, name + ".gguf")
            pathlib.Path(path).write_bytes(mt.CASES[name]["build"]())
            g = mt.ref.ga.GGUF(path)
            n, ffn = g.kv[arch + ".block_count"], {int(x.split(".")[1]) for x in g.tensors if re.match(r"blk\.\d+\.ffn_(down|gate_inp)", x)}
            blocks = lambda p: [l for l in range(n) if (l or p == "out") and (arch != "nemotron_h" or p == "out" or (p == "ffn") == (l in ffn))]
            models.append(dict(path=path, arch=arch, width=g.kv[arch + ".embedding_length"], layers=n, size=os.path.getsize(path), places={p: blocks(p) for p in ("out", "ffn", "att")}))
        for i, f in enumerate(a.replay):
            for m in models:
                plan = open(f, "rb").read()
                why = asks_engine(a, m, plan, False, True) if plan[:8] == b"TIESTEER" else asks_tie(a, f, m, os.path.join(t, "p"))[0]
                kinds.update({why: 1} if why else {})
                print("%s %s, %s: %s" % ("FAIL" if why else "ok  ", f, m["arch"], why or "as it should be"))
        if a.replay:
            return len(kinds) != 0
        end = time.time() + a.seconds

        def fail(why, kind, data, w):
            with lock:
                key = re.sub(r"\d+|0x[0-9a-f]+|'.*", "N", why)[:90]
                kinds[key] = kinds.get(key, 0) + 1
                if kinds[key] <= 3:
                    print("FAIL %s" % why, flush=True)
                    if a.keep:
                        pathlib.Path(os.path.join(a.keep, "%d-%d-%d.%s" % (a.seed, w, count["files"], kind))).write_bytes(data)

        def worker(w):
            rnd = random.Random(a.seed * 1000 + w)
            path, plan = os.path.join(t, "s%d.gguf" % w), os.path.join(t, "plan%d" % w)
            while time.time() < end:
                model = rnd.choice(models)
                s = shapes(rnd, model)
                s = st.Steer("s", s.pop("layers"), model["width"], **s)
                s.meta["controlvector.model_hint"] = model["arch"]
                f = File(s)
                mutate(f, rnd, model["layers"])
                data = f.bytes()
                pathlib.Path(path).write_bytes(data)
                why, taken = asks_tie(a, path, model, plan)
                if why:
                    fail(why, "gguf", data, w)
                elif taken:
                    b = open(plan, "rb").read()
                    # (a changed file can ask a block of Nemotron-H for the other kind's output: the engine refuses that)
                    good = model["arch"] != "nemotron_h"
                    why = asks_engine(a, model, plan, good, False)
                    if why:
                        fail(why, "plan", b, w)
                    b = break_plan(b, rnd)
                    why = asks_engine(a, model, b, False, True)
                    if why:
                        fail(why, "plan", b if isinstance(b, bytes) else b"\0", w)
                with lock:
                    count["files"] += 1
                    count["taken"] += taken
                    count["plans"] += taken
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for f in [ex.submit(worker, w) for w in range(a.jobs)]:
                f.result()
    print("fuzz_steer: %d kinds of failure; %d files, %d of them taken, and %d plans broken; seed %d" % (len(kinds), count["files"], count["taken"], count["plans"], a.seed))
    return len(kinds) != 0 or not count["taken"]


if __name__ == "__main__":
    sys.exit(main())
