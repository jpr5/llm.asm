#!/usr/bin/env python3
"""test_export_hostile.py [--work DIR] [--jobs N] [--only TEXT] -- scripts/export_weights.py on checkpoints that somebody made
to break it (python3 + numpy; no engine, no real weights).

Two small checkpoints (make_synth_hf.py: a Qwen3 and a Qwen3.5) and a Kev adapter for the second.  Each case changes one
thing: a value of config.json, tokenizer.json, tokenizer_config.json, adapter_config.json or of a safetensors header becomes
missing, of another kind, zero, negative, huge or no number; a tensor holds a value that isn't finite; a file is cut, empty,
too long, nested too deep or not there.  The exporter has to end within its time and memory, either with a file whose header
has finite numbers above zero, or with status 2, one line "error: ..." and no file.  A tensor's value that isn't finite and a
file too long are always refused."""
import argparse
import concurrent.futures
import json
import math
import os
import resource
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS, MEMORY = 120, 6 << 30
GONE = object()
# of the first model's config.json these are enough: the same functions read the second one's, and its vocabulary takes the time
FEW = (GONE, None, 0, -1, 3.5, 1 << 70, float("nan"), "x", [None])
VALUES = (GONE, None, True, 0, -1, 3, 3.5, 1 << 31, 1 << 70, float("nan"), float("inf"), 1e-300, "x", "", [], [None], {}, {"a": 1})


def places(v, path=()):
    """Each place of a JSON value, the value itself left out"""
    for k, x in v.items() if isinstance(v, dict) else enumerate(v[:2]) if isinstance(v, list) else ():
        yield path + (k,)
        yield from places(x, path + (k,))


def changed(v, path, new):
    v = json.loads(json.dumps(v))
    at = v
    for k in path[:-1]:
        at = at[k]
    if new is GONE:
        del at[path[-1]]
    else:
        at[path[-1]] = new
    return v


def write_json(path, v):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(v, f)


def split(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), f.read()


def join(path, header, data):
    h = header if isinstance(header, bytes) else json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)


def short(v):
    return "is missing" if v is GONE else "= " + json.dumps(v)[:24]


def json_cases(model, name, v, paths, values=VALUES):
    """name: a file of the model's folder ("kev/..." of the adapter's)"""
    for p in paths:
        for new in values:
            yield f"{model}: {name}: {'/'.join(map(str, p))[-60:]} {short(new)}", model, name, (lambda path, v=v, p=p, new=new: write_json(path, changed(v, p, new))), None


def file_cases(model, name, must="error: "):
    def cut(path, n):
        with open(path, "r+b") as f:
            f.truncate(n if n >= 0 else os.path.getsize(path) + n)

    def text(path, b):
        with open(path, "wb") as f:
            f.write(b)
    yield f"{model}: {name} isn't there", model, name, os.remove, must
    yield f"{model}: {name} is a folder", model, name, lambda p: (os.remove(p), os.mkdir(p)), must
    yield f"{model}: {name} is empty", model, name, lambda p: cut(p, 0), must
    yield f"{model}: {name} lacks its last bytes", model, name, lambda p: cut(p, -5), must
    yield f"{model}: {name} is a list", model, name, lambda p: text(p, b"[1, 2]"), must
    yield f"{model}: {name} is nested deep", model, name, lambda p: text(p, b'{"a":' * 200000), must
    yield f"{model}: {name} isn't UTF-8", model, name, lambda p: text(p, b'{"a": "\xff\xfe"}'), must
    yield f"{model}: {name} goes on for 300 MB", model, name, lambda p: cut(p, 300 << 20), None if name.endswith(".safetensors") else must


def tensor_cases(model, name, header, data, values=VALUES):
    """a value that isn't finite in one tensor of each kind; the header's entries of three of them"""
    kinds = {}
    for t, e in header.items():
        if t != "__metadata__" and "visual" not in t:
            kinds.setdefault(".".join(x for x in t.split(".") if not x.isdigit()), t)
    for t in kinds.values():
        e = header[t]
        for what, bits in (("nan", 0x7FC00000), ("infinite", 0xFF800000)):
            b = struct.pack("<I", bits)
            b = b if e["dtype"] == "F32" else b[2:] if e["dtype"] == "BF16" else struct.pack("<e", float("nan" if what == "nan" else "-inf"))
            for where, at in (("first", e["data_offsets"][0]), ("last", e["data_offsets"][1] - len(b))):
                yield f"{model}: {name}: the {where} value of {t[-40:]} is {what}", model, name, (
                    lambda p, at=at, b=b: join(p, header, data[:at] + b + data[at + len(b):])), "error: "
    for t in list(kinds.values())[:3]:
        for p in [(t,), (t, "dtype"), (t, "shape"), (t, "shape", 0), (t, "data_offsets"), (t, "data_offsets", 0), (t, "data_offsets", 1)]:
            for new in values:
                yield f"{model}: {name}: header {t[-30:]}/{'/'.join(map(str, p[1:]))} {short(new)}", model, name, (
                    lambda path, p=p, new=new: join(path, changed(header, p, new), data)), None
    for what, n in (("0", 0), ("its file's size", len(data)), ("2^63", 1 << 63), ("2^64 - 1", (1 << 64) - 1), ("300 MB", 300 << 20)):
        def length(path, n=n):
            with open(path, "r+b") as f:
                f.write(struct.pack("<Q", n))
                f.truncate(max(os.path.getsize(path), 400 << 20 if n == 300 << 20 else 0))
        yield f"{model}: {name}: a header of {what} bytes", model, name, length, "error: "


def tokenizer_cases(model, tj, tc):
    v, name = tj["model"], "tokenizer.json"
    first = next(iter(v["vocab"]))
    yield from json_cases(model, name, tj, [("model",), ("added_tokens",), ("added_tokens", 0), ("added_tokens", 0, "id"), ("added_tokens", 0, "content"),
                                            ("model", "vocab"), ("model", "merges"), ("model", "merges", 0), ("model", "vocab", first)])
    for what, key in (("a control character", "\x01"), ("a character outside the byte alphabet", "\u6f22"), ("half a character", "\ud800"), ("nothing", "")):
        yield f"{model}: {name}: a piece that is {what}", model, name, lambda p, key=key: write_json(p, changed(tj, ("model", "vocab", first), GONE) | {
            "model": {**v, "vocab": {(key if k == first else k): i for k, i in v["vocab"].items()}}}), None
    for m in ("a", "a b c", " ", ["a"], ["a", "b", "c"], [1, 2], "\ud800 a", "nosuchpiece a"):
        yield f"{model}: {name}: the merge {m!r}", model, name, lambda p, m=m: write_json(p, changed(tj, ("model", "merges", 0), m)), None
    many = v["merges"][:1] * 600000
    yield f"{model}: {name}: 600,000 merges, all the same", model, name, lambda p: write_json(p, changed(tj, ("model", "merges"), many)), None
    if tc is not None:
        name = "tokenizer_config.json"
        entry = next(iter(tc["added_tokens_decoder"]))
        yield from json_cases(model, name, tc, [("added_tokens_decoder",), ("added_tokens_decoder", entry), ("added_tokens_decoder", entry, "content")])
        for key in ("x", "-1", "99999999", "1" * 5000):
            yield f"{model}: {name}: the token id {key[:12]!r}", model, name, lambda p, key=key: write_json(
                p, changed(tc, ("added_tokens_decoder", key), {"content": "<x>"})), None


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def one(work, sources, case):
    name, model, file, change, must = case
    d = tempfile.mkdtemp(dir=work)
    try:
        src = os.path.join(d, "m")
        shutil.copytree(sources[model], src, copy_function=os.link)
        path = os.path.join(src, file)
        with open(path, "rb") as f:
            b = f.read()
        os.remove(path)                                 # (a second name of the source's file until here)
        with open(path, "wb") as f:
            f.write(b)
        change(path)
        out = os.path.join(d, "out", "m.asmbin")
        os.mkdir(os.path.dirname(out))
        cmd = [sys.executable, os.path.join(HERE, "export_weights.py"), "--model-dir", src, "--out", out]
        try:
            r = subprocess.run(cmd + (["--kev", os.path.join(src, "kev")] if model == "kev" else []), capture_output=True, text=True, errors="replace",
                               timeout=SECONDS, preexec_fn=limits if sys.platform == "linux" else None, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        except subprocess.TimeoutExpired:
            return name, "", f"no end after {SECONDS} s"
        err, left = r.stderr.strip(), os.listdir(os.path.dirname(out))
        if r.returncode == 0:
            if must:
                return name, "", "taken"
            with open(out, "rb") as f:
                numbers = struct.unpack_from("<2f", f.read(256), 40)
            return name, "taken", "" if all(math.isfinite(x) and x > 0 for x in numbers) else f"taken, with {numbers} in the header"
        if r.returncode != 2 or not err.startswith("error: ") or "\n" in err or "Traceback" in err or left:
            return name, "", f"status {r.returncode}, files {left}: {err[-300:]}"
        return name, "refused", "" if not must or must in err else f"refused with another reason: {err[:200]}"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", help="a folder for the files (default: one of its own, removed at the end)")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--only", default="", help="the cases whose name has this text")
    a = ap.parse_args()
    if a.work:
        os.makedirs(a.work, exist_ok=True)
    work = tempfile.mkdtemp(dir=a.work)
    try:
        sys.path[:0] = [os.path.join(HERE, "kev")]
        import kevfiles
        import test_kev_export as tk
        sources = {}
        for model, shape in (("qwen3", "tiny"), ("qwen3.5", "q35a")):
            sources[model] = os.path.join(work, model)
            subprocess.run([sys.executable, os.path.join(HERE, "make_synth_hf.py"), "--out", sources[model], "--shape", shape], check=True, stdout=subprocess.DEVNULL)
        # the second one with an adapter for the first layer's MLP, and a head
        sources["kev"] = os.path.join(work, "kev")
        shutil.copytree(sources["qwen3.5"], sources["kev"], copy_function=os.link)
        k = os.path.join(sources["kev"], "kev")
        os.mkdir(k)
        h, data = split(os.path.join(sources["kev"], "model.safetensors"))
        rng = np.random.default_rng(3)
        rows, cols = h["model.language_model.layers.0.mlp.up_proj.weight"]["shape"]
        lora = [("base_model.model.layers.0.mlp.up_proj.lora_A.weight", "F32", rng.standard_normal((4, cols)).astype(np.float32)),
                ("base_model.model.layers.0.mlp.up_proj.lora_B.weight", "F32", rng.standard_normal((rows, 4)).astype(np.float32))]
        tk.write_st(os.path.join(k, "adapter_model.safetensors"), lora)
        adapter = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none", "use_dora": False, "use_rslora": False, "fan_in_fan_out": False,
                   "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {}, "trainable_token_indices": None, "target_modules": ["up_proj"]}
        write_json(os.path.join(k, "adapter_config.json"), adapter)
        head = {n: rng.standard_normal(s).astype(np.float32) for n, s in (("q.weight", (8, cols)), ("q.bias", (8,)), ("k.weight", (8, cols)), ("k.bias", (8,)))}
        tk.write_head(os.path.join(k, "head.pt"), head)
        assert set(head) and kevfiles.read_head(os.path.join(k, "head.pt"))

        cases = []
        for model in ("qwen3", "qwen3.5"):
            with open(os.path.join(sources[model], "config.json")) as f:
                cfg = json.load(f)
            values = FEW if model == "qwen3" else VALUES
            cases += json_cases(model, "config.json", cfg, list(places(cfg)), values)
            cases += tensor_cases(model, "model.safetensors", *split(os.path.join(sources[model], "model.safetensors")), values)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                cases += file_cases(model, name)
        with open(os.path.join(sources["qwen3.5"], "tokenizer.json")) as f, open(os.path.join(sources["qwen3.5"], "tokenizer_config.json")) as g:
            cases += tokenizer_cases("qwen3.5", json.load(f), json.load(g))
        cases += json_cases("kev", "kev/adapter_config.json", adapter, [(n,) for n in adapter])
        cases += tensor_cases("kev", "kev/adapter_model.safetensors", *split(os.path.join(k, "adapter_model.safetensors")))
        for name in ("kev/adapter_config.json", "kev/adapter_model.safetensors", "kev/head.pt"):
            cases += file_cases("kev", name)
        for n in head:
            for value in (float("nan"), float("inf")):
                worse = {m: v.copy() for m, v in head.items()}
                worse[n].flat[-1] = value
                cases.append((f"kev: kev/head.pt: the last value of {n} is {value}", "kev", "kev/head.pt", lambda p, w=worse: tk.write_head(p, w), "error: "))
        for value in (float("nan"), float("inf"), 0.0, -1.0):
            pkl = tk.head_pickle(head).replace(struct.pack(">d", 1.75), struct.pack(">d", value))
            cases.append((f"kev: kev/head.pt: the temperature is {value}", "kev", "kev/head.pt", lambda p, b=pkl: tk.write_head(p, head, b), "error: "))
        same = [(f"{m}: as it is", m, "config.json", lambda p: None, None) for m in sources]
        cases = same + [c for c in cases if a.only in c[0]]

        wrong, count = [], {"taken": 0, "refused": 0}
        with concurrent.futures.ThreadPoolExecutor(max(1, a.jobs)) as pool:
            for i, (name, how, bad) in enumerate(pool.map(lambda c: one(work, sources, c), cases)):
                bad = bad or ("" if i >= len(same) or how == "taken" else "a right checkpoint is refused")
                if bad:
                    wrong.append(name)
                    print(f"FAIL {name}: {bad}", flush=True)
                else:
                    count[how] += 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"test_export_hostile: {len(cases)} cases: {count['refused']} refused, {count['taken']} taken, {len(wrong)} wrong")
    return bool(wrong) or not count["refused"]


if __name__ == "__main__":
    sys.exit(main())
