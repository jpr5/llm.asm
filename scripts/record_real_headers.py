#!/usr/bin/env python3
"""record_real_headers.py [--stubs DIR]: tests/real-headers.json.xz anew, from Hugging Face

For every GGUF row of scripts/dist/models.tsv (the pinned files of scripts/dist/pins, or the row's quantization in its
repository) the header alone is read, with range requests: no weights.  Run it when a row is added or a pin changes, then
scripts/test_real_headers.py, which says what the record leaves out.  A chat template goes in word for word only where the
model's repository says Apache-2.0 or MIT, or where aarch64/tests has the same text; licenses/README.md lists them.  --stubs DIR keeps the whole headers too, each with a hole
up to the file's size (about 300 MB)."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import lzma
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_real_headers as test  # noqa: E402

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + "/"
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
LISTS = ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores", "tokenizer.ggml.merges")
FIB = 0x9E3779B97F4A7C15


def get(url, first=None, last=None):
    for t in range(6):
        try:
            q = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (first, last)} if last else {})
            with urllib.request.urlopen(q, timeout=60) as r:
                if last and r.status != 206:
                    raise OSError("the server doesn't give a part of the file")
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
        except OSError:
            pass
        time.sleep(3 * (t + 1))
    raise OSError("gave up: " + url)


class Short(Exception):
    pass


def parse(b):
    """-> [(key, type, value's offset, end)], [(tensor, dimensions, type, offset)], the header's end; Short: b ends inside it"""
    p = 4

    def u(n):
        nonlocal p
        p += n
        if p > len(b):
            raise Short
        return int.from_bytes(b[p - n:p], "little")

    def string():
        nonlocal p
        n = u(8)
        p += n
        if p > len(b):
            raise Short
        return b[p - n:p]
    if b[:4] != b"GGUF" or u(4) != 3:
        raise ValueError("not a GGUF file of version 3")
    nt, nk, keys, tens = u(8), u(8), [], []
    for _ in range(nk):
        k, t = string().decode(), u(4)
        at = p
        if t == 8:
            string()
        elif t == 9:
            e, n = u(4), u(8)
            if e == 8:
                for _ in range(n):
                    string()
            else:
                p += SIZE[e] * n
        else:
            p += SIZE[t]
        keys.append((k, t, at, p))
    for _ in range(nt):
        n = string().decode()
        tens.append((n, [u(8) for _ in range(u(4))], u(4), u(8)))
    return keys, tens, p


def read(b, t, at):
    if t == 8:
        n, = struct.unpack_from("<Q", b, at)
        return b[at + 8:at + 8 + n].decode("utf-8", "surrogateescape")
    if t != 9:
        return struct.unpack_from(test.FMT[t], b, at)[0]
    e, n = struct.unpack_from("<IQ", b, at)
    at, out = at + 12, []
    if e != 8:
        return [e, list(struct.unpack_from("<%d%s" % (n, test.FMT[e][1]), b, at))]
    for _ in range(n):
        out.append(read(b, 8, at))
        at += 8 + struct.unpack_from("<Q", b, at)[0]
    return [e, out]


def fnv(x):
    h = 0xcbf29ce484222325
    for c in x:
        h = (h ^ c) * 0x100000001b3 & (1 << 64) - 1
    return h ^ h >> 32


def longest(places, slots):
    """the longest row of used slots of a table with linear probing: the order of the entries doesn't change which are used"""
    c, used, carry = collections.Counter(places), bytearray(slots), 0
    for turn in (0, 1):                                 # (what goes over the end lands at the start)
        for i in range(slots):
            if turn and not carry:
                break
            n = carry + (0 if turn else c.get(i, 0))
            if used[i]:
                continue
            used[i] = n > 0
            carry = max(n - 1, 0)
    return max(map(len, bytes(used + used).split(b"\0")))


def alphabet():
    """the characters that stand for bytes in the tokens of a byte-level BPE"""
    own = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    return dict({chr(b): b for b in own}, **{chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in own)})


def run(tokens, merges, kinds, bpe):
    """the longest run in any hash table that the CPU engines build of a vocabulary (shared/gguf.asm: gg_lookup, gg_tokenizer,
    gg_whole, gg_spm_post, gg_gm_ranks)"""
    raw = [t.encode("utf-8", "surrogateescape") for t in tokens]
    ids = {}
    for i, t in enumerate(raw):
        ids.setdefault(t, i)
    if "\ufffd".encode() in ids:                          # (its token as the character itself: gg_mlookup)
        ids.setdefault("\u00ef\u00bf\u00bd".encode(), ids["\ufffd".encode()])
    out = [longest([fnv(t) & (1 << 21) - 1 for t in ids], 1 << 21)]
    pairs = []
    for m in merges:
        m = m.encode("utf-8", "surrogateescape")
        i = m.index(b" ", 1)
        pairs.append((ids[m[:i]] << 32 | ids[m[i + 1:]]) * FIB & (1 << 64) - 1)
    if bpe:
        out.append(longest([k >> 45 for k in pairs], 1 << 19))
        if len(raw) < 1 << 18:
            byte = alphabet()
            whole = {bytes(byte[c] for c in t) for t, k in zip(tokens, kinds) if k == 1 and t and all(c in byte for c in t)}
            out.append(longest([fnv(t) & (1 << 19) - 1 for t in whole], 1 << 19))
    else:
        bits = 19 if len(raw) < 1 << 18 else 21
        out.append(longest([fnv(t) & (1 << bits) - 1 for t in ids if t], 1 << bits))
        out.append(longest([k >> 44 for k in set(pairs)], 1 << 20))
    return max(out)


def fetch(job):
    repo, rev, path = job
    url, b, step = HF + "%s/resolve/%s/%s" % (repo, rev, path), bytearray(), 2 << 20
    while True:
        x, h = get(url, len(b), len(b) + step - 1)
        b += x
        size = int(h["Content-Range"].split("/")[1])
        try:
            keys, tens, end = parse(b)
            return job, bytes(b[:end]), keys, tens, size
        except Short:
            if len(b) >= size:
                raise ValueError("%s ends inside its header" % path)


def licence(repo):
    """what the cards of a file's repository and of the model that it was made from say: one name, or several that differ"""
    def card(r):
        try:
            return json.loads(get(HF + "api/models/" + r)[0]).get("cardData") or {}
        except urllib.error.HTTPError:                  # (closed, or gone: not known)
            return {"license": "unknown"}
    c = card(repo)
    base = c.get("base_model") or []
    cards = [c] + [card(r) for r in ([base] if isinstance(base, str) else base)]
    names = {x.get("license_name") or x["license"] if x["license"] == "other" else x["license"] for x in cards if x.get("license")}
    return " / ".join(sorted(names)) or "unknown"


def stand_in(text, parts, name):
    """a text of our own for a chat template: as many bytes, with the parts that the engines look for in the template's order"""
    has = lambda t: {n for n in test.needles() if n in t}
    parts = sorted((p for p in parts | has(text) if p in text), key=lambda p: (text.index(p), -len(p)))
    own = "{# Not the model's chat template (%s) but a stand-in: the parts that an engine looks for, then filler.\n%s\n" % (name, "\n".join(parts))
    room = len(text.encode()) - len(own.encode()) - 2
    if room < 0 or has(own) != has(text):
        sys.exit("no stand-in for this chat template: %s" % name)
    return own + ("filler " * (room // 7 + 1))[:room] + "#}"


def reduce(b, keys, tens, name):
    """-> the record of a file; name: its licence"""
    twice = [k for k, n in collections.Counter([k[0] for k in keys] + [t[0] for t in tens]).items() if n > 1]
    if twice:
        sys.exit("a name is there twice: %s: the engines refuse this file" % twice)
    v = {k: (t, at) for k, t, at, _ in keys}
    arch = read(b, *v["general.architecture"]) if "general.architecture" in v else "-"
    of = lambda n: int(n.split(".")[1]) if n.startswith("blk.") else -1
    kind = lambda n: n.split(".", 2)[2] if n.startswith("blk.") else n
    f = dict(arch=arch, run=0)
    num = lambda k: read(b, *v[arch + "." + k]) if arch + "." + k in v else 0
    total = num("block_count")
    drafts = num("nextn_predict_layers") if any(".nextn." in t[0] for t in tens) else 0
    first, seen = 0, set()
    for l in range(total - drafts):
        new = {kind(t[0]) for t in tens if of(t[0]) == l}
        if new - seen:
            first = l + 1
        seen |= new
    loop = arch == "inkling2_loop"                      # (it names layers by number: all of them)
    step = num("full_attention_interval") or (4 if arch == "qwen3next" else 1)
    first = total - drafts if loop or not total else min(-(-first // step) * step, total - drafts)
    window = v.get(arch + ".attention.sliding_window_pattern")
    shared, ple = num("attention.shared_kv_layers"), num("embedding_length_per_layer_input")
    if window and window[0] == 9:                       # Gemma 4, Muse Glimmer: up to the first layer without a window
        first = max(first, read(b, *window)[1].index(False) + 1)
    keep = list(range(first)) + list(range(total - (first if shared else drafts), total))
    out = []                                            # (E2B, E4B: and as many of the last ones, which use the others' KV cache)
    for k, t, at, _ in keys:
        x = None if k in LISTS else read(b, t, at)
        if k == arch + ".block_count":
            x = len(keep)
        elif k == arch + ".attention.shared_kv_layers" and x:
            x = first
        elif t == 9 and x and total > 1 and len(x[1]) == total:
            x = [x[0], [x[1][l] for l in keep]]
        out.append((k, t, x))
    f["licence"], f["keys"] = name, out
    if shared and ple:                                  # (its tensors have a row's part for each layer)
        tens = [(n, [ple * len(keep) if of(n) < 0 and x == ple * total else x for x in d], t, o) for n, d, t, o in tens]
    f["tensors"] = [(n if of(n) < 0 else "blk.%d.%s" % (keep.index(of(n)), kind(n)), d, t) for n, d, t, _ in tens if of(n) < 0 or of(n) in keep]
    if LISTS[0] in v:
        tokens = read(b, *v[LISTS[0]])[1]
        kinds = read(b, *v[LISTS[1]])[1] if LISTS[1] in v else [1] * len(tokens)
        merges = read(b, *v[LISTS[3]])[1] if LISTS[3] in v else []
        bpe = read(b, *v["tokenizer.ggml.model"]) == "gpt2"
        f["run"] = run(tokens, merges, kinds, bpe)
        for i, (k, t, x) in enumerate(out):
            if t == 8 and "template" in k and not test.may_stay(x, name):
                f["stand_in"] = hashlib.sha256(x.encode("utf-8", "surrogateescape")).hexdigest()
                out[i] = (k, t, stand_in(x, {s for s, c in zip(tokens, kinds) if c != 1 and len(s) > 2 and s in x}, name))
        text = " ".join(x for k, t, x in out if t == 8 and "template" in k)
        words = set(re.findall(r"[A-Za-z]+", text)) | {"user", "assistant", "system", "developer", "tool", "model"}
        # one merge whose three tokens are there, and what an engine may look for by its text
        pair = next((m for m in merges if m.count(" ") == 1 and len(m) == 3), None)
        kept = {i for i, x in enumerate(tokens) if kinds[i] != 1 or len(x) < 3 or x[0] == "<" and x[-1] in ">|" or x.strip("\u0120\u2581 ") in words}
        if len({i for i in kept if kinds[i] != 1}) > 9000:     # (thousands of unused ones: their type is enough)
            kept = {i for i in kept if kinds[i] != 5}
        f["vocabulary"] = dict(size=len(tokens), tokens={i: tokens[i] for i in sorted(kept)}, types={i: k for i, k in enumerate(kinds) if k != 1}, merge=[pair] if pair else [])
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stubs")
    a = ap.parse_args()
    jobs, trees = {}, {}
    with open(os.path.join(HERE, "dist", "models.tsv")) as f:
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()][1:]
    for r in rows:
        if r[3] in ("export", "kev"):
            continue
        pins = os.path.join(HERE, "dist", "pins", r[0] + ".tsv")
        want = []
        if os.path.exists(pins):
            with open(pins) as f:
                want = [tuple(l.split("\t")[:3]) for l in f if not l.startswith("#") and ".gguf" in l and "\tmtp" not in l]     # (not a guessing layer: no model)
        if not want:
            if r[7] not in trees:
                trees[r[7]] = [x["path"] for x in json.loads(get(HF + "api/models/%s/tree/main?recursive=1" % r[7])[0])]
            name = (r[1] + "-" + r[2] + ".gguf").replace("_", "-")
            want = [(r[7], "main", p) for p in trees[r[7]] if p.split("/")[-1].lower().replace("_", "-") == name]
            if len(want) != 1:
                sys.exit("%s: %d files in %s could be meant" % (r[0], len(want), r[7]))
        for w in want:
            jobs.setdefault(w, []).append(r[0])
    out = []
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        repos = sorted({w[0] for w in jobs})
        names = dict(zip(repos, ex.map(licence, repos)))
        for (repo, rev, path), b, keys, tens, size in ex.map(fetch, jobs):
            f = dict(repo=repo, rev=rev, file=path, rows=jobs[repo, rev, path], **reduce(b, keys, tens, names[repo]))
            out.append(f)
            print("%s %s: %d of its header's bytes, %d tensors kept, longest run %d, %s%s" % (repo, path, len(b), len(f["tensors"]), f["run"], f["licence"], ", a stand-in for its chat template" if "stand_in" in f else ""), flush=True)
            if a.stubs:
                os.makedirs(a.stubs, exist_ok=True)
                al = next((read(b, t, at) for k, t, at, _ in keys if k == "general.alignment"), 32)
                with open(os.path.join(a.stubs, "%s__%s" % (repo.replace("/", "_"), path.split("/")[-1])), "wb") as o:
                    o.write(b)
                    o.truncate(size)
                    for n, d, t, off in tens:
                        if n.startswith("rope_") and t == 0:
                            o.seek((len(b) + al - 1) // al * al + off)
                            o.write(struct.pack("<f", 1.0) * d[0])
    with open(test.RECORD, "wb") as o:
        o.write(lzma.compress(json.dumps(out, separators=(",", ":")).encode(), preset=9 | lzma.PRESET_EXTREME))
    print("%s: %d files, %d bytes" % (os.path.relpath(test.RECORD), len(out), os.path.getsize(test.RECORD)))


if __name__ == "__main__":
    main()
