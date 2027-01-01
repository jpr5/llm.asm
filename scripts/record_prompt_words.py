#!/usr/bin/env python3
"""record_prompt_words.py [--only NAME]: tests/exact/answers/words.json.xz anew, from Hugging Face

The words of every model that has recorded answers (tests/exact/answers/recorded), as far as the recorded requests and what a
chat template puts around them can use them: each token that is somewhere in those texts, at its own id, and each merge of two
such tokens, in the file's order.  A token that isn't in a text can't come out of it on any way through the merges, so a text is
cut here as it is with the whole vocabulary.  With them the header of the model's file, less its layers and with made-up tokens
for the rest (record_real_headers.py).  Read with range requests: no weights.

tests/exact/prompt_ids_test.py makes small files of it and holds the engines' prompts against the recorded fingerprints."""
import argparse
import collections
import concurrent.futures
import glob
import json
import lzma
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import record_real_headers as H  # noqa: E402

ANSWERS = os.path.join(ROOT, "tests", "exact", "answers")
RECORD = os.path.join(ANSWERS, "words.json.xz")


def texts():
    """everything that a recorded request says, and every text that a template of ours writes (shared/chat_rules.inc, the server's)"""
    out = []

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            out.append(x)
    with open(os.path.join(ANSWERS, "requests.json")) as f:
        walk(json.load(f))
    for p in ("shared/chat_rules.inc", "shared/chat.inc", "server/archtmpl.go", "server/template.go", "server/rerank.go"):
        with open(os.path.join(ROOT, p), encoding="utf-8") as f:
            for s in re.findall(r'"((?:[^"\\\n]|\\.)*)"', f.read()):
                out.append(s.replace("\\n", "\n").replace('\\"', '"'))
    return "\n\n\n".join(out + [" ".join(out), "0123456789 " + "\n" * 8 + " " * 16])


def words(tokens, merges, bpe, text):
    """-> {id: token}, merges: those that the text can use"""
    if bpe:
        c = {b: ch for ch, b in H.alphabet().items()}
        text = "".join(c[b] for b in text.encode())
    else:
        text = text.replace(" ", "\u2581")
    longest = max(map(len, tokens))
    parts = {text[i:i + n] for n in range(1, min(longest, 40) + 1) for i in range(len(text) - n + 1)}
    kept = {i: t for i, t in enumerate(tokens) if t in parts}
    there, out = set(kept.values()), []
    for m in merges:
        i = m.index(" ", 1)
        a, b = m[:i], m[i + 1:]
        if a in there and b in there and a + b in there:
            out.append(m)
    return kept, out


def record(name, job, text, second):
    _, b, keys, tens, _ = H.fetch(job)
    licence = H.licence(job[0])
    f = dict(answers=name, repo=job[0], rev=job[1], file=job[2], **H.reduce(b, keys, tens, licence))
    if second:                                          # (Qwen4's table is in a file of its own)
        _, b2, keys2, tens2, _ = H.fetch((job[0], job[1], second))
        f["ple"] = H.reduce(b2, keys2, tens2, licence)
    v = {k: (t, at) for k, t, at, _ in keys}
    lists = {k: H.read(b, *v[k])[1] for k in H.LISTS if k in v}
    bpe = H.read(b, *v["tokenizer.ggml.model"]) == "gpt2"
    kept, merges = words(lists[H.LISTS[0]], lists.get(H.LISTS[3], []), bpe, text)
    w = f["vocabulary"]
    w["tokens"] = {i: t for i, t in sorted({**w["tokens"], **kept}.items())}
    w["merge"] = merges or w["merge"]
    if H.LISTS[2] in lists:
        w["scores"] = {i: lists[H.LISTS[2]][i] for i in w["tokens"]}
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=RECORD)
    a = ap.parse_args()
    text, jobs = texts(), []
    for p in sorted(glob.glob(os.path.join(ANSWERS, "recorded", "*.json"))):
        with open(p) as f:
            x = json.load(f)
        if a.only in os.path.basename(p) and any("prompt_sha256" in y for y in x["answers"].values()):
            jobs.append((os.path.basename(p)[:-5], (x["model"]["repo"], x["model"]["revision"], x["model"]["file"]), x["model"].get("ple", {}).get("file")))
    vocabularies, models = [], []
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for f in ex.map(lambda j: record(j[0], j[1], text, j[2]), jobs):
            w = f.pop("vocabulary")
            if w not in vocabularies:                   # (the quantizations of a model have one, and some families)
                vocabularies.append(w)
            f["vocabulary"] = vocabularies.index(w)
            models.append(f)
            print("%s: vocabulary %d, %d tokens and %d merges of it%s" % (f["answers"], f["vocabulary"], len(w["tokens"]), len(w["merge"]), ", a stand-in for its chat template" if "stand_in" in f else ""), flush=True)
    with open(a.out, "wb") as o:
        o.write(lzma.compress(json.dumps(dict(vocabularies=vocabularies, models=models), separators=(",", ":")).encode(), preset=9 | lzma.PRESET_EXTREME))
    n = collections.Counter(f["vocabulary"] for f in models)
    print("%s: %d models, %d vocabularies, %d bytes" % (a.out, len(models), len(n), os.path.getsize(a.out)))


if __name__ == "__main__":
    main()
