"""words.py -- the recorded questions as gpt-oss-20b and Qwen4 read them, in token ids,
made with the vocabulary in the model's own file (ask.py; the record has the ids'
SHA-256, so a wrong one is found before anything runs).

The questions are ASCII, and so are the patterns here: the file's pre-tokenizer
("gpt-4o") knows every letter of Unicode, this one refuses what is not ASCII.
It reads the file's header alone, and writes nothing.
"""
import hashlib
import json
import mmap
import os
import re
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
REQUESTS = os.path.join(HERE, "..", "..", "tests", "exact", "answers", "requests.json")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9
END = r"(?:'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL]))?"
SPLIT = re.compile(r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+" + END + r"|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*" + END +
                   r"|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def header(path, wanted):
    """The values of a GGUF file's keys that are WANTED: strings and arrays of strings as bytes"""
    out = {}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        magic, version, _, n = struct.unpack_from("<4sIQQ", m, 0)
        if magic != b"GGUF" or version != 3:
            raise ValueError("no GGUF file of version 3")
        at = 24

        def text():
            nonlocal at
            k, = struct.unpack_from("<Q", m, at)
            at += 8 + k
            return m[at - k:at]
        for _ in range(n):
            key = text().decode()
            kind, = struct.unpack_from("<I", m, at)
            at += 4
            count = 1
            if kind == ARRAY:
                kind, count = struct.unpack_from("<IQ", m, at)
                at += 12
            if kind == STRING:
                v = [text() for _ in range(count)]
            else:
                v, at = None, at + SIZES[kind] * count
            if key in wanted:
                out[key] = v
    return out


def letters():
    """byte -> the character that stands for it in the vocabulary (GPT-2's), as UTF-8"""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {b: chr(b if b in plain else 256 + rest.index(b)).encode() for b in range(256)}


class Words:
    def __init__(self, path):
        v = header(path, ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"))
        self.id = {t: i for i, t in enumerate(v["tokenizer.ggml.tokens"])}
        self.rank = {m: i for i, m in enumerate(v["tokenizer.ggml.merges"])}
        self.letter = letters()

    def piece(self, text):
        p = [self.letter[b] for b in text.encode()]
        while len(p) > 1:
            r, i = min((self.rank.get(a + b" " + b, 1 << 40), i) for i, (a, b) in enumerate(zip(p, p[1:])))
            if r == 1 << 40:
                break
            a, b = p[i:i + 2]                           # this pair, wherever it is, from the left
            q, i = [], 0
            while i < len(p):
                two = p[i:i + 2] == [a, b]
                q.append(a + b if two else p[i])
                i += 1 + two
            p = q
        return [self.id[x] for x in p]

    def ids(self, text):
        """TEXT's ids; <|names|> in it are the tokens of that name"""
        if not text.isascii():
            raise ValueError("only ASCII")
        out = []
        for part in re.split(r"(<\|[a-z]+\|>)", text):
            if part.encode() in self.id and part.startswith("<|"):
                out.append(self.id[part.encode()])
            else:
                out += [i for w in SPLIT.findall(part) for i in self.piece(w)]
        return out


def harmony(messages, date):
    """A conversation as gpt-oss's template writes it"""
    out = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: " + date +
           "\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
    if messages[0]["role"] == "system":
        out += "<|start|>developer<|message|># Instructions\n\n" + messages[0]["content"] + "\n\n<|end|>"
        messages = messages[1:]
    for m in messages:
        out += "<|start|>" + ("assistant<|channel|>final" if m["role"] == "assistant" else m["role"]) + "<|message|>" + m["content"] + "<|end|>"
    return out + "<|start|>assistant"


def digest(ids):
    return hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()


def qwen4(path, others):
    """OTHERS: name -> its question's ids for Qwen3.5, whose vocabulary is the same one -> for Qwen4, thinking off: a turn
    ahead that says so, and <think></think> without line ends, before earlier answers too"""
    w = Words(path)
    start, end, think, done, line, who = (w.id[x] for x in (b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>", w.letter[10], b"assistant"))
    out = {}
    for name, ids in others.items():
        got, turn = [start, *w.ids("system\nReasoning effort is set to off."), end, line], [start, who, line]
        for i in range(len(ids) - 4):                   # (the last four: <think>, an empty line, </think>, an empty line)
            got.append(ids[i])
            if got[-3:] == turn:
                got += [think, done]
        out[name] = got
    return out


def prompts(path, names):
    """name -> its question's ids"""
    with open(REQUESTS, encoding="utf-8") as f:
        asked = json.load(f)["chat-dated"]
    w = Words(path)
    return {n: w.ids(harmony(asked[n]["body"]["messages"], asked[n]["body"]["prompt_date"])) for n in names}
