#!/usr/bin/env python3
"""gen_tools.py OUT FILE.gguf ... -- the small generated files again, as OUT/FILE.gguf, so that a conversation with functions
fits: a context of 8192 tokens, and in the vocabulary the tokens that the family's calls are made of (server/internal/rules/tools.rules).
A family's own generator leaves them out, and then the server and an image refuse a request with functions alike.  A token that
nothing needs gives its place, or the last ones that merges make, with their merges.  Everything else stays as it is."""
import os
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STR, ARR, U32 = 8, 9, 4
QWEN = [b"<tool_call>", b"</tool_call>", b"<tool_response>", b"</tool_response>"]
FORMS = [       # tokens that the family's files have, what its template hasn't, the tokens for calls, their type in the makers' files (3 control, 4 user defined)
    ((b"<|turn>",), None, [b"<|tool>", b"<tool|>", b"<|tool_call>", b"<tool_call|>", b"<|tool_response>", b"<tool_response|>", b'<|"|>'], 4),
    ((b"[INST]",), None, [b"[TOOL_CALLS]", b"[AVAILABLE_TOOLS]", b"[/AVAILABLE_TOOLS]", b"[TOOL_RESULTS]", b"[/TOOL_RESULTS]"], 3),
    ((b"<|assistant|>",), None, [b"<|tool|>", b"<|/tool|>", b"<|tool_call|>", b"<|/tool_call|>", b"<|tool_response|>"], 4),
    ((b"<|start_of_role|>",), b"Knowledge Cutoff", QWEN + [b"<tools>", b"</tools>"], 4),    # (Granite 4: 3's system text has that, and its calls no such token)
    ((b"<|im_start|>", b"<think>"), None, QWEN, 4),             # (Qwen and Nemotron.  SmolLM2 and other ChatML files have none)
]
AT = {b"<tool_call>": (151657, 248058), b"</tool_call>": (151658, 248059), b"<tool_response>": (151665, 248066), b"</tool_response>": (151666, 248067)}


def text(b):
    return struct.pack("<Q", len(b)) + b


def read(blob):
    """-> its fields [key, type, bytes, an array's values], where the tensors' list begins"""
    count, = struct.unpack_from("<Q", blob, 16)
    at, fields = 24, []

    def string(at):
        n, = struct.unpack_from("<Q", blob, at)
        return blob[at + 8:at + 8 + n], at + 8 + n

    for _ in range(count):
        key, at = string(at)
        kind, = struct.unpack_from("<I", blob, at)
        start = at = at + 4
        items = None
        if kind == STR:
            _, at = string(at)
        elif kind == ARR:
            sub, n = struct.unpack_from("<IQ", blob, at)
            at += 12
            if sub == STR:
                items = []
                for _ in range(n):
                    s, at = string(at)
                    items.append(s)
            else:
                if sub in (4, 5):
                    items = list(struct.unpack_from("<%dI" % n, blob, at))
                at += n * SIZES[sub]
        else:
            at += SIZES[kind]
        fields.append([key, kind, blob[start:at], items])
    return fields, at


def to_a_call(path):
    """a logit_bias under which a file's answer that must call does so soon, though its logits are noise: thoughts and texts
    end at once, and where gpt-oss and Muse Glimmer name whom a message is for, it's neither for themselves nor for the user"""
    ends = [b"</think>", b"<channel|>", b"<|end|>", b"<|eom|>", b"<|end_message|>"]
    with open(path, "rb") as f:
        tokens = next(f[3] for f in read(f.read())[0] if f[0] == b"tokenizer.ggml.tokens")
    return {str(tokens.index(t)): b for t, b in [(t, 100) for t in ends] + [(b"n", 60), (b"c", 50)] if t in tokens}


def remake(blob, want=8192):
    """-> the file's bytes, the tokens that are new in it"""
    fields, tensors = read(blob)
    at = tensors
    for _ in range(struct.unpack_from("<Q", blob, 8)[0]):
        at += 8 + struct.unpack_from("<Q", blob, at)[0]
        dims, = struct.unpack_from("<I", blob, at)
        at += 4 + 8 * dims + 12
    infos, data = blob[tensors:at], blob[(at + 31) // 32 * 32:]
    by = {f[0]: f for f in fields}
    tokens, types = by[b"tokenizer.ggml.tokens"][3], by[b"tokenizer.ggml.token_type"][3]
    have, new = set(tokens), []
    merges = by.get(b"tokenizer.ggml.merges", (0, 0, 0, []))[3]
    held = {x for m in merges for x in (*m.split(b" ", 1), m.replace(b" ", b"", 1))}
    named = {struct.unpack("<I", f[2])[0] for f in fields if f[0].startswith(b"tokenizer.ggml.") and f[0].endswith(b"_id")}
    spare = [i for i in range(len(tokens) - 1, 0, -1) if i not in named and (
        types[i] == 5 or types[i] == 1 and len(tokens[i]) > 4 and tokens[i] not in held)]
    template = by.get(b"tokenizer.chat_template", (0, 0, b""))[2]
    for signs, never, more, kind in FORMS:
        if have.issuperset(signs) and not (never and never in template):
            for t in more:
                if t in have:
                    continue
                i = next((i for i in AT.get(t, ()) if i < len(tokens) and i in spare), None)
                if i is None and not spare:     # the last token that merges make and none reads
                    parts = {x for m in merges for x in m.split(b" ", 1)}
                    gone = next(x for x in (m.replace(b" ", b"", 1) for m in reversed(merges)) if x not in parts and x in tokens)
                    merges[:] = [m for m in merges if m.replace(b" ", b"", 1) != gone]
                    spare.append(tokens.index(gone))
                i = spare[0] if i is None else i
                spare.remove(i)
                tokens[i], types[i] = t, kind
                new.append(t)
            break
    out = [blob[:24]]
    for key, kind, raw, items in fields:
        if key.endswith(b".context_length") and kind == U32:
            raw = struct.pack("<I", max(want, struct.unpack("<I", raw)[0]))
        elif items is tokens or items is merges:
            raw = struct.pack("<IQ", STR, len(items)) + b"".join(map(text, items))
        elif items is types:
            raw = raw[:12] + struct.pack("<%dI" % len(types), *types)
        out.append(text(key) + struct.pack("<I", kind) + raw)
    head = b"".join(out) + infos
    return head + b"\0" * (-len(head) % 32) + data, new


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for path in sys.argv[2:]:
        with open(path, "rb") as f:
            blob, new = remake(f.read())
        with open(os.path.join(out, os.path.basename(path)), "wb") as f:
            f.write(blob)
        print("%s: %s" % (os.path.basename(path), b" ".join(new).decode() or "no new tokens"))


if __name__ == "__main__":
    main()
