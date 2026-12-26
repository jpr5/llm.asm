#!/usr/bin/env python3
"""The engine's grammar code (aarch64/jgram.s, shared/jgram.asm) against the
reference model (scripts/jgram_ref.py), through the test binaries
(aarch64/tests/jgram_test.s, 01-qwen3-inference/test_jgram.asm):

  * every schema of the corpus compiles, or is refused with the reference's
    message, in each binary;
  * texts are accepted up to the same byte;
  * random walks: at each step the token mask of each binary equals the
    reference's (every eligible token tried byte by byte), a random allowed
    token is taken, until the value is complete; the text then parses as
    JSON and satisfies the schema (a validator of its own, Python's re for
    the patterns);
  * with more than one binary (x86 and ARM), their answers are the same bytes.

Usage: test_jgram.py --bin BIN [--bin BIN2 ...] [--run "qemu-aarch64"] ...
       [--walks N] [--seed S]
       test_jgram.py --bin BIN --vocab-from model.gguf --bench N
         (mask times on that vocabulary, N repeats per step)
"""

import argparse
import json
import os
import random
import re
import signal
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgram_ref as R  # noqa: E402


class Bin:
    def __init__(self, cmd):
        self.cmd = cmd
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def req(self, op, payload=b""):
        self.p.stdin.write(op + struct.pack("<I", len(payload)) + payload)
        self.p.stdin.flush()
        hdr = self.p.stdout.read(4)
        if len(hdr) < 4:
            raise RuntimeError("%s died (op %r)" % (" ".join(self.cmd), op))
        n = struct.unpack("<I", hdr)[0]
        return self.p.stdout.read(n)

    def close(self):
        try:
            self.p.stdin.write(b"Q" + struct.pack("<I", 0))
            self.p.stdin.flush()
        except BrokenPipeError:
            pass
        self.p.wait(timeout=30)

    def vocab(self, voc, extra):
        b = struct.pack("<IIII", len(voc.toks), voc.sample_n, voc.eos[0], voc.eos[1])
        b += struct.pack("<4I", *extra)
        b += b"".join(struct.pack("<H", len(t)) + t for t in voc.toks)
        return struct.unpack("<I", self.req(b"V", b))[0]

    def compile(self, kind, src):
        r = self.req(b"C", struct.pack("<I", kind) + src)
        st = struct.unpack("<I", r[:4])[0]
        return None if st == 0 else r[4:].decode("latin1")

    def feed(self, data):
        return struct.unpack("<III", self.req(b"F", data))

    def reset(self):
        self.req(b"R")

    def mask(self, nvoc):
        r = self.req(b"M")
        fin = struct.unpack("<I", r[:4])[0]
        bits = int.from_bytes(r[4:], "little")
        ids = set()
        i = 0
        while bits:
            if bits & 1:
                ids.add(i)
            bits >>= 1
            i += 1
        return ids, fin, r

    def check(self, tid):
        return struct.unpack("<I", self.req(b"K", struct.pack("<I", tid)))[0]

    def accept(self, tid):
        return struct.unpack("<I", self.req(b"A", struct.pack("<I", tid)))[0]


# ---------------------------------------------------------------------------
# vocabularies
# ---------------------------------------------------------------------------
def synth_vocab(rng):
    toks = [bytes([i]) for i in range(256)]
    toks += [s.encode() for s in [
        '{"', '":', '": ', '",', '", "', '"}', '"},', '},', '}', ']', '],', '[', '[{', ' {', ' [',
        '{\n', '\n', '\n  ', '  ', '    ', ' "', '":"', '"]', '"],', 'true', 'false', 'null',
        ' true', ' false', ' null', 'tru', 'nul', '0', '00', '10', '123', '1.5', '.5', '-1', '-0',
        '0.', '.0', '99', '2024', '-12-', '12', '01', '1e5', 'e', 'E', '\\n', '\\"', '\\u00',
        '\\u', '\\\\', '\\/', '\\', '","', '":{"', '":[', '":["', ', "', ',\n', ',\n  "',
        '"\n', '}\n', ' }', ' ]', '{}', '[]', '{"a', 'name', '"name', '"name"', 'id', '"id":',
        'total', '"total": ', 'items', ' items', 'value', 'USD', 'EUR', 'Acme', ' Corp', 'Inc.',
        'abc', 'xyz', ' the', 'The', 'Hello', ' world', '@', '.com', 'user', 'é', 'ü', '日本',
        '中', 'été', 'T12', ':00', 'Z', '+05', '-', '+', 'a-b', 'ab"', 'x"}', '\t',
        '\r\n', '"a"', '"b"', '"c"', 'aa', 'bb', '[1', ',2', ']}', '"x":1', '1,', '2]',
        'abcdefghijklmnop', ' the quick brown fox', '-' * 16, '=' * 24, ' ' * 31, 'é' * 17,
        'a' * 18 + '"', 'longer than fifteen',
    ]]
    toks += [b"\xe6\x97", b"\xa5", b"\xc3", b"\xa9", b"\xf0\x9f", b"\x98\x80", b"\xed\xa0\x80",
             b"\xc0\xaf", b"\x7f", b"\x01", b"a\x00b"]
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- .,:;!?'\"{}[]\\/@#$%"
    while len(toks) < 1400:
        n = rng.randint(2, 9)
        w = "".join(rng.choice(letters) for _ in range(n))
        toks.append(w.encode())
    toks.append(b"")                      # an empty (unused) entry
    toks.append(b"x" * 300)               # longer than a token may be
    toks += [b"<|fim_x|>", b"<think>", b"</think>", b"<|im_start|>", b"<|endoftext|>", b"<|im_end|>"]
    n = len(toks)
    eos1, eos2 = n - 1, n - 2
    extra = [n - 3, n - 5, n - 4, n - 3]
    return R.Vocab(toks, n, eos1, eos2, extra), extra


def vocab_from_model(path):
    """token bytes of a .gguf file, the engine's way (scripts/gguf_to_asmbin.py)"""
    import gguf_to_asmbin as G
    g = G.GGUF(path)
    tokens = g.kv["tokenizer.ggml.tokens"]
    types = g.kv["tokenizer.ggml.token_type"]
    u2b = {v: k for k, v in G.bytes_to_unicode().items()}
    toks = []
    for t, ty in zip(tokens, types):
        if ty == G.TOK_NORMAL:
            toks.append(bytes(u2b[ch] for ch in t.decode()))
        elif ty == G.TOK_UNUSED:
            toks.append(b"")
        else:
            toks.append(bytes(t))
    ids = {t: i for i, t in enumerate(toks)}
    eos = [ids.get(b"<|im_end|>", len(toks) - 1), ids.get(b"<|endoftext|>", len(toks) - 1)]
    return R.Vocab(toks, len(toks), eos[0], eos[1], [eos[0]] * 4), [eos[0]] * 4


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------
VALID = [
    {"type": "object", "properties": {"name": {"type": "string"}, "total": {"type": "number"}},
     "required": ["name", "total"], "additionalProperties": False},
    {"type": "object", "properties": {"a": {"type": "integer", "minimum": 3, "maximum": 250},
                                      "b": {"type": "string", "pattern": "^\\d{4}-\\d{2}$"},
                                      "c": {"enum": ["x", "yy", 1, 12, True, None]}},
     "required": ["a", "c"]},
    {"type": "array", "items": {"type": ["string", "null"], "maxLength": 3}, "minItems": 1, "maxItems": 3},
    {"type": "object", "properties": {"id": {"type": "string", "format": "uuid"},
                                      "when": {"type": "string", "format": "date"},
                                      "at": {"type": "string", "format": "date-time"},
                                      "t": {"type": "string", "format": "time"},
                                      "mail": {"type": "string", "format": "email"}},
     "required": ["id", "when"]},
    {"type": "object", "properties": {"price": {"type": "number", "exclusiveMinimum": 0, "maximum": 99.5},
                                      "qty": {"type": "integer", "minimum": -5, "exclusiveMaximum": 7},
                                      "neg": {"type": "number", "maximum": -0.25},
                                      "big": {"type": "integer", "minimum": 1e3}},
     "required": ["price", "qty", "neg"]},
    {"$defs": {"node": {"type": "object", "properties": {
        "v": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}},
        "required": ["v", "next"], "additionalProperties": False}}, "$ref": "#/$defs/node"},
    {"definitions": {"item": {"type": "object", "properties": {"sku": {"type": "string", "minLength": 2},
                                                               "n": {"type": "integer"}},
                              "required": ["sku"]}},
     "type": "object", "properties": {"items": {"type": "array", "items": {"$ref": "#/definitions/item"}},
                                      "note": {"type": "string", "maxLength": 5}},
     "required": ["items"]},
    {"type": "object"},
    {},
    {"type": "object", "properties": {}, "additionalProperties": False},
    {"type": "object", "properties": {"meta": {"type": "object"}, "tags": {"type": "array"},
                                      "flag": {"type": "boolean"}, "nothing": {"type": "null"}},
     "required": ["meta", "flag"]},
    {"type": "string", "pattern": "a(b|c)+d"},
    {"type": "string", "pattern": "^[A-Z]{2,3}[^\\s\"]?\\.?$"},
    {"type": "string", "pattern": "^(?:x|yz)*$", "minLength": 1, "maxLength": 6},
    {"type": "object", "properties": {"s": {"type": "string", "maxLength": 20},
                                      "t": {"type": "string", "minLength": 2, "maxLength": 40}},
     "required": ["s", "t"]},
    {"type": "number", "minimum": 0, "maximum": 10},
    {"type": "integer"},
    {"enum": ["red", "green", "blue", "gr"]},
    {"const": "fixed"},
    {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]},
    {"oneOf": [{"type": "object", "properties": {"k": {"const": 1}}, "required": ["k"]}, {"type": "array"}]},
    {"allOf": [{"type": "object", "properties": {"z": {"type": "string"}}, "required": ["z"]}],
     "description": "one schema"},
    {"type": "object", "properties": {"invoice_number": {"type": "string"}, "date": {"type": "string", "format": "date"},
                                      "vendor": {"type": "object", "properties": {"name": {"type": "string"},
                                                                                 "tax_id": {"type": ["string", "null"]}},
                                                 "required": ["name", "tax_id"], "additionalProperties": False},
                                      "lines": {"type": "array", "items": {
                                          "type": "object", "properties": {"description": {"type": "string"},
                                                                           "quantity": {"type": "number", "minimum": 0},
                                                                           "unit_price": {"type": "number"},
                                                                           "amount": {"type": "number"}},
                                          "required": ["description", "quantity", "unit_price", "amount"],
                                          "additionalProperties": False}, "maxItems": 4},
                                      "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                                      "total": {"type": "number"}},
     "required": ["invoice_number", "date", "vendor", "lines", "currency", "total"], "additionalProperties": False},
    {"type": "object", "properties": {"opt1": {"type": "string"}, "req": {"type": "integer"}, "opt2": {"type": "boolean"},
                                      "opt3": {"type": "null"}}, "required": ["req"]},
    {"type": "object", "properties": {"esc\\\"aped": {"type": "string"}, "\\u00e9": {"type": "integer"}}},
    # limits: empty groups repeated (no positions), 32 groups deep, the widest
    # pattern states, schemas 41 deep across $ref
    {"type": "string", "pattern": "^(?:(?:(?:(?:){7}){9}){1000}|x)y{2}$"},   # (Python's re: small counts)
    {"type": "string", "pattern": "^" + "(" * 32 + "a|b" + ")" * 32 + "$"},
    {"type": "string", "pattern": "^(?:" + "|".join(["."] * 20 + ["[a-f]"] * 20 + ["\\d"] * 21) + ")*$",
     "maxLength": 12},
    {"type": "string", "pattern": "(?:a|b|\\D|[^x])+z", "maxLength": 9},
    {"type": "string", "pattern": "[0-9]{4}$", "maxLength": 6},
    {"type": "string", "pattern": "^(ab)+$", "minLength": 21, "maxLength": 23},
    {"type": "string", "pattern": "^$", "maxLength": 5},
    {"type": "string", "format": "email", "maxLength": 12},
    {"$defs": dict(("d%d" % i, {"type": "array", "items": {"$ref": "#/$defs/d%d" % (i + 1)}, "maxItems": 2})
                   for i in range(20)) | {"d20": {"type": "integer"}}, "$ref": "#/$defs/d0"},
    # "enum" and "const" beside other keywords: what those rule out is no value
    {"type": "string", "enum": ["x", None, 1, "\u00e9\"", True]}, {"type": ["integer", "null"], "enum": ["a", 1, 1.5, None, 2.0, False]}, {"enum": ["ab", "abc", "b", 7, None], "maxLength": 2, "minimum": 9},
    {"type": "string", "enum": ["2020-01-01", "x"], "format": "date"}, {"type": "number", "enum": [1, 2.5, -3, 1000], "exclusiveMinimum": 1, "maximum": 100}, {"type": "boolean", "enum": [True, "true"]},
    # limits without a "type" hold for the values that they concern
    {"pattern": "^x+$"}, {"minimum": 5}, {"maxLength": 1, "maxItems": 1}, {"additionalProperties": False}, {"type": "array", "items": {"minLength": 2, "exclusiveMaximum": 0}, "maxItems": 3},
    # maps
    {"type": "object", "additionalProperties": {"type": "integer"}}, {"additionalProperties": {"enum": ["a", "b"]}},
    {"type": "object", "properties": {"m": {"type": "object", "additionalProperties": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "boolean"}}}}}, "required": ["m"]},
    {"$defs": {"t": {"type": "object", "additionalProperties": {"$ref": "#/$defs/t"}}}, "$ref": "#/$defs/t"},
    {"type": "object", "additionalProperties": {"$ref": "#/$defs/e"}, "$defs": {"e": {"type": "array", "items": {"$ref": "#/$defs/e"}, "minItems": 1}}},
]

INVALID = [
    # not UTF-8, so not JSON: first bytes without the rest, a rest without a first byte, longer than need be, halves of a pair, beyond the last
    b'{"properties":{"\xe0":{"title":"\xf0b==}Z"},"\xe0":{"title":"\xf0"}}}', b'{"properties":{"\xc3\\\\\x9b":{},"\xc3\\\\\x9b":{}}}', b'{"title": "\xc3"}', b'{"title": "\xe2\x82"}', b'{"title": "\x80"}',
    b'{"title": "\xc0\x80"}', b'{"title": "\xe0\x9f\xbf"}', b'{"title": "\xed\xa0\x80"}', b'{"title": "\xf4\x90\x80\x80"}', b'{"title": "\xf5\x80\x80\x80"}', b'{"enum": ["\xff"]}', b'{"title": "\xf0\x9f\x98',
    b'{"type": "integer", "enum": ["high"]}', b'{"type": "string", "maxLength": 2, "const": "toolong"}', b'{"type": "integer", "enum": [1.5, 12e-1, "1"]}', b'{"enum": [1], "type": "int"}', b'{"const": 1, "type": []}',
    b'{"required": ["z"]}', b'{"uniqueItems": true}', b'{"enum": ["a"], "pattern": "("}', b'{"type": "object", "additionalProperties": {"type": "x"}}',
    b'{"properties": {"a": {"type": "integer"}, "a": {"type": "string"}}}', b'{"properties": {"a": {}, "b": {}, "\\u0061": {}}}', b'{"properties": {"\xf0\x9f\x98\x80\\n": {}, "\\ud83d\\uDE00\\u000a": {}}}',
    b'{"properties": {"\\ud83d": {}, "\\uD83D": {}}}', b'{"properties": {"\\/": {}, "/": {}}}', b'{"type": "array", "items": {"type": "x"}, "minItems": 2, "maxItems": 1}',
    b'{"type": "object", "allOf": [{}]}',
    b'{"not": {}}',
    b'{"type": "strin"}',
    b'{"type": 7}',
    b'{"type": []}',
    b'{"properties": {"a": {"type": "string"}}, "additionalProperties": true}',
    b'{"properties": {"a": {"type": "string"}}, "additionalProperties": {"type": "string"}}',
    b'{"properties": {"a": {"type": "string"}}, "required": ["b"]}',
    b'{"properties": {"a": {"$ref": "#"}}, "required": ["a"]}',             # no value ends
    b'{"$ref": "#/$defs/a", "$defs": {"a": {"type": "array", "items": {"$ref": "#/$defs/a"}, "minItems": 1}}}',
    b'{"properties": {"a": {"type": "string"}}, "required": "a"}',
    b'{"anyOf": [{"type": "string"}, {"enum": ["x"]}]}',
    b'{"anyOf": []}',
    b'{"anyOf": [{"type": "object"}, {"type": "object", "properties": {"a": {}}}]}',
    b'{"anyOf": [{}], "type": "string"}',
    b'{"type": ["number", "integer"]}',
    b'{"enum": []}',
    b'{"enum": [{"a": 1}]}',
    b'{"const": [1]}',
    b'{"enum": [1], "const": 1}',
    b'{"type": "string", "pattern": "a{2"}',
    b'{"type": "string", "pattern": "(?=x)"}',
    b'{"type": "string", "pattern": "\\\\1"}',
    b'{"type": "string", "pattern": "[z-a]"}',
    b'{"type": "string", "pattern": "a$b"}',
    b'{"type": "string", "pattern": "' + b"a" * 70 + b'"}',
    b'{"type": "string", "pattern": "\\\\n"}',
    b'{"type": "string", "pattern": "\\u00e9"}',
    b'{"type": "string", "pattern": "x", "format": "date"}',
    b'{"type": "string", "format": "hostname"}',
    b'{"type": "string", "format": "date", "maxLength": 9}',
    b'{"properties": {"a": {"type": "string", "pattern": "^a{3}$", "minLength": 4}}}',
    b'{"type": "string", "pattern": "^(ab)+$", "minLength": 301, "maxLength": 301}',
    b'{"type": "string", "pattern": "^$", "minLength": 1}',
    b'{"type": "string", "pattern": "a", "maxLength": 0}',
    b'{"type": "string", "pattern": "^((a{7})+|(b{9})+|(c{11})+|(d{13})+)$", "minLength": 1000, "maxLength": 1000}',
    b'{"type": "string", "minLength": 5, "maxLength": 2}',
    b'{"type": "string", "minLength": -1}',
    b'{"type": "string", "maxLength": 1.5}',
    b'{"type": "array", "minItems": 3, "maxItems": 1}',
    b'{"type": "array", "items": [{"type": "string"}]}',
    b'{"type": "array", "uniqueItems": true}',
    b'{"type": "array", "prefixItems": []}',
    b'{"type": "number", "minimum": "1"}',
    b'{"type": "number", "minimum": 5, "maximum": 4}',
    b'{"type": "integer", "minimum": 1.5, "maximum": 1.9}',
    b'{"type": "number", "multipleOf": 2}',
    b'{"type": "number", "minimum": 1e1000}',
    b'{"type": "number", "minimum": 1234567890123456789}',
    b'{"type": "number", "exclusiveMinimum": "x"}',
    b'{"$ref": "#/$defs/missing"}',
    b'{"$ref": "http://example.com/s.json"}',
    b'{"$ref": 5}',
    b'{"$ref": "#/$defs/a", "type": "object", "$defs": {"a": {}}}',
    b'{"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}',
    # the same as a branch of anyOf, whose first byte is asked for while it compiles
    b'{"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}], "$defs": {"a": {"$ref": "#/$defs/a"}}}',
    b'{"oneOf": [{"$ref": "#/$defs/a"}, {"type": "null"}], '
    b'"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}',
    b'{"anyOf": [{"$ref": "#/$defs/a"}], "$defs": {"a": {"$ref": "#/$defs/a"}}}',
    b'{"$defs": 3}',
    b'{"properties": {"a": {"properties": {"b": {"type": "frob"}}}}}',
    b'{"properties": {"a": {"items": {"anyOf": [{"type": "string"}, {"type": "wat"}]}}}}',
    b'true',
    b'[]',
    b'{"type": "object",}',
    b'{"type": "object"} x',
    b'{"type": "\\x"}',
    b'{"a": 01}',
    b'',
    b'{"properties": {"a": {"type": "string"}}, "unevaluatedProperties": false}',
    b'[' * 40 + b']' * 40,
    b'{"properties":' * 20 + b'{}' + b'}' * 20,
    b'{"type": "string", "pattern": "' + b"(" * 33 + b"a" + b")" * 33 + b'"}',
    b'{"type": "string", "pattern": "' + b"(?:" * 3000 + b")" * 3000 + b'"}',
    b'{"$defs": {' + b", ".join(b'"%d": {"items": {"$ref": "#/$defs/%d"}}' % (i, i + 1) for i in range(40))
    + b', "40": {"type": "frob"}}, "$ref": "#/$defs/0"}',
    b'{"$defs": {' + b", ".join(b'"%d": {"items": {"$ref": "#/$defs/%d"}}' % (i, i + 1) for i in range(30))
    + b', "30": {"type": "frob"}}, "$ref": "#/$defs/0"}',
    json.dumps({"type": "object", "properties": dict(
        [("p%d" % i, {"type": "string", "format": "date"}) for i in range(63)]
        + [("n", {"properties": {"a": {"type": "string", "pattern": "^a"}, "b": {"type": "string", "pattern": "^b"}}})])}).encode(),
]


def schema_bytes(s):
    return json.dumps(s).encode() if not isinstance(s, (bytes, bytearray)) else bytes(s)


# ---------------------------------------------------------------------------
# a validator of the supported subset (independent of the matcher)
# ---------------------------------------------------------------------------
FMT_RE = {k.decode(): v.decode() for k, v in R.FORMATS.items()}


def validate(v, s, root):
    if "$ref" in s:
        r = s["$ref"]
        if r == "#":
            return validate(v, root, root)
        kind, name = r[2:].split("/", 1)
        return validate(v, root[kind][name], root)
    if "allOf" in s:
        return validate(v, s["allOf"][0], root)
    for k in ("anyOf", "oneOf"):
        if k in s:
            return any(validate(v, b, root) for b in s[k])
    if "enum" in s and not any(v == e and type(v) is type(e) for e in s["enum"]) or "const" in s and not (v == s["const"] and type(v) is type(s["const"])):
        return False
    t = s.get("type")
    if t is None:
        t = "object" if "properties" in s else "array" if "items" in s else ["object", "array", "string", "number", "boolean", "null"]
    ts = t if isinstance(t, list) else [t]
    return any(validate_t(v, x, s, root) for x in ts)


def validate_t(v, t, s, root):
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = s.get("properties") or {}
        if not props:
            more = s.get("additionalProperties", True)
            return v == {} if more is False else more is True or all(validate(x, more, root) for x in v.values())
        for k in s.get("required", []):
            if k not in v:
                return False
        order = [k for k in props]
        last = -1
        for k, x in v.items():
            if k not in props:
                return False
            if order.index(k) <= last:
                return False
            last = order.index(k)
            if not validate(x, props[k], root):
                return False
        return True
    if t == "array":
        if not isinstance(v, list):
            return False
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 40):
            return False
        return all(validate(x, s.get("items", {}), root) for x in v)
    if t == "string":
        if not isinstance(v, str):
            return False
        n = len(v)
        if any(0xD800 <= ord(c) < 0xE000 for c in v):
            return False
        if n < s.get("minLength", 0) or n > s.get("maxLength", 1 << 40):
            return False
        p = s.get("pattern")
        if p is None and "format" in s:
            p = FMT_RE[s["format"]]
        if p is not None and not re.search(p, v, re.ASCII):
            return False
        return True
    if t in ("number", "integer"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if t == "integer" and v != int(v):      # (2.0 is one)
            return False
        if "minimum" in s and v < s["minimum"]:
            return False
        if "maximum" in s and v > s["maximum"]:
            return False
        if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in s and v >= s["exclusiveMaximum"]:
            return False
        return True
    if t == "boolean":
        return isinstance(v, bool)
    return v is None


# ---------------------------------------------------------------------------
def bench(args, b):
    """mask times on a real vocabulary: the walk of a typical reply, token by
    token (the longest token the grammar allows next)"""
    import time
    t0 = time.monotonic()
    voc, extra = vocab_from_model(args.vocab_from)
    t1 = time.monotonic()
    if b.vocab(voc, extra) != 0:
        print("FAIL vocab")
        return 1
    t2 = time.monotonic()
    print("vocabulary: %d tokens (read %.0f ms), tables %.1f ms" % (len(voc.toks), (t1 - t0) * 1e3, (t2 - t1) * 1e3))
    import test_structured as S
    byid = {}
    for i, t in enumerate(voc.toks):
        if t and i not in voc.eos and not (t.startswith(b"<|") and t.endswith(b"|>")):
            byid.setdefault(t, i)
    maxlen = max(len(t) for t in byid)
    invoice = {"invoice_number": "INV-20931", "date": "2026-03-14", "vendor": "ACME Industrial Supply Co.",
               "customer": "Northwind Traders", "currency": "USD", "line_items": [
                   {"sku": "BR-220", "description": "Ball bearing 22mm", "quantity": 40, "unit_price": 3.1,
                    "amount": 124.0},
                   {"sku": "HX-018", "description": "Hex bolt M8 (box of 100)", "quantity": 3,
                    "unit_price": 18.5, "amount": 55.5}],
               "subtotal": 262.0, "tax": 22.93, "total": 284.93, "paid": False}
    claim = {"policy_number": "HP-4471902", "claimant": {"name": "Maria Gonzalez", "phone": "415-555-0143"},
             "date_of_loss": "2026-01-22", "peril": "water", "estimated_cost": 7850.0, "deductible": 1000,
             "injuries": False, "summary": "A burst pipe under the kitchen sink flooded the kitchen."}
    for name, kind, schema, value in (("invoice", 2, S.INVOICE_SCHEMA, invoice),
                                      ("claim", 2, S.CLAIM_SCHEMA, claim),
                                      ("json_object", 1, None, invoice)):
        src = schema_bytes(schema) if schema else b""
        err = b.compile(kind, src)
        if err:
            print("FAIL %s refused: %s" % (name, err))
            return 1
        b.reset()
        text = json.dumps(value, indent=2).encode()
        pos, times, instr = 0, {False: [], True: []}, False
        while pos < len(text):
            r = b.req(b"T", struct.pack("<I", args.bench))
            ns = struct.unpack("<Q", r)[0] / args.bench
            times[instr].append(ns)
            for n in range(min(maxlen, len(text) - pos), 0, -1):
                tid = byid.get(text[pos:pos + n])
                if tid is not None and b.check(tid):
                    break
            else:
                print("FAIL %s: no token at %r" % (name, text[pos:pos + 20]))
                return 1
            b.accept(tid)
            for c in text[pos:pos + n]:              # in a string after this token?
                if c == 0x22:
                    instr = not instr
            pos += n
        allt = times[False] + times[True]
        print("%-12s %3d tokens: mask %6.1f us mean, %6.1f us max; structure %6.1f us (%d), in strings %6.1f us (%d)"
              % (name, len(allt), sum(allt) / len(allt) / 1e3, max(allt) / 1e3,
                 sum(times[False]) / max(1, len(times[False])) / 1e3, len(times[False]),
                 sum(times[True]) / max(1, len(times[True])) / 1e3, len(times[True])))
    return 0


def reaches(rx, state, n, mn, mx):
    """can a text of n characters in this state of the pattern still become one of mn to mx that matches?  By its meaning:
    all that can follow, a character at a time."""
    if state == 0:
        if rx.nullable and mn == 0:
            return True
        n, state = 1, rx.first
    for k in range(min(mx - n, max(0, mn - n) + 64) + 1):
        if n + k >= mn and state & rx.last:
            return True
        nxt = 0
        for p in range(rx.npos):
            if state >> p & 1:
                nxt |= rx.follow[p]
        state = nxt
    return False


def pattern_walks(bins, voc, rng, fail, cases):
    """random patterns with minLength and maxLength: refused exactly when no text fits; else no text ends before it does"""
    import re
    import fuzz_jgram
    single = {t[0]: i for i, t in reversed(list(enumerate(voc.toks))) if len(t) == 1 and i in voc.elig_set}
    refused = cut = done = 0
    for case in range(cases):
        fmt = rng.choice(list(R.FORMATS)).decode() if rng.random() < 0.1 else None
        p = fuzz_jgram.rand_pattern(rng) if not fmt else R.FORMATS[fmt.encode()].decode()
        s = {"type": "string", **({"format": fmt} if fmt else {"pattern": p})}
        mn = rng.choice([None, 0, 1, 2, 3, 5, 9, 20, 300])
        mx = rng.choice([None, 0, 1, 2, 3, 4, 6, 8, 10, 25, 300, 5000])
        if mn is not None:
            s["minLength"] = mn
        if mx is not None:
            s["maxLength"] = mx
        src = schema_bytes(s)
        try:
            root, want = R.compile_schema(2, src), None
        except R.SchemaError as e:
            root, want = None, str(e)
        for b in bins:
            got = b.compile(2, src)
            if got != want:
                fail("%s: engine %r, reference %r" % (src, got, want))
                return
        lo, hi = mn or 0, R.NOLIMIT if mx is None else mx
        try:
            rx = R.compile_pattern(p.encode())
        except R.SchemaError:
            continue
        if lo <= hi and "complex" not in (want or "") and (want is None) != reaches(rx, 0, 0, lo, hi):
            fail("%s: %s, and a text that fits %s" % (src, want or "taken", "exists" if want else "doesn't exist"))
            return
        if want:
            refused += "no string" in want
            continue
        m = R.Matcher(root)
        for w in range(2):
            m.reset()
            for b in bins:
                b.reset()
            text = b""
            for step in range(700):
                ids, fin = R.mask_brute(m, voc)
                for b in bins:
                    got, gfin, _ = b.mask(len(voc.toks))
                    if got != ids or gfin != fin:
                        fail("%s after %r: mask differs: extra %s missing %s" % (src, text[-40:], sorted(got - ids)[:8], sorted(ids - got)[:8]))
                        return
                if m.done:
                    break
                if fin or not ids or ids & set(voc.eos):
                    fail("%s: %r can only end there" % (src, text[-80:]))
                    return
                f = m.stack[-1]
                if text and f.b == 0 and f.st == 1:         # each character, by the meaning of the schema
                    for c, tid in single.items():
                        if c == 0x22:
                            ok = f.a >= lo and bool(R.rx_accepts(rx, f.c))
                        elif c < 0x20 or c == 0x5C or c >= 0x80:
                            continue
                        else:
                            nxt = R.rx_step(rx, f.c, c)
                            ok = nxt != 0 and f.a < hi and reaches(rx, nxt, f.a + 1, lo, hi)
                            cut += nxt != 0 and f.a < hi and not ok
                        if ok != (tid in ids):
                            fail("%s: %r, then %r: %s" % (src, text[-80:], chr(c), "refused" if ok else "taken"))
                            return
                quote = single.get(0x22)
                tid = quote if quote in ids and rng.random() < 0.3 else rng.choice(sorted(ids))
                R.accept_token(m, voc, tid)
                text += voc.toks[tid]
                for b in bins:
                    if b.accept(tid) != 0:
                        fail("%s: accept %d refused" % (src, tid))
                        return
            if m.done:
                v = json.loads(text.decode("utf-8"))
                if not validate(v, s, s):
                    fail("%s: %r doesn't fit" % (src, v))
                    return
                done += 1
    print("ok   patterns with lengths: %d (%d that no string fits, %d characters held back), %d texts written" % (cases, refused, cut, done))


def enum_cases(bins, rng, fail, cases):
    """"enum" beside random keywords: exactly those of its values stay that the rest of the schema allows, by a reading of our own"""
    kept = none = refused = 0
    for case in range(cases):
        nums = ["0", "-0", "1", "1.0", "-1.50", "10e-1", "1E2", "1.25e1", "125e-1", "0.000001", "12.5", "100", "2e0", "0.0e5", "-7", "1200e-2", "3.10e1"]
        vals = rng.sample(nums + ['"a"', '"ab"', '"b c"', '"\\u0061"', '"a\\"b"', '""', "true", "false", "null"], rng.randint(1, 6))
        beside = {}
        if rng.random() < 0.7:
            beside["type"] = rng.choice([rng.choice(["string", "number", "integer", "boolean", "null", "object"]), rng.sample(["string", "number", "boolean", "null", "array"], 2), ["integer", "string"]])
        for k, v in (("maxLength", rng.randint(0, 3)), ("minLength", rng.randint(0, 2)), ("pattern", "^a"), ("minimum", rng.choice([-1, 0, 1, 12.5])), ("exclusiveMaximum", rng.choice([1, 13, 100]))):
            if rng.random() < 0.25:
                beside[k] = v
        if beside.get("minLength", 0) > beside.get("maxLength", 9) or beside.get("minimum", -9) >= beside.get("exclusiveMaximum", 999):
            continue
        src = ('{"enum": [' + ", ".join(vals) + "]" + "".join(", %s: %s" % (json.dumps(k), json.dumps(v)) for k, v in beside.items()) + "}").encode()
        limits = "minimum" in beside or "exclusiveMaximum" in beside

        def stays(t):
            v = json.loads(t)
            ts = beside.get("type", ["string", "number", "boolean", "null"])
            ts = ts if type(ts) is list else [ts]
            if type(v) in (int, float):
                return ("number" in ts or "integer" in ts and v == int(v)) and (not limits or validate_t(v, "number", beside, beside))
            if type(v) is str:
                return "string" in ts and validate_t(v, "string", beside, beside)
            return ("null" if v is None else "boolean") in ts
        want = sorted({t.encode() for t in vals if stays(t)})
        ts = beside.get("type", ["string", "number", "integer"])    # beside limits, a number with an exponent and an escape by a pattern are refused
        odd = any("e" in t.lower() and limits and ("number" in ts or "integer" in ts and json.loads(t) == int(json.loads(t))) if t[0] in "-0123456789" else
                  "\\" in t and "pattern" in beside and "string" in ts for t in vals)
        try:
            got = sorted(set(R.compile_schema(2, src).lits))
        except R.SchemaError as e:
            got, msg = [], str(e)
            if odd and "be checked" in msg:
                refused += 1
                if not all(b.compile(2, src) == msg for b in bins):
                    fail("%s: the engine doesn't say: %s" % (src, msg))
                    return
                continue
            if "is allowed by" not in msg and "no string of" not in msg:
                fail("%s: %s" % (src, msg))
                return
            if "no string of" in msg:
                continue
        if got != want:
            fail("%s: %s stay, and should %s" % (src, got, want))
            return
        kept, none = kept + bool(want), none + (not want)
        for b in bins:
            if (b.compile(2, src) is None) != bool(want):
                fail("%s: the engine disagrees" % src)
                return
            for t in vals if want else ():
                b.reset()
                n, done, fin = b.feed(t.encode())
                if (n == len(t) and bool(done or fin)) != (t.encode() in want):
                    fail("%s: %s" % (src, t))
                    return
    print("ok   \"enum\" beside other keywords: %d schemas, %d without a value left, %d with one that can't be checked" % (kept + none, none, refused))


def halves(bins, rng, fail, cases):
    """texts with escapes at random: taken exactly when a strict reader of JSON takes them and their length in characters fits"""
    src = b'{"type": "string", "minLength": 1, "maxLength": 3}'
    m = R.Matcher(R.compile_schema(2, src))
    for b in bins:
        b.compile(2, src)
    good = 0
    for case in range(cases):
        t = "".join(rng.choice(["\\ud83d", "\\uDE00", "\\uD83D\\ude42", "\\udbff\\udfff", "a", "\\n", "\\ud7ff", "\\ue000", "\\u00e9", "\U0001f642", "\\uD800\\uD800", "\\udc00"])
                    for _ in range(rng.randint(0, 4)))
        v = json.loads('"' + t + '"')
        want = 1 <= len(v) <= 3 and not any(0xD800 <= ord(c) < 0xE000 for c in v)
        good += want
        t = ('"' + t + '"').encode()
        m.reset()
        if (m.feed_bytes(t) == len(t) and m.done) != want:
            fail("%s: %s by the reference" % (t, "refused" if want else "taken"))
            return
        for b in bins:
            b.reset()
            n, done, _ = b.feed(t)
            if (n == len(t) and bool(done)) != want:
                fail("%s: %s" % (t, "refused" if want else "taken"))
                return
    print("ok   escapes: %d texts, %d of them good" % (cases, good))


def names_twice(bins, rng, fail, cases):
    """names of random bytes: refused when Python's json refuses the text, or reads two of them as one"""
    bad = twice = 0
    parts = [b"a", b"b", b"\\u0061", b"\\\\", b"\\n", b"\\u000a", b"\xc3\xa9", b"\\u00e9", b"\xf0\x9f\x98\x80", b"\\ud83d\\ude00", b"\\ud83d", b"\xe6\x9d\xb1", b"\xc3", b"\xe0", b"\xf0\x9f", b"\x9b", b"\xff"]
    for case in range(cases):
        good = parts[:12] if rng.random() < 0.7 else parts
        names = [b"".join(rng.choice(good) for _ in range(rng.randint(0, 3))) for _ in range(rng.randint(1, 5))]
        src = b'{"properties": {' + b", ".join(b'"' + n + b'": {"title": "' + rng.choice(good) + b'"}' for n in names) + b"}}"
        try:
            pairs = json.loads(src.decode("utf-8"), object_pairs_hook=lambda p: p)[0][1]
            want = "twice" if len({k for k, _ in pairs}) < len(pairs) else None
        except ValueError:
            want = "not valid JSON"
        bad, twice = bad + (want == "not valid JSON"), twice + (want == "twice")
        try:
            got = [(R.compile_schema(2, src), None)[1]]
        except R.SchemaError as e:
            got = [str(e)]
        got += [b.compile(2, src) for b in bins]
        if len(set(got)) > 1 or (got[0] or "").endswith(want or "") is False or (want is None) != (got[0] is None):
            fail("%s: %s, and it is %s" % (src, got, want))
            return
    print("ok   names: %d schemas, %d of them no JSON, %d with a name twice" % (cases, bad, twice))


def shallowest(s, root):
    """the fewest levels that a value of the schema nests, by the meaning of the schema; None: more than MAX_DEPTH, or no end"""
    known = {}

    def can(s, k):
        if k == 0:
            return False
        key = id(s), k
        if key not in known:
            known[key] = False                  # (a reference that leads back here without a level is no way to end)
            if "$ref" in s:
                known[key] = can(root["$defs"][s["$ref"][8:]] if s["$ref"] != "#" else root, k)
            elif "anyOf" in s:
                known[key] = any(can(b, k) for b in s["anyOf"])
            elif s["type"] == "object":
                known[key] = all(can(s["properties"][r], k - 1) for r in s.get("required", []))
            elif s["type"] == "array":
                known[key] = s.get("minItems", 0) == 0 or can(s["items"], k - 1)
            else:
                known[key] = True
        return known[key]
    return next((k for k in range(1, R.MAX_DEPTH + 1) if can(s, k)), None)


def deep_schema(rng):
    """definitions that lead to each other, more or less often without a way out"""
    names = ["a", "b", "c", "d"][:rng.randint(1, 4)]
    way = rng.choice([0.2, 0.5, 0.8])           # how often something need not be there

    def ref():
        return {"$ref": "#/$defs/" + rng.choice(names)}

    def boxes(s, k):
        for _ in range(k):
            s = {"type": "array", "items": s, "minItems": 1, "maxItems": 1}
        return s

    def value(depth):
        k = rng.random()
        if k < 0.35:
            return ref()
        if k < 0.5 or depth > 3:
            return {"type": rng.choice(["boolean", "null", "string", "integer"]), **({} if k > 0.1 else {"description": "x"})}
        if k < 0.6:
            return boxes(ref(), rng.randint(1, 20))
        if k < 0.75:
            return {"anyOf": rng.sample([{"type": "null"}, {"type": "boolean"}, {"type": "string"}, thing(depth + 1, "object"), thing(depth + 1, "array")], rng.randint(2, 3))}
        return thing(depth + 1)

    def thing(depth, t=None):
        if (t or rng.choice(["object", "array"])) == "object":
            props = {n: value(depth) for n in rng.sample(["k", "key", "v", "next", "w"], rng.randint(1, 4))}
            return {"type": "object", "properties": props, "required": [n for n in props if rng.random() > way]}
        if not t and rng.random() < 0.2:
            return {"type": "object", "additionalProperties": value(depth)}
        s = {"type": "array", "items": value(depth)}
        if rng.random() > way:
            s["minItems"] = rng.randint(1, 2)
        if rng.random() < 0.7:
            s["maxItems"] = rng.randint(s.get("minItems", 0), 3)
        return s
    defs = {n: thing(0) for n in names}
    if rng.random() < 0.3:                      # a value that ends just at the limit, or just beyond it
        defs["y"] = boxes({"type": "null"}, rng.randint(25, 28))
        defs["z"] = boxes({"$ref": "#/$defs/y"}, rng.randint(18, 26))
        defs[names[0]] = {"type": "object", "properties": {"z": {"$ref": "#/$defs/z"}, "v": boxes({"$ref": "#/$defs/z"}, rng.randint(5, 20)), "w": defs[names[0]]},
                          "required": rng.sample(["z", "v", "w"], rng.randint(0, 3))}
    return {"$defs": defs, **(ref() if rng.random() < 0.7 else thing(0))}


def deep_walks(bins, voc, rng, fail, cases):
    """schemas that lead back to themselves: refused exactly when no value ends within MAX_DEPTH levels, and a value that
    goes as deep as it may comes to its end from everywhere"""
    refused = done = deepest = held = 0
    for case in range(cases):
        s = deep_schema(rng)
        src = schema_bytes(s)
        try:
            root, want = R.compile_schema(2, src), None
        except R.SchemaError as e:
            root, want = None, str(e)
        for b in bins:
            got = b.compile(2, src)
            if got != want:
                fail("%s: engine %r, reference %r" % (src, got, want))
                return
        if want and "levels" not in want:
            continue
        k = shallowest(s, s)
        if (R.need(root) if root else None) != k:
            fail("%s: %s, and its shallowest value has %s levels" % (src, want or "%d levels" % R.need(root), k))
            return
        if want:
            refused += 1
            continue
        m = R.Matcher(root)
        for w in range(2):
            m.reset()
            for b in bins:
                b.reset()
            text, turn, masks = b"", rng.choice([20, 200, 600]), 0
            while not m.done and len(text) < 6000:
                may = []
                for c in range(0x21, 0x7F):
                    z = m.snapshot()
                    if m.feed(c):
                        may.append((len(m.stack), c))
                    m.restore(z)
                if not may:
                    fail("%s: nothing may follow %r" % (src, text[-80:]))
                    return
                if (len(m.stack) >= R.MAX_DEPTH - 2 or rng.random() < 0.02) and masks < 12:
                    masks += 1
                    ids, fin = R.mask_brute(m, voc)
                    for b in bins:
                        got, gfin, _ = b.mask(len(voc.toks))
                        if got != ids or gfin != fin:
                            fail("%s after %r: mask differs: extra %s missing %s" % (src, text[-40:], sorted(got - ids)[:8], sorted(ids - got)[:8]))
                            return
                deepest = max(deepest, len(m.stack))
                held += len(m.stack) >= R.MAX_DEPTH - 2
                if len(text) < turn:            # down: what opens, or a name; seldom the end of something
                    good = [c for d, c in may if c in b"{[" or d > len(m.stack)] or [c for d, c in may if c not in b"]}"]
                    if rng.random() < 0.1:
                        good = []
                else:                           # and out again
                    good = [c for d, c in may if d < len(m.stack)] or [c for d, c in may if c in b'"tfn0']
                c = bytes([rng.choice(good or [c for d, c in may])])
                m.feed(c[0])
                text += c
                for b in bins:
                    if b.feed(c) != (1, int(m.done), int(m.can_finish())):
                        fail("%s: %r, then %r: the engine doesn't follow" % (src, text[-80:], c))
                        return
            if m.done:
                v = json.loads(text.decode("utf-8"))
                if not validate(v, s, s):
                    fail("%s: %r doesn't fit" % (src, text[:200]))
                    return
                done += 1
    print("ok   recursion: %d schemas (%d without an end), %d texts written, down to level %d, %d steps at the last three" % (cases, refused, done, deepest, held))


def few_steps(b):
    """The compiler counts its steps: what would loop for ever, and what takes
    more than the limit, is refused, and the next schema compiles."""
    voc, extra = synth_vocab(random.Random(1))
    signal.alarm(60)                        # (a loop without a limit fails here)
    fails = int(b.vocab(voc, extra) != 0)
    small = schema_bytes({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]})
    many = schema_bytes({"type": "object", "properties": dict(
        ("p%d" % i, {"type": "object", "properties": dict(("q%d" % j, {"type": "string"}) for j in range(20))})
        for i in range(20))})
    for name, src, want in (
            ("small", small, None),
            ("a loop of one", b'{"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}], "$defs": {"a": {"$ref": "#/$defs/a"}}}',
             "schema too complex"),
            ("small", small, None),
            ("a loop of two", b'{"oneOf": [{"$ref": "#/$defs/a"}, {"type": "null"}], '
             b'"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}',
             "schema too complex"),
            ("too many steps", many, "schema too complex"),
            ("too many copies", schema_bytes({"type": "string", "pattern": "(" * 20 + "a" + ")" * 20 + "{60}"}),
             "schema too complex"),
            ("small", small, None)):
        got = b.compile(2, src)
        print("%s few steps, %s: %s" % ("ok  " if got == want else "FAIL", name, got or "compiled"))
        fails += got != want
    b.close()
    print("%d failures" % fails)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="test binary (repeat for each)")
    ap.add_argument("--run", action="append", default=[], help="runner for the matching --bin ('' = none)")
    ap.add_argument("--walks", type=int, default=6, help="random walks per schema")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--patterns", type=int, default=0, help="only so many random patterns with lengths")
    ap.add_argument("--deep", type=int, default=0, help="only so many random schemas that lead back to themselves")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vocab-from", default="", help="a .gguf file: its vocabulary instead of the synthetic one")
    ap.add_argument("--bench", type=int, default=0, help="time the mask (N repeats per step) on --vocab-from")
    ap.add_argument("--few-steps", action="store_true",
                    help="a build with MAX_STEPS=1000 and no limit on references (make test-jgram-x86)")
    args = ap.parse_args()
    if args.few_steps:
        run = args.run[0] if args.run else ""
        sys.exit(few_steps(Bin(run.split() + [args.bin[0]])))
    if args.bench:
        if not args.vocab_from:
            ap.error("--bench needs --vocab-from")
        run = args.run[0] if args.run else ""
        b = Bin(run.split() + [args.bin[0]] if run else [args.bin[0]])
        rc = bench(args, b)
        b.close()
        sys.exit(rc)

    rng = random.Random(args.seed)
    voc, extra = vocab_from_model(args.vocab_from) if args.vocab_from else synth_vocab(rng)
    bins = []
    for i, b in enumerate(args.bin):
        run = args.run[i] if i < len(args.run) else ""
        bins.append(Bin(run.split() + [b] if run else [b]))
    fails = 0

    def fail(msg):
        nonlocal fails
        fails += 1
        print("FAIL " + msg)

    for b in bins:
        if b.vocab(voc, extra) != 0:
            fail("vocab")
    # vocabulary: eligible ids as the reference counts them (the empty mask
    # of a dead grammar would hide nothing: check via a json_object mask)
    # ---- compile errors ----
    nerr = 0
    for src in INVALID:
        try:
            R.compile_schema(2, src)
            want = None
        except R.SchemaError as e:
            want = str(e)
        got = [b.compile(2, src) for b in bins]
        for g in got:
            if g != want:
                fail("schema %r: engine %r, reference %r" % (src[:80], g, want))
        if want is not None:
            nerr += 1
    print("ok   %d refused schemas, messages equal" % nerr)
    big = b'{"type": "string", "description": "' + b"x" * 16400 + b'"}'
    for b in bins:
        if b.compile(2, big) != "schema too large (at most 16384 bytes)":
            fail("schema over 16384 bytes")

    if args.patterns or args.deep:
        if args.patterns:
            pattern_walks(bins, voc, random.Random(args.seed), fail, args.patterns)
        if args.deep:
            deep_walks(bins, voc, random.Random(args.seed), fail, args.deep)
        for b in bins:
            b.close()
        print("%d failures" % fails)
        return 1 if fails else 0
    # ---- texts and walks ----
    schemas = [(2, schema_bytes(s), s) for s in VALID] + [(1, b"", {"type": "object"})]
    for kind, src, sobj in schemas:
        try:
            root = R.compile_schema(kind, src)
        except R.SchemaError as e:
            fail("valid schema refused by the reference: %s: %s" % (src[:80], e))
            continue
        for b in bins:
            g = b.compile(kind, src)
            if g is not None:
                fail("schema %r refused: %s" % (src[:80], g))
        m = R.Matcher(root)
        # random walks
        for w in range(args.walks):
            m.reset()
            for b in bins:
                b.reset()
            text = b""
            steps = 0
            raw0 = None
            while steps < args.steps:
                want, wfin = R.mask_brute(m, voc)
                if not wfin and not m.done and want <= set(voc.eos):
                    fail("%s: nothing may follow %r" % (src[:80], text[-60:]))
                answers = []
                for b in bins:
                    ids, fin, raw = b.mask(len(voc.toks))
                    answers.append(raw)
                    if ids != want or fin != wfin:
                        fail("%s walk %d step %d after %r: mask differs: extra %s missing %s fin %d/%d" % (
                            src[:60], w, steps, text[-40:], sorted(ids - want)[:10], sorted(want - ids)[:10], fin, wfin))
                        steps = args.steps
                        break
                if len(set(answers)) > 1:
                    fail("binaries disagree on a mask")
                if steps >= args.steps:
                    break
                # check: a sample of ids, allowed and not
                for tid in rng.sample(range(len(voc.toks)), 20) + list(want)[:5]:
                    wc = R.check_token(m, voc, tid)
                    for b in bins:
                        if b.check(tid) != wc:
                            fail("check %d after %r" % (tid, text[-30:]))
                # prefer ending once the value can end, half of the time
                ch = sorted(want)
                if wfin and rng.random() < 0.5:
                    tid = voc.eos[0]
                else:
                    tid = rng.choice(ch)
                if tid in voc.eos:
                    break
                R.accept_token(m, voc, tid)
                for b in bins:
                    if b.accept(tid) != 0:
                        fail("accept %d refused" % tid)
                text += voc.toks[tid]
                steps += 1
            if m.done or (m.can_finish() and steps < args.steps):
                try:
                    v = json.loads(text.decode("utf-8"))
                except Exception as e:
                    fail("%s: output does not parse: %r (%s)" % (src[:60], text[:200], e))
                    continue
                if not validate(v, sobj, sobj):
                    fail("%s: output fails the schema: %r" % (src[:60], text[:200]))
        # feeding texts byte by byte: random prefixes of a walk's text
        for b in bins:
            b.reset()
        m.reset()
        for t in [text, text[:-1] + b"x", b" " * 30 + b"{}", b"\xff", b"{\"" + b"a" * 5]:
            m.reset()
            k = m.feed_bytes(t)
            want = (k, int(m.done), int(m.can_finish()))
            for b in bins:
                b.reset()
                got = b.feed(t)
                if got != want:
                    fail("%s feed %r: %s, reference %s" % (src[:50], t[:40], got, want))
        print("ok   %-70s" % src[:70].decode("latin1"))
    # ---- plain text after a character outside ASCII: jg_mask's shortcut still holds (a mask costs what it did before it) ----
    for b in bins if not args.vocab_from else []:
        b.compile(2, b'{"type": "string"}')
        took = []
        for text in (b'"a', '"a\u00e9'.encode(), '"a\u6f22'.encode(), '"a\U0001f600'.encode()):
            b.reset()
            b.feed(text)
            took.append(min(struct.unpack("<Q", b.req(b"T", struct.pack("<I", 50)))[0] for _ in range(7)))
        if max(took[1:]) > 3 * took[0]:
            fail("the mask is slower after a character of two, three or four bytes: %s times" % [round(t / took[0], 1) for t in took[1:]])
    print("masks after characters outside ASCII: timed")
    if not args.vocab_from:
        pattern_walks(bins, voc, random.Random(args.seed), fail, 20 * args.walks)
        deep_walks(bins, voc, random.Random(args.seed), fail, 20 * args.walks)
        enum_cases(bins, random.Random(args.seed), fail, 100 * args.walks)
        halves(bins, random.Random(args.seed), fail, 300 * args.walks)
        names_twice(bins, random.Random(args.seed), fail, 300 * args.walks)
    for b in bins:
        b.close()
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
