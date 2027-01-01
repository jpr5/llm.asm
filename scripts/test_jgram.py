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
  * programs for tools (kind 3) of both model forms, with the corpus's schemas as the tools' arguments, "strict" or not:
    the same masks, checks, events and notes, and every finished call's arguments parse and satisfy a strict schema;
    damaged programs are refused with the reference's message;
  * with more than one binary (x86 and ARM), their answers are the same bytes.

Usage: test_jgram.py --bin BIN [--bin BIN2 ...] [--run "qemu-aarch64"] ...
       [--walks N] [--seed S]
       test_jgram.py --bin BIN --vocab-from model.gguf --bench N
         (mask times on that vocabulary, N repeats per step)
"""

import argparse
import functools
import json
import os
import random
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.parse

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

    def events(self):
        r, out, i = self.req(b"E"), [], 0
        while i < len(r):
            op, x = struct.unpack_from("<II", r, i)
            i += 8
            out.append((op, r[i:i + x] if op == R.E_ARGS else x))
            i += x if op == R.E_ARGS else 0
        return out

    def notes(self):
        return self.req(b"N")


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
        _, kind, name = [x.replace("~1", "/").replace("~0", "~") for x in urllib.parse.unquote(r[1:], errors="strict").split("/")]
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


def names_sorted(s):
    """a schema with its properties in the order in which Gemma 4 has them"""
    if type(s) is list:
        return [names_sorted(x) for x in s]
    if type(s) is not dict:
        return s
    out = {k: names_sorted(x) for k, x in s.items()}
    if type(s.get("properties")) is dict:
        out["properties"] = dict(sorted(out["properties"].items(), key=lambda p: p[0].encode().lower()))
    return out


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
# tools: programs of states (jgram_ref.compile_tools)
# ---------------------------------------------------------------------------
TOOL_TOKENS = ["<tool_call>", "</tool_call>", "<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|constrain|>", "get_weather", "get", " to", "=functions", ".",
               "commentary", "analysis", "final", "assistant", "json", " to=functions.", '\n{"name": "', '{"name', '": "', '", "arguments": ', '", "arguments": {"', "}}\n", '"}}\n', "}}",
               "\n\n", "}\n\n", "<function=", "\n<function=", "\n<function=get", ">\n", "<parameter=", "</parameter>", "\n</parameter>\n", "\n</", "parameter", "</function>",
               "</function>\n", "</", "null\n", "\n</parameter>\n<parameter=", "\n</parameter>\n</function>\n",
               "<|eom|>", " to=get", " to=self", " to=user", "to=commentary", "<atem:", "atem", ":function_calls", ">\n<", "invoke", " name=\"", "\">", "\">\n", "</atem:parameter>", "</atem:parameter>\n",
               "</atem:", "<|tool_call|>", "<|/tool_call|>", "[TOOL_CALLS]", "<think>", "</think>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>",
               "<|content_invoke_tool_json|>", "{\"name\":\"get", "\",\"args\":", "\",\"args\":{", " [{\"", "<|python_tag|>", "[{\"", "}, {", "<tool", "_call>[", "_call>\n[{", "{\"name\": \"get\"", ", \"parameters\": ", ", \"param", "tool_call", "\n</tool", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|channel>", "<channel|>", "<|turn>", "<|tool>", "<tool|>", "<|\"|>",
               "call:", "call", ":get", "{a", "thought\n", "thought", "None", "v:", ",n:", ":{", "}}", "}]", "\n</atem:function_calls>", "</atem:parameter>\n</atem:invoke>\n", "a</atem",
               R.DSML_TOKEN.decode(), " calls", ">\n</", " parameter", "=\"", "\" string=\"", "true", "false", "\">\n\n", " calls>\n", "\n\n<", " invoke name=\"get", "\"true\">", "\">\n<"]


def tools_vocab(voc):
    """the synthetic vocabulary with the forms' tokens, before its last six (which end with the end-of-text ids)"""
    have = set(voc.toks)
    toks = voc.toks[:-6] + [t.encode() for t in TOOL_TOKENS if t.encode() not in have] + voc.toks[-6:]
    n = len(toks)
    return R.Vocab(toks, n, n - 1, n - 2, [n - 1] * 4), [n - 1] * 4


FORMS = [R.form_qwen3, R.form_json, R.form_list, R.form_mistral, R.form_phi, R.form_own, R.form_r1, R.form_llama, R.form_inkling, R.form_harmony] + [functools.partial(R.form_xml, family=f) for f in ("qwen35", "qwen4", "nemotron")] + [R.form_muse, R.form_gemma, R.form_dsml]
# values that arguments written as XML have to tell apart (R.form_xml)
XML_VALUES = [{}, {"type": "string"}, {"type": ["string", "null"]}, {"type": ["string", "null"], "maxLength": 3}, {"type": ["null", "string"], "minLength": 6, "maxLength": 9},
              {"type": ["string", "null"], "pattern": "^nu[^l]*l?$"}, {"type": ["string", "null"], "pattern": "^x{2,3}$", "maxLength": 2}, {"type": ["string", "object", "array"], "maxLength": 4},
              {"type": ["string", "integer"]}, {"enum": ["a", "ab", "\u00e9", "two\nlines", "", "quo\"te", None, 1, "1", "null", "\\", "</parameter>", True, 1.5]},
              {"enum": [1, 12, "12", False]}, {"type": ["integer", "string", "array"], "minimum": 3},
              {"anyOf": [{"enum": ["C", "F"]}, {"type": "null"}, {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}]},
              {"type": "string", "maxLength": 14}, {"type": "string", "minLength": 13, "maxLength": 13}, {"type": "string", "minLength": 40},
              {"type": "string", "format": "date"}, {"type": "boolean"}, {"type": "null"}, {"type": "number"}, {"type": "array", "items": {"type": "integer"}}, {"const": "one"}, {"const": 5},
              {"type": "object"}, {"type": "object", "additionalProperties": {"type": "integer"}}, {"additionalProperties": {"type": ["string", "null"], "maxLength": 3}}, {"minimum": 5}, {"type": ["string", "null"], "enum": ["a", None, 4]},
              {"type": "object", "additionalProperties": {"$ref": "#/$defs/e"}, "$defs": {"e": {"type": "object", "properties": {"x": {"$ref": "#/$defs/e"}}, "required": ["x"]}}},
              {"type": "string", "pattern": "^a<b$"}, {"type": "string", "pattern": "^[a<]{1,3}$"}, {"type": "string", "pattern": "^[^,]{2,}$", "maxLength": 9},
              {"type": ["string", "null"], "pattern": "^(<|b)c"}]


def xml_texts(bins, voc, rng, fail, cases):
    """arguments as the models' templates write them, fed a byte at a time: what the engine tells of them is the value they were made of"""
    single = {t[0]: i for i, t in reversed(list(enumerate(voc.toks))) if len(t) == 1}
    by_name = {t: i for i, t in enumerate(voc.toks)}
    words = ["", "a", "null", "nul", "nullx", "true", "5", "\n", "\n</parameter", "x\n</param", "\n\n</parameter", "\"", "\\", "\t", "\r", "caf\u00e9", "\u6771\u4eac", "\U0001f642", " ", "<parameter=b>",
             "</function>", "{\"a\": 1}", "[1]", "\x7f", "'", "</parameter>",
             "<", "</atem:parameter", "a</at", "<</atem:parameter", "&lt;", "</", "\uff5cDSML\uff5c", "</\uff5cDSML\uff5c parameter>"]
    kinds = {"s": {"type": "string"}, "b>c": None, "n": {"type": ["string", "null"]}, "i": {"type": "integer"}, "f": {"type": "boolean"}, "z": {"type": "null"},
             "o": {"type": "object"}, "l": {"type": "array", "items": {"type": "string"}}, "\u6771 x": {"enum": ["on", "o", "", "on\n", None, "quo\"te"]}, "any": {}, "e\"": {"type": ["string", "object"]}}
    kinds = {k: v for k, v in kinds.items() if v is not None}
    text = lambda: "".join(rng.choice(words) for _ in range(rng.randint(0, 4)))
    make = {"s": text, "n": lambda: rng.choice([None, text()]), "i": lambda: rng.randint(-99, 99), "f": lambda: rng.random() < 0.5, "z": lambda: None, "o": lambda: {text(): [text(), 1]},
            "l": lambda: [text() for _ in range(rng.randint(0, 3))], "\u6771 x": lambda: rng.choice(["on", "o", "", "on\n", None, "quo\"te"]),
            "any": lambda: rng.choice([text(), None, {"k": text()}, [text()]]), "e\"": lambda: rng.choice([text(), {"k": 2}])}
    typed = schema_bytes({"type": "object", "properties": kinds})
    for case in range(cases):
        free = rng.random() < 0.3
        muse, dsml = rng.choice([(False, False), (True, False), (False, True)])
        if dsml:                                # (\1: the token)
            prog = R.form_dsml([(b"f", b'{"type":"object"}' if free else typed.replace(b'e\\"', b"e-"), 1)], "required", False, False)
            head, before, named, after, end = "\n\n<\1 calls>\n<\1 invoke name=\"f\">\n", '<\1 parameter name="', '" string="%s">', "</\1 parameter>", "</\1 invoke>\n</\1 calls>"
        elif muse:                              # (the names there have no quotes)
            prog = R.form_muse([(b"f", b'{"type":"object"}' if free else typed.replace(b'e\\"', b"e-"), 1)], "required", False, False)
            head, before, named, after, end = " to=f\0<atem:function_calls>\n<atem:invoke name=\"f\">\n", '<atem:parameter name="', '">', "</atem:parameter>", "</atem:invoke>\n</atem:function_calls>"
        else:
            prog = R.form_xml([(b"f", b'{"type":"object"}' if free else typed, 1)], "required", False, False, "qwen35")
            head, before, named, after, end = "\0\n<function=f>\n", "<parameter=", ">\n", "\n</parameter>", "</function>\n\0"
        m = R.Matcher(R.compile_tools(prog, voc.toks))
        for b in bins:
            if b.compile(3, prog) is not None:
                fail("xml: refused")
                return
        v = {}
        for k in kinds if not free else [rng.choice(words[1:7] + words[15:18]) + str(i) for i in range(rng.randint(0, 4))]:
            if free or rng.random() < 0.6:
                v[k] = (make["any"] if free else make[k])()
        body = head
        for k, x in list(v.items()):
            kind = {} if free else kinds[k]
            t = x if type(x) is str else json.dumps(x, ensure_ascii=rng.random() < 0.5)
            if type(x) is str and not dsml and ((x + after).index(after) != len(x) or x == "null" and kind != kinds["s"] or x[:1] in "{[" and x and kind not in (kinds["s"], kinds["n"])):
                x = t = "plain"                             # (what the form can't say)
                if "enum" in kind:
                    x = t = "on"
            name = k.replace('e"', "e-") if muse or dsml else k
            v[name] = x
            if name != k:
                del v[k]
            body += before + name + (named % ("true" if type(x) is str else "false") if dsml else named) + t + after + "\n"
        body += "\n" * (dsml and not v) + end
        marks = iter([b"<|message|>"] if muse else [b"<tool_call>", b"</tool_call>"])
        ids = [single[c] if c > 1 else by_name[R.DSML_TOKEN if c else next(marks)] for c in body.encode()]
        got = {}
        for who in ["reference"] + bins:
            out, ended = b"", 0
            for at, tid in enumerate(ids):
                if who == "reference":
                    ok = R.check_token(m, voc, tid) and R.accept_token(m, voc, tid)
                    ev = m.events
                else:
                    ok = who.check(tid) and who.accept(tid) == 0
                    ev = who.events()
                if not ok:
                    fail("xml: %r refused at %d by %s: %r" % (body, at, who, body.encode()[:at][-20:]))
                    return
                for op, x in ev:
                    out += x if op == R.E_ARGS else b""
                    ended += op == R.E_END
            try:
                same = json.loads(out.decode("utf-8")) == v and list(json.loads(out)) == list(v) and ended == 1
            except ValueError:
                same = False
            if not same:
                fail("xml: %r was %r, told as %r" % (body, v, out))
                return
    print("ok   arguments as XML: %d texts told as the JSON they stand for" % cases)


def gemma_texts(bins, voc, rng, fail, cases):
    """arguments as Gemma 4's template writes them, fed a byte at a time: what the engine tells of them is the value they were made of"""
    single = {t[0]: i for i, t in reversed(list(enumerate(voc.toks))) if len(t) == 1}
    by_name = {t: i for i, t in enumerate(voc.toks)}
    words = ["", "a", "None", "null", "true", "5", "\n", "\"", "\\", "\t", "\r", "caf\u00e9", "\u6771\u4eac", "\U0001f642", " ", "{", "}", "[1]", ",b:", ":", "N", "<|\"|>", "\x7f", "<tool_call|>"]
    text = lambda: "".join(rng.choice(words) for _ in range(rng.randint(0, 4)))
    names = ["b", "A", "a_1", "Zed", "\u6771 x", "caf\u00e9", "N", "None", "q\"'\\", "<x>", "a"]

    def value(depth):
        k = rng.randrange(8 if depth < 3 else 5)
        if k < 2:
            return text()
        if k < 5:
            return rng.choice([True, False, None, rng.randint(-99, 99), 1.5, 0])
        if k == 5:
            return [value(depth + 1) for _ in range(rng.randint(0, 3))]
        return {n: value(depth + 1) for n in rng.sample(names, rng.randint(0, 3))}

    def schema(v, top=False):
        if type(v) is dict and (top or rng.random() < 0.7):
            return {"type": "object", "properties": {k: schema(x) for k, x in v.items()}, "required": list(v)} if v else {"type": "object", "properties": {}}
        if type(v) is list and rng.random() < 0.7:
            return {"type": "array", "items": {}}
        return rng.choice([{}, {"enum": [v, "x", None, 7.5]} if type(v) not in (dict, list) else {}, {"type": {str: "string", bool: "boolean", type(None): "null", int: "integer", float: "number", dict: "object", list: "array"}[type(v)]}])

    def written(v):
        if type(v) is str:
            return b"\xff" + v.encode() + b"\xff"
        if type(v) is dict:
            return b"{" + b",".join(k.encode() + b":" + written(x) for k, x in sorted(v.items(), key=lambda p: p[0].encode().lower())) + b"}"
        if type(v) is list:
            return b"[" + b",".join(written(x) for x in v) + b"]"
        return json.dumps(v).encode()
    for case in range(cases):
        v = {n: value(0) for n in rng.sample(names, rng.randint(0, 5))}
        src = schema_bytes(schema(v, True) if case % 4 else {"type": "object"})
        prog = R.form_gemma([(b"f", src, 1)], "required", False, False)
        m = R.Matcher(R.compile_tools(prog, voc.toks))
        for b in bins:
            if b.compile(3, prog) is not None:
                fail("gemma: %s refused" % src)
                return
        body = b"call:f" + written(v)
        ids = [by_name[b"<|tool_call>"]] + [m.prog.quote if c == R.QUOTE else single[c] for c in body] + [by_name[b"<tool_call|>"], by_name[b"<|tool_response>"], voc.eos[0]]
        for who in ["reference"] + bins:
            out, ended = b"", 0
            for at, tid in enumerate(ids):
                if who == "reference":
                    ok = R.check_token(m, voc, tid) and R.accept_token(m, voc, tid)
                    ev = m.events
                else:
                    ok = who.check(tid) and who.accept(tid) == 0
                    ev = who.events()
                if not ok:
                    fail("gemma: %s: %r refused at %d by %s" % (src, body, at, who))
                    return
                for op, x in ev:
                    out += x if op == R.E_ARGS else b""
                    ended += op == R.E_END
            try:
                same = json.loads(out.decode("utf-8")) == v and ended == 1
            except ValueError:
                same = False
            if not same:
                fail("gemma: %r was %r, told as %r" % (body, v, out))
                return
    # what can't be written so: a name with a sign of the form, a control character that JSON alone could escape
    odd = [{"properties": {n: {}}} for n in ("", "a:b", "a,b", "{a", "a}", "[a", "a]", "a\nb", "n" * 1030, "\ud800")] + [{"properties": {"a": {"enum": ["x", e]}}} for e in ("a\x01", "\ud800", "n" * 1030)]
    for s in odd + [{"properties": {"b": {}, "B": {"enum": ["\n\t\r", "\x7f"]}, "a": {}, "\u00c9": {}, "Ab": {}, "ab": {}, "a!": {}}, "required": ["B", "a!", "\u00c9"]}]:
        for strict in (0, 1):
            prog = R.form_gemma([(b"f", json.dumps({"type": "object", **s}).encode(), strict)], "auto", True, True)
            try:
                m, want = R.compile_tools(prog, voc.toks), None
            except R.SchemaError as e:
                m, want = None, str(e)
            if (want is not None and "fit this model's calls" in want) != (s in odd and strict == 1) or m and bool(m.notes) != (s in odd):
                fail("gemma: %s, strict %d: %s" % (s, strict, want or m.notes))
            for b in bins:
                got = b.compile(3, prog)
                if got != want or m and b.notes() != m.notes:
                    fail("gemma: %s: engine %r, reference %r" % (s, got, want))
    print("ok   Gemma 4's arguments: %d texts told as the JSON they stand for" % cases)


def tools_walks(bins, voc, rng, fail, walks, steps):
    pool = [(schema_bytes(s), s) for s in VALID + XML_VALUES] + [(b, None) for b in INVALID]
    names = [b"get", b"get_weather", b"getw", b"a-b", b"x" * 64, b"Z_9"]
    calls = args = noted = refused = full = 0
    for case in range(walks):
        tools = []
        for name in rng.sample(names, rng.randint(1, 5)):
            strict = int(rng.random() < 0.4)
            src, s = rng.choice(pool[:len(VALID + XML_VALUES)] if strict and rng.random() < 0.9 else pool)
            if s is None:
                try:
                    s = json.loads(src)
                except ValueError:
                    pass
            k = rng.random()
            if k < 0.6:                         # the schema as one of two arguments
                src = b'{"type": "object", "properties": {"v": ' + src + b', "n": {"type": "integer"}}, "required": ["v"]}'
                s = s and "$defs" not in json.dumps(s) and "#" not in json.dumps(s) and {"type": "object", "properties": {"v": s, "n": {"type": "integer"}}, "required": ["v"]}
            elif k < 0.7:
                src, s = b'{"type":"object","properties":{},"additionalProperties":false}', {"type": "object", "additionalProperties": False}
            tools.append((name, src, strict, s))
        form = rng.choice(FORMS)
        choice = rng.choice(["auto", "auto", "required", "none", rng.randrange(len(tools))])
        text = form([t[:3] for t in tools], choice, rng.random() < 0.5, rng.random() < 0.5)
        try:
            prog, want = R.compile_tools(text, voc.toks), None
        except R.SchemaError as e:
            prog, want = None, str(e)
        for b in bins:
            got = b.compile(3, text)
            if got != want:
                fail("tools %d: engine %r, reference %r" % (case, got, want))
                return
            if prog and b.notes() != prog.notes:
                fail("tools %d: notes %r, reference %r" % (case, b.notes(), prog.notes))
        if not prog:
            refused += 1
            continue
        noted += len(prog.notes) > 0
        m = R.Matcher(prog)
        quote = [m.quote] * (m.quote is not None)
        for w in range(3):
            m.reset()
            for b in bins:
                b.reset()
            events, ended = [], False
            for step in range(steps):
                want, wfin = R.mask_brute(m, voc)
                raws = set()
                for b in bins:
                    ids, fin, raw = b.mask(len(voc.toks))
                    raws.add(raw)
                    if ids != want or fin != wfin:
                        fail("tools %d, %s, step %d: mask differs: extra %s missing %s fin %d/%d" % (case, getattr(form, "keywords", form), step, [voc.toks[i] for i in sorted(ids - want)[:8]],
                                                                                                      [voc.toks[i] for i in sorted(want - ids)[:8]], fin, wfin))
                        return
                if len(raws) > 1:
                    fail("binaries disagree on a mask")
                marks = [t for t in want if t in prog.controls or t in voc.eos or t in quote]
                for tid in rng.sample(range(len(voc.toks)), 8) + sorted(prog.controls) + quote + list(voc.eos) + list(want)[:4]:
                    wc = R.check_token(m, voc, tid)
                    for b in bins:
                        if b.check(tid) != wc:
                            fail("tools %d: check %r" % (case, voc.toks[tid]))
                            return
                tid = rng.choice(marks) if marks and rng.random() < 0.4 else rng.choice(sorted(want))
                R.accept_token(m, voc, tid)
                for b in bins:
                    if b.accept(tid) != 0 or b.events() != m.events:
                        fail("tools %d: after %r: events %s, reference %s" % (case, voc.toks[tid], b.events(), m.events))
                        return
                events += m.events
                if tid in voc.eos:
                    ended = wfin                # (or nothing could follow: a string that is full, and its pattern doesn't match)
                    break
            now, text = None, b""
            for op, x in events:
                if op == R.E_CALL:
                    now, text = x, b""
                    calls += 1
                elif op == R.E_ARGS:
                    text += x
                elif op == R.E_END:
                    args += 1
                    try:
                        v = json.loads(text.decode("utf-8"))
                    except Exception as e:
                        fail("tools %d: arguments that do not parse: %r (%s)" % (case, text[:200], e))
                        continue
                    held = len(prog.notes) < R.MAX_NOTES and b"\ntool %d: " % now not in b"\n" + prog.notes  # strict, or nothing let go
                    full += held and bool(tools[now][3])
                    whole = names_sorted(tools[now][3]) if m.gemma else tools[now][3]
                    if type(v) is not dict or held and whole and not validate(v, whole, whole):
                        fail("tools %d: arguments that fail the schema: %r" % (case, text[:200]))
                    now = None
            seen = {x for op, x in events if op == R.E_CALL}
            if choice == "none" and seen or type(choice) is int and seen - {choice} or ended and now is not None or ended and choice not in ("auto", "none") and not seen:
                fail("tools %d: choice %s, calls %s, ended %s" % (case, choice, seen, ended))
    print("ok   tools: %d programs (%d refused, %d with notes), %d calls begun, %d finished, %d of them held to all of their schema" % (walks, refused, noted, calls, args, full))
    # damaged programs: every byte of the tables, and lengths
    base = bytearray(R.form_qwen3([(b"a", b'{"type":"object"}', 0), (b"b", b'{"type":"object","properties":{"x":{"type":"string"}}}', 1)], "auto", 1, 1))
    taken = 0
    for i in range(3000):
        t = bytearray(base)
        for _ in range(rng.randint(1, 3)):
            t[rng.randrange(len(t))] = rng.choice([0, 1, 2, 4, 0x7F, 0x80, 0xFF, rng.randrange(256)])
        if rng.random() < 0.1:
            t = t[:rng.randrange(len(t))]
        try:
            R.compile_tools(bytes(t), voc.toks)
            want = None
            taken += 1
        except R.SchemaError as e:
            want = str(e)
        for b in bins:
            got = b.compile(3, bytes(t))
            if got != want:
                fail("a damaged program: engine %r, reference %r: %s" % (got, want, bytes(t).hex()))
                return
    print("ok   tools: 3000 damaged programs, %d still programs" % taken)


# ---------------------------------------------------------------------------
def line_begins(bins, voc, rng, fail, cases):
    """a call that begins with a text, behind sentences: it is one where a line begins, which is after a token that ends in a newline"""
    ids = {t: i for i, t in reversed(list(enumerate(voc.toks)))}
    longest = max(map(len, ids))
    own, llama, coder = b'<tool_call>[{"name": "get", "arguments": {}}]', b'{"name": "get", "parameters": {}}', b"<function=get>\n</function>"
    kinds = [(R.form_own, own + b"</tool_call>"), (R.form_r1, own + b"</tool_call>"), (R.form_list, own), (R.form_llama, llama), (functools.partial(R.form_xml, family="coder"), coder)]
    begun = {True: 0, False: 0}
    for case in range(cases):
        form, call = rng.choice(kinds)
        prog = form([(b"get", b'{"type":"object"}', 0), (b"get_weather", b'{"type":"object"}', 0)], "auto", rng.random() < 0.5, False)
        m = R.Matcher(R.compile_tools(prog, voc.toks))
        for b in bins:
            if b.compile(3, prog) is not None:
                fail("lines: refused")
                return
        lead = "".join(rng.choice(["One.", " two", "<tool", "<tool_call", "<function", '{"name', '{"name": 1}', "\n", "\n\n", "x"]) for _ in range(rng.randint(0, 5))).encode()
        lead += rng.choice([b"", b"\n", b"\n\n", b":\n"])
        toks = []
        for part, whole in ((lead, rng.random() < 0.7), (call, False)):     # whole: no token has a newline and the call's first byte
            text = part if whole else part + (call if part is lead else b"")
            at = 0
            while at < len(part):
                n = rng.choice([k for k in range(1, min(longest, len(text) - at) + 1) if text[at:at + k] in ids])
                toks.append(ids[text[at:at + n]])
                at += n
            if part is lead and at > len(part):         # the token went into the call
                call = call[at - len(part):]
        started = False
        for step, tid in enumerate(toks):
            want, wfin = R.mask_brute(m, voc)
            ok = R.check_token(m, voc, tid)
            for b in bins:
                got, fin, _ = b.mask(len(voc.toks))
                if got != want or fin != wfin or b.check(tid) != ok:
                    fail("lines %d: after %r: extra %s missing %s, check %r" % (case, [voc.toks[t] for t in toks[:step]], [voc.toks[i] for i in sorted(got - want)[:8]],
                                                                              [voc.toks[i] for i in sorted(want - got)[:8]], voc.toks[tid]))
                    return
            if not ok:                                  # (a text that began like a call and can't be one: nothing says that it's free text again)
                break
            R.accept_token(m, voc, tid)
            for b in bins:
                if b.accept(tid) != 0 or b.events() != m.events:
                    fail("lines %d: events of %r: reference %s" % (case, voc.toks[tid], m.events))
                    return
            started |= any(op == R.E_CALL for op, x in m.events)
        begun[started] += 1
    if min(begun.values()) < cases // 10:
        fail("lines: %s of %d texts were calls" % (begun[True], cases))
    print("ok   a call behind a sentence: %d texts, %d with a call where a line begins" % (cases, begun[True]))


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
    b.compile(3, R.form_own([(b"get", b'{"type":"object"}', 0)], "auto", True, False))
    b.reset()
    line = [struct.unpack("<Q", b.req(b"T", struct.pack("<I", args.bench)))[0] / args.bench / 1e3]
    b.accept(byid[b"x"])
    line.append(struct.unpack("<Q", b.req(b"T", struct.pack("<I", args.bench)))[0] / args.bench / 1e3)
    print("tools        text: mask %6.1f us where a line begins, %6.1f us further on" % tuple(line))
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


def classes(bins, fail):
    """each class of characters, by Python's re: every character of ASCII that a text has as it is, and some that aren't ASCII"""
    import re
    chars = [chr(c) for c in range(0x20, 0x7F) if chr(c) not in '"\\'] + ["\u00e9", "\u0416", "\u6f22", "\U0001f600"]
    parts = ["\\d", "\\w", "\\s", "\\D", "\\W", "\\S"]
    every = parts + [".", "[a-c]", "[^a-c]", "[]a]", "[^]a]", "[a-]", "[_-a]"] + ["[%s%s%s]" % (n, a, b) for n in ("", "^") for a in parts for b in ["", "_", "a-f"] + parts]
    for c in every:
        src = schema_bytes({"type": "string", "pattern": "^%s$" % c})
        fits = [bool(re.search("^%s$" % c, x, re.ASCII)) for x in chars]
        for b in bins:
            err = b.compile(2, src)
            if err is not None:
                if any(fits):
                    fail("%s: %s, and %r fits" % (c, err, chars[fits.index(True)]))
                continue
            for x, want in zip(chars, fits):
                b.reset()
                text = ('"%s"' % x).encode()
                if (b.feed(text)[0] == len(text)) != want:
                    fail("the class %s: %r is %s" % (c, x, "refused" if want else "taken"))
                    break
    print("ok   classes of characters: %d with %d characters each" % (len(every), len(chars)))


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


def deep_calls(bins, voc, rng, fail, cases):
    """the same for the arguments of a call, in each model's form: there they start on the second level"""
    single = {t[0]: i for i, t in reversed(list(enumerate(voc.toks))) if len(t) == 1 and i in voc.elig_set}
    refused = done = deepest = 0
    for case in range(cases):
        s = deep_schema(rng)
        top = s
        while "$ref" in top:
            top = s["$defs"][top["$ref"][8:]]
        if top["type"] != "object":
            continue
        strict = int(rng.random() < 0.8)
        form = rng.choice(FORMS)
        text = form([(b"f", schema_bytes(s), strict)], 0, False, False)
        try:
            prog, want = R.compile_tools(text, voc.toks), None
        except R.SchemaError as e:
            prog, want = None, str(e)
        for b in bins:
            got = b.compile(3, text)
            if got != want or prog and b.notes() != prog.notes:
                fail("%s: engine %r, reference %r" % (text, got, want))
                return
        if "nested" in (want or "") or prog and b"nested" in prog.notes:
            continue
        k = shallowest(s, s)
        never = k is None or k >= R.MAX_DEPTH
        if ("levels" in (want or "") or prog is not None and b"levels" in prog.notes) != never:
            fail("%s: %s, and its shallowest value has %s levels" % (text, want or prog.notes, k))
            return
        if want:
            refused += 1
            continue
        m = R.Matcher(prog)
        for b in bins:
            b.reset()
        args, turn, masks, ended = b"", rng.choice([20, 200, 600]), 0, False
        for step in range(5000):
            marks = []
            if R.between(m) is not None:
                ids, fin = R.mask_brute(m, voc)
                marks = [t for t in ids if t in prog.controls or t in voc.eos]
            may = []
            for c in ([0x0A] + [0x20] * (m.stack[-1].node.kind in (R.K_STATE, R.K_XOBJ, R.K_XSTR, R.K_XLIT)) + list(range(0x21, 0x7F)) + [R.QUOTE] * (m.quote is not None and len(m.stack) > 1)) if not marks else []:
                z = m.snapshot()
                if m.feed(c):
                    may.append((len(m.stack), c))
                m.restore(z)
            if not may and not marks:
                fail("%s: nothing may follow %r" % (text, args[-80:]))
                return
            if (len(m.stack) >= R.MAX_DEPTH - 2 or rng.random() < 0.03) and masks < 10:
                masks += 1
                ids, fin = R.mask_brute(m, voc)
                for b in bins:
                    got, gfin, _ = b.mask(len(voc.toks))
                    if got != ids or gfin != fin:
                        fail("%s after %r: mask differs: extra %s missing %s" % (text, args[-40:], sorted(got - ids)[:8], sorted(ids - got)[:8]))
                        return
            deepest = max(deepest, len(m.stack))
            f = m.stack[-1]
            if marks:
                tid = rng.choice(marks)
            else:
                if m.gemma and f.node.kind == R.K_STR and f.st == 1 and rng.random() < 0.5:
                    good = [c for d, c in may if c == R.QUOTE]
                elif f.node.kind == R.K_XSTR and rng.random() < 0.7:
                    good = [c for d, c in may if c == f.node.w.end_par[f.ws]]
                elif len(args) < turn:
                    good = [c for d, c in may if c in b"{[" or d > len(m.stack)] or [c for d, c in may if c not in b"]}\n"]
                else:
                    good = [c for d, c in may if d < len(m.stack)] or [c for d, c in may if c in b'"tfn0/\xff:']
                c = rng.choice(good or [c for d, c in may])
                tid = m.quote if c == R.QUOTE else single[c]
            R.accept_token(m, voc, tid)
            for b in bins:
                if b.accept(tid) != 0 or b.events() != m.events:
                    fail("%s: %r, then %r: events %s, reference %s" % (text, args[-80:], voc.toks[tid], b.events(), m.events))
                    return
            args += b"".join(x for op, x in m.events if op == R.E_ARGS)
            ended = any(op == R.E_END for op, x in m.events)
            if ended:
                break
        if ended:
            v = json.loads(args.decode("utf-8"))
            whole = names_sorted(s) if m.gemma else s
            if type(v) is not dict or not prog.notes and not validate(v, whole, whole):
                fail("%s: %r doesn't fit" % (text, args[:300]))
                return
            done += 1
    print("ok   recursion in calls: %d schemas (%d refused), %d calls finished, down to level %d" % (cases, refused, done, deepest))


def errors_inside(bins, voc, rng, fail, cases):
    """Schemas without "strict" that are refused inside each other, as deep as a text goes: the reference's answer, notes and first mask,
    and no compile keeps the engine from its other requests for long, however large the names and however many the functions"""
    bad = [b'"minLength":-1', b'"format":"none"', b'"pattern":"("', b'"maxLength":"3"']
    slow = [0.0, ""]
    for case in range(cases):
        depth, n = (28, (64, 14, 2)[case % 3]) if case < 3 else (rng.randint(1, 29), rng.randint(1, 20))
        size = 12000 // n if case < 3 else rng.choice([4, 40, 400])
        s = b'{"type":"object","properties":{%s}%s}' % (b",".join(b'"%s%03d":{}' % (b"n" * size, i) for i in range(n)), rng.choice([b"", b',"required":7']) if case >= 3 else b',"required":7')
        for _ in range(depth):
            what = rng.choice(bad) if case >= 3 else bad[0]
            s = b'{"type":["array","string"],%s,"items":%s}' % (what, s) if case < 3 or rng.random() < 0.7 else b'{"properties":{"p":%s},"type":["object","string"],%s}' % (s, what)
        text = R.form_json([(b"f%d" % i, b'{"type":"object","properties":{"a":%s}}' % s, 0) for i in range(rng.choice([1, 1, 3]))], "required", False, False)
        try:
            prog, want = R.compile_tools(text, voc.toks), None
        except R.SchemaError as e:
            prog, want = None, str(e)
        for b in bins:
            took = []
            for _ in range(3):                  # (the best of three: a busy host)
                t = time.monotonic()
                got = b.compile(3, text)
                took.append(time.monotonic() - t)
                if took[-1] < 0.2:
                    break
            if min(took) > slow[0]:
                slow = [min(took), "%d inside each other, %d names" % (depth, n)]
            if min(took) > 0.4:
                fail("errors inside each other, %d deep, %d names: %.1f s" % (depth, n, min(took)))
            if got != want or prog and b.notes() != prog.notes:
                fail("errors inside each other, %d deep, %d names: engine %r %r, reference %r %r" % (depth, n, got, b.notes()[-90:], want, prog and prog.notes[-90:]))
            elif prog and b.mask(len(voc.toks))[:2] != R.mask_brute(R.Matcher(prog), voc):
                fail("errors inside each other, %d deep: another mask" % depth)
    print("ok   %d schemas with errors inside each other; the slowest compile %.0f ms (%s)" % (cases, slow[0] * 1e3, slow[1]))


def long_token(bins, voc, fail):
    """a token of more than 255 bytes is refused where its text would fit, and none of it is told"""
    tid = voc.toks.index(b"x" * 300)
    tool = [(b"get", b'{"type": "object", "properties": {"a": {"type": "string"}}}', 0)]
    for kind, src, before in ((2, b'{"type": "string"}', b'"a'), (3, FORMS[0](tool, "auto", True, True), b"a")):
        for b in bins:
            if b.compile(kind, src) is not None:
                fail("a token of 300 bytes: kind %d does not compile" % kind)
                continue
            b.feed(before)
            got = b.check(tid), b.accept(tid), [e for e in b.events() if e[0] == R.E_ARGS]
            if got != (0, 1, []):
                fail("a token of 300 bytes, kind %d: check, accept, arguments %s" % (kind, got))
    print("ok   a token longer than a token may be")


def one_name(bins, fail):
    """A name in a schema is what it says, however it is written: each spelling of a "$ref" leads to the definition that a reader of
    JSON, of a URI's fragment (RFC 3986) and of a pointer (RFC 6901) finds, never to another one whose name looks like it"""
    names = ["a", "a/b", "a~1b", "a~b", "a~0b", "a~01b", "%61", "a%2Fb", "%", "~", "/", "\u00e9", "%C3%A9", "\u6771\u4eac", "\U0001f642", "a b", "a\"b", "a\\b", "\\u0061", "$defs", "x" * 60 + "1", "x" * 60 + "2", "\ud800"]
    text = lambda n: json.dumps(n).encode()
    refs = []
    for n in names:
        part = n.replace("~", "~0").replace("/", "~1")
        plain = part.replace("%", "%25")
        spelt = [plain]
        if n != "\ud800":                              # (half a character has no UTF-8)
            spelt += [urllib.parse.quote(part, safe="~"), re.sub("%..", lambda m: m[0].lower(), urllib.parse.quote(part, safe="").replace("~", "%7E")), "".join("%%%02X" % b for b in part.encode())]
        for p in spelt:
            units = p.encode("utf-16-le", "surrogatepass")
            refs += [(text("#/%s/" + p), n), (b'"#\\/%s\\/' + text(p)[1:], n),               # (as PHP writes a /)
                     (b'"#/%s/' + b"".join(b"\\u%04x" % c for c in struct.unpack("<%dH" % (len(units) // 2), units)) + b'"', n)]
    refs += [(b'"#%2F%s%2Fa"', "a"), (b'"#/%s/%7e1"', "/"), (b'"#/%s/%7E%31"', "/"), (b'"#/%s/~%30"', "~"), (b'"#/%s/\\u007E\\u0031"', "/"), (b'"#/%s/\\u002561"', "a"), (b'"#/%s/%%25%%36%%31"', "%61")]
    for r in (b"a/b", b"a%2Fb", b"a%2fb", b"a~", b"a~2b", b"~", b"a%", b"a%6", b"a%6g", b"%C3", b"%C3a", b"%C3%28", b"%A9", b"%C0%AF", b"%ED%A0%80", b"%F4%90%80%80", b"%FF", b"", b"a/", b"/a", b"%7E", b"%7e2", b"a\\/b", b"\\ud83d%DE%42"):
        refs.append((b'"#/%s/' + r + b'"', None))
    refs += [(b'"%s"' % r, None) for r in (b"", b"/$defs/a", b"%23/$defs/a", b"#a", b"#%s", b"#/%s", b"#/%s/", b"x#/%s/a", b"#//%s/a", b"##/%s/a", b"#~1%s/a", b"#/$def/a", b"#/%sx/a")]
    form = 'schema: "$ref" must be "#", "#/$defs/NAME" or "#/definitions/NAME"'
    for kind in (b"$defs", b"definitions"):
        for flip in (1, -1):                                    # (whichever comes first, the right one is found)
            defs = b", ".join((text(n) if i % 2 or n == "\ud800" else json.dumps(n, ensure_ascii=False).encode()) + b': {"const": %d}' % i for i, n in list(enumerate(names))[::flip])
            for r, n in refs:
                r = r.replace(b"%s", kind).replace(b"%%", b"%")
                src = b'{"%s": {%s}, "$ref": %s}' % (kind, defs, r)
                for b in ["reference"] + bins:
                    if b == "reference":
                        try:
                            node, got = R.compile_schema(2, src), None
                        except R.SchemaError as e:
                            got = str(e)
                    else:
                        got = b.compile(2, src)
                    if n is None:
                        if got != form:
                            fail("a reference %r: %r and not refused by %s" % (r, got, b))
                        continue
                    if got is not None:
                        fail("a reference %r: refused by %s: %s" % (r, b, got))
                        continue
                    for i in range(len(names)) if b != "reference" else [names.index(n)]:
                        whole = b"%d" % i
                        if b == "reference":
                            m = R.Matcher(node)
                            fits = all(m.feed(c) for c in whole) and m.can_finish()
                        else:
                            b.reset()
                            took, fin, *_ = b.feed(whole)
                            fits = took == len(whole) and fin == 1
                        if fits != (i == names.index(n)):
                            fail("a reference %r: %r of %s takes %s" % (r, names[i], b, "it" if fits else "not"))
                            break
    # pieces at random: the engine's answer is the reference's
    rng, found = random.Random(1), 0
    pieces = [b"a", b"b", b"~", b"0", b"1", b"~0", b"~1", b"%", b"%7E", b"%7e", b"%30", b"%31", b"%25", b"%61", b"%C3", b"%A9", b"%C3%A9", b"\xc3\xa9", b"\\u00e9", b"\\u007e", b"\\u0025", b"\\/", b"%2F", b"\\ud83d",
              b"\\ude42", b"%F0%9F%99%82", b"\xf0\x9f\x99\x82", b"\\n", b"\\\""]
    for _ in range(4000):
        some = [b"".join(rng.choice(pieces) for _ in range(rng.randint(1, 4))) for _ in range(5)]
        src = b'{"$defs": {%s}, "$ref": "#/$defs/%s"}' % (b", ".join(b'"%s": {"const": %d}' % (n, i) for i, n in enumerate(some[:4])), rng.choice(some[:4] + [some[4]] * 3))
        try:
            want = [i for i in range(4) if R.Matcher(R.compile_schema(2, src)).feed(0x30 + i)]
            found += 1
        except R.SchemaError as e:
            want = str(e)
        for b in bins:
            got = b.compile(2, src)
            if got is None:
                got = []
                for i in range(4):
                    b.reset()
                    got += [i] if b.feed(b"%d" % i)[0] else []
            if got != want:
                fail("%r: %r, reference %r" % (src, got, want))
    if not 300 < found < 3700:
        fail("names at random: %d of 4000 found" % found)
    # the same name twice, and names in "required"
    for src, want in ((b'{"$defs": {"a": {}, "b": {}, "\\u0061": {"type": "string"}}, "$ref": "#/$defs/a"}', 'schema: "\\u0061" comes twice'),
                      (b'{"definitions": {"a": {}, "a": {"type": "string"}}, "$ref": "#/definitions/a"}', 'schema: "a" comes twice'),
                      (b'{"$defs": {"a": {}}, "$defs": {"b": {}}, "$ref": "#/$defs/a"}', 'schema: "$defs" comes twice'),
                      (b'{"$defs": {"a": {}}, "definitions": {"a": {"type": "string"}}, "$ref": "#/$defs/a"}', None),
                      (b'{"type": "object", "properties": {"a": {}, "b/c": {}}, "required": ["\\u0061", "b\\/c"]}', None),
                      (b'{"type": "object", "properties": {"\\u0061": {}}, "required": ["a"]}', None),
                      (b'{"type": "object", "properties": {"a~1b": {}}, "required": ["a/b"]}', 'schema: required property "a/b" is not in "properties"')):
        for b in bins:
            got = b.compile(2, src)
            try:
                R.compile_schema(2, src)
                ref = None
            except R.SchemaError as e:
                ref = str(e)
            if got != want or ref != want:
                fail("%r: %r, reference %r, and not %r" % (src, got, ref, want))
    bad = sum(n is None for _, n in refs)
    print("ok   a name is one name: %d spellings of references to %d names, and %d malformed ones" % (len(refs) - bad, len(names), bad))


def most_events(bins, fail):
    """Tokens of 255 bytes, the most that one may have, each made so that it tells as much as it can: what a request's schema and a
    program can bring about.  The engine keeps a token's events in 12,288 bytes (H_EV), and the notes stand behind them"""
    room, most = 12288, (0, "")
    long = b'"' + b"\\u0041" * 170 + b'"'       # 1,022 bytes of JSON for 170 of text: near MAX_XTEXT
    odd = b'"x": {"type": "string", "minLength": "3"}'         # a note: it stands behind the events
    schemas = {0: b'{"type": "object", "properties": {%s}}' % odd,
               R.V_XML: b'{"type": "object", "properties": {"n": {"enum": [%s, "\\u0042"]}, %s: {"type": "string"}, %s}}' % (long, long, odd),
               R.V_GEMMA: b'{"type": "object", "properties": {%s: {"type": "string"}, %s}}' % (long, odd)}
    text = b"A" * 170
    asked = []
    for flag, close in ((0, b"{}"), (R.V_XML, b"</function>"), (R.V_GEMMA, b"}")):
        # two states that a call leads out of and into the other, whose texts are another kind: each call tells five things
        # (its last argument is the other tool: free names)
        prog = R.pack_program([(R.O_TEXT, [(b"a", 1, 0, 1), (b"b", 1, 1, 1)], []), (R.O_WHY, [(b"a", 0, 0, 1), (b"b", 0, 1, 1)], [])],
                              [(schemas[flag], flag), (b'{"type": "object"}', flag)])
        again = (b"a" + close) * 255
        asked.append((prog, [], again, "calls without arguments"))
        if flag == 0:
            asked.append((prog, [b'b{"'], b"\\n" * 127 + b"n", "a name of escapes"))
        if flag == R.V_XML:
            value, name = b"a<parameter=n>\n" + text + b"\n</parameter", b"a<parameter=" + text
            asked += [(prog, [value], b">\n</function>" + again, "a long value ends, then calls"),
                      (prog, [name], b">\n" + b'"' * 255, "a long name ends, then quotes"),
                      (prog, [name], b">\n" + b"\n</parameter" * 255, "a long name ends, then what is nearly the end of a value"),
                      (prog, [name], b">\n\n</parameter>\n</function>" + again, "a long name ends, then calls"),
                      (prog, [b"b<parameter="], b"\\\"" * 255, "a free name of quotes"),
                      (prog, [], b"a<parameter=n>\nB\n</parameter>\n</function>" * 9, "short values")]
        if flag == R.V_GEMMA:
            asked += [(prog, [b"a" + text + b":", b'<|"|>'], b'"' * 255, "quotes"), (prog, [b"b"], b"\\" * 255, "a free name")]
    toks = [bytes([i]) for i in range(256)] + [b'<|"|>']
    for _, before, token, _ in asked:
        for t in before + [token[:255]]:
            toks += [t[i:i + 255] for i in range(0, len(t), 255) if t[i:i + 255] not in toks]
    toks += [b"<|end1|>", b"<|end2|>"]
    n = len(toks)
    voc = R.Vocab(toks, n, n - 1, n - 2, [n - 1] * 4)
    mine = [Bin(b.cmd) for b in bins]
    for b in mine:
        if b.vocab(voc, [n - 1] * 4) != 0:
            fail("most events: vocab")
    for prog, before, token, what in asked:
        p = R.compile_tools(prog, toks)
        m = R.Matcher(p)
        ids = [toks.index(t[i:i + 255]) for t in before for i in range(0, len(t), 255)] + [toks.index(token[:255])]
        ok = [R.accept_token(m, voc, i) for i in ids]
        size = sum(8 + (len(x) if op == R.E_ARGS else 0) for op, x in m.events)
        if not all(ok) or len(token) < 255 or not p.notes:
            fail("most events, %s: the reference refuses %s, %d bytes, notes %r" % (what, ok, len(token), p.notes))
            continue
        most = max(most, (size, what))
        for b in mine:
            got = b.compile(3, prog)
            if got is not None:
                fail("most events, %s: %s" % (what, got))
            elif [b.accept(i) for i in ids] != [0] * len(ids) or b.events() != m.events or b.notes() != p.notes:
                fail("most events, %s: other events than the reference's, or other notes" % what)
    if not 4000 < most[0] <= room:
        fail("most events: %d bytes, and there is room for %d" % (most[0], room))
    for b in mine:
        b.close()
    print("ok   what one token tells: at most %d bytes in %d cases (%s), and there is room for %d" % (most[0], len(asked), most[1], room))


def many_functions(bins, voc, fail):
    """as many functions as a request may have, in each model's form"""
    names = ["s", "se", "sel", "selfie", "c", "comment", "u", "use", "users"] + ["function_number_%d" % i for i in range(R.MAX_VALUES - 9)]
    kinds = [{"type": "string"}, {"type": "integer", "minimum": 0}, {"type": "boolean"}, {"enum": ["celsius", "kelvin"]}, {"type": "array", "items": {"type": "string"}}, {"type": "number"},
             {"type": "string", "format": "date"}, {"type": ["string", "null"]}, {"type": "object", "properties": {"lat": {"type": "number"}}, "required": ["lat"]}, {"type": "string", "maxLength": 200}]
    schema = json.dumps({"type": "object", "properties": {"parameter_%d" % i: dict(k, description="what it is there for, " * 3) for i, k in enumerate(kinds)}, "required": ["parameter_1"]}).encode()
    tools = [(n.encode(), schema.replace(b"what", n.encode()), 1) for n in names]
    for form in FORMS:
        for choice in ("auto", "required", len(tools) - 1):
            text = form(tools, choice, True, True)
            prog = R.compile_tools(text, voc.toks)
            want = R.mask_brute(R.Matcher(prog), voc)
            for b in bins:
                got = b.compile(3, text)
                if got is not None or b.notes() != prog.notes:
                    fail("%d functions, %s: %s" % (len(tools), form, got))
                elif b.mask(len(voc.toks))[:2] != want:
                    fail("%d functions, %s: another mask" % (len(tools), form))
    print("ok   %d functions with %d parameters each, in %d forms" % (len(tools), len(kinds), len(FORMS)))


def frames(cmd, fail):
    """The test program itself: a frame that is larger than its buffers, or cut off, or a number that no token has, ends it with
    status 3, and nothing is read or written past the end (a vocabulary comes from a model's file: --vocab-from)"""
    def token(n, text=None):
        return struct.pack("<H", n) + (b"x" * n if text is None else text)

    def voc(n, body, sample=None, most=None):
        return b"V", struct.pack("<8I", n, n if sample is None else sample, 0, 0, 0, 0, 0, 0)[:most] + body
    good = voc(2, token(1) * 2)
    for name, *asked in (
            ("a frame of 8 MiB and a byte", (b"V", bytes((8 << 20) + 1))), ("a vocabulary's head, cut off", voc(0, b"", most=31)),
            ("tokens that aren't there", voc(3, token(1) * 2)), ("a token that is cut off", voc(2, token(1) + token(200, b"x"))),
            ("half a length", voc(2, token(1) + b"\1")), ("too many tokens", voc(524225, token(0) * 524225)),
            ("ids past the vocabulary", voc(2, token(1) * 2, 3)), ("a schema without its kind", good, (b"C", b"\2\0\0")),
            ("a check of a token that isn't there", good, (b"K", struct.pack("<I", 2))), ("one accepted", good, (b"A", struct.pack("<I", 1 << 31)))):
        p = subprocess.run(cmd, input=b"".join(op + struct.pack("<I", len(b)) + b for op, b in asked), capture_output=True, timeout=60)
        if p.returncode != 3 or len(p.stdout) != 8 * (len(asked) - 1):
            fail("the test program, %s: status %d, %d bytes" % (name, p.returncode, len(p.stdout)))
    p = subprocess.run(cmd, input=b"".join(op + struct.pack("<I", len(b)) + b for op, b in [voc(524224, token(0) * 524223 + token(1))]), capture_output=True, timeout=60)
    if p.returncode or p.stdout != struct.pack("<II", 4, 0):
        fail("the test program: the largest vocabulary: status %d" % p.returncode)
    print("ok   the test program ends at 10 frames that have no room, or are cut off")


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
    ap.add_argument("--tools", type=int, default=0, help="only this many programs for tools")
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
    if not (args.tools or args.patterns or args.deep):
        for b in bins:
            frames(b.cmd, fail)
    if args.tools:
        voc, extra = tools_vocab(voc)
        for i, b in enumerate(bins):
            b.close()
            bins[i] = Bin(b.cmd)
            if bins[i].vocab(voc, extra) != 0:
                fail("vocab")
        tools_walks(bins, voc, rng, fail, args.tools, args.steps)
        xml_texts(bins, voc, random.Random(args.seed), fail, 5 * args.tools)
        gemma_texts(bins, voc, random.Random(args.seed), fail, 5 * args.tools)
        deep_calls(bins, voc, random.Random(args.seed), fail, args.tools)
        many_functions(bins, voc, fail)
        errors_inside(bins, voc, random.Random(args.seed), fail, 60)
        long_token(bins, voc, fail)
        most_events(bins, fail)
        one_name(bins, fail)
        line_begins(bins, voc, random.Random(args.seed), fail, 2 * args.tools)
        for b in bins:
            b.close()
        print("%d failures" % fails)
        return 1 if fails else 0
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
    big = b'{"type": "string", "description": "' + b"x" * 131090 + b'"}'
    for b in bins:
        if b.compile(2, big) != "schema too large (at most 131072 bytes)":
            fail("schema over 131072 bytes")

    if args.patterns or args.deep:
        if args.patterns:
            classes(bins, fail)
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
        classes(bins, fail)
        pattern_walks(bins, voc, random.Random(args.seed), fail, 20 * args.walks)
        deep_walks(bins, voc, random.Random(args.seed), fail, 20 * args.walks)
        enum_cases(bins, random.Random(args.seed), fail, 100 * args.walks)
        halves(bins, random.Random(args.seed), fail, 300 * args.walks)
        names_twice(bins, random.Random(args.seed), fail, 300 * args.walks)
        voc, extra = tools_vocab(voc)
        for i, b in enumerate(bins):                    # (the tables are made once a process)
            b.close()
            bins[i] = Bin(b.cmd)
            if bins[i].vocab(voc, extra) != 0:
                fail("vocab")
        tools_walks(bins, voc, rng, fail, 12 * args.walks, args.steps)
        xml_texts(bins, voc, random.Random(args.seed), fail, 40 * args.walks)
        gemma_texts(bins, voc, random.Random(args.seed), fail, 40 * args.walks)
        deep_calls(bins, voc, random.Random(args.seed), fail, 15 * args.walks)
        many_functions(bins, voc, fail)
        errors_inside(bins, voc, random.Random(args.seed), fail, 60)
        long_token(bins, voc, fail)
        most_events(bins, fail)
        one_name(bins, fail)
        line_begins(bins, voc, random.Random(args.seed), fail, 150)
    for b in bins:
        b.close()
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
