#!/usr/bin/env python3
"""Exercise the .asmbin load checks (model_check) through the asm-llm CLI.

    make inference
    python3 scripts/test_model_check.py [build/asm-llm]

Builds a small valid .asmbin (dim 32, 1 layer, random weights, ~14 MB) in a
temporary directory, then damages one header or tokenizer field at a time:
every damaged file must be refused with exit 2 and its own error line, and
the undamaged v1 and v2 files must load and run.
"""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "aarch64/tests"))
from gen_synth_model import q4_0_matrix, q4k_matrix, q8_matrix  # noqa: E402

BINARY = ROOT / "build/asm-llm"

VOCAB = 151669                  # smallest vocabulary with the Qwen3 special tokens
DIM = 32
HT_SLOTS = 1 << 19
U64 = (1 << 64) - 1

# .asmbin header fields: name -> (offset, struct format)
HDR = {
    "version": (4, "<I"), "dim": (8, "<I"), "n_layers": (16, "<I"), "vocab": (32, "<I"),
    "max_seq": (36, "<I"), "flags": (60, "<I"),
    "off_tokenizer": (64, "<Q"), "off_embed": (72, "<Q"), "off_layers": (80, "<Q"),
    "layer_stride": (88, "<Q"), "off_final_norm": (96, "<Q"), "file_size": (104, "<Q"),
    "off_lm_head": (112, "<Q"), "q4_mask": (120, "<I"),
}
# tokenizer section header: table -> (offset of its u64 field, table bytes)
TOK = {
    "b2t": (0, 256 * 4), "offsets": (8, (VOCAB + 1) * 4), "bytes": (16, 256), "ht": (24, HT_SLOTS * 16),
}

MSG_SHORT = "error: model file is shorter than the 128-byte .asmbin header\n"
MSG_TRUNC = "error: model file is shorter than its header says (truncated or incomplete copy)\n"
MSG_TIEDHEAD = "error: model header sets both tied embeddings and an lm_head offset\n"
MSG_LMHEAD = "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header\n"
MSG_NOHEAD = "error: model header has neither tied embeddings nor an lm_head\n"
MSG_RANGE = "error: a tensor in the model header lies outside the file\n"
MSG_TOKHDR = "error: tokenizer section header lies outside the file\n"
MSG_TOK = "error: a tokenizer table lies outside the file\n"
MSG_TOKOFFS = "error: tokenizer token offsets descend or run past the token bytes\n"
MSG_FLAGS = "error: model header sets a flag that this engine does not know, or per-layer Q4_K groups without Q4_K layers\n"
MSG_TAIL = "error: a layer's tail word sets a bit other than those of its Q4_K groups\n"
MSG_TOKIDS = "error: a token id in the tokenizer tables is outside the vocabulary, or the merge table is full\n"


def align64(n):
    return (n + 63) & ~63


def put_weights(data, rng, embed, layer, norm, dim, mats, tail=0):
    """Weights that give each token a score of its own: all zeros give equal scores, which the engines refuse.
    EMBED: (offset, kind); MATS: (offset, kind) of Q, K, V, O, gate, up, down, each [dim, dim]; TAIL: the groups with
    Q4_K rows, one after the other from the start of the group's first slot."""
    def rows(kind, count, scale):
        if kind in ("q8", "q8f"):
            return q8_matrix(rng, count, dim, scale / 73, kind == "q8")
        return (q4k_matrix if kind == "q4k" else q4_0_matrix)(rng, count, dim, scale / 4.6)

    def put(at, raw):
        data[at:at + len(raw)] = raw
    put(embed[0], rows(embed[1], VOCAB, 4 / dim ** 0.5))
    for at, n in ((layer, 4 * dim), (norm, dim)):
        put(at, rng.uniform(0.7, 1.3, n).astype("<f4").tobytes())
    for bit, group in enumerate(((0, 1, 2), (3,), (4, 5), (6,))):
        if tail >> bit & 1:
            put(layer + mats[group[0]][0], rows("q4k", len(group) * dim, 1.5 / dim ** 0.5))
            continue
        for i in group:
            put(layer + mats[i][0], rows(mats[i][1], dim, 1.5 / dim ** 0.5))


def make_asmbin(version):
    """A valid file: every token 0..255 is one byte, no merges."""
    shift = 4 if version == 2 else 3
    row = DIM + (DIM >> shift)
    tok = bytearray(64)
    pos = 64
    for name, data in (
            ("b2t", struct.pack("<256I", *range(256))),
            ("offsets", struct.pack(f"<{VOCAB + 1}I", *(min(i, 256) for i in range(VOCAB + 1)))),
            ("bytes", bytes(range(256))),
            ("ht", struct.pack("<QII", 0, 0, 0xFFFFFFFF) * HT_SLOTS)):
        struct.pack_into("<Q", tok, TOK[name][0], pos)
        tok += data
        tok += bytes(align64(len(tok)) - len(tok))
        pos = len(tok)

    kind = "q8" if version == 2 else "q8f"
    layer = 4 * (2 * DIM + 2 * DIM)                     # 4 norm vectors
    mats = []
    for _ in range(7):                                  # 7 [32, 32] matrices
        mats.append((align64(layer), kind))
        layer = align64(layer) + DIM * row
    layer = align64(layer)

    off_tok = 128
    off_embed = align64(off_tok + len(tok))
    off_layers = align64(off_embed + VOCAB * row)
    off_norm = off_layers + layer
    size = align64(off_norm + DIM * 4)
    flags = 1 | 2 | (4 if version == 2 else 0)          # tied, QK-norm, fp16 scales
    header = struct.pack(
        "<4sIIIIIIIIIffIIIIQQQQQQ16s", b"ASML", version, DIM, DIM, 1, 1, 1, DIM, VOCAB, 64,
        1e-6, 1e6, 151645, 151643, HT_SLOTS - 1, flags,
        off_tok, off_embed, off_layers, layer, off_norm, size, bytes(16))
    data = bytearray(size)
    data[:128] = header
    data[off_tok:off_tok + len(tok)] = tok
    put_weights(data, np.random.default_rng(version), (off_embed, kind), off_layers, off_norm, DIM, mats)
    return data


def get(data, at, fmt):
    return struct.unpack_from(fmt, data, at)[0]


V4_DIM = 64


def v4_layer_rows(dim, q4_mask):
    """Return (offset, row stride) of Q, K, V, O, gate, up, down; and the layer stride."""
    layer = 16 * dim                                  # 4 norm vectors
    rows = []
    for proj in range(7):
        row = (dim >> bool((q4_mask or 0x7F) & (1 << proj))) + (dim >> 4)
        layer = align64(layer)
        rows.append((layer, row))
        layer += dim * row
    return rows, align64(layer)


def make_asmbin_v4(*, q4_mask=0x7F, q4_embed=False, q4k=False, tail=None, weights=True):
    """Valid tied v4 model with a single layer. TAIL: Q4_K groups per layer (every matrix has a Q8_0 slot), and
    this is the layer's tail word. WEIGHTS false: all zeros, for a caller that puts its own in."""
    if tail is not None:
        q4_mask, q4k = 0x80, True         # (no bit of the seven)
    dim = 256 if q4k else V4_DIM
    row_embed = (dim >> q4_embed) + (dim >> 4)
    tok = bytearray(64)
    pos = 64
    for name, data in (
            ("b2t", struct.pack("<256I", *range(256))),
            ("offsets", struct.pack(f"<{VOCAB + 1}I", *(min(i, 256) for i in range(VOCAB + 1)))),
            ("bytes", bytes(range(256))),
            ("ht", struct.pack("<QII", 0, 0, 0xFFFFFFFF) * HT_SLOTS)):
        struct.pack_into("<Q", tok, TOK[name][0], pos)
        tok += data
        tok += bytes(align64(len(tok)) - len(tok))
        pos = len(tok)

    q4 = "q4k" if q4k else "q4"
    at, layer = v4_layer_rows(dim, q4_mask)
    mats = [(o, q4 if (q4_mask or 0x7F) >> i & 1 else "q8") for i, (o, _) in enumerate(at)]
    if tail is not None:
        q4_mask, layer = 0, layer + 64
    off_tok = 128
    off_embed = align64(off_tok + len(tok))
    off_layers = align64(off_embed + VOCAB * row_embed)
    off_norm = off_layers + layer
    size = align64(off_norm + dim * 4)
    flags = 1 | 2 | 4 | 8                 # tied, QK-norm, fp16, Q4_LAYERS
    flags |= (16 if q4_embed else 0) | (32 if q4k else 0) | (128 if tail is not None else 0)
    header = struct.pack(
        "<4sIIIIIIIIIffIIIIQQQQQQQI4s", b"ASML", 4, dim, dim, 1, 1, 1, dim, VOCAB, 64,
        1e-6, 1e6, 151645, 151643, HT_SLOTS - 1, flags,
        off_tok, off_embed, off_layers, layer, off_norm, size,
        0, q4_mask, bytes(4))
    data = bytearray(size)
    data[:128] = header
    data[off_tok:off_tok + len(tok)] = tok
    if weights:
        put_weights(data, np.random.default_rng(4), (off_embed, "q4" if q4_embed else "q8"), off_layers, off_norm, dim, mats,
                    tail or 0)
    if tail is not None:
        struct.pack_into("<I", data, off_layers + layer - 64, tail)
    return data


def make_untied_q4_embed():
    """v4 with Q4 layers, Q4-embed flag, and an untied (Q8) lm_head — inconsistent."""
    data = bytearray(make_asmbin_v4())
    off_lm_head = len(data)
    size = align64(off_lm_head + VOCAB * (V4_DIM + (V4_DIM >> 4)))
    data += bytes(size - off_lm_head)
    flags = (get(data, *HDR["flags"]) & ~1) | 16  # clear tied, set FLAG_Q4_EMBED
    for name, value in (("flags", flags), ("off_lm_head", off_lm_head), ("file_size", size)):
        struct.pack_into(HDR[name][1], data, HDR[name][0], value)
    return data

class ModelCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.path = Path(cls.directory.name) / "model.asmbin"
        cls.base = {version: bytes(make_asmbin(version)) for version in (1, 2)}
        cls.size = len(cls.base[2])
        cls.off_tok = get(cls.base[2], *HDR["off_tokenizer"])
        cls.tok_room = cls.size - cls.off_tok

    def run_model(self, data):
        self.path.write_bytes(data)
        return subprocess.run(
            [BINARY, "-m", self.path, "--tokens", "1,2", "-n", "2", "-t", "1"],
            capture_output=True, timeout=30,
        )

    def refused(self, message, edit=None, version=2, truncate=None):
        data = bytearray(self.base[version])
        if edit:
            edit(data)
        result = self.run_model(data[:truncate])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stderr.decode(), message)
        self.assertEqual(result.stdout, b"")

    def header(self, name, value):
        return lambda data: struct.pack_into(HDR[name][1], data, HDR[name][0], value)

    def tok_table(self, name, value):
        return lambda data: struct.pack_into("<Q", data, self.off_tok + TOK[name][0], value)

    def tok_offset(self, index, value):
        def edit(data):
            table = self.off_tok + get(data, self.off_tok + TOK["offsets"][0], "<Q")
            struct.pack_into("<I", data, table + index * 4, value)
        return edit

    def test_misaligned_layers_rejected(self):
        off_layers = get(self.base[2], *HDR["off_layers"])
        stride = get(self.base[2], *HDR["layer_stride"])
        self.refused(MSG_RANGE, self.header("off_layers", off_layers - 1))
        self.refused(MSG_RANGE, self.header("layer_stride", stride + 1))

    def test_valid_files_load(self):
        for version in (1, 2):
            with self.subTest(version=version):
                result = self.run_model(self.base[version])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_flags_without_a_meaning(self):
        """A flag that no exporter of this project writes is refused, on x86-64 and ARM64 alike."""
        for version in (1, 2):
            flags = get(self.base[version], *HDR["flags"])
            for bit in (6, 7, 8, 15, 16, 31):
                with self.subTest(version=version, bit=bit):
                    self.refused(MSG_FLAGS, self.header("flags", flags | 1 << bit), version)
        if BINARY.parent.name == "avx1":
            return                                      # (no Q4_K there)
        whole = make_asmbin_v4(q4k=True)
        flags = get(whole, *HDR["flags"])
        for value in (flags | 64, flags | 256, flags & ~8 | 128, flags & ~32 | 128):
            with self.subTest(flags=value):
                data = bytearray(whole)
                self.header("flags", value)(data)
                self.wrong(data, MSG_FLAGS)

    def wrong(self, data, message):
        result = self.run_model(data)
        self.assertEqual((result.returncode, result.stderr.decode(), result.stdout), (2, message, b""))

    def test_tail_words(self):
        """The word at a layer's end names its Q4_K groups (bits 0 to 3) and nothing else."""
        if BINARY.parent.name == "avx1":
            return
        for tail in (0, 1, 8, 15):
            with self.subTest(tail=tail):
                result = self.run_model(make_asmbin_v4(tail=tail))
                self.assertEqual(result.returncode, 0, result.stderr)
        for bit in (4, 5, 6, 7, 8, 9, 12, 31):
            with self.subTest(bit=bit):
                self.wrong(make_asmbin_v4(tail=1 << bit), MSG_TAIL)
                self.wrong(make_asmbin_v4(tail=15 | 1 << bit), MSG_TAIL)

    def test_file_shorter_than_header(self):
        for size in (1, 64, 127):
            with self.subTest(size=size):
                self.refused(MSG_SHORT, truncate=size)
        self.refused(MSG_TRUNC, truncate=128)
        self.refused(MSG_TRUNC, truncate=256)
        self.refused(MSG_TRUNC, truncate=self.size - 1)

    def test_lm_head(self):
        # off_lm_head 0 with the tied flag is the accepted case (test_valid_files_load). Upstream's
        # rules: tied and an offset; untied and none; an offset not 64-byte aligned or inside the
        # header; an untied head that does not fit the file; a Q4 embedding with an untied head.
        for version in (1, 2):
            with self.subTest(version=version):
                self.refused(MSG_TIEDHEAD, self.header("off_lm_head", self.size - 4096), version)
        self.refused(MSG_TIEDHEAD, self.header("off_lm_head", U64))

        def untied(off, flags=2 | 4):
            def edit(data):
                self.header("flags", flags)(data)
                self.header("off_lm_head", off)(data)
            return edit
        self.refused(MSG_NOHEAD, self.header("flags", 2 | 4))
        for off in (64, 96, 0x1001, self.size - 4095):
            with self.subTest(off_lm_head=off):
                self.refused(MSG_LMHEAD, untied(off))
        for off in (self.size - 4096, align64(self.size), 1 << 63, U64 - 63):
            with self.subTest(off_lm_head=off):
                self.refused(MSG_RANGE, untied(off))

    def test_untied_head_loads(self):
        # the embedding's rows again after the file: an untied head that is a copy of the
        # embedding gives the tied file's output
        for version in (1, 2):
            with self.subTest(version=version):
                data = bytearray(self.base[version])
                off_emb = get(data, *HDR["off_embed"])
                shift = 4 if version == 2 else 3
                emb = bytes(data[off_emb:off_emb + VOCAB * (DIM + (DIM >> shift))])
                off = align64(len(data))
                data += bytes(off - len(data)) + emb
                data += bytes(align64(len(data)) - len(data))
                struct.pack_into("<Q", data, HDR["file_size"][0], len(data))
                struct.pack_into("<Q", data, HDR["off_lm_head"][0], off)
                struct.pack_into("<I", data, HDR["flags"][0], get(data, *HDR["flags"]) & ~1)
                tied, untied = self.run_model(bytes(self.base[version])), self.run_model(bytes(data))
                self.assertEqual(untied.returncode, 0, untied.stderr)
                self.assertEqual(untied.stdout, tied.stdout)

    def test_sections_outside_file(self):
        for name, length in (("off_embed", VOCAB * 34), ("off_layers", 0), ("off_final_norm", DIM * 4)):
            for value in sorted({self.size - length + 1, self.size + 1, 1 << 63, U64 - 63, U64}):
                with self.subTest(field=name, value=value):
                    self.refused(MSG_RANGE, self.header(name, value))
        room = self.size - get(self.base[2], *HDR["off_layers"])
        for value in (room + 1, 1 << 63, U64 - 63, U64):
            with self.subTest(layer_stride=value):
                self.refused(MSG_RANGE, self.header("layer_stride", value))

        def layers(data):                       # 255 * stride wraps to a small number
            self.header("n_layers", 255)(data)
            self.header("layer_stride", align64(U64 // 255))(data)
        self.refused(MSG_RANGE, layers)

    def test_tokenizer_header_outside_file(self):
        for value in (self.size - 63, self.size, self.size + 1, 1 << 63, U64 - 63, U64):
            with self.subTest(off_tokenizer=value):
                self.refused(MSG_TOKHDR, self.header("off_tokenizer", value))
        # the last 64 bytes of the file hold a tokenizer header of zeros: its
        # tables do not fit behind it
        self.refused(MSG_TOK, self.header("off_tokenizer", self.size - 64))

    def test_tokenizer_tables_outside_file(self):
        for name, (_, length) in TOK.items():
            if name == "bytes":
                continue
            for value in (self.tok_room - length + 1, self.tok_room + 1, 1 << 63, U64 - length + 1,
                          U64 - self.off_tok + 1, U64):
                with self.subTest(table=name, value=value):
                    self.refused(MSG_TOK, self.tok_table(name, value))
        for value in (self.tok_room + 1, 1 << 63, U64 - self.off_tok + 1, U64):
            with self.subTest(table="bytes", value=value):
                self.refused(MSG_TOK, self.tok_table("bytes", value))
        # tok_bytes starts inside the file but its 256 bytes end past it
        for value in (self.tok_room - 255, self.tok_room):
            with self.subTest(table="bytes", value=value):
                self.refused(MSG_TOKOFFS, self.tok_table("bytes", value))

    def test_token_offsets(self):
        for index, value in ((0, 2), (1, 3), (100, 98), (100, 0xFFFFFFFF), (255, 0x80000000),
                             (VOCAB - 1, 257), (VOCAB, 255), (VOCAB, 0)):
            with self.subTest(index=index, value=value):
                self.refused(MSG_TOKOFFS, self.tok_offset(index, value))
        # ascending, but the last offset says tok_bytes is longer than the file
        for value in (self.tok_room, 0xFFFFFFFF):
            with self.subTest(last=value):
                self.refused(MSG_TOKOFFS, self.tok_offset(VOCAB, value))

    def test_token_ids_in_the_tables(self):
        """Ids the tokenizer would hand to the embedding lookup are checked at load."""
        b2t = self.off_tok + get(self.base[2], self.off_tok + TOK["b2t"][0], "<Q")
        ht = self.off_tok + get(self.base[2], self.off_tok + TOK["ht"][0], "<Q")
        for index, value in ((0, VOCAB), (65, 0xFFFFFFFF), (255, VOCAB + 1)):
            with self.subTest(byte=index, value=value):
                self.refused(MSG_TOKIDS, lambda data: struct.pack_into("<I", data, b2t + 4 * index, value))
        # a used merge slot (rank 0) whose merged id is no token
        for slot, value in ((0, VOCAB), (12345, 0x7FFFFFFF), (HT_SLOTS - 1, 0xFFFFFFFF)):
            with self.subTest(slot=slot, value=value):
                self.refused(MSG_TOKIDS, lambda data: struct.pack_into("<QII", data, ht + 16 * slot, 1, value, 0))
        # every slot used: a lookup of a pair that is not in the table would not end

        def full(data):
            data[ht:ht + 16 * HT_SLOTS] = struct.pack("<QII", (7 << 32) | 7, 7, 5) * HT_SLOTS
        self.refused(MSG_TOKIDS, full)
        # the largest id and one used slot are fine
        data = bytearray(self.base[2])
        struct.pack_into("<I", data, b2t + 4 * 200, VOCAB - 1)
        struct.pack_into("<QII", data, ht + 16 * 99, (300 << 32) | 301, VOCAB - 1, 0)
        result = self.run_model(data)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_tables_at_the_end_of_the_file(self):
        """A table that ends exactly at the end of the file is accepted."""
        data = bytearray(self.base[2]) + bytes(range(256))
        at = self.size
        struct.pack_into(HDR["file_size"][1], data, HDR["file_size"][0], len(data))
        self.tok_table("bytes", at - self.off_tok)(data)
        result = self.run_model(data)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1))
    unittest.main()
