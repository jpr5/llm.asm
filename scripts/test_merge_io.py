import builtins
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import merge_safetensors as merge
from test_merge_safetensors import make_shard, write_shard


class MergeIOTests(unittest.TestCase):
    def test_invalid_headers_preserve_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "in", Path(tmp) / "out"
            dest.write_bytes(b"original")
            for data in (b"short", b"\xff" * 8, struct.pack("<Q", 1) + b"{"):
                source.write_bytes(data)
                with patch("sys.argv", ["merge", str(dest), str(source)]), redirect_stderr(StringIO()):
                    self.assertEqual(merge.main(), 2)
                self.assertEqual(dest.read_bytes(), b"original")

    def test_grouped_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "in", Path(tmp) / "out"
            write_shard(source, b'{"x":{"dtype":"U8","shape":[3],"data_offsets":[3,6]},'
                                b'"y":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}', b"abcdef")
            with patch("sys.argv", ["merge", str(dest), str(source)]), patch.object(merge, "CHUNK", 2), \
                    patch.object(merge, "open", wraps=builtins.open) as opened:
                self.assertEqual(merge.main(), 0)
            self.assertEqual(sum(c.args[0] == str(source) for c in opened.call_args_list), 1)
            self.assertTrue(dest.read_bytes().endswith(b"defabc"))


class _Tap:
    """Output file that calls back once, just before the first tensor bytes are written."""

    def __init__(self, raw, first, callback):
        self.raw, self.first, self.callback = raw, first, callback

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.raw.close()

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def write(self, data):
        if self.callback and bytes(data) == self.first:
            self.callback()
            self.callback = None
        return self.raw.write(data)


class ShardChangeTests(unittest.TestCase):
    def assert_merge_fails(self, interfere, data=b"abcdef", chunk=2):
        for previous in (None, b"previous good output"):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                source, dest = directory / "in", directory / "out"
                make_shard(source, "x", data)
                # An old timestamp, so that a later write is visible on any clock.
                os.utime(source, (1, 1))
                if previous is not None:
                    dest.write_bytes(previous)
                entries = set(directory.iterdir())
                stderr = StringIO()
                with patch("sys.argv", ["merge", str(dest), str(source)]), \
                        patch.object(merge, "CHUNK", chunk), interfere(source), \
                        redirect_stderr(stderr), redirect_stdout(StringIO()):
                    code = merge.main()
                self.assertNotEqual(code, 0)
                self.assertIn(str(source), stderr.getvalue())
                self.assertEqual(dest.read_bytes() if dest.exists() else None, previous)
                self.assertEqual(set(directory.iterdir()), entries)

    def test_shard_replaced_between_check_and_copy(self):
        def interfere(source):
            real = tempfile.TemporaryDirectory

            # The merge makes its temporary directory after every header is checked.
            def replace_then_make(*args, **kwargs):
                other = source.with_name("other")
                make_shard(other, "x", b"uvwxyz")
                os.replace(other, source)
                return real(*args, **kwargs)
            return patch.object(merge.tempfile, "TemporaryDirectory", side_effect=replace_then_make)
        self.assert_merge_fails(interfere)

    def change_during_copy(self, change, data=b"abcdef", chunk=2):
        def interfere(source):
            def tapped_open(path, mode="r"):
                f = builtins.open(path, mode)
                return _Tap(f, data[:chunk], lambda: change(source)) if "w" in mode else f
            return patch.object(merge, "open", side_effect=tapped_open)
        self.assert_merge_fails(interfere, data, chunk)

    def test_shard_rewritten_during_copy(self):
        def rewrite_tail(source):
            with builtins.open(source, "r+b") as f:
                f.seek(-2, os.SEEK_END)
                f.write(b"ZZ")
        self.change_during_copy(rewrite_tail)

    def test_shard_cut_short_during_copy(self):
        # Larger than any read buffer, so the missing bytes were not read yet.
        data = b"ab" + bytes(1 << 22)
        self.change_during_copy(lambda source: os.truncate(source, source.stat().st_size // 2),
                                data, 1 << 16)
