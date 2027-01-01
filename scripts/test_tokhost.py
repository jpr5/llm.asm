#!/usr/bin/env python3
"""tools/tokhost.py: uploads and downloads, names in the store that are links, how much it takes, and the address it listens on."""
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/tokhost.py"
spec = importlib.util.spec_from_file_location("tokhost", TOOL)
tokhost = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tokhost)
KEY, TID = 0x1234, b"abc"


def packet(kind, off=0, total=0, data=b"", n=None, tid=TID, key=KEY):
    return tokhost.HDR.pack(tokhost.MAGIC, kind, tid, key, off, total, len(data) if n is None else n) + data


MOST = 30                                       # seconds for one test; each needs a fraction of one


def too_long(*a):
    raise AssertionError(f"not done after {MOST} s: tokhost.py waits for a name in the store that is a pipe or a link")


class Store(unittest.TestCase):
    def setUp(self):
        signal.signal(signal.SIGALRM, too_long)
        signal.alarm(MOST)
        self.addCleanup(signal.alarm, 0)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.store = self.root / "store"
        self.store.mkdir(mode=0o700)
        self.other = self.root / "other"
        self.other.write_bytes(b"not a log")
        self.blob = self.store / f"{KEY:08x}.tok"
        self.part = self.store / f"{KEY:08x}.tok.{TID.hex()}.part"
        tokhost.done.clear()
        tokhost.taken.clear()

    def ask(self, *a, **k):
        return tokhost.handle(packet(*a, **k), str(self.store), lambda m: None)

    def put(self, data, tid=TID):
        for off in range(0, len(data), 1024):
            r = self.ask(tokhost.PUT, off, len(data), data[off:off + 1024], tid=tid)
            self.assertEqual(r[4], tokhost.ACK)

    def test_round_trip(self):
        self.assertEqual(self.ask(tokhost.GET, n=1024)[4], tokhost.NONE)
        data = bytes(range(256)) * 10
        self.put(data)
        got = b"".join(self.ask(tokhost.GET, off, n=1024)[tokhost.HDR.size:] for off in range(0, len(data), 1024))
        self.assertEqual(got, data)
        self.assertEqual(self.blob.stat().st_mode & 0o777, 0o600)
        # the last chunk again, as when its ACK was lost; a new upload replaces the blob
        self.assertEqual(self.ask(tokhost.PUT, 2048, len(data), data[2048:])[4], tokhost.ACK)
        self.put(b"new", tid=b"def")
        self.assertEqual(self.blob.read_bytes(), b"new")

    def test_repeated_chunk_and_gap(self):
        first = bytes(1024)
        self.assertEqual(self.ask(tokhost.PUT, 0, 3000, first)[4], tokhost.ACK)
        self.assertEqual(self.ask(tokhost.PUT, 0, 3000, first)[4], tokhost.ACK)
        self.assertIsNone(self.ask(tokhost.PUT, 0, 3000, b"x" * 1024))
        self.assertIsNone(self.ask(tokhost.PUT, 2048, 3000, bytes(952)))

    def test_names_that_are_links(self):
        for link in (os.symlink, os.link):
            with self.subTest(link=link.__name__):
                link(self.other, self.blob)
                self.assertRaises(OSError, self.ask, tokhost.GET, n=1024)
                self.blob.unlink()
                link(self.other, self.part)
                self.assertRaises(OSError, self.ask, tokhost.PUT, 0, 4, b"data")
                self.part.unlink()
                self.assertEqual(self.other.read_bytes(), b"not a log")

    def test_link_to_nothing(self):
        os.symlink(self.root / "new", self.part)
        self.assertRaises(OSError, self.ask, tokhost.PUT, 0, 4, b"data")
        self.assertFalse((self.root / "new").exists())

    def test_fifo(self):
        os.mkfifo(self.blob)
        self.assertRaises(OSError, self.ask, tokhost.GET, n=1024)

    def full(self, **limits):
        for k, v in limits.items():
            self.addCleanup(setattr, tokhost, k, getattr(tokhost, k))
            setattr(tokhost, k, v)

    def test_no_more_names_than_that(self):
        self.full(MAX_NAMES=3)
        taken = [self.ask(tokhost.PUT, 0, 1, b"x", key=k) is not None for k in range(9)]
        self.assertEqual((taken.count(True), len(list(self.store.iterdir()))), (3, 3))
        # unfinished ones count, too, and one that is there can still be read
        self.assertIsNone(self.ask(tokhost.PUT, 0, 2, b"x", key=99))
        self.assertEqual(self.ask(tokhost.GET, n=1, key=0)[4], tokhost.DATA)

    def test_no_more_bytes_than_that(self):
        self.full(MAX_STORE=3000)
        self.assertIsNone(self.ask(tokhost.PUT, 0, 3001, bytes(1024), key=1))
        # many that begin small, and then all grow
        for k in range(9):
            self.assertIsNotNone(self.ask(tokhost.PUT, 0, 2900, b"x", key=k))
        for k in range(9):
            self.ask(tokhost.PUT, 1, 2900, bytes(1024), key=k)
        self.assertLessEqual(sum(f.stat().st_size for f in self.store.iterdir()), 3000)
        # the same after a new start of the program
        tokhost.taken.clear()
        self.assertIsNone(self.ask(tokhost.PUT, 1, 2900, bytes(1024), key=8))

    def refused(self, *args):
        r = subprocess.run([sys.executable, TOOL, "--port", "0", *args], capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 2, r.stderr)
        return r.stderr

    def test_every_spelling_of_all_interfaces(self):
        for bind in ("0.0.0.0", "", "0", "0.0", "0x0", "00.0.0.0"):
            with self.subTest(bind=bind):
                self.assertIn("--allow", self.refused("--dir", str(self.store), "--bind", bind))

    def test_store_open_to_everyone(self):
        self.store.chmod(0o777)
        self.assertIn("writable by every user", self.refused("--dir", str(self.store)))

    def test_starts(self):
        p = subprocess.Popen([sys.executable, TOOL, "--port", "0", "--dir", str(self.store), "--bind", "0", "--allow", "127.1"],
                             stdout=subprocess.PIPE, text=True)
        try:
            self.assertIn("tokhost: udp/0.0.0.0", p.stdout.readline())
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


if __name__ == "__main__":
    unittest.main()
