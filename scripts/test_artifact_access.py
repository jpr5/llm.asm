#!/usr/bin/env python3
"""test_artifact_access.py -- a model file that a script writes over an old one can be read by nobody who couldn't read the old
one, and what is written beside a file goes through no link that somebody left there."""
import contextlib
import io
import os
import stat
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import atomic_output  # noqa: E402
import merge_safetensors  # noqa: E402
import tiecrc  # noqa: E402

LINUX = sys.platform == "linux"
NOBODY = 65534


def acl(other, owner=6):
    """An access list as Linux keeps it: rw for the owner (and x in one for a folder), r for the group, and for the user NOBODY what is given"""
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *e) for e in
                                           ((1, owner, 0xFFFFFFFF), (2, other, NOBODY), (4, 4, 0xFFFFFFFF), (0x10, 4, 0xFFFFFFFF), (0x20, 0, 0xFFFFFFFF)))


def shard(path):
    head = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"abcd")


class Access(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        self.out = os.path.join(self.d, "model")
        self.addCleanup(os.umask, os.umask(0o022))
        shard(os.path.join(self.d, "shard"))

    def write(self):
        """the ways a file is replaced: each gives the modes that were seen on the way"""
        def plain():
            with atomic_output.atomic_output(self.out) as f:
                f.write(b"new")
                return [stat.S_IMODE(os.fstat(f.fileno()).st_mode)]

        def merge():
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as e, \
                    mock.patch.object(sys, "argv", ["merge", self.out, os.path.join(self.d, "shard")]):
                self.assertEqual(merge_safetensors.main(), 0, e.getvalue())
            return []
        return plain, merge

    def old(self, mode):
        if os.path.exists(self.out):
            os.unlink(self.out)
        with open(self.out, "wb") as f:
            f.write(b"old")
        os.chmod(self.out, mode)

    def mode(self):
        with open(self.out, "rb") as f:
            self.assertNotEqual(f.read(3), b"old")
        return stat.S_IMODE(os.stat(self.out).st_mode)

    def test_mode(self):
        for way in self.write():
            for mode in (0o600, 0o640, 0o644, 0o660):
                self.old(mode)
                for seen in way():
                    self.assertEqual(seen & ~0o600, 0)
                self.assertEqual(self.mode(), mode, way.__name__)

    def test_new(self):
        with atomic_output.atomic_output(self.out) as f:
            f.write(b"new")
        self.assertEqual(self.mode(), 0o644)

    def test_a_group_that_it_cannot_have(self):
        other = [g for g in os.getgroups() if g != os.stat(self.d).st_gid]
        for way in self.write():
            self.old(0o640)
            # (as if the old one were another group's that this user isn't in)
            with mock.patch("os.fchown", side_effect=PermissionError("no")), mock.patch.object(atomic_output, "keep_access", self.foreign(atomic_output.keep_access)), \
                    mock.patch.object(merge_safetensors, "keep_access", self.foreign(atomic_output.keep_access)), contextlib.redirect_stdout(io.StringIO()):
                way()
            self.assertEqual(self.mode(), 0o600, way.__name__)
            if other:                       # and one that it can have
                self.old(0o640)
                os.chown(self.out, -1, other[0])
                way()
                self.assertEqual((self.mode(), os.stat(self.out).st_gid), (0o640, other[0]), way.__name__)

    @staticmethod
    def foreign(keep):
        def wrapped(fd, old, acl_):
            l = list(old)
            l[5] += 1
            return keep(fd, os.stat_result(l), acl_)
        return wrapped

    @unittest.skipUnless(LINUX, "access lists are Linux's here")
    def test_access_list(self):
        for way in self.write():
            self.old(0o600)
            os.setxattr(self.out, atomic_output.ACL, acl(0))        # its group may read it, one user of the group not
            way()
            self.assertEqual(os.getxattr(self.out, atomic_output.ACL), acl(0), way.__name__)
            # the folder gives new files a list that lets that user read, and the old file had none
            self.old(0o640)
            os.setxattr(self.d, "system.posix_acl_default", acl(4, 7))
            way()
            os.removexattr(self.d, "system.posix_acl_default")
            self.assertIsNone(atomic_output.acl_of(self.out), way.__name__)
            self.assertEqual(self.mode(), 0o640)

    def test_no_link_is_followed(self):
        other = os.path.join(self.d, "precious")
        with open(other, "wb") as f:
            f.write(b"precious")
        crc = os.path.join(self.d, "shard.crc")
        for link in (os.symlink, os.link):
            for name in (crc + ".part", crc):
                link(other, name)
                with mock.patch.object(sys, "argv", ["tiecrc.py", "write", os.path.join(self.d, "shard")]), contextlib.redirect_stdout(io.StringIO()):
                    tiecrc.main()
                with open(other, "rb") as f:
                    self.assertEqual(f.read(), b"precious", (link.__name__, name))
                self.assertFalse(os.path.islink(crc))
                self.assertEqual(stat.S_IMODE(os.stat(crc).st_mode), 0o644)
                with open(os.path.join(self.d, "shard"), "rb") as f, open(crc, "rb") as s:
                    self.assertIsNone(tiecrc.check(f.read(), s.read()))
                for n in (crc, crc + ".part"):
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(n)
        self.assertEqual(sorted(os.listdir(self.d)), ["precious", "shard"])


if __name__ == "__main__":
    unittest.main()
