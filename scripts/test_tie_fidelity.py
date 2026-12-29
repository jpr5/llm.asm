"""tie_fidelity.py's workspace is its user's alone, and the container sees the two files it reads and the folder it writes to."""
import os
import stat
import tempfile
import unittest
from unittest import mock

import tie_fidelity as tf


class Workspace(unittest.TestCase):
    def test_private_and_gone_at_the_end(self):
        old = os.umask(0)
        try:
            tmp, work, out = tf.workspace()
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(os.stat(work).st_mode), 0o700)
        self.assertEqual(os.path.dirname(out), work)
        tmp.cleanup()
        self.assertFalse(os.path.exists(work))

    def test_narrow_mounts(self):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            for n in ("asm-llm", "mine:1.gguf"):
                open(os.path.join(d, n), "w").close()
            os.mkdir(d + "/out")
            with mock.patch.object(tf.subprocess, "run") as run:
                run.return_value = mock.Mock(returncode=0, stdout=b"", stderr=b"")
                tf.run_engine("arm64", d + "/asm-llm", d + "/mine:1.gguf", ["-n", "1"], d + "/out")
                a = run.call_args[0][0]
                self.assertNotIn("-v", a)
                self.assertEqual([a[i + 1] for i, x in enumerate(a) if x == "--mount"], [
                    "type=bind,src=%s/asm-llm,dst=/e/asm-llm,readonly" % d, "type=bind,src=%s/mine:1.gguf,dst=/m/model.gguf,readonly" % d,
                    "type=bind,src=%s/out,dst=/o" % d])
                self.assertEqual(a[-5:], ["/e/asm-llm", "-m", "/m/model.gguf", "-n", "1"])
                with self.assertRaises(SystemExit):
                    tf.run_engine("arm64", d + "/asm-llm", d + "/a,dst=x.gguf", [], d + "/out")


if __name__ == "__main__":
    unittest.main()
