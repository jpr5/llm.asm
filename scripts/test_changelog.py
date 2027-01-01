#!/usr/bin/env python3
"""changelog.py on a small repository of its own: what check refuses, and what fold writes."""
import os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changelog as c

OLD = "# Changelog\n\nNewest first.\n\n## v0.1.0 (May 1, 2026)\n\n**New**\n- One.\n"


class Changelog(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = t.name
        self.git("init", "-q", "-b", "main")
        self.commit({"CHANGELOG.md": OLD, "changelog.d/README.md": "How.\n"})
        self.git("checkout", "-q", "-b", "work")

    def git(self, *a):
        subprocess.run(("git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "-c", "commit.gpgsign=false") + a, check=True, stdout=subprocess.DEVNULL)

    def commit(self, files):
        for name, text in files.items():
            p = os.path.join(self.root, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def read(self, name):
        with open(os.path.join(self.root, name)) as f:
            return f.read()

    def test_a_branch_leaves_the_changelog_alone(self):
        self.commit({"changelog.d/work.md": "## Added\n- Two.\n"})
        c.check(self.root, "main")
        self.commit({"CHANGELOG.md": OLD + "- Mine.\n"})
        with self.assertRaisesRegex(c.Bad, "edits CHANGELOG.md"):
            c.check(self.root, "main")

    def test_fold(self):
        self.commit({"changelog.d/a.md": "## Fixed\n- A fault.\n\n## Upgrade notes\n- Look\n  here.\n",
                     "changelog.d/b.md": "## Added\n- Two.\n\n## Fixed\n- Another.\n"})
        self.git("checkout", "-q", "-B", "main")
        self.git("checkout", "-q", "-B", "work")
        c.fold(self.root, "v0.2.0", "June 1, 2026")
        self.assertEqual(self.read("CHANGELOG.md"), OLD.replace("## v0.1.0", (
            "## v0.2.0 (June 1, 2026)\n\n**Before you upgrade**\n- Look\n  here.\n\n**New**\n- Two.\n\n"
            "**Fixed**\n- A fault.\n- Another.\n\n## v0.1.0")))
        self.assertEqual(os.listdir(os.path.join(self.root, "changelog.d")), ["README.md"])
        self.commit({})
        c.check(self.root, "main")

    def test_form(self):
        for text, why in (("- No heading.\n", "before the first"), ("## New\n- x\n", "one of"), ("## Fixed\n", "nothing under"),
                          ("## Fixed\n- x\n## Fixed\n- y\n", "twice"), ("## Fixed\nx\n", "begins with"), ("", "nothing in it")):
            with self.assertRaisesRegex(c.Bad, why):
                c.parse("f", text)


if __name__ == "__main__":
    unittest.main()
