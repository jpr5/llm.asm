#!/usr/bin/env python3
"""test_known_holes_others.py -- known-holes-others.py finds each kind of hole and each gap in the list.  Without a network:
the answers of osv.dev, GitHub, NVIDIA, curl and the others are made up here.  One good checkout, and one mistake at a time."""
import copy, datetime, hashlib, importlib.util, io, contextlib, json, os, subprocess, sys, tempfile, unittest

spec = importlib.util.spec_from_file_location("others", os.path.join(os.path.dirname(os.path.abspath(__file__)), "known-holes-others.py"))
others = importlib.util.module_from_spec(spec)
spec.loader.exec_module(others)

TODAY = datetime.date(2026, 6, 1)
IMAGE = "@sha256:" + hashlib.sha256(b"index").hexdigest()
FILES = {
    "fw.pins": "version 600.10.02\namd-commit abc\namd-file a/b.bin 3 %s\n" % hashlib.sha256(b"amd").hexdigest(),
    "Cargo.lock": '[[package]]\nname = "good"\nversion = "1.0.0"\nsource = "x"\n',
    "deb.lock": "# x\n00 1 pool/main/l/linux/linux-image_7.0-1_amd64.deb\n",
    "list.go": '\t600: {"600.10.01", 11},\n',
    "Dockerfile": "FROM debian:12" + IMAGE + "\nARG TOOL=v1.2.3\nARG GH=5\nimage: x/curl:8.1.0\n",
    ".github/workflows/a.yml": "      - uses: some/action@v4\n      - uses: other/action/sub@0123456789012345678901234567890123456789 # v2.1\n",
}
ROWS = [r.split("|") for r in """\
firmware|600.10.02|fw.pins|^version (\\S+)|nvidia-firmware|-|shipped|2026-05-01
driver|600.10.02|fw.pins|^version (\\S+)|nvidia-driver|-|shipped|2026-05-01
host|-|list.go|-|nvidia-list|-|user|2026-05-01
amd|abc|fw.pins|^amd-commit (\\S+)|linux-firmware|-|shipped|2026-05-01
crates|-|Cargo.lock|-|crates|-|shipped|2026-05-01
debs|-|deb.lock|-|ubuntu noble|-|shipped|2026-05-01
base|debian:12|Dockerfile|^FROM (\\S+)|tag|-|builds|2026-05-01
tool|v1.2.3|Dockerfile|^ARG TOOL=(\\S+)|osv Go x/tool|GO-READ|builds|2026-05-01
project|5|Dockerfile|^ARG GH=(\\S+)|advisories o/r|GHSA-read|builds|2026-05-01
x/curl|8.1.0|Dockerfile|x/curl:([\\d.]+)|curl|-|tests|2026-05-01
hand|5|Dockerfile|^ARG GH=(\\S+)|by-hand https://x|-|user|2026-05-01""".split("\n")]
INDEX = "CVE;CVSS;Bulletin;Affected Version\n"
WEB = {
    "osv": {("Go", "x/tool", "1.2.3"): ["GO-READ"]},
    others.NVIDIA + "2026/CVE_index.csv": INDEX + "CVE-1;5;11;All driver versions prior to 600.10.01\n",
    "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/a/b.bin": "amd",
    "https://curl.se/docs/vuln-8.1.0.json": "[]",
    "https://auth.docker.io": '{"token": "t"}',
    "https://registry-1.docker.io/v2/library/debian/manifests/12": "index",
    "https://api.launchpad.net": '{"entries": [{"source_package_version": "7.0-1", "date_published": "2026-05-20T"}]}',
    "https://api.github.com/repos/o/r/": json.dumps([
        {"ghsa_id": "GHSA-old", "published_at": "2026-04-01T", "summary": "", "html_url": "", "vulnerabilities": []},
        {"ghsa_id": "GHSA-read", "published_at": "2026-05-20T", "summary": "", "html_url": "", "vulnerabilities": []}]),
}
NEW = json.dumps([{"ghsa_id": "GHSA-new", "published_at": "2026-05-20T", "summary": "s", "html_url": "u", "vulnerabilities": [{"vulnerable_version_range": "< 6"}]}])
FIRMWARE = json.dumps({"vulnerabilities": [{"cve": "CVE-2", "notes": [{"text": "a hole in the GSP firmware"}]}, {"cve": "CVE-3", "notes": [{"text": "in the kernel module"}]}]})


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def with_index(text, **more):
    return dict({others.NVIDIA + "2026/CVE_index.csv": WEB[others.NVIDIA + "2026/CVE_index.csv"] + text}, **more)


class Others(unittest.TestCase):
    def run_it(self, files={}, web={}, row={}, drop=None, today=TODAY, own=True, theirs=None):
        """(exit status, what it said) for the good checkout with these changes."""
        net = copy.deepcopy(WEB)
        net["osv"].update(web.pop("osv", {}))
        net.update(web)

        def ask(url, body=None, missing=None, head={}):
            if url.endswith("/querybatch"):
                return json.dumps({"results": [{"vulns": [{"id": i} for i in net["osv"].get((q["package"]["ecosystem"], q["package"]["name"], q["version"]), [])]}
                                               for q in body["queries"]]}).encode()
            for k, v in net.items():
                if k != "osv" and url.startswith(k):
                    return v.encode()
            if missing is not None:
                return missing
            raise AssertionError("asked for " + url)

        others.ask = ask
        with tempfile.TemporaryDirectory() as d:
            for name, text in dict(FILES, **files).items():
                os.makedirs(os.path.dirname(os.path.join(d, name)), exist_ok=True)
                write(os.path.join(d, name), text)
            head = "part\tversion\twhere\tfind\task\tread\tfor\tlooked"
            lines = ["\t".join(row.get(r[0], {}).get(i, f) for i, f in enumerate(r)) for r in ROWS if r[0] != drop]
            if theirs:
                os.makedirs(os.path.join(d, "scripts", "ci"))
                write(os.path.join(d, "scripts", "ci", "others.tsv"), "\n".join([head] + ["\t".join(theirs.get(r[0], {}).get(i, f) for i, f in enumerate(r)) for r in ROWS]))
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "add", "-A"], check=True)
            others.HERE = d if own else "/nowhere"
            with tempfile.NamedTemporaryFile("w", suffix=".tsv") as t, contextlib.redirect_stdout(io.StringIO()) as said:
                t.write("\n".join(["# x", head] + lines) + "\n")
                t.flush()
                return others.main(d, t.name, today), said.getvalue()

    def test_nothing_known(self):
        self.assertEqual(self.run_it()[0], 0, self.run_it()[1])

    def test_each_mistake(self):
        for name, status, says, change in [
            ("a hole in the firmware", 3, "firmware 600.10.02: CVE-2, repaired in 600.10.3", dict(files={"list.go": '\t600: {"600.10.3", 12},\n'},
                web=with_index("CVE-2;5;12;All driver versions prior to 600.10.3\n", **{others.NVIDIA + "2026/12/12.json": FIRMWARE}))),
            ("a hole in the driver", 3, "driver 600.10.02: CVE-3, repaired in 600.10.3", dict(files={"list.go": '\t600: {"600.10.3", 12},\n'},
                web=with_index("CVE-3;5;12;All driver versions prior to 600.10.3\n", **{others.NVIDIA + "2026/12/12.json": FIRMWARE}))),
            ("our table of drivers is old", 3, 'write 600: {"600.10.02", 12},', dict(web=with_index("CVE-2;5;12;All driver versions prior to 600.10.02\n"))),
            ("our table lacks a branch", 3, 'write 580: {"580.1.10", 11},', dict(web=with_index("CVE-1;5;11;R580(All driver versions prior to 580.1.10 )\nCVE-1;5;11;R580(All driver versions prior to 580.1.9)\n"))),
            ("AMD's file has changed", 3, "a/b.bin has changed", dict(web={"https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/a/b.bin": "new"})),
            ("AMD's file is gone", 3, "a/b.bin has changed", dict(web={"https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/a/b.bin": ""})),
            ("a crate", 3, "crates: good 1.0.0", dict(web={"osv": {("crates.io", "good", "1.0.0"): ["RUSTSEC-1"]}})),
            ("a tool", 3, "tool 1.2.3: https://osv.dev/vulnerability/GO-NEW", dict(web={"osv": {("Go", "x/tool", "1.2.3"): ["GO-READ", "GO-NEW"]}})),
            ("an action by tag", 3, "the action some/action", dict(web={"osv": {("GitHub Actions", "some/action", "4.99999.99999"): ["GHSA-1"]}})),
            ("an action by commit", 3, "the action other/action", dict(web={"osv": {("GitHub Actions", "other/action", "2.1.99999"): ["GHSA-1"]}})),
            ("an advisory", 3, "GHSA-new", dict(web={"https://api.github.com/repos/o/r/": NEW})),
            ("curl", 3, "x/curl 8.1.0: 1 holes, https://curl.se/docs/vuln-8.1.0.html: CVE-1", dict(web={"https://curl.se/docs/vuln-8.1.0.json": '[{"id": "CURL-CVE-1", "summary": "s"}]'})),
            ("nobody looked", 3, "nobody has looked for 123 days", dict(today=datetime.date(2026, 9, 1), web={"https://api.github.com/repos/o/r/": "[]"})),
            ("an update of Ubuntu's: said", 0, "linux 7.0-1 has a security update, 7.0-2", dict(web={"https://api.launchpad.net": '{"entries": [{"source_package_version": "7.0-2", "date_published": "2026-05-20T"}]}'})),
            ("a newer image: said", 0, "debian:12 is a newer image", dict(web={"https://registry-1.docker.io/v2/library/debian/manifests/12": "index2"})),
            ("the version isn't the file's", 1, "Dockerfile has v1.2.3, others.tsv says v1.2.2", dict(row={"tool": {1: "v1.2.2"}})),
            ("the file is gone", 1, "there is no nofile", dict(row={"tool": {2: "nofile"}})),
            ("the version isn't found", 1, "has nothing like", dict(row={"tool": {3: "^NO=(.*)"}})),
            ("no way to ask", 1, "no way to ask named osw", dict(row={"tool": {4: "osw Go x/tool"}})),
            ("an image nobody lists", 1, "no row for the image debian:12", dict(drop="base")),
            ("a lock file nobody lists", 1, "Cargo.lock: others.tsv has no row", dict(drop="crates")),
            ("an action with no version", 1, "third/action@main has no version", dict(files={".github/workflows/b.yml": "  - uses: third/action@main\n"})),
            ("a lock file that can't be read", 1, "no crate found", dict(files={"Cargo.lock": "[package]\n"})),
        ]:
            with self.subTest(name):
                got, said = self.run_it(**copy.deepcopy(change))
                self.assertEqual(got, status, said)
                self.assertIn(says, said)

    def test_firmware_only(self):
        """A hole of the kernel module is none of the firmware's."""
        said = self.run_it(files={"list.go": '\t600: {"600.10.3", 12},\n'},
                           web=with_index("CVE-3;5;12;All driver versions prior to 600.10.3\n", **{others.NVIDIA + "2026/12/12.json": FIRMWARE}))[1]
        self.assertNotIn("firmware 600.10.02: CVE-3", said)

    def test_another_checkout(self):
        """The release: its versions, its day of the last look, and what we have read since."""
        old = {"project": {1: "6", 7: "2026-05-25"}}        # ours has moved on after the advisory
        got, said = self.run_it(own=False, row=old, theirs={"project": {}}, web={"https://api.github.com/repos/o/r/": NEW})
        self.assertEqual(got, 3, said)
        self.assertIn("project 5: new since 2026-05-01, GHSA-new", said)
        got, said = self.run_it(own=False, row={"project": {1: "6", 5: "GHSA-new", 7: "2026-05-25"}}, theirs={"project": {}}, web={"https://api.github.com/repos/o/r/": NEW})
        self.assertEqual(got, 0, said)
        self.assertEqual(self.run_it(own=False, row={"tool": {2: "nofile"}})[0], 0)


if __name__ == "__main__":
    unittest.main()
