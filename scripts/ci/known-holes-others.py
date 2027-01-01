#!/usr/bin/env python3
"""known-holes-others.py [DIR] -- does something of others that we ship, build with or pin have a published hole?
DIR: a checkout (default: this one).  others.tsv beside this program is the list; its head says what stands there.

It looks at every row of the list, and by itself at every `uses:` of a workflow.  And the list must be whole: an image
taken by digest, a file of pins and a lock file that no row names is an error, and so is a row whose version isn't the
file's any more.  (For another checkout than its own it takes the versions from there, and leaves both out.)

Exit status 3 and the list when there is something to do, 2 when it could not ask, 1 when others.tsv is wrong.
.github/workflows/holes.yml runs it for every change and each night, because a hole gets known without a change of ours."""
import csv, datetime, hashlib, io, json, os, re, subprocess, sys, urllib.error, urllib.request

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OLDEST = 120        # days: a row that a person must look at is looked at again after these
NVIDIA = "https://raw.githubusercontent.com/NVIDIA/product-security/main/"
GOOD = ("osv", "crates", "advisories", "nvidia-firmware", "nvidia-driver", "nvidia-list", "linux-firmware", "ubuntu", "curl", "tag", "by-hand", "elsewhere", "no")


def ask(url, body=None, missing=None, head={}):
    q = urllib.request.Request(url, body and json.dumps(body).encode(), dict({"User-Agent": "tie-known-holes", "Accept": "application/json, */*"}, **head))
    if url.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        q.add_unredirected_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])      # not to where a redirect leads
    for left in (2, 1, 0):
        try:
            with urllib.request.urlopen(q, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 and missing is not None:
                return missing
            why = e
        except OSError as e:
            why = e
        if not left:
            print("known-holes-others: %s: %s" % (url, why), file=sys.stderr)
            sys.exit(2)


def numbers(version):
    return [int(n) for n in version.split(".")]


class Look:
    def __init__(self, top, own, today):
        self.top, self.own, self.today = top, own, today
        self.found, self.wrong, self.notes = [], [], []     # to do; the list is wrong; to know
        self.osv = []                                       # (part, ecosystem, name, version, the ids already read)
        self.nvidia = None

    def text(self, path):
        with open(os.path.join(self.top, path), encoding="utf-8", errors="replace") as f:
            return f.read()

    def files(self):
        return subprocess.run(["git", "-C", self.top, "ls-files", "-z"], check=True, capture_output=True, text=True).stdout.split("\0")[:-1]

    # --- each way to ask: (row, the version in the file, the rest of the row's "ask")

    def ask_osv(self, r, version, rest):
        self.osv.append((r["part"], rest[0], rest[1], (rest[2:] or [version])[0].lstrip("v"), r["read"].split()))

    def ask_crates(self, r, version, rest):
        crates = re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"\nsource = ', self.text(r["where"]))
        if not crates:
            self.wrong.append("%s: no crate found in %s" % (r["part"], r["where"]))
        self.osv += [("%s: %s" % (r["part"], n), "crates.io", n, v, r["read"].split()) for n, v in crates]

    def ask_advisories(self, r, version, rest):
        """A project's own: the ranges there are free text, so each new one is read by a person."""
        for a in json.loads(ask("https://api.github.com/repos/%s/security-advisories?state=published&per_page=100" % rest[0])):
            if a["published_at"][:10] > r["looked"] and a["ghsa_id"] not in r["read"].split():
                ranges = "; ".join(v["vulnerable_version_range"] or "?" for v in a["vulnerabilities"])
                self.found.append("%s %s: new since %s, %s: %s (%s) %s" % (r["part"], version, r["looked"], a["ghsa_id"], a["summary"], ranges, a["html_url"]))

    def bulletins(self):
        """NVIDIA's list of this year and the last: (CVE, bulletin, year, the version of the Linux driver that repaired it)."""
        if self.nvidia is None:
            self.nvidia = set()
            for year in (self.today.year - 1, self.today.year):
                raw = ask(NVIDIA + "%d/CVE_index.csv" % year, missing=b"").decode("utf-8-sig")
                for x in csv.DictReader(io.StringIO(raw), delimiter=";"):
                    for v in re.findall(r"[Aa]ll (?:driver )?versions prior to\s+(\d{3}\.\d+\.\d+)", x["Affected Version"] or ""):
                        self.nvidia.add((x["CVE"], x["Bulletin"], year, v))
            if not self.nvidia:
                sys.exit("known-holes-others: NVIDIA's list can't be read any more")
        return self.nvidia

    def nvidia_holes(self, version):
        """CVE: (bulletin, year, repaired in), for this version of the driver."""
        out = {}
        for cve, bulletin, year, repaired in self.bulletins():
            if repaired.split(".")[0] == version.split(".")[0] and numbers(version) < numbers(repaired):
                out[cve] = max(out.get(cve, (bulletin, year, repaired)), (bulletin, year, repaired), key=lambda o: numbers(o[2]))
        return out

    def ask_nvidia_driver(self, r, version, rest):
        for cve, (bulletin, _, repaired) in sorted(self.nvidia_holes(version).items()):
            if cve not in r["read"].split():
                self.found.append("%s %s: %s, repaired in %s (NVIDIA's bulletin %s)" % (r["part"], version, cve, repaired, bulletin))

    def ask_nvidia_firmware(self, r, version, rest):
        """Only what NVIDIA's words place in the firmware: the rest of the driver isn't in our images."""
        holes = self.nvidia_holes(version)
        for bulletin, year in sorted({(b, y) for b, y, _ in holes.values()}):
            told = json.loads(ask(NVIDIA + "%d/%s/%s.json" % (year, bulletin, bulletin)))
            words = {v["cve"]: " ".join(n.get("text", "") for n in v.get("notes", [])) for v in told["vulnerabilities"]}
            for cve in sorted(c for c in holes if holes[c][0] == bulletin and c not in r["read"].split()):
                if cve not in words or re.search(r"firmware|\bGSP\b|\bSEC2\b|\bFSP\b", words[cve], re.I):
                    self.found.append("%s %s: %s, repaired in %s (NVIDIA's bulletin %s)" % (r["part"], version, cve, holes[cve][2], bulletin))

    def ask_nvidia_list(self, r, version, rest):
        """The list that `tie` and the server warn about an old driver of the host with."""
        ours = {int(b): (v, int(n)) for b, v, n in re.findall(r'^\s*(\d+):\s*\{"([\d.]+)", (\d+)\},$', self.text(r["where"]), re.M)}
        theirs = {}
        for _, bulletin, _, v in self.bulletins():
            b = numbers(v)[0]
            theirs[b] = max(theirs.get(b, (v, 0)), (v, int(bulletin)), key=lambda o: (numbers(o[0]), o[1]))
        for b in sorted(theirs):
            if ours.get(b) != theirs[b]:
                (self.found if self.own else self.notes).append('%s: in %s write %d: {"%s", %d},' % ((r["part"], r["where"], b) + theirs[b]))

    def ask_linux_firmware(self, r, version, rest):
        pins = re.findall(r"^amd-file (\S+) \d+ ([0-9a-f]{64})$", self.text(r["where"]), re.M)
        if not pins:
            self.wrong.append("%s: no file found in %s" % (r["part"], r["where"]))
        for path, pinned in pins:
            now = hashlib.sha256(ask("https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/" + path, missing=b"")).hexdigest()
            if now != pinned and now not in r["read"].split():
                self.found.append("%s: %s has changed (%s): read why, https://gitlab.com/kernel-firmware/linux-firmware/-/commits/main/%s" % (r["part"], path, now, path))

    def ask_ubuntu(self, r, version, rest):
        """Packages by file name: Ubuntu's security updates after them. To know only: most concern nothing that runs there."""
        packages = {(p, v) for p, v in re.findall(r"pool/\w+/\w+/([^/\s]+)/[^/\s_]+_([^_\s]+)_\w+\.deb", self.text(r["where"]))}
        if not packages:
            self.wrong.append("%s: no package found in %s" % (r["part"], r["where"]))
        for source, have in sorted(packages):
            new = json.loads(ask("https://api.launchpad.net/1.0/ubuntu/+archive/primary?ws.op=getPublishedSources&exact_match=true&status=Published&pocket=Security"
                                 "&distro_series=https://api.launchpad.net/1.0/ubuntu/%s&source_name=%s" % (rest[0], source)))["entries"]
            if new and new[0]["source_package_version"].split(":")[-1] != have and new[0]["date_published"][:10] > r["looked"]:
                self.notes.append("%s: %s %s has a security update, %s" % (r["part"], source, have, new[0]["source_package_version"]))

    def ask_curl(self, r, version, rest):
        holes = [a["id"].replace("CURL-", "") for a in json.loads(ask("https://curl.se/docs/vuln-%s.json" % version)) if a["id"].replace("CURL-", "") not in r["read"].split()]
        if holes:
            self.found.append("%s %s: %d holes, https://curl.se/docs/vuln-%s.html: %s" % (r["part"], version, len(holes), version, " ".join(holes)))

    def ask_tag(self, r, version, rest):
        """An image that only builds: has its tag moved on from our digest? To know only."""
        name, tag, digest = re.fullmatch(r"([\w./-]+):([\w.-]+)@(sha256:[0-9a-f]{64})", version).groups()
        name = name if "/" in name else "library/" + name
        token = json.loads(ask("https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % name))["token"]
        now = ask("https://registry-1.docker.io/v2/%s/manifests/%s" % (name, tag), head={"Authorization": "Bearer " + token,
                  "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"})
        if "sha256:" + hashlib.sha256(now).hexdigest() != digest:
            self.notes.append("%s: %s:%s is a newer image now than our digest" % (r["part"], name, tag))

    def ask_by_hand(self, r, version, rest):
        days = (self.today - datetime.date.fromisoformat(r["looked"])).days
        if days > OLDEST:
            self.found.append("%s %s: nobody has looked for %d days: read %s, and write today's date into others.tsv" % (r["part"], version, days, rest[0]))

    def ask_elsewhere(self, r, version, rest):
        if self.own and not os.path.isfile(os.path.join(self.top, rest[0])):
            self.wrong.append("%s: there is no %s" % (r["part"], rest[0]))

    def ask_no(self, r, version, rest):
        if not rest:
            self.wrong.append("%s: `no` needs a reason" % r["part"])

    # ---

    def row(self, r):
        kind, *rest = r["ask"].split()
        if kind not in GOOD:
            self.wrong.append("%s: there is no way to ask named %s" % (r["part"], kind))
            return
        if not os.path.isfile(os.path.join(self.top, r["where"])):
            if self.own:
                self.wrong.append("%s: there is no %s" % (r["part"], r["where"]))
            return
        version = "-"
        if r["find"] != "-":
            m = re.search(r["find"], self.text(r["where"]), re.M)
            if not m:
                if self.own:
                    self.wrong.append("%s: %s has nothing like %s" % (r["part"], r["where"], r["find"]))
                return
            version = m.group(1)
        if self.own and version.split("@")[0] != r["version"]:
            self.wrong.append("%s: %s has %s, others.tsv says %s: look for holes in that one, and write it there" % (r["part"], r["where"], version, r["version"]))
        getattr(self, "ask_" + kind.replace("-", "_"))(r, version, rest)

    def workflows(self, files):
        """Every action of others: the version is behind the commit, or it's a tag that moves, which stands for its newest."""
        uses = set()
        for f in files:
            if re.fullmatch(r"\.github/.*\.ya?ml", f):
                for name, ref, said in re.findall(r"^\s*(?:- )?uses: *([\w.-]+/[\w.-]+)[\w./-]*@(\S+)(?: *# *(v[\d.]+))?", self.text(f), re.M):
                    v = said or ref
                    if not re.fullmatch(r"v\d+(\.\d+)*", v):
                        self.wrong.append("%s: %s@%s has no version behind it" % (f, name, ref))
                        continue
                    uses.add((name, v[1:] + ".99999" * (2 - v.count("."))))
        self.osv += [("the action " + n, "GitHub Actions", n, v, []) for n, v in sorted(uses)]

    def whole(self, rows, files):
        named = {r["where"] for r in rows}
        images = {r["version"] for r in rows} | {r["part"] + ":" + r["version"] for r in rows}
        for f in files:
            if re.search(r"(^|/)(.*\.pins|.*\.lock|go\.sum|package-lock\.json|requirements[\w-]*\.txt)$", f) and f not in named:
                self.wrong.append("%s: others.tsv has no row for it" % f)
            if f.startswith("docs/") or f.endswith(("_test.go", ".md")) or os.path.basename(f).startswith("test_") or not os.path.isfile(os.path.join(self.top, f)):
                continue
            text = self.text(f)
            for at in re.finditer(r"@sha256:[0-9a-f]{64}", text):
                name = re.search(r"[\w./:-]*$", text[max(0, at.start() - 200):at.start()]).group()
                if name and name not in images:
                    self.wrong.append("%s: others.tsv has no row for the image %s" % (f, name))

    def ask_all_osv(self):
        for i in range(0, len(self.osv), 500):
            some = self.osv[i:i + 500]
            answers = json.loads(ask("https://api.osv.dev/v1/querybatch",
                                     {"queries": [{"package": {"ecosystem": e, "name": n}, "version": v} for _, e, n, v, _ in some]}))["results"]
            if len(answers) != len(some):
                sys.exit("known-holes-others: osv.dev answered %d of %d" % (len(answers), len(some)))
            for (part, _, _, v, read), a in zip(some, answers):
                for hole in a.get("vulns") or []:
                    if hole["id"] not in read:
                        self.found.append("%s %s: https://osv.dev/vulnerability/%s" % (part, v, hole["id"]))


def rows(path):
    with open(path, encoding="utf-8") as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    out = list(csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE))
    for r in out:
        if None in r or None in r.values() or not all(v.strip() for v in r.values()) or not re.fullmatch(r"\d{4}-\d\d-\d\d", r["looked"]):
            sys.exit("known-holes-others: others.tsv: this row isn't eight fields with a date at the end: %s" % r)
    return out


def main(top, table, today):
    look = Look(top, os.path.realpath(top) == os.path.realpath(HERE), today)
    all_rows, files = rows(table), look.files()
    theirs = os.path.join(top, "scripts", "ci", "others.tsv")
    if not look.own and os.path.isfile(theirs):     # what has come out since that checkout's last look concerns it, also when ours has moved on
        then = {r["part"]: r["looked"] for r in rows(theirs)}
        for r in all_rows:
            if r["ask"].startswith("advisories "):
                r["looked"] = then.get(r["part"], r["looked"])
    for r in all_rows:
        look.row(r)
    look.workflows(files)
    if look.own:
        look.whole(all_rows, files)
    look.ask_all_osv()
    print("known-holes-others: %d parts of the list, %d programs and libraries asked about at osv.dev" % (len(all_rows), len(look.osv)))
    for n in look.notes:
        print("known-holes-others: to know: " + n)
    for f in look.wrong + look.found:
        print("known-holes-others: " + f)
    return 1 if look.wrong else 3 if look.found else 0


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE, os.path.join(HERE, "scripts", "ci", "others.tsv"), datetime.date.today()))
