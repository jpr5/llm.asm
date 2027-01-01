#!/usr/bin/env python3
"""known-holes-tls.py [DIR] -- is a hole known in what the no-OS image's HTTPS is made of (shared/tls), or in what
the import image carries (docker/import)?
DIR: a checkout (default: this one).

  - rustls and every crate below it (Cargo.lock): published holes, from osv.dev, which has RustSec's and GitHub's
  - the import image: coldsnap and its crates (coldsnap.lock), and cosign, the same
  - HACL*: published ones from GitHub; and, as few fixes there get an advisory, whether one of our files has changed
    since our commit. Then somebody reads the change, and either moves the pin or writes "newer SHA256 PATH" into
    sources.pins: this version of the file has been read, and has nothing that we need
  - a newer rustls of the same 0.x line is said, and is no failure

Exit status 3 and the list when there is something to do, 2 when it could not ask. .github/workflows/holes.yml runs it
for every change and each night, because a hole gets known without a change of ours."""
import hashlib, json, os, re, sys, urllib.error, urllib.request

top = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
tls = os.path.join(top, "shared", "tls")
found = []


def ask(url, body=None, missing=None):
    head = {"User-Agent": "tie-known-holes", "Accept": "application/json, */*"}
    q = urllib.request.Request(url, body and json.dumps(body).encode(), head)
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
            print("known-holes-tls: %s: %s" % (url, why), file=sys.stderr)
            sys.exit(2)


def order(v):
    return [int(n) for n in v.split(".")]


if not os.path.isdir(tls):
    print("known-holes-tls: %s has no HTTPS of its own" % top)
    sys.exit(0)

# the crates
def locked(path):
    return re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"\nsource = ', open(path).read())


crates = locked(os.path.join(tls, "Cargo.lock"))
if "rustls" not in dict(crates):
    sys.exit("known-holes-tls: Cargo.lock has no rustls: it can't be read any more")
what = [("", "crates.io", n, v) for n, v in crates]
# (an older checkout has no coldsnap.lock: then it's the crate's own, which nothing here can read)
box = os.path.join(top, "docker", "import")
if os.path.isfile(os.path.join(box, "coldsnap.lock")):
    args = dict(re.findall(r"^ARG (\w+_VERSION)=(\S+)", open(os.path.join(box, "Dockerfile")).read(), re.M))
    more = locked(os.path.join(box, "coldsnap.lock"))
    if "rustls" not in dict(more):
        sys.exit("known-holes-tls: coldsnap.lock has no rustls: it can't be read any more")
    what += [("the import image: ", "crates.io", n, v) for n, v in more + [("coldsnap", args["COLDSNAP_VERSION"])]]
    what.append(("the import image: ", "Go", "github.com/sigstore/cosign/v" + args["COSIGN_VERSION"].split(".")[0], args["COSIGN_VERSION"]))
answers = json.loads(ask("https://api.osv.dev/v1/querybatch",
                         {"queries": [{"package": {"ecosystem": e, "name": n}, "version": v} for _, e, n, v in what]}))["results"]
if len(answers) != len(what):
    sys.exit("known-holes-tls: osv.dev answered %d of %d" % (len(answers), len(what)))
for (where, _, n, v), a in zip(what, answers):
    for hole in a.get("vulns") or []:
        text = json.loads(ask("https://api.osv.dev/v1/vulns/" + hole["id"]))
        words = "%s%s %s: https://osv.dev/vulnerability/%s" % (where, n, v, hole["id"])
        if all((x.get("database_specific") or {}).get("informational") == "unmaintained" for x in text.get("affected") or [{}]):
            print("known-holes-tls: %s, no hole: nobody works on it any more" % words)
        else:
            found.append(words)
print("known-holes-tls: %d crates and programs asked about" % len(what))
have = dict(crates)["rustls"]
line = have.rsplit(".", 1)[0] + "."
newest = max((r["vers"] for r in map(json.loads, ask("https://index.crates.io/ru/st/rustls").splitlines())
              if not r["yanked"] and r["vers"].startswith(line) and re.fullmatch(r"[0-9.]+", r["vers"])), key=order)
if order(newest) > order(have):
    print("known-holes-tls: rustls %s is out, and we have %s: read what it changes, https://github.com/rustls/rustls/releases" % (newest, have))

# HACL*
pins = [l.split() for l in open(os.path.join(tls, "sources.pins")) if l.strip() and not l.startswith("#")]
commit = next(p[1] for p in pins if p[0] == "hacl")
seen = {(p[1], p[2]) for p in pins if p[0] == "newer"}
for a in json.loads(ask("https://api.github.com/repos/hacl-star/hacl-star/security-advisories?state=published&per_page=100")):
    if "advisory " + a["ghsa_id"] not in (" ".join(p[:2]) for p in pins):
        found.append("HACL*: %s, %s: %s" % (a["ghsa_id"], a["summary"], a["html_url"]))
files = [p for p in pins if p[0] == "h"]
for _, pinned, path in files:
    now = hashlib.sha256(ask("https://raw.githubusercontent.com/hacl-star/hacl-star/main/" + path, missing=b"")).hexdigest()
    if now != pinned and (now, path) not in seen:
        found.append("HACL*: %s has changed (%s): https://github.com/hacl-star/hacl-star/commits/main/%s, ours is of %s" % (path, now, path, commit[:12]))
print("known-holes-tls: %d files of HACL* compared" % len(files))

for f in found:
    print("known-holes-tls: " + f)
sys.exit(3 if found else 0)
