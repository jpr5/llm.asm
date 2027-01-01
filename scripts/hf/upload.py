#!/usr/bin/env python3
"""upload.py PAGES [--go | --public] [--only NAME ..] [--files FOLDER] -- bring the pages that pages.py wrote to Hugging Face.

  upload.py out             says what would be done, and does nothing
  upload.py out --go        everything goes up, and stays private
  upload.py out --public    makes it public, once every file of every page is there with the SHA-256 that its page names

The key is the one that `hf auth login` keeps; this program doesn't take or show one.  It needs the package huggingface_hub, which
that command comes with.  It may be run again at any time: what has arrived whole isn't sent again.

A model file comes from FOLDER, or from where its page says that it's from: Hugging Face at that commit, or the published image.  One at
a time, into a folder that is deleted behind it.  Its SHA-256 is looked at before it goes up, and Hugging Face's own afterwards."""
import argparse, contextlib, hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile, tempfile, urllib.request

IGNORED = {".gitattributes"}        # (Hugging Face's own)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def from_hub(source, name, to):
    url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
    with urllib.request.urlopen(url, timeout=900) as r, open(to, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)


def from_image(image, name, to):
    """a file out of a public image's layers"""
    host, rest = image.split("/", 1)
    repo, tag = rest.rsplit(":", 1)
    token = json.load(urllib.request.urlopen(f"https://{host}/token?scope=repository:{repo}:pull", timeout=60))["token"]      # (anybody gets one)

    def get(what):
        q = urllib.request.Request(f"https://{host}/v2/{repo}/{what}", headers={
            "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"})
        q.add_unredirected_header("Authorization", "Bearer " + token)
        return urllib.request.urlopen(q, timeout=900)
    m = json.load(get("manifests/" + tag))
    if "manifests" in m:
        m = json.load(get("manifests/" + next(x for x in m["manifests"] if x["platform"]["architecture"] == "amd64")["digest"]))
    for l in reversed(m["layers"]):
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(to)) as t:
            with get("blobs/" + l["digest"]) as r:
                shutil.copyfileobj(r, t, 1 << 22)
            t.flush()
            p = subprocess.Popen(["zstd", "-dc", t.name], stdout=subprocess.PIPE) if l["mediaType"].endswith("zstd") else None
            with tarfile.open(t.name) if p is None else tarfile.open(fileobj=p.stdout, mode="r|") as tar:
                for x in tar:
                    if x.isfile() and x.name.rsplit("/", 1)[-1] in (name, "model" + name[name.index(".", len(name.split(".")[0])):]):
                        with open(to, "wb") as f:
                            shutil.copyfileobj(tar.extractfile(x), f, 1 << 22)
                        return
            if p:
                p.wait()
    raise FileNotFoundError(f"{image} has no {name}")


@contextlib.contextmanager
def model_file(f, source, folder):
    """a page's model file, looked at"""
    with tempfile.TemporaryDirectory(prefix="hf-upload-") as d:
        p = pathlib.Path(folder or d) / f["name"]
        if not p.exists():
            p = pathlib.Path(d) / f["name"]
            print(f"  {f['name']}: fetched from {source.get('repo') or source['image']}", flush=True)
            from_hub(source, f["name"], p) if "repo" in source else from_image(source["image"], f["name"], str(p))
        got = sha256(p)
        if got != f["sha"]:
            raise ValueError(f"{f['name']} has the SHA-256 {got}, its page says {f['sha']}: nothing of it goes up")
        yield p


class Hub:
    """Hugging Face, as far as this program needs it.  test_upload.py has another one"""

    def __init__(self):
        import huggingface_hub as h
        self.h, self.api = h, h.HfApi()

    def orgs(self):
        return {o["name"] for o in self.api.whoami()["orgs"]}

    def there(self, repo, kind):
        """-> (private, {path: its SHA-256, or a small file's git name}), or None"""
        try:
            i = self.api.repo_info(repo, repo_type=kind, files_metadata=True)
        except self.h.errors.RepositoryNotFoundError:
            return None
        return i.private, {s.rfilename: s.lfs.sha256 if s.lfs else s.blob_id for s in i.siblings}

    def make(self, repo, kind):
        self.api.create_repo(repo, repo_type=kind, private=True, exist_ok=True, **({"space_sdk": "static"} if kind == "space" else {}))

    def send(self, repo, kind, files, message):
        self.api.create_commit(repo, repo_type=kind, commit_message=message, operations=[self.h.CommitOperationAdd(n, str(p)) for n, p in files.items()])

    def show(self, repo, kind):
        self.api.update_repo_settings(repo, repo_type=kind, private=False)

    def collection(self, org, title, description, items, private):
        c = self.api.create_collection(title, namespace=org, description=description, private=True, exists_ok=True)
        for i in items:
            self.api.add_collection_item(c.slug, i, "model", exists_ok=True)
        if not private:
            self.api.update_collection_metadata(c.slug, private=False)


def plan(out):
    """[(repo, kind, {path: small file}, [model files], their source)] of all that pages.py wrote"""
    p = json.loads((out / "pages.json").read_text(encoding="utf-8"))
    small = lambda d: {str(f.relative_to(d)): f for f in sorted(d.rglob("*")) if f.is_file()}
    l = [(f"{p['org']}/{m['name']}", "model", small(out / "models" / m["name"]), m["files"], m["source"]) for m in p["pages"]]
    return p, l + [(f"{p['org']}/exact-answers", "dataset", small(out / "answers"), [], None), (f"{p['org']}/README", "space", small(out / "organization"), [], None)]


def lacks(there, small, large):
    """what of a page isn't there as it should be"""
    have = there[1] if there else {}
    return [n for n, f in small.items() if have.get(n) not in (blob(f.read_bytes()), sha256(f))] + [f["name"] for f in large if have.get(f["name"]) != f["sha"]]


def run(hub, out, go, public, only, folder, say=print):
    """-> 0, or 1 if something isn't as it should be"""
    pages, todo = plan(out)
    todo = [t for t in todo if not only or t[0].split("/")[1] in only]
    if not todo:
        say("no page of that name")
        return 1
    if (go or public) and pages["org"] not in hub.orgs():
        say(f"this key is not one of {pages['org']}'s")
        return 1
    bad = 0
    for repo, kind, small, large, source in todo:
        there = hub.there(repo, kind)
        want = lacks(there, small, large)
        more = sorted(set(there[1] if there else {}) - set(small) - {f["name"] for f in large} - IGNORED)
        say(f"{kind} {repo}: " + ("not there" if not there else "private" if there[0] else "public") + (f", lacks {', '.join(want)}" if want else ", complete")
            + (f"; has besides: {', '.join(more)}" if more else ""))
        if public:
            bad += bool(want)
        if not go or not want:
            continue
        try:
            hub.make(repo, kind)
            # the model first: a page never stands there without its file
            for f in large:
                if f["name"] in want:
                    with model_file(f, source, folder) as p:
                        hub.send(repo, kind, {f["name"]: p}, f"{f['name']}, unchanged" if "repo" in source else f"{f['name']}")
            rest = {n: f for n, f in small.items() if n in want}
            if rest:
                hub.send(repo, kind, rest, f"The page for TIE {pages['version']}")
            left = lacks(hub.there(repo, kind), small, large)
        except (OSError, ValueError) as e:
            say(f"  STOPPED: {e}")
            bad += 1
            continue
        if left:
            say(f"  NOT AS SENT: {', '.join(left)}")
            bad += 1
        else:
            say("  arrived, every SHA-256 as on the page")
    if public and bad:
        say("nothing was made public: the pages above lack something")
        return 1
    if (go or public) and not only and not bad:
        for c in pages["collections"]:
            if c["items"]:
                hub.collection(pages["org"], c["title"], c["description"], [f"{pages['org']}/{n}" for n in c["items"]], not public)
                say(f"collection {c['title']}: {len(c['items'])} models")
    if public:
        for repo, kind, *_ in todo:
            hub.show(repo, kind)
            say(f"public: {repo}")
    if not go and not public:
        say("nothing was done; --go sends it, and it stays private")
    return int(bool(bad))


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", type=pathlib.Path)
    g = a.add_mutually_exclusive_group()
    g.add_argument("--go", action="store_true")
    g.add_argument("--public", action="store_true")
    a.add_argument("--only", nargs="*", default=[])
    a.add_argument("--files", type=pathlib.Path)
    a = a.parse_args()
    return run(Hub(), a.out, a.go, a.public, a.only, a.files)


if __name__ == "__main__":
    sys.exit(main())
