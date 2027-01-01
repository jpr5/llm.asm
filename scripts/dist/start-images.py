#!/usr/bin/env python3
"""start-images.py [--out FILE] MODEL=REGISTRY/NAME:TAG ... -- what tie start may run.

Writes server/internal/start/images.json, which is built into tie: for each model
the image by its digest, its build manifest byte for byte, and the sha256 of the
server and the engine in it for linux/amd64 (every confidential VM is x86-64). A
release runs it after its attesting images are pushed and signed, and before it
builds tie (docs/DISTRIBUTION.md):

  scripts/dist/start-images.py qwen3-4b=ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3-attest

An image without an operating system goes in with --machine, which names it in its
cloud, and the file that its build wrote beside it (scripts/gpu/image.sh):

  --machine qwen3-4b:gpu:aws:nvidia-ad10x:tie-qwen3-4b-q4_k_m-v1.2.3-amd64-nvidia-ad10x:035136508051=IMAGE.img.expect.json
  --machine qwen3-4b:no-os:azure::/CommunityGalleries/G/Images/I/Versions/V=IMAGE.img.expect.json

  --machine qwen3-4b:gpu:google:nvidia-gb20x-cc:PROJECT/tie-qwen3-4b-q4-k-m-v1-2-3-amd64-nvidia-gb20x-cc=IMAGE.img.expect.json

--regions "us-west-2 eu-central-1" names the AWS regions that have the AMIs of --machine, the first one
first.  Without it tie takes us-west-2.

A GPU container, which proves nothing (tie start aws --no-proof), goes in by its row of models.tsv:

  --container gpt-oss-20b-mxfp4=ghcr.io/jpr5/tie:gpu-gpt-oss-20b-mxfp4-v1.2.3

What needs a GPU gets the cards that have run it, from gpu-instances.tsv.  A container whose row names
none is left out.

It reads the containers from the registry, without a login, as the VM will. An image that was
not built with --attest is refused. The model's layer is not downloaded: its sha256
is in the manifest, and the server measures the file when it starts.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import posixpath
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from atomic_output import atomic_output  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "server", "internal", "start", "images.json")
TYPES = "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
WANT = {"server": "server_sha256", "asm-llm": "engine_sha256", "licenses/BUILD.JSON": "manifest"}
LAYER_MAX = 64 << 20        # the model's layer is larger; the others are a few MB
HERE = os.path.dirname(os.path.abspath(__file__))
UBUNTU_GB = 20              # of a machine for a GPU container: Ubuntu, NVIDIA's driver, Docker, and room


class Refused(Exception):
    pass


def sha256(b):
    return hashlib.sha256(b).hexdigest()


class Registry:
    def __init__(self, host, name):
        self.base = "%s://%s/v2/%s/" % ("http" if host.split(":")[0] == "127.0.0.1" else "https", host, name)
        self.token = None

    def get(self, path, accept="*/*"):
        for _ in range(2):
            r = urllib.request.Request(self.base + path, headers={"Accept": accept, "User-Agent": "tie-start-images"})
            if self.token:
                r.add_unredirected_header("Authorization", "Bearer " + self.token)
            try:
                with urllib.request.urlopen(r, timeout=120) as f:
                    return f.read()
            except urllib.error.HTTPError as e:
                if e.code != 401 or self.token:
                    raise Refused("%s: %s" % (self.base + path, e))
                self.token = self.access(e.headers.get("WWW-Authenticate", ""))
        raise Refused("%s: no access" % path)

    def access(self, challenge):
        """The token that the registry sends its clients for. Where to is its word, and urllib would open a file of this machine too."""
        a = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        u = urllib.parse.urlsplit(a.get("realm", ""))
        if not u.hostname or u.scheme != "https" and not (u.scheme == "http" and self.base.startswith("http://") and u.hostname == "127.0.0.1"):
            raise Refused("%s: it asks for a token at %r, which is no https address" % (self.base, a.get("realm")))
        ask = urllib.parse.urlencode({"service": a.get("service", ""), "scope": a.get("scope", "")})
        with urllib.request.urlopen(urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, ask, "")), timeout=60) as f:
            t = json.loads(f.read(1 << 20))["token"]
        if not isinstance(t, str) or not re.fullmatch(r"[!-~]+", t):
            raise Refused("%s: the token is none" % self.base)
        return t

    def blob(self, d):
        b = self.get("blobs/" + d["digest"])
        if "sha256:" + sha256(b) != d["digest"]:
            raise Refused("%s: other bytes than its digest says" % d["digest"])
        return b


def clean(name):
    """A file's name in an image, as whoever unpacks the image reads it: "./a//b" and "/c/../a/b" are a/b, and ".a" isn't a."""
    return posixpath.normpath("/" + name).lstrip("/")


def files(reg, layers):
    """{name: (its layer, its bytes, how many entries that layer has, the layer unpacked)} of the files that an image shows.
    A later layer's file covers an earlier one's, and so does its mark that a file is gone. A layer as large as a model isn't
    read: whether that one covers anything, check_image.py and check_container.py say, which have the whole image."""
    out = {}
    for layer in layers:
        if layer["size"] > LAYER_MAX:
            continue
        flat = gzip.decompress(reg.blob(layer))
        with tarfile.open(fileobj=io.BytesIO(flat)) as t:
            entries, here = t.getmembers(), {}
            for f in entries:
                name, itself, below = clean(f.name), True, True
                folder, last = posixpath.split(name)
                if last == ".wh..wh..opq":          # nothing of the earlier layers in this folder
                    name, itself = folder, False
                elif last.startswith(".wh."):
                    name = posixpath.join(folder, last[4:])
                elif f.isdir():
                    below = False
                elif f.isfile():
                    here[name] = t.extractfile(f).read()
                else:
                    raise Refused("%s: /%s is a link or a device, and no image of ours has one" % (layer["digest"], name))
                for n in list(out):
                    if itself and n == name or below and (not name or n.startswith(name + "/")) or name.startswith(n + "/"):
                        del out[n]
        out.update({n: (layer, c, len(entries), flat) for n, c in here.items()})
    return out


def amd64(ref):
    """The registry, the digest of the index, and the image for linux/amd64."""
    m = re.fullmatch(r"([^/]+)/(.+?)(?::([^:/@]+))?(?:@(sha256:[0-9a-f]{64}))?", ref)
    if not m or not (m[3] or m[4]):
        raise Refused("%s: want REGISTRY/NAME:TAG or REGISTRY/NAME@sha256:..." % ref)
    host, name, tag, digest = m.groups()
    reg = Registry(host, name)
    b = reg.get("manifests/" + (digest or tag), TYPES)
    got = "sha256:" + sha256(b)
    if digest and got != digest:
        raise Refused("%s: other bytes than its digest says" % ref)
    amd = [x for x in json.loads(b).get("manifests", []) if x.get("platform", {}).get("os") == "linux" and x["platform"].get("architecture") == "amd64"]
    if len(amd) != 1:
        raise Refused("%s has no image for linux/amd64" % ref)
    b = reg.get("manifests/" + amd[0]["digest"], MANIFEST)
    if "sha256:" + sha256(b) != amd[0]["digest"]:
        raise Refused("%s: other bytes than its digest says" % amd[0]["digest"])
    return reg, "%s/%s@%s" % (host, name, got), json.loads(b)


def rows():
    with open(os.path.join(HERE, "models.tsv"), encoding="utf-8") as f:
        return {r["row"]: r["model"] for r in csv.DictReader(f, delimiter="\t")}


def cards(row, form):
    """The kinds of machine for a row, the first choice first: form 1 without an operating system, 2 the container."""
    with open(os.path.join(HERE, "gpu-instances.tsv"), encoding="utf-8") as f:
        for l in f:
            c = l.rstrip("\n").split("\t")
            if c[0] == row:
                got = c[form].split()
                if got != ["-"] and (not got or set(got) - {"g5", "g6", "g6e", "g7", "g7e"}):
                    raise Refused("gpu-instances.tsv, %s: %r" % (row, c[form]))
                return [] if got == ["-"] else got
    return []


def confidential(model):
    """Google Cloud's one machine for it, g4, if the model has a row with the form confidential-nvidia-gb20x: it gets that once it has run there."""
    with open(os.path.join(HERE, "models.tsv"), encoding="utf-8") as f:
        return ["g4"] if any(r["model"] == model and "confidential-nvidia-gb20x" in r["forms"].split(",") for r in csv.DictReader(f, delimiter="\t")) else []


def container(spec):
    """ROW=REF"""
    row, eq, ref = spec.partition("=")
    if not eq or row not in rows():
        raise Refused("--container %s: want ROW=REGISTRY/NAME:TAG, a row of models.tsv" % spec)
    on = cards(row, 2)
    if not on:
        return None
    reg, digest, d = amd64(ref)
    env = dict(e.split("=", 1) for e in json.loads(reg.blob(d["config"]))["config"].get("Env", []))
    if env.get("TIE_ENGINE_PATH") != "/tie-gpu":
        raise Refused("%s is no GPU container" % ref)
    # Docker keeps a layer twice while it unpacks it; what the server downloads is there once
    need = 2 * sum(l["size"] for l in d["layers"]) + int(env.get("TIE_MODEL_SIZE", 0)) + int(env.get("TIE_PLE_SIZE", 0)) + int(env.get("TIE_MTP_SIZE", 0) or 0)
    return {"model": rows()[row], "kind": "gpu-container", "cloud": "aws", "image": digest, "cards": on, "disk_gb": UBUNTU_GB + -(-need // 10**9)}


def image(model, ref):
    reg, digest, d = amd64(ref)
    out = {"model": model, "image": digest}
    for n, (_, c, _, _) in files(reg, d["layers"]).items():
        if n in WANT:
            out[WANT[n]] = c.decode("utf-8") if WANT[n] == "manifest" else sha256(c)
    missing = [n for n, k in WANT.items() if k not in out]
    if missing:
        raise Refused("%s: no /%s in it" % (ref, ", /".join(missing)))
    build = json.loads(out["manifest"])
    if build.get("attest") is not True:
        raise Refused("%s: its server was built without attestation, so it can't prove anything" % ref)
    if not build.get("model", {}).get("sha256"):
        raise Refused("%s: its manifest names no model" % ref)
    return out


def machine(spec, regions):
    """MODEL:KIND:CLOUD:FAMILY:IMAGE[:OWNER]=FILE"""
    names, eq, path = spec.partition("=")
    f = names.split(":")
    if not eq or len(f) not in (5, 6) or not f[0] or (f[1], f[2]) not in (("no-os", "azure"), ("no-os", "google"), ("gpu", "aws"), ("gpu", "google")) or not f[4]:
        raise Refused("--machine %s: want MODEL:no-os|gpu:CLOUD:FAMILY:IMAGE[:OWNER]=FILE" % spec)
    if f[1:3] == ["gpu", "google"] and (f[3] != "nvidia-gb20x-cc" or len(f) != 5 or not re.fullmatch(r"[a-z0-9:.-]+/[a-z0-9-]+", f[4])):
        raise Refused("--machine %s: on google a GPU image is nvidia-gb20x-cc, and its name PROJECT/IMAGE" % spec)
    if f[1:3] == ["gpu", "aws"] and not (f[3] and len(f) == 6 and re.fullmatch(r"[0-9]{12}", f[5])):
        raise Refused("--machine %s: an AMI needs its GPU family and its owner's account" % spec)
    with open(path, encoding="utf-8") as h:
        e = json.load(h)
    if not all(isinstance(e.get(k), str) and e[k] for k in ("image_digest_sha384", "config", "manifest")):
        raise Refused("%s is no IMAGE.img.expect.json" % path)
    if f[2] != "aws" and not e.get("image_digest_sha256"):
        raise Refused("%s has no image_digest_sha256, which Azure's and Google's virtual TPMs need" % path)
    out = {"model": f[0], "kind": f[1], "cloud": f[2], "image": f[4], "expect": e}
    if f[3]:
        out["family"] = f[3]
        out["cards"] = confidential(f[0]) if f[2] == "google" else next((cards(row, 1) for row, m in rows().items() if m == f[0] and "-%s-v" % row in f[4]), [])
        if not out["cards"]:
            raise Refused("--machine %s: no card is known to have run it (gpu-instances.tsv, and for google models.tsv)" % spec)
    if len(f) == 6:
        out["owner"] = f[5]
    if f[1:3] == ["gpu", "aws"] and regions:
        out["regions"] = regions
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("--machine", action="append", default=[], metavar="MODEL:KIND:CLOUD:FAMILY:IMAGE[:OWNER]=FILE")
    p.add_argument("--regions", default="", help="the AWS regions with the AMIs, space separated")
    p.add_argument("--container", action="append", default=[], metavar="ROW=REF")
    p.add_argument("images", nargs="*", metavar="MODEL=REF")
    a = p.parse_args()
    try:
        l = []
        regions = a.regions.split()
        for r in regions:
            if not re.fullmatch(r"[a-z]{2,}(-[a-z]+)+-[0-9]+", r):
                raise Refused("--regions: %r is no region of AWS" % r)
        for i in a.images:
            model, eq, ref = i.partition("=")
            if not eq or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
                raise Refused("%r: want MODEL=REGISTRY/NAME:TAG" % i)
            l.append(image(model, ref))
            print("%s: %s" % (model, l[-1]["image"]))
        for m in a.machine:
            l.append(machine(m, regions))
            print("%s, %s on %s: %s" % tuple(l[-1][k] for k in ("model", "kind", "cloud", "image")))
        for c in a.container:
            i = container(c)
            if i:
                l.append(i)
                print("%s, a GPU container on %s, %d GB of disk: %s" % (i["model"], " ".join(i["cards"]), i["disk_gb"], i["image"]))
            else:
                print("%s: no card in gpu-instances.tsv, left out" % c)
        if not l:
            raise Refused("no image given")
    except (Refused, urllib.error.URLError, OSError, KeyError, ValueError, tarfile.TarError) as e:
        sys.exit("start-images.py: %s" % e)
    with atomic_output(a.out) as f:
        f.write(json.dumps({"images": l}, indent=1).encode() + b"\n")


if __name__ == "__main__":
    main()
