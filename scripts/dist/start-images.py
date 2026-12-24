#!/usr/bin/env python3
"""start-images.py [--out FILE] MODEL=REGISTRY/NAME:TAG ... -- what tie start may run.

Writes server/internal/start/images.json, which is built into tie: for each model
the image by its digest, its build manifest byte for byte, and the sha256 of the
server and the engine in it for linux/amd64 (every confidential VM is x86-64). A
release runs it after its attesting images are pushed and signed, and before it
builds tie (docs/DISTRIBUTION.md):

  scripts/dist/start-images.py qwen3-4b=ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3-attest

It reads them from the registry, without a login, as the VM will. An image that was
not built with --attest is refused. The model's layer is not downloaded: its sha256
is in the manifest, and the server measures the file when it starts.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import urllib.error
import urllib.request

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "server", "internal", "start", "images.json")
TYPES = "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
WANT = {"server": "server_sha256", "asm-llm": "engine_sha256", "licenses/BUILD.JSON": "manifest"}
LAYER_MAX = 64 << 20        # the model's layer is larger; the others are a few MB


class Refused(Exception):
    pass


def sha256(b):
    return hashlib.sha256(b).hexdigest()


class Registry:
    def __init__(self, host, name):
        self.base = "%s://%s/v2/%s/" % ("http" if host.startswith("127.0.0.1") else "https", host, name)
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
                a = dict(re.findall(r'(\w+)="([^"]*)"', e.headers.get("WWW-Authenticate", "")))
                with urllib.request.urlopen("%s?service=%s&scope=%s" % (a["realm"], a.get("service", ""), a["scope"]), timeout=60) as f:
                    self.token = json.load(f)["token"]
        raise Refused("%s: no access" % path)

    def blob(self, d):
        b = self.get("blobs/" + d["digest"])
        if "sha256:" + sha256(b) != d["digest"]:
            raise Refused("%s: other bytes than its digest says" % d["digest"])
        return b


def image(model, ref):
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
    out = {"model": model, "image": "%s/%s@%s" % (host, name, got)}
    for layer in json.loads(b)["layers"]:          # a later layer's file is the one that counts
        if layer["size"] > LAYER_MAX:
            continue
        with tarfile.open(fileobj=io.BytesIO(reg.blob(layer))) as t:
            for f in t:
                key = WANT.get(re.sub(r"^(\./|/)+", "", f.name))
                if key and f.isfile():
                    c = t.extractfile(f).read()
                    out[key] = c.decode("utf-8") if key == "manifest" else sha256(c)
    missing = [n for n, k in WANT.items() if k not in out]
    if missing:
        raise Refused("%s: no /%s in it" % (ref, ", /".join(missing)))
    build = json.loads(out["manifest"])
    if build.get("attest") is not True:
        raise Refused("%s was not built with --attest: its server can't prove anything" % ref)
    if not build.get("model", {}).get("sha256"):
        raise Refused("%s: its manifest names no model" % ref)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("images", nargs="+", metavar="MODEL=REF")
    a = p.parse_args()
    try:
        l = []
        for i in a.images:
            model, eq, ref = i.partition("=")
            if not eq or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
                raise Refused("%r: want MODEL=REGISTRY/NAME:TAG" % i)
            l.append(image(model, ref))
            print("%s: %s" % (model, l[-1]["image"]))
    except (Refused, urllib.error.URLError, KeyError, ValueError, tarfile.TarError) as e:
        sys.exit("start-images.py: %s" % e)
    with open(a.out + ".new", "w") as f:
        json.dump({"images": l}, f, indent=1)
        f.write("\n")
    os.replace(a.out + ".new", a.out)


if __name__ == "__main__":
    main()
