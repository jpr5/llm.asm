#!/usr/bin/env python3
"""parts.py [--out FILE] REGISTRY/NAME:TAG ... -- what tie build puts a model beside.

Writes server/internal/imagebuild/parts.json, which is built into tie: the engine and the
server of a release for each platform, each a layer of one of its published server images,
by digest. A release runs it after its images are pushed and signed, and before it builds
tie (docs/DISTRIBUTION.md):

  scripts/dist/parts.py ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3 \\
      ghcr.io/jpr5/tie:server-qwen3.5-4b-q4_k_m-v1.2.3 ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3-attest

One image of the engine build qwen3, one of qwen35 (they differ on x86-64), and one with
attestation, if there is any. All have to be of one release: the same version, commit and
date, and where two have the same program the same bytes. It reads them from the registry
without a login, as tie will. The models are not downloaded.
"""
import argparse
import gzip
import importlib.util
import io
import json
import os
import re
import sys
import tarfile
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "server", "internal", "imagebuild", "parts.json")
spec = importlib.util.spec_from_file_location("start_images", os.path.join(HERE, "start-images.py"))
si = importlib.util.module_from_spec(spec)
spec.loader.exec_module(si)
Refused = si.Refused
OCI = "org.opencontainers.image."


def program(reg, layer):
    """The one program that is all there is in a layer: (name, sha256, sha256 of the layer unpacked), or None."""
    b = gzip.decompress(reg.blob(layer))
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        l = t.getmembers()
        if len(l) != 1 or not l[0].isfile() or l[0].name not in ("asm-llm", "server"):
            return None
        return l[0].name, si.sha256(t.extractfile(l[0]).read()), si.sha256(b)


def image(ref):
    """(release, parts) of a server image."""
    m = re.fullmatch(r"([^/]+)/(.+?):([^:/@]+)", ref)
    if not m:
        raise Refused("%s: want REGISTRY/NAME:TAG" % ref)
    host, name, tag = m.groups()
    reg = si.Registry(host, name)
    release, parts = None, []
    for x in json.loads(reg.get("manifests/" + tag, si.TYPES)).get("manifests", []):
        p = x.get("platform", {})
        if p.get("os") != "linux":
            continue
        platform = "linux/" + p["architecture"]
        b = reg.get("manifests/" + x["digest"], si.MANIFEST)
        if "sha256:" + si.sha256(b) != x["digest"]:
            raise Refused("%s: other bytes than its digest says" % x["digest"])
        d = json.loads(b)
        labels = json.loads(reg.blob(d["config"]))["config"]["Labels"]
        this = {k: labels[OCI + k] for k in ("version", "revision", "created")}
        if release not in (None, this):
            raise Refused("%s: its platforms are of two releases" % ref)
        release = this
        attest = next((v for k, v in labels.items() if k.endswith(".build.attest")), "0") == "1"
        build, found = None, {}
        for layer in d["layers"]:
            if layer["size"] > si.LAYER_MAX:
                continue
            got = program(reg, layer)
            if got:
                found[got[0]] = {"repository": "%s/%s" % (host, name), "layer": layer["digest"], "diff_id": "sha256:" + got[2],
                                 "size": layer["size"], "sha256": got[1]}
            else:
                with tarfile.open(fileobj=io.BytesIO(reg.blob(layer))) as t:
                    for f in t:
                        if f.name.lstrip("./") == "licenses/BUILD.JSON":
                            build = json.load(t.extractfile(f))
        if set(found) != {"asm-llm", "server"} or not build:
            raise Refused("%s, %s: no engine, server and BUILD.JSON, each in its own layer" % (ref, platform))
        # the ARM64 engine is one program for both builds
        for arch in ("qwen3", "qwen35") if platform == "linux/arm64" else (build["model"]["arch"],):
            parts.append(dict({"name": "engine", "platform": platform, "arch": arch}, **found["asm-llm"]))
        parts.append(dict({"name": "server-attest" if attest else "server", "platform": platform}, **found["server"]))
    if not parts:
        raise Refused("%s has no image for Linux" % ref)
    return release, parts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("images", nargs="+", metavar="REF")
    a = p.parse_args()
    release, parts = None, {}
    try:
        for ref in a.images:
            this, l = image(ref)
            if release not in (None, this):
                raise Refused("%s is of another release than the images before it: %s, not %s" % (ref, this, release))
            release = this
            for x in l:
                key = (x["name"], x["platform"], x.get("arch", ""))
                if parts.setdefault(key, x)["sha256"] != x["sha256"]:
                    raise Refused("%s has another %s for %s than an image before it" % (ref, x["name"], x["platform"]))
    except (Refused, urllib.error.URLError, OSError, KeyError, ValueError, tarfile.TarError) as e:
        sys.exit("parts.py: %s" % e)
    for (name, platform, arch), x in sorted(parts.items()):
        print("%s %s: %s, %.1f MB" % (" ".join(filter(None, (name, arch))), platform, x["layer"], x["size"] / 1e6))
    with open(a.out + ".new", "w") as f:
        json.dump(dict(release, parts=[parts[k] for k in sorted(parts)]), f, indent=1)
        f.write("\n")
    os.replace(a.out + ".new", a.out)


if __name__ == "__main__":
    main()
