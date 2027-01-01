#!/usr/bin/env python3
"""image_kit.py -- a container image without its model file, and the same image again from it

  pack IMG.tar KIT.tgz       IMG.tar as `crane pull` or `docker save` writes it. KIT.tgz: its configuration and layers, but
                             of the layer that is /model/model.gguf only what lies around the file (12 MB, not 2.5 GB)
  about KIT.tgz              the image's labels and the model's sha256 and size, as JSON
  files KIT.tgz DIR          the files of the small layers (the engine, the firmware, the licences) into DIR
  load KIT.tgz [MODEL.gguf]  the image as `docker load` reads it, on stdout; without a model if the image has none

gpu-container.yml keeps the kit of each image it checked, so that the image can run on a card before it is published
(scripts/gpu/v710-check.sh). `files` and `load` check every layer against the image's configuration (its diff_ids), and the
configuration against its name: what `load` writes is the image that was packed, or nothing at all."""
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile

MODEL = "model/model.gguf"
PIECE = 1 << 22


def die(why):
    sys.exit("image_kit.py: " + why)


def pack(img, kit):
    with tarfile.open(img) as t, tarfile.open(kit, "w:gz") as out:
        def add(name, data):
            i = tarfile.TarInfo(name)
            i.size = len(data)
            out.addfile(i, io.BytesIO(data))
        m = json.load(t.extractfile("manifest.json"))[0]
        config = t.extractfile(m["Config"]).read()
        layers, model = [], None
        for name in m["Layers"]:
            raw = t.extractfile(name)
            packed = raw.read(2) == b"\x1f\x8b"
            raw.seek(0)
            f = gzip.GzipFile(fileobj=raw) if packed else raw
            with tarfile.open(fileobj=f) as layer:
                at = next((x for x in layer if x.name.strip("./") == MODEL), None)
            f.seek(0)
            n = "layer-%d.tar" % len(layers)
            layers.append(n)
            if not at:
                add(n, f.read())
                continue
            add(n + ".head", f.read(at.offset_data))
            h, left = hashlib.sha256(), at.size
            while left:
                b = f.read(min(PIECE, left))
                if not b:
                    die("%s ends %d bytes before the end of its %s" % (name, left, MODEL))
                h.update(b)
                left -= len(b)
            add(n + ".tail", f.read())
            model = {"layer": n, "sha256": h.hexdigest(), "bytes": at.size}
        # (an image that downloads its model has none: the kit is all of it)
        add("config.json", config)
        add("kit.json", json.dumps({"image": hashlib.sha256(config).hexdigest(), "layers": layers, "model": model}).encode())


class Kit:
    def __init__(self, path):
        with tarfile.open(path) as t:
            self.f = {i.name: t.extractfile(i).read() for i in t if i.isfile()}
        self.k = json.loads(self.f["kit.json"])
        if hashlib.sha256(self.f["config.json"]).hexdigest() != self.k["image"]:
            die("the configuration is not the image's")
        self.config = json.loads(self.f["config.json"])
        self.ids = dict(zip(self.k["layers"], (d.split(":")[1] for d in self.config["rootfs"]["diff_ids"])))
        if len(self.ids) != len(self.config["rootfs"]["diff_ids"]):
            die("the kit has not every layer")
        for n in self.small():
            if hashlib.sha256(self.f[n]).hexdigest() != self.ids[n]:
                die("%s is not the image's" % n)

    def small(self):
        return [n for n in self.k["layers"] if not self.k["model"] or n != self.k["model"]["layer"]]

    def about(self):
        return {"image": self.k["image"], "model": self.k["model"] and {x: self.k["model"][x] for x in ("sha256", "bytes")}, "labels": self.config["config"].get("Labels") or {}}

    def files(self, to):
        for n in self.small():
            with tarfile.open(fileobj=io.BytesIO(self.f[n])) as t:
                for i in t:
                    if i.isfile() and ".." not in i.name.split("/"):
                        p = os.path.join(to, i.name.lstrip("/"))
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        with open(p, "wb") as f:
                            shutil.copyfileobj(t.extractfile(i), f)
                        os.chmod(p, i.mode | 0o600)

    def load(self, model, out):
        m = self.k["model"]
        if bool(m) != bool(model):
            die("this image %s" % ("needs its model, a file" if m else "has no model in it: leave the file out"))
        if m:
            head, tail = self.f[m["layer"] + ".head"], self.f[m["layer"] + ".tail"]
            h, own = hashlib.sha256(head), hashlib.sha256()
            f = open(model, "rb")                   # all of it, before the first byte goes out; and what goes out is this very file
            for b in iter(lambda: f.read(PIECE), b""):
                h.update(b)
                own.update(b)
            h.update(tail)
            if own.hexdigest() != m["sha256"]:
                die("%s is not the image's model" % model)
            if h.hexdigest() != self.ids[m["layer"]]:
                die("the model's layer is not the image's")
        label = (self.config["config"].get("Labels") or {}).get("org.opencontainers.image.ref.name", "image")
        manifest = [{"Config": self.k["image"] + ".json", "RepoTags": ["localhost/tie-kit:" + label], "Layers": self.k["layers"]}]
        with tarfile.open(fileobj=out, mode="w|") as t:
            def add(name, size, data):
                i = tarfile.TarInfo(name)
                i.size = size
                t.addfile(i, data)
            for name, data in ((self.k["image"] + ".json", self.f["config.json"]), ("manifest.json", json.dumps(manifest).encode())):
                add(name, len(data), io.BytesIO(data))
            for n in self.k["layers"]:
                if not m or n != m["layer"]:
                    add(n, len(self.f[n]), io.BytesIO(self.f[n]))
                    continue
                f.seek(0)
                add(n, len(head) + m["bytes"] + len(tail), Chain(io.BytesIO(head), f, io.BytesIO(tail)))


class Chain:
    """files read one after the other"""
    def __init__(self, *files):
        self.files = list(files)

    def read(self, n):
        out = b""
        while self.files and len(out) < n:
            b = self.files[0].read(n - len(out))
            if not b:
                self.files.pop(0)
            out += b
        return out


def main(a):
    if len(a) == 3 and a[0] == "pack":
        pack(*a[1:])
    elif len(a) == 2 and a[0] == "about":
        print(json.dumps(Kit(a[1]).about(), indent=1))
    elif len(a) == 3 and a[0] == "files":
        Kit(a[1]).files(a[2])
    elif len(a) in (2, 3) and a[0] == "load":
        Kit(a[1]).load(a[2] if len(a) == 3 else None, sys.stdout.buffer)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
