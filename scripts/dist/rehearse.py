#!/usr/bin/env python3
"""rehearse.py -- the images of a dry run, from the job that built them to the jobs that read them.

A dry run pushes no image: each job has a registry of its own, gone with its runner. But
the parts and tie jobs read the images of other jobs. So those keep them, without
their models, as artifacts of the run, and these serve them again (.github/workflows/release.yml):

  rehearse.py keep 127.0.0.1/OWNER/NAME:TAG DIR    copy an image out of this machine's registry: its manifests,
                                                   settings and every layer that parts.py and start-images.py read
  rehearse.py serve PORT DIR ...                   a registry on 127.0.0.1 to read from, with what is in the folders.
                                                   A folder can be an OCI layout too. Under any name, without a login

A model's layer is not there: whoever asks for it gets a 404.
"""
import http.server
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("start_images", os.path.join(HERE, "start-images.py"))
si = importlib.util.module_from_spec(spec)
spec.loader.exec_module(si)


def keep(ref, out):
    m = re.fullmatch(r"(127\.0\.0\.1(?::[0-9]+)?)/([^:@]+):([^:/@]+)", ref)
    if not m:
        raise si.Refused("%s: want 127.0.0.1/OWNER/NAME:TAG, an image in this machine's registry" % ref)
    reg = si.Registry(m[1], m[2])
    os.makedirs(os.path.join(out, "blobs", "sha256"), exist_ok=True)
    os.makedirs(os.path.join(out, "tags"), exist_ok=True)

    def put(b):
        with open(os.path.join(out, "blobs", "sha256", si.sha256(b)), "wb") as f:
            f.write(b)
        return "sha256:" + si.sha256(b)

    top = reg.get("manifests/" + m[3], si.TYPES)
    left = 0
    for x in json.loads(top)["manifests"]:
        if x.get("platform", {}).get("os") != "linux":      # buildx's SBOM and provenance
            continue
        b = reg.get("manifests/" + x["digest"], si.MANIFEST)
        if put(b) != x["digest"]:
            raise si.Refused("%s: other bytes than its digest says" % x["digest"])
        d = json.loads(b)
        for layer in [d["config"]] + d["layers"]:
            if layer["size"] > si.LAYER_MAX:
                left += 1
            elif not os.path.exists(os.path.join(out, "blobs", "sha256", layer["digest"][7:])):
                put(reg.blob(layer))
    with open(os.path.join(out, "tags", m[3]), "w") as f:
        f.write(put(top))
    print("%s: kept in %s, without %d large layers" % (ref, out, left))


def serve(port, dirs):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self, body):
            m = re.fullmatch(r"/v2/(?:.+/(manifests|blobs)/([A-Za-z0-9_][A-Za-z0-9._-]*|sha256:[0-9a-f]{64}))?", self.path)
            code, data, kind, digest = 404, b'{"errors":[{"code":"NOT_FOUND"}]}', "application/json", None
            if m and not m[1]:
                code, data = 200, b"{}"
            elif m:
                digest = m[2]
                if m[1] == "manifests" and ":" not in digest:
                    tags = [t for t in (os.path.join(d, "tags", digest) for d in dirs) if os.path.isfile(t)]
                    digest = ""
                    if tags:
                        with open(tags[0]) as f:
                            digest = f.read()
                files = [f for f in (os.path.join(d, "blobs", "sha256", digest[7:]) for d in dirs) if digest and os.path.isfile(f)]
                if files:
                    with open(files[0], "rb") as f:
                        code, data = 200, f.read()
                    kind = json.loads(data).get("mediaType", si.MANIFEST.split(",")[0]) if m[1] == "manifests" else "application/octet-stream"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            if code == 200 and digest:
                self.send_header("Docker-Content-Digest", digest)
            self.end_headers()
            if body:
                self.wfile.write(data)

        def do_GET(self):
            self.answer(True)

        def do_HEAD(self):
            self.answer(False)

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "keep":
        try:
            keep(a[1], a[2])
        except (si.Refused, OSError, KeyError, ValueError) as e:
            sys.exit("rehearse.py: %s" % e)
    elif len(a) >= 3 and a[0] == "serve" and a[1].isdigit():
        serve(int(a[1]), a[2:]).serve_forever()
    else:
        sys.exit(__doc__)
