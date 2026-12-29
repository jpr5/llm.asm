#!/usr/bin/env python3
"""parts.py [--out FILE] [--layout DIR [--boot NAME=FILE ...]] REGISTRY/NAME:TAG ... -- what tie build puts a model beside.

Writes server/internal/imagebuild/parts.json, which is built into tie: the engine and the
server of a release for each platform, each a layer of one of its published server images,
by digest. A release runs it after its images are pushed and signed, and before it builds
tie (docs/DISTRIBUTION.md):

  scripts/dist/parts.py ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3 \\
      ghcr.io/jpr5/tie:server-qwen3.5-4b-q4_k_m-v1.2.3 ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3-attest

One image of the engine build qwen3, one of qwen35 (they differ on x86-64), one with
attestation and one GPU container on NVIDIA's driver, if there are any. All have to be of one release: the same version, commit and
date, and where two have the same program the same bytes. The release gives them with
their digests (:TAG@sha256:...), which signed-ref.sh has found signed. It reads them from the registry
without a login, as tie will. The models are not downloaded.

--layout DIR also writes an image of these programs and nothing else, an OCI layout that
`crane push --index DIR REGISTRY/NAME:parts-vVERSION` publishes (NAME that of the images
above). Its layers are the same bytes, so a registry holds them once, and they stay when a
model's image is deleted. Only there are the boot files of the images without an operating system:

  --boot arm64=build/a64/bm/asmllm-dual/BOOTAA64.EFI     both engine builds
  --boot amd64:qwen3=build/x86/bm/nitro-tls-asmllm/BOOTX64.EFI
  --boot amd64:qwen35=build/x86/bm/nitro-tls-asmllm-qwen35/BOOTX64.EFI
  --boot gpu-nvidia-linux=build/gpu/vfio/nvidia-linux/tie-gpu     no boot file: the GPU container's program
  --boot server-gpu=FILE     no boot file either: that container's server, where there is no published container to take it from
  --boot amd64:qwen3:attest=build/x86/bm/tls-asmllm/BOOTX64.EFI     for confidential VMs (and :qwen35:attest)
  --boot gpu-nvidia-ga10x:disk=build/gpu/bm/nvidia-ga10x-https/BOOTX64.EFI     a GPU's (and nvidia-ad10x, nvidia-gb20x)
  --boot firmware-nvidia=build/gpu/firmware/VERSION     what those load into the GPU: NVIDIA's file, unmodified,
      with NVIDIA's licence and a README beside it, checked against gpu/firmware.pins

parts.py --rows MATRIX REGISTRY/NAME VERSION [GPU_ROWS] prints the images to give it, for the release
workflow's matrix of images.
"""
import argparse
import gzip
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "server", "internal", "imagebuild", "parts.json")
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
        if len(l) != 1 or not l[0].isfile() or l[0].name not in ("asm-llm", "server", "tie-gpu"):
            return None
        return l[0].name, si.sha256(t.extractfile(l[0]).read()), si.sha256(b)


def image(ref):
    """(release, parts) of a server image."""
    m = re.fullmatch(r"([^/]+)/([^:@]+):([^:/@]+)(?:@(sha256:[0-9a-f]{64}))?", ref)
    if not m:
        raise Refused("%s: want REGISTRY/NAME:TAG or REGISTRY/NAME:TAG@sha256:..." % ref)
    host, name, tag, digest = m.groups()
    reg = si.Registry(host, name)
    release, parts = None, []
    top = reg.get("manifests/" + (digest or tag), si.TYPES)
    if digest and "sha256:" + si.sha256(top) != digest:
        raise Refused("%s: other bytes than its digest says" % ref)
    for x in json.loads(top).get("manifests", []):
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
        family = labels.get("io.github.jpr5.tie.gpu-family")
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
        if family and set(found) == {"tie-gpu", "server"}:      # a GPU container: its own server, and the GPU's program
            parts.append(dict({"name": "gpu-" + family, "platform": platform}, **found["tie-gpu"]))
            parts.append(dict({"name": "server-gpu", "platform": platform}, **found["server"]))
            continue
        if set(found) != {"asm-llm", "server"} or not build:
            raise Refused("%s, %s: no engine, server and BUILD.JSON, each in its own layer" % (ref, platform))
        # the ARM64 engine is one program for both builds
        for arch in ("qwen3", "qwen35") if platform == "linux/arm64" else (build["model"]["arch"],):
            parts.append(dict({"name": "engine", "platform": platform, "arch": arch}, **found["asm-llm"]))
        parts.append(dict({"name": "server-attest" if attest else "server", "platform": platform}, **found["server"]))
    if not parts:
        raise Refused("%s has no image for Linux" % ref)
    return release, parts


def made_here(name, data, magic, mode, repository, path, more=()):
    """A layer with one file, and those that have to be beside it: what is known of the part, and the layer's bytes."""
    if not data.startswith(magic):
        raise Refused("%s is no boot file or program" % path)
    flat = io.BytesIO()
    with tarfile.open(fileobj=flat, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for n, d in ((name, data),) + tuple(more):
            i = tarfile.TarInfo(n)
            i.size, i.mode = len(d), mode
            t.addfile(i, io.BytesIO(d))
    b = gzip.compress(flat.getvalue(), 9, mtime=0)
    return {"repository": repository, "layer": "sha256:" + si.sha256(b), "diff_id": "sha256:" + si.sha256(flat.getvalue()), "size": len(b),
            "sha256": si.sha256(data)}, b


def firmware(folder, repository):
    """NVIDIA's firmware as firmware.sh puts it on a disk: the pinned files, unmodified, and the README."""
    pins, version = {}, None
    with open(os.path.join(ROOT, "gpu", "firmware.pins")) as f:
        for l in f:
            w = l.split()
            if w[:1] == ["version"]:
                version = w[1]
            elif w[:1] == ["file"]:
                pins[os.path.basename(w[1])] = (int(w[2]), w[3])
    data = {}
    for name in ("gsp_ga10x.bin", "LICENSE"):
        with open(os.path.join(folder, name), "rb") as f:
            data[name] = f.read()
        if (len(data[name]), si.sha256(data[name])) != pins[name]:
            raise Refused("%s/%s is not NVIDIA's of %s: gpu/firmware.pins has another sha256" % (folder, name, version))
    readme = subprocess.run(["sh", os.path.join(ROOT, "scripts", "gpu", "firmware.sh"), "readme"], check=True, capture_output=True).stdout
    part, b = made_here("GSP.DAT", data["gsp_ga10x.bin"], b"", 0o644, repository, folder,
                        (("NVIDIA/LICENSE.txt", data["LICENSE"]), ("NVIDIA/README.txt", readme)))
    return dict(part, name="firmware-nvidia", platform="linux/amd64", version=version), b


def boot(spec, repository):
    """The parts and the layer of a boot file: [part, ...], the layer's bytes."""
    gpu = re.fullmatch(r"(gpu-nvidia-linux|server-gpu)=(.+)", spec)
    if gpu:
        with open(gpu[2], "rb") as f:
            part, b = made_here("server" if gpu[1] == "server-gpu" else "tie-gpu", f.read(), b"\x7fELF", 0o755, repository, gpu[2])
        return [dict(part, name=gpu[1], platform="linux/amd64")], b
    disk = re.fullmatch(r"gpu-(nvidia-(?:ga10x|ad10x|gb20x)):disk=(.+)", spec)
    if disk:
        with open(disk[2], "rb") as f:
            part, b = made_here("BOOTX64.EFI", f.read(), b"MZ", 0o644, repository, disk[2])
        return [dict(part, name="boot-gpu-" + disk[1], platform="linux/amd64")], b
    if spec.startswith("firmware-nvidia="):
        part, b = firmware(spec.split("=", 1)[1], repository)
        return [part], b
    m = re.fullmatch(r"(arm64|amd64:(qwen3|qwen35)(:attest)?)=(.+)", spec)
    if not m:
        raise Refused("--boot %s: want arm64=FILE, amd64:qwen3=FILE, amd64:qwen35=FILE, amd64:BUILD:attest=FILE, "
                      "gpu-nvidia-linux=FILE, server-gpu=FILE, gpu-FAMILY:disk=FILE or firmware-nvidia=FOLDER" % spec)
    machine = m[1].split(":")[0]
    with open(m[4], "rb") as f:
        part, b = made_here({"arm64": "BOOTAA64.EFI", "amd64": "BOOTX64.EFI"}[machine], f.read(), b"MZ", 0o644, repository, m[4])
    part.update(name="boot-attest" if m[3] else "boot", platform="linux/" + machine)
    return [dict(part, arch=a) for a in (("qwen3", "qwen35") if machine == "arm64" else (m[2],))], b


def layout(out, release, parts, made):
    """An OCI layout: for each platform the parts' layers, named by an annotation."""
    os.makedirs(os.path.join(out, "blobs", "sha256"))

    def put(b):
        if not isinstance(b, bytes):
            b = json.dumps(b, sort_keys=True, separators=(",", ":")).encode()
        with open(os.path.join(out, "blobs", "sha256", si.sha256(b)), "wb") as f:
            f.write(b)
        return {"digest": "sha256:" + si.sha256(b), "size": len(b)}
    index = []
    for platform in sorted({x["platform"] for x in parts}):
        names, layers = {}, []
        for x in parts:
            if x["platform"] == platform:
                names.setdefault(x["layer"], (x, []))[1].append(" ".join(filter(None, (x["name"], x.get("arch")))))
        for digest, (x, what) in names.items():
            b = made.get(digest) or si.Registry(*x["repository"].split("/", 1)).blob({"digest": digest})
            layers.append(dict(put(b), mediaType="application/vnd.oci.image.layer.v1.tar+gzip", annotations={"io.github.jpr5.tie.parts": ", ".join(what)}))
        arch = platform.split("/")[1]
        labels = {OCI + k: v for k, v in release.items()}
        labels.update({OCI + "title": "tie-parts", OCI + "licenses": "MIT AND BSD-3-Clause AND Apache-2.0" +
                       (" AND LicenseRef-NVIDIA-Driver" if any(x["name"] == "firmware-nvidia" for x, _ in names.values()) else "")})
        config = put({"architecture": arch, "os": "linux", "created": release["created"], "config": {"Labels": labels},
                      "rootfs": {"type": "layers", "diff_ids": [names[l["digest"]][0]["diff_id"] for l in layers]}})
        m = put({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "layers": layers,
                 "config": dict(config, mediaType="application/vnd.oci.image.config.v1+json")})
        index.append(dict(m, mediaType="application/vnd.oci.image.manifest.v1+json", platform={"architecture": arch, "os": "linux"}))
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json", "manifests": index}, f)
    with open(os.path.join(out, "oci-layout"), "w") as f:
        f.write('{"imageLayoutVersion":"1.0.0"}')


def rows(matrix, repo, version, gpu_rows=""):
    """The images to read, from the release workflow's matrix: the first server row of each
    engine build that runs on both platforms, and the first of each with attestation."""
    with open(os.path.join(HERE, "models.tsv")) as f:
        head = f.readline().rstrip("\n").split("\t")
        table = {r["row"]: r for r in (dict(zip(head, l.rstrip("\n").split("\t"))) for l in f)}
    out = {}
    for x in json.loads(matrix):
        r = table[x["row"]]
        # (tie build puts the model into its images: the server of one that downloads it has code for that)
        if x["kind"] == "server" and r["platforms"].count(",") == 1 and r["kind"] != "fetch":
            out.setdefault((bool(x.get("attest")), r["arch"]), "%s:server-%s-v%s%s" % (repo, x["row"], version, x.get("attest", "")))
    if (False, "qwen3") not in out or (False, "qwen35") not in out:
        raise Refused("the release has no server image of each engine build")
    # the server and the GPU program are the same whatever the model, if it is in the image
    attest = [out[k] for k in sorted(out) if k[0]][:1]
    gpu = sorted(gpu_rows.split(), key=lambda r: table.get(r, {}).get("kind") == "fetch")[:1]
    return [out[False, "qwen3"], out[False, "qwen35"]] + attest + ["%s:gpu-%s-v%s" % (repo, r, version) for r in gpu]


def main():
    if sys.argv[1:2] == ["--rows"]:
        try:
            print(" ".join(rows(*sys.argv[2:])))
        except (Refused, TypeError, ValueError, KeyError) as e:
            sys.exit("parts.py --rows: %s" % e)
        return
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("--layout", metavar="DIR")
    p.add_argument("--boot", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("images", nargs="+", metavar="REF")
    a = p.parse_args()
    release, parts, made = None, {}, {}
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
        if a.boot and not a.layout:
            raise Refused("--boot needs --layout: no other image has a boot file as a layer")
        for spec in a.boot:
            l, b = boot(spec, a.images[0].split("@")[0].rsplit(":", 1)[0])
            for x in l:
                made[x["layer"]] = b
                parts[x["name"], x["platform"], x.get("arch", "")] = x
        if a.layout:
            layout(a.layout, release, [parts[k] for k in sorted(parts)], made)
    except (Refused, urllib.error.URLError, OSError, KeyError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as e:
        sys.exit("parts.py: %s" % e)
    for (name, platform, arch), x in sorted(parts.items()):
        print("%s %s: %s, %.1f MB" % (" ".join(filter(None, (name, arch))), platform, x["layer"], x["size"] / 1e6))
    with open(a.out + ".new", "w") as f:
        json.dump(dict(release, parts=[parts[k] for k in sorted(parts)]), f, indent=1)
        f.write("\n")
    os.replace(a.out + ".new", a.out)


if __name__ == "__main__":
    main()
