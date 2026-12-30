#!/usr/bin/env python3
"""test_tie_build.py -- tie build and the release's own scripts make the same images.

  scripts/dist/test_tie_build.py --tie build/tie --dir build/gguf [--work DIR]

The scripts (build-push.sh, raw-image.sh, scripts/gpu/container.sh) compile the engine and the server with Docker
(buildx, a clean checkout) and put a model beside them: a table of one row says which, as for a row of models.tsv. The
images they make are then the published ones: this script serves them as a registry on 127.0.0.1, scripts/dist/parts.py
lists their engine and server as a release does, and tie builds the same models from those. Then the scripts do it once
more with the BUILD.JSON that tie wrote. Compared for each image and platform:
  - every file: its bytes, mode and owner;
  - the settings and the labels.
Then the image of tie serves, and tie verify passes on it, with the reference answer run again.
The same for a GPU container on NVIDIA's driver, but nothing here can run it.
And of the disk images without an operating system (--raw): every file on the disk (needs mtools), and with QEMU and its
firmware here tie's boots and answers a chat.
Last the engine and the server out of the image, given as files (--engine, --server): the same files again.
Not compared, because the scripts' own images differ in them from one build to the next: the times, the build records
(SBOM and provenance, which only the scripts' have), the packing. Of the GPU container also not the labels.
"""
import argparse
import gzip
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_tie import with_template  # noqa: E402
FAILS = []


def ok(good, what):
    print("%s %s" % ("PASS" if good else "FAIL", what), flush=True)
    if not good:
        FAILS.append(what)


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Archive:
    """An OCI archive: its blobs, the index, and each platform's image."""

    def __init__(self, path):
        with tarfile.open(path) as t:
            files = {m.name: t.extractfile(m).read() for m in t if m.isfile()}
        self.blobs = {"sha256:" + os.path.basename(n): b for n, b in files.items() if n.startswith("blobs/sha256/")}
        top = json.loads(files["index.json"])["manifests"][0]
        self.ref, self.index = top["annotations"]["io.containerd.image.name"], self.blobs[top["digest"]]
        self.images = {}
        if "layers" in json.loads(self.index):      # docker save of an image for one platform
            self.images["linux/amd64"] = json.loads(self.index)
            return
        for m in json.loads(self.index)["manifests"]:
            if m["platform"]["os"] == "linux":
                self.images["linux/" + m["platform"]["architecture"]] = json.loads(self.blobs[m["digest"]])

    def files(self, platform):
        out = {}
        for l in self.images[platform]["layers"]:
            b = self.blobs[l["digest"]]
            with tarfile.open(fileobj=io.BytesIO(gzip.decompress(b) if l["mediaType"].endswith("gzip") else b)) as t:
                for m in t:
                    name = "/" + m.name.strip("/")
                    out[name] = (m.type, oct(m.mode), m.uid, m.gid, sha(t.extractfile(m).read()) if m.isfile() else m.linkname)
        return out

    def read(self, platform, name):
        for l in reversed(self.images[platform]["layers"]):
            b = self.blobs[l["digest"]]
            if len(b) < 1 << 20:
                with tarfile.open(fileobj=io.BytesIO(gzip.decompress(b) if l["mediaType"].endswith("gzip") else b)) as t:
                    if name in t.getnames():
                        return t.extractfile(name).read()

    def config(self, platform):
        c = json.loads(self.blobs[self.images[platform]["config"]["digest"]])["config"]
        return c, c.pop("Labels")


def disk_files(img):
    """The files on a disk's partition: name -> bytes."""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["mcopy", "-s", "-n", "-i", img + "@@1M", "::/", d], check=True, env=dict(os.environ, MTOOLS_SKIP_CHECK="1"))
        out = {}
        for at, _, fs in os.walk(d):
            for f in fs:
                with open(os.path.join(at, f), "rb") as h:
                    out[os.path.relpath(os.path.join(at, f), d)] = h.read()
        return out


def boots(img, arch):
    """The disk under QEMU: the answer to a chat, or what the console said; None: no QEMU here."""
    qemu = {"amd64": "qemu-system-x86_64", "arm64": "qemu-system-aarch64"}[arch]
    code = {"amd64": "/usr/share/OVMF/OVMF_CODE_4M.fd", "arm64": "/usr/share/AAVMF/AAVMF_CODE.fd"}[arch]
    if not shutil.which(qemu) or not os.path.exists(code):
        return None
    with tempfile.TemporaryDirectory() as d, socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        port = k.getsockname()[1]
        k.close()
        shutil.copy(code.replace("CODE", "VARS"), d + "/vars")
        cmd = [qemu, "-M", {"amd64": "q35", "arm64": "virt"}[arch], "-cpu", {"amd64": "max", "arm64": "neoverse-n2"}[arch], "-smp", "2", "-m", "2G",
               "-display", "none", "-monitor", "none", "-no-reboot", "-serial", "file:" + d + "/log",
               "-drive", "if=pflash,format=raw,readonly=on,file=" + code, "-drive", "if=pflash,format=raw,file=" + d + "/vars",
               "-drive", "if=none,file=%s,format=raw,id=d0,readonly=on" % img, "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
               "-netdev", "user,id=n0,hostfwd=tcp:127.0.0.1:%d-:8443" % port, "-device", "virtio-net-pci,netdev=n0"]
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
        try:
            ask = urllib.request.Request("https://127.0.0.1:%d/v1/chat/completions" % port, headers={"Content-Type": "application/json"},
                                         data=b'{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}')
            own = ssl._create_unverified_context()      # the disk makes its key at the start, and nobody signs it
            for _ in range(150):
                time.sleep(2)
                try:
                    with urllib.request.urlopen(ask, timeout=120, context=own) as r:
                        return json.load(r)["choices"][0]
                except (OSError, ValueError):
                    if p.poll() is not None:
                        break
            with open(d + "/log", errors="replace") as f:
                return "no answer: " + f.read()[-3000:]
        finally:
            p.kill()
            p.wait()


def registry(archives, more):
    """The archives, and the blobs of an OCI layout, as a registry on 127.0.0.1 -> HOST:PORT/o/tie, their tags."""
    blobs, tags = {}, {}
    for a in archives:
        blobs.update(a.blobs)
        tags[a.ref.rsplit(":", 1)[1]] = a.index

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            at = self.path.rsplit("/", 1)[1]
            b = tags.get(at) or blobs.get(at)
            f = os.path.join(more, "blobs", *at.split(":"))
            if not b and os.path.isfile(f):
                with open(f, "rb") as h:
                    b = h.read()
            self.send_response(200 if b else 404)
            self.send_header("Content-Length", str(len(b or b"")))
            self.end_headers()
            self.wfile.write(b or b"")

        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "127.0.0.1:%d/o/tie" % s.server_port, sorted(tags)


def build(tie, model, name, out, options):
    args = ["build", model, "--name", name, "--base", BASE + "@" + REVISION, "--license", LICENSE, "--out", out] + options
    print("+ %s %s" % (tie, " ".join(args)), flush=True)
    subprocess.run([tie] + args, check=True, cwd=REPO)


BASE, REVISION, LICENSE = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", os.path.join(REPO, "licenses", "Apache-2.0.txt")


def script(path, args, name, arch, weights, manifest, work, **more):
    """One of the release's scripts, on a table with this model alone."""
    table = os.path.join(work, name + ".tsv")
    with open(os.path.join(HERE, "models.tsv")) as f:
        head = f.readline()
    with open(table, "w") as f:
        f.write(head + "\t".join([name, name, QUANT[name], "user", arch, BASE, REVISION, "-", "linux/arm64,linux/amd64", "server,eval,raw,gpu-nvidia-linux", "yes"]) + "\n")
    with open(os.path.join(REPO, "licenses", "MIT-llm.asm.txt")) as f:
        own = "; ".join(l.strip() for l in f if l.startswith("Copyright"))
    env = dict(os.environ, PROJECT="tie", OWNER="local", REGISTRY="localhost", IMAGE_NAME=name, SOURCE_URL="https://github.com/jpr5/llm.asm",
               LABEL_NS="io.github.jpr5.tie", COPYRIGHT_NOTICE=own, MODELS_TSV=table, USER_LICENSE=LICENSE, WEIGHTS=weights, BUILD_MANIFEST=manifest, FORCE_TAG="1", **more)
    print("+ sh %s %s" % (path, " ".join(args)), flush=True)
    subprocess.run(["sh", os.path.join(REPO, path)] + args, check=True, env=env, cwd=REPO)


def number_at(b, key):
    """Where a u32 value is in a GGUF header."""
    k = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 4)
    return b.index(k) + len(k)


def gpu_model(src, dst):
    """A file whose header the GPU's checks take (heads of 128 values, rows of 256); nothing loads it."""
    with open(src, "rb") as f:
        b = bytearray(f.read())
    for k, v in (("qwen3.embedding_length", 256), ("qwen3.attention.key_length", 128)):
        struct.pack_into("<I", b, number_at(b, k), v)
    with open(dst, "wb") as f:
        f.write(b)


QUANT = {}


def compare(what, x, y, p, labels=True):
    """One platform's image in two archives."""
    fx, fy = x.files(p), y.files(p)
    bx, by = x.read(p, "licenses/BUILD.JSON"), y.read(p, "licenses/BUILD.JSON")
    differ = [f for f in sorted(set(fx) | set(fy)) if fx.get(f) != fy.get(f) and f != "/licenses/BUILD.JSON"]
    ok(not differ, "%s: the same %d files%s" % (what, len(fy), "".join("\n     %s: %s, %s" % (f, fx.get(f), fy.get(f)) for f in differ)))
    ok(bx == by, "%s: the same BUILD.JSON" % what)
    (cx, lx), (cy, ly) = x.config(p), y.config(p)
    if not labels:
        ok(cx == cy, "%s: the same settings%s" % (what, "" if cx == cy else "\n     %s\n     %s" % (cx, cy)))
        return
    for l, b in ((lx, bx), (ly, by)):
        ok(l.pop("io.github.jpr5.tie.build.manifest.sha256") == sha(b), "%s: the label with BUILD.JSON's sha256" % what)
    ok(cx == cy, "%s: the same settings%s" % (what, "" if cx == cy else "\n     %s\n     %s" % (cx, cy)))
    ok(lx == ly, "%s: the same labels%s" % (what, "" if lx == ly else "\n     %s\n     %s" % (lx, ly)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tie", required=True)
    ap.add_argument("--dir", required=True, help="the generated models (make build/gguf/gguf.json)")
    ap.add_argument("--part", choices=("plain", "rest"), help="plain: the first model with its disks, and own programs; rest: the other one and the GPU container; default: both")
    ap.add_argument("--work", default=os.path.join(REPO, "build", "tie-build-test"))
    a = ap.parse_args()
    os.environ.setdefault("VERSION", "9.8.7")
    os.environ["TIE_CACHE"] = os.path.join(a.work, "cache")
    os.makedirs(a.work, exist_ok=True)
    tie = os.path.abspath(a.tie)
    notice, fine = os.path.join(a.work, "NOTICE"), os.path.join(a.work, "fine-tune.gguf")
    with open(notice, "w") as f:
        f.write("A notice of the owner's.\n")
    loop = b"{%- for message in messages %}"     # a template that is another text and renders the same
    with_template(os.path.join(a.dir, "synth-g1.gguf"), fine, lambda t: t.replace(loop, b"{#- the same -#}\n" + loop, 1))
    models = (("plain", fine, "qwen3", ["--eval", "--notice", notice, "--llama-cpp", "b12855", "--raw", "arm64,amd64"], ("server", "eval")),
              ("proof", os.path.join(a.dir, "synth-q1.gguf"), "qwen35", [], ("server",)))
    weights, first, theirs, ours = {}, {}, {}, {}
    for name, model, arch, _, _ in models:       # as published: what they say in BUILD.JSON is only which engine they have
        weights[name] = os.path.join(a.work, "in-" + name, name + ".gguf")
        os.makedirs(os.path.dirname(weights[name]), exist_ok=True)
        said = json.loads(subprocess.run([tie, "check", "--json", model], check=True, stdout=subprocess.PIPE).stdout)
        QUANT[name] = said["quant"]
        if said["template"]["action"] == "kept":
            shutil.copyfile(model, weights[name])
        else:
            subprocess.run([tie, "check", "--write", weights[name], model], check=True)
        manifest = os.path.join(a.work, "arch-%s.json" % name)
        with open(manifest, "w") as f:
            json.dump({"model": {"arch": arch}}, f)
        archive = os.path.join(a.work, "published-%s.oci.tar" % name)
        script("scripts/dist/build-push.sh", [name, "server"], name, arch, weights[name], manifest, a.work, OCI_OUT=archive)
        first[name] = Archive(archive)
    subprocess.run(["sh", os.path.join(REPO, "scripts", "gpu", "vfio.sh"), "nvidia-linux"], check=True)
    x86 = ["HOST_ARCH=x86_64"] + ["%s=x86_64-linux-gnu-%s" % (v, t) for v, t in (("LD", "ld"), ("X86_LD", "ld"), ("OBJCOPY", "objcopy"), ("X86_OBJCOPY", "objcopy"), ("BMX_OBJCOPY", "objcopy"))]
    subprocess.run(["make", "-C", REPO, "tls-sources", "TLS_ARCHS=aarch64 x86_64"], check=True, stdout=subprocess.DEVNULL)      # as a release: HTTPS
    subprocess.run(["make", "-C", REPO, "baremetal-a64-tls", "BM_ENGINE=asmllm"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["make", "-C", REPO, "baremetal-x86-nitro-tls", "BMX_ENGINE=asmllm"] + ([] if os.uname().machine == "x86_64" else x86), check=True, stdout=subprocess.DEVNULL)
    layout = os.path.join(a.work, "parts")
    shutil.rmtree(layout, ignore_errors=True)
    repo, tags = registry(first.values(), layout)
    parts, bm = os.path.join(a.work, "parts.json"), os.path.join(REPO, "build")
    gpu_server = os.path.join(a.work, "server-gpu")         # as scripts/gpu/container.sh builds it: Go gives the same bytes
    subprocess.run(["go", "build", "-trimpath", "-tags", "gpu,attest,nofetch", "-ldflags=-s -w", "-buildvcs=false", "-o", gpu_server, "."], check=True,
                   cwd=os.path.join(REPO, "server"), env=dict(os.environ, GOOS="linux", GOARCH="amd64", CGO_ENABLED="0"))
    subprocess.run([sys.executable, os.path.join(HERE, "parts.py"), "--out", parts, "--layout", layout, "--boot", "arm64=%s/a64/bm/tls-asmllm-dual/BOOTAA64.EFI" % bm,
                    "--boot", "amd64:qwen3=%s/x86/bm/nitro-tls-asmllm/BOOTX64.EFI" % bm,
                    "--boot", "server-gpu=" + gpu_server, "--boot", "gpu-nvidia-linux=%s/gpu/vfio/nvidia-linux/tie-gpu" % bm] + ["%s:%s" % (repo, t) for t in tags], check=True)

    models = [m for m in models if a.part in (None, "plain" if m[0] == "plain" else "rest")]        # (what is above, both parts need)
    for name, model, arch, options, forms in models:
        out = os.path.join(a.work, "tie-" + name)
        build(tie, model, name, out, options + ["--parts", parts])
        for form in forms:
            archive = os.path.join(a.work, "script-%s-%s.oci.tar" % (name, form))
            more = {"USER_NOTICE": notice} if name == "plain" else {}
            script("scripts/dist/build-push.sh", [name, form], name, arch, os.path.join(out, name + ".gguf"), os.path.join(out, "BUILD-%s.json" % form), a.work,
                   OCI_OUT=archive, **more)
            x, y = theirs.setdefault((name, form), Archive(archive)), ours.setdefault((name, form), Archive(os.path.join(out, "%s-%s.oci.tar" % (name, form))))
            ok(x.ref == y.ref and list(x.images) == list(y.images), "%s, %s: the tag and the platforms, %s %s" % (name, form, y.ref, list(y.images)))
            for p in x.images:
                compare("%s, %s, %s" % (name, form, p), x, y, p)

    if a.part != "plain":
        # the GPU container: the image that the script leaves with Docker
        gpu, out = os.path.join(a.work, "gpu.gguf"), os.path.join(a.work, "tie-gpu")
        gpu_model(os.path.join(a.dir, "synth-g1.gguf"), gpu)
        build(tie, gpu, "gpu", out, ["--gpu", "nvidia-linux", "--form", "container", "--platforms", "", "--skip-reference", "--parts", parts])
        y, lic, manifest = Archive(os.path.join(out, "gpu-gpu-nvidia-linux.oci.tar")), os.path.join(a.work, "licenses-gpu"), os.path.join(out, "BUILD-gpu-container-nvidia-linux.json")
        with open(manifest) as f:
            QUANT["gpu"] = json.load(f)["model"]["quant"]
        script("scripts/dist/licenses.sh", ["gpu", "gpu-container", lic], "gpu", "qwen3", gpu, manifest, a.work)
        saved = os.path.join(a.work, "script-gpu.tar")
        script("scripts/gpu/container.sh", ["nvidia-linux", y.ref], "gpu", "qwen3", gpu, manifest, a.work, MODEL_NAME="gpu", LICENSES_DIR=lic, OCI_OUT=saved,
               GPU_PROGRAM="%s/gpu/vfio/nvidia-linux/tie-gpu" % bm)
        subprocess.run(["docker", "rmi", y.ref], capture_output=True)
        compare("gpu, linux/amd64", Archive(saved), y, "linux/amd64", labels=False)

    if a.part != "rest":
        # the disks
        for arch in ("arm64", "amd64"):
            name = "tie-plain-v%s-%s.img" % (os.environ["VERSION"], arch)
            x, y = os.path.join(REPO, "build", "dist", "plain", "raw", name), os.path.join(a.work, "tie-plain", name)
            script("scripts/dist/raw-image.sh", ["plain"], "plain", "qwen3", os.path.join(a.work, "tie-plain", "plain.gguf"), os.path.join(a.work, "tie-plain", "BUILD-raw-%s.json" % arch),
                   a.work, RAW_ARCH=arch, STEPS="build", USER_NOTICE=notice)
            ok(os.path.getsize(x) == os.path.getsize(y), "raw, %s: a disk of the same size" % arch)
            about = []
            for f in (x, y):
                with open(f + ".json") as h:
                    about.append(json.load(h))
                with open(f, "rb") as h, open(f + ".sha256") as g:
                    sum = hashlib.file_digest(h, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha(h.read())
                    ok(about[-1].pop("sha256") == sum and g.read() == "%s  %s\n" % (sum, name), "raw, %s: its sha256" % arch)
            manifests = [m["build_manifest_sha256"] for m in about]
            with open(x + ".expect.json") as f, open(y + ".expect.json") as g:
                ok(json.load(f) == json.load(g), "raw, %s: the same .expect.json" % arch)
            ok(about[0] == about[1] and list(about[0]) == list(about[1]), "raw, %s: the same .json %s" % (arch, "" if about[0] == about[1] else about))
            if shutil.which("mcopy"):
                fx, fy = disk_files(x), disk_files(y)
                ok(manifests == [sha(d["LICENSES/BUILD.JSON"]) for d in (fx, fy)], "raw, %s: the .json names BUILD.JSON" % arch)
                differ = [f for f in sorted(set(fx) | set(fy)) if fx.get(f) != fy.get(f)]
                ok(not differ and "MODEL.BIN" in fy, "raw, %s: the same %d files on the disk %s" % (arch, len(fy), " ".join(differ)))
                if "LLM.CFG" in differ:
                    print(fx["LLM.CFG"].decode(), fy["LLM.CFG"].decode())
            else:
                print("SKIP raw, %s: no mtools" % arch)
            for who, img in (("tie", y), ("script", x)):
                said = boots(img, arch)
                if said is None:
                    print("SKIP raw, %s: no QEMU with firmware here" % arch)
                    break
                first = said if who == "tie" else first
                ok(isinstance(said, dict) and said == first, "raw, %s: the %s's disk boots and answers: %s" % (arch, who, said))

    # it serves, and gives the reference answer
    arch = {"aarch64": "arm64", "x86_64": "amd64"}[subprocess.run(["docker", "info", "--format", "{{.Architecture}}"], capture_output=True, text=True).stdout.strip()]
    for name, _, _, _, _ in models:
        tag = ours[name, "server"].ref
        out = os.path.join(a.work, "tie-" + name)
        r = subprocess.run(["docker", "load", "-i", os.path.join(out, name + "-server.oci.tar")], capture_output=True, text=True)
        ok(r.returncode == 0, "%s: docker load: %s" % (name, (r.stdout + r.stderr).strip()))
        r = subprocess.run(["docker", "run", "-d", "--memory", "4g", "-p", "127.0.0.1::8080", "-e", "TIE_EXACT=1", "-e", "NO_API_KEY=1", tag], capture_output=True, text=True)
        cid = r.stdout.strip()
        try:
            port = subprocess.run(["docker", "port", cid, "8080"], capture_output=True, text=True).stdout.split(":")[-1].strip()
            manifest = os.path.join(out, "BUILD-server.json")
            for _ in range(60):
                time.sleep(1)
                if subprocess.run(["curl", "-sf", "http://127.0.0.1:%s/readyz" % port], capture_output=True).returncode == 0:
                    break
            r = subprocess.run([tie, "verify", "--url", "http://127.0.0.1:" + port, "--manifest", manifest])
            ok(r.returncode == 0, "%s: it serves, and gives the reference answer" % name)
            if r.returncode:
                subprocess.run(["docker", "logs", cid])
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        r = subprocess.run([tie, "verify", "--image", tag, "--platform", "linux/" + arch, "--manifest", manifest, "--rerun"])
        ok(r.returncode == 0, "%s: tie verify --image --rerun" % name)
        subprocess.run(["docker", "rmi", tag], capture_output=True)

    if a.part != "rest":
        # the engine and the server as files
        x, out = theirs["plain", "server"], os.path.join(a.work, "tie-own")
        for f in ("asm-llm", "server"):
            for l in x.images["linux/amd64"]["layers"]:
                b = x.blobs[l["digest"]]
                with tarfile.open(fileobj=io.BytesIO(gzip.decompress(b) if l["mediaType"].endswith("gzip") else b)) as t:
                    if f in t.getnames():
                        with open(os.path.join(a.work, f), "wb") as g:
                            g.write(t.extractfile(f).read())
        build(tie, fine, "plain", out, ["--notice", notice, "--skip-reference", "--engine", os.path.join(a.work, "asm-llm"), "--server", os.path.join(a.work, "server")])
        y = Archive(os.path.join(out, "plain-server.oci.tar"))
        fx, fy = x.files("linux/amd64"), y.files("linux/amd64")
        ok(list(y.images) == ["linux/amd64"] and [f for f in fx if fx[f] != fy.get(f)] == ["/licenses/BUILD.JSON"] and set(fx) == set(fy), "own programs: the same files but for BUILD.JSON")
    print("\n%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
