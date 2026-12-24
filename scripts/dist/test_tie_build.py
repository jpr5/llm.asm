#!/usr/bin/env python3
"""test_tie_build.py -- scripts/tie build and the compiled tie build make the same images.

  scripts/dist/test_tie_build.py --tie build/tie --dir build/gguf [--work DIR]

scripts/tie compiles the engine and the server with Docker (buildx, a clean checkout). The
images it makes are then the published ones: this script serves them as a registry on
127.0.0.1, scripts/dist/parts.py lists their engine and server as a release does, and the
compiled tie builds the same models from those. Compared for each image and platform:
  - every file: its bytes, mode and owner;
  - the settings and the labels;
  - BUILD.JSON byte for byte, but for the command that it records;
  - what the two programs print of the check, the reference answer and the result.
Then the image of the compiled tie serves, and scripts/tie verify passes on it.
The same for a GPU container on NVIDIA's driver, but nothing here can run it.
And of the disk images without an operating system (--raw): every file on the disk (needs
mtools), and with QEMU and its firmware here the compiled tie's boots and answers a chat.
Not compared, because the script's own images differ in them from one build to the next: the
times, the build records (SBOM and provenance, which only the script's have), the packing.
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
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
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
               "-netdev", "user,id=n0,hostfwd=tcp:127.0.0.1:%d-:8080" % port, "-device", "virtio-net-pci,netdev=n0"]
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
        try:
            ask = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, headers={"Content-Type": "application/json"},
                                         data=b'{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}')
            for _ in range(150):
                time.sleep(2)
                try:
                    with urllib.request.urlopen(ask, timeout=120) as r:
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


def build(cmd, model, name, out, options):
    args = [model, "--name", name, "--base", "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
            "--license", os.path.join(REPO, "licenses", "Apache-2.0.txt"), "--out", out] + options
    print("+ %s build %s" % (" ".join(cmd), " ".join(args)), flush=True)
    r = subprocess.run(cmd + ["build"] + args, stdout=subprocess.PIPE, text=True, cwd=REPO)
    if r.returncode:
        sys.exit("%s\nexit %d" % (r.stdout[-4000:], r.returncode))
    mine = r"# (checking|note|writing \S+ with|reference|on an? )|built |  (server|eval) image|  reference|  manifest"
    return [l.replace(out, "OUT") for l in r.stdout.splitlines() if re.match(mine, l)]


def script_module():
    sys.dont_write_bytecode = True
    import importlib.machinery
    import importlib.util
    spec = importlib.util.spec_from_loader("tie", importlib.machinery.SourceFileLoader("tie", os.path.join(REPO, "scripts", "tie")))
    tie = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tie)
    return tie


def equivalent(src, dst):
    """The model with a template that is another text and renders the same."""
    g = script_module().GGUFHeader(src)
    t = g.kv["tokenizer.chat_template"]
    new = t.replace(b"{%- for message in messages %}", b"{#- the same -#}\n{%- for message in messages %}", 1)
    assert new != t
    g.write_with(dst, "tokenizer.chat_template", new)


def gpu_model(src, dst):
    """A file whose header the GPU's checks take (heads of 128 values, rows of 256); nothing loads it."""
    tie = script_module()
    g = tie.GGUFHeader(src)
    with open(src, "rb") as f:
        b = bytearray(f.read())
    for k, v in (("qwen3.embedding_length", 256), ("qwen3.attention.key_length", 128)):
        at = g.kv_span[k][1] - 4
        assert g.kv_type[k] == 4 and b[at:at + 4] == g.kv[k].to_bytes(4, "little")
        b[at:at + 4] = v.to_bytes(4, "little")
    with open(dst, "wb") as f:
        f.write(b)


def compare(what, x, y, p):
    """One platform's image in two archives."""
    fx, fy = x.files(p), y.files(p)
    bx, by = x.read(p, "licenses/BUILD.JSON"), y.read(p, "licenses/BUILD.JSON")
    differ = [f for f in sorted(set(fx) | set(fy)) if fx.get(f) != fy.get(f) and f != "/licenses/BUILD.JSON"]
    ok(not differ, "%s: the same %d files%s" % (what, len(fy), "".join("\n     %s: %s, %s" % (f, fx.get(f), fy.get(f)) for f in differ)))
    m = json.loads(by)
    m["build"]["command"] = json.loads(bx)["build"]["command"]
    ok((json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode() == bx, "%s: the same BUILD.JSON but for the command" % what)
    (cx, lx), (cy, ly) = x.config(p), y.config(p)
    for l, b in ((lx, bx), (ly, by)):
        ok(l.pop("io.github.jpr5.tie.build.manifest.sha256") == sha(b), "%s: the label with BUILD.JSON's sha256" % what)
    ok(cx == cy, "%s: the same settings%s" % (what, "" if cx == cy else "\n     %s\n     %s" % (cx, cy)))
    ok(lx == ly, "%s: the same labels%s" % (what, "" if lx == ly else "\n     %s\n     %s" % (lx, ly)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tie", required=True)
    ap.add_argument("--dir", required=True, help="the generated models (make build/gguf/gguf.json)")
    ap.add_argument("--work", default=os.path.join(REPO, "build", "tie-build-test"))
    a = ap.parse_args()
    os.environ.setdefault("VERSION", "9.8.7")
    os.environ["TIE_CACHE"] = os.path.join(a.work, "cache")
    os.makedirs(a.work, exist_ok=True)
    tie, script = os.path.abspath(a.tie), [sys.executable, os.path.join(REPO, "scripts", "tie")]
    notice, fine = os.path.join(a.work, "NOTICE"), os.path.join(a.work, "fine-tune.gguf")
    with open(notice, "w") as f:
        f.write("A notice of the owner's.\n")
    equivalent(os.path.join(a.dir, "synth-g1.gguf"), fine)
    models = (("plain", fine, ["--eval", "--notice", notice, "--llama-cpp", "b12855", "--raw", "arm64,amd64"], ("server", "eval")),
              ("proof", os.path.join(a.dir, "synth-q1.gguf"), ["--attest"], ("server",)))
    printed, theirs, ours = {}, {}, {}
    for name, model, options, forms in models:
        out = os.path.join(a.work, "script-" + name)
        printed[name] = build(script, model, name, out, options)
        for form in forms:
            theirs[name, form] = Archive(os.path.join(out, "%s-%s.oci.tar" % (name, form)))
    gpu, gpu_options = os.path.join(a.work, "gpu.gguf"), ["--gpu", "nvidia-linux", "--form", "container", "--platforms", "", "--skip-reference"]
    gpu_model(os.path.join(a.dir, "synth-g1.gguf"), gpu)
    printed["gpu"] = build(script, gpu, "gpu", os.path.join(a.work, "script-gpu"), gpu_options)
    layout = os.path.join(a.work, "parts")
    shutil.rmtree(layout, ignore_errors=True)
    repo, tags = registry((theirs[name, "server"] for name, _, _, _ in models), layout)
    parts, bm = os.path.join(a.work, "parts.json"), os.path.join(REPO, "build")
    subprocess.run([sys.executable, os.path.join(HERE, "parts.py"), "--out", parts, "--layout", layout, "--boot", "arm64=%s/a64/bm/asmllm-dual/BOOTAA64.EFI" % bm,
                    "--boot", "amd64:qwen3=%s/x86/bm/asmllm/BOOTX64.EFI" % bm,
                    "--boot", "gpu-nvidia-linux=%s/gpu/vfio/nvidia-linux/tie-gpu" % bm] + ["%s:%s" % (repo, t) for t in tags], check=True)

    for name, model, options, forms in models:
        out = os.path.join(a.work, "tie-" + name)
        said = build([tie], model, name, out, options + ["--parts", parts])
        ok(said == printed[name], "%s: both programs print the same" % name)
        if said != printed[name]:
            print("scripts/tie:\n  %s\nthe compiled tie:\n  %s" % ("\n  ".join(printed[name]), "\n  ".join(said)))
        for form in forms:
            x, y = theirs[name, form], ours.setdefault((name, form), Archive(os.path.join(out, "%s-%s.oci.tar" % (name, form))))
            ok(x.ref == y.ref and list(x.images) == list(y.images), "%s, %s: the tag and the platforms, %s %s" % (name, form, y.ref, list(y.images)))
            for p in x.images:
                compare("%s, %s, %s" % (name, form, p), x, y, p)

    # the GPU container: the image that the script leaves with Docker
    out = os.path.join(a.work, "tie-gpu")
    said = build([tie], gpu, "gpu", out, gpu_options + ["--parts", parts])
    y = Archive(os.path.join(out, "gpu-gpu-nvidia-linux.oci.tar"))
    ok(said == printed["gpu"], "gpu: both programs print the same")
    if said != printed["gpu"]:
        print("scripts/tie:\n  %s\nthe compiled tie:\n  %s" % ("\n  ".join(printed["gpu"]), "\n  ".join(said)))
    saved = os.path.join(a.work, "script-gpu.tar")
    subprocess.run(["docker", "save", "-o", saved, y.ref], check=True)
    subprocess.run(["docker", "rmi", y.ref], capture_output=True)
    compare("gpu, linux/amd64", Archive(saved), y, "linux/amd64")

    # the disks
    for arch in ("arm64", "amd64"):
        name = "tie-plain-v%s-%s.img" % (os.environ["VERSION"], arch)
        x, y = os.path.join(REPO, "build", "dist", "plain", "raw", name), os.path.join(a.work, "tie-plain", name)
        ok(os.path.getsize(x) == os.path.getsize(y), "raw, %s: a disk of the same size" % arch)
        about = []
        for f in (x, y):
            with open(f + ".json") as h:
                about.append(json.load(h))
            with open(f, "rb") as h, open(f + ".sha256") as g:
                sum = hashlib.file_digest(h, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha(h.read())
                ok(about[-1].pop("sha256") == sum and g.read() == "%s  %s\n" % (sum, name), "raw, %s: its sha256" % arch)
        manifests = [m.pop("build_manifest_sha256") for m in about]
        ok(about[0] == about[1] and list(about[0]) == list(about[1]), "raw, %s: the same .json %s" % (arch, "" if about[0] == about[1] else about))
        if shutil.which("mcopy"):
            fx, fy = disk_files(x), disk_files(y)
            bx, by = fx.pop("LICENSES/BUILD.JSON"), fy.pop("LICENSES/BUILD.JSON")
            ok(manifests == [sha(bx), sha(by)], "raw, %s: the .json names BUILD.JSON" % arch)
            differ = [f for f in sorted(set(fx) | set(fy)) if fx.get(f) != fy.get(f)]
            ok(not differ and "MODEL.BIN" in fy, "raw, %s: the same %d files on the disk %s" % (arch, len(fy), " ".join(differ)))
            if "LLM.CFG" in differ:
                print(fx["LLM.CFG"].decode(), fy["LLM.CFG"].decode())
            m = json.loads(by)
            m["build"]["command"] = json.loads(bx)["build"]["command"]
            ok((json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode() == bx, "raw, %s: the same BUILD.JSON but for the command" % arch)
        else:
            print("SKIP raw, %s: no mtools" % arch)
        for who, img in (("compiled tie", y), ("scripts/tie", x)):
            said = boots(img, arch)
            if said is None:
                print("SKIP raw, %s: no QEMU with firmware here" % arch)
                break
            first = said if who == "compiled tie" else first
            ok(isinstance(said, dict) and said == first, "raw, %s: the %s's disk boots and answers: %s" % (arch, who, said))

    # it serves, and gives the reference answer
    arch = {"aarch64": "arm64", "x86_64": "amd64"}[subprocess.run(["docker", "info", "--format", "{{.Architecture}}"], capture_output=True, text=True).stdout.strip()]
    for name, _, _, _ in models:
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
            r = subprocess.run(script + ["verify", "--url", "http://127.0.0.1:" + port, "--manifest", manifest])
            ok(r.returncode == 0, "%s: it serves, and gives the reference answer" % name)
            if r.returncode:
                subprocess.run(["docker", "logs", cid])
        finally:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        r = subprocess.run(script + ["verify", "--image", tag, "--platform", "linux/" + arch, "--manifest", manifest, "--rerun"])
        ok(r.returncode == 0, "%s: scripts/tie verify --image --rerun" % name)
        subprocess.run(["docker", "rmi", tag], capture_output=True)
    print("\n%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
