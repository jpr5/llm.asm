#!/usr/bin/env python3
"""check_image.py REF --row ROW --kind server|eval [--platform linux/ARCH ...]

A finished CPU image (scripts/dist/build-push.sh), read back from its registry with crane, before a release
mirrors and signs it (release.yml). For each platform it checks

  the files     the engine, the server, the model with its check file, the licences, and in an image that
                downloads its model the CA list and an empty /models: every one that is there is named
                here, and nothing else is in it. No link, no device, nothing that runs as another user
  the programs  static, so there is no loader and no library to look for. The server is the one that was
                built for such an image: its build tags, and no module but those of attestation
  tie build     takes the layers whose programs are those that run here (parts.py): none that another layer covers
  the start     user 65532, /server or the engine alone, and no setting that isn't named here

and prints every fault it finds. Whoever adds a file or a setting to an image adds it here too.
scripts/gpu/check_container.py does the same for the GPU containers, with server_faults() from here.
Its own test, without an image: scripts/dist/check_image_test.py (make test-dist)."""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROGRAMS = ("server", "asm-llm", "tie-gpu")
MODULES = {     # what attestation takes
    "amd64": {"github.com/fxamacker/cbor/v2", "github.com/google/go-configfs-tsm", "github.com/google/go-sev-guest", "github.com/google/go-tpm",
              "github.com/google/logger", "github.com/google/uuid", "github.com/x448/float16", "go.uber.org/multierr", "golang.org/x/crypto",
              "golang.org/x/sys", "google.golang.org/protobuf"},
    "arm64": {"github.com/fxamacker/cbor/v2", "github.com/google/go-tpm", "github.com/x448/float16", "golang.org/x/sys"},
}


def server_tags(arch, fetch, gpu=False):
    """What the Dockerfile and scripts/gpu/container.sh build the server with"""
    return (({"gpu"} if gpu else set()) | (set() if fetch else {"nofetch"}) | {"attest"} |
            ({"nocvm"} if arch == "arm64" else set()))


def go_build(b):
    """(build tags, modules) that a Go program says it was built with (go version -m)"""
    m = re.search(rb"path\t([^\n]+)\n((?:(?:mod|dep|=>|build)\t[^\n]*\n)+)", b)
    if not m:
        return None, set()
    tags, mods = set(), set()
    for l in m.group(2).decode("utf-8", "replace").split("\n"):
        w = l.split("\t")
        if w[0] == "dep":
            mods.add(w[1])
        elif w[0] == "build" and w[1].startswith("-tags="):
            tags = set(filter(None, w[1][len("-tags="):].split(",")))
    return tags, mods


def static(b):
    """Is it an ELF program that asks for no loader?"""
    if b[:5] != b"\x7fELF\x02" or len(b) < 64:
        return False
    at, size, n = struct.unpack_from("<Q", b, 32)[0], *struct.unpack_from("<HH", b, 54)
    return all(at + i * size + 4 <= len(b) and struct.unpack_from("<I", b, at + i * size)[0] not in (2, 3) for i in range(n))      # PT_DYNAMIC, PT_INTERP


def server_faults(b, arch, fetch, gpu=False):
    bad, (tags, mods) = [], go_build(b)
    want = server_tags(arch, fetch, gpu)
    if tags is None:
        return ["/server is no Go program"]
    if tags != want:
        bad.append("/server was built with the tags %s, not %s" % (",".join(sorted(tags)) or "(none)", ",".join(sorted(want)) or "(none)"))
    more = mods - MODULES[arch]
    if more:
        bad.append("/server has modules that nobody asked for: " + " ".join(sorted(more)))
    return bad


def taken(ref, platform):
    """{program: sha256} of what parts.py would take out of this image for tie build, or for the list of parts"""
    reg, images = parts.images(ref)
    return {n: x["sha256"] for p, d in images if p == platform for n, x in parts.programs(reg, d["layers"])[0].items()}


def taken_faults(files, took):
    """files: {name: bytes} of the programs that run in the image, all of its layers applied; took: taken()"""
    runs = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
    return ["/%s: tie build would take another one than runs in this image, from a layer that a later one covers" % n if n in runs and n in took else
            "/%s: %s" % (n, "is in no layer of its own, so tie build can't take it" if n in runs else "tie build would take one that this image doesn't show")
            for n in sorted(set(runs) | set(took)) if runs.get(n) != took.get(n)]


def row_of(name):
    with open(os.path.join(ROOT, "scripts", "dist", "models.tsv")) as f:
        head = f.readline().rstrip("\n").split("\t")
        return next(r for r in (dict(zip(head, l.rstrip("\n").split("\t"))) for l in f) if r["row"] == name)


def problems(image, row, kind, arch):
    """What is wrong with image: {"config": {...}, "files": {name: {"mode", "type", "bytes" (of a program)}}, "dirs": {name: mode}}"""
    bad, r = [], row_of(row)
    files, config, fetch, kev = image["files"], image["config"], r["kind"] == "fetch", r["kind"] == "kev"

    def want(ok, what):
        if not ok:
            bad.append(what)
    texts = {"NOTICE.TXT", "MIT-LLMASM.TXT", "APACHE-2.0.TXT", "BUILD.JSON"}
    if os.path.exists(os.path.join(ROOT, "licenses", "weights-%s.txt" % r["model"])) or r["model"].startswith("nemotron-3-nano-"):
        texts.add("WEIGHTS-LICENSE.TXT")
    expect, settings = {"asm-llm"}, {"PATH"}
    if kind == "server":
        expect.add("server")
        texts.add("GO-LICENSE.TXT")
        settings |= {"TIE_LISTEN", "TIE_ENGINE_PATH", "TIE_MODEL_PATH", "TIE_MODEL_NAME"}
    if fetch:
        texts |= {"MPL-2.0.TXT", "CA-CERTIFICATES.TXT"}
        expect.add("etc/ssl/certs/ca-certificates.crt")
        settings |= {"TIE_MODEL_URL", "TIE_MODEL_SHA256", "TIE_MODEL_SIZE", "TIE_PLE_PATH", "TIE_PLE_URL", "TIE_PLE_SHA256", "TIE_PLE_SIZE", "TIE_MTP_PATH", "TIE_MTP_URL", "TIE_MTP_SHA256", "TIE_MTP_SIZE", "TIE_CTX_LEN"}
        want("models" in image["dirs"] and not [n for n in files if n.startswith("models/")], "/models is not an empty folder")
    else:
        expect.add("model/model.asmbin")
        if kind == "server":
            expect.add("model/model.asmbin.crc")
            settings.add("TIE_KEV_HEAD")
        if kev:
            expect.add("model/model.asmbin.kev")
    expect |= {"licenses/" + t for t in texts}
    want(not expect - set(files), "missing: " + " ".join(sorted(expect - set(files))))
    want(not set(files) - expect, "nobody asked for: " + " ".join(sorted(set(files) - expect)))
    folders = {d for f in expect for d in [f[:i] for i, c in enumerate(f) if c == "/"]} | ({"models"} if fetch else set())
    want(not set(image["dirs"]) - folders - {""}, "folders that nobody asked for: " + " ".join(sorted(set(image["dirs"]) - folders - {""})))
    for n, f in sorted(files.items()):
        want(f["type"] == "file", "/%s is no plain file" % n)
        want(not f["mode"] & 0o7022, "/%s has the mode %o" % (n, f["mode"]))
        want(n in PROGRAMS or not f["mode"] & 0o111, "/%s can be run" % n)
        want(n not in PROGRAMS or static(f.get("bytes", b"")), "/%s is no static program" % n)
    if kind == "server" and "server" in files:
        bad += server_faults(files["server"].get("bytes", b""), arch, fetch)
    env = dict(e.split("=", 1) for e in config.get("Env") or [])
    want(not set(env) - settings, "settings that nobody asked for: " + " ".join(sorted(set(env) - settings)))
    want(bool(env.get("TIE_KEV_HEAD")) == kev, "TIE_KEV_HEAD is %r" % env.get("TIE_KEV_HEAD"))
    want(config.get("User") == "65532:65532", "runs as user %r" % config.get("User"))
    start = {"server": (["/server"], None), "eval": (["/asm-llm", "-m", "/model/model.asmbin"], ["--chat"])}[kind]
    want((config.get("Entrypoint"), config.get("Cmd") or None) == start, "starts %r %r" % (config.get("Entrypoint"), config.get("Cmd")))
    want(list(config.get("ExposedPorts") or {}) == (["8080/tcp"] if kind == "server" else []), "ports: %r" % config.get("ExposedPorts"))
    return bad


def read_files(stream):
    """({name: file}, {name: mode}) of an image's file system, as crane export gives it"""
    files, dirs = {}, {}
    with tarfile.open(fileobj=stream, mode="r|") as t:
        for m in t:
            name = m.name.removeprefix("./").strip("/")
            if m.isdir():
                dirs[name] = m.mode
                continue
            f = files[name] = {"mode": m.mode, "type": "file" if m.isfile() else "other"}
            if m.isfile() and name in PROGRAMS:
                f["bytes"] = t.extractfile(m).read()
    return files, dirs


def crane(*a):
    return subprocess.run(["crane"] + list(a), stdout=subprocess.PIPE, check=True).stdout


def main():
    ap = argparse.ArgumentParser(usage=__doc__.split("\n")[0])
    ap.add_argument("ref")
    ap.add_argument("--row", required=True)
    ap.add_argument("--kind", required=True, choices=("server", "eval"))
    ap.add_argument("--platform", action="append")
    a = ap.parse_args()
    have = ["%(os)s/%(architecture)s" % m["platform"] for m in json.loads(crane("manifest", a.ref)).get("manifests") or [] if m["platform"]["os"] == "linux"]
    want, failed = a.platform or row_of(a.row)["platforms"].split(","), 0
    if not a.platform and sorted(have) != sorted(want):
        failed += 1
        print("check_image.py: %s is for %s, not %s" % (a.ref, " ".join(have), " ".join(want)), file=sys.stderr)
    for p in want:
        image = {"config": json.loads(crane("config", "--platform", p, a.ref))["config"]}
        c = subprocess.Popen(["crane", "export", "--platform", p, a.ref, "-"], stdout=subprocess.PIPE)
        image["files"], image["dirs"] = read_files(c.stdout)
        c.stdout.read()
        if c.wait():
            sys.exit("check_image.py: crane export failed")
        bad = problems(image, a.row, a.kind, p.split("/")[1])
        if a.kind == "server":
            try:
                bad += taken_faults({n: f["bytes"] for n, f in image["files"].items() if "bytes" in f}, taken(a.ref, p))
            except (parts.Refused, OSError, ValueError, KeyError) as e:
                bad.append("tie build couldn't read it: %s" % e)
        failed += len(bad)
        for b in bad:
            print("check_image.py: %s: %s" % (p, b), file=sys.stderr)
        for n, f in sorted(image["files"].items()):
            if "bytes" in f:
                print("%s  %8d bytes  %s  /%s" % (p, len(f["bytes"]), hashlib.sha256(f["bytes"]).hexdigest(), n))
        if not bad:
            print("%s: %d files, all of them asked for" % (p, len(image["files"])))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
