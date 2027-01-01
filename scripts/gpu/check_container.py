#!/usr/bin/env python3
"""check_container.py REF --row ROW --family nvidia-linux|amd-v710 --version V [--revision COMMIT] [--model-json FILE]

A finished GPU container (scripts/gpu/container.sh), read back from its registry with crane: the test between the
build and the release's tag (gpu-container.yml). REF names it by digest. It checks

  the index    one linux/amd64 image, and buildx's SBOM (SPDX) and provenance (SLSA) of that image
  the files    the server, the engine, the model and its check file, the licences, and for amd-v710 AMD's firmware:
               no other. All of them can be read, and every directory entered, without a capability, and nobody but their
               owner may write to them
  the model    is the file scripts/dist/pins/ROW.tsv pins, and the engine the one its label names. In an image that
               downloads its model (a fetch row) there is none, and its settings are the pin file's: the address, the
               sha256 and the size, of a PLE table too, and a volume for them
  the engine   for NVIDIA has no kernels for Hopper (H100, H200): they are under test (HOPPER=1, scripts/gpu/bm.sh)
  the server   is the one built for a GPU container: its build tags and modules (scripts/dist/check_image.py)
  the notices  NOTICE.TXT, filled in, and the licence texts it names as they are in licenses/
  amd-v710     the five firmware files and LICENSE.amdgpu byte for byte as pinned in gpu/firmware.pins, that licence in
               /licenses too, and the notice for it in NOTICE.TXT. The other family has none of it
  the labels   version, commit, licences, model

and prints every fault it finds. --model-json writes what scripts/dist/sign.sh attests, from the labels.
--program FILE: that one thing of the engine alone, of a tie-gpu that scripts/gpu/vfio.sh has built.
Its own test, without an image: scripts/gpu/test_check_container.py (make test-dist)."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "dist"))
import parts  # noqa: E402
from check_image import server_faults, taken, taken_faults  # noqa: E402
NS = "io.github.jpr5.tie."
OCI = "org.opencontainers.image."
KINDS = {"nvidia-linux": "gpu", "amd-v710": "gpu-amd-v710"}         # of the tag KIND-ROW-vVERSION
TEXTS = {"MIT-LLMASM.TXT": "MIT-llm.asm.txt", "APACHE-2.0.TXT": "Apache-2.0.txt", "GO-LICENSE.TXT": "BSD-3-Clause-Go.txt"}


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def amd_pins():
    """(commit, {file name: sha256}) of AMD's firmware and its licence"""
    commit, files = "", {}
    with open(os.path.join(ROOT, "gpu", "firmware.pins")) as f:
        for w in map(str.split, f):
            if w[:1] == ["amd-commit"]:
                commit = w[1]
            elif w[:1] == ["amd-file"]:
                files[os.path.basename(w[1])] = w[3]
    return commit, files


def model_pins(row):
    """[[repository, commit, file, sha256, size, ...]]: the model, and further files, each with a word for what it is"""
    with open(os.path.join(ROOT, "scripts", "dist", "pins", row + ".tsv")) as f:
        return sorted((x.rstrip("\n").split("\t") for x in f if x.strip() and not x.startswith("#")), key=len)


def model_pin(row):
    return model_pins(row)[0][3]


def kind_of(row):
    with open(os.path.join(ROOT, "scripts", "dist", "models.tsv")) as f:
        return next(x.split("\t")[3] for x in f if x.startswith(row + "\t"))


def fetch_settings(row):
    """What an image that downloads its model has to say of it."""
    out = {}
    for repo, commit, name, sha, size, *what in model_pins(row):
        var = {"": "TIE_MODEL", "ple": "TIE_PLE", "mtp": "TIE_MTP", "mtp-cpu": ""}["".join(what)]
        if not var:                     # a guessing layer for the CPU engines' images alone
            continue
        out.update({var + "_URL": "https://huggingface.co/%s/resolve/%s/%s" % (repo, commit, name), var + "_SHA256": sha,
                    var + "_SIZE": size, var + "_PATH": "/models/" + name.rsplit("/", 1)[-1]})
    return out


def amd_notice(commit):
    with open(os.path.join(ROOT, "licenses", "notices", "amd-firmware.txt")) as f:
        return f.read().replace("@AMD_COMMIT@", commit)


def engine_faults(b):
    """What a tie-gpu must not have: the sm90 pack, by its name in it, or the driver code that starts it"""
    return ["tie-gpu has %s for Hopper GPUs, which is still under test: it was built with HOPPER=1" % what
            for mark, what in ((b"sm90\0", "kernels"), (b"Hopper: kernels sm90", "the start")) if mark in b]


def problems(image, row, family, version, revision=None):
    """What is wrong with image: {"platforms": [...], "predicates": {type: document}, "config": {...},
    "files": {name: {"mode", "sha256", "text" (of /licenses)}}, "dirs": {name: mode}}"""
    bad = []

    def want(ok, what):
        if not ok:
            bad.append(what)
    files, config = image["files"], image["config"]
    label = (config.get("Labels") or {}).get
    amd = family == "amd-v710"
    fetch = kind_of(row) == "fetch"

    want(image["platforms"] == ["linux/amd64"], "platforms: %s, not linux/amd64 alone" % image["platforms"])
    sbom = image["predicates"].get("https://spdx.dev/Document") or {}
    want(sbom.get("packages"), "no SBOM, or one that names nothing")
    want(any(k.startswith("https://slsa.dev/provenance/") and v for k, v in image["predicates"].items()), "no provenance")

    commit, fw = amd_pins()
    texts = set(TEXTS) | {"NOTICE.TXT", "BUILD.JSON"} | ({"AMD-FIRMWARE.TXT"} if amd else set())
    own = "nemotron" in row                 # weights under a licence of their own
    if fetch:
        texts |= {"MPL-2.0.TXT", "CA-CERTIFICATES.TXT"} | ({"WEIGHTS-LICENSE.TXT"} if own else set())
    expect = {"server", "tie-gpu"} | {"licenses/" + t for t in texts}
    expect |= {"etc/ssl/certs/ca-certificates.crt"} if fetch else {"model/model.gguf", "model/model.gguf.crc"}
    if amd:
        expect |= {"firmware/" + n for n in fw}
    want(not expect - set(files), "missing: " + " ".join(sorted(expect - set(files))))
    want(not set(files) - expect, "not expected: " + " ".join(sorted(set(files) - expect)))
    closed = [n for n, f in files.items() if ~f["mode"] & 0o444] + [n for n, m in image["dirs"].items() if ~m & 0o555]
    want(not closed, "cannot be read without a capability: " + " ".join(sorted(closed)))
    loose = [n for n, f in files.items() if f["mode"] & 0o7022] + [n for n, m in image["dirs"].items() if m & 0o7022]
    want(not loose, "others than the owner may write to it, or it runs as its owner: " + " ".join(sorted(loose)))

    def is_(name, sha, what):
        if name in files:
            want(files[name]["sha256"] == sha, "%s is not %s" % (name, what))
    env = dict(e.split("=", 1) for e in config.get("Env") or [])
    settings = fetch_settings(row) if fetch else {}
    for k in ("TIE_MODEL_URL", "TIE_MODEL_SHA256", "TIE_MODEL_SIZE", "TIE_PLE_URL", "TIE_PLE_SHA256", "TIE_PLE_SIZE", "TIE_MTP_URL", "TIE_MTP_SHA256", "TIE_MTP_SIZE") + (
            ("TIE_MODEL_PATH", "TIE_PLE_PATH", "TIE_MTP_PATH") if fetch else ()):
        want(env.get(k) == settings.get(k), "%s is %r, not %r (scripts/dist/pins/%s.tsv)" % (k, env.get(k), settings.get(k), row))
    if fetch:
        want("/models" in (config.get("Volumes") or {}), "/models is no volume: the model would be downloaded at every start")
        want("models" in image["dirs"], "no folder /models")
        want(label(NS + "model.sha256") == settings["TIE_MODEL_SHA256"], "label model.sha256 is not the pinned file's")
    is_("model/model.gguf", model_pin(row), "the file scripts/dist/pins/%s.tsv pins" % row)
    is_("model/model.gguf", label(NS + "model.sha256"), "what its label says")
    is_("tie-gpu", label(NS + "program-sha256"), "what its label says")
    if "tie-gpu" in files:
        bad.extend(engine_faults(files["tie-gpu"].get("bytes", b"")))
    for name, source in TEXTS.items():
        is_("licenses/" + name, sha256_of(os.path.join(ROOT, "licenses", source)), "licenses/" + source)
    if "server" in files:
        bad.extend(server_faults(files["server"].get("bytes", b""), "amd64", fetch, gpu=True))
    if amd:
        for name, sha in fw.items():
            is_("firmware/" + name, sha, "as pinned in gpu/firmware.pins")
        is_("licenses/AMD-FIRMWARE.TXT", fw["LICENSE.amdgpu"], "AMD's licence as pinned in gpu/firmware.pins")

    notice = files.get("licenses/NOTICE.TXT", {}).get("text", "")
    for name in ("Inference engine", "HTTP server (/server)", "Model weights:") + (("Model file: not in this image", "CA certificates:") if fetch else ()):
        want(name in notice, "NOTICE.TXT does not name: " + name)
    want("@" not in notice, "NOTICE.TXT has a field that is not filled in")
    want((amd_notice(commit) in notice) == amd, "NOTICE.TXT: " + ("no notice for AMD's firmware" if amd else "AMD's firmware, which is not in this image"))

    try:
        built = json.loads(files.get("licenses/BUILD.JSON", {}).get("text", ""))
        want(built["gpu"]["family"] == family and built["gpu"]["program_sha256"] == label(NS + "program-sha256")
             and built["engine"]["revision"] == label(OCI + "revision"), "BUILD.JSON is of another build")
    except (ValueError, KeyError, TypeError):
        bad.append("BUILD.JSON cannot be read")
    for k, v in ((OCI + "version", version), (OCI + "revision", revision or label(OCI + "revision") or "a commit"), (NS + "gpu-family", family),
                 (OCI + "ref.name", "%s-%s-v%s" % (KINDS[family], row, version))):
        want(label(k) == v, "label %s is %r, not %r" % (k, label(k), v))
    want(("LicenseRef-LICENSE.amdgpu" in (label(OCI + "licenses") or "").split(" AND ")) == amd, "label %slicenses: %r" % (OCI, label(OCI + "licenses")))
    want(config.get("Entrypoint") == ["/server"] and not config.get("Cmd"), "starts %r %r, not /server alone" % (config.get("Entrypoint"), config.get("Cmd")))
    known = {"PATH", "TIE_LISTEN", "TIE_ENGINE_PATH", "TIE_ENGINE_DEFAULT_MODE", "TIE_MODEL_PATH", "TIE_MODEL_NAME", "TIE_CTX_LEN", "TIE_SLOTS", "TIE_WORKERS", "TIE_PLE_PATH"} | set(settings)
    known |= {"TIE_FIRMWARE", "TIE_AMDVF_BAR0"} if amd else set()
    # (TIE_NO_API_KEY, TIE_VERIFY, a proxy or other certificates would be for whoever starts it to choose)
    want(not set(env) - known, "settings that no image has: " + " ".join(sorted(set(env) - known)))
    want((config.get("User") or "0") == ("0" if amd else "65532:65532"), "runs as user %r" % config.get("User"))
    return bad


def model_json(config, row, family):
    """scripts/dist/build-push.sh writes the same for the CPU images"""
    label = config["Labels"].get
    up, _, uprev = label(NS + "model.upstream", "").partition("@")
    ex, _, exrev = label(NS + "model.upstream.extra", "").partition("@")
    return {"row": row, "kind": KINDS[family], "model": label(NS + "model.name"), "quant": label(NS + "model.quant"),
            "format": label(NS + "model.format"), "bytes": int(label(NS + "model.bytes")), "sha256": label(NS + "model.sha256"),
            "upstream": up, "upstream_revision": uprev, "extra_upstream": ex, "extra_upstream_revision": exrev,
            "version": label(OCI + "version"), "revision": label(OCI + "revision"), "licenses": label(OCI + "licenses"),
            "gpu_family": family, "program_sha256": label(NS + "program-sha256"), "build_manifest_sha256": label(NS + "build.manifest.sha256")}


def crane(*a):
    return subprocess.run(["crane"] + list(a), stdout=subprocess.PIPE, check=True).stdout


def read(ref):
    repo = ref.split("@")[0]
    index = json.loads(crane("manifest", ref))
    image = {"platforms": [], "predicates": {}, "config": {}, "files": {}, "dirs": {}}
    own = None
    for m in index.get("manifests") or []:
        if (m.get("annotations") or {}).get("vnd.docker.reference.type") != "attestation-manifest":
            image["platforms"].append("%(os)s/%(architecture)s" % m["platform"])
            own = own or m["digest"]
    if not own:
        return image
    for m in index["manifests"]:
        if (m.get("annotations") or {}).get("vnd.docker.reference.digest") == own:
            for layer in json.loads(crane("manifest", repo + "@" + m["digest"]))["layers"]:
                kind = (layer.get("annotations") or {}).get("in-toto.io/predicate-type")
                if kind:
                    image["predicates"][kind] = json.loads(crane("blob", repo + "@" + layer["digest"]))["predicate"]
    image["config"] = json.loads(crane("config", repo + "@" + own))["config"]
    p = subprocess.Popen(["crane", "export", repo + "@" + own, "-"], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode="r|") as t:
        for m in t:
            name = m.name.strip("/")
            if m.isdir():
                image["dirs"][name] = m.mode
                continue
            f = image["files"][name] = {"mode": m.mode, "sha256": m.type.decode("latin-1") + ": not a plain file"}
            if m.isfile():
                h, src, text = hashlib.sha256(), t.extractfile(m), b""
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    if name.startswith("licenses/") or name in ("server", "tie-gpu"):
                        text += b
                f["sha256"] = h.hexdigest()
                f.update({"bytes": text} if name in ("server", "tie-gpu") else {"text": text.decode("utf-8", "replace")})
    if p.wait():
        sys.exit("check_container.py: crane export failed")
    return image


def main():
    if sys.argv[1:2] == ["--program"] and len(sys.argv) == 3:
        with open(sys.argv[2], "rb") as f:
            bad = engine_faults(f.read())
        sys.exit("\n".join("check_container.py: " + b for b in bad) if bad else 0)
    ap = argparse.ArgumentParser(usage=__doc__.split("\n")[0])
    ap.add_argument("ref")
    ap.add_argument("--row", required=True)
    ap.add_argument("--family", required=True, choices=sorted(KINDS))
    ap.add_argument("--version", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--model-json")
    a = ap.parse_args()
    if "@sha256:" not in a.ref:
        sys.exit("check_container.py: name the image by its digest")
    image = read(a.ref)
    bad = problems(image, a.row, a.family, a.version, a.revision)
    try:            # what runs here is what parts.py would take out of it for tie build
        bad += taken_faults({n: f["bytes"] for n, f in image["files"].items() if "bytes" in f}, taken(a.ref, "linux/amd64"))
    except (parts.Refused, OSError, ValueError, KeyError) as e:
        bad.append("tie build couldn't read it: %s" % e)
    for b in bad:
        print("check_container.py: " + b, file=sys.stderr)
    if bad:
        sys.exit(1)
    for n, f in sorted(image["files"].items()):
        print("%s  /%s" % (f["sha256"], n))
    print("%s: its files, licences, notices, labels, SBOM (%d packages) and provenance are as they should be"
          % (a.ref, len(image["predicates"]["https://spdx.dev/Document"]["packages"])))
    if a.model_json:
        with open(a.model_json, "w") as f:
            json.dump(model_json(image["config"], a.row, a.family), f)
            f.write("\n")


if __name__ == "__main__":
    main()
