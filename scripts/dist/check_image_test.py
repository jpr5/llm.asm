#!/usr/bin/env python3
"""check_image_test.py -- check_image.py on made-up images: it passes one of each kind as they should be, and finds each
thing put into them that nobody asked for. No registry, no image. Run by scripts/dist/test.sh (make test-dist)."""
import io
import os
import struct
import sys
import tarfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_image as c  # noqa: E402


def elf(*headers):
    """The start of an ELF program with program headers of these types"""
    h = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 64, 0, 0, 64, 56, len(headers), 0, 0, 0)
    return h + b"".join(struct.pack("<I", t) + bytes(52) for t in headers)


def go(tags="", mods=()):
    return elf(1, 1) + b"path\tllm-asm/server\nmod\tllm-asm/server\t(devel)\t\n" + b"".join(b"dep\t%s\tv1.0.0\th1:x=\n" % m.encode() for m in mods) + \
        b"build\t-compiler=gc\n" + (b"build\t-tags=%s\n" % tags.encode() if tags else b"") + b"build\tGOOS=linux\n" + b"\xf92C1"


def good(row, kind="server", arch="amd64"):
    fetch, kev = c.row_of(row)["kind"] == "fetch", c.row_of(row)["kind"] == "kev"
    names = ["licenses/" + t for t in ("NOTICE.TXT", "MIT-LLMASM.TXT", "APACHE-2.0.TXT", "BUILD.JSON")]
    dirs, env = ["licenses"], ["PATH=/bin"]
    programs = {"asm-llm": elf(1)}
    if kind == "server":
        names.append("licenses/GO-LICENSE.TXT")
        programs["server"] = go(",".join(c.server_tags(arch, fetch)), c.MODULES[arch])
        env += ["TIE_LISTEN=:8080", "TIE_ENGINE_PATH=/asm-llm", "TIE_MODEL_PATH=/m", "TIE_MODEL_NAME=x"]
    if "nemotron" in row:
        names.append("licenses/WEIGHTS-LICENSE.TXT")
    if fetch:
        names += ["etc/ssl/certs/ca-certificates.crt", "licenses/MPL-2.0.TXT", "licenses/CA-CERTIFICATES.TXT"]
        dirs += ["etc", "etc/ssl", "etc/ssl/certs", "models"]
        env += ["TIE_MODEL_URL=https://x", "TIE_MODEL_SHA256=0", "TIE_MODEL_SIZE=1", "TIE_PLE_PATH=", "TIE_PLE_URL=", "TIE_PLE_SHA256=", "TIE_PLE_SIZE=", "TIE_MTP_PATH=", "TIE_MTP_URL=", "TIE_MTP_SHA256=", "TIE_MTP_SIZE=", "TIE_CTX_LEN=8192"]
    else:
        names += ["model/model.asmbin"] + (["model/model.asmbin.crc"] if kind == "server" else []) + (["model/model.asmbin.kev"] if kev else [])
        dirs.append("model")
        env += ["TIE_KEV_HEAD=" + ("/model/model.asmbin.kev" if kev else "")] if kind == "server" else []
    files = {n: {"mode": 0o644, "type": "file"} for n in names}
    files.update({n: {"mode": 0o755, "type": "file", "bytes": b} for n, b in programs.items()})
    config = {"User": "65532:65532", "Env": env, "Entrypoint": ["/server"], "ExposedPorts": {"8080/tcp": {}}}
    if kind == "eval":
        config.update(Entrypoint=["/asm-llm", "-m", "/model/model.asmbin"], Cmd=["--chat"], ExposedPorts=None)
    return {"config": config, "files": files, "dirs": {d: 0o755 for d in dirs}}


BAKED, FETCH, KEV = "qwen3-0.6b-q8_0", "gpt-oss-20b-mxfp4", "kev-4b-q8_0"


class Check(unittest.TestCase):
    def test_tie_build_takes_what_runs(self):
        runs = {"asm-llm": b"engine", "server": b"server"}
        same = {n: c.hashlib.sha256(b).hexdigest() for n, b in runs.items()}
        self.assertEqual(c.taken_faults(runs, same), [])
        for took, said in ((dict(same, server="00"), "/server: tie build would take another one"), ({"server": same["server"]}, "/asm-llm: is in no layer of its own"),
                           (dict(same, **{"tie-gpu": "00"}), "/tie-gpu: tie build would take one that this image doesn't show")):
            self.assertEqual([said in f for f in c.taken_faults(runs, took)], [True], took)

    def test_good(self):
        for row in (BAKED, FETCH, KEV, "nemotron-3-nano-4b-q4_k_m"):
            for arch in ("amd64", "arm64"):
                self.assertEqual(c.problems(good(row, arch=arch), row, "server", arch), [])
        self.assertEqual(c.problems(good(BAKED, "eval"), BAKED, "eval", "amd64"), [])

    def test_faults(self):
        def add(name, mode=0o644, **more):
            return lambda i: i["files"].update({name: dict({"mode": mode, "type": "file"}, **more)})

        def server(b):
            return lambda i: i["files"]["server"].update(bytes=b)
        for row, said, change in (
                (BAKED, "nobody asked for: bin/sh", add("bin/sh", 0o755)),
                (BAKED, "/bin/sh can be run", add("bin/sh", 0o755)),
                (BAKED, "nobody asked for: lib/libc.so.6", add("lib/libc.so.6")),
                (BAKED, "nobody asked for: tie-gpu", add("tie-gpu", 0o755, bytes=elf(1))),
                (BAKED, "nobody asked for: etc/ssl/certs/ca-certificates.crt", add("etc/ssl/certs/ca-certificates.crt")),
                (BAKED, "nobody asked for: model/model.asmbin.kev", add("model/model.asmbin.kev")),
                (BAKED, "missing: licenses/NOTICE.TXT", lambda i: i["files"].pop("licenses/NOTICE.TXT")),
                (BAKED, "/server has the mode 4755", lambda i: i["files"]["server"].update(mode=0o4755)),
                (BAKED, "/model/model.asmbin has the mode 666", lambda i: i["files"]["model/model.asmbin"].update(mode=0o666)),
                (BAKED, "/asm-llm is no plain file", lambda i: i["files"]["asm-llm"].update(type="other")),
                (BAKED, "/asm-llm is no static program", lambda i: i["files"]["asm-llm"].update(bytes=elf(1, 3))),
                (BAKED, "/asm-llm is no static program", lambda i: i["files"]["asm-llm"].update(bytes=elf(1, 2))),
                (BAKED, "folders that nobody asked for: tmp", lambda i: i["dirs"].update(tmp=0o1777)),
                (BAKED, "built with the tags (none), not attest,nofetch", server(go())),
                (BAKED, "built with the tags nofetch, not attest,nofetch", server(go("nofetch"))),
                (BAKED, "modules that nobody asked for: example.com/x", server(go("nofetch,attest", ["example.com/x"]))),
                (BAKED, "is no Go program", server(elf(1))),
                (BAKED, "settings that nobody asked for: TIE_NO_API_KEY", lambda i: i["config"]["Env"].append("TIE_NO_API_KEY=1")),
                (BAKED, "TIE_KEV_HEAD is", lambda i: i["config"]["Env"].append("TIE_KEV_HEAD=/x")),
                (BAKED, "runs as user None", lambda i: i["config"].pop("User")),
                (BAKED, "starts ['/bin/sh']", lambda i: i["config"].update(Entrypoint=["/bin/sh"])),
                (BAKED, "starts ['/server'] ['-no-api-key']", lambda i: i["config"].update(Cmd=["-no-api-key"])),
                (BAKED, "ports: ", lambda i: i["config"]["ExposedPorts"].update({"6060/tcp": {}})),
                (FETCH, "built with the tags attest,nofetch, not attest", server(go("nofetch,attest"))),
                (FETCH, "/models is not an empty folder", add("models/x")),
                (KEV, "missing: model/model.asmbin.kev", lambda i: i["files"].pop("model/model.asmbin.kev"))):
            image = good(row)
            change(image)
            said_all = c.problems(image, row, "server", "amd64")
            self.assertTrue([x for x in said_all if said in x], "%s: %s" % (said, said_all))
        image = good(BAKED, arch="arm64")
        image["files"]["server"]["bytes"] = go("nofetch,attest", c.MODULES["amd64"])
        said = " ".join(c.problems(image, BAKED, "server", "arm64"))
        self.assertIn("not attest,nocvm,nofetch", said)
        self.assertIn("github.com/google/go-sev-guest", said)

    def test_read(self):
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w") as t:
            for name, kind, data in (("model", tarfile.DIRTYPE, b""), ("server", tarfile.REGTYPE, b"abc"), ("model/x", tarfile.REGTYPE, b"d"), ("sh", tarfile.SYMTYPE, b"")):
                m = tarfile.TarInfo(name)
                m.type, m.size, m.mode = kind, len(data), 0o755
                t.addfile(m, io.BytesIO(data))
        b.seek(0)
        files, dirs = c.read_files(b)
        self.assertEqual((dirs, files["server"]["bytes"], files["model/x"], files["sh"]["type"]), ({"model": 0o755}, b"abc", {"mode": 0o755, "type": "file"}, "other"))


if __name__ == "__main__":
    unittest.main(verbosity=0)
