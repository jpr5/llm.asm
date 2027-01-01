#!/usr/bin/env python3
"""test_check_container.py -- check_container.py on made-up images: it passes one of each family as they should be, and
finds each fault put into them. No registry, no image. Run by scripts/dist/test.sh (make test-dist)."""
import copy
import json
import os
import sys
import unittest
from unittest import mock

import check_container as c
from check_image_test import go  # noqa: E402  (check_container put scripts/dist on the path)

ROW, VERSION, REV = "qwen3-4b-q4_k_m", "0.9.0", "a" * 40
NOTICE = "tie: gpu-container image\nInference engine, exporter\nHTTP server (/server)\nModel weights: Qwen/Qwen3-4B\n"


def good(family):
    amd = family == "amd-v710"
    commit, fw = c.amd_pins()
    f = {"server": "1", "tie-gpu": "2", "model/model.gguf": c.model_pin(ROW), "model/model.gguf.crc": "3"}
    f.update({"licenses/" + n: c.sha256_of(os.path.join(c.ROOT, "licenses", s)) for n, s in c.TEXTS.items()})
    if amd:
        f.update({"firmware/" + n: s for n, s in fw.items()})
        f["licenses/AMD-FIRMWARE.TXT"] = fw["LICENSE.amdgpu"]
    files = {n: {"mode": 0o555, "sha256": s} for n, s in f.items()}
    files["server"]["bytes"] = go("gpu,attest,nofetch")
    files["licenses/NOTICE.TXT"] = {"mode": 0o644, "sha256": "4", "text": NOTICE + (c.amd_notice(commit) if amd else "")}
    files["licenses/BUILD.JSON"] = {"mode": 0o644, "sha256": "5", "text": json.dumps(
        {"engine": {"revision": REV}, "gpu": {"family": family, "program_sha256": "2"}})}
    labels = {c.OCI + "version": VERSION, c.OCI + "revision": REV, c.OCI + "ref.name": "%s-%s-v%s" % (c.KINDS[family], ROW, VERSION),
              c.OCI + "licenses": "MIT AND Apache-2.0 AND BSD-3-Clause" + (" AND LicenseRef-LICENSE.amdgpu" if amd else ""),
              c.NS + "gpu-family": family, c.NS + "program-sha256": "2", c.NS + "model.sha256": c.model_pin(ROW), c.NS + "model.bytes": "7",
              c.NS + "model.upstream": "Qwen/Qwen3-4B@" + "b" * 40, c.NS + "model.name": "qwen3-4b"}
    return {"platforms": ["linux/amd64"], "predicates": {"https://spdx.dev/Document": {"packages": [{"name": "stdlib"}]},
                                                         "https://slsa.dev/provenance/v1": {"buildDefinition": {}}},
            "config": {"Labels": labels, "User": "" if amd else "65532:65532", "Entrypoint": ["/server"]}, "files": files, "dirs": {"licenses": 0o755, "model": 0o755}}


FETCH = ("gpt-oss-20b-mxfp4", "qwen4-35b-a3b-ud-iq4_xs", "nemotron-3.5-lightning-30b-a3b-q4_0")


def fetching(row):
    """The image of a fetch row: no model, and where it comes from in its settings"""
    i = good("nvidia-linux")
    for n in ("model/model.gguf", "model/model.gguf.crc"):
        del i["files"][n]
    for n in ["etc/ssl/certs/ca-certificates.crt", "licenses/MPL-2.0.TXT", "licenses/CA-CERTIFICATES.TXT"] + (["licenses/WEIGHTS-LICENSE.TXT"] if "nemotron" in row else []):
        i["files"][n] = {"mode": 0o444, "sha256": "6", "text": ""}
    i["files"]["licenses/NOTICE.TXT"]["text"] = NOTICE + "Model file: not in this image\nCA certificates: x\n"
    i["files"]["server"]["bytes"] = go("gpu,attest")
    del i["dirs"]["model"]
    i["dirs"]["models"] = 0o755
    s = c.fetch_settings(row)
    i["config"].update(Env=["%s=%s" % kv for kv in s.items()], Volumes={"/models": {}})
    i["config"]["Labels"].update({c.OCI + "ref.name": "gpu-%s-v%s" % (row, VERSION), c.NS + "model.sha256": s["TIE_MODEL_SHA256"]})
    return i


class Check(unittest.TestCase):
    def test_fetch_rows(self):
        for row in FETCH:
            self.assertEqual(c.problems(fetching(row), row, "nvidia-linux", VERSION, REV), [])
        self.assertEqual(c.fetch_settings(FETCH[1])["TIE_PLE_PATH"], "/models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")

        with mock.patch.object(c, "model_pins", lambda row: [["o/r", "c", "m.gguf", "a", "1"], ["o/l", "c", "mtp-m.gguf", "b", "2", "mtp"]]):
            s = c.fetch_settings("x")
            self.assertEqual((s["TIE_MTP_PATH"], s["TIE_MTP_SHA256"]), ("/models/mtp-m.gguf", "b"))
        with mock.patch.object(c, "model_pins", lambda row: [["o/r", "c", "m.gguf", "a", "1"], ["o/l", "c", "mtp-m.gguf", "b", "2", "mtp-cpu"]]):
            self.assertNotIn("TIE_MTP_PATH", c.fetch_settings("x"))

        def env(k, v):
            def change(i):
                i["config"]["Env"] = [e for e in i["config"]["Env"] if not e.startswith(k + "=")] + (["%s=%s" % (k, v)] if v else [])
            return change
        for row, said, change in (
                (FETCH[0], "TIE_MODEL_SHA256", env("TIE_MODEL_SHA256", "0" * 64)),
                (FETCH[0], "TIE_MODEL_URL", env("TIE_MODEL_URL", "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf")),
                (FETCH[0], "TIE_MODEL_SIZE", env("TIE_MODEL_SIZE", None)),
                (FETCH[0], "TIE_PLE_URL", env("TIE_PLE_URL", "https://x/y")),
                (FETCH[1], "TIE_PLE_SHA256", env("TIE_PLE_SHA256", None)),
                (FETCH[0], "settings that no image has: TIE_NO_API_KEY", env("TIE_NO_API_KEY", "1")),
                (FETCH[0], "settings that no image has: SSL_CERT_FILE", env("SSL_CERT_FILE", "/models/ca.pem")),
                (FETCH[0], "not /server alone", lambda i: i["config"].update(Entrypoint=["/tie-gpu"])),
                (FETCH[0], "built with the tags (none), not attest,gpu", lambda i: i["files"]["server"].update(bytes=go())),
                (FETCH[0], "modules that nobody asked for: example.com/x", lambda i: i["files"]["server"].update(bytes=go("gpu,attest", ["example.com/x"]))),
                (FETCH[0], "not /server alone", lambda i: i["config"].update(Cmd=["-no-api-key"])),
                (FETCH[0], "is no volume", lambda i: i["config"].pop("Volumes")),
                (FETCH[0], "no folder /models", lambda i: i["dirs"].pop("models")),
                (FETCH[0], "missing: etc/ssl/certs/ca-certificates.crt", lambda i: i["files"].pop("etc/ssl/certs/ca-certificates.crt")),
                (FETCH[0], "not expected: model/model.gguf", lambda i: i["files"].update({"model/model.gguf": {"mode": 0o555, "sha256": "0"}})),
                (FETCH[2], "missing: licenses/WEIGHTS-LICENSE.TXT", lambda i: i["files"].pop("licenses/WEIGHTS-LICENSE.TXT")),
                (FETCH[0], "Model file: not in this image", lambda i: i["files"]["licenses/NOTICE.TXT"].update(text=NOTICE)),
                (FETCH[0], "label model.sha256", lambda i: i["config"]["Labels"].update({c.NS + "model.sha256": "0"}))):
            image = fetching(row)
            change(image)
            bad = c.problems(image, row, "nvidia-linux", VERSION, REV)
            self.assertTrue(any(said in b for b in bad), "%s: %r not in %s" % (row, said, bad))

    def finds(self, family, said, change):
        image = copy.deepcopy(good(family))
        change(image)
        bad = c.problems(image, ROW, family, VERSION, REV)
        self.assertTrue(any(said in b for b in bad), "%s: %r not in %s" % (family, said, bad))

    def test_good(self):
        for family in c.KINDS:
            self.assertEqual(c.problems(good(family), ROW, family, VERSION, REV), [])

    def test_amds_licence_and_notice(self):
        def no_notice(i):
            i["files"]["licenses/NOTICE.TXT"]["text"] = NOTICE

        def other_commit(i):
            i["files"]["licenses/NOTICE.TXT"]["text"] = NOTICE + c.amd_notice("b" * 40)
        self.finds("amd-v710", "no notice for AMD's firmware", no_notice)
        self.finds("amd-v710", "no notice for AMD's firmware", other_commit)
        for n in ("licenses/AMD-FIRMWARE.TXT", "firmware/LICENSE.amdgpu", "firmware/gc_11_0_3_mec.bin"):
            self.finds("amd-v710", "missing: " + n, lambda i: i["files"].pop(n))
            self.finds("amd-v710", n + " is not", lambda i: i["files"][n].update(sha256="0"))
        self.finds("amd-v710", "not expected: firmware/other.bin", lambda i: i["files"].update({"firmware/other.bin": {"mode": 0o555, "sha256": "0"}}))
        self.finds("amd-v710", "licenses", lambda i: i["config"]["Labels"].update({c.OCI + "licenses": "MIT"}))
        self.finds("nvidia-linux", "not expected: firmware/", lambda i: i["files"].update({"firmware/gc_11_0_3_mec.bin": {"mode": 0o555, "sha256": "0"}}))

    def test_no_hopper(self):
        for mark in (b"sm90\0", b" MiB free for the model, Hopper: kernels sm90, which"):
            self.finds("nvidia-linux", "built with HOPPER=1", lambda i: i["files"]["tie-gpu"].update(bytes=b"x" + mark + b"y"))
        self.assertEqual(c.engine_faults(b"sm86\0sm120\0 sm90 "), [])

    def test_every_family(self):
        for family in c.KINDS:
            for said, change in (
                    ("SBOM", lambda i: i["predicates"].pop("https://spdx.dev/Document")),
                    ("SBOM", lambda i: i["predicates"]["https://spdx.dev/Document"].update(packages=[])),
                    ("provenance", lambda i: i["predicates"].pop("https://slsa.dev/provenance/v1")),
                    ("platforms", lambda i: i["platforms"].append("linux/arm64")),
                    ("missing: licenses/GO-LICENSE.TXT", lambda i: i["files"].pop("licenses/GO-LICENSE.TXT")),
                    ("licenses/MIT-LLMASM.TXT is not", lambda i: i["files"]["licenses/MIT-LLMASM.TXT"].update(sha256="0")),
                    ("not filled in", lambda i: i["files"]["licenses/NOTICE.TXT"].update(text=NOTICE + "@COPYRIGHT_NOTICE@")),
                    ("model/model.gguf is not", lambda i: i["files"]["model/model.gguf"].update(sha256="0")),
                    ("tie-gpu is not", lambda i: i["files"]["tie-gpu"].update(sha256="0")),
                    ("cannot be read", lambda i: i["files"]["tie-gpu"].update(mode=0o500)),
                    ("cannot be read", lambda i: i["dirs"].update(model=0o444)),
                    ("may write to it, or it runs as its owner: tie-gpu", lambda i: i["files"]["tie-gpu"].update(mode=0o775)),
                    ("runs as its owner: server", lambda i: i["files"]["server"].update(mode=0o4755)),
                    ("may write to it, or it runs as its owner: licenses", lambda i: i["dirs"].update(licenses=0o777)),
                    ("BUILD.JSON", lambda i: i["files"]["licenses/BUILD.JSON"].update(text="{}")),
                    ("version", lambda i: i["config"]["Labels"].update({c.OCI + "version": "0.8.0"})),
                    ("revision", lambda i: i["config"]["Labels"].update({c.OCI + "revision": "c" * 40})),
                    ("runs as user", lambda i: i["config"].update(User="1000"))):
                self.finds(family, said, change)

    def test_model_json(self):
        m = c.model_json(good("amd-v710")["config"], ROW, "amd-v710")
        self.assertEqual((m["kind"], m["upstream"], m["upstream_revision"], m["bytes"]), ("gpu-amd-v710", "Qwen/Qwen3-4B", "b" * 40, 7))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
