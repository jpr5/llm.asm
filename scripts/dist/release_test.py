#!/usr/bin/env python3
"""release_test.py -- when does the release workflow publish? Reads the `if:` of
the publish job in .github/workflows/release.yml and works it out for made-up
results of the jobs it needs, and of the tie job. And what does it plan? Runs the
program in its plan job. Run by scripts/dist/test.sh (make test-dist).

Knows the part of GitHub's expression language that condition uses: ! && || ==
!=, parentheses, 'strings', names and cancelled(). Anything else is an error."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

WORKFLOW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.github/workflows/release.yml")


def publish_job(path=WORKFLOW, name="publish"):
    """(the jobs it needs, its condition) of the publish job, or of another"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    job = re.search(r"\n  %s:\n(.*?)\n  \S" % name, text, re.S).group(1)
    needs = re.search(r"^    needs: \[(.*)\]$", job, re.M).group(1).split(", ")
    cond = re.search(r"^    if: >-\n((?:      .*\n)+)", job, re.M).group(1)
    return needs, " ".join(cond.split())


def evaluate(cond, names):
    toks = re.findall(r"\s*('(?:[^']|'')*'|&&|\|\||==|!=|!|\(|\)|[A-Za-z_][\w.-]*)", cond)
    if "".join(toks).replace(" ", "") != cond.replace(" ", ""):
        raise ValueError("cannot read: " + cond)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(want=None):
        nonlocal pos
        t = peek()
        if t is None or want and t != want:
            raise ValueError("%r where %r was expected" % (t, want))
        pos += 1
        return t

    def value():
        t = take()
        if t == "(":
            v = either()
            take(")")
            return v
        if t == "!":
            return not value()
        if t.startswith("'"):
            return t[1:-1].replace("''", "'")
        if t == "cancelled":
            take("(")
            take(")")
        return names[t]

    def compare():
        v = value()
        while peek() in ("==", "!="):
            op, w = take(), value()
            v = (v == w) == (op == "==")
        return v

    def both():
        v = compare()
        while peek() == "&&":
            take()
            w = compare()
            v = v and w
        return v

    def either():
        v = both()
        while peek() == "||":
            take()
            w = both()
            v = v or w
        return v

    v = either()
    if peek() is not None:
        raise ValueError("left over: %r" % toks[pos:])
    return bool(v)


class Publish(unittest.TestCase):
    def setUp(self):
        self.needs, self.cond = publish_job()

    def publishes(self, tag="v0.9.0", gpu_rows=True, disks=True, v710_rows=True, attest_rows=True, **results):
        n = {"cancelled": False, "github.ref_type": "tag", "github.ref_name": tag,
             "vars.DIST_AMI_ROLE_ARN": "x", "vars.DIST_AZURE_CLIENT_ID": "x", "vars.DIST_GCP_WIF_PROVIDER": "x",
             "vars.DIST_PUBLISH_WITHOUT_GPU": results.pop("without_gpu", ""),
             "needs.plan.outputs.gpu_cc": "[]", "needs.plan.outputs.gpu": '[{"row":"r"}]' if gpu_rows and disks else "[]",
             "needs.plan.outputs.gpu_rows": "r" if gpu_rows else "",
             "needs.plan.outputs.v710_rows": "r" if gpu_rows and v710_rows else "",
             "needs.plan.outputs.attest": "m=r" if attest_rows else ""}
        n.update({"needs.%s.result" % j: "success" for j in self.needs})
        for j, r in results.items():
            j = j.replace("_", "-")
            self.assertIn(j, self.needs)
            n["needs.%s.result" % j] = r
        return evaluate(self.cond, n)

    def test_all_passed(self):
        self.assertTrue(self.publishes())

    def test_every_job_it_needs_holds_it_back(self):
        for j in self.needs:
            for r in ("failure", "cancelled"):
                self.assertFalse(self.publishes(**{j.replace("-", "_"): r}), "%s: %s" % (j, r))

    def test_gpu_switch_is_for_one_release(self):
        for r in ("failure", "cancelled", "skipped"):
            self.assertFalse(self.publishes(gpu=r))
            self.assertTrue(self.publishes(gpu=r, without_gpu="v0.9.0"))
            self.assertFalse(self.publishes(gpu=r, without_gpu="v0.8.9"))
            self.assertFalse(self.publishes(gpu=r, without_gpu="yes"))
            self.assertFalse(self.publishes(gpu_container_amd=r))
            self.assertTrue(self.publishes(gpu_container_amd=r, without_gpu="v0.9.0"))
            self.assertFalse(self.publishes(gpu_container_amd=r, without_gpu="v0.8.9"))

    def test_gpu_switch_is_for_the_gpu_images_and_the_v710_only(self):
        self.assertFalse(self.publishes(gpu="failure", raw="failure", without_gpu="v0.9.0"))
        self.assertFalse(self.publishes(gpu_container="failure", without_gpu="v0.9.0"))

    def test_no_gpu_rows(self):
        self.assertTrue(self.publishes(gpu_rows=False, gpu="skipped", gpu_container="skipped", gpu_container_amd="skipped"))
        self.assertTrue(self.publishes(v710_rows=False, gpu_container_amd="skipped"))

    def test_containers_without_disk_images(self):
        self.assertTrue(self.publishes(disks=False, gpu="skipped"))
        self.assertFalse(self.publishes(disks=False, gpu="skipped", gpu_container="skipped"))
        self.assertFalse(self.publishes(disks=False, gpu="skipped", gpu_container="failure"))

    def test_tie_goes_with_the_attesting_images(self):
        self.assertFalse(self.publishes(tie="skipped"))
        self.assertTrue(self.publishes(attest_rows=False, tie="skipped"))
        self.assertFalse(self.publishes(attest_rows=False, tie="failure"))
        self.assertFalse(self.publishes(tie="failure", without_gpu="v0.9.0"))


    def test_tie_waits_for_the_clouds_only_for_confidential_vms(self):
        needs, cond = publish_job(name="tie")

        def runs(cvm, **results):
            n = {"cancelled": False, "github.ref_type": "tag", "needs.plan.outputs.attest": "m=r", "needs.plan.outputs.cvm": cvm, "needs.plan.outputs.dry": "false"}
            n.update({"needs.%s.result" % j: results.get(j, "success") for j in needs})
            return evaluate(cond, n)
        self.assertTrue(runs("r"))
        self.assertTrue(runs("r", azure="skipped", gcp="skipped"))
        self.assertFalse(runs("r", azure="failure"))
        self.assertFalse(runs("r", gcp="cancelled"))
        self.assertTrue(runs("", azure="failure", gcp="failure"))

    def test_a_release_makes_the_parts_only_with_every_gpu_container(self):
        # their tag is never moved: a short list would stop the run that completes it (v0.8.9)
        needs, cond = publish_job(name="parts")

        def runs(containers, rows="r", ref="tag", tag_jobs=False, dry="false"):
            n = {"cancelled": False, "github.ref_type": ref, "vars.DIST_PARTS": "yes", "inputs.tag_jobs": tag_jobs,
                 "needs.plan.outputs.attest": "m=r", "needs.plan.outputs.gpu_rows": rows, "needs.plan.outputs.dry": dry}
            n.update({"needs.%s.result" % j: "success" for j in needs})
            n["needs.gpu-container.result"] = containers
            return evaluate(cond, n)
        self.assertTrue(runs("success"))
        self.assertTrue(runs("skipped", rows=""))
        for r in ("failure", "cancelled", "skipped"):
            self.assertFalse(runs(r), r)
            self.assertTrue(runs(r, ref="branch", tag_jobs=True, dry="true"), r)


    def test_the_moving_tags_come_after_publish_one_release_at_a_time(self):
        needs, cond = publish_job(name="promote")
        n = {"cancelled": False, "github.ref_type": "tag", "needs.plan.result": "success", "needs.publish.result": "success"}
        self.assertEqual(needs, ["plan", "publish"])
        self.assertTrue(evaluate(cond, n))
        for r in ("failure", "cancelled", "skipped"):
            self.assertFalse(evaluate(cond, dict(n, **{"needs.publish.result": r})))
        self.assertFalse(evaluate(cond, dict(n, **{"github.ref_type": "branch"})))
        with open(WORKFLOW, encoding="utf-8") as f:
            parts = re.split(r"\n  ([\w-]+):\n", f.read())
        jobs = {j: "\n" + t for j, t in zip(parts[1::2], parts[2::2])}
        self.assertEqual([j for j, t in jobs.items() if "promote.sh" in "".join(x for x in t.split("\n") if not x.lstrip().startswith("#"))], ["promote"])
        for j, group in (("promote", "moving-tags"), ("publish", "publish-release")):
            self.assertRegex(jobs[j], r"\n    concurrency:.*\n      group: %s\n      cancel-in-progress: false\n" % group)


def check_green():
    spec = importlib.util.spec_from_file_location("check_green", os.path.join(os.path.dirname(os.path.abspath(__file__)), "check-green.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Gate(unittest.TestCase):
    """check-green.py: a tag whose commit isn't tested stops, and a missing run of all jobs is only told"""
    G = check_green()

    def run_(self, w, conclusion="success", status="completed", title="a commit", at=1, event="push"):
        return {"path": ".github/workflows/" + w, "status": status, "conclusion": conclusion, "display_title": title, "created_at": "2026-12-01T00:00:%02dZ" % at,
                "id": at, "event": event, "html_url": "https://x/" + w, "head_sha": "c" * 40}

    def always(self, *without):
        return [self.run_(w) for w in self.G.ALWAYS if w not in without]

    def judge(self, runs, statuses=(), before=None):
        return self.G.judge(runs, list(statuses), before or {})

    def test_green_and_what_it_says_beside(self):
        stop, say = self.judge(self.always(), before={"gpu.yml": self.run_("gpu.yml", "failure")})
        self.assertEqual(stop, [])
        self.assertTrue(any("gpu.yml didn't run on this commit" in x and "failure" in x for x in say))
        self.assertTrue(any("no run of all jobs is known" in x for x in say))

    def test_what_stops_a_tag(self):
        for w in self.G.ALWAYS:
            self.assertIn(w, " ".join(self.judge(self.always(w))[0]), "it never ran")
        for c in ("failure", "cancelled", "timed_out", "action_required", "skipped", "neutral", None):
            self.assertEqual(len(self.judge(self.always() + [self.run_("ci.yml", c, at=2)])[0]), 1, c)
        self.assertIn("not over yet", self.judge(self.always() + [self.run_("ci.yml", None, "in_progress", at=2)])[0][0])
        self.assertEqual(len(self.judge(self.always() + [self.run_("gpu.yml", "failure")])[0]), 1, "one that needn't have run, and failed")
        self.assertEqual(len(self.judge([])[0]), len(self.G.ALWAYS))

    def test_the_newest_run_counts_and_the_release_itself_does_not(self):
        self.assertEqual(self.judge(self.always("ci.yml") + [self.run_("ci.yml", at=9), self.run_("ci.yml", "failure", at=3)])[0], [])
        self.assertEqual(self.judge(self.always() + [self.run_("release.yml", None, "in_progress"), self.run_("gpu-amis.yml", "failure")])[0], [])

    def test_a_run_of_all_jobs(self):
        every = [self.run_(w, title=self.G.EVERY, at=2) for w in self.G.FULL]
        self.assertIn("all jobs ran on this commit", self.judge(self.always() + every)[1])
        self.assertIn("missing: gpu.yml", " ".join(self.judge(self.always() + [r for r in every if "gpu" not in r["path"]])[1]))
        ours = {"context": "full-run", "state": "success", "description": "257 jobs"}
        self.assertIn("257 jobs", " ".join(self.judge(self.always(), [ours])[1]))
        self.assertIn("says failure", " ".join(self.judge(self.always(), [dict(ours, state="failure"), ours])[1]))
        self.assertEqual(self.judge(self.always(), [dict(ours, state="failure")])[0], [])

    def test_the_lists_are_the_workflows(self):
        folder = os.path.dirname(WORKFLOW)
        text = {}
        for f in os.listdir(folder):
            with open(os.path.join(folder, f), encoding="utf-8") as g:
                text[f] = g.read()
        on = {f: re.search(r"\non:\n((?:[ #].*\n|\n)+)", t).group(1) for f, t in text.items() if "\non:\n" in t}
        push = {f: re.search(r"^  push:\n((?:    .*\n)*)", t, re.M) for f, t in on.items()}
        for w in self.G.ALWAYS:
            self.assertIn("main", push[w].group(1), w)
            self.assertNotIn("paths", push[w].group(1), w + " doesn't run for every commit")
            self.assertIn("workflow_dispatch", on[w], w + " can't be started by hand")
        for w in self.G.FULL:
            self.assertIn("inputs.full", text[w])
            self.assertIn("\nrun-name: ${{ (inputs.full || github.event_name == 'schedule') && '%s' || '' }}\n" % self.G.EVERY, text[w], w)
        self.assertLessEqual(set(self.G.SOMETIMES) | self.G.NOT_CHECKS, set(text))

    def test_the_plan_job_asks_and_a_tag_stops(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            text = f.read()
        script = textwrap.dedent(re.search(r"check-green\.py \"\$GITHUB_SHA\"", text) and re.search(r"      - name: GitHub's checks are green.*?        run: \|\n(.*?)\n      - name:", text, re.S).group(1))
        for ref, rc, want in (("tag", 0, 0), ("tag", 1, 1), ("branch", 1, 0)):
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "python3"), "w") as f:
                    f.write("#!/bin/sh\necho 'note: a word'\n%s" % ("echo 'STOP: ci.yml: failure'\nexit 1\n" if rc else ""))
                os.chmod(os.path.join(d, "python3"), 0o755)
                r = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                   env={"PATH": d + ":/usr/bin:/bin", "GITHUB_SHA": "c", "GITHUB_REF_TYPE": ref, "GITHUB_STEP_SUMMARY": os.path.join(d, "sum")})
                self.assertEqual(r.returncode, want, (ref, rc, r.stdout, r.stderr))
                self.assertIn("::warning::a word", r.stdout)
                self.assertEqual("::error::" in r.stdout and "ci.yml: failure" in r.stdout, bool(want))


class Kernels(unittest.TestCase):
    """the kernels are assembled once, by a job whose failure costs time and no release"""
    def test_nobody_is_held_up_by_it(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            jobs = {t.split(":")[0].strip(): t for t in re.split(r"\n(?=  [a-z][\w-]*:\n)", f.read().partition("\njobs:")[2])}
        for j in ("gpu", "boot-files"):
            self.assertIn("runtimes.sh wait", jobs[j])
            self.assertNotIn("runtime", re.search(r"^    needs: (.*)$", jobs[j], re.M).group(1))
        self.assertRegex(jobs["gpu-container"], r"needs: \[plan, runtime\]\n    if: \$\{\{ !cancelled\(\) ")
        for j in ("gpu", "boot-files", "gpu-container", "gpu-container-amd"):
            self.assertIn("actions: read", jobs[j], j)
        self.assertNotRegex(jobs["runtime"], r"id-token|contents: write|packages: write|cache")


class Runners(unittest.TestCase):
    def test_what_makes_model_files_and_images_names_its_ubuntu(self):
        """an export rounds as the runner's numpy and BLAS do, and the Kev rows' sha256 are pinned"""
        makes = re.compile(r"fetch-weights\.sh|ci_fetch_model\.sh|build/tie build|tie-linux-amd64 build|docker buildx build|scripts/gpu/bm\.sh|\bci-(smoke|structured)\b")
        folder, seen = os.path.dirname(WORKFLOW), []
        for f in sorted(os.listdir(folder)):
            with open(os.path.join(folder, f), encoding="utf-8") as g:
                text = "".join(x for x in g if not x.lstrip().startswith("#"))
            for job in re.split(r"\n(?=  [a-z][\w-]*:\n)", text.partition("\njobs:")[2]):
                if makes.search(job):
                    seen.append(f)
                    self.assertNotRegex(job, r"ubuntu-latest|ubuntu-24", f + job[:40])
        self.assertEqual(sorted(set(seen)), ["ci.yml", "exact-answers.yml", "gpu-container.yml", "release.yml"])
        with open(WORKFLOW, encoding="utf-8") as g:
            self.assertRegex(g.read(), r'runner = \{"amd64": "ubuntu-26.04", "arm64": "ubuntu-26.04-arm"\}')


class Plan(unittest.TestCase):
    def plan(self, rows, kinds="server eval raw", gpu="", attest="", cvm="", disks="", cc="", fails=False, forms=None):
        with open(WORKFLOW, encoding="utf-8") as f:
            prog = re.search(r"<<'PY'\n(          import csv, json, sys\n.*?)\n          PY\n", f.read(), re.S).group(1)
        with tempfile.TemporaryDirectory() as d:
            dist = os.path.dirname(os.path.abspath(__file__))
            os.makedirs(os.path.join(d, "scripts", "dist"))
            for x in os.listdir(dist):
                os.symlink(os.path.join(dist, x), os.path.join(d, "scripts", "dist", x))
            if forms:                               # {row: its forms in models.tsv, for this plan}
                with open(os.path.join(dist, "models.tsv"), encoding="utf-8") as f:
                    table = [x.split("\t") for x in f.read().split("\n")]
                os.remove(os.path.join(d, "scripts", "dist", "models.tsv"))
                with open(os.path.join(d, "scripts", "dist", "models.tsv"), "w", encoding="utf-8") as f:
                    f.write("\n".join("\t".join(x[:9] + [forms.get(x[0], x[9])] + x[10:]) if len(x) > 10 else "\t".join(x) for x in table))
            p = subprocess.run([sys.executable, "-c", textwrap.dedent(prog), rows, kinds, gpu, attest, cvm, disks, cc], cwd=d, capture_output=True, text=True)
            self.assertEqual(p.returncode != 0, fails, p.stderr)
            if fails:
                return p.stderr
            out = {}
            for f in ("matrix.json", "raw.json", "azure.json", "ami.json", "boot.json", "boot_clouds.json", "attest.txt", "cvm.txt", "public.txt", "gpu.json", "gpu_cc.json"):
                with open(os.path.join(d, f), encoding="utf-8") as h:
                    out[f[:f.index(".")]] = json.load(h) if f.endswith(".json") else h.read()
            return out

    R = "qwen3-0.6b-q8_0 qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m"

    def test_no_images_for_confidential_vms_unless_asked(self):
        a, b = self.plan(self.R), self.plan(self.R, attest="qwen3-4b-q4_k_m")
        self.assertEqual((a["cvm"], b["cvm"]), ("", ""))
        for k in ("raw", "boot", "boot_clouds", "public"):
            self.assertEqual(a[k], b[k])
        self.assertEqual(b["boot"], b["boot_clouds"])
        self.assertFalse([x for x in b["raw"] if "attest" in x])

    def test_one_server_image_for_each_row(self):
        a, b = self.plan(self.R), self.plan(self.R, attest="qwen3-4b-q4_k_m")
        self.assertEqual((a["matrix"], b["attest"]), (b["matrix"], "qwen3-4b=qwen3-4b-q4_k_m"))

    def test_images_for_confidential_vms(self):
        a = self.plan(self.R, attest="qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m qwen3-0.6b-q8_0")
        b = self.plan(self.R, attest="qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m qwen3-0.6b-q8_0", cvm="yes")
        new = [{"row": r, "arch": "amd64", "attest": "-attest"} for r in ("qwen3-4b-q4_k_m", "qwen3.5-4b-q4_k_m", "qwen3-0.6b-q8_0")]
        self.assertEqual(b["raw"], a["raw"] + new)
        self.assertEqual(b["cvm"], "qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m qwen3-0.6b-q8_0")
        self.assertEqual((b["boot"], b["public"], b["ami"]), (a["boot"], a["public"], a["raw"]))      # AWS has none of them
        self.assertEqual(b["boot_clouds"], a["boot"] + new[:2])                   # one of each boot file, the largest

    def test_azure_begins_with_what_its_boot_tests_start(self):
        for more in ({}, {"attest": "qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m", "cvm": "yes"}):
            a = self.plan(self.R, **more)
            key = lambda x: (x["row"], x["arch"], x.get("attest"))
            self.assertEqual(sorted(map(str, a["azure"])), sorted(map(str, a["raw"])))
            n = len(a["boot_clouds"])
            self.assertEqual({key(x) for x in a["azure"][:n]}, {key(x) for x in a["boot_clouds"]})

    def test_gpu_rows(self):
        small, large = "qwen3-4b-q4_k_m", "gpt-oss-20b-mxfp4"
        both = lambda *r: [{"row": x, "family": f} for x in r for f in ("nvidia-ga10x", "nvidia-ad10x") + ("nvidia-gb20x",) * (x == small)]
        self.assertEqual(self.plan(self.R, gpu=small)["gpu"], both(small))
        self.assertEqual(self.plan(self.R, gpu=small + " " + large + " qwen3.8-27b-q4_k_m")["gpu"], both(small))       # its container downloads the model
        self.assertEqual(self.plan(self.R, gpu=large)["gpu"], [])
        self.assertEqual(self.plan(self.R, gpu=small + " " + large, disks=large)["gpu"], both(small, large))
        two = "qwen4-35b-a3b-ud-iq4_xs muse-glimmer-1.5-30b-q4_k"
        self.assertEqual(self.plan(self.R, gpu=two)["gpu"], [])
        self.assertEqual(self.plan(self.R, gpu=two, disks=two)["gpu"], both(*two.split()))
        self.assertIn("not in DIST_GPU_ROWS", self.plan(self.R, gpu=small, disks=large, fails=True))
        self.assertIn("lists no form gpu-FAMILY", self.plan(self.R, gpu="qwen3.8-27b-q4_k_m", disks="qwen3.8-27b-q4_k_m", fails=True,
                                                               forms={"qwen3.8-27b-q4_k_m": "container-nvidia-linux"}))
        self.assertEqual(self.plan(self.R, gpu="qwen3.8-27b-q4_k_m", disks="qwen3.8-27b-q4_k_m")["gpu"], [{"row": "qwen3.8-27b-q4_k_m", "family": "nvidia-ad10x"}])
        self.assertIn("lists no GPU", self.plan(self.R, gpu="qwen3-0.6b-q8_0", fails=True))
        self.assertEqual(self.plan(self.R, gpu=small + " muse-glimmer-1.5-30b-q4_k gemma-4-31b-it-q4_k_m")["gpu"], both(small))

    def test_none_means_no_gpu_disk_images_either(self):
        """gpu_rows=none, with the variables of a repository that makes both"""
        with open(WORKFLOW, encoding="utf-8") as f:
            line = re.search(r'^ +(if \[ "\$IN_GPU_ROWS" = none \].*)$', f.read(), re.M).group(1)
        for rows, left in (("none", "<> <>"), ("a b", "<a b> <a>")):
            out = subprocess.run(["sh", "-c", line + '\necho "<$IN_GPU_ROWS> <$IN_GPU_DISK_ROWS>"'], env=dict(os.environ, IN_GPU_ROWS=rows, IN_GPU_DISK_ROWS="a"),
                                 stdout=subprocess.PIPE, text=True, check=True).stdout
            self.assertEqual(out.strip(), left)

    def test_the_image_for_a_gpu_in_confidential_mode_only_when_asked(self):
        small = "qwen3-4b-q4_k_m"
        one = [{"row": small, "family": "nvidia-gb20x-cc"}]
        a, b = self.plan(self.R, gpu=small), self.plan(self.R, gpu=small, cc=small)
        self.assertEqual(a["gpu_cc"], [])
        self.assertNotIn("nvidia-gb20x-cc", str(a["gpu"]))
        self.assertEqual((b["gpu_cc"], b["gpu"]), (one, a["gpu"] + one))
        self.assertEqual(self.plan(self.R, cc=small)["gpu"], one)
        for row in ("qwen3.5-4b-q4_k_m", "gpt-oss-20b-mxfp4", "nothing"):          # not run there, or not there at all
            self.assertIn("DIST_GPU_CC_ROWS" if row == "nothing" else "no form confidential-nvidia-gb20x", self.plan(self.R, cc=row, fails=True))

    def test_a_release_waits_for_that_image_on_google_cloud(self):
        needs, cond = publish_job()

        def runs(result, cc="[1]", wif="w", without=""):
            n = {"cancelled": False, "github.ref_type": "tag", "github.ref_name": "v1", "needs.plan.outputs.gpu_cc": cc, "needs.plan.outputs.gpu": "[1]", "needs.plan.outputs.gpu_rows": "r",
                 "needs.plan.outputs.v710_rows": "r", "needs.plan.outputs.attest": "m=r", "vars.DIST_GCP_WIF_PROVIDER": wif, "vars.DIST_AMI_ROLE_ARN": "a", "vars.DIST_AZURE_CLIENT_ID": "a",
                 "vars.DIST_PUBLISH_WITHOUT_GPU": without}
            n.update({"needs.%s.result" % j: "success" for j in needs})
            n["needs.gcp-gpu.result"] = result
            return evaluate(cond, n)
        self.assertTrue(runs("success"))
        self.assertTrue(runs("skipped", cc="[]"))
        self.assertFalse(runs("skipped"))
        self.assertFalse(runs("failure"))
        self.assertTrue(runs("failure", without="v1"))

    def test_gpu_instances(self):
        """gpu-amis.yml starts a row on the types that scripts/dist/gpu-instances.tsv leaves it"""
        with open(os.path.join(os.path.dirname(WORKFLOW), "gpu-amis.yml"), encoding="utf-8") as f:
            y = f.read()
        prog = textwrap.dedent(re.search(r"<<'PY'\n(          import csv, json, os, re, sys\n.*?)\n          PY\n", y, re.S).group(1))
        usual = re.search(r'default: "(nvidia-[^"]*)"', y).group(1)

        def boots(rows, types=usual, fails=False, table=None):
            with tempfile.TemporaryDirectory() as d:
                dist = os.path.dirname(os.path.abspath(__file__))
                os.makedirs(os.path.join(d, "scripts", "dist"))
                os.symlink(os.path.join(dist, "models.tsv"), os.path.join(d, "scripts", "dist", "models.tsv"))
                with open(os.path.join(dist, "gpu-instances.tsv"), encoding="utf-8") as f:
                    table = f.read() if table is None else table
                with open(os.path.join(d, "scripts", "dist", "gpu-instances.tsv"), "w", encoding="utf-8") as f:
                    f.write(table)
                p = subprocess.run([sys.executable, "-c", prog, rows, types], cwd=d, capture_output=True, text=True, env=dict(os.environ, DISK_ROWS=rows))
                self.assertEqual(p.returncode != 0, fails, p.stderr)
                if fails:
                    return p.stderr
                with open(os.path.join(d, "boot.json"), encoding="utf-8") as f:
                    return [x["instance"] for x in json.load(f)]
        self.assertEqual(boots("gpt-oss-20b-mxfp4"), ["g5.xlarge", "g6.xlarge", "g6e.xlarge"])
        self.assertEqual(boots("qwen3.8-27b-q4_k_m"), ["g6e.xlarge"])
        three = ["g5.xlarge", "g6.xlarge", "g6e.xlarge"]
        self.assertEqual(boots("qwen3-4b-q4_k_m"), three + ["g7.2xlarge", "g7e.2xlarge"])
        self.assertEqual(boots("qwen3.5-4b-q4_k_m"), three + ["g7e.2xlarge"])       # one image, and only the cards that ran the model
        self.assertEqual(boots("gemma-4-26b-a4b-it-ud-q4_k_m"), three + ["g7.2xlarge"])
        for row in ("muse-glimmer-1.5-30b-q4_k", "qwen4-35b-a3b-ud-iq4_xs"):
            self.assertEqual(boots(row), ["g5.xlarge", "g6.xlarge", "g6e.xlarge"])
        self.assertEqual(boots("qwen3.8-27b-q4_k_m", ""), [])
        self.assertEqual(boots("qwen3.8-27b-q4_k_m", "none"), [])
        self.assertEqual(boots("gpt-oss-20b-mxfp4", table="gpt-oss-20b-mxfp4\t-\tg5 g6\n"), [])
        self.assertEqual(boots("gpt-oss-20b-mxfp4", table="gpt-oss-20b-mxfp4\tg6\n"), ["g6.xlarge"])
        self.assertIn("gpu-instances.tsv", boots("qwen3.8-27b-q4_k_m", "nvidia-ad10x=g6.xlarge", fails=True))

    def test_without_raw_images(self):
        self.assertEqual(self.plan(self.R, kinds="server", attest="qwen3-4b-q4_k_m", cvm="yes")["raw"], [])
        p = self.plan(self.R, attest="qwen3.5-2b-q8_0", cvm="yes")                # a row with a server image only
        self.assertEqual((p["cvm"], p["attest"]), ("", "qwen3.5-2b=qwen3.5-2b-q8_0"))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
