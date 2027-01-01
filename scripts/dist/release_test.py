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


def lines_of(path):
    """a file's lines, none if there is no such file"""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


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

    def publishes(self, tag="v0.9.0", gpu_rows=True, disks=True, v710_rows=True, attest_rows=True, others='[{"row":"r"}]', **results):
        n = {"cancelled": False, "github.ref_type": "tag", "github.ref_name": tag, "needs.plan.outputs.azure": others,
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
        self.assertFalse({"azure", "boot-azure", "gcp", "boot-gcp", "gcp-gpu"} & set(needs))      # they would hold up every release
        n = {"cancelled": False, "github.ref_type": "tag", "needs.plan.outputs.attest": "m=r", "needs.plan.outputs.dry": "false"}
        n.update({"needs.%s.result" % j: "success" for j in needs})
        self.assertTrue(evaluate(cond, n))
        with open(WORKFLOW, encoding="utf-8") as f:
            text = f.read()
        step = re.search(r"\n      - name: The clouds have those for confidential VMs.*?\n        run: \|\n(.*?)\n      - ", text, re.S).group(1)
        names = {m[1] for m in re.finditer(r"\n    name: ((?:azure|gcp) .*)", text)}
        self.assertEqual(names, {"azure ${{ matrix.row }} ${{ matrix.arch }}${{ matrix.attest }}", "azure ${{ matrix.row }} ${{ matrix.arch }}${{ matrix.attest }}, and its boot test",
                                 "gcp ${{ matrix.row }} ${{ matrix.arch }}${{ matrix.attest }}", "gcp ${{ matrix.row }} ${{ matrix.family }}"})

        def waits(cvm="", cc="[]", azure="true", gcp="true", without="", red=""):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(d + "/scripts/ci")
                with open(d + "/scripts/ci/wait-job.sh", "w") as f:
                    f.write('echo "$1" >> waited; [ "$1" != "$RED" ]\n')
                p = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", textwrap.dedent(step)], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=dict(
                    os.environ, CVM=cvm, GPU_CC=cc, AZURE=azure, GCP=gcp, WITHOUT_GPU=without, GITHUB_REF_NAME="v1.0.0", GITHUB_OUTPUT=d + "/out", RED=red,
                    BOOTS='[{"row":"a","arch":"amd64"},{"row":"b","arch":"amd64","attest":"-attest"}]'))
                read = lambda x: lines_of(d + x)
                return p.returncode, read("/waited"), "named=yes" in read("/out")
        a, b, cc = ["azure a amd64-attest", "gcp a amd64-attest"], ["azure b amd64-attest, and its boot test", "gcp b amd64-attest"], '[{"row":"c","family":"nvidia-gb20x-cc"}]'
        self.assertEqual(waits("a b"), (0, a + b, True))
        self.assertEqual(waits("a", gcp="false"), (0, a[:1], True))
        self.assertEqual(waits("a", azure="false", gcp="false"), (0, [], False))
        self.assertEqual(waits("a", red=a[0])[0], 1)
        self.assertEqual(waits(cc=cc), (0, ["gcp c nvidia-gb20x-cc"], True))
        self.assertEqual(waits(cc=cc, red="gcp c nvidia-gb20x-cc")[0], 1)
        self.assertEqual(waits(cc=cc, red="gcp c nvidia-gb20x-cc", without="v1.0.0"), (0, ["gcp c nvidia-gb20x-cc"], False))
        self.assertEqual(waits(cc=cc, gcp="false"), (0, [], False))

    def test_azure_can_have_no_images_but_those_with_a_boot_test(self):
        self.assertFalse(self.publishes(azure="skipped"))
        self.assertTrue(self.publishes(azure="skipped", others="[]"))
        self.assertFalse(self.publishes(azure="failure", others="[]"))
        self.assertFalse(self.publishes(azure="skipped", others="[]", boot_azure="skipped"))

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


def script(name):
    """a script of this folder as a module"""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_")[:-3], os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class GPUImages(unittest.TestCase):
    """gpu-amis.yml: which image goes public (gpu-outcomes.py), and how long a card is waited for"""
    A, B = "m1:amd64:nvidia-ga10x", "m2:amd64:nvidia-gb20x"
    BOOTS = [{"row": "m1", "family": "nvidia-ga10x", "instance": "g5.xlarge"}, {"row": "m2", "family": "nvidia-gb20x", "instance": "g7.2xlarge"},
             {"row": "m2", "family": "nvidia-gb20x", "instance": "g7e.2xlarge"}]

    def judge(self, *lines, boots=None, images=None):
        amis = ["us-west-2 tie-m1-v1-amd64-nvidia-ga10x ami-1", "eu-west-1 tie-m1-v1-amd64-nvidia-ga10x ami-9", "us-west-2 tie-m2-v1-amd64-nvidia-gb20x ami-2"]
        return script("gpu-outcomes.py").judge(amis, lines, self.BOOTS if boots is None else boots, images or [self.A, self.B], lambda r, f: "tie-%s-v1-amd64-%s" % (r, f))

    ONE, TWO, TWO_E = "m1 nvidia-ga10x g5.xlarge %s ami-1", "m2 nvidia-gb20x g7.2xlarge %s ami-2", "m2 nvidia-gb20x g7e.2xlarge %s ami-2"

    def test_each_image_stands_for_itself(self):
        a, m, left, _ = self.judge(self.ONE % "answered", self.TWO % "no-capacity", self.TWO_E % "no-capacity")       # v0.9.3: nothing went public
        self.assertEqual((a, left), ([self.A], [self.B]))
        self.assertEqual(m, self.BOOTS[1:])

    def test_one_card_is_enough_and_the_other_is_tried_again(self):
        a, m, left, table = self.judge(self.ONE % "answered", self.TWO % "answered", self.TWO_E % "no-capacity")
        self.assertEqual((a, m, left), ([self.A, self.B], self.BOOTS[2:], []))
        self.assertIn("no capacity: g7e.2xlarge", table[-1])

    def test_one_that_fails_anywhere_stays_private(self):
        for x in (self.TWO_E % "failed", ):
            a, m, left, table = self.judge(self.ONE % "answered", self.TWO % "answered", x)
            self.assertEqual((a, m, left), ([self.A], [], [self.B]))
            self.assertIn("FAILED on g7e.2xlarge", table[-1])
        a, m, left, _ = self.judge(self.ONE % "answered", self.TWO % "no-capacity", self.TWO_E % "failed")
        self.assertEqual((a, m, left), ([self.A], [], [self.B]))

    def test_only_this_very_image_counts(self):
        for x in ("m1 nvidia-ga10x g5.xlarge answered ami-other", "m1 nvidia-ga10x g5.xlarge answered ami-9", "m1 nvidia-ga10x g5.xlarge answered",
                  "m1 nvidia-ad10x g5.xlarge answered ami-1", "m2 nvidia-ga10x g5.xlarge answered ami-1", self.ONE % "none", ""):
            self.assertEqual(self.judge(x, images=[self.A])[0], [], x)
        with self.assertRaises(SystemExit):
            self.judge(images=["m3:amd64:nvidia-ga10x"])

    def test_without_boots_an_earlier_run_counts_and_nothing_is_started(self):
        self.assertEqual(self.judge(self.ONE % "answered", self.TWO % "answered", self.TWO_E % "no-capacity", boots=[])[:3], ([self.A, self.B], [], []))

    def launch(self, *answers, wait="0"):
        """the workflow's step Launch, with a stand-in for aws whose run-instances gives these answers, the last one for ever"""
        with open(os.path.join(os.path.dirname(WORKFLOW), "gpu-amis.yml"), encoding="utf-8") as f:
            step = textwrap.dedent(re.search(r"\n      - &launch\n.*?\n        run: \|\n(.*?)\n      - ", f.read(), re.S).group(1))
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("curl", "echo 192.0.2.1"), ("openssl", "echo token"), ("aws", """
case "$2" in
describe-vpcs) echo vpc-1 ;; create-security-group) echo sg-1 ;; describe-subnets) echo "sn-a sn-b" ;; describe-instances) echo 192.0.2.2 ;;
run-instances) echo "$*" >> "$D/runs"; n=$(wc -l < "$D/runs"); m=$(wc -l < "$D/answers"); [ "$n" -lt "$m" ] || n=$m
  a=$(sed -n "$((n))p" "$D/answers"); case $a in i-*) echo "$a" ;; *) echo "An error occurred ($a)" >&2; exit 254 ;; esac ;;
esac""")):
                with open(os.path.join(d, name), "w") as f:
                    f.write("#!/bin/sh\n" + text + "\n")
                os.chmod(os.path.join(d, name), 0o755)
            with open(d + "/answers", "w") as f:
                f.write("\n".join(answers) + "\n")
            os.mkdir(d + "/outcome")
            p = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", step], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, env=dict(
                os.environ, PATH=d + ":" + os.environ["PATH"], D=d, GITHUB_ENV=d + "/env", AMI="ami-1", INSTANCE_TYPE="g5.xlarge", ROW="m1", FAMILY="nvidia-ga10x", VERSION="1",
                GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1", CAPACITY_WAIT=wait, PAUSE="0.01"))
            read = lambda x: lines_of(os.path.join(d, x))
            self.assertFalse(os.path.exists(d + "/userdata.txt"), "the token is left on the disk")
            return p.returncode, len(read("runs")), [x[3:] for x in read("env") if x.startswith("ID=")], read("outcome/m1-nvidia-ga10x-g5.xlarge")

    def test_every_zone_is_asked(self):
        self.assertEqual(self.launch("InsufficientInstanceCapacity", "i-1"), (0, 2, ["i-1"], []))
        self.assertEqual(self.launch("InsufficientInstanceCapacity"), (0, 2, [], ["m1 nvidia-ga10x g5.xlarge no-capacity ami-1"]))
        self.assertEqual(self.launch("InsufficientInstanceCapacity", "Unsupported", "Unsupported", "InsufficientInstanceCapacity", "i-1", wait="60"), (0, 5, ["i-1"], []))

    def test_a_used_up_quota_is_waited_for(self):
        self.assertEqual(self.launch(*["VcpuLimitExceeded"] * 4, "InsufficientInstanceCapacity", "i-1", wait="2")[:3], (0, 6, ["i-1"]))

    def test_another_error_is_no_missing_capacity(self):
        self.assertEqual(self.launch("UnauthorizedOperation", "i-1", wait="60"), (1, 1, [], []))


class WaitJob(unittest.TestCase):
    """scripts/ci/wait-job.sh against a stand-in for gh, whose answers are the lines of a file, one for each look"""

    def wait(self, *answers, seconds="60"):
        with tempfile.TemporaryDirectory() as d:
            with open(d + "/gh", "w") as f:
                f.write("#!/bin/sh\n[ \"$JOB\" = 'raw a arm64' ] || exit 9\nn=$(cat $D/n 2>/dev/null || echo 0); n=$((n + 1)); echo $n > $D/n\n"
                        "l=$(sed -n ${n}p $D/answers); [ \"$l\" != error ] || exit 1; printf '%s' \"$l\" | tr ';' '\\n'\n")
            os.chmod(d + "/gh", 0o755)
            with open(d + "/answers", "w") as f:
                f.write("\n".join(answers) + "\n")
            p = subprocess.run(["sh", os.path.join(os.path.dirname(WORKFLOW), "../../scripts/ci/wait-job.sh"), "raw a arm64", seconds], capture_output=True, text=True, timeout=30,
                               env=dict(os.environ, PATH=d + ":" + os.environ["PATH"], D=d, GH_REPO="a/b", GITHUB_RUN_ID="1", WAIT_PAUSE="0.01"))
            with open(d + "/n") as f:
                return p.returncode, int(f.read())

    def test_until_it_is_green(self):
        self.assertEqual(self.wait("", "1 queued -", "error", "1 in_progress -", "1 completed success"), (0, 5))

    def test_a_red_job_stops_it_at_once(self):
        for r in ("failure", "cancelled", "skipped", "timed_out"):
            self.assertEqual(self.wait("1 in_progress -", "1 completed " + r, "1 completed success"), (1, 2), r)

    def test_the_newest_attempt_counts(self):
        self.assertEqual(self.wait("1 completed failure;2 in_progress -", "2 completed success;1 completed failure"), (0, 2))
        self.assertEqual(self.wait("1 completed success;2 completed failure"), (1, 1))
        self.assertEqual(self.wait("9 completed failure;10 completed success"), (0, 1))

    def test_it_does_not_wait_for_ever(self):
        self.assertEqual(self.wait("1 queued -", seconds="0"), (1, 1))


class Gate(unittest.TestCase):
    """check-green.py: a tag stops unless every job has run on its commit and is green"""
    G = script("check-green.py")
    O = G.O
    FLOWS = O.workflows()
    ALWAYS, FULL, NAMES = O.always(FLOWS), O.full(FLOWS), O.names(FLOWS)
    OURS = {"context": "own-run", "state": "success", "description": O.line(NAMES), "creator": {"login": "me"}}

    def run_(self, w, conclusion="success", status="completed", title="a commit", at=1, event="push"):
        return {"path": ".github/workflows/" + w, "status": status, "conclusion": conclusion, "display_title": title, "created_at": "2026-12-01T00:00:%02dZ" % at,
                "id": at, "event": event, "html_url": "https://x/" + w, "head_sha": "c" * 40}

    def always(self, *without):
        return [self.run_(w) for w in self.ALWAYS if w not in without]

    def every(self, *without, **k):
        return [self.run_(w, title=self.O.EVERY, at=2, **dict({"event": "workflow_dispatch"}, **k)) for w in self.FULL if w not in without]

    def judge(self, runs, statuses=None, red=lambda r: []):
        return self.G.judge(runs, [self.OURS] if statuses is None else statuses, "me", self.ALWAYS, self.FULL, self.NAMES, red)

    def test_what_stops_a_tag(self):
        self.assertEqual(self.judge(self.always())[0], [])
        for w in self.ALWAYS:
            self.assertIn(w, " ".join(self.judge(self.always(w))[0]), "it never ran")
        for c in ("failure", "cancelled", "timed_out", "action_required", "skipped", "neutral", None):
            self.assertEqual(len(self.judge(self.always() + [self.run_("ci.yml", c, at=2)])[0]), 1, c)
        self.assertIn("not over yet", self.judge(self.always() + [self.run_("ci.yml", None, "in_progress", at=2)])[0][0])
        self.assertEqual(len(self.judge(self.always() + [self.run_("nightly.yml", "failure")])[0]), 1, "one that needn't have run, and failed")
        self.assertEqual(len(self.judge([])[0]), len(self.ALWAYS))

    def test_the_newest_run_counts_and_the_release_itself_does_not(self):
        self.assertEqual(self.judge(self.always("ci.yml") + [self.run_("ci.yml", at=9), self.run_("ci.yml", "failure", at=3)])[0], [])
        self.assertEqual(self.judge(self.always() + [self.run_("release.yml", None, "in_progress"), self.run_("gpu-amis.yml", "failure")])[0], [])

    def test_green_runs_that_left_jobs_out_are_not_enough(self):
        stop, say = self.judge(self.always() + [self.run_(w) for w in self.FULL], [])
        self.assertEqual(len(stop), 1)
        self.assertIn("%d of %d jobs aren't shown" % (len(self.NAMES), len(self.NAMES)), stop[0])
        self.assertEqual([x[len("not shown to have run: "):] for x in say], self.NAMES)

    def test_a_run_of_all_jobs_on_github(self):
        self.assertEqual(self.judge(self.always() + self.every(), [])[0], [])
        for w in self.FULL:
            stop, say = self.judge(self.always() + self.every(w), [])
            self.assertEqual(len(stop), 1, w)
            self.assertEqual({self.G.flow(x[len("not shown to have run: "):]) + ".yml" for x in say}, {w})
        self.assertNotEqual(self.judge(self.always() + self.every(event="push"), [])[0], [], "a commit of that title")
        self.assertNotEqual(self.judge(self.always() + self.every("gpu.yml") + [self.run_("gpu.yml", "failure", title=self.O.EVERY, at=2, event="schedule")], [])[0], [])

    def test_a_run_on_machines_of_our_own(self):
        going, off = [self.run_("gpu.yml", None, "in_progress")], [self.run_("gpu.yml", "cancelled")]
        for run in (going, off, [self.run_("suites.yml", "skipped")], []):
            self.assertEqual(self.judge(self.always() + run)[0], [])
        less = lambda gone: dict(self.OURS, description=self.O.line([n for n in self.NAMES if not gone(n)]))
        for s in ([], [dict(self.OURS, state="pending")], [dict(self.OURS, state="failure"), self.OURS], [dict(self.OURS, creator={"login": "x"})], [dict(self.OURS, creator=None)],
                  [dict(self.OURS, context="own-run/gpu")], [dict(self.OURS, context="full-run")], [dict(self.OURS, description=None)],
                  [less(lambda n: n.startswith("gpu: The kernels, assembled for the jobs"))], [less(lambda n: n.startswith("suites: "))], [less(lambda n: n == self.NAMES[0])]):
            self.assertEqual(len(self.judge(self.always(), s)[0]), 1, s)
            self.assertEqual(self.judge(self.always() + self.every(), s)[0], [], "GitHub ran them all itself")
        self.assertIn("missing: a job", self.judge(self.always(), [dict(self.OURS, state="failure", description="missing: a job")])[0][0])
        for c in ("failure", "timed_out", "action_required"):
            self.assertEqual(len(self.judge(self.always() + [self.run_("gpu.yml", c)])[0]), 1, c)
        self.assertEqual(len(self.judge(self.always("ci.yml") + [self.run_("ci.yml", None, "in_progress")])[0]), 1, "what every push starts has to be over")
        for run in (going, off):
            stop = self.judge(self.always() + run, red=lambda r: ["a job"])[0]
            self.assertEqual((len(stop), "a job" in stop[0]), (1, True), "one of its jobs has failed on GitHub")

    def test_which_jobs_a_workflow_has(self):
        import yaml
        text = """run-name: ${{ inputs.full && 'every job' || '' }}
jobs:
  records: {name: r, steps: [{uses: actions/checkout@v7}, {uses: ./.github/actions/records}]}
  kernels: {name: k, steps: [{uses: ./.github/actions/records}, {run: make}]}
  night: {if: "inputs.full || github.event_name == 'schedule'"}
  a: {name: "A, ${{ matrix.x }}", strategy: {matrix: {include: [{x: 1, make: t}, {x: "2 b"}]}}}
  b: {name: "B ${{ matrix.y }}${{matrix.z}}", strategy: {matrix: {y: [p, q], z: [1, 2]}}}
  c: {name: "C ${{ matrix.m }}", strategy: {matrix: {m: "${{ fromJSON((inputs.full || github.event_name == 'schedule') && '[\\"s\\", \\"l\\"]' || '[\\"s\\"]') }}"}}}
  mac: {name: M, runs-on: macos-26}
"""
        names = lambda t: self.O.names({"w.yml": yaml.safe_load(t)})
        self.assertEqual(names(text), sorted("w: " + n for n in ["A, 1", "A, 2 b", "B p1", "B p2", "B q1", "B q2", "C l", "C s", "k", "night"]))
        self.assertNotEqual(self.O.line(names(text)), self.O.line(names(text.replace("[p, q]", "[p]"))))
        for old, new in (("{y: [p, q]", "{include: [{y: 1}], y: [p, q]"), ("{y: [p, q]", "{exclude: [{y: p}], y: [p, q]"), ("[p, q]", "${{ x }}"), ("B ${{ matrix.y }}", "B ${{ github.ref }}"), ("[p, q]", "[p, p]"),
                         ("inputs.full || github.event_name == 'schedule') &&", "inputs.other) &&")):
            self.assertIn(old, text)
            with self.assertRaises(Exception):
                names(text.replace(old, new))

    def test_what_comes_out_of_the_workflows(self):
        folder = os.path.dirname(WORKFLOW)
        text = {}
        for f in self.FLOWS:
            with open(os.path.join(folder, f), encoding="utf-8") as g:
                text[f] = g.read()
        for w in self.ALWAYS:
            push = re.search(r"^  push:\n((?:    .*\n)*)", text[w], re.M).group(1)
            self.assertIn("main", push, w)
            self.assertNotIn("paths", push, w + " doesn't run for every commit")
            self.assertIn("workflow_dispatch", text[w], w + " can't be started by hand")
        for w, t in text.items():
            self.assertEqual("inputs.full" in t, w in self.FULL, w)
        for w in self.FULL:
            self.assertIn("\nrun-name: ${{ (inputs.full || github.event_name == 'schedule') && '%s' || '' }}\n" % self.O.EVERY, text[w], w)
        self.assertLessEqual(self.G.NOT_CHECKS, set(text))
        self.assertEqual({self.G.flow(n) + ".yml" for n in self.NAMES}, set(self.FULL))
        for key in ("kernels", "kernels-check"):
            self.assertIn("gpu: " + self.FLOWS["gpu.yml"]["jobs"][key]["name"], self.NAMES)

    def test_a_job_that_needs_a_mac_runs_on_github_every_time(self):
        for w in self.FULL:
            macs = {n for n, mac in self.O.jobs(self.FLOWS[w]) if mac}
            for j in self.FLOWS[w]["jobs"].values():
                if j.get("name") in macs:
                    self.assertIn(w, self.ALWAYS)
                    self.assertNotIn("if", j)
                    self.assertFalse([s for s in j["steps"] if "if" in s or s.get("uses") == "./.github/actions/test"], "it can be left out")

    def test_the_plan_job_asks_and_a_tag_stops(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            text = f.read()
        script = textwrap.dedent(re.search(r"check-green\.py \"\$GITHUB_SHA\"", text) and re.search(r"      - name: GitHub's checks are green.*?        run: \|\n(.*?)\n      - name:", text, re.S).group(1))
        for ref, rc, want in (("tag", 0, 0), ("tag", 1, 1), ("branch", 1, 0)):
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "python3"), "w") as f:
                    f.write("#!/bin/sh\n[ \"$1\" != -c ] || exit 0\necho 'note: a word'\n%s" % ("echo 'STOP: ci.yml: failure'\nexit 1\n" if rc else ""))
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

    def test_tie_build_gets_programs_with_every_choice_of_modules(self):
        with open(WORKFLOW, encoding="utf-8") as f:
            jobs = {t.split(":")[0].strip(): t for t in re.split(r"\n(?=  [a-z][\w-]*:\n)", f.read().partition("\njobs:")[2])}
        self.assertEqual(sorted(re.findall(r'steering: "(\d)", splitting: "(\d)"', jobs["boot-files"])), [(a, b) for a in "01" for b in "01"])
        for s in ("10", "00", "11", "01"):
            with tempfile.TemporaryDirectory() as t:
                r = subprocess.run(["sh", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build-parts.sh"), t], capture_output=True, text=True, env=dict(os.environ, DRY_RUN="1", STEERING=s[0], SPLITTING=s[1]))
                self.assertEqual(r.returncode, 0, r.stderr)
            files = len(re.findall(r"^\+ (?:cp|mv) ", r.stdout, re.M)) + 1          # and parts.list
            self.assertRegex(jobs["parts"], r"for S in [^;]*\b%s:%d\b" % (s, files))
            self.assertIn("sums%s: ${{ steps.sums.outputs.sums%s }}" % (s, s), jobs["boot-files"])
            self.assertIn("SUMS%s: ${{ needs.boot-files.outputs.sums%s }}" % (s, s), jobs["parts"])


    def test_what_goes_into_tie_is_checked(self):
        """tie is signed, and what is built into it comes from other jobs: as artifacts, which any job of the run can write"""
        with open(WORKFLOW, encoding="utf-8") as f:
            jobs = {t.split(":")[0].strip(): t for t in re.split(r"\n(?=  [a-z][\w-]*:\n)", f.read().partition("\njobs:")[2])}
        tie, build = jobs["tie"], jobs["tie"].index("sh scripts/dist/tie-program.sh")
        for took, check in (("name: parts\n", 'printf \'%s  parts/parts.json\\n\' "$PARTS_SUM" | sha256sum -c -'), ("name: boot-files-11\n", '"$SUMS" | sha256sum -c -'),
                            ("pattern: expect-*\n", 'sh scripts/dist/signed-expect.sh "$F"'),
                            ("pattern: named-*\n", 'for F in named/*/*.txt; do\n            sh scripts/dist/signed-expect.sh "$F"')):
            self.assertLess(tie.index(took), tie.index(check), took)
            self.assertLess(tie.index(check), build, took)
        self.assertIn("PARTS_SUM: ${{ needs.parts.outputs.sum }}", tie)
        self.assertIn('echo "sum=$(sha256sum parts.json', jobs["parts"])
        for j in ("azure", "gcp", "gcp-gpu"):           # each signs the name before it attaches it
            sign = 'cosign sign-blob --yes --bundle "$f.sigstore.json" "$f"'
            self.assertLess(jobs[j].index(sign), jobs[j].index('--clobber "$f" "$f.sigstore.json"'), j)
            self.assertIn("id-token: write", jobs[j], j)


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
            prog = re.search(r"<<'PY'\n(          import csv, json, os, sys\n.*?)\n          PY\n", f.read(), re.S).group(1)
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

    def test_azure_makes_each_image_once(self):
        for more in ({}, {"attest": "qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m", "cvm": "yes"}):
            a = self.plan(self.R, **more)
            self.assertEqual(sorted(map(str, a["azure"] + a["boot_clouds"])), sorted(str(dict(x, instance=y["instance"]) if (y := next((b for b in a["boot"] if (b["row"], b["arch"]) == (x["row"], x["arch"])), None)) and "attest" not in x else x) for x in a["raw"]))

    def test_the_largest_images_begin_first(self):
        a = [x["row"] for x in self.plan(self.R)["matrix"]]
        self.assertEqual(sorted(set(a), key=a.index), ["qwen3-0.6b-q8_0", "qwen3.5-4b-q4_k_m", "qwen3-4b-q4_k_m"])       # (the first has no pin file with its size)

    def test_the_largest_gpu_images_begin_first(self):
        rows = "qwen3-4b-q4_k_m gpt-oss-20b-mxfp4 qwen4-35b-a3b-ud-iq4_xs"
        a = [x["row"] for x in self.plan(self.R, gpu=rows, disks="gpt-oss-20b-mxfp4 qwen4-35b-a3b-ud-iq4_xs")["gpu"]]
        self.assertEqual(sorted(set(a), key=a.index), rows.split()[::-1])

    def test_gpu_rows(self):
        small, large = "qwen3-4b-q4_k_m", "gpt-oss-20b-mxfp4"
        both = lambda *r: [{"row": x, "family": f} for x in r for f in ("nvidia-ga10x", "nvidia-ad10x") + ("nvidia-gb20x",) * (x == small)]
        self.assertEqual(self.plan(self.R, gpu=small)["gpu"], both(small))
        self.assertEqual(self.plan(self.R, gpu=small + " " + large + " qwen3.8-27b-q4_k_m")["gpu"], both(small))       # its container downloads the model
        self.assertEqual(self.plan(self.R, gpu=large)["gpu"], [])
        self.assertEqual(self.plan(self.R, gpu=small + " " + large, disks=large)["gpu"], both(large, small))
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
                 "needs.plan.outputs.v710_rows": "r", "needs.plan.outputs.attest": "m=r", "vars.DIST_GCP_WIF_PROVIDER": wif, "needs.plan.outputs.azure": "[1]", "vars.DIST_AMI_ROLE_ARN": "a", "vars.DIST_AZURE_CLIENT_ID": "a",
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
