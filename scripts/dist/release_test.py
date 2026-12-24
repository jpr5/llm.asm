#!/usr/bin/env python3
"""release_test.py -- when does the release workflow publish? Reads the `if:` of
the publish job in .github/workflows/release.yml and works it out for made-up
results of the jobs it needs. Run by scripts/dist/test.sh (make test-dist).

Knows the part of GitHub's expression language that condition uses: ! && || ==
!=, parentheses, 'strings', names and cancelled(). Anything else is an error."""
import os
import re
import sys
import unittest

WORKFLOW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.github/workflows/release.yml")


def publish_job(path=WORKFLOW):
    """(the jobs it needs, its condition) of the publish job"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    job = re.search(r"\n  publish:\n(.*?)\n  \S", text, re.S).group(1)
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

    def publishes(self, tag="v0.9.0", gpu_rows=True, v710_rows=True, attest_rows=True, **results):
        n = {"cancelled": False, "github.ref_type": "tag", "github.ref_name": tag,
             "vars.DIST_AMI_ROLE_ARN": "x", "vars.DIST_AZURE_CLIENT_ID": "x", "vars.DIST_GCP_WIF_PROVIDER": "x",
             "vars.DIST_PUBLISH_WITHOUT_GPU": results.pop("without_gpu", ""),
             "needs.plan.outputs.gpu": '[{"row":"r"}]' if gpu_rows else "[]",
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

    def test_tie_goes_with_the_attesting_images(self):
        self.assertFalse(self.publishes(tie="skipped"))
        self.assertTrue(self.publishes(attest_rows=False, tie="skipped"))
        self.assertFalse(self.publishes(attest_rows=False, tie="failure"))
        self.assertFalse(self.publishes(tie="failure", without_gpu="v0.9.0"))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=0)
