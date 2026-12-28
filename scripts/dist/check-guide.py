#!/usr/bin/env python3
"""check-guide.py [--images images.json] [--guide FILE] [--confidential FILE] -- does this release publish every image that
docs/ATTESTED-GPU.md has its reader use, and every GPU container that gpu/README.md names?  The release
workflow asks twice:

  in `plan`, before anything is built: do the settings make them?  From the environment:
      ROWS         DIST_ROWS: the ordinary images, for the replay on a CPU
      GPU_ROWS     DIST_GPU_ROWS: the GPU images
      ATTEST_ROWS  DIST_ATTEST_ROWS: without it no program `tie`
      AMI_ROLE     DIST_AMI_ROLE_ARN: without it no AMIs
  in `tie`, with --images: are the GPU images in the list built into the program?

docs/CONFIDENTIAL-GPU.md, for a GPU in confidential mode on Google Cloud, says at its top that no release has that
image, for as long as GPU_CC_ROWS (DIST_GPU_CC_ROWS) is empty.  When the variable is set, that sentence has to go, every
row that the guide starts has to be in it, and GCP (DIST_GCP_WIF_PROVIDER) has to be set.

It can't see whether the AMIs are public: gpu-amis.yml does that, once the release is out.
Exit status 1: the guide promises something that isn't there, or can't be read any more."""
import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def promised(text):
    """What the guide names: rows and GPU families of the images, the models it starts, (kind, row) of containers."""
    line = re.search(r"^ROW is (.*?)\.  ", text, re.M)
    rows = re.findall(r"`([^`]+)`", line.group(1)) if line else []
    fams = sorted(set(re.findall(r"`tie-ROW-vVERSION-amd64-([a-z0-9-]+)`", text)))
    models = sorted(set(re.findall(r"^tie start aws --gpu .*?--model (\S+)", text, re.M)))
    boxes = sorted(set(re.findall(r"ghcr\.io/jpr5/tie:([a-z]+)-([a-z0-9._-]+)-v\$V", text)))
    for what, l in (("rows (a line \"ROW is `...`\")", rows), ("GPU images (`tie-ROW-vVERSION-amd64-FAMILY`)", fams),
                    ("model that `tie start aws --gpu` starts", models), ("container for the replay", boxes)):
        if not l:
            raise SystemExit("check-guide.py: the guide names no %s: this check has to be changed with it" % what)
    return rows, fams, models, boxes


UNRELEASED = "**No release has this image yet.**"


def confidential(path, table, images):
    """What is wrong with the guide for a GPU in confidential mode."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    models = sorted(set(re.findall(r"^tie start google --gpu .*?--model (\S+)", text, re.M)))
    if not models:
        raise SystemExit("check-guide.py: %s starts no model with `tie start google --gpu`: this check has to be changed with it" % path)
    said = UNRELEASED in text
    if images is not None:
        have = {i["model"] for i in images if i.get("kind") == "gpu" and i.get("cloud") == "google"}
        return [] if said else ["the program tie knows no image of %s for google" % m for m in models if m not in have]
    rows = os.environ.get("GPU_CC_ROWS", "").split()
    if not rows:
        return [] if said else ["no image for a GPU in confidential mode: DIST_GPU_CC_ROWS is not set"]
    bad = ["it still says \"%s\", and DIST_GPU_CC_ROWS makes one" % UNRELEASED.strip("*")] if said else []
    if not os.environ.get("GCP"):
        bad.append("no image on Google Cloud: DIST_GCP_WIF_PROVIDER is not set")
    made = {table[r]["model"] for r in rows if r in table and "confidential-nvidia-gb20x" in table[r]["forms"].split(",")}
    return bad + ["no image of %s for a GPU in confidential mode: DIST_GPU_CC_ROWS has no row of it with the form confidential-nvidia-gb20x" % m for m in models if m not in made]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--images")
    p.add_argument("--guide", default=os.path.join(REPO, "docs", "ATTESTED-GPU.md"))
    p.add_argument("--confidential", default=os.path.join(REPO, "docs", "CONFIDENTIAL-GPU.md"))
    a = p.parse_args()
    with open(a.guide, encoding="utf-8") as f:
        rows, fams, models, boxes = promised(f.read())
    with open(os.environ.get("MODELS_TSV") or os.path.join(HERE, "models.tsv"), encoding="utf-8") as f:
        table = {r["row"]: r for r in csv.DictReader(f, delimiter="\t")}
    bad = ["no row %s in models.tsv" % r for r in rows + [r for _, r in boxes] if r not in table]
    model = {r: table[r]["model"] for r in rows if r in table}
    bad += ["it starts the model %s, which none of its rows has" % m for m in models if m not in model.values()]
    if a.images:
        with open(a.images, encoding="utf-8") as f:
            images = json.load(f)["images"]
            have = {(i["model"], i.get("family")) for i in images if i.get("kind") == "gpu" and i.get("cloud") == "aws"}
        bad += ["the program tie knows no image of %s for %s" % (r, f) for r in model for f in fams if (model[r], f) not in have]
    else:
        env = {k: os.environ.get(k, "").split() for k in ("ROWS", "GPU_ROWS", "ATTEST_ROWS", "AMI_ROLE")}
        if not env["ATTEST_ROWS"]:
            bad.append("no program `tie`: DIST_ATTEST_ROWS is not set")
        if not env["AMI_ROLE"]:
            bad.append("no AMIs: DIST_AMI_ROLE_ARN is not set")
        for r in model:
            if r not in env["GPU_ROWS"]:
                bad.append("no GPU image of %s: it is not in DIST_GPU_ROWS" % r)
            bad += ["no GPU image of %s for %s: models.tsv gives the row no form gpu-%s" % (r, f, f)
                    for f in fams if "gpu-" + f not in table[r]["forms"].split(",")]
        for kind, r in boxes:
            if r in table and (r not in env["ROWS"] or kind not in table[r]["forms"].split(",")):
                bad.append("no image %s-%s, on which it replays: the row is not in DIST_ROWS, or has no form %s" % (kind, r, kind))
        with open(os.path.join(REPO, "gpu", "README.md"), encoding="utf-8") as f:
            named = sorted(set(re.findall(r"`gpu-(?:amd-v710-)?([a-z0-9._-]+)-vVERSION`", f.read())))
        if not named:
            raise SystemExit("check-guide.py: gpu/README.md names no GPU container: this check has to be changed with it")
        lost = [r for r in named if r not in env["GPU_ROWS"]]
        if lost:
            print("check-guide.py: gpu/README.md names GPU containers of rows that are not in DIST_GPU_ROWS: " + " ".join(lost), file=sys.stderr)
            if not bad:
                return 1
    second = confidential(a.confidential, table, images if a.images else None)
    for b in second:
        print("check-guide.py: docs/CONFIDENTIAL-GPU.md and this release don't fit: " + b, file=sys.stderr)
    for b in bad:
        print("check-guide.py: docs/ATTESTED-GPU.md promises what this release doesn't publish: " + b, file=sys.stderr)
    if not bad:
        print("docs/ATTESTED-GPU.md: %s" % ("its GPU images are in tie" if a.images else "the settings make every image it names"))
    return 1 if bad or second else 0


if __name__ == "__main__":
    sys.exit(main())
