#!/usr/bin/env python3
"""gpu-outcomes.py AMIS OUTCOMES BOOTS IMAGE.. -- what the boots of the no-OS GPU AMIs came to, for gpu-amis.yml

AMIS      the file that `ami-ids.sh list` wrote: REGION NAME AMI
OUTCOMES  the folder with what each boot wrote down: ROW FAMILY INSTANCE_TYPE RESULT AMI, the result one of answered, failed,
          no-capacity and none (it ended before it knew)
BOOTS     the plan's boots as JSON: [{"row":, "family":, "instance":}, ..]
IMAGE     ROW:amd64:FAMILY

An image may be made public when that very AMI, by its id, has answered on one of its instance types and failed on none.  No
capacity on another type holds nothing up.  On stdout, for $GITHUB_OUTPUT:
  answered=   those images
  missing=    the boots without capacity, as JSON, but for images that failed: to be tried again
  left=       the images that may not be made public
On stderr, as Markdown: each image, and each type that it has not been seen on.  Needs PROJECT and VERSION."""
import json
import os
import sys


def judge(amis, lines, boots, images, name=lambda row, family: "%s-%s-v%s-amd64-%s" % (os.environ["PROJECT"], row, os.environ["VERSION"], family)):
    """-> (answered, missing, left, the lines of the table)"""
    ids = {x[1]: x[2] for x in (l.split() for l in amis) if len(x) == 3 and x[0] == os.environ.get("BOOT_REGION", "us-west-2")}
    got = [x for x in (l.split() for l in lines) if x]
    answered, left, missing, table = [], [], [], []
    for image in images:
        row, arch, family = image.split(":")
        ami = ids.get(name(row, family), "")
        if arch != "amd64" or not ami.startswith("ami-"):
            sys.exit("gpu-outcomes.py: no id of %s" % image)
        said = {x[2]: x[3] for x in got if len(x) == 5 and x[:2] == [row, family] and x[4] == ami}
        types = [b["instance"] for b in boots if (b["row"], b["family"]) == (row, family)]
        planned = set(types)
        types += sorted(set(said) - planned)                # (those of an earlier run: shown_by)
        yes, bad = [t for t in types if said.get(t) == "answered"], [t for t in types if said.get(t) == "failed"]
        none, lost = [t for t in types if said.get(t) == "no-capacity"], [t for t in types if said.get(t, "none") not in ("answered", "failed", "no-capacity")]
        (answered if yes and not bad else left).append(image)
        if not bad:
            missing += [{"row": row, "family": family, "instance": t} for t in none if t in planned]
        table.append("| %s %s | %s | %s |" % (row, family, "answered on " + ", ".join(yes) if yes and not bad else "**stays private**",
                                              "; ".join(w + ", ".join(t) for w, t in (("FAILED on ", bad), ("no capacity: ", none), ("no result: ", lost)) if t) or "-"))
    return answered, missing, left, ["| image | | not seen on |", "|---|---|---|"] + table


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    lines = []
    for f in sorted(os.listdir(sys.argv[2])) if os.path.isdir(sys.argv[2]) else []:
        with open(os.path.join(sys.argv[2], f), encoding="utf-8") as g:
            lines += g.read().splitlines()
    with open(sys.argv[1], encoding="utf-8") as f:
        answered, missing, left, table = judge(f.read().splitlines(), lines, json.loads(sys.argv[3] or "[]"), sys.argv[4:])
    print("answered=%s\nmissing=%s\nleft=%s" % (" ".join(answered), json.dumps(missing), " ".join(left)))
    print("\n".join(table), file=sys.stderr)


if __name__ == "__main__":
    main()
