#!/bin/sh
# check-release.sh [vVERSION] -- what a release needs that no build makes.
# The release workflow's plan job runs it before anything is built.
#   1. The repository's description and topics on GitHub are those of
#      repository.json beside this file. A difference is printed with the
#      `gh repo edit` command that fixes it: the workflow's token may read
#      them, not change them.
#   2. With vVERSION: CHANGELOG.md has an entry for it, a line
#      "## vVERSION (Month D, YYYY)" with text under it, and changelog.d has
#      no entries left (scripts/changelog.py fold).
#   3. exact-support.tsv fits the exact version of this tree, and names vVERSION
#      if that is a release of an exact version with support
#      (exact-support.sh check; EXACT_SUPPORT as there).
# GH_REPO=OWNER/NAME names the repository. Needs gh, logged in or with
# GH_TOKEN, and python3. It changes nothing. Exit status 1: something to fix.
. "$(dirname "$0")/config.sh"
[ $# -le 1 ] || die "usage: check-release.sh [vVERSION]"
TAG=${1:-}
need_var GH_REPO "the repository, OWNER/NAME"
need_tool gh; need_tool python3
BAD=""
LIVE=$(sh "$REPO/scripts/ci/retry.sh" gh api "repos/$GH_REPO") || die "cannot read the description and topics of $GH_REPO"
printf '%s' "$LIVE" | python3 -c '
import json, os, re, shlex, sys
want_file, changelog, repo, tag = sys.argv[1:5]
bad = []

want = json.load(open(want_file, encoding="utf-8"))
desc, topics = want["description"], want["topics"]
name = os.path.basename(want_file)
if "\n" in desc or not 0 < len(desc) <= 350:
    bad.append("%s: the description is one line of at most 350 characters, this one has %d" % (name, len(desc)))
if len(topics) > 20 or len(set(topics)) != len(topics) or not all(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,49}", t) for t in topics):
    bad.append("%s: at most 20 topics, each once, of lower-case letters, digits and hyphens" % name)

live = json.load(sys.stdin)
have, on = live.get("description") or "", live.get("topics") or []
edit = []
if have != desc:
    edit += ["--description", desc]
if set(topics) - set(on):
    edit += ["--add-topic", ",".join(sorted(set(topics) - set(on)))]
if set(on) - set(topics):
    edit += ["--remove-topic", ",".join(sorted(set(on) - set(topics)))]
if edit and not bad:
    bad.append("the description or topics of %s on GitHub are not those of scripts/dist/%s. If the file is right, run:\n  %s"
               % (repo, name, " ".join(shlex.quote(w) for w in ["gh", "repo", "edit", repo] + edit)))

if tag:
    lines = open(changelog, encoding="utf-8").read().split("\n")
    head = re.compile(r"## %s \([A-Z][a-z]+ \d{1,2}, \d{4}\)\s*" % re.escape(tag))
    at = [i for i, l in enumerate(lines) if head.fullmatch(l)]
    text = []
    for l in lines[at[0] + 1:] if at else []:
        if l.startswith("## "):
            break
        text.append(l.strip())
    if not any(text):
        bad.append("CHANGELOG.md has no entry for %s: a line \"## %s (Month D, YYYY)\" with text under it" % (tag, tag))
    entries = os.path.join(os.path.dirname(changelog), "changelog.d")
    left = sorted(set(os.listdir(entries)) - {"README.md"}) if os.path.isdir(entries) else []
    if left:
        bad.append("changelog.d still has %s: python3 scripts/changelog.py fold %s \"Month D, YYYY\"" % (", ".join(left), tag))

for b in bad:
    print("check-release.sh: " + b, file=sys.stderr)
sys.exit(1 if bad else 0)' "$DIST/repository.json" "$REPO/CHANGELOG.md" "$GH_REPO" "$TAG" || BAD=1
sh "$DIST/exact-support.sh" check ${TAG:+"$TAG"} || BAD=1
[ -z "$BAD" ] || exit 1
say "$GH_REPO: description and topics as in repository.json${TAG:+; CHANGELOG.md has $TAG}"
