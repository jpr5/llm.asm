#!/bin/sh
# index-of.sh REPOSITORY@INDEX DIGEST ... -- is that index made of these images and nothing
# else? Each DIGEST is what one platform's build pushed to the same repository: an index of its
# own (the image and buildx's attestations) or one image. Exit status 1, and what differs, if
# the index names another manifest, or one of theirs under another platform, or lacks one.
#
# The release puts the import image's index together out of the digests that its own jobs
# recorded, and signs it. A tag is writable by whoever may push to the registry: this is what
# the workflow looks at before it signs what the tag has. crane checks what it reads against
# each digest.
set -eu
[ $# -ge 2 ] || { echo "usage: index-of.sh REPOSITORY@INDEX DIGEST ..." >&2; exit 2; }
for D in "${1#*@}" "${@}"; do
	case ${D#*@} in sha256:????????????????????????????????????????????????????????????????) ;; *) echo "index-of.sh: '$D' is no digest" >&2; exit 2 ;; esac
done
REPOSITORY=${1%@*} INDEX=${1#*@}; shift
T=$(mktemp -d "${TMPDIR:-/tmp}/index-of.XXXXXX")
trap 'rm -rf "${T:?}"' EXIT
RETRY="$(dirname "$0")/retry.sh"
sh "$RETRY" crane manifest "$REPOSITORY@$INDEX" > "$T/index"
for D; do sh "$RETRY" crane manifest "$REPOSITORY@$D" > "$T/$D"; done
python3 - "$T" "$@" <<'PY'
import json, os, sys

def names(path):
    """What an index names: each manifest's digest with its platform, or None for an image."""
    with open(path) as f:
        d = json.load(f)
    if "manifests" not in d:
        return None
    return {(m["digest"],) + tuple(m.get("platform", {}).get(k, "") for k in ("os", "architecture", "variant")) for m in d["manifests"]}

folder, parts = sys.argv[1], sys.argv[2:]
have, want, alone = names(os.path.join(folder, "index")), set(), set()
if have is None:
    sys.exit("index-of.sh: it is no index")
for p in parts:
    n = names(os.path.join(folder, p))
    if n is None:
        alone.add(p)            # (its platform is in its settings, not here)
    else:
        want |= n
other = {h for h in have if h not in want and h[0] not in alone}
missing = {w for w in want if w not in have} | {(a,) for a in alone if a not in {h[0] for h in have}}
for what, l in (("not of this build", other), ("not in it", missing)):
    for x in sorted(l):
        print("index-of.sh: %s: %s" % (what, " ".join(filter(None, x))), file=sys.stderr)
sys.exit(1 if other or missing else 0)
PY
