#!/bin/sh
# images.sh [--dry-run] -- the plain-text list of published container images
# that the site serves as /images (gh-pages, file `images`), on stdout.
#
# The tags come from the canonical repository (crane ls REGISTRY/OWNER/IMAGE_NAME),
# or from TAGS_FILE (one tag per line). Signature and attestation tags
# (sha256-*) are left out. Every other tag is matched against the rows of
# models.tsv and their forms: KIND-ROW-vVERSION, KIND-ROW, and KIND-MODEL for
# a Q8_0 row (config.sh, tags()). One entry per row and kind that has a tag:
# the reference (the moving tag KIND-ROW, else the newest version tag, else
# KIND-MODEL), a line
# saying what it is, the versions, and for a server image its docker run
# line. The GPU containers (gpu-ROW-vVERSION, gpu-amd-v710-ROW-vVERSION) have
# version tags alone and follow the CPU images. Tags that match no row are listed at the end as they are. MIRRORS
# are named, and the footer links the package page. The import image
# (import-vVERSION: an AMI of a bare-metal image in your own AWS account) is
# listed with its newest version tag; while public_amis is limited
# (scripts/site/families/release.yml) a note on the public AMI limit with
# its docker run line follows, naming the regions of AMI_REGIONS (the
# release workflow passes DIST_AMI_REGIONS; default us-west-2) and the
# copy-image command for any other region.
# The output holds no date, so it changes only when the tags change.
. "$(dirname "$0")/config.sh"
[ $# -eq 0 ] || die "usage: images.sh [--dry-run]   (TAGS_FILE=file)"
dist_names
if [ -n "${TAGS_FILE:-}" ]; then
	[ -f "$TAGS_FILE" ] || die "TAGS_FILE=$TAGS_FILE is not a file"
	TAGS=$(cat "$TAGS_FILE")
elif [ -n "$DRY_RUN" ]; then
	say "+ crane ls $IMAGE_REPO"
	exit 0
else
	need_tool crane
	TAGS=$(crane ls "$IMAGE_REPO") || die "crane ls $IMAGE_REPO failed"
fi
: "${PACKAGE_URL:=$SOURCE_URL/pkgs/container/$IMAGE_NAME}"
# open (no note) where the site's settings are not there, as in a copy of
# scripts/dist alone
SITE_RELEASE=$REPO/scripts/site/families/release.yml
PUBLIC_AMIS=
[ ! -f "$SITE_RELEASE" ] || PUBLIC_AMIS=$(sed -n 's/^public_amis: *\([a-z]*\).*/\1/p' "$SITE_RELEASE")
printf '%s\n' "$TAGS" | python3 -c '
import csv, re, sys
repo, mirrors, pkg, src, project, tsv, public_amis, ami_regions = sys.argv[1:9]
tags = sorted({t.strip() for t in sys.stdin if t.strip() and not t.startswith("sha256-")})
rows = list(csv.DictReader(open(tsv), delimiter="\t"))
def vkey(v):
    m = re.match(r"(\d+)\.(\d+)\.(\d+)(.*)", v)
    return (int(m[1]), int(m[2]), int(m[3]), m[4] == "", m[4]) if m else (0, 0, 0, False, v)
# the images for confidential VMs (ATTEST=1) are named under the ordinary one they stand beside
attest = {t for t in tags if t.startswith("server-") and t.endswith("-attest")}
tags = [t for t in tags if t not in attest]
used, out = set(), []
GPU = {"gpu": ("gpu-nvidia-", "container-nvidia-linux"), "gpu-amd-v710": ("container-amd-v710",)}     # kind: the forms its rows list
for kind in ("server", "eval", "gpu", "gpu-amd-v710"):
    for r in rows:
        if not any(f.startswith(GPU[kind]) if kind in GPU else f == kind for f in r["forms"].split(",")):
            continue
        row, moving = r["row"], kind + "-" + r["row"]
        alias = kind + "-" + r["model"] if r["quant"] == "q8_0" else None
        vers = sorted((t[len(moving) + 2:] for t in tags if t.startswith(moving + "-v")), key=vkey)
        mine = [t for t in tags if t == moving or t == alias or t.startswith(moving + "-v")]
        if not mine:
            continue
        used.update(mine)
        ref = repo + ":" + (moving if moving in tags else moving + "-v" + vers[-1] if vers else alias)
        what = "%s, %s, %s" % ({"gpu": "NVIDIA GPU container", "gpu-amd-v710": "container for AMD\x27s Radeon PRO V710 (Azure)"}.get(kind, kind + " image"),
                               r["model"], r["quant"].upper())
        if r["kind"] == "kev":
            what += ", Kev decisions at /v1/systemone"
        elif r["kind"] == "fetch":
            what += ", OpenAI-compatible API on :8080; downloads the model into /models on first start"
        elif kind == "server" and "embedding" in r["model"]:
            what += ", embeddings at /v1/embeddings on :8080"
        elif kind == "server" and "reranker" in r["model"]:
            what += ", reranking at /v1/rerank on :8080"
        elif kind == "server" or kind in GPU:
            what += ", OpenAI-compatible API on :8080"
        else:
            what += ", engine only (chat REPL, -p for one answer)"
        out.append(ref)
        out.append("  " + what)
        extra = []
        if alias and alias in tags and not ref.endswith(":" + alias):
            extra.append("also :" + alias)
        if vers:
            extra.append("versions " + " ".join("v" + v for v in vers))
        if extra:
            out.append("  " + "; ".join(extra))
        proof = sorted((t[len(moving) + 2:-len("-attest")] for t in attest if t.startswith(moving + "-v")), key=vkey) if kind == "server" else []
        if proof:
            attest -= {moving + "-attest"} | {moving + "-v" + v + "-attest" for v in proof}
            out.append("  for confidential VMs, with proof of what it runs (tie start): %s, versions %s" % (
                ":" + moving + "-v" + proof[-1] + "-attest", " ".join("v" + v for v in proof)))
        if kind == "server" and r["kind"] == "fetch":
            out.append("  docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -v " + project + "-models:/models " + ref)
        elif kind == "server":
            out.append("  docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 " + ref)
        elif kind == "gpu" and r["kind"] == "fetch":
            out.append("  docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -v " + project + "-models:/models " + ref)
        elif kind == "gpu":
            out.append("  docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 " + ref)
        elif kind == "gpu-amd-v710":
            out.append("  how to run it: " + src + "/blob/main/docs/GPU-AMD.md#the-container")
        out.append("")
imports = sorted((t[len("import-v"):] for t in tags if t.startswith("import-v")), key=vkey)
if imports:
    used.update("import-v" + v for v in imports)
    ref = repo + ":import-v" + imports[-1]
    out.append(ref)
    out.append("  import image: makes an AMI of a bare-metal image in your own AWS account")
    out.append("  versions " + " ".join("v" + v for v in imports))
    out.append("  docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE " + ref + " qwen3-0.6b-q8_0 --region us-west-2")
    out.append("")
other = [t for t in tags if t not in used] + sorted(attest)
print("%s container images (linux/amd64, linux/arm64; GPU: linux/amd64), cosign-signed: %s/blob/main/docs/DISTRIBUTION.md" % (project.upper(), src))
print()
print("\n".join(out).rstrip("\n"))
if other:
    print()
    print("Other tags in " + repo + ": " + " ".join(other))
if mirrors.split():
    print()
    print("Mirrors (same tags, same digests): " + " ".join(mirrors.split()))
print()
print("Bare-metal raw images: " + src + "/releases")
print("All tags: " + pkg)
if public_amis == "limited" and imports:
    print()
    print("AWS: our account is new, and AWS lets a new account make only 5 AMIs public per region")
    print("until it raises the limit; we asked for more.")
    regions = ami_regions.split() or ["us-west-2"]
    named = regions[0] if len(regions) == 1 else ", ".join(regions[:-1]) + " and " + regions[-1]
    print("Recent releases are public AMIs in " + named + ". To launch one in another region, copy it")
    print("into your own account there:")
    print("  aws ec2 copy-image --source-region " + regions[0] + " --source-image-id ami-... --region REGION --name NAME")
    print("For any release in any region, the import image above makes the AMI in your own account")
    print("and prints its id: " + src + "/blob/main/docs/DISTRIBUTION.md#your-own-ami")
' "$IMAGE_REPO" "$MIRRORS" "$PACKAGE_URL" "$SOURCE_URL" "$PROJECT" "$DIST/models.tsv" "${PUBLIC_AMIS:-open}" "${AMI_REGIONS:-us-west-2}"
