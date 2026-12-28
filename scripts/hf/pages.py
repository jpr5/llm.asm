#!/usr/bin/env python3
"""pages.py [--org NAME] [--version vX.Y.Z] --images FILE OUT -- write TIE's Hugging Face pages.

One folder per model that TIE ships and has a recorded exact answer for, with
its README.md (the page), LICENSE and SHA256SUMS, and one for the organization.
Everything comes from what the releases use: scripts/dist/models.tsv, the pins,
tests/exact/answers. FILE is the list of published images
(trustedinference.ai/images); a command for an image that isn't in it is left out.
It downloads and uploads nothing.

A row gets a page only if the recorded answer belongs to the very file the row
ships (same sha256) and has text to compare. The others are listed at the end
with the reason."""
import argparse, csv, json, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
ANSWERS = ROOT / "tests/exact/answers"
SITE = "https://trustedinference.ai"
REPO = "https://github.com/jpr5/llm.asm"
# The licence that the model's own page states; nothing else gets a page.
# A story with a seed: each model answers it in its own words, so it tells files apart.
QUESTION = "sampled"
APACHE = {"Qwen", "google", "openai", "ibm-granite", "mistralai"}


def rows():
    with open(ROOT / "scripts/dist/models.tsv") as f:
        yield from csv.DictReader(f, delimiter="\t")


def pins(row):
    p = ROOT / f"scripts/dist/pins/{row}.tsv"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line and not line.startswith("#"):
            repo, rev, name, sha, size = (line.split("\t") + ["0"] * 5)[:5]
            out.append(dict(repo=repo, rev=rev, name=name, sha=sha, size=int(size) if size.isdigit() else 0))
    return out


def reason(r, files, rec):
    if r["ship"] != "yes":
        return "not shipped"
    if r["kind"] not in ("gguf", "fetch"):
        return "our own conversion: no answer is recorded for this file"
    if rec is None:
        return "no recorded answer"
    if rec["model"]["sha256"] not in [f["sha"] for f in files]:
        return "the recorded answer is another file's"
    if not rec["answers"].get(QUESTION, {}).get("text"):
        return "the recorded answer has no text to compare"
    if r["upstream"].split("/")[0] not in APACHE:
        return "licence to be read first"
    return None


def commands(r, version, images):
    forms, tag = r["forms"].split(","), r["row"]
    vol = " -v tie-models:/models" if r["kind"] == "fetch" else ""
    base = "docker run --rm{gpu} -p 127.0.0.1:8080:8080 -e NO_API_KEY=1 -e TIE_EXACT=1{vol} ghcr.io/jpr5/tie:{tag}"
    out = []
    if "server" in forms:
        out.append(("On an ordinary server, without a GPU", base.format(gpu="", vol=vol, tag="server-" + tag)))
    if "container-nvidia-linux" in forms or "gpu-nvidia-ga10x" in forms:
        out.append(("On an NVIDIA GPU", base.format(gpu=" --gpus all", vol=vol, tag=f"gpu-{tag}-{version}")))
    return [(t, c) for t, c in out if c.split()[-1] in images]


def page(r, files, rec, version, images):
    name, conv = r["upstream"].split("/")[1], files[0]["repo"]
    maker = r["upstream"].split("/")[0]
    ask = json.loads((ANSWERS / "requests.json").read_text())[rec["requests"]][QUESTION]
    ans = rec["answers"][QUESTION]
    body = json.dumps(ask["body"], ensure_ascii=False)
    assert "'" not in body
    who = (f"[{maker}]({'https://huggingface.co/' + r['upstream']}) made the model and this file."
           if conv.split("/")[0] == maker else
           f"[{maker}](https://huggingface.co/{r['upstream']}) made the model. "
           f"[{conv.split('/')[0]}](https://huggingface.co/{conv}) converted it to this file.")
    size = sum(f["size"] for f in files) / 1e9
    o = ["---", "license: apache-2.0", f"base_model: {r['upstream']}", "base_model_relation: quantized",
         "pipeline_tag: text-generation", "library_name: tie",
         "tags:", *[f"- {t}" for t in ("tie", "self-hosted", "reproducible", "exact-mode")], "---", "",
         f"# {name} on TIE, with an answer you can check", "",
         f"{name} in {r['quant'].upper()} ({size:.1f} GB), to run in your own network with "
         f"[TIE, the Trusted Inference Engine]({SITE}). TIE is a self-hosted server with an OpenAI-compatible API. "
         "In its exact mode the same file and the same question give the same answer, byte for byte.", "",
         "## Start it", ""]
    for title, cmd in commands(r, version, images):
        o += [f"{title}:", "", "```bash", cmd, "```", ""]
    o += ["The image " + ("downloads the model at its first start" if r["kind"] == "fetch" else "has the model inside")
          + ". These commands are for a try on your own machine. For a server that others reach, "
          f"[set a token]({REPO}/blob/main/server/README.md#bearer-token).", "",
          "## Check your copy", "", "Ask it this:", "", "```bash",
          f"curl -s localhost:8080{ask['path']} -H 'Content-Type: application/json' \\", f"  -d '{body}'", "```", "",
          "The question asks for random choices with a fixed seed, and in exact mode the answer is still always:", "", *["> " + l if l else ">" for l in ans["text"].split("\n")], "",
          *([f"It stops there because the request allows {ask['body']['max_tokens']} tokens.", ""] if ans["finish_reason"] == "length" else []),
          f"SHA-256 of that text: `{ans['text_sha256']}`", "",
          f"All recorded questions and answers for this file: [{r['row']}.json]({REPO}/blob/main/tests/exact/answers/recorded/{r['row']}.json).", "",
          "## The file", "", "| File | Size | SHA-256 |", "|---|---|---|"]
    o += [f"| `{f['name']}` | {f['size']:,} bytes | `{f['sha']}` |" for f in files]
    o += ["", f"It is an unmodified copy of the file in [{conv}](https://huggingface.co/{conv}/tree/{files[0]['rev']}), "
          f"version `{files[0]['rev'][:12]}`. Other programs that read GGUF files can use it too, but the answer above is TIE's.", "",
          "## Credit and licence", "",
          f"{who} The licence is Apache 2.0, in `LICENSE`. Neither of them has reviewed or endorses this page or TIE."
          if conv.split("/")[0] != maker else
          f"{who} The licence is Apache 2.0, in `LICENSE`. {maker} has not reviewed and does not endorse this page or TIE.", ""]
    return "\n".join(o)


def org_page(made, org):
    o = ["# Trusted Inference", "",
         "**AI built to pass security review, self-hosted in your own network.**", "",
         f"[TIE]({SITE}) runs open models on servers you already have. The stack is small enough to read, "
         "and in exact mode the same question gets the same answer on every chip, byte for byte.", "",
         "Each model here comes with its file's fingerprint and an answer you can check yourself.", "",
         "| Model | Size |", "|---|---|"]
    o += [f"| [{n}](https://huggingface.co/{org}/{n}) | {s:.1f} GB |" for n, s in made]
    return "\n".join(o + ["", f"[Website]({SITE}) · [Source, MIT licence]({REPO})", ""])


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", type=pathlib.Path)
    a.add_argument("--org", default="trustedinference")
    a.add_argument("--version", default=None)
    a.add_argument("--images", required=True, type=pathlib.Path)
    a = a.parse_args()
    version = a.version or subprocess.check_output(
        ["git", "-C", ROOT, "describe", "--tags", "--abbrev=0", "--match", "v*"], text=True).strip()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} is not empty")
    images = set(a.images.read_text().split())
    made, left = [], []
    for r in rows():
        p = ANSWERS / f"recorded/{r['row']}.json"
        rec = json.loads(p.read_text()) if p.exists() else None
        files = pins(r["row"])
        why = reason(r, files, rec)
        if not why and not commands(r, version, images):
            why = "no published image runs it"
        if why:
            if r["ship"] == "yes":
                left.append((r["row"], why))
            continue
        d = f"{r['upstream'].split('/')[1]}-{r['quant'].upper()}-TIE"
        (a.out / d).mkdir(parents=True)
        (a.out / d / "README.md").write_text(page(r, files, rec, version, images))
        shutil.copy(ROOT / "licenses/Apache-2.0.txt", a.out / d / "LICENSE")
        (a.out / d / "SHA256SUMS").write_text("".join(f"{f['sha']}  {f['name']}\n" for f in files))
        made.append((d, sum(f["size"] for f in files) / 1e9))
    (a.out / "organization").mkdir()
    (a.out / "organization/README.md").write_text(org_page(made, a.org))
    print(f"{len(made)} pages for {version}, {sum(s for _, s in made):.0f} GB of model files:")
    for n, s in made:
        print(f"  {n}  {s:.1f} GB")
    print(f"{len(left)} without a page:")
    for n, w in left:
        print(f"  {n}: {w}")


if __name__ == "__main__":
    main()
