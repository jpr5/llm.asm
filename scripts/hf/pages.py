#!/usr/bin/env python3
"""pages.py [--org NAME] [--version vX.Y.Z] --images FILE OUT -- write TIE's Hugging Face pages.

One folder per model that TIE ships and has a recorded exact answer for: README.md (the page), LICENSE, NOTICE if its maker or licence
asks for one, SHA256SUMS, page.json (what upload.py and try_page.py need: the files, where they come from, the start commands, the
question and the answer).  And the organization's page, the collections, and the questions with their answers.
Everything comes from what the releases use: scripts/dist/models.tsv, the pins, licenses, tests/exact/answers.  FILE is the list of
published images (trustedinference.ai/images); a command for an image that isn't in it is left out.  It downloads and uploads nothing.

A page's file is the very one that the answer was recorded with (same SHA-256).  If that isn't the file inside the image, the start
command mounts the page's own.  Answers for files that CI doesn't load are in answers/ROW.json, in the form of tests/exact/answers.
A row without an answer to compare is listed at the end with the reason."""
import argparse, csv, hashlib, json, pathlib, shutil, struct, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
ANSWERS = ROOT / "tests/exact/answers"
SITE = "https://trustedinference.ai"
REPO = "https://github.com/jpr5/llm.asm"
HERE = pathlib.Path(__file__).resolve().parent
# What a page asks, by the kind of its recorded requests.  A story with a seed: each model answers it in its own words.  gpt-oss is
# still thinking when that answer ends: then the short one.
QUESTIONS = {"embed": ("dims",), "rerank": ("three",), "kev": ("three",)}
CHAT = ("sampled", "capital")
# How the makers write their names, where the account is written differently.
NAMES = {"google": "Google", "openai": "OpenAI", "ibm-granite": "IBM", "mistralai": "Mistral AI", "microsoft": "Microsoft", "nvidia": "NVIDIA",
         "meta-models": "Meta", "jaredpalmer": "Jared Palmer", "unsloth": "Unsloth", "ggml-org": "The GGML project", "lmstudio-community": "LM Studio's community"}
# The licence that the model's own page states: Hugging Face's word for it, its name, its text in licenses/.  Nothing else gets a page.
APACHE = ("apache-2.0", "Apache 2.0", "Apache-2.0.txt")
LICENCES = {**{k: APACHE for k in ("Qwen", "google", "openai", "ibm-granite", "mistralai", "meta-models", "jaredpalmer")},
            "microsoft": ("mit", "MIT", "weights-phi-4-mini-instruct.txt"),
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16": ("nvidia-nemotron-open-model-license", "the NVIDIA Nemotron Open Model License", "NVIDIA-Nemotron-Open-Model-License.txt"),
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ("openmdw-1.1", "OpenMDW 1.1", "weights-nemotron-3.5-lightning-30b-a3b.txt")}
KNOWN = {"apache-2.0", "mit"}       # (Hugging Face's own list; another one goes in as other, with its name)
TASKS = {"embed": "feature-extraction", "rerank": "text-ranking", "kev": "text-classification"}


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


def recorded(row):
    """-> {model: the file {repo, revision, file, bytes, sha256}, kind: of its requests, name, ask: {path, body}, answer: or None}, or None"""
    p = next((p for p in (HERE / f"answers/{row}.json", ANSWERS / f"recorded/{row}.json") if p.exists()), None)
    if not p:
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    out = dict(model=d["model"], kind=d["requests"], name=None, ask=None, answer=None, where=str(p.relative_to(ROOT)))
    for q in QUESTIONS.get(d["requests"], CHAT):
        a = d["answers"].get(q, {})
        if a.get("text") and a.get("output"):
            a = dict(a, output_sha256=hashlib.sha256(struct.pack("<%dI" % len(a["output"]), *a["output"])).hexdigest())
        elif d["requests"] not in QUESTIONS or not a:
            continue
        return dict(out, name=q, answer=a, ask=json.loads((ANSWERS / "requests.json").read_text(encoding="utf-8"))[d["requests"]][q])
    return out


def maker(r):
    """whose model it is: Kev's row names the base that it was made from"""
    return r["extra_upstream"] if r["kind"] == "kev" else r["upstream"]


def licence(r):
    return LICENCES.get(maker(r)) or LICENCES.get(maker(r).split("/")[0])


def posted(rec):
    """the files of a page"""
    m = rec["model"]
    return [dict(name=x["file"], sha=x["sha256"], size=x["bytes"]) for x in [m] + ([m["head"]] if "head" in m else [])]


def reason(r, rec):
    if r["ship"] != "yes":
        return "not shipped"
    if rec is None:
        return "no recorded answer for this file"
    if not rec["answer"]:
        return "the recorded answer has no text to compare"
    if not licence(r):
        return "licence to be read first"
    return None


def commands(r, rec, version, images, org, name):
    """[(where, the command)]: the image that has this very file inside or downloads it, else the image with the page's file"""
    forms, tag, files = r["forms"].split(","), r["row"], posted(rec)
    inside = r["kind"] == "kev" or files[0]["sha"] in [f["sha"] for f in pins(tag)]
    vol = " -v tie-models:/models" if r["kind"] == "fetch" else "" if inside else f' -v "$PWD/{files[0]["name"]}:/model.gguf:ro" -e TIE_MODEL_PATH=/model.gguf'
    first = "" if inside else f"curl -LO https://huggingface.co/{org}/{name}/resolve/main/{files[0]['name']}\n"
    base = first + "docker run --rm{gpu} -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -e TIE_EXACT=1{vol} ghcr.io/jpr5/tie:{tag}"
    out = []
    if "server" in forms:
        out.append(("On an Ordinary Server, Without a GPU", base.format(gpu="", vol=vol, tag="server-" + tag)))
    if "container-nvidia-linux" in forms or "gpu-nvidia-ga10x" in forms:
        out.append(("On an NVIDIA GPU", base.format(gpu=" --gpus all", vol=vol, tag=f"gpu-{tag}-{version}")))
    return [(t, c) for t, c in out if c.split()[-1] in images], inside


def answer(rec):
    """the page's lines that show the answer, and how to compare it"""
    a, kind = rec["answer"], rec["kind"]
    if kind == "embed":
        v = a["vectors"][0]
        return [f"The answer has {v['dimensions']} numbers, and the first four are always:", "", "```", ", ".join(repr(x) for x in v["first"]), "```", ""]
    if kind == "rerank":
        docs = rec["ask"]["body"]["documents"]
        return ["The answer always has this order and these scores:", "", "| Document | `relevance_score` |", "|---|---|",
                *[f"| {docs[i]} | `{x!r}` |" for i, x in a["scores"]], ""]
    if kind == "kev":
        return ["The `answers` in what comes back are always:", "", "```json", json.dumps(a["answers"], indent=2, ensure_ascii=False), "```", ""]
    return [*["> " + l if l else ">" for l in a["text"].split("\n")], "",
            "The words alone don't prove much, so compare the receipt that comes with them. Its `output.sha256` is the fingerprint of everything that the model wrote, "
            + ("its thinking included, " if a["finish_reason"] == "length" and len(a["text"]) < 60 else "") + f"{a['output_tokens']} tokens:", "",
            "```", a["output_sha256"], "```", ""]


def speeds(row):
    with open(HERE / "speeds.tsv", encoding="utf-8") as f:
        return [l.rstrip("\n").split("\t")[1:] for l in f if l.split("\t")[0] == row]


WHAT = {"embed": "It turns texts into vectors for search, at `/v1/embeddings`.",
        "rerank": "It sorts documents by how well they answer a question, at `/v1/rerank`.",
        "kev": "It decides instead of writing: you give it a text and questions with fixed answers, and it gives each answer with its probability."}


def body(rec):
    """the question as the page sends it"""
    return dict(rec["ask"]["body"], receipt=True) if rec["kind"] not in QUESTIONS else rec["ask"]["body"]


# Names as people write them, where the repository's isn't that
TITLES = {"qwen3-embedding-0.6b": "Qwen3-Embedding-0.6B", "qwen2.5-0.5b-instruct": "Qwen2.5-0.5B", "mistral-7b-instruct-v0.3": "Mistral 7B v0.3", "phi-4-mini-instruct": "Phi-4-mini",
          "granite-3.1-2b-instruct": "Granite 3.1 2B", "granite-4.0-h-micro": "Granite 4.0 H Micro", "granite-4.1-3b": "Granite 4.1 3B", "granite-4.2-3b": "Granite 4.2 3B",
          "gemma-4-12b-it": "Gemma 4 12B", "gemma-4-e2b-it": "Gemma 4 E2B", "gemma-4-e4b-it": "Gemma 4 E4B", "gemma-4-26b-a4b-it": "Gemma 4 26B-A4B", "gemma-4-31b-it": "Gemma 4 31B",
          "nemotron-3-nano-4b": "Nemotron 3 Nano 4B", "nemotron-3.5-lightning-30b-a3b": "Nemotron 3.5 Lightning 30B-A3B", "muse-glimmer-1.5-30b": "Muse Glimmer 1.5 30B",
          "kev-4b": "Kev-4B"}


def title(r):
    return TITLES.get(r["model"]) or r["upstream"].split("/")[1]


def credit(r, m, files, by, called):
    """who made the model and the file, first thing on the page"""
    file, own = "file" if len(files) == 1 else "files", maker(r).split("/")[0]
    if r["kind"] == "kev":
        return (f"**Credit:** [{by}](https://huggingface.co/{maker(r)}) made the model, on [Qwen's](https://huggingface.co/{r['upstream']}) base. "
                f"TIE converted it to the files here. Licence: {called}.")
    from_ = m["repo"].split("/")[0]
    made = f"[{by}](https://huggingface.co/{maker(r)}) made the model"
    return (f"**Credit:** {made} and the {file} here. " if from_ == own else f"**Credit:** {made}, and [{NAMES.get(from_, from_)}](https://huggingface.co/{m['repo']}) converted it to the {file} here. ") \
        + f"This is an unmodified copy of [the original](https://huggingface.co/{m['repo']}/tree/{m['revision']}). Licence: {called}."


def page(r, rec, version, images, org, name):
    files, own = posted(rec), maker(r).split("/")[0]
    m, (tag, called, _) = rec["model"], licence(r)
    by = NAMES.get(own, own)
    lic = [f"license: {tag}"] if tag in KNOWN else ["license: other", f"license_name: {tag}", "license_link: LICENSE"]
    ask = json.dumps(body(rec), ensure_ascii=False).replace("'", "'\\''")
    size, kind = sum(f["size"] for f in files) / 1e9, rec["kind"]
    cmds, inside = commands(r, rec, version, images, org, name)
    o = ["---", *lic, f"base_model: {maker(r)}", "base_model_relation: quantized",
         f"pipeline_tag: {TASKS.get(kind, 'text-generation')}", "library_name: tie",
         "tags:", *[f"- {t}" for t in ("tie", "self-hosted", "reproducible", "exact-mode")], "---", "",
         f"# {title(r)} on TIE, With an Answer You Can Check", "", credit(r, m, files, by, called), "",
         f"{title(r)} in {r['quant'].upper()} ({size:.1f} GB), to run in your own network with "
         f"[TIE, the Trusted Inference Engine]({SITE}): a self-hosted server " + ("with an OpenAI-compatible API. " if kind not in QUESTIONS else "for language models. ")
         + (WHAT[kind] + " " if kind in WHAT else "")
         + "In exact mode the same file and the same question give the same answer, byte for byte, on every chip that it runs on.", "",
         "## Start It", ""]
    for where, cmd in cmds:
        o += [f"### {where}", "", "```bash", cmd, "```", ""]
    o += [("The first command downloads this page's file, and the second one starts the server with it." if not inside else
           "The image downloads the model at its first start: the same file as on this page." if r["kind"] == "fetch" else "The image has the model inside: the same file as on this page.")
          + (" These commands are" if len(cmds) > 1 else " This is") + " for a try on your own machine. For a server that others reach, "
          f"[set a token]({REPO}/blob/main/server/README.md#bearer-token). On AWS, Google Cloud and Azure: [the commands for each model]({SITE}/models/).", "",
          "## Check Your Copy", "", "Ask it this:", "", "```bash",
          f"curl -s localhost:8080{rec['ask']['path']} -H 'Content-Type: application/json' \\", f"  -d '{ask}'", "```", ""]
    if kind not in QUESTIONS:
        o += ["The answer is always:" if not rec["ask"]["body"].get("seed") else "The question asks for random choices with a fixed seed, and in exact mode the answer is still always:", ""]
    o += answer(rec)
    o += [f"More questions and answers for this file: [{r['row']}.json](https://huggingface.co/datasets/{org}/exact-answers/blob/main/{r['row']}.json).", ""]
    v = speeds(r["row"])
    if v:
        read = any(x[3] != "-" for x in v)      # a column that has something in it
        o += ["## Speed", "", "| Machine | Mode |" + " Reading a prompt |" * read + " Writing | Measured |", "|---|---|" + "---:|" * read + "---:|---|"]
        o += [f"| {m} | {mode} |" + (f" {'' if a == '-' else a + ' tokens/s (' + n + ' tokens)'} |" if read else "") + f" {w} tokens/s | {d} |"
              for m, mode, n, a, w, d, _ in v]
        o += ["", "TIE's own speeds, one request at a time. "
              + ("The commands above start the exact mode, which is slower than the fast one. " if all(x[1] == "fast" for x in v) else "") + "How they were measured, and other machines: "
              + ", ".join(f"[{w.split('#')[0].split('/')[1]}]({REPO}/blob/{version}/{w})" for w in dict.fromkeys(x[6] for x in v)) + ".", ""]
    o += ["## " + ("The File" if len(files) == 1 else "The Files"), "", "| File | Size | SHA-256 |", "|---|---|---|"]
    o += [f"| `{f['name']}` | {f['size']:,} bytes | `{f['sha']}` |" for f in files]
    if r["kind"] == "kev":
        o += ["", "They are in TIE's own format, `.asmbin`, and other programs can't read them. "
              f"We made them from [{r['upstream']}](https://huggingface.co/{r['upstream']}/tree/{r['revision']}) and "
              f"[{maker(r)}](https://huggingface.co/{maker(r)}/tree/{m['revision']}): Kev's adapter is merged into the weights, which are rounded to 8 bits by "
              f"[our exporter]({REPO}/blob/{version}/scripts/export_weights.py), and Kev's head is the small file. Nothing was trained.", ""]
    else:
        o += ["", f"It is an unmodified copy of the file in [{m['repo']}](https://huggingface.co/{m['repo']}/tree/{m['revision']}), "
              f"version `{m['revision'][:12]}`. Other programs that read GGUF files can use it too, but the answer above is TIE's.", ""]
    o += ["## Licence", "", f"The licence is {called}, in `LICENSE`." + (" The notices that belong with it are in `NOTICE`." if notice(r) else "")
          + (" Neither of the two named at the top has" if r["kind"] == "kev" or m["repo"].split("/")[0] != own else f" {by} has not") + " reviewed or endorsed this page or TIE.", ""]
    if r["kind"] == "kev":
        o += ["Kev's author trained it on public datasets, and the terms of three of them limit commercial use of the data: Yelp's reviews, Amazon's multilingual reviews and AG's news. "
              "Whether such terms reach a model that was trained on them is not settled. All of the datasets are listed in `NOTICE`.", ""]
    if own == "meta-models":
        o += [f"Meta's [usage policy](https://huggingface.co/{m['repo']}/blob/{m['revision']}/USAGE_POLICY.md) lists uses that it forbids. It applies to whoever uses the model or lets others use it.", ""]
    if own == "openai":
        o += [f"OpenAI's [usage policy](https://huggingface.co/{maker(r)}/blob/main/USAGE_POLICY) for the model applies, too.", ""]
    o += [f"This page describes TIE {version}.", ""]
    return "\n".join(o)


def notice(r):
    """NOTICE of a page: what the images carry about this model (licenses/notices), with this folder's names; "" if nothing has to be said"""
    n = ROOT / "licenses/notices"
    if r["kind"] == "kev":
        t = "\n".join((n / f"{x}.txt").read_text(encoding="utf-8").rstrip() for x in ("kev", "changes-kev", "kev-data")) + "\n"
        t = t.replace("@KEV_NAME@", r["model"]).replace("@KEV_UPSTREAM@", r["extra_upstream"]).replace("@QUANT_DESC@", "to 8 bits (Q8_0)")
        t = t.replace("@KEV_REVISION@", recorded(r["row"])["model"]["revision"]).replace("APACHE-2.0.TXT", "LICENSE")
        return t.replace("in this image is a", "here is a").replace("data is included in this image", "data is included here").replace("this image or this project", "this page or TIE")
    p = n / f"model-{r['model']}.txt"
    if maker(r).split("/")[0] not in ("nvidia", "meta-models") or not p.exists():
        return ""
    return p.read_text(encoding="utf-8").replace("@MODEL_UPSTREAM@", r["upstream"]).replace("WEIGHTS-LICENSE.TXT", "LICENSE").replace("APACHE-2.0.TXT", "LICENSE")


# The collections, in the order in which the organization's page has them
GROUPS = [("Chat Models", "Models that write, for a server without a GPU or with one.", lambda r, k: k not in QUESTIONS and not mixture(r)),
          ("Mixtures of Experts", "Large models that use a part of themselves for each word, so they are quick for their size.", lambda r, k: k not in QUESTIONS and mixture(r)),
          ("Search", "Texts into vectors, and documents sorted by how well they answer a question.", lambda r, k: k in ("embed", "rerank")),
          ("Decisions", "Fixed answers with probabilities instead of text.", lambda r, k: k == "kev")]


def mixture(r):
    return any(x in r["model"] for x in ("-a3b", "-a4b", "gpt-oss"))


def org_page(made, org, version):
    doc = lambda name: f"{REPO}/blob/{version}/docs/{name}"
    has = lambda name, text: (ROOT / "docs" / name).exists() and text in (ROOT / "docs" / name).read_text(encoding="utf-8")
    o = ["---", "title: README", "emoji: 🛡️", "colorFrom: indigo", "colorTo: blue", "sdk: static", "pinned: false", "---", "", "# Trusted Inference", "",
         "**An LLM server your security team can sign off on.**", "",
         f"[TIE, the Trusted Inference Engine]({SITE}), runs open models inside your own network, on the CPUs and GPUs that you already have, "
         "behind an OpenAI-compatible API. It leaves out Python, the ML framework, the C library and the shell, so there is far less to audit, patch and defend.", "",
         f"- **The same answer on every chip.** In exact mode the same file and the same question give the same bytes on Intel, AMD, ARM and NVIDIA ([how]({doc('EXACT.md')})).",
         f"- **An answer that you can check later.** A receipt has the fingerprints of the model, the prompt and the answer. Anyone with the same model can replay it ([receipts]({doc('RECEIPTS.md')})).",
         f"- **Proof of what's running.** On machines that can prove it, the chip's maker or the cloud signs for the engine and the model ([attestation]({doc('ATTESTATION.md')}))."]
    if has("STEERING.md", "TIE_STEERING=1"):
        o += [f"- **Steering that shows.** A small file changes how a model answers, without changing its weights, and every receipt names it ([steering]({doc('STEERING.md')}))."]
    if has("MODELS.md", "## One model on several machines"):
        o += [f"- **One model on several machines.** A model that doesn't fit one server runs on 2 to 8 of them, with the same answer ([how]({doc('MODELS.md')}#one-model-on-several-machines))."]
    o += ["- **Two forms.** A container, or an image that boots with no operating system at all.", "",
          "## Models", "",
          "Each page has the command that starts the model, its file's SHA-256 and a question with the answer that you must get."]
    for called, what, _ in GROUPS:
        l = [m for m in made if m["group"] == called]
        if l:
            l.sort(key=lambda m: m["size"] < 1.9 and called == "Chat Models")       # (the smallest ones are for a first try)
            o += ["", f"### {called}", "", what, "", "| Model | Format | Size |", "|---|---|---:|", *[f"| [{m['title']}](https://huggingface.co/{org}/{m['name']}) | {m['quant']} | {m['size']:.1f} GB |" for m in l]]
    return "\n".join(o + ["", f"More models, and your own: [MODELS.md]({doc('MODELS.md')}).", "",
                          "## Check Us", "", f"The questions of these pages, and more of them, with their exact answers: [exact-answers](https://huggingface.co/datasets/{org}/exact-answers).", "",
                          f"[Website]({SITE}) · [Source, MIT licence]({REPO})", "", f"This page describes TIE {version}.", ""])


def answers_page(made, org, version):
    """the card of the data set with the questions and answers"""
    return "\n".join(["---", "license: mit", "pretty_name: Exact Answers", "tags:", "- tie", "- reproducible", "- exact-mode", "---", "", "# Exact Answers", "",
                      f"Questions, and the answers that [TIE]({SITE}) gives to them in exact mode, for each model file on [our pages](https://huggingface.co/{org}). "
                      "Whoever has the same file gets the same answers, on every chip that the model runs on.", "",
                      "`requests.json` has the questions, in sets: each is a path of TIE's API and the body of a request. `MODEL.json` names the set that the model was asked, the "
                      "file by its SHA-256, and for each question what came back: the text and its tokens, or the numbers.", "",
                      "## Models", "", "| Model | Answers | The File's SHA-256 |", "|---|---|---|",
                      *[f"| [{m['title']}, {m['quant']}](https://huggingface.co/{org}/{m['name']}) | [{m['row']}.json]({m['row']}.json) | `{m['files'][0]['sha']}` |" for m in made], "",
                      f"The arithmetic is `{(ROOT / 'server/exact.version').read_text().strip()}` of TIE's exact mode ([what that is]({REPO}/blob/{version}/docs/EXACT.md)). This page describes TIE {version}.", ""])


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
        rec = recorded(r["row"])
        name = f"{(maker(r) if r['kind'] == 'kev' else r['upstream']).split('/')[1].removesuffix('-BF16')}-{r['quant'].upper()}-TIE"
        why = reason(r, rec)
        cmds, inside = commands(r, rec, version, images, a.org, name) if not why else ([], False)
        if not why and not cmds:
            why = "no published image runs it"
        if why:
            if r["ship"] == "yes":
                left.append((r["row"], why))
            continue
        d, files, m = a.out / "models" / name, posted(rec), rec["model"]
        write(d / "README.md", page(r, rec, version, images, a.org, name))
        shutil.copy(ROOT / "licenses" / licence(r)[2], d / "LICENSE")
        if notice(r):
            write(d / "NOTICE", notice(r))
        write(d / "SHA256SUMS", "".join(f"{f['sha']}  {f['name']}\n" for f in files))
        made.append(dict(row=r["row"], name=name, title=title(r), quant=r["quant"].upper(), size=sum(f["size"] for f in files) / 1e9, files=files,
                         source=dict(repo=m["repo"], revision=m["revision"]) if r["kind"] != "kev" else dict(image=cmds[0][1].split()[-1]),
                         group=next(g for g, _, is_ in GROUPS if is_(r, rec["kind"])), inside=inside, commands=[dict(where=t, command=c) for t, c in cmds],
                         ask=dict(path=rec["ask"]["path"], body=body(rec)), kind=rec["kind"], answer=rec["answer"]))
        write(a.out / "answers" / f"{r['row']}.json", passed_on(rec))
    write(a.out / "organization/README.md", org_page(made, a.org, version))
    write(a.out / "answers/README.md", answers_page(made, a.org, version))
    shutil.copy(ANSWERS / "requests.json", a.out / "answers/requests.json")
    # (for upload.py and try_page.py; none of it goes up)
    write(a.out / "pages.json", json.dumps(dict(org=a.org, version=version, pages=made, collections=[
        dict(title=t, description=w, items=[m["name"] for m in made if m["group"] == t]) for t, w, _ in GROUPS]), indent=1, ensure_ascii=False) + "\n")
    print(f"{len(made)} pages for {version}, {sum(m['size'] for m in made):.0f} GB of model files:")
    for m in made:
        print(f"  {m['name']}  {m['size']:.1f} GB  ({m['group']})")
    print(f"{len(left)} without a page:")
    for n, w in left:
        print(f"  {n}: {w}")


def passed_on(rec):
    """a file of recorded answers as it goes out: which kinds of engine gave them, and not on which of our machines"""
    d = json.loads((ROOT / rec["where"]).read_text(encoding="utf-8"))
    d["engines"] = sorted({e["kind"] for e in d["engines"]})
    d["model"].pop("make", None)
    return json.dumps(d, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    main()
