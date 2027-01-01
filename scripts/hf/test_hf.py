#!/usr/bin/env python3
"""test_hf.py -- the Hugging Face pages: what pages.py writes of this tree can be read and tried by try_page.py; upload.py against a stand-in for
Hugging Face: private first, what arrived is looked at, safe to run twice; and try_page.py's look at an answer.

With huggingface_hub installed it also holds the calls that upload.py makes against the real package's signatures (no network, no key)."""
import csv, hashlib, importlib.util, inspect, json, pathlib, re, subprocess, sys, tempfile, unittest

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location("hf_" + name, HERE / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


upload, try_page = load("upload"), load("try_page")


class StandIn:
    """repositories in a dict; damage: {file name: what arrives instead}"""

    def __init__(self, orgs=("o",)):
        self.repos, self.sent, self.shown, self.collections, self.damage, self.member = {}, [], [], {}, {}, set(orgs)

    def orgs(self):
        return self.member

    def there(self, repo, kind):
        r = self.repos.get((repo, kind))
        return r and (r["private"], {n: hashlib.sha256(b).hexdigest() if n.endswith(".gguf") else upload.blob(b) for n, b in r["files"].items()})

    def make(self, repo, kind):
        self.repos.setdefault((repo, kind), dict(private=True, files={".gitattributes": b"x"}))

    def send(self, repo, kind, files, message):
        for n, p in files.items():
            self.repos[repo, kind]["files"][n] = self.damage.get(n, pathlib.Path(p).read_bytes())
            self.sent.append((repo, n))

    def show(self, repo, kind):
        self.repos[repo, kind]["private"] = False
        self.shown.append(repo)

    def collection(self, org, title, description, items, private):
        self.collections[title] = (items, private)


class Upload(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.out, self.files = pathlib.Path(t.name) / "out", pathlib.Path(t.name) / "files"
        self.files.mkdir()
        pages = []
        for name in ("A", "B"):
            b = (name * 1000).encode()
            (self.files / f"{name}.gguf").write_bytes(b)
            d = self.out / "models" / name
            d.mkdir(parents=True)
            for n in ("README.md", "LICENSE", "SHA256SUMS"):
                (d / n).write_text(name + n)
            pages.append(dict(name=name, files=[dict(name=f"{name}.gguf", sha=hashlib.sha256(b).hexdigest(), size=len(b))], source=dict(repo="x/y", revision="1")))
        for d in ("answers", "organization"):
            (self.out / d).mkdir()
            (self.out / d / "README.md").write_text(d)
        (self.out / "pages.json").write_text(json.dumps(dict(org="o", version="v1", pages=pages, collections=[
            dict(title="All", description="d", items=["A", "B"]), dict(title="None", description="d", items=[])])))
        self.hub, self.said = StandIn(), []

    def run_(self, go=False, public=False, only=()):
        return upload.run(self.hub, self.out, go, public, only, self.files, self.said.append)

    def test_nothing_without_a_word(self):
        self.assertEqual(self.run_(), 0)
        self.assertEqual((self.hub.repos, self.hub.collections), ({}, {}))

    def test_private_then_public_and_twice(self):
        self.assertEqual(self.run_(go=True), 0)
        self.assertEqual(len(self.hub.repos), 4)
        self.assertTrue(all(r["private"] for r in self.hub.repos.values()))
        self.assertEqual(self.hub.sent[0], ("o/A", "A.gguf"))               # (the model before its page)
        self.assertEqual(self.hub.collections, {"All": (["o/A", "o/B"], True)})
        n = len(self.hub.sent)
        self.assertEqual(self.run_(go=True), 0)
        self.assertEqual(len(self.hub.sent), n, "sent again what was there")
        self.assertEqual(self.run_(public=True), 0)
        self.assertFalse(any(r["private"] for r in self.hub.repos.values()))
        self.assertEqual(self.hub.collections, {"All": (["o/A", "o/B"], False)})

    def test_goes_on_where_it_stopped(self):
        self.run_(go=True, only=["A"])
        del self.hub.repos["o/A", "model"]["files"]["README.md"]
        self.hub.sent.clear()
        self.assertEqual(self.run_(go=True), 0)
        self.assertEqual([n for r, n in self.hub.sent if r == "o/A"], ["README.md"])

    def test_a_wrong_file_of_ours_stays_here(self):
        (self.files / "A.gguf").write_bytes(b"another one")
        self.assertEqual(self.run_(go=True), 1)
        self.assertEqual([n for r, n in self.hub.sent if r == "o/A"], [])
        self.assertEqual(self.hub.collections, {})

    def test_what_arrived_wrong_is_seen_and_stays_private(self):
        for n in ("B.gguf", "LICENSE"):
            self.hub, self.said = StandIn(), []
            self.hub.damage[n] = b"cut"
            self.assertEqual(self.run_(go=True), 1)
            self.assertTrue(any("NOT AS SENT: " + n in s for s in self.said), self.said)
            self.assertEqual(self.run_(public=True), 1)
            self.assertEqual(self.hub.shown, [])

    def test_public_only_when_all_is_there(self):
        self.assertEqual(self.run_(public=True), 1)
        self.run_(go=True, only=["A"])
        self.assertEqual(self.run_(public=True), 1)
        self.assertEqual(self.hub.shown, [])

    def test_somebody_elses_key(self):
        self.hub = StandIn(orgs=("p",))
        self.assertEqual(self.run_(go=True), 1)
        self.assertEqual(self.hub.repos, {})

    def test_the_real_packages_signatures(self):
        try:
            import huggingface_hub as h
        except ImportError:
            self.skipTest("no huggingface_hub here")
        for f, args in dict(repo_info=("repo_id", "repo_type", "files_metadata"), create_repo=("repo_id", "repo_type", "private", "exist_ok", "space_sdk"),
                            create_commit=("repo_id", "operations", "commit_message", "repo_type"), update_repo_settings=("repo_id", "private", "repo_type"),
                            create_collection=("title", "namespace", "description", "private", "exists_ok"),
                            add_collection_item=("collection_slug", "item_id", "item_type", "exists_ok"), update_collection_metadata=("collection_slug", "private")).items():
            inspect.signature(getattr(h.HfApi, f)).bind_partial(None, **{a: None for a in args})
        self.assertTrue(issubclass(h.errors.RepositoryNotFoundError, Exception))
        inspect.signature(h.CommitOperationAdd).bind("a", "b")


class TryPage(unittest.TestCase):
    PAGE = "# x\n## Start It\n\n### On an Ordinary Server, Without a GPU\n\n```bash\ncurl -LO https://h/f.gguf\ndocker run x\n```\n\n### On an NVIDIA GPU\n\n```bash\ndocker run y\n```\n\n## Check Your Copy\n\nAsk it this:\n\n```bash\ncurl z\n```\n\n%s\n\n## The File\n"

    def test_parts(self):
        starts, ask, rest = try_page.parts(self.PAGE % "REST")
        self.assertEqual((starts, ask, rest.strip()), ({"On an Ordinary Server, Without a GPU": "curl -LO https://h/f.gguf\ndocker run x", "On an NVIDIA GPU": "docker run y"}, "curl z", "REST"))

    def test_answers(self):
        sha = "ab" * 32
        chat = "> One.\n> Two.\n\nthe model wrote, 5 tokens:\n\n```\n%s\n```\n" % sha
        got = lambda text="One.\nTwo.", s=sha, n=5: dict(choices=[dict(message=dict(content=text))], receipt=dict(output=dict(sha256=s)), usage=dict(completion_tokens=n))
        self.assertEqual(try_page.wrong(chat, got()), [])
        for g in (got(text="One."), got(s="cd" * 32), got(n=6)):
            self.assertEqual(len(try_page.wrong(chat, g)), 1)
        v = "The answer has 5 numbers, and the first four are always:\n\n```\n0.1, -2e-05, 3.0, 4.0\n```\n"
        self.assertEqual(try_page.wrong(v, dict(data=[dict(embedding=[0.1, -2e-05, 3.0, 4.0, 9.0])])), [])
        self.assertTrue(try_page.wrong(v, dict(data=[dict(embedding=[0.1, -2e-05, 3.0, 4.1, 9.0])])))
        t = "| Document | `relevance_score` |\n|---|---|\n| a | `0.5` |\n| b | `1e-05` |\n"
        self.assertEqual(try_page.wrong(t, dict(results=[dict(relevance_score=0.5), dict(relevance_score=1e-05)])), [])
        self.assertTrue(try_page.wrong(t, dict(results=[dict(relevance_score=1e-05), dict(relevance_score=0.5)])))
        k = '```json\n{"a": {"x": 0.25}}\n```\n'
        self.assertEqual(try_page.wrong(k, dict(answers=dict(a=dict(x=0.25)), logits=1)), [])
        self.assertTrue(try_page.wrong(k, dict(answers=dict(a=dict(x=0.2)))))
        self.assertTrue(try_page.wrong(k, dict(error=dict(message="m"))))


class Pages(unittest.TestCase):
    def test_this_tree(self):
        with tempfile.TemporaryDirectory() as d:
            out, images = pathlib.Path(d) / "out", pathlib.Path(d) / "images"
            with open(HERE.parents[1] / "scripts/dist/models.tsv") as f:
                images.write_text("".join(f"ghcr.io/jpr5/tie:server-{r['row']}\nghcr.io/jpr5/tie:gpu-{r['row']}-v9\n" for r in csv.DictReader(f, delimiter="\t")))
            subprocess.run([sys.executable, HERE / "pages.py", "--version", "v9", "--images", images, out], check=True, stdout=subprocess.DEVNULL)
            p = json.loads((out / "pages.json").read_text())
            self.assertGreater(len(p["pages"]), 20)
            self.assertEqual(sorted(m["name"] for m in p["pages"]), sorted(n for c in p["collections"] for n in c["items"]))
            for m in p["pages"]:
                with self.subTest(m["name"]):
                    f = out / "models" / m["name"]
                    text = (f / "README.md").read_text(encoding="utf-8")
                    starts, ask, promised = try_page.parts(text)
                    self.assertEqual(starts, {c["where"]: c["command"] for c in m["commands"]})
                    self.assertEqual(json.loads(ask.split("-d '", 1)[1][:-1].replace("'\\''", "'")), m["ask"]["body"])
                    self.assertTrue((f / "LICENSE").stat().st_size)
                    self.assertFalse(re.search(r"@[A-Z_]+@", text + ((f / "NOTICE").read_text() if (f / "NOTICE").exists() else "")), "a name that wasn't filled in")
                    for x in m["files"]:
                        self.assertIn(x["sha"], text)
                    # the page's own answer passes try_page's look, and one that differs doesn't
                    a = m["answer"]
                    got = (dict(data=[dict(embedding=a["vectors"][0]["first"] + [0.0] * (a["vectors"][0]["dimensions"] - 4))]) if "vectors" in a else
                           dict(results=[dict(relevance_score=x) for _, x in a["scores"]]) if "scores" in a else dict(answers=a["answers"]) if "answers" in a else
                           dict(choices=[dict(message=dict(content=a["text"]))], receipt=dict(output=dict(sha256=a["output_sha256"])), usage=dict(completion_tokens=a["output_tokens"])))
                    self.assertEqual(try_page.wrong(promised, got), [])
                    other = json.loads(json.dumps(got).replace("0", "1"))
                    self.assertTrue(try_page.wrong(promised, other))


if __name__ == "__main__":
    sys.exit(unittest.main())
