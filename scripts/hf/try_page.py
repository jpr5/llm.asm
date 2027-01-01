#!/usr/bin/env python3
"""try_page.py README.md [--gpu] [--file FOLDER] [--port N] -- do what a Hugging Face page says, as it stands there, and compare.

Reads the page alone, as a visitor does: the start command (with --gpu the one for an NVIDIA GPU), the question, and the answer that
the page promises.  It runs the commands in a shell, in an empty folder, asks, and holds what comes back against the page: the text and
the fingerprint of its tokens, the numbers, the scores in their order, or the decisions.  Needs docker, curl and room for the model.

Two things may differ from a visitor's: --file FOLDER has the page's file already, so its curl line is left out (before the pages are
up there is nothing to download), and --port listens on another port.  Ends with 0 if the page is right."""
import argparse, json, os, pathlib, re, secrets, shutil, subprocess, sys, tempfile, time, urllib.request


def parts(page):
    """-> ({title: start command}, the question's command, the text behind it up to the next chapter)"""
    start = page.split("\n## Start It\n", 1)[1].split("\n## ", 1)[0]
    check = page.split("\n## Check Your Copy\n", 1)[1].split("\n## ", 1)[0]
    ask, rest = re.search(r"```bash\n(.*?)\n```\n(.*)", check, re.S).groups()
    return dict(re.findall(r"### ([^\n]+)\n\n```bash\n(.*?)\n```", start, re.S)), ask, rest


def wrong(promised, got):
    """what of the page's answer isn't in this one; [] if it's all there"""
    if "error" in got:
        return ["an error: %s" % got["error"]]
    out = []
    if "choices" in got:
        quote = "\n".join(l[2:] for l in promised.split("\n") if l.startswith(">"))
        text = got["choices"][0]["message"].get("content") or ""
        sha = re.search(r"```\n([0-9a-f]{64})\n```", promised)[1]
        out += [] if text == quote else ["the text is %r, the page has %r" % (text, quote)]
        out += [] if got["receipt"]["output"]["sha256"] == sha else ["output.sha256 is %s, the page has %s" % (got["receipt"]["output"]["sha256"], sha)]
        n = int(re.search(r"(\d+) tokens:", promised)[1])
        out += [] if got["usage"]["completion_tokens"] == n else ["%d tokens, the page has %d" % (got["usage"]["completion_tokens"], n)]
    elif "data" in got:
        v = got["data"][0]["embedding"]
        n, first = int(re.search(r"has (\d+) numbers", promised)[1]), re.search(r"```\n(.*?)\n```", promised)[1]
        out += [] if len(v) == n and v[:4] == json.loads("[" + first + "]") else ["%d numbers, %s" % (len(v), v[:4])]
    elif "results" in got:
        page = [float(x) for x in re.findall(r"\| `([0-9.e+-]+)` \|", promised)]
        out += [] if [x["relevance_score"] for x in got["results"]] == page else ["the scores are %s" % got["results"]]
    else:
        page = json.loads(re.search(r"```json\n(.*?)\n```", promised, re.S)[1])
        out += [] if got["answers"] == page else ["the answers are %s" % json.dumps(got["answers"])]
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("page", type=pathlib.Path)
    a.add_argument("--gpu", action="store_true")
    a.add_argument("--file", type=pathlib.Path)
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--wait", type=int, default=3600, help="seconds until it has to be ready")
    a = a.parse_args()
    starts, ask, promised = parts(a.page.read_text(encoding="utf-8"))
    cmd = [c for t, c in starts.items() if ("GPU" in t and "Without" not in t) == a.gpu]
    if not cmd:
        sys.exit("the page has no such command: %s" % list(starts))
    name = "try-page-" + secrets.token_hex(6)
    cmd = cmd[0].replace("docker run ", "docker run --name %s " % name, 1).replace(":8080:8080 ", ":%d:8080 " % a.port)
    ask = ask.replace("localhost:8080/", "localhost:%d/" % a.port)
    with tempfile.TemporaryDirectory(dir=".") as d:
        if a.file:
            lines = cmd.split("\n")
            cmd = lines[-1]
            for l in lines[:-1]:
                f = l.rsplit("/", 1)[1]
                os.link(a.file / f, os.path.join(d, f)) if os.stat(a.file).st_dev == os.stat(d).st_dev else shutil.copy(a.file / f, d)
        print(cmd, flush=True)
        t0, p = time.time(), subprocess.Popen(["bash", "-ec", cmd], cwd=d)
        try:
            while True:
                try:
                    if urllib.request.urlopen("http://localhost:%d/readyz" % a.port, timeout=5).status == 200:
                        break
                except OSError:
                    pass
                if p.poll() is not None:
                    sys.exit("the start command ended with %d" % p.returncode)
                if time.time() - t0 > a.wait:
                    sys.exit("not ready after %d s" % a.wait)
                time.sleep(1)
            print("ready after %.0f s" % (time.time() - t0), flush=True)
            r = subprocess.run(["bash", "-ec", ask], cwd=d, stdout=subprocess.PIPE, text=True, check=True).stdout
        finally:
            if subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                print("still there: the container %s" % name, file=sys.stderr)
            p.wait()
    bad = wrong(promised, json.loads(r))
    for b in bad:
        print("WRONG", b)
    print("%s: %s" % (a.page.parent.name, "not what the page says" if bad else "as the page says"))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
