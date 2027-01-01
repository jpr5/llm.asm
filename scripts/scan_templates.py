#!/usr/bin/env python3
"""scan_templates.py [--write] [--only TEXT]: do the model files that people download get the right form of prompt?

tests/chat-templates.tsv lists repositories on Hugging Face, those of several uploaders for each model that TIE runs, with a file,
its architecture, its chat template's size and SHA-256, and the form of prompt that TIE finds for it (docs/USAGE.md, Chat
templates).  This reads each file's header anew, with range requests and without weights, runs the template as the server does
(server/chatform_test.go: TestChatFormTry), and says where the answer isn't the list's: an uploader has changed a template, or TIE
has changed its mind.  --write writes the list anew: for repositories added with the first two columns alone, and after a change
that was looked at.  Needs go and the network; no templates are kept in the repository."""
import argparse
import concurrent.futures as cf
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_real_headers as rec  # noqa: E402

LIST = os.path.join(HERE, "..", "tests", "chat-templates.tsv")
HEAD = "# repository\tfile\tarchitecture\ttemplate's bytes:SHA-256\tform\twith functions\twith thinking\n"


def look(row):
    try:
        b, keys, tens = rec.fetch((row[0], "main", row[1]))[1:4]
        f = rec.reduce(b, keys, tens, "mit")
    except urllib.error.HTTPError as e:
        return row, None, None, "HTTP %d" % e.code
    except (Exception, SystemExit) as e:  # noqa: BLE001 (one file's trouble is a line, not the end)
        return row, None, None, repr(e)[:200]
    text = next((x for k, _, x in f["keys"] if k == "tokenizer.chat_template"), None)
    return row, f["arch"], None if text is None else text.encode("utf-8", "surrogateescape"), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rows = [l.rstrip("\n").split("\t") for l in open(LIST, encoding="utf8") if l.strip() and l[0] != "#"]
    found, bad, gone = {}, [], []
    with tempfile.TemporaryDirectory() as d, cf.ThreadPoolExecutor(6) as ex:
        names = {}
        for row, arch, text, why in ex.map(look, [r for r in rows if a.only in r[0]]):
            if why:
                gone.append("%s %s: %s" % (row[0], row[1], why))
                continue
            sha = "-" if text is None else "%d:%s" % (len(text), hashlib.sha256(text).hexdigest())
            name = "%s-%s" % (re.sub("[^a-z0-9_.]", "_", arch), sha.replace(":", "-"))
            names[row[0], row[1]] = name, arch, sha
            if text is not None:
                os.makedirs(os.path.join(d, arch), exist_ok=True)
                pathlib.Path(os.path.join(d, arch, name + ".jinja")).write_bytes(text)
        subprocess.run(["go", "test", "-count=1", "-run", "^TestChatFormTry$", "."], cwd=os.path.join(HERE, "..", "server"),
                       env=dict(os.environ, CHATFORM_TRY=d), check=True, stdout=subprocess.DEVNULL)
        said = dict(l.rstrip("\n").split("\t", 1) for l in open(os.path.join(d, "out.tsv"), encoding="utf8"))
        for k, (name, arch, sha) in names.items():
            found[k] = [arch, sha] + said.get(name, "no template\t\t").split("\t")
    for i, r in enumerate(rows):
        new = found.get((r[0], r[1]))
        if new is None:
            continue
        if r[2:] != new:
            old = r[2:] + [""] * (5 - len(r[2:]))
            what = "the template is another" if old[1] != new[1] else "TIE finds another form"
            if old[2:] != new[2:]:
                bad.append("%s %s: %s\n    was  %s\n    is   %s" % (r[0], r[1], what, " | ".join(old), " | ".join(new)))
            else:
                print("note: %s %s: %s, the same form" % (r[0], r[1], what))
        rows[i] = r[:2] + new
    for l in gone:
        print("not read: " + l)
    for l in bad:
        print(("written: " if a.write else "FAIL ") + l)
    if a.write:
        pathlib.Path(LIST).write_text(HEAD + "".join("\t".join(r) + "\n" for r in sorted(rows)), encoding="utf8")
    print("%d files, %d changed, %d not read" % (len(found), len(bad), len(gone)))
    return 1 if bad and not a.write or not found else 0


if __name__ == "__main__":
    sys.exit(main())
