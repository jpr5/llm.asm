#!/usr/bin/env python3
"""promises.py [--self-test | --seen | --new] -- what the documents promise is what the programs do, on each engine that a promise speaks of.

promises.tsv has a line for each promise about safety, exactness, limits and memory, tabs between its four fields:
    FILE    THE DOCUMENT'S OWN WORDS    engines, with commas    what holds it there
Engines: those of ENGINES, or `all`.  A promise that another test holds on another engine has a line for each.  What holds it:
    make:TARGET  go:TEST  rule:NAME  file:PATH   as in kinds.txt
    case:LINE    a line of cases.txt, by its name, whose test has a planted mistake
Red: words that are in the document no more (who changes a promise looks at its test), a test that isn't there, a line that is
there twice, and a sentence that promises something (WORDS) and that nobody has looked at: it gets its line in promises.tsv, or, if it
only says how something works or repeats a line's promise, `--seen` writes it down in promises_seen.txt.  --new shows them.
DOCUMENTS says in which files such a sentence is looked for, and OTHERS why it isn't in the others, whose promises have their lines, too.
The table of what the audits found (FOUND) says what was, and isn't searched."""
import glob
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import kinds    # noqa: E402  (beside this file)

TABLE, SEEN = os.path.join(HERE, "promises.tsv"), os.path.join(HERE, "promises_seen.txt")
ENGINES = ("x86-64", "arm64", "nvidia", "spark", "amd", "mac", "images", "server")
# what a reader goes by who runs TIE.  The others tell those who build it what was made, tried and measured
DOCUMENTS = ("README.md", "docs/SECURITY.md", "docs/EXACT.md", "docs/USAGE.md", "docs/START.md", "docs/RECEIPTS.md", "docs/STRUCTURED.md", "docs/TOOLS.md", "docs/STEERING.md",
             "docs/steering-your-model.md", "docs/CONFIDENTIAL-GPU.md", "docs/ATTESTED-GPU.md", "docs/build-your-own.md", "docs/kubernetes.md",
             "docs/SIZE.md", "docs/REPRODUCE.md", "docs/RELEASE-NOTES.md", "docs/USB.md")
OTHERS = {
    "docs/METAL.md": "how tie-metal was built, with what was compared", "docs/GPU-AMD.md": "how the V710 was brought up",
    "docs/ATTACK-SURFACE.md": "scripts/check_attack_surface.py holds it: each place where something comes in, with its test",
    "docs/ATTESTATION.md": "what each field of a proof means; TestEveryFieldCounts and TestEverySignedFieldCounts hold it field by field",
    "docs/TESTING.md": "what the tests do", "docs/VERIFICATION.md": "what was compared, with its date", "docs/BENCHMARKS.md": "measured speeds, with their date",
    "docs/GPU-OPS.md": "how the GPU programs were built, with what was measured", "docs/GPU-CC.md": "how confidential mode was brought up", "docs/QWEN4.md": "how the family was brought up",
    "docs/DISTRIBUTION.md": "how a release is made", "docs/BAREMETAL.md": "how the images are built and set up; their promises are in SECURITY.md",
    "docs/BAREMETAL-X86.md": "how the x86-64 image was built", "docs/MODELS.md": "which files of which models run, and what was compared",
}
WORDS = re.compile(r"\b(never|always|refuse[sd]?|identical|byte for byte|same bytes|(the )?same (answer|output|tokens|logits|text|numbers|result)s?|at most|no more than|"
                   r"nobody|erased|cleared|wiped?|overwritten|cannot|can't|nothing (is|leaves|reaches|of)|isn't (sent|stored|logged|kept)|no (telemetry|network|shell|OS|log))\b", re.I)

FOUND = re.compile(r"^Test: |\| fixed \(|^\| .* \((v|not in a release|releases up to)")


def plain(text):
    """a document's words without its marks, one blank between two of them"""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return " ".join(re.sub(r"[`*]", "", text).split())


def sentences(text):
    text = re.sub(r"^```.*?^```", "\n\n", text, flags=re.S | re.M)
    for part in re.split(r"\n\s*\n|\n(?=[|#>-]|\d+\. |\* )", text):
        yield from (x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", plain(part)) if x)


def mark(file, sentence):
    return hashlib.sha256(("%s %s" % (file, sentence)).encode()).hexdigest()[:12]


def table(text):
    """-> lines, faults"""
    out, bad = [], []
    for n, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            f = line.split("\t")
            if len(f) != 4 or not all(x.strip() for x in f):
                bad.append("promises.tsv:%d: FILE, the words, the engines, what holds it: four fields with a tab between two" % n)
                continue
            who = ENGINES if f[2] == "all" else tuple(x.strip() for x in f[2].split(","))
            bad += ["promises.tsv:%d: no engine %s" % (n, w) for w in who if w not in ENGINES]
            out.append((n, f[0], plain(f[1]), who, [x.strip() for x in re.split(r",\s+(?=(?:make|go|rule|file|case):)", f[3])]))
    return out, bad


def holds(how, targets, tests, rules, cases, exists):
    kind, _, name = how.partition(":")
    return name in {"make": targets, "go": tests, "rule": rules, "case": cases}[kind] if kind in ("make", "go", "rule", "case") else kind == "file" and exists(name)


def wrong(lines, docs, seen, targets, tests, rules, cases, exists):
    """-> faults, sentences that nobody has looked at [(mark, file, sentence)]"""
    bad, new, known, words = [], [], set(), {f: " ".join(plain(t).split()) for f, t in docs.items()}
    for n, file, says, who, how in lines:
        at = "promises.tsv:%d: " % n
        if file not in docs:
            bad.append(at + "%s is no document of this list" % file)
        elif says not in words[file]:
            bad.append(at + "%s doesn't say this any more: %s" % (file, says[:160]))
        bad += [at + "there is no %s" % h for h in how if not holds(h, targets, tests, rules, cases, exists)]
        for w in who:
            if (file, says, w) in known:
                bad.append(at + "the same promise for %s twice: %s" % (w, says[:100]))
            known.add((file, says, w))
    bad += ["no promise at all for %s" % e for e in ENGINES if not any(e in x[3] for x in lines)]
    marks = set()
    for file, text in docs.items():
        mine = [x[2] for x in lines if x[1] == file]
        for s in sentences(text):
            if file not in OTHERS and WORDS.search(s) and not FOUND.search(s) and mark(file, s) not in marks and not any(m in s or s in m for m in mine):
                marks.add(mark(file, s))
                if mark(file, s) not in seen:
                    new.append((mark(file, s), file, s))
    return bad, new, marks


def self_test():
    docs = {"docs/A.md": "TIE **never** sends a [token](x.md)\nto anybody.  It is quick.\n\nAn answer is the same bytes everywhere."}
    line = "docs/A.md\tnever sends a token to anybody\tall\tmake:test-a, case:a, b and c\n"
    args = ({"test-a"}, set(), set(), {"a, b and c"}, lambda p: False)

    def ask(text, docs=docs, seen=(), args=args):
        lines, bad = table(text)
        more, new, _ = wrong(lines, docs, seen, *args)
        return bad + more, [x[2] for x in new]
    seen = {mark("docs/A.md", "An answer is the same bytes everywhere.")}
    good = [ask(line, seen=seen) == ([], []), ask(line)[1] == ["An answer is the same bytes everywhere."],
            any("doesn't say" in x for x in ask(line.replace("anybody", "strangers"), seen=seen)[0]), any("there is no make:test-b" in x for x in ask(line.replace("test-a", "test-b"), seen=seen)[0]),
            any("there is no case:" in x for x in ask(line, seen=seen, args=args[:3] + (set(),) + args[4:])[0]), any("twice" in x for x in ask(line * 2, seen=seen)[0]),
            any("no engine arm" in x for x in ask(line.replace("all", "arm"), seen=seen)[0]), any("at all for mac" in x for x in ask(line.replace("all", "x86-64"), seen=seen)[0]),
            any("four fields" in x for x in ask(line.replace("\tall", " all"), seen=seen)[0]), any("no document" in x for x in ask(line.replace("A.md", "B.md"), seen=seen)[0])]
    if not all(good):
        sys.exit("promises.py --self-test: planted mistake %s wasn't found" % [i for i, x in enumerate(good) if not x])


def main():
    self_test()
    os.chdir(ROOT)
    docs = {}
    for f in DOCUMENTS + tuple(OTHERS):
        with open(f, encoding="utf-8") as h:
            docs[f] = h.read()
    unsaid = sorted(set(glob.glob("docs/*.md")) - set(DOCUMENTS) - set(OTHERS))
    with open(TABLE, encoding="utf-8") as f:
        lines, bad = table(f.read())
    with open(SEEN, encoding="utf-8") as f:
        seen = {x.split()[0] for x in f if x.strip() and not x.startswith("#")}
    with open(os.path.join(HERE, "cases.txt"), encoding="utf-8") as f:
        cases = {x.split(" | ")[1].strip() for x in f if " | " in x and not x.startswith("#")}
    more, new, marks = wrong(lines, docs, seen, *kinds.there(), cases, os.path.exists)
    bad += more + ["%s: neither in DOCUMENTS nor, with a reason, in OTHERS (promises.py)" % f for f in unsaid]
    if "--seen" in sys.argv:
        with open(SEEN, "w", encoding="utf-8") as f:
            f.write("# Sentences with a word of promises.py's WORDS that say how something works, or repeat a promise of promises.tsv: each was looked at\n"
                    "# (promises.py --seen writes this).  The first field is made of the file's name and the sentence.\n")
            f.writelines(sorted({"%s %s\n" % (mark(d, s), d) for d in docs for s in sentences(docs[d]) if mark(d, s) in marks}, key=lambda x: x.split()[::-1]))
        new = []
    for b in bad:
        print("FAIL  " + b)
    for _, file, s in new if "--new" in sys.argv else new[:20]:
        print("FAIL  %s: a promise that nobody has looked at: %s" % (file, s[:300]))
    print("promises: %d lines, %d documents, %d sentences looked at, %d wrong, %d new" % (len(lines), len(DOCUMENTS), len(marks) - len(new), len(bad), len(new)))
    return bool(bad or new)


if __name__ == "__main__":
    sys.exit(main())
