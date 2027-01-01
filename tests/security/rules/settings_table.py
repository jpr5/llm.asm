"""Every setting that somebody can give TIE begins with TIE_, and all of them are in one table: server/internal/settings/settings.tsv.

  settings-table   a program that asks the environment for a name that isn't in the table: in Go by os.Getenv and its like, whatever the name (what
                   another program defines, HOME or AWS_REGION, may be asked for so), or by settings.Get with a name that the table hasn't got; in an
                   engine or an image by the text of the name; in the scripts that a user starts by $TIE_X
  settings-cfg     a key of LLM.CFG that isn't the name of a setting in small letters, without TIE_: in the images' own lists of keys, in what
                   writes such a file, and in a document
  settings-bare    a setting of the server without TIE_ in front, in a program, a script, a test or a document: nobody reads it"""
import functools
import re

from base import lines, matching, planted, rule

TABLE = r"^server/internal/settings/settings\.tsv$"
THEIRS = re.compile(r"(PATH|HOME|TMPDIR|CUDA_VISIBLE_DEVICES|DOCKER_CONFIG|REGISTRY_AUTH_FILE|SSL_CERT_FILE|GOMEMLIMIT|SOURCE_DATE_EPOCH|(XDG|AWS|HF|GH|GITHUB)_[A-Z_]+|TIE_TEST_[A-Z_]+)$")
GO = re.compile(r"\bos\.(?:Getenv|LookupEnv|Setenv|Unsetenv)\(\s*(\"(\w+)\")?")
ASKS = re.compile(r"\bsettings\.(?:Get|Lookup|Set)\(\"(\w+)\"|\b(?:env|setting|envTrue|envFalse)\(\"(TIE_\w+)\"")
TEXT = re.compile(r"(?:\bdb|\.asci[iz]+)\s+[\"'`](TIE_[A-Z0-9_]+)=?[\"'`]")
SHELL = re.compile(r"\$\{?(TIE_[A-Z0-9_]+)")
SHORT = {"THREADS", "SPLIT", "SLOTS", "WORKERS", "LISTEN"}      # words that are other things, too: only where they are given to a program
# where the words are a tool's own, a macro's or a constant's
OWN = (r"00-engine/|0[123]-|rock-4d/|CHANGELOG\.md$|docs/archive/|gpu/spark/words\.py$|scripts/(own_port|asm_split_test)\.py$|scripts/(verify_\w+|bench_\w+|test_frames_cpu)\.sh$"
       r"|scripts/(quality|baremetal|ci/jobs)/|scripts/bench/reproduce\.sh$|scripts/load/bbatch\.sh$|scripts/dist/(share-aws\.py|receipt-cfg\.sh)$|scripts/gpu/bm\.sh$|tests/security/rules/(settings_table|two_loaders)\.")


@functools.lru_cache(maxsize=4)
def read(files):
    return {f[0]: f[1].split(",") for _, t in files for f in (l.split("\t") for l in t.split("\n")) if len(f) == 3 and f[0].startswith("TIE_")}


def table():
    return read(matching(TABLE))


@rule("a setting of nobody's", "a program asks for a setting that server/internal/settings/settings.tsv hasn't got, or past the one reader of it",
      r"^(server/(?!internal/settings/).*\.go|(x86|aarch64|shared|gpu)/.*\.(asm|inc|s)|docker/import/tie-import|scripts/metal/tie-serve|scripts/baremetal/(\w+/)?config\.sh)$")
def settings_table(path, text):
    names = table()
    if path.endswith(".go"):
        for number, line in lines(text, GO.pattern + "|" + ASKS.pattern, "//"):
            line = line.split(" // ")[0]
            if any(not m[1] or not THEIRS.match(m[2]) for m in GO.finditer(line)) or any((m[1] or m[2]) not in names for m in ASKS.finditer(line)):
                yield number, line
        return
    for number, line in lines(text, "TIE_", "#"):
        if any(m[1] not in names for m in (TEXT if path.endswith((".asm", ".inc", ".s")) else SHELL).finditer(line)):
            yield number, line


KEYS = re.compile(r"^cfg_keys:.*?\n\s+(?:\.byte|db)\s+0\n", re.M | re.S)
KEY = re.compile(r"(?:\bdb|\.asciz)\s+\"(\w+)\"")
WRITES = re.compile(r"\bmode=(?:server|console|%s)\\n")
WRITTEN = re.compile(r"\\n([a-z]\w*)=")
SAYS = re.compile(r"`([a-z]\w*)=[^`]*`|\b([a-z]\w*)= (?:in|of) LLM\.CFG")


@rule("a setting of nobody's", "a key of LLM.CFG that server/internal/settings/settings.tsv hasn't got",
      r"^(?!00-engine/|0[123]-|rock-4d/|CHANGELOG\.md$|docs/archive/|gpu/upstream/|tests/security/rules/settings_table\.).*(\.(go|py|sh|yml|md|asm|inc|s|c)|Makefile)$", tests=True, docs=True)
def settings_cfg(path, text):
    if "LLM.CFG" not in text and "mode=" not in text:
        return
    keys = {n[4:].lower() for n, who in table().items() if "cfg" in who}
    m = KEYS.search(text) if keys and re.search(r"/platform/cfg\.(asm|s)$", path) else None
    for number, line in enumerate(text.split("\n") if keys else (), 1):
        said = [k for k in KEY.findall(line)] if m and text.count("\n", 0, m.start()) < number <= text.count("\n", 0, m.end()) else []
        if WRITES.search(line):
            said += WRITTEN.findall(line)
        if "LLM.CFG" in line:
            said += [a or b for a, b in SAYS.findall(line)]
        if set(said) - keys:
            yield number, line.strip()


@functools.lru_cache(maxsize=4)
def bare(names):
    long = "|".join(sorted((n for n in names if n not in SHORT), key=len, reverse=True))
    short = "|".join(sorted(n for n in names if n in SHORT))
    return re.compile(r"(?:(?<![\w@])|(?<=\\[nt]))(?:(?:%s)(?![\w@])|(?:%s)(?=[=`]|\"\s*:)(?!=[=(]))" % (long or "$^", short or "$^"))


@rule("a setting of nobody's", "a setting without TIE_ in front of it, which nothing reads",
      r"^(?!%s).*(\.(go|py|sh|yml|yaml|tpl|rb|md|json)|Dockerfile|/tie-(import|serve))$" % OWN, tests=True, docs=True)
def settings_bare(path, text):
    names = frozenset(n[4:] for n, who in table().items() if "server" in who and ("_" in n[4:] or n[4:] in SHORT))      # (another single word is many things)
    if names:
        for number, line in enumerate(text.split("\n"), 1):
            if bare(names).search(line):
                yield number, line.strip()


T = "server/internal/settings/settings.tsv"
ROW = "TIE_SLOTS\tserver\tx\nTIE_API_KEY\tserver,image\tx\n"
planted("settings-table", T, [{T: ROW, "server/x.go": '\tv := os.Getenv("SLOTS")\n'}, {T: ROW, "server/x.go": '\tv := os.Getenv("TIE_SLOTS")\n'}, {T: ROW, "server/x.go": '\tif v, ok := os.LookupEnv(name); ok {\n'},
                              {T: ROW, "server/x.go": '\tv := settings.Get("TIE_SLOT")\n'}, {T: ROW, "x86/x.asm": 's_new: db "TIE_NEW=", 0\n'}, {T: ROW, "aarch64/x.s": 's_new: .asciz "TIE_NEW"\n'},
                              {T: ROW, "docker/import/tie-import": "V=${TIE_NEW:-}\n"}],
        {T: ROW, "server/x.go": '\tv, h := settings.Get("TIE_SLOTS"), os.Getenv("HOME")\n\t// os.Getenv("SLOTS")\n', "x86/x.asm": 's_key: db "TIE_API_KEY="\n'})
planted("settings-bare", T, [{T: ROW, "docs/X.md": "    docker run -e API_KEY=x IMAGE\n"}, {T: ROW, "scripts/x.sh": "SLOTS=4 build/server/server\n"}, {T: ROW, "gpu/x_test.py": 'env = {"SLOTS": "1"}\n'},
                             {T: ROW, "docs/X.md": "`SLOTS` says how many\n"}, {T: ROW, "deploy/x.yaml": "  - name: API_KEY\n"}, {T: ROW, "scripts/y.sh": "printf 'a\\nAPI_KEY=x'\n"}],
        {T: ROW, "docs/X.md": "`TIE_API_KEY` and 4 SLOTS\n", "scripts/x.py": "SLOTS = 63\nif SLOTS == 63: pass\n"})
CFG = "TIE_CTX_LEN\tserver,cfg\tx\nTIE_MODE\tcfg\tx\nTIE_SLOTS\tserver\tx\n"
planted("settings-cfg", T, [{T: CFG, "x86/baremetal/platform/cfg.asm": '; mode=\ncfg_keys:\n    db      "mode", 0\n    db      "ctx", 0\n    db      0\n'},
                            {T: CFG, "aarch64/baremetal/platform/cfg.s": '// mode=\ncfg_keys:\n        .asciz  "slots"\n        .byte   0\n'}, {T: CFG, "x_test.py": 'cfg = "mode=server\\nctx=5\\n"\n'},
                            {T: CFG, "docs/X.md": "`ctx=N` in `LLM.CFG`\n"}, {T: CFG, "x86/x.asm": 's_no: db "error: ctx= in LLM.CFG", 0\n'}],
        {T: CFG, "x86/baremetal/platform/cfg.asm": '; mode=\ncfg_keys:\n    db      "mode", 0\n    db      "ctx_len", 0\n    db      0\ns_a:  db "server", 0\n', "x_test.py": 'cfg = "mode=server\\nctx_len=5\\n"\n',
         "docs/X.md": "`ctx_len=N` in `LLM.CFG`\nelsewhere `n=5`\n"})
