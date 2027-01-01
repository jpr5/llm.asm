"""Our scripts and workflows find an image, a machine or a disk in a cloud by its name, a tag, a label or its description.  Whoever may make or mark things
in the account can give those to something else, and a release then publishes, starts or deletes that.  It is by_mark.py's kind, in shell and Python.

Each function that asks so has its reason in script_by_mark.txt, and how often it does ("-": outside of any function; a workflow's by its job's step is
not told apart).  A reason begins with what decides instead:

  id:       the id that the cloud gave when the thing was made, which the script has kept, or got from the command that made it
  settled:  what the cloud settles when a thing is made and lets nobody change
  refuses:  what is found so is only a reason to stop
  shown:    it's only printed, and nothing is made, started, published or deleted for it
  public:   it's a maker's own published name (a system's image in its maker's account), which is what is wanted"""
import ast
import re

import shell
from base import planted, rule

ASKS = re.compile(r"""(?:Name=(?:tag|name|group-name|tag-key|description)\b|(?:^|\s)--filters?[= ]|(?:^|\s)--tag[= ]\S*=\S*.*\bquery\b|\bDescription\b.*(?:describe-)|(?:describe-\S+.*\bDescription\b)"""
                  r"""|\bcompute\s+\S+(?:\s+\S+)?\s+describe\s+"?\$|\b(?:sig|vm|image|group|disk)\b[^|]*\s(?:show|list|exists)\s|value\([^)]*(?:labels|description))""")
CLOUD = re.compile(r"^(?:aws|gcloud|az)$")
SAYS = {"echo", "printf", "say", "die", "check", "note", "warn", "md"}


def tool(c):
    """is it a cloud's own program, also behind run, cap NAME, retry or a function of ours?"""
    return any(CLOUD.match(shell.plain(w)) for w in c.words[:4]) and c.name not in SAYS


@rule("known-by-name", "what a script finds in a cloud by a name, a tag or a description has to be known by something that nobody else can give it",
      r"^(scripts|docker|deploy|\.github)/(?!.*(?:test_[^/]*|[^/]*_test|tests?)\.(?:sh|py)$)(?!site/).*(\.sh|\.py|\.yml|/tie-import)$", exact=True,
      holds=lambda path, name, why, tree: None if re.match(r"(id|settled|refuses|shown|public): \w", why) else "the reason begins with id:, settled:, refuses:, shown: or public:")
def script_by_mark(path, text):
    if path.endswith(".py"):
        try:
            parsed = ast.parse(text)
        except SyntaxError:
            return
        inside = [(f.lineno, f.end_lineno, f.name) for f in ast.walk(parsed) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for call in ast.walk(parsed):
            if isinstance(call, ast.Call):
                words = " ".join(n.value for a in call.args + [k.value for k in call.keywords] for n in ast.walk(a) if isinstance(n, ast.Constant) and isinstance(n.value, str))
                if re.search(r"\b(?:describe-|compute\b|\bec2\b|\baz\b|\bsig\b)", words) and ASKS.search(words):
                    yield call.lineno, max((s, n) for s, e, n in inside + [(0, 10**9, "-")] if s <= call.lineno <= e)[1]
        return
    for commands, _ in shell.scripts(path, text):
        for c in commands:
            if tool(c) and ASKS.search(" ".join(shell.plain(w) for w in c.words)):
                yield c.line, c.function or "-"


planted("script-by-mark", "scripts/dist/x.sh", [
    'aws ec2 describe-images --owners self --filters "Name=name,Values=$NAME" --query "Images[0].ImageId"\n',
    'find() {\n\tID=$(gcloud compute images describe "$NAME" --format="value(status,description)")\n}\n',
    'have() {\n\tcap L aws ec2 describe-instances --filters "Name=tag:run,Values=$RUN"\n}\n'],
    'ID=$(aws ec2 register-image --name "$NAME" --query ImageId --output text)\naws ec2 describe-images --image-ids "$ID" --query "Images[0].State"\necho "aws ec2 describe-images --filters Name=name,Values=x"\n')
