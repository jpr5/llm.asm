"""tie finds a machine, an image, a disk or a firewall rule in a cloud by its name, its tags or its labels.  Others in the same account can give those, too,
to something of their own or of a third person's.  Then a token goes to the wrong machine, or tie stop deletes what isn't the user's.

So each function that asks a cloud by a name or a mark, or reads one out of its answer, has its reason in by_mark.txt, and how often it does.
A mark may find a thing.  What decides is something else, and the reason begins with it:

  id:       the id that the cloud gave when the thing was made for us, which this computer has kept
  settled:  what the cloud settles when a thing is made and lets nobody change: the number of a launch, a security group's or a network's description,
            the network that something is in, a resource group's name, the account that an image is in
  refuses:  what is found so is only a reason to stop
  shown:    it's only told to the user, and nothing is sent, opened or deleted for it"""
import re

from base import planted, rule

MARK = re.compile(r"""\.(?:Tags|Labels|GroupName|Description)\b(?!\s*=[^=])|(?<!\.)\bmarked\(|"--(?:filters?|tag|owners?)["=]|"(?:describe|show|exists|get-[\w-]+)",.*\bs\.Name\b""")
FUNCTION = re.compile(r"func (?:\((?:\w+ )?\*?(\w+)\) )?(\w+)")


@rule("known-by-name", "what in a cloud is taken for ours by a name, a tag or a label has to be known by something that nobody else can give it",
      r"^server/(internal/(start|imagebuild)|cmd/tie)/(?!.*_test\.go$)[^/]*\.go$", exact=True,
      holds=lambda path, name, why, tree: None if re.match(r"(id|settled|refuses|shown): \w", why) else "the reason begins with id:, settled:, refuses: or shown:")
def by_mark(path, text):
    name = "-"
    for number, line in enumerate(text.split("\n"), 1):
        m = FUNCTION.match(line)
        if m:
            name = (m[1] + "." if m[1] else "") + m[2]
        elif MARK.search(re.sub(r"(^|\s)//.*", "", line)):
            yield number, name


planted("by-mark", "server/internal/start/x.go", [
    'func (aws) find() {\n\tr.JSON(ctx, &d, "aws", "ec2", "describe-instances", "--filters", "Name=tag:x,Values=y")\n}\n',
    'func (w aws) mine() {\n\tif i.Tags.of(RunTag) == s.Run {\n}\n',
    'func (g google) address() {\n\tr.JSON(ctx, &i, "gcloud", "compute", "instances", "describe", s.Name)\n}\n',
    'func left() {\n\tif v.Labels[Tag] == s.Name {\n}\n',
    'func left() {\n\tname, run := marked(f.Text)\n}\n'],
    'func (w aws) mine() {\n\t// by its .Tags alone\n\tif i.InstanceID == s.Instance {\n\t\tr.JSON(ctx, &d, "aws", "ec2", "describe-instances", "--instance-ids", s.Instance)\n\t}\n}\n')
