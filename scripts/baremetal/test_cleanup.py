#!/usr/bin/env python3
"""test_cleanup.py -- the cloud test rigs delete what they made and nothing else, and take a model file's name as a name: the scripts
here (EC2), in azure/, gcp/, ../quality and ../load against stand-ins for aws, az and gcloud that keep what exists in a file. No cloud.
Run by scripts/dist/test.sh (make test-dist)."""
import csv
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = '''#!/usr/bin/env python3
import json, os, sys
F = os.environ["CLOUD"]; s = json.load(open(F)); a = sys.argv[1:]; all = " ".join(a)
s["calls"].append(os.path.basename(sys.argv[0]) + " " + all)
def save(): json.dump(s, open(F, "w"))
def end(text="", rc=0):
    save()
    if text: print(text, file=sys.stderr if rc else sys.stdout)
    sys.exit(rc)
def opt(*n): return next((a[i + 1] for i, x in enumerate(a) if x in n and i + 1 < len(a)), "")
for text, rc, says in s["say"]:
    if text in all: end(says, rc)
g = s["things"]
if sys.argv[0].endswith("aws"):
    n = opt("--instance-ids", "--volume-id", "--group-id", "--image-id", "--image-ids", "--snapshot-id")
    if a[1] == "describe-images": end("snap-1\\tsnap-2") if n in g else end("(InvalidAMIID.Unavailable)", 254)
    if a[1].split("-")[0] in ("terminate", "delete", "deregister"):
        if n not in g: end("An error occurred (Invalid.NotFound)".replace("Invalid.", "InvalidThing.") + " when calling it", 254)
        del g[n]
    end()
if sys.argv[0].endswith("az"):
    n = opt("--name", "-n")
    if a[:2] == ["group", "exists"]: end("true" if n in g else "false")
    if a[:2] == ["group", "show"]: end("\\t".join(g[n].get(k, "") for k in ("purpose", "run")) if n in g else "no group", 0 if n in g else 3)
    if a[:2] == ["group", "create"]:        # one that is there is taken, with new tags
        i = a.index("--tags") + 1; t = {}
        while i < len(a) and not a[i].startswith("-"): k, _, v = a[i].partition("="); t[k] = v; i += 1
        g[n] = t; end()
    if a[:2] == ["group", "delete"]: g.pop(n); end()
    if a[:3] == ["storage", "account", "keys"]: end("key")
    end()
kind = {"instances": "instance", "images": "image", "firewall-rules": "firewall", "buckets": "bucket"}.get(a[1], "object")
if kind == "object":
    n = a[-1] if a[1] in ("cp", "rm") else a[3]
    if a[1] == "cp": g["object " + n] = {}; end()
    if a[1] == "rm":
        r = [k for k in g if k == "object " + n or "-r" in a and k.startswith("object " + n)]
        for k in r: del g[k]
        end("" if r else "not found", 0 if r else 1)
    end(rc=0 if "object " + n in g else 1)
n = kind + " " + a[3].replace("gs://", "") if len(a) > 3 else ""
if a[2] == "create":
    if n in g: end("already exists", 1)
    g[n] = {}; end()
if n not in g: end("ERROR: The resource '%s' was not found" % n, 1)
if a[2] == "delete":
    if kind == "bucket" and any(k.startswith("object gs://" + n[7:] + "/") for k in g): end("not empty", 1)
    del g[n]
end("x")
'''


class Rig(unittest.TestCase):
    cloud, env = "", {}

    def setUp(self):
        self.t = tempfile.mkdtemp(prefix="rig-test")
        self.addCleanup(shutil.rmtree, self.t)
        os.makedirs(self.t + "/bin")
        for n in ("aws", "az", "gcloud"):
            with open(self.t + "/bin/" + n, "w") as f:
                f.write(FAKE)
            os.chmod(self.t + "/bin/" + n, 0o755)
        self.put({"things": {}, "say": [], "calls": []})

    def rig(self, name):
        """a copy of the rig, as on another person's computer"""
        d = "%s/%s/scripts/baremetal/%s" % (self.t, name, self.cloud)
        shutil.copytree(os.path.join(HERE, self.cloud), d, ignore=shutil.ignore_patterns(".state*", "out*", "config.local.sh"))
        for f in ("rig.sh", "rig.py"):
            if not os.path.exists("%s/%s/scripts/baremetal/%s" % (self.t, name, f)):
                shutil.copy(os.path.join(HERE, f), "%s/%s/scripts/baremetal/" % (self.t, name))
        os.makedirs(d + "/out")
        os.makedirs(d + "/.state")
        return d

    def put(self, s):
        with open(self.t + "/cloud", "w") as f:
            json.dump(s, f)

    def get(self):
        with open(self.t + "/cloud") as f:
            return json.load(f)

    def change(self, **k):
        self.put(dict(self.get(), **k))

    def things(self):
        return sorted(self.get()["things"])

    def deleted(self):
        return [c for c in self.get()["calls"] if " delete" in c or " rm " in c]

    def run_(self, d, script, *a, ok=True, **env):
        e = dict(os.environ, PATH=self.t + "/bin:" + os.environ["PATH"], CLOUD=self.t + "/cloud", **self.env, **env)
        p = subprocess.run(["sh", d + "/" + script, *a], env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p.stdout + p.stderr


class Amazon(Rig):
    env = {"BUCKET": "b", "LAUNCH": "false", "SG_TRIES": "0"}
    IDS = {"instance": "i-1", "volume": "vol-1", "sg": "sg-1", "linux-ami": "ami-2", "ami": "ami-1", "snapshot": "snap-9"}
    MADE = {i: {} for i in list(IDS.values()) + ["snap-1", "snap-2"]}
    OTHERS = {i: {} for i in ("i-7", "vol-7", "sg-7", "ami-7", "snap-7")}

    def written(self, d):
        return sorted(f for f in os.listdir(d + "/.state") if f != "run")

    def up(self):
        d = self.rig("one")
        for k, v in self.IDS.items():
            with open(d + "/.state/" + k, "w") as f:
                f.write(v + "\n")
        self.change(things={**self.MADE, **self.OTHERS})
        return d

    def test_what_is_written_down(self):
        d = self.up()
        self.run_(d, "6-cleanup.sh")
        self.assertEqual((self.things(), self.written(d)), (sorted(self.OTHERS), []))
        self.run_(d, "6-cleanup.sh")

    def test_what_may_still_be_there_stays_written_down(self):
        d = self.up()
        self.change(say=[["ec2", 255, "Token has expired and refresh failed"]])
        self.assertIn("AWS does not say so", self.run_(d, "6-cleanup.sh", ok=False))
        self.assertEqual(self.written(d), sorted(self.IDS))
        self.change(say=[["delete-snapshot --snapshot-id snap-2", 255, "no connection"]])
        self.run_(d, "6-cleanup.sh", ok=False)
        self.assertEqual(self.written(d), ["linux-snapshots"])
        self.change(say=[])
        self.run_(d, "6-cleanup.sh")
        self.assertEqual((self.things(), self.written(d)), (sorted(self.OTHERS), []))


class Azure(Rig):
    cloud, env = "azure", {"SUBSCRIPTION": "s"}

    def up(self, name, **k):
        d = self.rig(name)
        with open(d + "/.state/run", "w") as f:
            f.write("r1\n")
        with open(d + "/out/disk.vhd", "w") as f:
            f.write("x")
        return d, self.run_(d, "2-upload.sh", **k)

    def test_its_own_group(self):
        d, _ = self.up("one")
        (g,) = self.things()
        self.assertRegex(g, "^llm-asm-baremetal-[0-9a-f]{16}$")
        self.run_(d, "2-upload.sh")         # again: the same one
        self.assertEqual(self.things(), [g])
        self.run_(d, "6-cleanup.sh")
        self.assertEqual(self.things(), [])
        self.assertIn("nothing to delete", self.run_(d, "6-cleanup.sh"))

    def test_two_runs(self):
        a, _ = self.up("one", RG="same")
        first = self.things()
        b, _ = self.up("two", RG="same")
        self.assertEqual(len(self.things()), 2)
        self.run_(b, "6-cleanup.sh")
        self.assertEqual(self.things(), first)

    def test_a_group_that_was_there(self):
        self.change(things={"llm-asm-baremetal": {"purpose": "llm-asm-baremetal"}, "NetworkWatcherRG": {}})
        d = self.rig("one")
        self.run_(d, "6-cleanup.sh")        # nothing was made here
        self.assertEqual(self.deleted(), [])
        d, _ = self.up("two")
        self.run_(d, "6-cleanup.sh")
        self.assertEqual(self.things(), ["NetworkWatcherRG", "llm-asm-baremetal"])

    def test_no_clear_answer_makes_and_deletes_nothing(self):
        for says in ([1, "ERROR: Please run 'az login'"], [0, ""], [0, "maybe"]):
            self.put({"things": {}, "say": [["group exists"] + says], "calls": []})
            d = self.rig("up%d%s" % (says[0], says[1][:3]))
            for f in ("run", "../out/disk.vhd"):
                with open(d + "/.state/" + f, "w") as h:
                    h.write("r1\n")
            self.run_(d, "2-upload.sh", ok=False)
            self.assertFalse([c for c in self.get()["calls"] if "create" in c])
        self.put({"things": {}, "say": [], "calls": []})
        d, _ = self.up("one")
        g = self.things()
        for call, *says in (["group exists", 1, "no login"], ["group exists", 0, ""], ["group show", 1, "no login"], ["group show", 0, ""]):
            self.change(say=[[call] + says])
            self.assertIn("nothing deleted", self.run_(d, "6-cleanup.sh", ok=False))
            self.assertEqual((self.things(), self.deleted()), (g, []))
        self.change(say=[], things={g[0]: {"purpose": "llm-asm-baremetal", "run": "another"}})
        self.assertIn("not this run's", self.run_(d, "6-cleanup.sh", ok=False))
        self.assertEqual(self.deleted(), [])


class Google(Rig):
    cloud, env = "gcp", {"PROJECT": "p", "MAX_RUN": ""}
    OTHERS = {"instance llm-asm-bm-20260101-000000-t": {}, "firewall llm-asm-bm-20260101-000000": {}, "image llm-asm-bm-20260101-000000": {},
              "instance llm-asm-bm-facts-c4a-standard-1": {}}

    def up(self, name):
        d = self.rig(name)
        with open(self.t + "/disk", "wb") as f:
            f.write(bytes(1 << 20))
        with open(d + "/pack.py", "w") as f:
            f.write("import sys, shutil; shutil.copyfile(*sys.argv[1:3])")
        self.run_(d, "1-prebuilt.sh", self.t + "/disk", TOKEN="t")
        self.run_(d, "3-launch.sh", "c4a-standard-4")
        return d

    def test_other_runs_stay(self):
        self.change(things=dict(self.OTHERS))
        a = self.up("one")
        first = self.things()
        b = self.up("two")
        self.assertEqual(len(self.things()), len(first) + 4)       # its image, instance, firewall rule and upload
        self.run_(b, "6-cleanup.sh")
        self.assertEqual(self.things(), first)
        self.run_(a, "6-cleanup.sh")
        self.assertEqual(self.things(), sorted(self.OTHERS))       # and the bucket that it had made

    def test_a_bucket_with_something_of_somebody_elses(self):
        a = self.up("one")
        s = self.get()
        s["things"]["object gs://llm-asm-bm-p/theirs"] = {}
        self.put(s)
        self.run_(a, "6-cleanup.sh")
        self.assertEqual(self.things(), ["bucket llm-asm-bm-p", "object gs://llm-asm-bm-p/theirs"])

    def test_what_may_still_be_there_stays_written_down(self):
        d = self.up("one")
        self.change(say=[["compute", 1, "ERROR: (gcloud) There was a problem refreshing your current auth tokens"]])
        self.assertIn("does not say so", self.run_(d, "6-cleanup.sh", ok=False))
        self.change(say=[])
        self.run_(d, "6-cleanup.sh")
        self.assertEqual(self.things(), [])


BAD = "a b$(touch PWNED)`touch PWNED`;touch PWNED;'\"|&#,:.asmbin"        # a file may be called that


class Names(Rig):
    """a model file's name is data to the shell, make, sed and docker"""

    def model(self):
        os.makedirs(self.t + "/m", exist_ok=True)
        p = self.t + "/m/" + BAD
        with open(p, "w") as f:
            f.write("the model")
        return p

    def tool(self, name, text):
        with open(self.t + "/bin/" + name, "w") as f:
            f.write(text)
        os.chmod(self.t + "/bin/" + name, 0o755)

    def unharmed(self):
        found = [os.path.join(d, "PWNED") for d, _, fs in os.walk(self.t) if "PWNED" in fs]
        self.assertEqual(found + [p for p in ("PWNED", os.path.join(HERE, "PWNED")) if os.path.exists(p)], [])

    # make: what it is given as MODEL, read as make reads a command line's variable ($ is make's own there)
    MAKE = """#!/bin/sh
for a; do case $a in MODEL=*) M=${a#MODEL=} ;; esac; done
case $M in *'$'*) echo "make expands $M" >&2; exit 1 ;; esac
[ "$1" != -C ] || cd "$2"
[ -z "$M" ] || cat "$M" > "$SEEN"
mkdir -p build/a64/bm/asmllm-fast build/x86/bm/asmllm build/a64/fast
echo disk > build/a64/bm/asmllm-fast/disk.img; echo disk > build/x86/bm/asmllm/disk.img
printf '#!/bin/sh\\ncat "$2"\\n' > build/a64/fast/asm-llm; chmod +x build/a64/fast/asm-llm
"""

    def test_builds(self):
        self.tool("make", self.MAKE)
        self.tool("git", "#!/bin/sh\necho 0123456\n")
        self.tool("docker", "#!/usr/bin/env python3\nimport json, os, sys\njson.dump(sys.argv, open(os.environ['SEEN'], 'w'))\n")
        seen = self.t + "/seen"
        for self.cloud, script, env, archs in (("gcp", "1-prebuilt.sh", {"PROJECT": "p"}, ("arm64", "x86_64")),
                                               ("azure", "1-make-vhd.sh", {"SUBSCRIPTION": "s"}, ("arm64", "x64"))):
            for arch in archs:
                d = self.rig(self.cloud + arch)
                for f in ("pack.py", "vhd.py"):
                    with open(d + "/" + f, "w") as h:
                        h.write("import sys; open(sys.argv[2], 'w').write('packed')")
                env = dict(env, ARCH=arch, MODEL=self.model(), SEEN=seen)
                self.run_(d, script, BUILD="make", **env)
                self.unharmed()
                with open(seen) as f:
                    self.assertEqual(f.read(), "the model")
                if (self.cloud, arch) == ("gcp", "arm64"):
                    with open(d + "/out/expected.txt") as f:
                        self.assertEqual(f.read(), "the model")
                if os.path.exists(d + "/.state/image"):
                    os.unlink(d + "/.state/image")
                self.run_(d, script, BUILD="docker", **env)         # (builds nothing: what make left is there to be packed)
                self.unharmed()
                with open(seen) as f:
                    a = json.load(f)
                self.assertEqual(next(csv.reader([a[a.index("--mount") + 1]])),
                                 ["type=bind", "source=" + self.model(), "target=/model.asmbin", "readonly"])
                self.assertIn("MODEL=/model.asmbin", a[-1])
                self.assertNotIn("PWNED", a[-1])

    def script_says(self, path, *names):
        """what the settings of a filled-in user data script are when a shell reads it: its assignments and its copies from the bucket"""
        with open(path) as f:
            text = f.read()
        lines = [x for x in text.splitlines() if x.startswith(("RUN=", "PROMPT=", "S3=", "GS=", "export MODELS=")) or
                 (" cp " in x and "status" not in x and "log" not in x and "()" not in x and "||" not in x and x.startswith(("aws", "gscp")))]
        self.tool("aws", '#!/bin/sh\nprintf "%s\\n" "$@"\n')
        p = subprocess.run(["bash", "-c", "gscp() { printf '%s\\n' \"$@\"; }\n" + "\n".join(lines) + "\nprintf '%s\\n' \"${MODELS:-}\""], cwd=self.t,
                           env=dict(os.environ, PATH=self.t + "/bin:" + os.environ["PATH"]), capture_output=True, text=True)
        self.unharmed()
        for n in names:
            self.assertIn(n, p.stdout.splitlines(), p.stderr)
        self.assertEqual(subprocess.run(["bash", "-n", path], capture_output=True).returncode, 0)

    def test_user_data(self):
        aws = {"BUCKET": "b", "LAUNCH": "false"}
        self.cloud = ""
        d = self.rig("one")
        with open(d + "/.state/run", "w") as f:
            f.write("r1\n")
        for script, out in (("2-make-ami.sh", "helper-userdata.sh"), ("8-linux-baseline.sh", "linux-userdata.sh")):
            self.run_(d, script, "c7g.large", ok=False, MODEL_KEY="in/" + BAD, MYIP="192.0.2.1", PROMPT="It's $(touch PWNED)", **aws)
            self.script_says(d + "/out/" + out, "s3://b/in/" + BAD)
        with open(d + "/out/linux-userdata.sh") as f:
            self.assertIn(shlex.quote(BAD[:-7]), f.read())      # the name that the server gets
        self.tool("git", "#!/bin/sh\necho 0123456\n")
        for part, env in (("quality", {"MODELS": BAD}), ("load", {"MODEL": BAD, "BIN_DIR": self.t + "/bin"})):
            q = self.t + "/one/scripts/" + part
            shutil.copytree(os.path.join(HERE, "..", part), q, ignore=shutil.ignore_patterns(".state*", "out*", "config.local.sh"))
            for f in ("server", "loadgen"):
                self.tool(f, "")
            self.tool("aws", "#!/bin/sh\n")
            self.run_(q, "1-run.sh", ok=False, **env, **aws)
            (run,) = os.listdir(q + "/out")
            self.script_says(q + "/out/%s/userdata.sh" % run, BAD if part == "quality" else "s3://b/in/" + BAD)

    def test_a_line_break_is_no_name(self):
        self.cloud = ""
        d = self.rig("one")
        for k in ("MODEL_KEY", "MODEL_NAME"):
            self.assertIn("control character", self.run_(d, "1-upload-source.sh", ok=False, BUCKET="b", LAUNCH="false", **{k: "in/x\ntoken=\ny"}))
        self.assertEqual(self.get()["calls"], [])


if __name__ == "__main__":
    unittest.main()
