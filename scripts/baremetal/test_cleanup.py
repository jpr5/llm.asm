#!/usr/bin/env python3
"""test_cleanup.py -- the cloud test rigs delete what they made and nothing else, take a model file's name as a name, and give the
image's token to the image alone: the scripts here (EC2), in azure/, gcp/, ../quality and ../load against stand-ins for aws, az and gcloud
that keep what exists in a file, and a server on this computer. No cloud. Run by scripts/dist/test.sh (make test-dist)."""
import base64
import csv
import gzip
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from own_port import free_port                 # noqa: E402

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
if "get-serial-port-output" in a or "get-boot-log" in a: end(s.get("console", ""))
if "start-iap-tunnel" in a:
    save(); os.execv(sys.executable, [sys.executable, os.environ["SERVER"], opt("--local-host-port").split(":")[1]] + s.get("tls", []))
if "get-instance-view" in a: end("" if "--query" in a else '{"instanceView": {"statuses": [{"code": "PowerState/running"}]}}')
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
    if a[:2] == ["vm", "list"]: end(str(s.get("vms", 0)))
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
if "natIP" in all: end(s.get("ip", ""))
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
        for f in ("rig.sh", "rig.py", "../clock.sh"):
            if not os.path.exists("%s/%s/scripts/baremetal/%s" % (self.t, name, f)):
                shutil.copy(os.path.join(HERE, f), "%s/%s/scripts/baremetal/%s" % (self.t, name, f))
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
        if ok is not None:
            self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p.stdout + p.stderr


class Amazon(Rig):
    env = {"TIE_BUCKET": "b", "TIE_LAUNCH": "false", "TIE_SG_TRIES": "0", "BUCKET": "b", "LAUNCH": "false"}      # (the last two: scripts/quality and scripts/load)
    IDS = {"instance": "i-1", "volume": "vol-1", "sg": "sg-1", "linux-ami": "ami-2", "ami": "ami-1", "snapshot": "snap-9"}
    MADE = {i: {} for i in list(IDS.values()) + ["snap-1", "snap-2"]}
    OTHERS = {i: {} for i in ("i-7", "vol-7", "sg-7", "ami-7", "snap-7")}

    def written(self, d):
        return sorted(f for f in os.listdir(d + "/.state") if f not in ("run", "place"))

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

    def test_an_instance_that_has_not_ended(self):
        d = self.up()
        self.change(say=[["wait instance-terminated", 255, "Waiter InstanceTerminated failed: Max attempts exceeded"]])
        self.assertIn("AWS does not say so", self.run_(d, "6-cleanup.sh", ok=False))
        self.assertIn("instance", self.written(d))
        self.change(say=[])
        self.run_(d, "6-cleanup.sh")
        self.assertEqual(self.written(d), [])

    def test_another_region(self):
        """there AWS says of everything that it doesn't exist"""
        d = self.up()
        self.run_(d, "3-launch.sh", "c7g.large", ok=False)
        before = len(self.get()["calls"])
        self.assertIn("use the settings of then", self.run_(d, "6-cleanup.sh", ok=False, AWS_REGION="eu-west-1"))
        self.assertEqual((len(self.get()["calls"]), self.written(d)), (before, sorted(self.IDS)))

    def test_nothing_is_written_over(self):
        d = self.up()
        with open(d + "/.state/run", "w") as f:
            f.write("r1\n")
        for script, what in (("2-make-ami.sh", "vol-1"), ("3-launch.sh", "i-1"), ("8-linux-baseline.sh", "ami-2")):
            self.assertIn(what + " of an earlier run", self.run_(d, script, "c7g.large", ok=False))
        self.assertEqual(self.get()["calls"], [])

    def test_the_benchmarks_instance(self):
        self.up()
        for part in ("quality", "load"):
            q = self.t + "/one/scripts/" + part
            shutil.copytree(os.path.join(HERE, "..", part), q, ignore=shutil.ignore_patterns(".state*", "out*", "config.local.sh"))
            os.makedirs(q + "/.state")
            self.change(things={"i-5": {}}, say=[["terminate-instances", 255, "Token has expired"]])
            with open(q + "/.state/instance", "w") as f:
                f.write("i-5\n")
            self.assertIn("AWS does not say so", self.run_(q, "2-cleanup.sh", ok=False))
            self.assertTrue(os.path.exists(q + "/.state/instance"))
            self.change(say=[])
            self.run_(q, "2-cleanup.sh")
            self.assertEqual((self.things(), os.path.exists(q + "/.state/instance")), ([], False))


class Azure(Rig):
    cloud, env = "azure", {"TIE_SUBSCRIPTION": "s"}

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

    def test_a_machine_that_is_still_there(self):
        d, _ = self.up("one")
        with open(d + "/.state/vm", "w") as f:
            f.write("v\n")
        self.change(vms=1)
        self.assertIn("NOT deleted", self.run_(d, "6-cleanup.sh", "--keep-image", ok=False))
        self.assertTrue(os.path.exists(d + "/.state/vm"))
        self.change(vms=0)
        self.run_(d, "6-cleanup.sh", "--keep-image")
        self.assertFalse(os.path.exists(d + "/.state/vm"))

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
    cloud, env = "gcp", {"TIE_GCP_PROJECT": "p", "TIE_MAX_RUN": ""}
    OTHERS = {"instance llm-asm-bm-20260101-000000-t": {}, "firewall llm-asm-bm-20260101-000000": {}, "image llm-asm-bm-20260101-000000": {},
              "instance llm-asm-bm-facts-c4a-standard-1": {}}

    def up(self, name):
        d = self.rig(name)
        with open(self.t + "/disk", "wb") as f:
            f.write(bytes(1 << 20))
        with open(d + "/pack.py", "w") as f:
            f.write("import sys, shutil; shutil.copyfile(*sys.argv[1:3])")
        self.run_(d, "1-prebuilt.sh", self.t + "/disk", TIE_API_KEY="t")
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

    def test_somebody_elses_of_the_same_name(self):
        """is neither used nor deleted"""
        d = self.up("one")
        self.run_(d, "6-cleanup.sh", "--keep-image")
        with open(d + "/.state/run") as f:
            name = "llm-asm-bm-" + f.read().strip()
        theirs = {"instance %s-c4a-standard-4" % name: {}, "firewall " + name: {}}
        for t in theirs:
            s = self.get()
            s["things"][t] = {}
            self.put(s)
            self.assertIn("this run did not make it", self.run_(d, "3-launch.sh", "c4a-standard-4", ok=False))
            self.run_(d, "6-cleanup.sh", "--keep-image")
            self.assertIn(t, self.things())
            s = self.get()
            del s["things"][t]
            self.put(s)
        s = self.get()
        s["things"]["image " + name] = {}
        self.put(s)
        os.unlink(d + "/.state/image")
        self.assertIn("this run did not make it", self.run_(d, "1-prebuilt.sh", self.t + "/disk", ok=False))

    def test_another_zone(self):
        d = self.up("one")
        before = self.things()
        self.assertIn("use the settings of then", self.run_(d, "6-cleanup.sh", ok=False, TIE_ZONE="europe-west4-a"))
        self.assertEqual(self.things(), before)

    def test_the_model_that_was_chosen(self):
        """another file of the same name and length is another object, and the helper takes no other bytes"""
        d = self.rig("one")
        with open(self.t + "/bin/git", "w") as f:
            f.write("#!/bin/sh\necho 0123456\n")
        os.chmod(self.t + "/bin/git", 0o755)
        for text in ("first", "other"):
            with open(self.t + "/m.asmbin", "w") as f:
                f.write(text)
            self.run_(d, "1-upload-source.sh", TIE_MODEL=self.t + "/m.asmbin")
        self.assertEqual(len([t for t in self.things() if "/in/" in t]), 2)
        self.run_(d, "2-make-image.sh", ok=False)
        with open(d + "/out/helper-startup.sh") as f:
            lines = [x for x in f.read().splitlines() if "MODEL_SHA256" in x]
        self.assertEqual(len(lines), 2)
        if shutil.which("sha256sum"):
            for text, rc in (("other", 0), ("first", 1)):
                with open(self.t + "/model.asmbin", "w") as f:
                    f.write(text)
                self.assertEqual(subprocess.run(["bash", "-c", "\n".join(lines)], cwd=self.t, capture_output=True).returncode, rc)

    def test_tables_on_a_console(self):
        """only the tables that are asked for, as files in their folder, and none without an end"""
        d = self.rig("one")

        def blob(name, data):
            return "==== begin %s\r\n%s\r\n==== end %s\r\n" % (name, base64.encodebytes(gzip.compress(data)).decode().strip(), name)
        with open(self.t + "/x.dat", "w") as f:
            f.write("mine")
        os.makedirs(d + "/out/facts-c4a-standard-1")
        os.symlink(self.t + "/x.dat", d + "/out/facts-c4a-standard-1/DSDT.dat")
        good = blob("SPCR", b"S" * 80) + blob("SSDT12", b"T" * 5000)
        bad = blob("../../../../../../x", b"PWNED") + blob(self.t + "/x", b"PWNED") + blob("OTHER", b"PWNED") + blob("APIC", bytes(5 << 20))
        for more, ok in (("", True), (blob("DSDT", b"PWNED"), False)):
            self.change(console="==== llm-asm facts start\n" + bad + good + more + "==== llm-asm facts end\n")
            self.run_(d, "8-facts.sh", ok=ok)
            with open(self.t + "/x.dat") as f:
                self.assertEqual(f.read(), "mine")
        self.assertEqual(sorted(os.listdir(d + "/out/facts-c4a-standard-1")), ["DSDT.dat", "SPCR.dat", "SSDT12.dat"])
        self.assertEqual(os.path.getsize(d + "/out/facts-c4a-standard-1/SSDT12.dat"), 5000)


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
mkdir -p build/a64/bm/asmllm-dual build/x86/bm/asmllm build/a64/dual
echo disk > build/a64/bm/asmllm-dual/disk.img; echo disk > build/x86/bm/asmllm/disk.img
printf '#!/bin/sh\\ncat "$2"\\n' > build/a64/dual/asm-llm; chmod +x build/a64/dual/asm-llm
"""

    def test_builds(self):
        self.tool("make", self.MAKE)
        self.tool("git", "#!/bin/sh\necho 0123456\n")
        self.tool("docker", "#!/usr/bin/env python3\nimport json, os, sys\njson.dump(sys.argv, open(os.environ['SEEN'], 'w'))\n")
        seen = self.t + "/seen"
        for self.cloud, script, env, archs in (("gcp", "1-prebuilt.sh", {"TIE_GCP_PROJECT": "p"}, ("arm64", "x86_64")),
                                               ("azure", "1-make-vhd.sh", {"TIE_SUBSCRIPTION": "s"}, ("arm64", "x64"))):
            for arch in archs:
                d = self.rig(self.cloud + arch)
                for f in ("pack.py", "vhd.py"):
                    with open(d + "/" + f, "w") as h:
                        h.write("import sys; open(sys.argv[2], 'w').write('packed')")
                env = dict(env, TIE_ARCH=arch, TIE_MODEL=self.model(), SEEN=seen)
                self.run_(d, script, TIE_BUILD="make", **env)
                self.unharmed()
                with open(seen) as f:
                    self.assertEqual(f.read(), "the model")
                if (self.cloud, arch) == ("gcp", "arm64"):
                    with open(d + "/out/expected.txt") as f:
                        self.assertEqual(f.read(), "the model")
                if os.path.exists(d + "/.state/image"):
                    os.unlink(d + "/.state/image")
                    self.change(things={})
                self.run_(d, script, TIE_BUILD="docker", **env)         # (builds nothing: what make left is there to be packed)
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
        aws = {"TIE_BUCKET": "b", "TIE_LAUNCH": "false"}
        self.cloud = ""
        d = self.rig("one")
        with open(d + "/.state/run", "w") as f:
            f.write("r1\n")
        for script, out in (("2-make-ami.sh", "helper-userdata.sh"), ("8-linux-baseline.sh", "linux-userdata.sh")):
            self.run_(d, script, "c7g.large", ok=False, TIE_MODEL_KEY="in/" + BAD, TIE_MYIP="192.0.2.1", TIE_PROMPT="It's $(touch PWNED)", **aws)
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
            self.run_(q, "1-run.sh", ok=False, BUCKET="b", LAUNCH="false", **env)
            (run,) = os.listdir(q + "/out")
            self.script_says(q + "/out/%s/userdata.sh" % run, BAD if part == "quality" else "s3://b/in/" + BAD)

    def test_a_line_break_is_no_name(self):
        self.cloud = ""
        d = self.rig("one")
        for k in ("TIE_MODEL_KEY", "TIE_MODEL_NAME"):
            self.assertIn("control character", self.run_(d, "1-upload-source.sh", ok=False, TIE_BUCKET="b", TIE_LAUNCH="false", **{k: "in/x\ntoken=\ny"}))
        self.assertEqual(self.get()["calls"], [])


class Disk(Rig):
    """the image is written onto the volume that was made for it, whatever other disks the helper has"""

    def write(self, volume, disks, mounted=""):
        """what the end of the helper's script does -> (its status, what it wrote to, what it said)"""
        with open(os.path.join(HERE, "helper-userdata.sh")) as f:
            part = f.read().partition("# the target volume")[2].partition("trap - ERR")[0]
        self.assertIn("dd if=", part)
        for n, says in (("aws", 'cat "%s/volume" 2> /dev/null\n' % self.t), ("sgdisk", "exit 0\n"), ("sync", "exit 0\n"), ("sleep", 'echo "$1" >> "%s/slept"\n' % self.t),
                        # (a sleep takes no time, and the clock goes on as if it had)
                        ("date", 'echo $(($(/bin/date +%%s) + $(cat "%s/slept" 2> /dev/null | paste -s -d + - | sed "s/^$/0/;s/^/(/;s/$/)/") + 0))\n' % self.t),
                        ("findmnt", "echo /dev/nvme0n1p1\n"), ("dd", 'echo "$*" >> "%s/written"\n' % self.t),
                        ("lsblk", """case "$*" in
*PKNAME*) echo nvme0n1 ;; *MOUNTPOINT*) echo "%s" ;; *SERIAL*) cat "%s/disks" ;; *) awk '{print $1, $2}' "%s/disks" ;; esac\n""" % (mounted, self.t, self.t))):
            with open(self.t + "/bin/" + n, "w") as f:
                f.write("#!/bin/sh\n" + says)
            os.chmod(self.t + "/bin/" + n, 0o755)
        for n, text in (("disks", "".join(d + "\n" for d in disks)), ("volume", volume)):
            with open(self.t + "/" + n, "w") as f:
                f.write(text)
        p = subprocess.run(["bash", "-c", "set -euo pipefail\n# " + part], env=dict(os.environ, PATH=self.t + "/bin:" + os.environ["PATH"], S3="s3://b/x/r", IMG="img"),
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if os.path.exists(self.t + "/slept"):
            os.unlink(self.t + "/slept")
        wrote = ""
        if os.path.exists(self.t + "/written"):
            with open(self.t + "/written") as f:
                wrote = f.read()
            os.unlink(self.t + "/written")
        return p.returncode, wrote, p.stdout + p.stderr

    def test_the_volume_that_was_made(self):
        root, other, ours = "nvme0n1 disk vol0aaa", "nvme1n1 disk vol0bbb", "nvme2n1 disk vol0ccc"
        code, wrote, said = self.write("vol-0ccc\n", [root, other, ours])
        self.assertEqual((code, wrote.split()[1]), (0, "of=/dev/nvme2n1"), said)
        for volume, disks, mounted in (("vol-0ccc\n", [root, other], ""), ("", [root, other, ours], ""), ("vol-0ccc\n", [root, other, "nvme2n1 part vol0ccc"], ""),
                                       ("nvme1n1\n", [root, other, ours], ""), ("vol-0ccc\n", [root, ours, "nvme3n1 disk vol0ccc"], ""), ("vol-0ccc\n", [root, ours], "/data"),
                                       ("vol-0cc\n", [root, other, ours], "")):
            code, wrote, said = self.write(volume, disks, mounted)
            self.assertTrue(code != 0 and not wrote, (volume, disks, mounted, said))


class Folders(Rig):
    """the quality comparison runs programs out of its folder: that is this user's alone, and what is run was built from the pinned source"""

    def quality(self, work):
        self.rig("one")
        shutil.rmtree(self.t + "/one/scripts/quality", ignore_errors=True)
        shutil.copytree(os.path.join(HERE, "..", "quality"), self.t + "/one/scripts/quality")
        with open(self.t + "/bin/git", "w") as f:
            f.write("#!/bin/sh\necho \"$*\" >> %s/git\nexit 1\n" % self.t)
        os.chmod(self.t + "/bin/git", 0o755)
        p = subprocess.run(["bash", self.t + "/one/scripts/quality/run.sh"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PATH=self.t + "/bin:" + os.environ["PATH"], WORK=work, SCRATCH=work + "/s", MODEL_SRC=self.t))
        shutil.rmtree(self.t + "/one")
        self.assertNotEqual(p.returncode, 0)
        return p.stdout + p.stderr

    def test_quality(self):
        w = self.t + "/w"
        b = w + "/llama.cpp/build/bin/llama-perplexity"
        os.makedirs(os.path.dirname(b))
        with open(b, "w") as f:
            f.write("#!/bin/sh\ntouch %s/PWNED\n" % self.t)
        os.chmod(b, 0o755)
        os.chmod(w, 0o777)
        self.assertIn("others can write", self.quality(w))
        self.assertFalse(os.path.exists(self.t + "/git"))
        os.chmod(w, 0o755)
        self.quality(w)                         # (the stand-in for git gives no source)
        with open(self.t + "/git") as f:
            self.assertIn("clone", f.read())
        self.assertFalse(os.path.exists(b) or os.path.exists(self.t + "/PWNED"))
        os.symlink(w, self.t + "/l")
        self.assertIn("is a link", self.quality(self.t + "/l"))
        if os.geteuid():
            self.assertIn("not a folder of this user's", self.quality("/usr"))
        os.makedirs(self.t + "/open/w", 0o755)
        os.chmod(self.t + "/open", 0o777)
        self.assertIn("others can change", self.quality(self.t + "/open/w"))


SERVER = """import http.server, json, os, ssl, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        token = self.headers.get("Authorization", "")
        with open(os.environ["HEARD"], "a") as f:
            f.write(json.dumps([self.path, token, body]) + "\\n")
        def say(code, text, *h):
            self.send_response(code)
            for k, v in h: self.send_header(k, v)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text.encode())
        to = os.environ.get("ELSEWHERE")
        if to: say(302, "", ("Location", to))
        elif self.path == "/healthz": say(200, "ok")
        elif token != "Bearer s3cret": say(401, "{}")
        elif self.path == "/v1/models": say(200, '{"data":[{"id":"m"}]}')
        elif self.path == "/v1/chat/completions" and json.loads(body).get("stream"): say(200, "data: [DONE]\\n")
        elif self.path == "/v1/chat/completions": say(200, json.dumps({"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}], "usage": {}}))
        else: say(200, '{"request": "stop", "action": "poweroff", "nic": 1}')
    do_POST = do_GET
    def log_message(self, *a): pass
try: s = http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H)
except OSError as e: time.sleep(2); sys.exit("port: %s" % e)       # (as slow to say so as gcloud)
if sys.argv[2:]:
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(*sys.argv[2:4]); s.socket = c.wrap_socket(s.socket, server_side=True)
s.serve_forever()
"""


class Requests(Rig):
    """the token goes to the image, over the connection that it should, and is on no command line"""

    def setUp(self):
        super().setUp()
        with open(self.t + "/server.py", "w") as f:
            f.write(SERVER)
        for n in ("curl", "python3"):       # the programs themselves, with a list of their command lines
            with open(self.t + "/bin/" + n, "w") as f:
                f.write('#!/bin/sh\nprintf "%%s\\n" "$*" >> "%s/argv"\nexec %s "$@"\n' % (self.t, shlex.quote(shutil.which(n))))
            os.chmod(self.t + "/bin/" + n, 0o755)
        self.port = free_port()
        self.heard = self.t + "/heard"
        open(self.heard, "w").close()
        self.env = dict(self.env, SERVER=self.t + "/server.py", HEARD=self.heard, PIN_WAIT="0", TIE_TUNNEL_WAIT="1", TIE_TUNNEL_PORT=str(self.port))

    def tls(self):
        """a key and its certificate -> (their files, the number that the console names)"""
        k, c = self.t + "/key.pem", self.t + "/cert.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", k, "-out", c, "-days", "2", "-subj", "/CN=x"],
                       check=True, stderr=subprocess.DEVNULL)
        p = subprocess.run("openssl x509 -in %s -noout -pubkey | openssl pkey -pubin -outform der | openssl dgst -sha256" % shlex.quote(c),
                           shell=True, check=True, capture_output=True, text=True)
        return [c, k], p.stdout.split()[-1]

    def serve(self, *tls, port=None, **env):
        p = subprocess.Popen([sys.executable, self.t + "/server.py", str(port or self.port), *tls], env=dict(os.environ, HEARD=self.heard, **env))
        self.addCleanup(lambda: (p.kill(), p.wait()))
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port or self.port)) == 0:
                    return p
            time.sleep(0.05)
        self.fail("no server")

    def machine(self, cloud, **state):
        self.cloud = cloud
        d = self.rig("one")
        for k, v in dict({"run": "r1", "token": "s3cret", "model-name": "m", "instance": "i-1", "vm": "v", "rg": "g", "rg-run": "1",
                          "ip": "" if cloud == "gcp" else "127.0.0.1"}, **state).items():
            with open(d + "/.state/" + k, "w") as f:
                f.write(v + "\n")
        return d

    def requests(self):
        with open(self.heard) as f:
            return [json.loads(x) for x in f]

    def tokens(self):
        return [r for r in self.requests() if "s3cret" in r[1]]

    def no_command_line(self):
        with open(self.t + "/argv") as f:
            self.assertNotIn("s3cret", f.read())
        self.assertFalse([c for c in self.get()["calls"] if "s3cret" in c])

    def test_google(self):
        files, key = self.tls()
        for tls, state in ((files, {"https": "1"}), ([], {})):
            self.change(tls=tls, console="tls: the key's SHA-256: %s\nhttp: listening\n" % key, things={"instance i-1": {}})
            d = self.machine("gcp", **state)
            for script, *a in (["5-http-test.sh"], ["9-soak.sh", "8"], ["7-stop.sh"]):
                before = len(self.tokens())
                self.run_(d, script, *a, TIE_GCP_PROJECT="p", TIE_HTTPS=state.get("https", "0"))
                self.assertGreater(len(self.tokens()), before, script)
            self.no_command_line()
            shutil.rmtree(self.t + "/one")

    def test_azure(self):
        files, key = self.tls()
        for tls, state in ((files, {"https": "1"}), ([], {})):
            self.change(console="tls: the key's SHA-256: %s\nhttp: listening\n" % key)
            p = self.serve(*tls)
            d = self.machine("azure", **state)
            for script in ("5-http-test.sh", "7-stop-test.sh"):
                before = len(self.tokens())
                self.run_(d, script, TIE_SUBSCRIPTION="s", TIE_MODEL_NAME="m", TIE_HTTP_PORT=str(self.port), TIE_HTTPS=state.get("https", "0"))
                self.assertGreater(len(self.tokens()), before, script)
            self.no_command_line()
            p.kill()
            p.wait()
            shutil.rmtree(self.t + "/one")

    def test_amazon(self):
        self.serve()
        d = self.machine("")
        with open(d + "/out/expected.txt", "w") as f:
            f.write("Hi\n")
        self.run_(d, "5-http-test.sh", TIE_BUCKET="b", TIE_LAUNCH="false", TIE_HTTP_PORT=str(self.port))
        self.assertEqual(len(self.tokens()), 3)
        self.no_command_line()

    def test_another_key(self):
        """whoever answers with another key than the console's hears no token, and nobody does while no key is known"""
        files, _ = self.tls()
        self.serve(*files)
        for console in ("tls: the key's SHA-256: %064x\nhttp: listening\n" % 1, "http: listening\n"):
            self.change(console=console, ip="127.0.0.1", things={"instance i-1": {}})
            for cloud, scripts in (("gcp", ("5-http-test.sh", "9-soak.sh", "7-stop.sh")), ("azure", ("5-http-test.sh",))):
                d = self.machine(cloud, https="1", ip="127.0.0.1")
                for script in scripts:
                    self.run_(d, script, ok=None, TIE_GCP_PROJECT="p", TIE_SUBSCRIPTION="s", TIE_HTTP_PORT=str(self.port), TIE_HTTPS="1")
                shutil.rmtree(self.t + "/one")
        self.assertEqual(self.tokens(), [])

    def test_https_stays_https(self):
        """a step that is run without HTTPS=1 goes by what the image was made with"""
        files, key = self.tls()
        self.change(tls=files, console="tls: the key's SHA-256: %s\nhttp: listening\n" % key)
        d = self.machine("gcp", https="1")
        self.run_(d, "5-http-test.sh", TIE_GCP_PROJECT="p")
        self.assertIn("made with TIE_HTTPS=1", self.run_(d, "5-http-test.sh", ok=False, TIE_GCP_PROJECT="p", TIE_HTTPS="0"))

    def test_somebody_elses_port(self):
        """a program that sits on the tunnel's port gets no token and no prompt; one that comes when the tunnel has died neither"""
        self.serve()
        self.change(things={"instance i-1": {}}, console="http: listening\n")
        d = self.machine("gcp")
        for script in ("5-http-test.sh", "9-soak.sh"):
            self.assertIn("no IAP tunnel", self.run_(d, script, ok=False, TIE_GCP_PROJECT="p"))
        self.assertEqual(self.requests(), [])
        tunnel = subprocess.Popen(["sleep", "60"])
        self.addCleanup(lambda: (tunnel.kill(), tunnel.wait()))
        rig = [sys.executable, os.path.join(HERE, "rig.py"), "ask", d + "/.state/token", self.t + "/o", "5", "/v1/models"]
        p = subprocess.run(rig, env=dict(os.environ, RIG_URL="http://127.0.0.1:%d" % self.port, RIG_TUNNEL="%d %d" % (self.port, tunnel.pid)),
                           capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout, self.requests()), (1, "000\n", []), p.stderr)

    def test_a_number_that_is_another_programs_now(self):
        p = subprocess.Popen(["sleep", "60"])
        self.addCleanup(lambda: (p.kill(), p.wait()))
        d = self.machine("gcp", **{"tunnel-pid": str(p.pid)})
        self.run_(d, "6-cleanup.sh", TIE_GCP_PROJECT="p")
        self.assertIsNone(p.poll())

    def test_a_redirect(self):
        other = free_port()
        self.serve(ELSEWHERE="http://127.0.0.1:%d/v1/models" % other)
        self.serve(port=other)
        u = "http://127.0.0.1:%d/v1/models" % self.port
        for m, call in (("rig", "rig.request(%r, 's3cret')"), ("coldstart", "coldstart.http(%r, 's3cret')")):
            p = subprocess.run([sys.executable, "-c", "import %s; %s" % (m, call % u)], cwd=HERE, capture_output=True, text=True)
            self.assertIn("HTTP Error 302", p.stderr)
        self.assertEqual(len(self.tokens()), 2)


if __name__ == "__main__":
    unittest.main()
