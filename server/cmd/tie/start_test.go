package main

// tie start, list, stop against stand-ins for az, gcloud and aws: this test binary
// under their names. They keep what was created in a directory, so a test can see what
// is left, and can be told to fail at one command.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/start"
)

// ---- the stand-ins

func isFakeTool() bool {
	switch strings.TrimSuffix(filepath.Base(os.Args[0]), ".exe") {
	case "az", "gcloud", "aws":
		return os.Getenv("FAKE_CLOUD") != ""
	}
	return false
}

func opt(names ...string) string {
	for i, a := range os.Args {
		for _, n := range names {
			if a == n && i+1 < len(os.Args) {
				return os.Args[i+1]
			}
			if v, ok := strings.CutPrefix(a, n+"="); ok {
				return v
			}
		}
	}
	return ""
}

// serve hands the user data to a machine that reads them (start_image_test.go).
func serve(dir, file string) {
	if to, err := os.ReadFile(filepath.Join(dir, "serve")); err == nil {
		b, _ := os.ReadFile(file)
		os.WriteFile(string(to)+".new", b, 0o600)
		os.Rename(string(to)+".new", string(to))
	}
}

func fakeTool() {
	dir := os.Getenv("FAKE_CLOUD")
	all := strings.Join(os.Args[1:], " ")
	log, _ := os.OpenFile(filepath.Join(dir, "log"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	fmt.Fprintln(log, strings.TrimSuffix(filepath.Base(os.Args[0]), ".exe"), all)
	log.Close()
	die := func(s string) { fmt.Fprintln(os.Stderr, s); os.Exit(1) }
	if b, err := os.ReadFile(filepath.Join(dir, "fail")); err == nil {
		at, text, _ := strings.Cut(string(b), "|")
		if strings.HasPrefix(all, at) {
			if strings.HasPrefix(text, "once: ") {
				os.Remove(filepath.Join(dir, "fail"))
			}
			die(text)
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "mute")); err == nil && strings.HasPrefix(all, string(b)) {
		return // it ends well, and says nothing
	}
	path := func(kind, name string) string { return filepath.Join(dir, kind+"~"+name) }
	put := func(kind, name, mark string) {
		if _, err := os.Stat(path(kind, name)); err == nil {
			die(kind + " " + name + " already exists")
		}
		os.WriteFile(path(kind, name), []byte(mark), 0o644)
	}
	del := func(kind, name string) {
		if os.Remove(path(kind, name)) != nil {
			die(kind + " " + name + " was not found")
		}
	}
	list := func(kind string) (out [][2]string) {
		m, _ := filepath.Glob(path(kind, "*"))
		for _, f := range m {
			b, _ := os.ReadFile(f)
			out = append(out, [2]string{strings.SplitN(filepath.Base(f), "~", 2)[1], string(b)})
		}
		return
	}
	say := func(v any) { json.NewEncoder(os.Stdout).Encode(v) }
	type m = map[string]any
	needFile := func(f string) {
		b, err := os.ReadFile(f)
		if err != nil || !strings.HasPrefix(string(b), "#cloud-config\n") && !strings.HasPrefix(string(b), "TIE_API_KEY=") {
			die("no user data: " + f)
		}
	}
	// marks reads "tie-start=NAME tie-run=RUN", with a space or a comma
	marks := func(s string) m {
		out := m{}
		for _, x := range strings.FieldsFunc(s, func(r rune) bool { return r == ' ' || r == ',' }) {
			k, v, _ := strings.Cut(x, "=")
			out[k] = v
		}
		return out
	}
	// awsMarks reads the tags of --tag-specifications, and gives them as AWS does
	awsMarks := func(s string) string {
		out := []string{}
		for _, k := range []string{"tie-start", "tie-run"} {
			if _, v, ok := strings.Cut(s, "{Key="+k+",Value="); ok {
				v, _, _ = strings.Cut(v, "}")
				out = append(out, k+"="+v)
			}
		}
		return strings.Join(out, " ")
	}
	awsTags := func(s string) (out []m) {
		for k, v := range marks(s) {
			out = append(out, m{"Key": k, "Value": v})
		}
		return
	}
	is := func(p string) bool { return strings.HasPrefix(all+" ", p+" ") }
	// has is what a test has written into a file of that name, or else what is usual
	has := func(file, usual string) string {
		if b, err := os.ReadFile(filepath.Join(dir, file)); err == nil {
			return string(b)
		}
		return usual
	}

	switch g := opt("-g", "-n"); { // az
	case is("account show"):
		if opt("--subscription") == "nope" {
			die("ERROR: Subscription 'nope' not found. Check the spelling and casing and try again.")
		}
		name := "Test Sub"
		if b, err := os.ReadFile(filepath.Join(dir, "label")); err == nil {
			name = string(b)
		}
		say(m{"id": "sub-1", "name": name, "state": "Enabled", "user": m{"name": "me@example.com"}})
	case is("vm list-usage"):
		limit, _ := os.ReadFile(filepath.Join(dir, "quota"))
		say([]m{{"name": m{"value": "cores"}, "currentValue": "0", "limit": "60"},
			{"name": m{"value": "standardDCASv5Family"}, "currentValue": "0", "limit": string(limit)}})
	case is("group exists"):
		_, err := os.Stat(path("group", opt("-n")))
		fmt.Println(err == nil)
	case is("group list"):
		out := []m{}
		k, v, _ := strings.Cut(opt("--tag"), "=")
		for _, i := range list("group") {
			if t := marks(i[1]); t[k] != nil && (v == "" || t[k] == v) {
				out = append(out, m{"name": i[0], "location": "westus", "tags": t})
			}
		}
		say(out)
	case is("group create"): // a group that is there already is taken, and gets the new tags
		i := slices.Index(os.Args, "--tags")
		os.WriteFile(path("group", g), []byte(strings.Join(os.Args[i+1:i+3], " ")), 0o644)
	case is("group delete"):
		del("group", g)
		for _, k := range []string{"nsg", "vm"} {
			os.Remove(path(k, g))
		}
	case is("resource list"):
		out := []m{}
		for _, i := range append(list("nsg"), list("vm")...) {
			out = append(out, m{"name": i[0], "type": "Microsoft.X/things"})
		}
		say(out)
	case is("network nsg create"):
		put("nsg", g, "")
	case is("network nsg rule create"), is("vm boot-diagnostics enable"), is("vm auto-shutdown"):
	case is("vm boot-diagnostics get-boot-log"):
		say("starting\r\ntie: the image was \x1b[31mnot found\r\n\x00\x00")
	case is("vm create"):
		needFile(opt("--custom-data", "--user-data"))
		put("vm", g, "")
	case is("vm show"):
		out := m{"vmId": has("vmid", "0a0a0a0a-1111-2222-3333-444444444444")}
		if slices.Contains(os.Args, "-d") {
			out["publicIps"] = "192.0.2.7"
		}
		say(out)
	case is("vm list"):
		if len(list("vm")) > 0 {
			say([]m{{"powerState": "VM running", "publicIps": "192.0.2.7"}})
		}

	case is("config list"): // gcloud
		say(m{"core": m{"account": "me@example.com", "project": os.Getenv("FAKE_PROJECT")}})
	case is("projects describe"):
		say(m{"name": "Test Project", "projectNumber": "123"})
	case is("compute machine-types describe"):
		say(m{})
	case is("compute regions describe"):
		say(m{"quotas": []m{{"metric": "N2D_CPUS", "limit": 16.0, "usage": 0.0}, {"metric": "C3_CPUS", "limit": 4.0, "usage": 0.0}}})
	case is("compute images describe"):
		if opt("--project") == os.Getenv("FAKE_PROJECT") || opt("--project") == "test-project" { // the user's own; the image is in another one
			die("The resource 'projects/" + opt("--project") + "/global/images/img' was not found")
		}
		say(m{"name": "img", "diskSizeGb": has("disk-gb", "3")})
	case is("compute project-info describe"):
		b, _ := os.ReadFile(filepath.Join(dir, "quota"))
		gpus := 1
		if _, err := os.Stat(filepath.Join(dir, "nogpu")); err == nil {
			gpus = 0
		}
		say(m{"quotas": []m{{"metric": "CPUS_ALL_REGIONS", "limit": 32, "usage": 32 - len(b)*4}, {"metric": "GPUS_ALL_REGIONS", "limit": gpus, "usage": 0}, {"metric": "SNAPSHOTS", "limit": 0, "usage": 0}}})
	case strings.HasPrefix(all, "compute "):
		w := strings.Fields(all)
		i := slices.IndexFunc(w, func(s string) bool {
			return s == "create" || s == "list" || s == "delete" || s == "describe" || s == "get-serial-port-output"
		})
		kind := strings.Join(w[1:i], "-")
		if opt("--project") == "" || opt("--account") == "" {
			die("a silent default")
		}
		switch w[i] {
		case "create":
			put(kind, w[i+1], opt("--description", "--labels"))
			if kind == "instances" {
				f := strings.TrimPrefix(opt("--metadata-from-file"), "user-data=") // --metadata-from-file=user-data=FILE
				needFile(f)
				serve(dir, f)
				put("disks", w[i+1], "")
				if opt("--format") == "json" {
					say([]m{{"name": w[i+1], "id": "456"}})
				}
			}
		case "delete":
			del(kind, w[i+1])
			if kind == "instances" {
				del("disks", w[i+1])
			}
		case "get-serial-port-output":
			fmt.Println("tie-server-gave-up")
		case "describe":
			b, _ := os.ReadFile(path(kind, w[i+1]))
			say(m{"id": has("machine-id", "456"), "name": w[i+1], "labels": marks(string(b)), "networkInterfaces": []m{{"accessConfigs": []m{{"natIP": "192.0.2.8"}}}}})
		case "list":
			out := []m{}
			for _, x := range list(kind) {
				if f, ok := strings.CutPrefix(opt("--filter"), "name="); ok && !strings.Contains(x[0], f) {
					continue
				}
				e := m{"name": x[0], "description": x[1], "status": "RUNNING"}
				if kind == "instances" {
					e["labels"], e["description"] = marks(x[1]), ""
				}
				network := "https://x/global/networks/" + has("other-network", x[0])
				if kind == "instances" {
					e["id"] = has("machine-id", "456")
					e["networkInterfaces"] = []m{{"network": network, "accessConfigs": []m{{"natIP": "192.0.2.8"}}}}
				} else if kind != "networks" {
					e["network"] = network
				}
				if kind == "instances" || kind == "disks" {
					e["zone"] = "https://x/zones/us-central1-a"
					if kind == "disks" && x[1] != "" { // (a test's own)
						e["zone"] = "https://x/zones/" + x[1]
					}
				} else if kind == "networks-subnets" {
					e["region"] = "https://x/regions/us-central1"
				}
				out = append(out, e)
			}
			say(out)
		}

	case is("sts get-caller-identity"): // aws
		if os.Getenv("AWS_CLI_AUTO_PROMPT") != "off" { // it would ask, and there is no terminal
			die("Warning: Input is not a terminal (fd=0).")
		}
		say(m{"Account": "111122223333", "Arn": "arn:aws:iam::111122223333:user/me"})
	case is("ec2 describe-images"):
		tpm, _ := os.ReadFile(filepath.Join(dir, "tpm"))
		state, source, from := "available", "", ""
		if b, err := os.ReadFile(filepath.Join(dir, "images")); err == nil { // REGION OWNER STATE [SOURCE ITS-REGION], a line each; without the file it is everywhere
			i := strings.Index("\n"+string(b), "\n"+opt("--region")+" "+opt("--owners")+" ")
			if i < 0 {
				say(m{"Images": []m{}})
				return
			}
			f := strings.Fields(strings.SplitN(string(b)[i:], "\n", 2)[0])
			if state = f[2]; len(f) > 4 {
				source, from = f[3], f[4]
			}
		}
		say(m{"Images": []m{{"ImageId": "ami-07070707", "Name": "tie-x", "TpmSupport": string(tpm), "RootDeviceName": "/dev/xvda", "State": state,
			"SourceImageId": source, "SourceImageRegion": from,
			"BlockDeviceMappings": []m{{"DeviceName": "/dev/sdb", "Ebs": m{"VolumeSize": 500}}, {"DeviceName": "/dev/xvda", "Ebs": m{"VolumeSize": 13, "SnapshotId": "snap-1"}}}}}})
	case is("ec2 describe-snapshots"):
		if _, err := os.Stat(filepath.Join(dir, "open")); err != nil || opt("--region") != "us-west-2" {
			die("An error occurred (InvalidSnapshot.NotFound) when calling the DescribeSnapshots operation: The snapshot 'snap-1' does not exist.")
		}
		say(m{"Snapshots": []m{{"SnapshotId": opt("--snapshot-ids")}}})
	case is("ec2 copy-image"):
		f, _ := os.OpenFile(filepath.Join(dir, "images"), os.O_APPEND|os.O_WRONLY, 0o644)
		fmt.Fprintln(f, opt("--region"), "self available", opt("--source-image-id"), opt("--source-region"))
		f.Close()
		fmt.Println("ami-0c0c0c0c")
	case is("configure get region"):
		b, err := os.ReadFile(filepath.Join(dir, "region"))
		if err != nil {
			os.Exit(1)
		}
		os.Stdout.Write(b)
	case is("ec2 describe-instance-type-offerings"):
		o := []m{{"InstanceType": "x"}}
		if b, err := os.ReadFile(filepath.Join(dir, "lacks")); err == nil && strings.HasSuffix(opt("--filters"), "="+string(b)) {
			o = []m{}
		}
		say(m{"InstanceTypeOfferings": o})
	case is("service-quotas get-service-quota"):
		b, _ := os.ReadFile(filepath.Join(dir, "quota"))
		say(m{"Quota": m{"Value": len(b) * 8}})
	case is("service-quotas get-aws-default-service-quota"):
		say(m{"Quota": m{"Value": 0}})
	case is("ec2 describe-vpcs"):
		if _, err := os.Stat(filepath.Join(dir, "novpc")); err == nil {
			say(m{"Vpcs": []m{}})
			return
		}
		say(m{"Vpcs": []m{{"VpcId": "vpc-1"}}})
	case is("ec2 describe-subnets"):
		if opt("--subnet-ids") != "subnet-0a0a0a0a" && opt("--subnet-ids") != "subnet-0b0b0b0b" {
			die("An error occurred (InvalidSubnetID.NotFound) when calling the DescribeSubnets operation")
		}
		say(m{"Subnets": []m{{"SubnetId": opt("--subnet-ids"), "VpcId": "vpc-2"}}})
	case is("ec2 describe-route-tables"): // the first subnet has the network's main table, the second a private one of its own
		say(m{"RouteTables": []m{
			{"Associations": []m{{"Main": false, "SubnetId": "subnet-0b0b0b0b"}}, "Routes": []m{{"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-1", "State": "active"}}},
			{"Associations": []m{{"Main": true}}, "Routes": []m{{"DestinationCidrBlock": "10.0.0.0/16", "GatewayId": "local"}, {"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": "igw-1", "State": "active"}}}}})
	case is("ec2 create-security-group"):
		put("sg", opt("--group-name"), awsMarks(all))
		os.WriteFile(filepath.Join(dir, "group-says"), []byte(opt("--description")), 0o644)
		fmt.Println("sg-0c0c0c0c")
	case is("ec2 authorize-security-group-ingress"):
	case is("ec2 run-instances"):
		if strings.HasPrefix(opt("--image-id"), "TIE-") {
			die("InvalidAMIID.Malformed")
		}
		needFile(strings.TrimPrefix(opt("--user-data"), "file://"))
		serve(dir, strings.TrimPrefix(opt("--user-data"), "file://"))
		if g := opt("--security-group-ids"); g != "sg-0c0c0c0c" {
			die("InvalidGroup.NotFound: " + g)
		}
		put("ec2", list("sg")[0][0], awsMarks(all))
		os.WriteFile(filepath.Join(dir, "launch-token"), []byte(opt("--client-token")), 0o644)
		fmt.Println(machineIn(dir)[0])
	case is("ec2 describe-instances"):
		in, state := []m{}, "running"
		if _, err := os.Stat(filepath.Join(dir, "ending")); err == nil {
			state = "shutting-down"
		}
		for _, x := range list("ec2") {
			id, address := machineIn(dir)[0], machineIn(dir)[1]
			if _, err := os.Stat(filepath.Join(dir, "off")); err == nil {
				address = ""
			}
			if _, err := os.Stat(filepath.Join(dir, "twin")); err == nil { // somebody else's, with the same marks
				in = append(in, m{"InstanceId": "i-0b0b0b0b", "PublicIpAddress": "192.0.2.66", "State": m{"Name": "running"}, "Tags": awsTags(x[1])})
			}
			in = append(in, m{"InstanceId": id, "PublicIpAddress": address, "State": m{"Name": state}, "Tags": awsTags(x[1]), "ClientToken": has("launch-token", "their-own"),
				"SecurityGroups": []m{{"GroupId": "sg-0c0c0c0c"}}, "RootDeviceName": "/dev/sda1", "BlockDeviceMappings": []m{{"DeviceName": "/dev/sdb", "Ebs": m{"VolumeId": "vol-0b0b0b0b"}}, {"DeviceName": "/dev/sda1", "Ebs": m{"VolumeId": "vol-0a0a0a0a"}}}})
		}
		say(m{"Reservations": []m{{"Instances": in}}})
	case is("ec2 get-console-output"):
		b, _ := os.ReadFile(filepath.Join(dir, "console"+map[bool]string{true: "-twin"}[opt("--instance-id") == "i-0b0b0b0b"]))
		os.Stdout.Write(b)
	case is("ec2 describe-volumes"):
		out := []m{}
		for _, x := range list("volume") {
			out = append(out, m{"VolumeId": x[0], "Tags": awsTags(x[1])})
		}
		for _, x := range list("ec2") { // the machine's own
			out = append(out, m{"VolumeId": "vol-0a0a0a0a", "Tags": awsTags(x[1]), "Attachments": []m{{"InstanceId": machineIn(dir)[0]}}})
		}
		say(m{"Volumes": out})
	case is("ec2 delete-volume"):
		del("volume", opt("--volume-id"))
	case is("ec2 describe-security-groups"):
		out := []m{}
		for _, x := range list("sg") {
			id, name := "sg-0c0c0c0c", x[0]
			if n, ok := strings.CutPrefix(name, "sg-0d0d0d0d."); ok { // (a test's own, in another network)
				id, name = "sg-0d0d0d0d", n
			}
			out = append(out, m{"GroupId": id, "GroupName": name, "Tags": awsTags(x[1]), "Description": map[bool]string{true: has("group-says", "theirs"), false: "theirs"}[id == "sg-0c0c0c0c"]})
		}
		say(m{"SecurityGroups": out})
	case is("ec2 terminate-instances"):
		for _, x := range list("ec2") {
			del("ec2", x[0])
		}
	case is("ec2 wait"):
	case is("ec2 delete-security-group"):
		for _, x := range list("sg") {
			if strings.HasPrefix(x[0], "sg-0d0d0d0d.") == (opt("--group-id") == "sg-0d0d0d0d") {
				del("sg", x[0])
			}
		}
	default:
		die("the stand-in knows no " + all)
	}
}

// ---- the tests

type world struct {
	t         *testing.T
	dir, home string
	build     string
}

// newWorld puts the stand-ins first on PATH and a server of ts's behind every address.
func newWorld(t *testing.T, h http.Handler) *world {
	t.Helper()
	w := &world{t: t, dir: t.TempDir(), home: filepath.Join(t.TempDir(), "a home")}
	bin := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"az", "gcloud", "aws"} {
		if runtime.GOOS == "windows" {
			b, _ := os.ReadFile(self)
			err = os.WriteFile(filepath.Join(bin, n+".exe"), b, 0o755)
		} else {
			err = os.Symlink(self, filepath.Join(bin, n))
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("FAKE_CLOUD", w.dir)
	t.Setenv("FAKE_PROJECT", "test-project")
	t.Setenv("TIE_HOME", w.home)
	for _, k := range []string{"AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION"} {
		t.Setenv(k, "")
	}
	w.write("quota", "4")
	w.build = w.write("BUILD.JSON", `{"engine":{"version":"1","revision":"r"}}`)

	prices := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"Items":[{"retailPrice":0.0917,"productName":"Linux","type":"Consumption","unitOfMeasure":"1 Hour","currencyCode":"USD"}]}`)
	}))
	t.Cleanup(prices.Close)
	start.AzurePrices = prices.URL
	address := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) { // checkip's
		if b, err := os.ReadFile(filepath.Join(w.dir, "myaddress")); err == nil {
			rw.Write(b)
			return
		}
		io.WriteString(rw, "203.0.113.5\n")
	}))
	t.Cleanup(address.Close)
	oldAddress := myAddressURL
	myAddressURL = address.URL
	t.Cleanup(func() { myAddressURL = oldAddress })

	ts := httptest.NewTLSServer(h)
	t.Cleanup(ts.Close)
	plain := httptest.NewServer(h)
	t.Cleanup(plain.Close)
	old, oldPoll, oldUp, oldLook, oldFull := serverURL, pollEvery, upWithin, lookAfter, fullEvery
	fullEvery = time.Millisecond
	serverURL, pollEvery, upWithin, lookAfter = func(s *start.Server) string {
		if s != nil && !s.Encrypted() {
			return plain.URL
		}
		return ts.URL
	}, 10*time.Millisecond, time.Second, 50*time.Millisecond
	t.Cleanup(func() { serverURL, pollEvery, upWithin, lookAfter, fullEvery = old, oldPoll, oldUp, oldLook, oldFull })
	return w
}

func (w *world) write(name, s string) string {
	p := filepath.Join(w.dir, name)
	if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
		w.t.Fatal(err)
	}
	return p
}

// things: what exists in the cloud.
func (w *world) things() string {
	m, _ := filepath.Glob(filepath.Join(w.dir, "*~*"))
	for i := range m {
		m[i] = filepath.Base(m[i])
	}
	return strings.Join(m, " ")
}

func (w *world) log() string {
	b, _ := os.ReadFile(filepath.Join(w.dir, "log"))
	os.Remove(filepath.Join(w.dir, "log"))
	return string(b)
}

// run runs a command of this program in this process.
func (w *world) run(f func([]string) (bool, error), stdin string, args ...string) (ok bool, out, errs string) {
	w.t.Helper()
	files := [3]*os.File{}
	for i := range files {
		files[i], _ = os.CreateTemp(w.t.TempDir(), "io")
	}
	io.WriteString(files[0], stdin)
	files[0].Seek(0, 0)
	old := [3]*os.File{os.Stdin, os.Stdout, os.Stderr}
	os.Stdin, os.Stdout, os.Stderr = files[0], files[1], files[2]
	oldShow := showTo
	showTo = os.Stdout
	ok, err := f(args)
	os.Stdin, os.Stdout, os.Stderr, showTo = old[0], old[1], old[2], oldShow
	o, _ := os.ReadFile(files[1].Name())
	e, _ := os.ReadFile(files[2].Name())
	for _, f := range files {
		f.Close()
	}
	if err != nil {
		return false, string(o), string(e) + "tie: " + err.Error()
	}
	return ok, string(o), string(e)
}

const aDigest = "@sha256:0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"

func (w *world) own(cloud string, more ...string) []string {
	return append([]string{cloud, "--image", "ghcr.io/x/y:1" + aDigest, "--manifest", w.build, "--allow", "203.0.113.5"}, more...)
}

// machineIn is the machine that the stand-in for AWS makes: its id and its address
func machineIn(dir string) [2]string {
	if b, err := os.ReadFile(filepath.Join(dir, "machine")); err == nil {
		id, address, _ := strings.Cut(string(b), " ")
		return [2]string{id, address}
	}
	return [2]string{"i-0a0a0a0a", "192.0.2.9"}
}

// imageIn is a machine's image of one's own, as each cloud names it.
func imageIn(cloud string) string {
	if cloud == "aws" {
		return "ami-07070707"
	}
	return "proj/img"
}

func wants(t *testing.T, what, got string, want ...string) {
	t.Helper()
	for _, s := range want {
		if !strings.Contains(got, s) {
			t.Errorf("%s: no %q in\n%s", what, s, got)
		}
	}
}

var accounts = map[string]string{"azure": "Test Sub", "google": "test-project", "aws": "111122223333"}

// up answers /readyz, and nothing else as a TIE server would.
var up = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/readyz" {
		http.Error(w, "no", http.StatusNotFound)
	}
})

func TestStartDryRun(t *testing.T) {
	for id := range accounts {
		w := newWorld(t, up)
		ok, out, errs := w.run(cmdStart, "", w.own(id, "--dry-run", "--name", "tie-a")...)
		if !ok || w.things() != "" {
			t.Fatalf("%s: %v, there is %q\n%s", id, ok, w.things(), errs)
		}
		if l := w.log(); strings.Contains(l, " create ") || strings.Contains(l, "run-instances") {
			t.Errorf("%s: a dry run created something:\n%s", id, l)
		}
		wants(t, id, errs, accounts[id], "203.0.113.5/32", "tie stop tie-a", "$0.10")
		tool := map[string]string{"azure": "az ", "google": "gcloud ", "aws": "aws "}[id]
		for _, l := range strings.Split(strings.TrimSpace(out), "\n") {
			if id == "aws" { // the shell keeps the id of the security group
				l = strings.TrimPrefix(strings.TrimPrefix(l, "TIE_GROUP=$("), "$TIE_GROUP = ")
			}
			if !strings.HasPrefix(l, tool) { // nothing but commands: it can be pasted
				t.Errorf("%s: %q is no command", id, l)
			}
		}
		// pasted by hand it is the same server: verify, list and stop know it
		s, err := load("tie-a")
		if err != nil || s.Token == "" || s.Allow != "203.0.113.5/32" {
			t.Errorf("%s: %+v %v", id, s, err)
		}
	}
}

// Whoever looks at a dry run first can start the same server then. The name of one that ran stays
// with its proofs, and start says where they are.
func TestStartAfterDryRun(t *testing.T) {
	for id := range accounts {
		w := newWorld(t, up)
		args := w.own(id, "--name", "tie-a")
		if ok, _, errs := w.run(cmdStart, "", append(args, "--dry-run")...); !ok {
			t.Fatalf("%s: %s", id, errs)
		}
		if ok, _, errs := w.run(cmdStart, "no\n", args...); ok || !strings.Contains(errs, "nothing was created") {
			t.Errorf("%s: after a dry run start doesn't ask: %v\n%s", id, ok, errs)
		}
		if ok, _, errs := w.run(cmdStop, "", "tie-a"); !ok { // nothing there: still no machine's name
			t.Errorf("%s: %s", id, errs)
		}
		if ok, _, errs := w.run(cmdStart, "no\n", args...); ok || !strings.Contains(errs, "nothing was created") {
			t.Errorf("%s: after stop: %v\n%s", id, ok, errs)
		}
		s, err := load("tie-a")
		if err != nil {
			t.Fatal(err)
		}
		other := *s
		other.Account = "another"
		if err := saveServer(&other); err != nil {
			t.Fatal(err)
		}
		if ok, _, errs := w.run(cmdStart, "no\n", args...); ok || !strings.Contains(errs, "already, for the account another") {
			t.Errorf("%s: another account's: %v\n%s", id, ok, errs)
		}
		s.Address, s.Stopped = "192.0.2.7", time.Time{}
		if err := saveServer(s); err != nil {
			t.Fatal(err)
		}
		if ok, _, errs := w.run(cmdStart, "no\n", args...); ok || !strings.Contains(errs, "there is a tie-a already") {
			t.Errorf("%s: one that runs: %v\n%s", id, ok, errs)
		}
		s.Stopped = time.Now()
		if err := saveServer(s); err != nil {
			t.Fatal(err)
		}
		if ok, _, errs := w.run(cmdStart, "no\n", args...); ok || !strings.Contains(errs, "proofs and answers are in "+filepath.Join(w.home, "tie-a")) {
			t.Errorf("%s: one that ran: %v\n%s", id, ok, errs)
		}
	}
}

func TestStartAsksFirst(t *testing.T) {
	for _, in := range []string{"", "\n", "y\n", "no\n"} {
		w := newWorld(t, up)
		ok, _, errs := w.run(cmdStart, in, w.own("azure")...)
		if ok || w.things() != "" || !strings.Contains(errs, "nothing was created") {
			t.Errorf("%q: %v %q\n%s", in, ok, w.things(), errs)
		}
		if es, _ := os.ReadDir(w.home); len(es) != 0 {
			t.Errorf("%q: something was kept: %v", in, es)
		}
	}
	w := newWorld(t, up)
	if ok, _, errs := w.run(cmdStart, "", w.own("azure", "--yes")...); ok || !strings.Contains(errs, "--yes needs --account") || w.log() != "" {
		t.Errorf("--yes without an account: %v\n%s", ok, errs)
	}
}

// With --wait a full account is asked again, and nothing else is.
func TestStartWaitsForRoom(t *testing.T) {
	const limit = "An error occurred (VcpuLimitExceeded) when calling the RunInstances operation"
	for _, c := range []struct {
		what, fail string
		wait       bool
		tries      int
		want, not  string
	}{
		{"the limit", "once: " + limit, true, 2, "already use up its limit\n\nNo machine runs yet.  Asking again every 1ms.", "It did not work"},
		{"no such machine free", "once: InsufficientInstanceCapacity", true, 2, "AWS has no such machine free\n\nNo machine runs yet", "It did not work"},
		{"without --wait", "once: " + limit, false, 1, "With --wait, start asks again until there is room", "Asking again"},
		{"another reason", "UnauthorizedOperation", true, 1, "UnauthorizedOperation", "Asking again"},
	} {
		w := newWorld(t, up)
		w.write("fail", "ec2 run-instances|"+c.fail)
		args := w.own("aws", "--yes", "--account", accounts["aws"], "--name", "tie-w")
		if c.wait {
			args = append(args, "--wait")
		}
		_, _, errs := w.run(cmdStart, "", args...) // "up" is no TIE server, so in the end all of it goes again
		if n := strings.Count(w.log(), "aws ec2 run-instances"); n != c.tries || w.things() != "" {
			t.Errorf("%s: %d tries, left %q\n%s", c.what, n, w.things(), errs)
		}
		if wants(t, c.what, errs, c.want); strings.Contains(errs, c.not) && c.tries == 1 {
			t.Errorf("%s: %q\n%s", c.what, c.not, errs)
		}
	}
	w := newWorld(t, up)
	if ok, _, errs := w.run(cmdStart, "", w.own("azure", "--wait")...); ok || !strings.Contains(errs, "--wait is for aws and google") {
		t.Errorf("azure: %v\n%s", ok, errs)
	}

	// Ctrl-C while it waits: it stops, and the security group goes too
	if runtime.GOOS == "windows" { // it can't send itself Ctrl-C
		return
	}
	w = newWorld(t, up)
	fullEvery = time.Hour
	w.write("fail", "ec2 run-instances|"+limit)
	go func() {
		for end := time.Now().Add(20 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
			if b, _ := os.ReadFile(filepath.Join(w.dir, "log")); strings.Contains(string(b), "run-instances") {
				break
			}
		}
		time.Sleep(200 * time.Millisecond)
		p, _ := os.FindProcess(os.Getpid())
		p.Signal(os.Interrupt)
	}()
	ok, _, errs := w.run(cmdStart, "", w.own("aws", "--yes", "--account", accounts["aws"], "--name", "tie-w", "--wait")...)
	if ok || w.things() != "" || !strings.Contains(errs, "Nothing of it is left") {
		t.Errorf("Ctrl-C: %v, left %q\n%s", ok, w.things(), errs)
	}
}

// Whatever goes wrong on the way, nothing stays.
func TestStartCleansUp(t *testing.T) {
	down := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "loading", http.StatusServiceUnavailable) })
	for _, c := range []struct {
		what, cloud, fail string
		h                 http.Handler
		want              string
	}{
		{"the first command", "azure", "group create|no rights", up, "no rights"},
		{"the machine", "azure", "vm create|no capacity", up, "no capacity"},
		{"the machine", "google", "compute instances create|ZONE_RESOURCE_POOL_EXHAUSTED", up, "EXHAUSTED"},
		{"the subnet", "google", "compute networks subnets create|quota", up, "quota"},
		{"the machine", "aws", "ec2 run-instances|InsufficientInstanceCapacity", up, "InsufficientInstanceCapacity"},
		{"it never comes up", "azure", "", down, "\n  tie: the image was \\x1b[31mnot found\n"},
		{"it can't start", "google", "", down, "the server does not start in the machine"},
		{"no TIE server", "azure", "", up, "404"},
		{"no TIE server", "google", "", up, "404"},
		{"no TIE server", "aws", "", up, "404"},
	} {
		w := newWorld(t, c.h)
		if c.fail != "" {
			w.write("fail", c.fail)
		}
		ok, out, errs := w.run(cmdStart, "", w.own(c.cloud, "--yes", "--account", accounts[c.cloud], "--name", "tie-b")...)
		if ok || w.things() != "" {
			t.Errorf("%s, %s: %v, left %q\n%s", c.cloud, c.what, ok, w.things(), errs)
		}
		wants(t, c.cloud+", "+c.what, errs, c.want, "Nothing of it is left", "no server was started")
		if strings.Contains(out+errs, "\x1b") {
			t.Errorf("%s, %s: the console reaches the terminal as it is", c.cloud, c.what)
		}
		if s, err := load("tie-b"); err != nil || s.Token != "" || s.Stopped.IsZero() {
			t.Errorf("%s, %s: kept %+v %v", c.cloud, c.what, s, err)
		}
		if exists(filepath.Join(w.home, "tie-b", "cloud-init.yaml")) {
			t.Errorf("%s, %s: the user data with the token is still there", c.cloud, c.what)
		}
	}
}

// When it can't clean up, it says what is left and where.
func TestStartSaysWhatIsLeft(t *testing.T) {
	for id, fail := range map[string]string{"azure": "group delete|locked", "google": "compute networks delete|in use", "aws": "ec2 delete-security-group|DependencyViolation"} {
		w := newWorld(t, up)
		w.write("fail", fail)
		ok, _, errs := w.run(cmdStart, "", w.own(id, "--yes", "--account", accounts[id], "--name", "tie-c")...)
		if ok || w.things() == "" {
			t.Fatalf("%s: %v %q", id, ok, w.things())
		}
		wants(t, id, errs, "STILL THERE", accounts[id], "tie stop tie-c", fail[strings.Index(fail, "|")+1:])
		os.Remove(filepath.Join(w.dir, "fail"))
		if ok, _, errs := w.run(cmdStop, "yes\n", "tie-c"); !ok || w.things() != "" {
			t.Errorf("%s: stop afterwards: %v, left %q\n%s", id, ok, w.things(), errs)
		}
	}
}

func TestListAndStop(t *testing.T) {
	for id := range accounts {
		w := newWorld(t, up)
		// --keep: the check fails here, and the machine stays
		if ok, _, errs := w.run(cmdStart, "", w.own(id, "--yes", "--account", accounts[id], "--name", "tie-d", "--dry-run")...); !ok {
			t.Fatalf("%s: %s", id, errs)
		}
		s, _ := load("tie-d")
		c, _ := start.ByID(id)
		cmds, err := c.Create(s, filepath.Join(w.home, "tie-d", "cloud-init.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		if err := byHand(t, s, cmds); err != nil {
			t.Fatal(err)
		}
		_, out, errs := w.run(cmdList, "")
		wants(t, id+" list", out+errs, "tie-d", "running", "192.0.2.", accounts[id])
		_, out, _ = w.run(cmdList, "", id)
		wants(t, id+" list "+id, out, "tie-d", "running")

		before := w.things()
		w.log()
		ok, out, errs := w.run(cmdStop, "", "tie-d", "--dry-run")
		if !ok || w.things() != before || !strings.Contains(out, "delete") || !strings.Contains(errs, "Nothing was changed") {
			t.Errorf("%s stop --dry-run: %v\n%s%s", id, ok, out, errs)
		}
		if ok, _, errs := w.run(cmdStop, "no\n", "tie-d"); ok || w.things() != before || !strings.Contains(errs, "nothing was deleted") {
			t.Errorf("%s: a no: %v %q", id, ok, w.things())
		}
		os.RemoveAll(filepath.Join(w.home, "tie-d")) // another computer
		if ok, _, errs := w.run(cmdStop, "yes\n", "tie-d"); ok || !strings.Contains(errs, "--cloud CLOUD") {
			t.Errorf("%s: %v %s", id, ok, errs)
		}
		if ok, _, errs := w.run(cmdStop, "yes\n", "tie-d", "--cloud", id, "--account", accounts[id]); !ok || w.things() != "" {
			t.Errorf("%s: %v, left %q\n%s", id, ok, w.things(), errs)
		}
		if ok, _, errs := w.run(cmdStop, "yes\n", "tie-d"); !ok || !strings.Contains(errs, "There is nothing of tie-d") {
			t.Errorf("%s: a second time: %v %s", id, ok, errs)
		}
	}
}

// Two starts of one name at the same moment: both have looked, and there was nothing. The one that comes
// second fails or has its own, and what it cleans up is its own alone.
func TestTwoStartsOfOneName(t *testing.T) {
	for id := range accounts {
		w := newWorld(t, up)
		c, _ := start.ByID(id)
		var both [2]*start.Server
		for i := range both {
			if ok, _, errs := w.run(cmdStart, "", w.own(id, "--account", accounts[id], "--name", "tie-r", "--dry-run")...); !ok {
				t.Fatalf("%s: %s", id, errs)
			}
			both[i], _ = load("tie-r")
			if len(both[i].Run) != 32 {
				t.Fatalf("%s: run %q", id, both[i].Run)
			}
		}
		if both[0].Run == both[1].Run {
			t.Fatalf("%s: one number twice", id)
		}
		init := filepath.Join(w.home, "tie-r", "cloud-init.yaml")
		make := func(s *start.Server) (failed bool) {
			cmds, err := c.Create(s, init)
			if err != nil {
				t.Fatal(err)
			}
			return byHand(t, s, cmds) != nil
		}
		if make(both[0]) {
			t.Fatalf("%s: the first one failed\n%s", id, w.log())
		}
		first := w.things()
		if id != "azure" { // a third start names the first one's machine, and no command that deletes its disk
			ok, _, errs := w.run(cmdStart, "", w.own(id, "--account", accounts[id], "--name", "tie-r", "--yes")...)
			if ok || w.things() != first || !strings.Contains(errs, "there is a machine") || strings.Contains(errs, "yours to delete") {
				t.Errorf("%s: beside a running one: %v %s", id, ok, errs)
			}
		}
		if failed := make(both[1]); failed == (id == "azure") { // (there each has a resource group of its own)
			t.Errorf("%s: the second one failed: %v", id, failed)
		}
		if id == "azure" { // from another computer nobody can say which one is meant
			os.RemoveAll(filepath.Join(w.home, "tie-r"))
			before := w.things()
			if ok, _, errs := w.run(cmdStop, "yes\n", "tie-r", "--cloud", id, "--account", accounts[id]); ok || w.things() != before || !strings.Contains(errs, "2 different starts") {
				t.Errorf("azure: two of one name: %v %s", ok, errs)
			}
		}
		if err := remove(c, both[1]); err != nil {
			t.Errorf("%s: %v", id, err)
		}
		if w.things() != first {
			t.Errorf("%s: the first one had %q, and after the second one's cleaning up there is %q", id, first, w.things())
		}
		// the server's own is found and deleted as ever, and there is nothing left of it
		if err := remove(c, both[0]); err != nil || w.things() != "" {
			t.Errorf("%s: %v, left %q", id, err, w.things())
		}
	}
}

// On one computer they share a directory: the second one touches nothing in it.
func TestStartOfANameAtWork(t *testing.T) {
	w := newWorld(t, up)
	dir := filepath.Join(w.home, "tie-w")
	if ok, _, errs := w.run(cmdStart, "", w.own("google", "--account", accounts["google"], "--name", "tie-w", "--dry-run")...); !ok || exists(filepath.Join(dir, starting)) {
		t.Fatalf("%v %s", ok, errs)
	}
	old, _ := load("tie-w")
	os.WriteFile(filepath.Join(dir, starting), nil, 0o600)
	before, _ := os.ReadFile(filepath.Join(dir, "server.json"))
	ok, _, errs := w.run(cmdStart, "", w.own("google", "--yes", "--account", accounts["google"], "--name", "tie-w")...)
	after, _ := os.ReadFile(filepath.Join(dir, "server.json"))
	if ok || !strings.Contains(errs, "another tie start is making tie-w") || string(before) != string(after) || w.things() != "" {
		t.Errorf("one is at work: %v %q\n%s", ok, w.things(), errs)
	}
	// one that was cut off: stop clears it away
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-w"); !ok || exists(filepath.Join(dir, starting)) {
		t.Errorf("stop: %v %s", ok, errs)
	}
	// another one has been here since this one looked
	if _, err := claim(dir, old); err == nil || !strings.Contains(err.Error(), "in the meantime") || exists(filepath.Join(dir, starting)) {
		t.Errorf("changed since: %v", err)
	}
	if _, err := claim(dir, nil); err == nil {
		t.Error("there since: taken")
	}
	now, _ := load("tie-w")
	release, err := claim(dir, now)
	if err != nil {
		t.Fatal(err)
	}
	release()
	if exists(filepath.Join(dir, starting)) {
		t.Error("not released")
	}
}

// A disk has a name and no mark. Only the machine's own goes, with the machine.
func TestDiskOfTheSameName(t *testing.T) {
	for zone, said := range map[string]bool{"us-central1-a": true, "europe-west1-b": false} {
		w := newWorld(t, up)
		w.write("fail", "compute instances create|The resource 'projects/p/zones/us-central1-a/disks/tie-k' already exists")
		// it comes after start has looked
		c, _ := start.ByID("google")
		if ok, _, errs := w.run(cmdStart, "", w.own("google", "--account", accounts["google"], "--name", "tie-k", "--dry-run")...); !ok {
			t.Fatal(errs)
		}
		s, _ := load("tie-k")
		cmds, _ := c.Create(s, filepath.Join(w.home, "tie-k", "cloud-init.yaml"))
		for _, a := range cmds[:3] {
			if _, err := runner.Run(t.Context(), a...); err != nil {
				t.Fatal(err)
			}
		}
		disk := w.write("disks~tie-k", zone)
		w.log()
		ok, _, errs := w.run(cmdStop, "yes\n", "tie-k")
		if !ok || w.things() != "disks~tie-k" || !exists(disk) || strings.Contains(w.log(), "disks delete") {
			t.Errorf("%s: %v, left %q\n%s", zone, ok, w.things(), errs)
		}
		if strings.Contains(errs, "there is a disk tie-k in "+zone) != said {
			t.Errorf("%s: %s", zone, errs)
		}
	}
}

// A tool that says nothing has not said that there is nothing.
func TestNoAnswerIsNoAnswer(t *testing.T) {
	for id, cmd := range map[string]string{"azure": "group list", "google": "compute instances list", "aws": "ec2 describe-instances"} {
		w := newWorld(t, up)
		c, _ := start.ByID(id)
		if ok, _, errs := w.run(cmdStart, "", w.own(id, "--account", accounts[id], "--name", "tie-n", "--dry-run")...); !ok {
			t.Fatal(errs)
		}
		s, _ := load("tie-n")
		w.write("mute", cmd)
		if left, err := c.Left(t.Context(), runner, s); err == nil || !strings.Contains(err.Error(), "no answer") {
			t.Errorf("%s: %v %v", id, left, err)
		}
		if ok, _, errs := w.run(cmdStop, "yes\n", "tie-n"); ok {
			t.Errorf("%s: stop: %s", id, errs)
		}
	}
}

// Something of the same name that start did not make is neither used nor deleted.
func TestLeavesOthersAlone(t *testing.T) {
	for id, thing := range map[string]string{"azure": "group~tie-e", "google": "networks~tie-e", "aws": "sg~tie-e"} {
		w := newWorld(t, up)
		w.write(thing, "foreign")
		ok, _, errs := w.run(cmdStart, "", w.own(id, "--yes", "--account", accounts[id], "--name", "tie-e")...)
		if ok || !strings.Contains(errs, "was not made by tie start") || w.things() != thing {
			t.Errorf("%s start: %v %q\n%s", id, ok, w.things(), errs)
		}
		ok, _, errs = w.run(cmdStop, "yes\n", "tie-e", "--cloud", id, "--account", accounts[id])
		if ok || !strings.Contains(errs, "was not made by tie start") || w.things() != thing {
			t.Errorf("%s stop: %v %q\n%s", id, ok, w.things(), errs)
		}
	}
	w := newWorld(t, up)
	w.write("disks~tie-e", "")
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-e", "--cloud", "google", "--account", "test-project"); ok || w.things() == "" {
		t.Errorf("a disk that is somebody's: %v %s", ok, errs)
	}
}

func TestStartSaysWhatToDo(t *testing.T) {
	for _, c := range []struct {
		what, cloud, fail string
		args              []string
		want              string
	}{
		{"not signed in", "azure", "account show|ERROR: Please run 'az login' to setup account.", nil, `Run "az login"`},
		{"signed out", "google", "projects describe|Please run: $ gcloud auth login", nil, `Run "gcloud auth login"`},
		{"no such project", "google", "projects describe|ERROR: (gcloud.projects.describe) [me@example.com] does not have permission to access projects instance [test-project] (or it may not exist)", nil,
			"there is no project test-project, or me@example.com may not see it"},
		{"no such zone", "google", "compute machine-types describe|ERROR: Could not fetch resource:\n - Invalid value for field 'zone': 'us-central1-z'. Unknown zone.", []string{"--zone", "us-central1-z"},
			"there is no n2d-standard-2 in us-central1-z: give another --zone"},
		{"several lines", "google", "compute regions describe|ERROR: Could not fetch resource:\n - Try again", nil, "Could not fetch resource: - Try again"},
		{"signed out", "aws", "sts|Unable to locate credentials", nil, `Run "aws login"`},
		{"another account", "aws", "", []string{"--account", "999"}, "signed in to the account 111122223333, not 999"},
		{"no such subscription", "azure", "", []string{"--account", "nope"}, "'nope' not found"},
		{"the service is off", "google", "compute instances list|SERVICE_DISABLED", nil, "gcloud services enable compute.googleapis.com --project=test-project"},
		{"everyone", "azure", "", []string{"--allow", "0.0.0.0/0"}, "not everyone"},
		{"a name for a shell", "azure", "", []string{"--name", "tie-a;rm"}, "is no name for a server"},
		{"a region for a shell", "azure", "", []string{"--region", "$(x)"}, "no region or zone"},
		{"a region without it", "aws", "", []string{"--region", "us-west-2"}, "us-east-2 or eu-west-1"},
		{"a word too many", "azure", "", []string{"x", "--region", "eastus"}, `"x" is no option`},
		{"no such cloud", "ibm", "", nil, "azure, google or aws"},
	} {
		w := newWorld(t, up)
		if c.fail != "" {
			w.write("fail", c.fail)
		}
		args := w.own(c.cloud, "--dry-run")
		if slices.Contains(c.args, "--allow") {
			args = slices.DeleteFunc(args, func(s string) bool { return s == "--allow" || s == "203.0.113.5" })
		}
		if ok, _, errs := w.run(cmdStart, "", append(args, c.args...)...); ok || !strings.Contains(errs, c.want) {
			t.Errorf("%s, %s: %v, want %q\n%s", c.cloud, c.what, ok, c.want, errs)
		}
	}
	w := newWorld(t, up)
	w.write("quota", "0")
	if ok, _, errs := w.run(cmdStart, "", w.own("azure", "--dry-run")...); ok || !strings.Contains(errs, "have 0 of its DCasv5 machines") {
		t.Errorf("no quota: %v\n%s", ok, errs)
	}
	w.write("quota", "")
	if ok, _, errs := w.run(cmdStart, "", w.own("google", "--dry-run")...); ok || !strings.Contains(errs, "CPUS_ALL_REGIONS of the project test-project is 32 in all regions together, and 32 are in use") {
		t.Errorf("no quota at Google: %v\n%s", ok, errs)
	}
	t.Setenv("PATH", t.TempDir())
	for id, want := range map[string]string{"azure": "https://aka.ms/azure-cli", "google": "https://cloud.google.com/sdk", "aws": "https://aws.amazon.com/cli"} {
		if ok, _, errs := w.run(cmdStart, "", w.own(id)...); ok || !strings.Contains(errs, want) {
			t.Errorf("%s: no tool: %v\n%s", id, ok, errs)
		}
	}
	if ok, _, errs := w.run(cmdStart, "", "azure", "--model", "qwen3-4b"); ok || !strings.Contains(errs, "built from source") {
		t.Errorf("a build without images: %v\n%s", ok, errs)
	}
}

// The images without an operating system: what is created, what is said, and what is
// refused. That their proof passes is checked with recorded evidence (internal/attest/verify)
// bothErrs on the clouds.
func TestStartNoOS(t *testing.T) {
	read := func(n string) string {
		b, err := os.ReadFile(testdata + "nitrotpm-bm-" + n)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	e := verify.ImageExpect{ImageDigest: strings.Repeat("5a", 48), ImageDigest256: strings.Repeat("5a", 32), Config: read("LLM.CFG") + "engine_args=--exact\n", Manifest: read("BUILD.JSON")}
	fast := e
	fast.Config = read("LLM.CFG")
	// what a comment says, or a line that a later one replaces, the image doesn't do (verify.Settings)
	remark, replaced, elsewhere := fast, e, e
	remark.Config += "# was: engine_args= --exact\n"
	replaced.Config += "engine_args=\n"
	elsewhere.HTTPS, elsewhere.Config = true, e.Config+"port=8443\nport=8080\n# port=8443\n"
	healthy := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.Error(w, "no", http.StatusNotFound)
		}
	})
	for _, c := range []struct {
		what, cloud string
		expect      verify.ImageExpect
		args        []string
		code        bool
		want        []string // in what is said, and then in what is run
		run         []string
	}{
		{"azure", "azure", e, []string{"--no-os", "--dry-run"}, true, []string{"port 8080", "NOT ENCRYPTED: the token and the chats can be read on the way", "no operating system"},
			[]string{"--specialized", "--enable-secure-boot false", "--user-data ", "--destination-port-ranges 8080"}},
		{"google", "google", e, []string{"--no-os", "--dry-run"}, true, []string{"Intel TDX", "c3-standard-4", "$0.23"},
			[]string{"--confidential-compute-type=TDX", "--boot-disk-size=10GB", "nic-type=GVNIC", "--image=img", "--image-project=proj", "--rules=tcp:8080"}},
		{"g4", "google", fast, []string{"--gpu", "g4-standard-48", "--off-after", "2h", "--dry-run"}, true,
			[]string{"NVIDIA RTX PRO 6000 Blackwell, 96 GB, in confidential mode, no operating system", "a confidential VM on AMD SEV", "us-central1-f", "about $5.03 an hour, $121 a day", "Google Cloud deletes it 2 hours after its start"},
			[]string{"--machine-type=g4-standard-48", "--zone=us-central1-f", "--confidential-compute-type=SEV", "--shielded-vtpm", "--boot-disk-type=hyperdisk-balanced", "--boot-disk-size=10GB", "--image=img", "--image-project=proj", "--max-run-duration=120m --instance-termination-action=DELETE", "--rules=tcp:8080"}},
		{"g4, Spot", "google", fast, []string{"--gpu", "g4-standard-48", "--spot", "--zone", "us-east4-b", "--dry-run"}, true, []string{"Google can take it back at any time", "us-east4-b", "not known"},
			[]string{"--provisioning-model=SPOT --instance-termination-action=DELETE"}},
		{"g4, a zone without", "google", fast, []string{"--gpu", "g4-standard-48", "--zone", "us-central1-b", "--dry-run"}, false, []string{"no g4-standard-48 with its GPU in confidential mode in us-central1-b.  It has them in us-central1-f, "}, nil},
		{"g4 with 2 GPUs", "google", fast, []string{"--gpu", "g4-standard-96", "--dry-run"}, false, []string{"on google it is g4-standard-48"}, nil},
		{"AWS's machine", "google", fast, []string{"--gpu", "g6.xlarge", "--dry-run"}, false, []string{"on google it is g4-standard-48"}, nil},
		{"Google's machine", "aws", fast, []string{"--gpu", "g4-standard-48", "--dry-run"}, false, []string{"tie start google --gpu g4-standard-48"}, nil},
		{"Spot", "aws", fast, []string{"--gpu", "g6.xlarge", "--spot", "--dry-run"}, false, []string{"--spot is for google with --gpu"}, nil},
		{"no TIE server", "google", fast, []string{"--gpu", "g4-standard-48", "--yes", "--account", "test-project"}, false, []string{"404", "Nothing of it is left"}, nil},
		{"aws", "aws", e, []string{"--no-os", "--dry-run"}, false, []string{"on aws there is --gpu"}, nil},
		{"g6.xlarge", "aws", fast, []string{"--gpu", "g6.xlarge", "--dry-run"}, true, []string{"NVIDIA L4", "not a confidential VM", "us-west-2", "about $0.84 an hour, $20 a day (AWS's list price of December 2026, with the address and the disk at 600 MB/s)", "  once     about $0.05, for AWS to fetch the image's disk quickly (13 GB)"},
			[]string{"--image-id ami-07070707", "DeviceName=/dev/xvda,Ebs={VolumeInitializationRate=300,VolumeType=gp3,Throughput=600,DeleteOnTermination=true}", "--instance-type g6.xlarge", "HttpTokens=required"}},
		{"g5.xlarge", "aws", fast, []string{"--gpu", "g5.xlarge", "--dry-run"}, true, []string{"NVIDIA A10G, 24 GB, no operating system.  It is not a confidential VM\n", "$1.03"}, []string{"g5.xlarge", "Throughput=437"}},
		{"g6e.xlarge", "aws", fast, []string{"--gpu", "g6e.xlarge", "--dry-run"}, true, []string{"NVIDIA L40S, 48 GB, no operating system.  It is not a confidential VM\n", "$1.89"}, []string{"g6e.xlarge", "Throughput=600"}},
		{"g7.2xlarge", "aws", fast, []string{"--gpu", "g7.2xlarge", "--dry-run"}, true, []string{"NVIDIA RTX PRO 4500 Blackwell, 32 GB, no operating system.  It is not a confidential VM\n", "$2.55"}, []string{"g7.2xlarge", "Throughput=600"}},
		{"g7e.2xlarge", "aws", fast, []string{"--gpu", "g7e.2xlarge", "--dry-run"}, true, []string{"NVIDIA RTX PRO 6000 Blackwell, 96 GB, no operating system.  It is not a confidential VM\n", "$3.40"}, []string{"g7e.2xlarge", "Throughput=600"}},
		{"g5.2xlarge", "aws", fast, []string{"--gpu", "g5.2xlarge", "--dry-run"}, true, []string{"NVIDIA A10G", "NOT TESTED YET", "price    not known"}, []string{"g5.2xlarge"}},
		{"any", "aws", fast, []string{"--gpu", "auto", "--dry-run"}, false, []string{"--image needs --gpu with a machine type"}, nil},
		{"four GPUs", "aws", fast, []string{"--gpu", "g6.12xlarge", "--dry-run"}, false, []string{"with one GPU"}, nil},
		{"on azure", "azure", fast, []string{"--gpu", "g6.xlarge", "--dry-run"}, false, []string{"--gpu is for aws"}, nil},
		{"both", "aws", fast, []string{"--gpu", "g6.xlarge", "--no-os"}, false, []string{"leave out --no-os"}, nil},
		{"fast mode", "azure", fast, []string{"--no-os", "--dry-run"}, false, []string{"does not run in exact mode"}, nil},
		{"exact mode in a comment", "azure", remark, []string{"--no-os", "--dry-run"}, false, []string{"does not run in exact mode"}, nil},
		{"exact mode, and then not", "azure", replaced, []string{"--no-os", "--dry-run"}, false, []string{"does not run in exact mode"}, nil},
		{"another port behind that one", "azure", elsewhere, []string{"--no-os", "--dry-run"}, false, []string{"doesn't listen where this program looks for it"}, nil},
		{"no TIE server", "azure", e, []string{"--no-os", "--yes", "--account", "Test Sub"}, false, []string{"404", "Nothing of it is left"}, nil},
		{"no TIE server", "google", e, []string{"--no-os", "--yes", "--account", "test-project"}, false, []string{"404", "Nothing of it is left"}, nil},
		{"no TIE server", "aws", fast, []string{"--gpu", "g6.xlarge", "--yes", "--account", "111122223333"}, false, []string{"404", "Nothing of it is left"}, nil},
	} {
		w := newWorld(t, healthy)
		w.write("tpm", "v2.0")
		b, err := c.expect.JSON()
		if err != nil {
			t.Fatal(err)
		}
		args := append([]string{c.cloud, "--image", imageIn(c.cloud), "--expect", w.write("x.expect.json", string(b)), "--allow", "203.0.113.5", "--plain-http"}, c.args...)
		ok, out, errs := w.run(cmdStart, "", args...)
		if ok != c.code || w.things() != "" {
			t.Errorf("%s, %s: %v, left %q\n%s", c.cloud, c.what, ok, w.things(), errs)
		}
		wants(t, c.cloud+", "+c.what, errs, c.want...)
		wants(t, c.cloud+", "+c.what, out, c.run...)
	}
	b, _ := fast.JSON()
	args := func(w *world) []string {
		return []string{"aws", "--gpu", "g6.xlarge", "--plain-http", "--dry-run", "--allow", "203.0.113.5", "--image", "ami-07070707", "--expect", w.write("x.expect.json", string(b))}
	}
	// a G4: what Google says no to, before anything is made and after
	for _, c := range []struct{ file, text, want string }{
		{"nogpu", "", "Google's quota GPUS_ALL_REGIONS of the project test-project is 0 in all regions together"},
		{"fail", "compute instances create|ERROR: Quota 'GPUS_PER_GPU_FAMILY' exceeded.  Limit: 0.0 in region us-central1.", "the project's quota for this GPU is too small"},
		{"fail", "compute instances create|ERROR: ZONE_RESOURCE_POOL_EXHAUSTED", "Google Cloud has no such machine free in this zone.  With --wait, start asks again until there is room.  Another --zone may have one"},
	} {
		w := newWorld(t, healthy)
		w.write(c.file, c.text)
		if ok, _, errs := w.run(cmdStart, "", "google", "--gpu", "g4-standard-48", "--plain-http", "--yes", "--account", "test-project", "--allow", "203.0.113.5", "--image", "proj/img",
			"--expect", w.write("x.expect.json", string(b))); ok || w.things() != "" || !strings.Contains(errs, c.want) {
			t.Errorf("%s: %v, left %q\n%s", c.want, ok, w.things(), errs)
		}
	}
	large := newWorld(t, healthy) // an image that is larger than the least disk
	large.write("disk-gb", "19")
	if ok, out, errs := large.run(cmdStart, "", "google", "--gpu", "g4-standard-48", "--plain-http", "--dry-run", "--allow", "203.0.113.5", "--image", "proj/img",
		"--expect", large.write("x.expect.json", string(b))); !ok || !strings.Contains(out, "--boot-disk-size=19GB") {
		t.Errorf("an image of 19 GB: %v\n%s%s", ok, out, errs)
	}
	w := newWorld(t, healthy) // an AMI from before
	if ok, _, errs := w.run(cmdStart, "", args(w)...); ok || !strings.Contains(errs, "has no TPM, so it can't prove anything") {
		t.Errorf("no TPM: %v\n%s", ok, errs)
	}
	w.write("tpm", "v2.0")
	w.write("quota", "")
	if ok, _, errs := w.run(cmdStart, "", args(w)...); ok || !strings.Contains(errs, "may have 0 vCPUs of G machines") {
		t.Errorf("no quota: %v\n%s", ok, errs)
	}
	w = newWorld(t, healthy)
	w.write("tpm", "v2.0")
	w.write("fail", "ec2 run-instances|Parameter validation failed:\nUnknown parameter in BlockDeviceMappings[0].Ebs: \"VolumeInitializationRate\", must be one of: DeleteOnTermination, Iops")
	real := append(slices.DeleteFunc(args(w), func(s string) bool { return s == "--dry-run" }), "--yes", "--account", "111122223333")
	if ok, _, errs := w.run(cmdStart, "", real...); ok || w.things() != "" || !strings.Contains(errs, "this aws command-line tool is too old") {
		t.Errorf("an old tool: %v, left %q\n%s", ok, w.things(), errs)
	}
	w = newWorld(t, healthy)
	if ok, _, errs := w.run(cmdStart, "", "azure", "--no-os", "--plain-http", "--image", "x", "--dry-run"); ok || !strings.Contains(errs, "--image needs --expect") {
		t.Errorf("no expectation: %v\n%s", ok, errs)
	}
}

// An image without an operating system that has HTTPS: its port, no warning, and evidence
// for whoever asks, so that the token can wait for the check.
func TestStartNoOSWithHTTPS(t *testing.T) {
	image := func(config string) string {
		b, _ := (&verify.ImageExpect{ImageDigest: strings.Repeat("5a", 48), Config: "engine_args=--exact\n" + config, Manifest: "{}", HTTPS: true}).JSON()
		return string(b)
	}
	for cloud, kind := range map[string][]string{"azure": {"--no-os"}, "google": {"--no-os"}, "aws": {"--gpu", "g6.xlarge"}, "google ": {"--gpu", "g4-standard-48"}} {
		cloud = strings.TrimSpace(cloud)
		w := newWorld(t, up)
		w.write("tpm", "v2.0")
		args := append([]string{cloud, "--dry-run", "--name", "tie-n", "--allow", "203.0.113.5", "--image", imageIn(cloud), "--expect", w.write("e", image("port=8443\n"))}, kind...)
		ok, out, errs := w.run(cmdStart, "", args...)
		if !ok || strings.Contains(errs, "NOT ENCRYPTED") {
			t.Errorf("%s: %v\n%s", cloud, ok, errs)
		}
		wants(t, cloud, errs, "port 8443 (https)")
		wants(t, cloud, out, "8443", "user-data.txt")
		s, err := load("tie-n")
		if err != nil {
			t.Fatal(err)
		}
		if s.Address = "203.0.113.9"; s.URL() != "https://203.0.113.9:8443" {
			t.Error(s.URL())
		}
		if _, b, _ := s.UserData(); string(b) != "TIE_API_KEY="+s.Token+map[bool]string{true: "\nTIE_EXACT=1"}[kind[0] == "--gpu"]+"\nTIE_ATTEST_OPEN=1\n" {
			t.Errorf("%q", b)
		}
		os.RemoveAll(filepath.Join(w.home, "tie-n"))
		if ok, _, errs := w.run(cmdStart, "", append(args, "--plain-http")...); !ok || !strings.Contains(errs, "--plain-http changes nothing") || !strings.Contains(errs, "port 8443 (https)") {
			t.Errorf("an option from before: %v\n%s", ok, errs)
		}
		os.RemoveAll(filepath.Join(w.home, "tie-n"))
		w.write("e", image("port=8080\n"))
		if ok, _, errs := w.run(cmdStart, "", args...); ok || !strings.Contains(errs, "port=8443 in its LLM.CFG") {
			t.Errorf("another port: %v\n%s", ok, errs)
		}
	}
}

// The GPU container on Linux: HTTPS and no proof. The token goes only to the machine whose
// console names the connection's key.
func TestStartNoProof(t *testing.T) {
	defer func(b []byte) { start.ImagesJSON = b }(start.ImagesJSON)
	const digest = "@sha256:0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
	start.ImagesJSON = []byte(`{"images":[{"model":"small","image":"ghcr.io/x/small` + digest + `","manifest":"{}"},
{"model":"big","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-big","owner":"111122223333","expect":{"config":"c"},"cards":["g6e"]},
{"model":"big","kind":"gpu-container","cloud":"aws","image":"ghcr.io/x/big` + digest + `","cards":["g6","g6e"],"disk_gb":50},
{"model":"box","kind":"gpu-container","cloud":"aws","image":"ghcr.io/x/box` + digest + `","cards":["g5"],"disk_gb":50}]}`)
	tokens, loading := 0, 0
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if a := r.Header.Get("Authorization"); a != "" {
			tokens++
			if s, _ := load("tie-n"); s == nil || a != "Bearer "+s.Token {
				t.Errorf("another token: %q", a)
			}
		}
		switch r.URL.Path {
		case "/readyz":
			if loading++; loading < 20 { // some answers before it is ready
				w.WriteHeader(http.StatusServiceUnavailable)
				io.WriteString(w, `{"error":{"message":"downloading the model file: 1 of 2 GB\u001b[2J"}}`)
			}
		case "/v1/chat/completions":
			io.WriteString(w, `{"choices":[{"message":{"content":"A VM."}}]}`)
		}
	})
	aws := func(more ...string) []string {
		return append([]string{"aws", "--allow", "203.0.113.5", "--yes", "--account", "111122223333", "--name", "tie-n"}, more...)
	}
	w := newWorld(t, h)
	upWithin, lookAfter = 5*time.Minute, 20*time.Millisecond // (the race detector on a busy machine is slow)
	cl := newClient(true)
	cl.request("GET", serverURL(nil)+"/readyz", "", nil)
	w.write("console", fmt.Sprintf("[   40.1] tie-gpu[90]: NVIDIA L4\r\n[   51.2] tie-tls-key[99]: %x\r\n", cl.peer))
	ok, out, errs := w.run(cmdStart, "", aws("--model", "big", "--no-proof")...)
	if !ok || !strings.Contains(w.things(), "ec2~tie-n") || tokens != 1 {
		t.Fatalf("%v, there is %q, the token was sent %d times\n%s%s", ok, w.things(), tokens, out, errs)
	}
	wants(t, "said", errs, "g6.xlarge, with one NVIDIA L4, 24 GB, Ubuntu 24.04 with NVIDIA's driver, 50 GB of disk", "port 8443 (https)", "proves   nothing", "about $0.84 an hour", "\n  the server says: downloading the model file: 1 of 2 GB\\x1b[2J")
	wants(t, "the answer", out, "A: A VM.", "Nothing proves what runs on it", "tie stop tie-n")
	wants(t, "run", w.log(), "--instance-type g6.xlarge", "ubuntu/server/24.04", "Ebs={VolumeSize=50,VolumeType=gp3,Throughput=600,DeleteOnTermination=true}", "--port 8443")
	if b, _ := os.ReadFile(filepath.Join(w.home, "tie-n", "curl.conf")); !strings.Contains(string(b), "pinnedpubkey") {
		t.Errorf("curl.conf: %s", b)
	}

	// again: the key is known, and the console isn't asked. After a restart it is
	verify := func(args []string) (bool, error) { return verifyNamed("tie-n", args) }
	if ok, out, errs := w.run(verify, ""); ok || !strings.Contains(out, "A: A VM.") || !strings.Contains(out, "NOT verified") || strings.Contains(w.log(), "get-console-output") {
		t.Errorf("verify: %v\n%s%s", ok, out, errs)
	}
	for _, c := range []struct{ console, want string }{
		{"[  1.0] tie-tls-key[9]: " + strings.Repeat("0a", 32) + "\n", "another server answers at this address"},
		{"", "shows no key on the machine's console"},
	} {
		s, err := load("tie-n")
		if err != nil {
			t.Fatal(err)
		}
		s.TLSKey = strings.Repeat("0b", 32)
		saveServer(s)
		w.write("console", c.console)
		before := tokens
		if ok, _, errs := w.run(verify, ""); ok || !strings.Contains(errs, c.want) || tokens != before {
			t.Errorf("%q: %v, the token was sent %d times\n%s", c.console, ok, tokens-before, errs)
		}
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-n"); !ok || w.things() != "" {
		t.Errorf("stop: %v %q\n%s", ok, w.things(), errs)
	}

	for _, c := range []struct {
		what string
		args []string
		want []string
	}{
		{"which way", aws("--model", "big"), []string{"tie start aws --model big --gpu auto --plain-http\n      on g6e.xlarge", "tie start aws --model big --no-proof\n      on g6.xlarge"}},
		{"one way", aws("--model", "box"), []string{"tie start aws --model box --no-proof\n      on g5.xlarge"}},
		{"no proof of this one", aws("--model", "box", "--gpu", "auto", "--plain-http"), []string{"box runs with --no-proof, on g5.xlarge"}},
		{"another card", aws("--model", "box", "--gpu", "g6.xlarge", "--no-proof"), []string{"box has not run on an NVIDIA L4 this way", "g5.xlarge (NVIDIA A10G)"}},
		{"a proof all the same", aws("--model", "box", "--no-proof", "--expect", "x"), []string{"it proves nothing"}},
		{"plain", aws("--model", "box", "--no-proof", "--plain-http"), []string{"this server has HTTPS"}},
		{"a name that can move", aws("--image", "x/y:1", "--no-proof", "--gpu", "g6.xlarge"), []string{"give it with its digest"}},
		{"on google", []string{"google", "--model", "box", "--no-proof"}, []string{"--no-proof is for aws"}},
		{"its own", aws("--image", "x/y", "--no-proof"), []string{"--image needs --gpu with a machine type"}},
	} {
		w := newWorld(t, h)
		ok, _, errs := w.run(cmdStart, "", c.args...)
		if ok || w.things() != "" || strings.Contains(w.log(), "run-instances") {
			t.Errorf("%s: %v %q", c.what, ok, w.things())
		}
		wants(t, c.what, errs, c.want...)
	}
	w = newWorld(t, h)
	w.write("fail", "ec2 run-instances|InsufficientInstanceCapacity")
	_, _, errs = w.run(cmdStart, "", aws("--model", "big", "--no-proof")...)
	wants(t, "no such machine free", errs, "It can also run on another machine: --gpu g6e.xlarge", "Nothing of it is left")
}

// A place whose firmware TIE has not seen is named before the question, not after the check.
func TestStartSaysUntested(t *testing.T) {
	e, _ := (&verify.ImageExpect{ImageDigest: strings.Repeat("5a", 48), Config: "engine_args=--exact\n", Manifest: "{}"}).JSON()
	hex48 := strings.Repeat("5a", 48)
	for _, c := range []struct {
		args []string
		want string // before the question; empty: nothing
	}{
		{[]string{"azure"}, ""},
		{[]string{"azure", "--region", "eastus"}, "NOT TESTED in eastus.  On Azure, TIE has only been tested in westus."},
		{[]string{"azure", "--region", "eastus", "--snp-measurement", hex48}, ""},
		{[]string{"google", "--zone", "europe-west4-a"}, ""}, // the container's check takes it, with a warning
		{[]string{"google", "--no-os"}, ""},
		{[]string{"google", "--no-os", "--zone", "europe-west4-a"}, "NOT TESTED in europe-west4-a.  On Google Cloud, TIE has only been tested in us-central1-a."},
		{[]string{"aws"}, ""},
	} {
		w := newWorld(t, up)
		image := "x/y"
		if !slices.Contains(c.args, "--no-os") {
			image += aDigest
		}
		args := append(c.args, "--allow", "203.0.113.5", "--image", image)
		if slices.Contains(args, "--no-os") {
			args = append(args, "--plain-http", "--expect", w.write("e", string(e)))
		} else {
			args = append(args, "--manifest", w.build)
		}
		_, _, errs := w.run(cmdStart, "no\n", args...)
		before, _, asked := strings.Cut(errs, "Create it?")
		if !asked || c.want == "" && strings.Contains(before, "NOT TESTED") || !strings.Contains(before, c.want) {
			t.Errorf("%q: want %q before the question\n%s", c.args, c.want, errs)
		}
	}
	w := newWorld(t, up)
	for _, args := range [][]string{{"--snp-measurement", "5a"}, {"--tdx-measurement", hex48}} {
		if ok, _, errs := w.run(cmdStart, "", append(w.own("azure", "--dry-run"), args...)...); ok || !strings.Contains(errs, "96 hex digits") {
			t.Errorf("%q: %v\n%s", args, ok, errs)
		}
	}
}

// Azure can be busy with the machine it has just made. That is no reason to delete it.
func TestStartGoesOn(t *testing.T) {
	for _, c := range []struct{ fail, want string }{
		{"vm boot-diagnostics enable|once: (ConflictingConcurrentWriteNotAllowed) Please retry later.", "done  az vm boot-diagnostics enable"},
		{"vm create|once: (ConflictingConcurrentWriteNotAllowed) Please retry later.", "done  az vm create"},
		{"vm boot-diagnostics enable|no rights", "skip  az vm boot-diagnostics enable"},
	} {
		w := newWorld(t, up)
		w.write("fail", c.fail)
		_, _, errs := w.run(cmdStart, "", w.own("azure", "--yes", "--account", "Test Sub")...)
		wants(t, c.fail, errs, c.want, "The server is up")
	}
}

// Off and on again, a machine has another address on AWS. tie verify NAME asks for it.
func TestVerifyFindsTheAddress(t *testing.T) {
	w := newWorld(t, up)
	s := w.started("tie-i", w.own("aws")...)
	t.Setenv("AWS_CLI_AUTO_PROMPT", "on") // what the user has is not what the tool gets
	there := serverURL
	serverURL = func(s *start.Server) string {
		if s.Address != "192.0.2.9" {
			return "https://127.0.0.1:1"
		}
		return there(s)
	}
	verify := func(args []string) (bool, error) { return verifyNamed("tie-i", args) }
	s.Address = "192.0.2.8"
	saveServer(s)
	_, _, errs := w.run(verify, "")
	wants(t, "another address", errs, "No answer from 192.0.2.8", "another address now, 192.0.2.9", "404")
	if s, err := load("tie-i"); err != nil || s.Address != "192.0.2.9" {
		t.Errorf("kept: %+v %v", s, err)
	}
	if strings.Contains(errs, "This computer's address") {
		t.Errorf("the address is the one that the port is open to:\n%s", errs)
	}
	// the machine is where it was, and this computer isn't: say so, and how to let it in
	s.Address = "192.0.2.8"
	saveServer(s)
	w.write("myaddress", "198.51.100.7\n")
	_, _, errs = w.run(verify, "")
	wants(t, "a computer that has moved", errs, "is 198.51.100.7/32 now, and the port is open to 203.0.113.5/32 only",
		"aws ec2 authorize-security-group-ingress --group-id sg-0c0c0c0c --protocol tcp --port 8443 --cidr 198.51.100.7/32")
	s.Address = "192.0.2.8"
	s.Allow = "198.51.0.0/16"
	saveServer(s)
	if _, _, errs = w.run(verify, ""); strings.Contains(errs, "This computer's address") {
		t.Errorf("an address in the range:\n%s", errs)
	}
	s.Address = "192.0.2.9"
	saveServer(s)
	// where it answers, nobody is asked
	w.log()
	if _, _, errs := w.run(verify, ""); strings.Contains(errs, "No answer") || w.log() != "" {
		t.Errorf("a server that answers: %s", errs)
	}
	s.Address = "192.0.2.8"
	saveServer(s)
	w.write("off", "")
	if ok, _, errs := w.run(verify, ""); ok || !strings.Contains(errs, "no address yet.  It may be turned off") {
		t.Errorf("turned off: %v %s", ok, errs)
	}
	// it has ended by itself
	w.write("ending", "")
	s.OffAfter = 120
	saveServer(s)
	if ok, _, errs := w.run(verify, ""); ok || !strings.Contains(errs, "AWS is deleting the machine.  It may be turned off, or gone: tie list.  It was started with --off-after, to end after 2 hours") {
		t.Errorf("ended: %v %s", ok, errs)
	}
	// signed out: it may only be starting
	w.write("fail", "sts|Unable to locate credentials")
	if ok, _, errs := w.run(verify, ""); ok || !strings.Contains(errs, "not signed in") || !strings.Contains(errs, "did not come up within") {
		t.Errorf("signed out: %v %s", ok, errs)
	}
}

// Two errors are one line, which the terminal shows as it is.
func TestErrorsOnOneLine(t *testing.T) {
	w := newWorld(t, up)
	w.started("tie-j", w.own("aws")...)
	w.write("fail", "ec2 wait|slow")
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-j"); ok || !strings.Contains(errs, "instance-terminated: slow.  STILL THERE on AWS") {
		t.Errorf("%v %s", ok, errs)
	}
	// aws gives up after ten minutes, and the machine isn't gone yet: wait on
	w = newWorld(t, up)
	w.started("tie-j", w.own("aws")...)
	w.write("fail", "ec2 wait|once: Waiter InstanceTerminated failed: Max attempts exceeded")
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-j"); !ok || w.things() != "" || !strings.Contains(errs, "it takes longer than usual") {
		t.Errorf("a slow machine: %v, left %q\n%s", ok, w.things(), errs)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := runner.Run(ctx, "aws", "ec2", "wait"); err == nil || !strings.HasSuffix(err.Error(), ": interrupted") {
		t.Errorf("interrupted: %v", err)
	}
}

// --off-after: who ends the machine, and what it is told.
func TestOffAfter(t *testing.T) {
	for _, c := range []struct {
		what string
		args []string
		ok   bool
		want []string
		run  []string
	}{
		{"aws", []string{"aws", "--off-after", "2h"}, true, []string{"  ends     it switches itself off 2 hours after its start, and AWS then deletes it", ", $2.48 a day"}, []string{"--instance-initiated-shutdown-behavior terminate"}},
		{"google", []string{"google", "--off-after", "3d"}, true, []string{"Google Cloud deletes it 3 days after its start"}, []string{"--max-run-duration=4320m --instance-termination-action=DELETE"}},
		{"azure", []string{"azure", "--off-after", "90m"}, true, []string{"Azure switches it off at ", "in UTC: paste them soon"}, []string{" -n tie-o --time "}},
		{"azure, a time that would be the next day's", []string{"azure", "--off-after", "30m"}, false, []string{"from 1h to 23h"}, nil},
		{"azure, more than a day", []string{"azure", "--off-after", "2d"}, false, []string{"from 1h to 23h"}, nil},
		{"no time", []string{"aws", "--off-after", "2"}, false, []string{"a time from 10m to 6d"}, nil},
		{"without", []string{"aws"}, true, []string{"To have it end by itself, for example after 2 hours: --off-after 2h"}, nil},
	} {
		w := newWorld(t, up)
		ok, out, errs := w.run(cmdStart, "", append(w.own(c.args[0], c.args[1:]...), "--dry-run", "--name", "tie-o")...)
		if ok != c.ok {
			t.Errorf("%s: %v\n%s", c.what, ok, errs)
		}
		wants(t, c.what, errs, c.want...)
		wants(t, c.what, out, c.run...)
		if len(c.args) == 1 && strings.Contains(errs, "  ends ") {
			t.Errorf("a limit that nobody asked for:\n%s", errs)
		}
		b, _ := os.ReadFile(filepath.Join(w.home, "tie-o", "cloud-init.yaml"))
		if strings.Contains(string(b), "OnBootSec=120min") != (c.what == "aws") {
			t.Errorf("%s: the machine's own timer:\n%s", c.what, b)
		}
	}
}

// An account without a default network: say so, and take a subnet of the user's.
func TestSubnet(t *testing.T) {
	w := newWorld(t, up)
	w.write("novpc", "")
	args := w.own("aws", "--yes", "--account", accounts["aws"], "--name", "tie-u")
	if ok, _, errs := w.run(cmdStart, "", args...); ok || strings.Contains(w.log(), "create-") {
		t.Errorf("%v\n%s", ok, errs)
	} else {
		wants(t, "no default network", errs, "has no default network (VPC) in us-east-2", "--subnet subnet-...", "aws ec2 create-default-vpc --region us-east-2")
	}
	// ("up" is no TIE server, so in the end all of it goes again)
	_, _, errs := w.run(cmdStart, "", append(args, "--subnet", "subnet-0a0a0a0a")...)
	wants(t, "start", errs, "your subnet subnet-0a0a0a0a", "The server is up", "404", "Nothing of it is left")
	wants(t, "run", w.log(), "--vpc-id vpc-2 --query GroupId --output text", "authorize-security-group-ingress --group-id sg-0c0c0c0c --protocol tcp",
		"--security-group-ids sg-0c0c0c0c --subnet-id subnet-0a0a0a0a --associate-public-ip-address")
	if s, err := load("tie-u"); err != nil || s.Group != "sg-0c0c0c0c" || w.things() != "" {
		t.Errorf("%+v %v, left %q", s, err, w.things())
	}
	ok, out, errs := w.run(cmdStart, "", w.own("aws", "--subnet", "subnet-0a0a0a0a", "--dry-run", "--name", "tie-v")...)
	if !ok {
		t.Error(errs)
	}
	if runtime.GOOS != "windows" {
		wants(t, "dry run", out, "TIE_GROUP=$(aws ec2 create-security-group", "--group-id $TIE_GROUP ", "--security-group-ids $TIE_GROUP ")
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"--subnet", "subnet-0b0b0b0b"}, "subnet-0b0b0b0b has no internet gateway"},
		{[]string{"--subnet", "subnet-0c0c0c0c"}, "has no subnet subnet-0c0c0c0c in us-east-2"},
		{[]string{"--subnet", "vpc-1"}, "a subnet's id on aws"},
	} {
		if ok, _, errs := w.run(cmdStart, "", w.own("aws", append(c.args, "--yes", "--account", accounts["aws"])...)...); ok || !strings.Contains(errs, c.want) || strings.Contains(w.log(), "create-") {
			t.Errorf("%q: %v\n%s", c.args, ok, errs)
		}
	}
	if ok, _, errs := w.run(cmdStart, "", w.own("google", "--subnet", "subnet-0a0a0a0a")...); ok || !strings.Contains(errs, "start makes a network of its own") {
		t.Errorf("google: %v\n%s", ok, errs)
	}
}

func TestQuotaOnAWS(t *testing.T) {
	w := newWorld(t, up)
	w.write("quota", "") // the stand-in says 0
	ok, _, errs := w.run(cmdStart, "", w.own("aws", "--yes", "--account", accounts["aws"])...)
	if ok || w.things() != "" || !strings.Contains(errs, "may have 0 vCPUs") || !strings.Contains(errs, "On-Demand Standard") || strings.Contains(w.log(), "create") {
		t.Errorf("%v %q\n%s", ok, w.things(), errs)
	}
	// the limit comes first, with the number and where to ask, also when nobody has ever changed it
	w = newWorld(t, up)
	w.write("novpc", "")
	w.write("fail", "service-quotas get-service-quota|An error occurred (NoSuchResourceException)")
	const image = "ghcr.io/x/y@sha256:0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
	ok, _, errs = w.run(cmdStart, "", "aws", "--no-proof", "--gpu", "g6.2xlarge", "--image", image, "--allow", "203.0.113.5", "--dry-run")
	if ok {
		t.Errorf("no limit at all:\n%s", errs)
	}
	wants(t, "a new account", errs, "may have 0 vCPUs of G machines in us-west-2, and this needs 8", "https://us-west-2.console.aws.amazon.com/servicequotas/home/services/ec2/quotas/L-DB2E81BA ",
		"request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 8 --region us-west-2")
}

// Where on AWS a server goes when nobody said: to the user's own region if that has what it needs, else
// it says where and why, and with --yes it doesn't leave their part of the world.
func TestRegionOnAWS(t *testing.T) {
	defer func(b []byte) { start.ImagesJSON = b }(start.ImagesJSON)
	const digest = "@sha256:0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
	w := newWorld(t, up)
	expect, err := os.ReadFile(w.gpu()[7])
	if err != nil {
		t.Fatal(err)
	}
	ami := func(model, regions string) string {
		return `{"model":"` + model + `","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-x","owner":"111122223333","cards":["g6"],"expect":` + string(expect) + regions + `}`
	}
	start.ImagesJSON = []byte(`{"images":[{"model":"small","image":"ghcr.io/x/small` + digest + `","manifest":"{}"},` +
		ami("big", "") + `,` + ami("two", `,"regions":["us-west-2","eu-north-1"]`) + `,
{"model":"big","kind":"gpu-container","cloud":"aws","image":"ghcr.io/x/big` + digest + `","cards":["g6","g5"],"disk_gb":50}]}`)
	small, big := []string{"--model", "small"}, []string{"--model", "big", "--gpu", "auto", "--plain-http"}
	two, plain := []string{"--model", "two", "--gpu", "auto", "--plain-http"}, []string{"--model", "big", "--no-proof"}
	yes := []string{"--yes", "--account", accounts["aws"]}
	const stay = "In eu-central-1 it can run on g6.xlarge, encrypted, but without any proof of what runs: --region eu-central-1 --gpu g6.xlarge --no-proof"
	for _, c := range []struct {
		what, own string // the region of the user's aws command
		args      []string
		in        string // where it goes; empty: nowhere
		want      []string
	}{
		{"none set", "", big, "us-west-2", nil},
		{"none set, a container", "", small, "us-east-2", nil},
		{"their own", "eu-west-1", small, "eu-west-1", []string{"about $0.11 an hour"}},
		{"the image is elsewhere", "us-east-1", big, "us-west-2", []string{"The server goes to us-west-2, not to us-east-1, which your aws command is set to: TIE has this image only in us-west-2.\n"}},
		{"and with --yes", "us-east-1", append(big, yes...), "us-west-2", nil},
		{"on another continent", "eu-central-1", big, "us-west-2", []string{"So your chats go there too", stay}},
		{"never with --yes", "eu-central-1", append(big, yes...), "", []string{"--yes needs --region here", stay}},
		{"but when asked to", "eu-central-1", append(big, append(yes, "--region", "us-west-2")...), "us-west-2", nil},
		{"a region without the image", "", append(big, "--region", "eu-central-1"), "", []string{"in us-west-2, not in eu-central-1: --region us-west-2", stay}},
		{"the near one of two", "eu-central-1", two, "eu-north-1", []string{"only in us-west-2 and eu-north-1.\n", "about $0.89 an hour"}},
		{"a container near by", "eu-central-1", small, "eu-west-1", []string{"AMD SEV-SNP only in us-east-2 and eu-west-1"}},
		{"no proof is anywhere", "eu-central-1", append(plain, yes...), "eu-central-1", []string{"about $1.05 an hour"}},
		{"the zone's", "eu-central-1", append(plain, "--zone", "us-east-1b"), "us-east-1", nil},
		{"no such card", "eu-west-1", plain, "", []string{"AWS has no g6.xlarge in eu-west-1.  The model also runs on g5.xlarge there: --gpu g5.xlarge.  AWS has it in eu-central-1, "}},
	} {
		w := newWorld(t, up)
		w.gpu() // its TPM
		w.write("images", "us-west-2 111122223333 available\neu-north-1 111122223333 available\n")
		if c.own != "" {
			w.write("region", c.own+"\n")
		}
		w.write("lacks", map[bool]string{true: "g6.xlarge"}[c.own == "eu-west-1"])
		args := append([]string{"aws", "--allow", "203.0.113.5", "--name", "tie-r"}, c.args...)
		if c.in != "" && !slices.Contains(args, "--yes") {
			args = append(args, "--dry-run")
		}
		_, out, errs := w.run(cmdStart, "", args...)
		wants(t, c.what, errs, c.want...)
		if len(c.want) == 0 && strings.Contains(errs, "The server goes to") && c.what != "and with --yes" {
			t.Errorf("%s: says where, unasked\n%s", c.what, errs)
		}
		if log := w.log(); c.in == "" && strings.Contains(log, "create") || c.in != "" && (!strings.Contains(out+log, "--region "+c.in+" ") && !strings.Contains(out+log, "--region "+c.in+"\n") || !strings.Contains(errs, "  where    "+c.in)) {
			t.Errorf("%s: want it in %q\n%s%s%s", c.what, c.in, out, errs, log)
		}
	}
	w = newWorld(t, up)
	t.Setenv("AWS_REGION", "ap-south-1")
	if w.run(cmdList, "", "aws"); !strings.Contains(w.log(), "--region ap-south-1") {
		t.Error("list aws doesn't look in the user's own region")
	}
}

// A new server beside the old one, for the same programs: it takes the token over, and the old one keeps it.
func TestTokenOf(t *testing.T) {
	w := newWorld(t, up)
	old := w.started("tie-a", w.own("google")...)
	s := w.started("tie-b", w.own("google", "--token-of", "tie-a")...)
	if s.Token != old.Token || s.Secret == old.Secret || len(s.Token) != 48 {
		t.Errorf("token %q, before %q", s.Token, old.Token)
	}
	if s := w.started("tie-c", w.own("google")...); s.Token == old.Token {
		t.Error("the same token, unasked")
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-a"); !ok {
		t.Error(errs)
	}
	w.log()
	for _, n := range []string{"tie-a", "tie-nobody"} {
		if ok, _, errs := w.run(cmdStart, "", w.own("google", "--token-of", n, "--dry-run")...); ok || !strings.Contains(errs, "--token-of "+n) || w.log() != "" {
			t.Errorf("%s: %v\n%s", n, ok, errs)
		}
	}
}

// A GPU image in a region where the release has none: said before anything is created, with what a copy costs, if one
// can be made at all; and the next start takes the copy that is there.
func TestCopyImageOnAWS(t *testing.T) {
	defer func(b []byte) { start.ImagesJSON = b }(start.ImagesJSON)
	w := newWorld(t, up)
	expect, err := os.ReadFile(w.gpu()[7])
	if err != nil {
		t.Fatal(err)
	}
	start.ImagesJSON = []byte(`{"images":[{"model":"big","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-x","owner":"111122223333","cards":["g6"],"expect":` + string(expect) + `}]}`)
	const here = "us-west-2 111122223333 available\n"
	w.write("images", here)
	args := []string{"aws", "--model", "big", "--gpu", "auto", "--plain-http", "--allow", "203.0.113.5", "--name", "tie-c", "--yes", "--account", accounts["aws"], "--region", "eu-central-1"}
	copying := append(args, "--copy-image")
	refused := func(what string, args []string, want ...string) {
		t.Helper()
		ok, _, errs := w.run(cmdStart, "", args...)
		if log := w.log(); ok || strings.Contains(log, "create-") || strings.Contains(log, "copy-image") {
			t.Errorf("%s: %v\n%s", what, ok, log)
		}
		wants(t, what, errs, want...)
	}
	const only = "TIE has this image only in us-west-2, not in eu-central-1"
	refused("no copying", copying, only+", and its owner doesn't let other accounts copy it.  Nothing was created.  Start it where it is: --region us-west-2")
	if ok, _, errs := w.run(cmdStart, "", args...); ok || strings.Contains(errs, "--copy-image") {
		t.Errorf("offers a copy that can't be made\n%s", errs)
	}
	w.log()
	w.write("open", "")
	refused("an offer", args, only+": --region us-west-2.  Or add --copy-image: AWS then copies it into your account in eu-central-1, up to 13 GB, for about $0.70 a month, until you delete the copy")
	w.write("quota", "")
	refused("no quota, then no copy", copying, "may have 0 vCPUs of G machines in eu-central-1")
	w.write("quota", "4")
	w.write("images", here+"eu-central-1 self pending ami-07070707 us-west-2\n")
	refused("a copy on its way", copying, "isn't finished yet")
	w.write("images", here+"eu-central-1 self failed ami-07070707 us-west-2\n")
	refused("a copy that failed", copying, "didn't become usable (failed)", "deregister-image --image-id ami-07070707 --delete-associated-snapshots --region eu-central-1")
	const its = "eu-central-1 self available "
	for source, want := range map[string]string{
		"":                              "AWS doesn't say what it was copied from",
		"ami-0b0b0b0b us-west-2":        "it isn't a copy of TIE's: AWS says that it was made of ami-0b0b0b0b",
		"ami-07070707 eu-central-1":     "it isn't a copy of TIE's: AWS says that it was made in eu-central-1",
		"ami-0b0b0b0b ap-northeast-1 x": "it isn't a copy of TIE's: AWS says that it was made in ap-northeast-1",
	} {
		w.write("images", here+its+source+"\n")
		refused("an image with the copy's name, made of "+source, args, "your account has an image named tie-x in eu-central-1, ami-07070707", want, "nothing was created")
		refused("the same, with --copy-image", copying, want)
	}
	w.write("images", here)
	refused("not for a container", []string{"aws", "--model", "big", "--copy-image"}, "--copy-image is for aws with --gpu")

	ok, out, errs := w.run(cmdStart, "", append(copying, "--dry-run")...)
	if !ok || strings.Contains(w.log(), "copy-image") {
		t.Errorf("dry run: %v\n%s", ok, errs)
	}
	if runtime.GOOS != "windows" {
		wants(t, "dry run", out, "TIE_IMAGE=$(aws ec2 copy-image --source-region us-west-2 --source-image-id ami-07070707 --name tie-x ", "--image-ids $TIE_IMAGE ", "--image-id $TIE_IMAGE ")
	}
	// ("up" is no TIE server, so the server goes again, and the copy stays)
	w.write("fail", "ec2 wait image-available|once: Waiter ImageAvailable failed: Max attempts exceeded")
	_, _, errs = w.run(cmdStart, "", copying...)
	wants(t, "start", errs, "up to 13 GB, from us-west-2 into your account in eu-central-1", "It costs about $0.70 a month, until you delete it", "AWS is still copying",
		"The copy of the image stays in your account in eu-central-1", "deregister-image --image-id ami-0c0c0c0c --delete-associated-snapshots --region eu-central-1")
	log := w.log()
	wants(t, "run", log, "wait image-available --image-ids ami-0c0c0c0c", "--image-id ami-0c0c0c0c")
	if strings.Contains(errs, "Nothing of it is left") || w.things() != "" || strings.Contains(log, "deregister") || strings.Index(log, "wait image-available") > strings.Index(log, "create-security-group") {
		t.Errorf("left %q\n%s%s", w.things(), errs, log)
	}
	args[9] = "tie-d"
	_, _, errs = w.run(cmdStart, "", args...)
	wants(t, "the copy that is there", errs, "it runs from your account's own copy of the image, ami-07070707, which is there already and costs about $0.70 a month")
	if strings.Contains(w.log(), "copy-image") {
		t.Error("copied again")
	}
}
