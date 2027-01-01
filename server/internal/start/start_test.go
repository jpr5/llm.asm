package start

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestLine(t *testing.T) {
	a := []string{"aws", "x", "--a=b", "Tags=[{Key=k,Value=v}]", "two words", `C:\\Users\\me`, "AMD Milan"}
	for goos, want := range map[string]string{
		"linux":   `aws x --a=b 'Tags=[{Key=k,Value=v}]' 'two words' 'C:\\Users\\me' 'AMD Milan'`,
		"windows": `aws x --a=b 'Tags=[{Key=k,Value=v}]' 'two words' C:\\Users\\me 'AMD Milan'`,
	} {
		if got := line(a, goos); got != want {
			t.Errorf("%s: %s\nwant %s", goos, got, want)
		}
	}
	for goos, want := range map[string]string{"linux": "'o'\\''b; x \u2019'", "windows": "'o''b; x \u2019\u2019'"} {
		if got := line([]string{"o'b; x \u2019"}, goos); got != want {
			t.Errorf("%s: %s\nwant %s", goos, got, want)
		}
	}
}

// Nothing that cmd.exe, sh or PowerShell reads as more than text gets into a command.
func TestNoShellCharacters(t *testing.T) {
	for _, bad := range []string{`"`, "'", "`", "$x", "a&b", "a|b", "a;b", "a<b", "a>b", "%PATH%", "a^b", "a!b", "a\nb"} {
		if _, err := (&Runner{}).Run(context.Background(), "tool-that-is-not-there", bad); err == nil || !strings.Contains(err.Error(), "passes to no tool") {
			t.Errorf("%q: %v", bad, err)
		}
	}
	for _, kind := range []string{Container, NoOS, GPU, GPULinux} {
		s := &Server{Name: "tie-a", Region: "westus", Zone: "z-a", Account: "a", User: "me@x", Allow: "1.2.3.4/32", Image: "x/Y", Kind: kind, ImageID: "ami-1", Disk: "/dev/xvda", DiskGB: 3, Size: "g6.xlarge"}
		for _, c := range Clouds {
			cmds, err := c.Create(s, "/home/a b/cloud-init.yaml")
			if err != nil {
				t.Fatal(err)
			}
			port := map[bool]string{true: "8443", false: "8080"}[kind == Container || kind == GPULinux]
			if all := fmt.Sprint(cmds); !strings.Contains(all, port) || !strings.Contains(all, "1.2.3.4/32") || strings.Contains(all, "0.0.0.0") {
				t.Errorf("%s %s: port %s for 1.2.3.4/32 only: %s", c.ID(), kind, port, all)
			}
			for _, a := range cmds {
				for _, x := range a {
					if !safeArg.MatchString(x) {
						t.Errorf("%s: %q", c.ID(), x)
					}
				}
			}
		}
	}
}

func TestCheck(t *testing.T) {
	ok := Server{Name: "tie-qwen35-4b-12ab", Image: "ghcr.io/jpr5/tie:v1@sha256:" + strings.Repeat("0a", 32)}
	if err := ok.Check(); err != nil {
		t.Error(err)
	}
	for _, n := range []string{"", "tie-", "x", "tie-A", "tie-a-", "tie-../x", "tie-" + strings.Repeat("a", 60), "tie-images\n"} {
		s := ok
		if s.Name = n; s.Check() == nil {
			t.Errorf("name %q passed", n)
		}
	}
	for _, i := range []string{"", "-v", "a b", "x@sha256:12", "x\nExecStart=/bin/sh", "$(x)"} {
		s := ok
		if s.Image = i; s.Check() == nil {
			t.Errorf("image %q passed", i)
		}
	}
}

// Without a proof nothing but the digest says which image it is.
func TestContainerWantsDigest(t *testing.T) {
	for _, kind := range []string{Container, GPULinux} {
		s := &Server{Name: "tie-a", Kind: kind, Image: "ghcr.io/x/y:1"}
		if err := s.Named(); err == nil || !strings.Contains(err.Error(), "@sha256:") {
			t.Error(err)
		}
		if s.Image += "@sha256:" + strings.Repeat("0a", 32); s.Named() != nil || s.Check() != nil {
			t.Error(s.Named(), s.Check())
		}
	}
}

// The images without an operating system, too, show their evidence before they get the token.
func TestUserData(t *testing.T) {
	for kind, want := range map[string]string{NoOS: "TIE_API_KEY=x\nTIE_ATTEST_OPEN=1\n", GPU: "TIE_API_KEY=x\nTIE_EXACT=1\nTIE_ATTEST_OPEN=1\n"} {
		if _, b, err := (&Server{Kind: kind, Token: "x"}).UserData(); err != nil || string(b) != want {
			t.Errorf("%v: %q, %v", kind, b, err)
		}
	}
}

func TestCloudInit(t *testing.T) {
	for cloud, device := range map[string]string{"azure": "/dev/tpmrm0", "google": "/dev/sev-guest", "aws": "/dev/sev-guest"} {
		b, err := cloudInit(&Server{Cloud: cloud, Token: "secret", Secret: "machine-secret", Image: "ghcr.io/x/y:1", Model: "m\nExecStart=/bin/sh"})
		if err != nil {
			t.Fatal(err)
		}
		head, body, _ := strings.Cut(string(b), "\n")
		var c cloudConfig
		if err := json.Unmarshal([]byte(body), &c); err != nil || head != "#cloud-config" {
			t.Fatalf("%q %v", head, err)
		}
		if c.Users == nil || len(c.Users) != 0 || c.SSHPwauth { // null would be the default user
			t.Errorf("somebody can log in: %+v", c)
		}
		unit := c.WriteFiles[2].Content
		if !strings.Contains(unit, "--device "+device+" ") || strings.Count(unit, "ExecStart=") != 1 || strings.Contains(unit, "secret") {
			t.Errorf("%s:\n%s", cloud, unit)
		}
		if strings.Count(string(b), "machine-secret") != 1 || !strings.Contains(unit, " -e TIE_ATTEST_OPEN=1 ") || !strings.Contains(unit, "/run/tie/machine ") {
			t.Errorf("%s: the machine's secret:\n%s", cloud, b)
		}
		// systemd would give the files back to root
		if strings.Contains(unit, "chown -R") || strings.Contains(unit, " /run/tie ") {
			t.Errorf("the runtime directory itself changes hands:\n%s", unit)
		}
		// GaveUp only after the last failure: OnFailure would else follow each one
		if !strings.Contains(unit, "\nRestart=always\nRestartMode=direct\n") || !strings.Contains(unit, "\nOnFailure=tie-gave-up.service\n") {
			t.Errorf("one failure would count as the last:\n%s", unit)
		}
		if len(b) > 16<<10 { // AWS's limit
			t.Errorf("%d bytes", len(b))
		}
	}
}

func TestAzurePrice(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if f := r.URL.Query().Get("$filter"); !strings.Contains(f, "Standard_DC2as_v5") || !strings.Contains(f, "eastus") {
			t.Errorf("asked for %q", f)
		}
		w.Write([]byte(`{"Items":[
{"retailPrice":0.02,"productName":"DCasv5-series Linux","skuName":"Standard_DC2as_v5 Spot","type":"Consumption","unitOfMeasure":"1 Hour","currencyCode":"USD"},
{"retailPrice":0.193,"productName":"DCasv5-series Windows","skuName":"Standard_DC2as_v5","type":"Consumption","unitOfMeasure":"1 Hour","currencyCode":"USD"},
{"retailPrice":708,"productName":"DCasv5-series Linux","skuName":"Standard_DC2as_v5","type":"Reservation","unitOfMeasure":"1 Hour","currencyCode":"USD"},
{"retailPrice":0.101,"productName":"DCasv5-series Linux","skuName":"Standard_DC2as_v5","type":"Consumption","unitOfMeasure":"1 Hour","currencyCode":"USD"}]}`))
	}))
	defer ts.Close()
	defer func(u string) { AzurePrices = u }(AzurePrices)
	AzurePrices = ts.URL
	if p, _ := (azure{}).Price(context.Background(), &Server{Region: "eastus", Size: "Standard_DC2as_v5"}); p < 0.109 || p > 0.110 {
		t.Errorf("%v", p)
	}
	ts.Close()
	if p, _ := (azure{}).Price(context.Background(), &Server{Region: "eastus"}); p != 0 {
		t.Errorf("no answer, and yet %v", p)
	}
}

func TestImages(t *testing.T) {
	defer func(b []byte) { ImagesJSON = b }(ImagesJSON)
	if _, err := ImageOf(&Server{Model: "m"}); err == nil || !strings.Contains(err.Error(), "built from source") {
		t.Error(err)
	}
	ImagesJSON = []byte(`{"images":[{"model":"m","image":"r@sha256:x","manifest":"{}\n","server_sha256":"s"},
{"model":"m","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-m-g6","owner":"1","expect":{"config":"c"},"cards":["g6e","g5","g6"]},
{"model":"m","kind":"gpu","cloud":"aws","family":"nvidia-ga10x","image":"tie-m-g5","owner":"1","expect":{"config":"c"},"cards":["g6e","g5","g6"]},
{"model":"big","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-big-g6","owner":"1","expect":{"config":"c"},"cards":["g6e"]},
{"model":"half","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-half-g6","owner":"1","expect":{"config":"c"},"cards":["g5","g6"]},
{"model":"big","kind":"gpu-container","cloud":"aws","image":"r/big@sha256:x","cards":["g6","g6e"],"disk_gb":50},
{"model":"box","kind":"gpu-container","cloud":"aws","image":"r/box@sha256:x","cards":["g5"],"disk_gb":50},
{"model":"m","kind":"gpu","cloud":"google","family":"nvidia-gb20x-cc","image":"p/tie-m-g4","expect":{"config":"c"},"cards":["g4"]},
{"model":"new","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"tie-new-g6","owner":"1","expect":{"config":"c"},"cards":["g6","g7e"]},
{"model":"new","kind":"gpu","cloud":"aws","family":"nvidia-gb20x","image":"tie-new-g7","owner":"1","expect":{"config":"c"},"cards":["g6","g7e"]},
{"model":"m","kind":"no-os","cloud":"azure","image":"/G/m","expect":{}}]}`)
	for _, c := range []struct {
		s    Server
		want string // the image, or a part of the error
	}{
		{Server{Cloud: "azure", Model: "m"}, "r@sha256:x"},
		{Server{Cloud: "azure", Model: "n"}, "start has m"},
		{Server{Cloud: "azure", Model: "m", Kind: NoOS}, "/G/m"},
		{Server{Cloud: "google", Model: "m", Kind: NoOS}, "no such image for google"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "g6.xlarge"}, "tie-m-g6"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "g6e.2xlarge"}, "tie-m-g6"},
		{Server{Cloud: "aws", Model: "n", Kind: GPU, Size: "g6.xlarge"}, "start has big, half, m, new"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "g5.xlarge"}, "tie-m-g5"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: Auto}, "tie-m-g6"},
		{Server{Cloud: "aws", Model: "half", Kind: GPU, Size: Auto}, "tie-half-g6"}, // its A10G image is missing
		{Server{Cloud: "aws", Model: "big", Kind: GPU, Size: "g6.xlarge"}, "big has not run on an NVIDIA L4 this way, so start doesn't take it.  It has on g6e.xlarge (NVIDIA L40S)"},
		{Server{Cloud: "aws", Model: "big", Kind: GPULinux, Size: "g6.xlarge"}, "r/big@sha256:x"},
		{Server{Cloud: "aws", Model: "big", Kind: GPULinux, Size: "g5.xlarge"}, "It has on g6.xlarge (NVIDIA L4) and g6e.xlarge (NVIDIA L40S)"},
		{Server{Cloud: "google", Model: "m", Kind: GPU, Size: "g4-standard-48"}, "p/tie-m-g4"},
		{Server{Cloud: "google", Model: "m", Kind: GPU, Size: Auto}, "p/tie-m-g4"},
		{Server{Cloud: "google", Model: "big", Kind: GPU, Size: Auto}, "start has m"},
		{Server{Cloud: "google", Model: "m", Kind: GPU, Size: "g6.xlarge"}, "on google it is g4-standard-48"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "g4-standard-48"}, "is for google"},
		{Server{Cloud: "azure", Model: "big", Kind: GPULinux, Size: Auto}, "no such image for azure"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "g6.12xlarge"}, "with one GPU"},
		{Server{Cloud: "aws", Model: "m", Kind: GPU, Size: "p5.xlarge"}, "g5, g6, g6e, g7 or g7e"},
		{Server{Cloud: "aws", Model: "new", Kind: GPU, Size: "g7e.2xlarge"}, "tie-new-g7"},
		{Server{Cloud: "aws", Model: "new", Kind: GPU, Size: "g7e.xlarge"}, "the smallest one with this card is g7e.2xlarge"},
		{Server{Cloud: "aws", Model: "new", Kind: GPU, Size: "g7.2xlarge"}, "new has not run on an NVIDIA RTX PRO 4500 Blackwell this way, so start doesn't take it.  It has on g6.xlarge (NVIDIA L4) and g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell)"},
	} {
		if i, err := ImageOf(&c.s); i.Image != c.want && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%+v: %+v %v", c.s, i, err)
		}
	}
	if i, _ := ImageOf(&Server{Model: "m"}); i.Manifest != "{}\n" || i.ServerSHA256 != "s" {
		t.Errorf("%+v", i)
	}
}

// The machine that start takes by itself, what it offers instead, and what it says of the price.
func TestCards(t *testing.T) {
	defer func(b []byte) { ImagesJSON = b }(ImagesJSON)
	ImagesJSON = []byte(`{"images":[{"model":"m","kind":"gpu","cloud":"aws","family":"nvidia-ad10x","image":"a","cards":["g6e","g6"]},
{"model":"m","kind":"gpu-container","cloud":"aws","image":"b","cards":["g6","g5","g6e"],"disk_gb":40}]}`)
	s := &Server{Cloud: "aws", Model: "m", Kind: GPULinux, Size: Auto}
	if _, err := ImageOf(s); err != nil || s.Size != "g6.xlarge" {
		t.Fatalf("%+v %v", s, err)
	}
	if o := fmt.Sprint(Others(s)); o != "[g5.xlarge g6e.xlarge]" {
		t.Errorf("others: %s", o)
	}
	if a, b := WithGPU("aws", "m"); a != "g6e.xlarge" || b != "g6.xlarge" {
		t.Errorf("%q %q", a, b)
	}
	if a, b := WithGPU("google", "m"); a+b != "" {
		t.Errorf("%q %q", a, b)
	}
	s.Region, s.DiskGB = "us-west-2", 40
	if p, _ := (aws{}).Price(context.Background(), s); p < 0.840 || p > 0.841 {
		t.Errorf("%v", p)
	}
	if s.Size = "g6.2xlarge"; s.Once() != 0 {
		t.Error("nothing is paid once for Ubuntu's image")
	}
	if p, _ := (aws{}).Price(context.Background(), s); p != 0 {
		t.Errorf("a price for %s: %v", s.Size, p)
	}
}

func TestGPUCloudInit(t *testing.T) {
	name, b, err := (&Server{Cloud: "aws", Kind: GPULinux, Token: "secret", Image: "ghcr.io/x/y:1@sha256:" + strings.Repeat("0a", 32)}).UserData()
	if err != nil || name != "cloud-init.yaml" || len(b) > 16<<10 {
		t.Fatalf("%s, %d bytes, %v", name, len(b), err)
	}
	head, body, _ := strings.Cut(string(b), "\n")
	var c cloudConfig
	if err := json.Unmarshal([]byte(body), &c); err != nil || head != "#cloud-config" || c.Users == nil || len(c.Users) != 0 || c.SSHPwauth {
		t.Fatalf("%q %v %+v", head, err, c)
	}
	unit := ""
	for _, f := range c.WriteFiles {
		if strings.HasSuffix(f.Path, "/tie.service") {
			unit = f.Content
		}
	}
	at := -1 // in this order: the driver, the TLS key, whose it is on the console, the container
	for _, w := range []string{"ExecStartPre=/usr/local/sbin/tie-gpu\n", "/usr/bin/openssl req", "cp /etc/tie/token /run/tie/", "ExecStartPre=/usr/local/sbin/tie-tls-key\n",
		"ExecStart=/usr/bin/docker run", "--device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia0", "TIE_TLS_CERT=/run/tie/tls.crt", " ghcr.io/x/y:1@sha256:" + strings.Repeat("0a", 32) + "\n"} {
		i := strings.Index(unit, w)
		if i <= at {
			t.Errorf("%q is not there, or too early:\n%s", w, unit)
		}
		at = i
	}
	if strings.Contains(unit, "secret") || strings.Contains(unit, "sev-guest") || strings.Contains(unit, "ATTEST") || strings.Contains(unit, "/etc/tie/machine") {
		t.Errorf("%s", unit)
	}
}

func TestMinutes(t *testing.T) {
	for v, want := range map[string]int{"10m": 10, "90m": 90, "2h": 120, "1h30m": 90, "3d": 4320, "6d": 8640,
		"": 0, "2": 0, "9m": 0, "7d": 0, "145h": 0, "-2h": 0, "90s": 0, "2h30s": 0, "1.5d": 0, "d": 0, "2 h": 0} {
		if got, err := Minutes(v); got != want || (err == nil) != (want > 0) {
			t.Errorf("%q: %d %v", v, got, err)
		}
	}
	for m, want := range map[int]string{10: "10 minutes", 60: "1 hour", 90: "1 hour 30 minutes", 1501: "1 day 1 hour 1 minute"} {
		if got := (&Server{OffAfter: m}).Off(); got != want {
			t.Errorf("%d: %q", m, got)
		}
	}
}

// Who ends a machine: on AWS itself, and nothing else gets a limit there.
func TestOffAfterUserData(t *testing.T) {
	for _, c := range []struct {
		cloud, kind string
		want        string
	}{{"aws", Container, "nOnBootSec=90min"}, {"aws", GPULinux, "nOnBootSec=90min"}, {"aws", GPU, "\nTIE_OFF_AFTER=90\n"}, {"google", GPU, ""}, {"google", Container, ""}, {"google", NoOS, ""}, {"azure", Container, ""}} {
		for _, off := range []int{90, 0} {
			_, b, err := (&Server{Cloud: c.cloud, Kind: c.kind, OffAfter: off, Image: "x/y:1@sha256:" + strings.Repeat("0a", 32)}).UserData()
			if err != nil {
				t.Fatal(err)
			}
			if has := strings.Contains(string(b), "90"); has != (off > 0 && c.want != "") || has && !strings.Contains(string(b), c.want) {
				t.Errorf("%s %q, %d minutes:\n%s", c.cloud, c.kind, off, b)
			}
		}
	}
}

func TestLinesWithGroup(t *testing.T) {
	cmds := [][]string{{"aws", "ec2", "create-security-group", "--group-name", "a b"}, {"aws", "x", "--group-id", newGroup}}
	if l := lines(cmds, "linux"); l[0] != "TIE_GROUP=$(aws ec2 create-security-group --group-name 'a b')" || l[1] != "aws x --group-id $TIE_GROUP" {
		t.Errorf("%q", l)
	}
	if l := lines(cmds, "windows"); l[0] != "$TIE_GROUP = aws ec2 create-security-group --group-name 'a b'" || l[1] != "aws x --group-id $TIE_GROUP" {
		t.Errorf("%q", l)
	}
	if l := lines(cmds[:1], "linux"); strings.Contains(l[0], "TIE_GROUP") {
		t.Errorf("%q", l)
	}
	s := &Server{VPC: "vpc-1"}
	if Made(cmds[0], []byte("None\n"), s) == nil || Made(cmds[0], []byte("sg-0a0a0a0a\n"), s) != nil || Fill(cmds[1], s)[3] != "sg-0a0a0a0a" || cmds[1][3] != newGroup {
		t.Errorf("%+v %q", s, cmds)
	}
}

// Only a line of the program that says the key counts, and the last one.
func TestKeyOnConsole(t *testing.T) {
	a, b := strings.Repeat("0a", 32), strings.Repeat("1b", 32)
	for _, c := range []struct{ console, want string }{
		{"", ""},
		{"[   51.202112] tie-tls-key[2211]: " + a + "\r\n[   52.1] docker[2300]: x", a},
		{"tie-tls-key[2211]: " + a + "\n[  9.0] tie-tls-key[31]: " + b, b},
		{"[   51.2] docker[2211]: tie-tls-key[1]: " + a + "\n", ""},
		{"[   51.2] docker[2211]: x [ 1.0] tie-tls-key[1]: " + a + "\n", ""},
		{"[   51.2] tie-tls-key[2211]: " + a + "0\n[ 1.0] tie-tls-key[1]: unable to load certificate", ""},
	} {
		if got := KeyOnConsole(c.console); got != c.want {
			t.Errorf("%q: %q", c.console, got)
		}
	}
}
