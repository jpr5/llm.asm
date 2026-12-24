package start

import (
	"context"
	"encoding/json"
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
}

// Nothing that cmd.exe, sh or PowerShell reads as more than text gets into a command.
func TestNoShellCharacters(t *testing.T) {
	for _, bad := range []string{`"`, "'", "`", "$x", "a&b", "a|b", "a;b", "a<b", "a>b", "%PATH%", "a^b", "a!b", "a\nb"} {
		if _, err := (&Runner{}).Run(context.Background(), "tool-that-is-not-there", bad); err == nil || !strings.Contains(err.Error(), "passes to no tool") {
			t.Errorf("%q: %v", bad, err)
		}
	}
	s := &Server{Name: "tie-a", Region: "westus", Zone: "z-a", Account: "a", User: "me@x", Allow: "1.2.3.4/32", Image: "x"}
	for _, c := range Clouds {
		cmds, err := c.Create(s, "/home/a b/cloud-init.yaml")
		if err != nil {
			t.Fatal(err)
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

func TestCloudInit(t *testing.T) {
	for cloud, device := range map[string]string{"azure": "/dev/tpmrm0", "google": "/dev/sev-guest", "aws": "/dev/sev-guest"} {
		b, err := CloudInit(&Server{Cloud: cloud, Token: "secret", Image: "ghcr.io/x/y:1", Model: "m\nExecStart=/bin/sh"})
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
		unit := c.WriteFiles[1].Content
		if !strings.Contains(unit, "--device "+device+" ") || strings.Count(unit, "ExecStart=") != 1 || strings.Contains(unit, "secret") {
			t.Errorf("%s:\n%s", cloud, unit)
		}
		// systemd would give the files back to root
		if strings.Contains(unit, "chown -R") || strings.Contains(unit, " /run/tie ") {
			t.Errorf("the runtime directory itself changes hands:\n%s", unit)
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
	defer func(b []byte) { imagesJSON = b }(imagesJSON)
	imagesJSON = []byte(`{"images":[{"model":"m","image":"r@sha256:x","manifest":"{}\n","server_sha256":"s"}]}`)
	if i, err := ImageOf("m"); err != nil || i.Manifest != "{}\n" || i.ServerSHA256 != "s" {
		t.Errorf("%+v %v", i, err)
	}
	if _, err := ImageOf("n"); err == nil || !strings.Contains(err.Error(), "start has m") {
		t.Error(err)
	}
}
