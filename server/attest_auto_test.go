//go:build attest

package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

// What a server says of machines that can't prove anything, or whose proof it can't reach.
func TestProvable(t *testing.T) {
	none := filepath.Join(t.TempDir(), "tpmrm0")
	closed := filepath.Join(t.TempDir(), "tpmrm0")
	if err := os.WriteFile(closed, nil, 0); err != nil {
		t.Fatal(err)
	}
	const tpm, vendor, product = "sys/class/tpm/tpm0", "sys/class/dmi/id/sys_vendor", "sys/class/dmi/id/product_name"
	for _, c := range []struct {
		what   string
		shows  map[string]string
		device string
		want   string
		root   bool // root can open the file: another answer
		cvm    bool // of x86-64 alone
	}{
		{"a laptop", map[string]string{vendor: "LENOVO", tpm: ""}, none, "nobody signs for this machine", true, false},
		{"a Mac's virtual machine", nil, none, "nobody signs for this machine", true, false},
		{"a laptop of Microsoft's", map[string]string{vendor: vendorAzure, product: "Surface Laptop 7", tpm: ""}, none, "nobody signs for this machine", true, false},
		{"AWS without a TPM", map[string]string{vendor: vendorAWS + "\n"}, none, "has no NitroTPM", true, false},
		{"AWS, no device given", map[string]string{vendor: vendorAWS, tpm: ""}, none, "it takes --device " + none + " and --group-add", true, false},
		{"AWS, device given, not the group", map[string]string{vendor: vendorAWS, tpm: ""}, closed, "may open " + closed, false, false},
		{"Azure without a TPM", map[string]string{vendor: vendorAzure, product: "Virtual Machine"}, none, "has no TPM; a confidential VM has", true, true},
		{"Azure, no device given", map[string]string{vendor: vendorAzure, product: "Virtual Machine", tpm: ""}, none, "it takes --device " + none, true, true},
		{"Intel TDX", map[string]string{"sys/class/misc/tdx_guest": "", vendor: vendorGoogle}, none, "TIE_ATTEST_TSM", true, true},
		{"AMD SEV-SNP on AWS, which isn't taken for less", map[string]string{"sys/class/misc/sev-guest": "", vendor: vendorAWS, tpm: ""}, closed, "it takes --device /dev/sev-guest", true, true},
		{"Google Cloud", map[string]string{vendor: vendorGoogle, tpm: ""}, none, "TIE_ATTEST_PLATFORM=google-vtpm", true, true},
	} {
		if !c.root && os.Getuid() == 0 || c.cvm && !cvmBuilt {
			continue
		}
		root := t.TempDir()
		for name, text := range c.shows {
			f := filepath.Join(root, name)
			os.MkdirAll(filepath.Dir(f), 0o755)
			if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if platform, why := provable(Config{AttestTPM: c.device}, machine(root)); platform != "" || !strings.Contains(why, c.want) || strings.Contains(why, "\n") {
			t.Errorf("%s: %q, %q, want %q", c.what, platform, why, c.want)
		}
	}
}

// Who decides: somebody who has said so, or else the machine.
func TestFindProof(t *testing.T) {
	for _, c := range []struct {
		env, platform, flag string
		must, attests       bool
	}{
		{"1", "auto", "", true, true},
		{"", "sev-snp", "", false, true}, // tried, and the server starts without it
		{"0", "sev-snp", "", false, false},
		{"0", "auto", "", false, false},
		{"", "sev-snp", "-attest=false", false, false},
		{"0", "sev-snp", "-attest", true, true},
	} {
		t.Setenv("TIE_ATTEST", c.env)
		t.Setenv("TIE_ATTEST_PLATFORM", c.platform)
		cfg, _, err := parseConfig(strings.Fields("-no-api-key "+c.flag), io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		why := findProof(&cfg)
		if cfg.Attest != c.must || cfg.attesting != c.attests || (why == "") != c.attests {
			t.Errorf("%+v: must %v, attests %v, %q", c, cfg.Attest, cfg.attesting, why)
		}
	}
	t.Setenv("TIE_ATTEST", "")
	t.Setenv("TIE_ATTEST_OPEN", "1")
	if _, _, err := parseConfig([]string{"-no-api-key"}, io.Discard); err == nil || !strings.Contains(err.Error(), "TIE_ATTEST=1") {
		t.Errorf("TIE_ATTEST_OPEN=1 alone: %v", err)
	}
}

// A model that is hashed for the proof isn't read again for its check file, if the hash is the one it has to have.
func TestHashDoesForTheCheck(t *testing.T) {
	dir := t.TempDir()
	file := func(name, text string) string {
		f := filepath.Join(dir, name)
		if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return f
	}
	h := sha256.Sum256([]byte("weights"))
	cfg := Config{Verify: true, ModelPath: file("model.gguf", "weights"), PLEPath: file("ple", "table"), EnginePath: file("engine", "engine"),
		BuildManifest: file("BUILD.JSON", `{"model":{"sha256":"`+hex.EncodeToString(h[:])+`"}}`)}
	file("model.gguf.crc", "spoiled: who reads this says so")
	log := slog.New(slog.DiscardHandler)
	cfg.sums = sumModels(cfg, log)
	if got := hex.EncodeToString(attestFiles(cfg, nil)[3].Digest); got != hex.EncodeToString(h[:]) {
		t.Errorf("the model's event would be %s", got)
	}
	if res, err := checkModels(cfg, log); err != nil || res != modelcrc.Unverified { // (the table has neither a hash nor a check file)
		t.Errorf("%v %v", res, err)
	}
	cfg.PLEPath = ""
	if res, err := checkModels(cfg, log); err != nil || res != modelcrc.Verified {
		t.Errorf("%v %v", res, err)
	}
	file("model.gguf", "Weights") // another file: its check file is asked
	cfg.sums = sumModels(cfg, log)
	if _, err := checkModels(cfg, log); err == nil {
		t.Error("a damaged model passed")
	}
}

// No proof is an error with a code of its own, and as everything else it is for those with the key.
func TestNoProofAnswer(t *testing.T) {
	s, _ := newTestServer(t, newFake("Hi"), func(c *Config) { c.APIKey = "k" })
	s.noProof = "a reason"
	ask := func(key string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(http.MethodGet, "/v1/attestation?nonce="+strings.Repeat("ab", 32), nil)
		if key != "" {
			r.Header.Set("Authorization", "Bearer "+key)
		}
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, r)
		return w
	}
	if w := ask(""); w.Code != http.StatusUnauthorized || strings.Contains(w.Body.String(), "reason") {
		t.Errorf("without the key: %d %s", w.Code, w.Body)
	}
	w := ask("k")
	var said struct {
		Schema string
		Error  struct{ Code, Message string }
	}
	if err := json.Unmarshal(w.Body.Bytes(), &said); err != nil {
		t.Fatal(err)
	}
	if w.Code != http.StatusNotFound || said.Schema != "" || said.Error.Code != "no_proof" || !strings.HasPrefix(said.Error.Message, "NO PROOF") || !strings.HasSuffix(said.Error.Message, "a reason") {
		t.Errorf("%d %s", w.Code, w.Body)
	}
}
