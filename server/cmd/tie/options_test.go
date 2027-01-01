package main

// Every option given is applied, or the command fails.

import (
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"regexp"
	"slices"
)

// The test binary stands in for tie when a test runs it.
func TestMain(m *testing.M) {
	if isFakeTool() { // start_test.go
		fakeTool()
		return
	}
	if os.Getenv("TIE_TEST_MAIN") != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

const testdata = "../../internal/attest/verify/testdata/"

func runWith(t *testing.T, name string, args ...string) (int, string) {
	t.Helper()
	c := exec.Command(name, args...)
	c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_API_KEY=")
	out, _ := c.CombinedOutput()
	return c.ProcessState.ExitCode(), string(out)
}

func nonceOf(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(testdata + name + "-nonce.hex")
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

func TestOptionsNeverDropped(t *testing.T) {
	aws := []string{"offline", "--evidence", testdata + "aws-snp-evidence.json", "--nonce", nonceOf(t, "aws-snp"), "--at", "2026-12-09"}
	tdx := []string{"offline", "--evidence", testdata + "gcp-tdx-evidence.json", "--nonce", nonceOf(t, "gcp-tdx"), "--at", "2026-12-23"}
	azure := []string{"offline", "--evidence", testdata + "azure-snp-tls-evidence.json", "--nonce", nonceOf(t, "azure-snp-tls"), "--at", "2026-12-09",
		"--pcr-base", "22e0743868df21a6ca7ce81f13c6b738788f1c9a31d0664edd5397930aa886b6"}
	receipt := []string{"verify", "--receipt", testdata + "aws-snp-receipt-answer.json", "--evidence", testdata + "aws-snp-receipt-evidence.json", "--at", "2026-12-23"}
	wrong := strings.Repeat("5a", 32)
	gpu, other := []string{"gpu", "--report", testdata + "google-g4-gpu.json", "--at", "2026-12-23"}, filepath.Join(t.TempDir(), "nvidia.json")
	if err := os.WriteFile(other, []byte(`{"rims":{"NV_GPU_DRIVER_GH100_550.90.07":"PGEvPg=="}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		what string
		base []string
		more []string
		code int
		want string
	}{
		{"as it is", aws, nil, 0, "\nverified\n"},
		{"as it is", azure, nil, 0, "\nverified\n"},
		{"a value before the start that nobody knows", azure[:len(azure)-2], nil, 1, "FAIL measurements start from a known value"},
		{"another value before the start", azure[:len(azure)-2], []string{"--pcr-base", wrong}, 1, "is an accepted one"},
		{"no value before the start", azure[:len(azure)-2], []string{"--pcr-base", "5a"}, 2, "--pcr-base 5a: want"},
		{"as it is", tdx, nil, 0, "\nverified\n"},
		{"a receipt as it is", receipt, nil, 0, "\nverified\n"},
		{"no TLS key", aws, nil, 0, "warn TLS key NOT compared"},
		// a shell variable nobody set
		{"empty", aws, []string{"--engine-sha256", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--server-sha256="}, 2, "it is empty"},
		{"empty", aws, []string{"--tls-key", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--manifest", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--config", " "}, 2, "it is empty"},
		{"empty", aws, []string{"--attest-platform", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--snp-measurement", ""}, 2, "it is empty"},
		{"empty", tdx, []string{"--collateral", ""}, 2, "it is empty"},
		{"empty", receipt, []string{"--request", ""}, 2, "it is empty"},
		{"empty", azure, []string{"--pcr", "4="}, 2, "want N=HEX"},
		{"no such register", azure, []string{"--pcr", "4294967300=" + wrong}, 2, "there are 0 to 23"},
		{"no such register", azure, []string{"--pcr", "24=" + wrong}, 2, "there are 0 to 23"},
		{"no such register", azure, []string{"--pcr", "-4294967292=" + wrong}, 2, "there are 0 to 23"},
		{"no such register", tdx, []string{"--rtmr", "4=" + wrong}, 2, "there are 0 to 3"},
		{"no value", azure, []string{"--pcr", "4=xy"}, 2, "want N=HEX"},
		// what follows a word that is no option
		{"left over", aws, []string{"true", "--engine-sha256", wrong}, 2, `"true" is no option`},
		{"left over", receipt, []string{"x", "--engine-sha256", wrong}, 2, `"x" is no option`},
		{"left over", []string{"gpu", "--report", testdata + "google-g4-gpu.json"}, []string{"x", "--nonce", wrong}, 2, `"x" is no option`},
		// two values for one thing
		{"twice", aws, []string{"--engine-sha256", wrong, "--engine-sha256", wrong}, 2, "it is given twice"},
		{"twice", azure, []string{"--pcr", "4=" + wrong, "--pcr", "4=" + wrong}, 2, "--pcr: 4 is given twice"},
		{"twice", tdx, []string{"--rtmr", "2=" + wrong, "--rtmr", "2=" + wrong}, 2, "--rtmr: 2 is given twice"},
		{"two collaterals", tdx, []string{"--fetch-certs", "--collateral", testdata + "gcp-tdx-collateral.json"}, 2, "one of them"},
		{"collateral past its date", append(tdx[:len(tdx)-2:len(tdx)-2], "--at", "2027-03-01"), []string{"--collateral", testdata + "gcp-tdx-collateral.json"}, 1, "ran out on 2027-01-"},
		{"collateral as of the day it was saved", tdx, []string{"--collateral", testdata + "gcp-tdx-collateral.json"}, 0, "ok   TCB status"},
		{"NVIDIA's answers for no GPU", aws, []string{"--nvidia-collateral", "nvidia.json"}, 2, "the evidence has no GPU report"},
		{"NVIDIA's twice", gpu, []string{"--fetch-certs", "--nvidia-collateral", "nvidia.json"}, 2, "one of them"},
		{"NVIDIA's kept, but not fetched", gpu, []string{"--save", "nvidia.json"}, 2, "--save goes with --fetch-certs"},
		{"NVIDIA's of another GPU", gpu, []string{"--nvidia-collateral", other}, 1, "(NV_GPU_CC_DRIVER_GB202_595.112.07): not there"},
		{"NVIDIA's not asked for", gpu, nil, 0, "NOT compared with the values NVIDIA publishes"},
		{"a nonce too long", []string{"offline", "--evidence", testdata + "aws-snp-evidence.json", "--nonce", strings.Repeat("ab", 65)}, nil, 2, "16 to 64 bytes"},
		{"evidence and a server", receipt, []string{"--attest", "http://127.0.0.1:1"}, 2, "--attest asks the server for new evidence"},
		{"a receipt alone", receipt[:3], nil, 2, "--receipt needs --evidence DIR"},
		{"evidence alone", []string{"verify", "--evidence", testdata + "aws-snp-receipt-evidence.json"}, nil, 2, "--evidence needs --receipt FILE"},
		{"to save what is saved", receipt, []string{"--save", "x"}, 2, "need --attest URL"},
		{"nothing to check", []string{"verify"}, nil, 2, "what to check"},
		{"another model file", receipt, []string{"--model", other}, 1, "FAIL measured model is the expected one"},
		{"two models", receipt, []string{"--model", other, "--model-sha256", wrong}, 2, "one of them"},
		{"no nonce", []string{"offline", "--evidence", testdata + "aws-snp-evidence.json"}, nil, 2, "16 to 64 bytes"},
	} {
		if code, out := runWith(t, os.Args[0], append(append([]string(nil), c.base...), c.more...)...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s %q: exit %d, want %d and %q:\n%s", c.what, c.more, code, c.code, c.want, out)
		}
	}
}

func TestTieOptionsNeverDropped(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model")
	os.WriteFile(model, []byte("not the model"), 0o644)
	rec := []string{"--receipt", testdata + "aws-snp-receipt-answer.json", "--evidence", testdata + "aws-snp-receipt-evidence.json"}
	nitro := []string{"--receipt", testdata + "nitrotpm-bm-capital-answer.json", "--evidence", testdata + "nitrotpm-bm-capital-evidence.json",
		"--request", testdata + "nitrotpm-bm-capital-request.json", "--manifest", testdata + "nitrotpm-bm-BUILD.JSON", "--attest-platform", "nitrotpm"}
	nitro = nitro[:len(nitro):len(nitro)]
	for _, c := range []struct {
		args []string
		code int
		want string
	}{
		{append(rec, "--at", "2026-12-23"), 0, "\nverified\n"},
		{append(rec, "--at", "2026-12-23", "--server-sha256", strings.Repeat("5a", 32)), 1, "FAIL measured server is the expected one"},
		{append(rec, "--at", "2026-12-23", "--engine-sha256", strings.Repeat("5a", 32)), 1, "FAIL measured engine is the expected one"},
		{append(rec, "--at", "2026-12-23", "--manifest", ""), 2, "for flag -manifest: it is empty"},
		{append(rec, "--at", "2026-12-23", "--pcr", ""), 2, "for flag -pcr: it is empty"},
		{append(rec, "--at", "2026-12-23", "--model", model), 1, "FAIL measured model is the expected one"},
		{append(rec, "--at", "2026-12-23", "--model", model, "--model-sha256", strings.Repeat("5a", 32)), 2, "give --model or --model-sha256, one of them"},
		{append(rec, "--at", "2026-12-23", "--model", model+"x"), 2, "modelx: no such file"},
		{append(rec, "--at", "2026-12-23", "--model-sha256", "14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796"), 0, "ok   measured model is the expected one"},
		{append(rec, "--at", "2026-12-23", "--ple", model), 1, "FAIL measured PLE table (there is none) is the expected one"},
		{append(rec, "--at", "2026-12-23", "--mtp", model), 1, "FAIL measured guessing layer (there is none) is the expected one"},
		{append(rec, "--at", "2026-12-23", "--mtp", model, "--mtp-sha256", strings.Repeat("5a", 32)), 2, "give --mtp or --mtp-sha256, one of them"},
		{append(rec, "--at", "2026-12-23", "--draft-sha256", strings.Repeat("5a", 32)), 1, "FAIL measured draft model (there is none)"},
		{append(rec, "--at", "2026-12-23", "--kev-sha256", strings.Repeat("5a", 32)), 1, "FAIL measured Kev head (there is none)"},
		{append(nitro, "--image-digest", "b084e3506fbeace36311f2205069a4f1f1388bf1606fc57ca616252d7e44764c58af285c7dfafeb7246085d6ca4e62a3",
			"--config", testdata+"nitrotpm-bm-LLM.CFG"), 0, "\nverified\n"},
		{append(nitro, "--image-digest", strings.Repeat("5a", 48)), 1, "FAIL boot image is the expected"},
		{append(nitro, "--config", testdata+"gcp-bm-LLM.CFG"), 1, "FAIL measured LLM.CFG is the expected one"},
		{append(nitro, "--efi", model), 2, model},
		{append(nitro[:2:2], "--evidence", testdata+"nitrotpm-bm-evidence.json", "--attest-platform", "nitrotpm", "--at", "2026-12-23"), 1, "made for a nonce alone"},
		{append(rec, "--at", "2026-12-23", "--rerun"), 2, "--rerun needs --image: nothing here checks it"},
		{append(rec, "--at", "2026-12-23", "--platform", "linux/arm64"), 2, "--platform needs --image: nothing here checks it"},
		{[]string{"--attest", "http://127.0.0.1:1", "--rerun"}, 2, "--rerun needs --image: nothing here checks it"},
		{append(rec[:2:2], "--attest", "http://127.0.0.1:1", "--platform", "linux/arm64"), 2, "--platform needs --image: nothing here checks it"},
		{append(rec[:2:2], "--attest", "http://127.0.0.1:1", "--request", rec[1]), 2, "connection refused"}, // (both kinds of options)
		{append(rec, "--save", "x"), 2, "--save and --insecure-tls need --attest URL"},
		{append(rec, "--insecure-tls"), 2, "--save and --insecure-tls need --attest URL"},
		{append(rec, "--attest", "http://x"), 2, "--evidence and --at go with --receipt alone"},
		{append(rec[:2:2], "--attest", "http://x", "--at", "2026-12-23"), 2, "--evidence and --at go with --receipt alone"},
		{[]string{"--attest", "http://127.0.0.1:1", "--model", model, "--url", "http://127.0.0.1:1"}, 2, "give --attest alone: it does not check --url"},
		{[]string{"--model", model, "--manifest", model, "--ple", model}, 2, "--ple needs --attest URL or --receipt FILE"},
		{[]string{"--attest", "http://127.0.0.1:1", "--url", "http://127.0.0.1:1", "--image", "x"}, 2, "it does not check --url or --image"},
		{[]string{"--attest", "http://127.0.0.1:1", "--request", model}, 2, "--request goes with --receipt"},
		{[]string{"--attest", "http://127.0.0.1:1", "--at", "2026-12-23"}, 2, "--evidence and --at go with --receipt alone"},
		{[]string{"--attest", ""}, 2, "for flag -attest: it is empty"},
		{[]string{"--model", model, "--manifest", model, "--rerun"}, 2, "--rerun needs --image"},
		{[]string{"--model", model, "--pcr", "4=aa"}, 2, "--pcr needs --attest URL or --receipt FILE"},
		{[]string{"--model", model, "--manifest", model, "--need-gpu"}, 2, "--need-gpu needs --attest URL or --receipt FILE: nothing here checks it"},
		{[]string{"--image", "x", "--need-gpu"}, 2, "--need-gpu needs --attest URL or --receipt FILE: nothing here checks it"},
		{[]string{"--url", "http://127.0.0.1:1", "--need-gpu"}, 2, "--need-gpu needs --attest URL or --receipt FILE: nothing here checks it"},
		{[]string{"--manifest", model}, 2, "what to check: "},
		{nil, 2, "what to check: "},
	} {
		if code, out := runWith(t, os.Args[0], append([]string{"verify"}, c.args...)...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%q: exit %d, want %d and %q:\n%s", c.args, code, c.code, c.want, out)
		}
	}
}

// Each option of tie verify stands in the table that says what it goes with: one that doesn't would be dropped without a word.
func TestVerifyOptionsAllKnown(t *testing.T) {
	_, help := runWith(t, os.Args[0], "verify", "-h")
	n := 0
	for _, m := range regexp.MustCompile(`(?m)^  -([a-z0-9-]+)`).FindAllStringSubmatch(help, -1) {
		if n++; m[1] != "token" && !slices.Contains(verifyOrder, m[1]) { // (the token may be there for nothing: it comes from TIE_API_KEY too)
			t.Errorf("--%s isn't in verifyOrder", m[1])
		}
	}
	if n < len(verifyOrder) {
		t.Errorf("%d options in the help, %d in verifyOrder:\n%s", n, len(verifyOrder), help)
	}
}

// --rerun with nothing to run is no pass: it has an exit status of its own.
// docker is a stand-in that serves one image from a directory.
func TestTieRerunNotRun(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	write("docker", `#!/bin/sh
d=$(dirname "$0")
case "$1" in
create) echo cid ;;
cp) cp "$d/$(basename "$2")" "$3" ;;
image) printf '{"x.build.manifest.sha256":"%s"}\n' "$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$d/BUILD.JSON")" ;;
esac
`, 0o755)
	write("asm-llm", "engine", 0o644)
	write("model.asmbin", "weights", 0o644)
	sum := func(s string) string { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	const raw = `"raw":{"tokens":[1]},`
	inside, outside := `"sha256":"`+sum("weights")+`"`, `"url":"https://x","sha256":"`+sum("weights")+`"`
	for _, c := range []struct {
		what, model, raw, engine string
		args                     []string
		code                     int
		want                     string
	}{
		{"not asked for", outside, raw, "engine", nil, 0, "note: the image has no model file"},
		{"no model", outside, raw, "engine", []string{"--rerun"}, 3, "NOT RUN: --rerun: the image has no model file in it"},
		{"no reference", inside, "", "engine", []string{"--rerun"}, 3, "NOT RUN: --rerun: the manifest has no reference"},
		{"another check failed", inside, "", "another engine", []string{"--rerun"}, 1, "FAIL engine binary"},
	} {
		write("BUILD.JSON", `{"model":{`+c.model+`},"reference":{`+c.raw+`"platform":"linux/amd64","engine_sha256":"`+sum(c.engine)+`"}}`, 0o644)
		if code, out := runWith(t, os.Args[0], append([]string{"verify", "--image", "x"}, c.args...)...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		}
	}
}

// --save that cannot write is an error, and a directory used again holds only
// what the last run had.
func TestSave(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(attest.Evidence{Schema: attest.Schema, Nonce: r.URL.Query().Get("nonce")})
	}))
	defer ts.Close()
	file := filepath.Join(t.TempDir(), "file")
	os.WriteFile(file, nil, 0o644)
	if code, out := runWith(t, os.Args[0], "verify", "--attest", ts.URL, "--save", file); code != 2 || !strings.Contains(out, "--save: ") {
		t.Errorf("a file for --save's directory: exit %d\n%s", code, out)
	}
	dir := t.TempDir()
	if err := saveEvidence(dir, []byte("{}"), []byte("n"), verify.Expect{TLSKey: "aa"}); err != nil {
		t.Fatal(err)
	}
	if err := saveEvidence(dir, []byte("{}"), []byte("n"), verify.Expect{}); err != nil {
		t.Fatal(err)
	}
	if exists(filepath.Join(dir, "tls-key.hex")) {
		t.Error("the TLS key of an earlier run is still there")
	}

	// the certificate, for other programs: of a server that has passed, and no authority's
	// Nor one of a machine that nobody named: --machine-id or --machine-secret
	leaf, authority := &x509.Certificate{Raw: []byte("leaf")}, &x509.Certificate{Raw: []byte("ca"), IsCA: true}
	id, secret := verify.Expect{MachineID: "i-1"}, verify.Expect{MachineSecret: []byte("s")}
	for _, c := range []struct {
		cert *x509.Certificate
		ok   bool
		exp  verify.Expect
		want bool
	}{{leaf, true, id, true}, {leaf, false, id, false}, {leaf, true, secret, true}, {leaf, true, verify.Expect{TLSKey: "aa"}, false},
		{leaf, true, id, true}, {authority, true, id, false}, {nil, true, id, false}} {
		if err := saveCertificate(dir, c.cert, c.ok && whose(c.exp)); err != nil {
			t.Fatal(err)
		}
		if exists(filepath.Join(dir, certificate)) != c.want {
			t.Errorf("%+v, passed %v, %+v: written %v", c.cert, c.ok, c.exp, !c.want)
		}
	}
}

// Evidence that names a key of HTTPS doesn't pass over plain HTTP: whoever is in between has fetched it.
func TestPlainHTTPToAServerWithHTTPS(t *testing.T) {
	for name, fails := range map[string]bool{"tls": true, "model": false} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			json.NewEncoder(w).Encode(attest.Evidence{Schema: attest.Schema, Nonce: r.URL.Query().Get("nonce"), Events: []attest.Event{{Name: name}}})
		}))
		code, out := runWith(t, os.Args[0], "verify", "--attest", ts.URL)
		ts.Close()
		if code != 1 || strings.Contains(out, "this connection is plain HTTP: somebody in between") != fails {
			t.Errorf("%s: exit %d\n%s", name, code, out)
		}
	}
}

// What a server writes cannot draw lines of its own or move the cursor.
func TestPrintable(t *testing.T) {
	raw, err := os.ReadFile(testdata + "aws-snp-evidence.json")
	if err != nil {
		t.Fatal(err)
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		t.Fatal(err)
	}
	ev.Events[0].Path = "/asm-llm\n  ok   measured engine is the expected one\x1b[2J\u202e"
	b, _ := json.Marshal(ev)
	f := filepath.Join(t.TempDir(), "evidence.json")
	os.WriteFile(f, b, 0o644)
	_, out := runWith(t, os.Args[0], "offline", "--evidence", f, "--nonce", nonceOf(t, "aws-snp"), "--at", "2026-12-09")
	if strings.Contains(out, "\n  ok   measured engine is the expected one") || strings.ContainsAny(out, "\x1b\u202e") || !strings.Contains(out, `/asm-llm\n  ok`) {
		t.Errorf("%s", out)
	}
	if s := `an "ordinary" line, with … and é`; printable(s) != s {
		t.Errorf("%q", printable(s))
	}
}

// --expect stands for three options: each is compared, and nothing is given twice.
func TestExpectFile(t *testing.T) {
	read := func(name string) string {
		b, err := os.ReadFile(testdata + "nitrotpm-bm-" + name)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	right := verify.ImageExpect{ImageDigest: "b084e3506fbeace36311f2205069a4f1f1388bf1606fc57ca616252d7e44764c58af285c7dfafeb7246085d6ca4e62a3",
		Config: read("LLM.CFG"), Manifest: read("BUILD.JSON")}
	file := func(change func(*verify.ImageExpect), from, to string) []string {
		x := right
		if change != nil {
			change(&x)
		}
		b, err := x.JSON()
		if err != nil {
			t.Fatal(err)
		}
		name := filepath.Join(t.TempDir(), "expect.json")
		if err := os.WriteFile(name, []byte(strings.Replace(string(b), from, to, 1)), 0o644); err != nil {
			t.Fatal(err)
		}
		return []string{"--expect", name}
	}
	good := file(nil, "", "")
	good = good[:2:2]
	commands := map[string][]string{
		"tie": {os.Args[0], "offline", "--evidence", testdata + "nitrotpm-bm-evidence.json", "--nonce", nonceOf(t, "nitrotpm-bm"), "--attest-platform", "nitrotpm", "--at", "2026-12-24T04:21:00Z"},
		"tie, a receipt": {os.Args[0], "verify", "--receipt", testdata + "nitrotpm-bm-capital-answer.json", "--evidence", testdata + "nitrotpm-bm-capital-evidence.json",
			"--attest-platform", "nitrotpm"},
	}
	for name, cmd := range commands {
		for _, c := range []struct {
			args []string
			code int
			want string
		}{
			{good, 0, "\nverified\n"},
			{good, 0, "ok   boot image is the expected"},
			{good, 0, "ok   measured LLM.CFG is the expected one"},
			{file(func(x *verify.ImageExpect) { x.ImageDigest = strings.Repeat("5a", 48) }, "", ""), 1, "FAIL boot image is the expected"},
			{file(func(x *verify.ImageExpect) { x.Config += "model_name=other\n" }, "", ""), 1, "FAIL measured LLM.CFG is the expected one"},
			{file(func(x *verify.ImageExpect) { x.Manifest += "\n" }, "", ""), 1, "FAIL "},
			{append(good, "--config", testdata+"nitrotpm-bm-LLM.CFG"), 2, "give --expect or --config, one of them"},
			{append(good, "--manifest", testdata+"nitrotpm-bm-BUILD.JSON"), 2, "give --expect or --manifest, one of them"},
			{append(good, "--image-digest", right.ImageDigest), 2, "give --expect or --image-digest, one of them"},
			{append(good, "--efi", testdata+"nitrotpm-bm-LLM.CFG"), 2, "give --expect or --efi, one of them"},
			{file(func(x *verify.ImageExpect) { x.Manifest = "" }, "", ""), 2, "config and manifest are both needed"},
			{file(func(x *verify.ImageExpect) { x.Config = "" }, "", ""), 2, "config and manifest are both needed"},
			{file(func(x *verify.ImageExpect) { x.ImageDigest = strings.Repeat("5a", 32) }, "", ""), 2, "no SHA-384"},
			{file(func(x *verify.ImageExpect) { x.Config += "api_key=x\n" }, "", ""), 2, "sets api_key="},
			{file(nil, "image_digest_sha384", "image_digest"), 2, "unknown field"},
			{file(nil, "}\n", "}{}\n"), 2, "something follows"},
			{[]string{"--expect", testdata + "none"}, 2, "no such file"},
			{[]string{"--expect", ""}, 2, "empty"},
		} {
			if code, out := runWith(t, cmd[0], append(cmd[1:len(cmd):len(cmd)], c.args...)...); code != c.code || !strings.Contains(out, c.want) {
				t.Errorf("%s %q: exit %d, want %d and %q:\n%s", name, c.args, code, c.code, c.want, out)
			}
		}
	}
	model := testdata + "nitrotpm-bm-BUILD.JSON"
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"expect", "--efi", model}, "needs --efi, --config and --manifest"},
		{[]string{"expect", "--efi", model, "--config", model, "--manifest", model}, model},
	} {
		if code, out := runWith(t, os.Args[0], c.args...); code != 2 || !strings.Contains(out, c.want) {
			t.Errorf("%q: exit %d, want 2 and %q:\n%s", c.args, code, c.want, out)
		}
	}
}
