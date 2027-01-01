package verify

import (
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Evidence from Azure and AWS names the machine, where the signature covers it. The
// id of the azure-snp-receipt machine is the vmId in Azure's own record of its creation; the
// recordings of azure-tdx have it blanked.
func TestMachineID(t *testing.T) {
	azure := func(name string) string {
		t.Helper()
		ev, _ := load(t, name)
		hcl, err := attest.ParseHCLReport(ev.Platform.HCLReport)
		if err != nil {
			t.Fatal(err)
		}
		_, s, ok := strings.Cut(string(hcl.RuntimeData), `"vmUniqueId":"`)
		if !ok {
			t.Fatalf("%s: no id", name)
		}
		return s[:36]
	}
	for name, id := range map[string]string{"azure-snp-receipt": azure("azure-snp-receipt"), "azure-bm": azure("azure-bm"), "azure-tdx": azure("azure-tdx"), "azure-tdx-bm": azure("azure-tdx-bm"), "nitrotpm-bm": "i-07579dbd3e17a3914"} {
		ev, nonce := load(t, name)
		ev.Events[0].Path = "the evidence is from the machine i-0" // the server's word
		for want, status := range map[string]string{id: "ok", strings.ToLower(id): "ok", "i-0": "FAIL", id[:len(id)-1]: "FAIL"} {
			hasCheck(t, Verify(ev, Expect{Nonce: nonce, MachineID: want}), status, "the evidence is from the machine "+want+": it names "+id)
		}
		hasCheck(t, Verify(ev, Expect{Nonce: nonce}), "warn", "NOT checked whose machine this is")
	}
	// where the checks ended before the machine's name was read, it isn't said to have none
	r := &Result{}
	r.add(false, "something before it")
	checkMachine(r, &attest.Evidence{}, Expect{MachineID: "i-0"})
	hasCheck(t, r, "FAIL", "not looked at, since a check above failed")
	for _, name := range []string{"aws-snp", "gcp-snp"} {
		ev, nonce := load(t, name)
		mustFail(t, Verify(ev, Expect{Nonce: nonce, Now: recorded, MachineID: "i-0"}), "nothing signed in it names one")
	}
}

// On Google Cloud's TDX the machine is a digest of three things.
func TestGoogleOwner(t *testing.T) {
	const id = "123456789012/us-central1-a/4567890123456789012"
	// printf '{"instanceId":4567890123456789012,"numericalProjectId":123456789012,"zone":"us-central1-a"}' | shasum -a 384
	const want = "dd77c2e48b7fb4698163de9cf195b3e99df41d76f4bae60269583f78834a34c69c2f9e368ceec0df80bb9601686c1543"
	if got, err := GoogleOwner(id); err != nil || got != want {
		t.Errorf("%s %v", got, err)
	}
	for _, bad := range []string{"", "1/us-central1-a", "1/us-central1-a/x", "p/us-central1-a/2", "1//2", `1/a","x":"/2`, "1/a/2/3", "1/a/2 "} {
		if got, err := GoogleOwner(bad); err == nil {
			t.Errorf("%q: %s", bad, got)
		}
	}
	tdx := &attest.Evidence{Platform: &attest.Platform{Type: attest.PlatformTDX}, Kind: attest.KindBareMetal}
	for _, c := range []struct{ id, machine, status, want string }{
		{id, want, "ok", "it names " + want},
		{strings.Replace(id, "/4", "/5", 1), want, "FAIL", "it names " + want},
		{id, "", "FAIL", "nothing signed in it names one"},
		{"tie-x", want, "FAIL", "PROJECTNUMBER/ZONE/INSTANCEID"},
	} {
		r := &Result{machine: c.machine}
		checkMachine(r, tdx, Expect{MachineID: c.id})
		hasCheck(t, r, c.status, c.want)
	}
	ev, nonce := load(t, "gcp-tdx") // a real quote has the field
	const word = "the machine's name is the host's word"
	hasCheck(t, Verify(ev, Expect{Nonce: nonce, MachineID: id}), "FAIL", word)
	// in a container it's no proof, also where it's the right name: each host can have it signed
	r := Verify(ev, Expect{Nonce: nonce})
	if r.machine != "" {
		t.Errorf("a container's evidence names the machine %s", r.machine)
	}
	hasCheck(t, r, "info", "the host sets it")
}

// The secret that a machine was started with, on evidence that the hardware signs.
func TestMachineSecret(t *testing.T) {
	signer, roots := testSigner(t)
	nonce := []byte(strings.Repeat("n", 32))
	secret, other := make([]byte, 32), []byte(strings.Repeat("s", 32))
	key, theirs := []byte(strings.Repeat("k", 32)), []byte(strings.Repeat("t", 32))
	evidence := func(tls, machine []byte) *attest.Evidence {
		t.Helper()
		files := snpFiles(t, "weights")[:4]
		if tls != nil {
			files = append(files, attest.File{Name: "tls", Digest: tls})
		}
		if machine != nil {
			files = append(files, attest.File{Name: attest.MachineEvent, Digest: machine})
		}
		return must(must(attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files, Arch: "amd64", Mode: "exact"})).Evidence(nonce, nil))
	}
	exp := Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement}, MachineSecret: secret, TLSKey: hex.EncodeToString(key),
		Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	ours := evidence(key, attest.MachineBinding(secret, key))
	wantNone(t, Verify(ours, exp))
	const what = "the machine has the secret that it was started with"
	onlyFail(t, Verify(evidence(key, nil), exp), "the server says nothing on that")
	onlyFail(t, Verify(evidence(key, attest.MachineBinding(other, key)), exp), what)
	onlyFail(t, Verify(evidence(key, attest.MachineBinding(secret, theirs)), exp), what)
	noKey := exp
	noKey.TLSKey = ""
	onlyFail(t, Verify(evidence(nil, attest.MachineBinding(secret, key)), noKey), "the evidence names no TLS key")
	written := evidence(key, attest.MachineBinding(other, key)) // the right one, written in afterwards
	written.Events[5].SHA256 = hex.EncodeToString(attest.MachineBinding(secret, key))
	onlyFail(t, Verify(written, exp), "REPORT_DATA covers the measurements")
	none := exp
	none.MachineSecret = nil
	hasCheck(t, Verify(ours, none), "warn", "(--machine-secret: whoever started it has that)")

	// the binding is what the documents say, byte for byte:
	// (printf tie-start-binding/1; head -c 32 /dev/zero | tr '\\0' k) | openssl dgst -sha256 -mac HMAC -macopt hexkey:00…00
	if got := hex.EncodeToString(attest.MachineBinding(secret, key)); got != "0edf79479298cffc4ec693694395c625952083f8e0a6dcec6d011f4f6101236f" {
		t.Error(got)
	}
}

func TestReadMachineSecret(t *testing.T) {
	f := filepath.Join(t.TempDir(), "f")
	h := strings.Repeat("5a", 32)
	for content, ok := range map[string]bool{h: true, h + "\n": true, `{"name":"tie-a","machine_secret":"` + h + `"}`: true,
		"": false, h[2:]: false, h + "5a": false, "x" + h[1:]: false, `{"name":"tie-a"}`: false, `{"machine_secret":"5a"}`: false, `{"machine_secret":`: false} {
		if err := os.WriteFile(f, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		b, err := attest.ReadMachineSecret(f)
		if (err == nil) != ok || ok && hex.EncodeToString(b) != h {
			t.Errorf("%q: %x %v", content, b, err)
		}
		if err != nil && content != "" && strings.Contains(err.Error(), "5a5a") {
			t.Errorf("the error has the secret in it: %v", err)
		}
	}
	a, _ := attest.NewMachineSecret()
	b, _ := attest.NewMachineSecret()
	if len(a) != 64 || a == b {
		t.Errorf("%q %q", a, b)
	}
}
