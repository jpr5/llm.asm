package verify

// The nitrotpm path against a software NitroTPM and a test root
// (attest/nitrotest): the server side (attest.OpenNitroTPM) and the verifier
// meet end to end, offline. Recordings from a real instance are in
// nitrotpm_cloud_test.go.

import (
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/fxamacker/cbor/v2"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
)

var nitroNow = time.Date(2026, 12, 22, 12, 0, 0, 0, time.UTC)

func nitroSigner(t *testing.T) *nitrotest.Signer {
	t.Helper()
	s, err := nitrotest.NewSigner(nitroNow)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func openNitro(t *testing.T, tpm *nitrotest.TPM, files []attest.File) *attest.Device {
	t.Helper()
	d, err := attest.OpenNitroTPM(tpm.RM(), tpm.Raw, attest.Options{PCR: 15, Files: files, Arch: "arm64", Mode: "exact"})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// nitroEvidence goes through JSON, as it does on the wire.
func nitroEvidence(t *testing.T, d *attest.Device, nonce, build []byte) *attest.Evidence {
	t.Helper()
	ev, err := d.Evidence(nonce, build)
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(ev)
	if err != nil {
		t.Fatal(err)
	}
	out := &attest.Evidence{}
	if err := json.Unmarshal(b, out); err != nil {
		t.Fatal(err)
	}
	return out
}

// withDocument is ev with another document.
func withDocument(ev *attest.Evidence, doc []byte) *attest.Evidence {
	e := *ev
	p := *ev.Platform
	p.Document = doc
	e.Platform = &p
	return &e
}

func newNitroTPM(signer *nitrotest.Signer) *nitrotest.TPM {
	m := &nitrotest.TPM{Signer: signer, Now: nitroNow}
	m.SHA384[4][0], m.SHA384[15][0], m.SHA256[15][0] = 4, 1, 1 // a boot loader; systemd's machine id
	return m
}

func TestNitroRoot(t *testing.T) {
	b, rest := pem.Decode([]byte(NitroRootPEM))
	if b == nil || len(rest) != 0 {
		t.Fatal("not one PEM block")
	}
	if h := sha256.Sum256(b.Bytes); hex.EncodeToString(h[:]) != NitroRootSHA256 {
		t.Fatalf("fingerprint %x, AWS publishes %s", h, NitroRootSHA256)
	}
	c, err := x509.ParseCertificate(b.Bytes)
	if err != nil || !c.IsCA || c.Subject.CommonName != "aws.nitro-enclaves" || c.CheckSignatureFrom(c) != nil {
		t.Fatalf("root: %v %+v", err, c.Subject)
	}
}

func TestNitroTPMSim(t *testing.T) {
	signer := nitroSigner(t)
	tlsKey := hex.EncodeToString(attest.TLSKeyDigest(&x509.Certificate{RawSubjectPublicKeyInfo: []byte("key")}))
	newTPM := func() *nitrotest.TPM { return newNitroTPM(signer) }
	nonce := []byte(strings.Repeat("n", 32))
	pcr4 := "04" + strings.Repeat("00", 47)
	expect := func() Expect {
		return Expect{Nonce: nonce, nitroRoots: signer.Roots(), Manifest: []byte(snpManifest()), TLSKey: tlsKey,
			PCRs: map[int]string{4: pcr4}, Platforms: []string{"nitrotpm"}, Now: nitroNow}
	}
	tpm := newTPM()
	d := openNitro(t, tpm, snpFiles(t, "weights"))
	ev := nitroEvidence(t, d, nonce, nil)
	if ev.Platform.Type != "nitrotpm" || ev.Quote != nil || ev.AK != nil || ev.PCRs != nil || ev.PCR != 15 {
		t.Fatalf("evidence: %+v", ev)
	}
	if n := len(tpm.NV); n != 0 {
		t.Fatalf("%d NV indices left behind", n)
	}
	r := Verify(ev, expect())
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	if h := sha256.Sum256([]byte("weights")); r.ModelSHA256 != hex.EncodeToString(h[:]) {
		t.Fatalf("model %s", r.ModelSHA256)
	}
	// the SHA-256 bank holds the same events under the rule of the other platforms
	base := make([]byte, 32)
	base[0] = 1
	if v, err := attest.Replay(base, ev.Events); err != nil || string(v) != string(tpm.SHA256[15][:]) {
		t.Fatalf("SHA-256 bank %x, want %x (%v)", tpm.SHA256[15], v, err)
	}

	t.Run("says whose word it is", func(t *testing.T) {
		i := slices.IndexFunc(r.Checks, func(c Check) bool {
			return c.Status == "warn" && strings.Contains(c.What, "AWS signs") && strings.Contains(c.What, "not a confidential VM")
		})
		if i < 0 {
			t.Fatalf("no such warning: %q", checkTexts(r))
		}
		for _, c := range r.Checks {
			if strings.Contains(c.What, "AMD") || strings.Contains(c.What, "hardware") {
				t.Errorf("%s", c.What)
			}
		}
		if slices.ContainsFunc(r.Checks, func(c Check) bool { return strings.Contains(c.What, "not pinned") }) {
			t.Error("a pinned PCR 4 reported as not pinned")
		}
		e := expect()
		e.PCRs = nil
		if r := Verify(ev, e); !r.OK() || !strings.Contains(strings.Join(checkTexts(r), "\n"), "the VM's operating system is as it says: not pinned here: --pcr 4=HEX") {
			t.Errorf("without a pinned PCR: %q", checkTexts(r))
		}
	})
	t.Run("another nonce", func(t *testing.T) {
		e := expect()
		e.Nonce = []byte(strings.Repeat("m", 32))
		mustFail(t, Verify(ev, e), "it holds the nonce")
		// the evidence's own nonce field changed to match
		e2 := *ev
		e2.Nonce = hex.EncodeToString(e.Nonce)
		onlyFail(t, Verify(&e2, e), "it holds the nonce")
	})
	t.Run("tampered document", func(t *testing.T) {
		// every byte of the envelope and a spread of the document's
		raw := ev.Platform.Document
		for i := 0; i < len(raw); i++ {
			if i > 12 && i < len(raw)-100 && i%97 != 0 {
				continue
			}
			b := slices.Clone(raw)
			b[i] ^= 1
			if Verify(withDocument(ev, b), expect()).OK() {
				t.Errorf("byte %d of %d changed and the document still verifies", i, len(raw))
			}
		}
		// a PCR changed in place: the signature alone gives it away
		_, doc, err := attest.ParseNitroDocument(raw)
		if err != nil {
			t.Fatal(err)
		}
		at := strings.Index(string(raw), string(doc.PCRs[15]))
		b := slices.Clone(raw)
		b[at] ^= 1
		mustFail(t, Verify(withDocument(ev, b), expect()), "signed by that certificate's key")
		mustFail(t, Verify(withDocument(ev, raw[:len(raw)-1]), expect()), "parses")
		mustFail(t, Verify(withDocument(ev, append(slices.Clone(raw), 0)), expect()), "parses")
		mustFail(t, Verify(withDocument(ev, nil), expect()), "parses")
	})
	t.Run("signed by another key", func(t *testing.T) {
		// a chain of the attacker's own, and the genuine certificates over
		// the attacker's signature
		other := nitroSigner(t)
		m := newTPM()
		m.Signer = other
		onlyFail(t, Verify(nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil), expect()), "chained to AWS's Nitro root")
		m = newTPM()
		m.Signer = &nitrotest.Signer{Root: signer.Root, Bundle: signer.Bundle, Leaf: signer.Leaf, Key: other.Key}
		onlyFail(t, Verify(nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil), expect()), "signed by that certificate's key")
	})
	t.Run("AWS's root, not the bundle's", func(t *testing.T) {
		e := expect()
		e.nitroRoots = nil
		onlyFail(t, Verify(ev, e), "chained to AWS's Nitro root")
	})
	t.Run("expired certificate", func(t *testing.T) {
		for _, now := range []time.Time{nitroNow.Add(3 * time.Hour), nitroNow.Add(-2 * time.Hour)} {
			e := expect()
			e.Now = now
			onlyFail(t, Verify(ev, e), "expired or is not yet valid")
		}
		// a check of a live server goes by the clock, not by the document
		e := expect()
		e.Now = time.Time{}
		if time.Since(nitroNow) > 2*time.Hour || time.Until(nitroNow) > time.Hour {
			onlyFail(t, Verify(ev, e), "expired or is not yet valid")
		}
	})
	t.Run("a CA missing", func(t *testing.T) {
		m := newTPM()
		m.Edit = func(d *attest.NitroDocument) { d.CABundle = d.CABundle[:2] }
		onlyFail(t, Verify(nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil), expect()), "chained to AWS's Nitro root")
	})
	t.Run("COSE header", func(t *testing.T) {
		s1, _, _ := attest.ParseNitroDocument(ev.Platform.Document)
		for _, h := range []map[int]int{{1: -7}, {1: -35, 2: 1}, {}} {
			raw, err := signer.Sign(s1.Payload, h)
			if err != nil {
				t.Fatal(err)
			}
			onlyFail(t, Verify(withDocument(ev, raw), expect()), "signed by that certificate's key")
		}
		// COSE's tag may be there; another may not
		for tag, ok := range map[uint64]bool{18: true, 17: false} {
			raw, _ := cbor.Marshal(cbor.RawTag{Number: tag, Content: ev.Platform.Document})
			if r := Verify(withDocument(ev, raw), expect()); r.OK() != ok {
				t.Errorf("tag %d: %q", tag, failedChecks(r))
			}
		}
	})
	t.Run("a Nitro Enclave's document", func(t *testing.T) { // the same root signs those
		s1, _, _ := attest.ParseNitroDocument(ev.Platform.Document)
		var m map[string]any
		if err := cbor.Unmarshal(s1.Payload, &m); err != nil {
			t.Fatal(err)
		}
		m["pcrs"] = m["nitrotpm_pcrs"]
		for range 2 {
			b, _ := cbor.Marshal(m)
			raw, err := signer.Sign(b, nil)
			if err != nil {
				t.Fatal(err)
			}
			mustFail(t, Verify(withDocument(ev, raw), expect()), "not a Nitro Enclave's")
			delete(m, "nitrotpm_pcrs")
		}
	})
	t.Run("swapped measurement", func(t *testing.T) {
		e2 := *ev
		e2.Events = slices.Clone(ev.Events)
		e2.Events[0], e2.Events[1] = ev.Events[1], ev.Events[0]
		e2.Events[0].Name, e2.Events[1].Name = "engine", "server"
		onlyFail(t, Verify(&e2, expect()), "events replay to the signed PCR 15")
		for i := range ev.Events {
			e2.Events = slices.Clone(ev.Events)
			e2.Events[i].SHA256 = strings.Repeat("00", 32)
			mustFail(t, Verify(&e2, expect()), "events replay to the signed PCR 15")
		}
		e2 = *ev
		e2.PCRBase = strings.Repeat("00", 48)
		mustFail(t, Verify(&e2, expect()), "events replay to the signed PCR 15")
		mustFail(t, Verify(&e2, expect()), "the server measured the names")
		e2.PCRBase = strings.Repeat("00", 32)
		mustFail(t, Verify(&e2, expect()), "base value given")
	})
	t.Run("another model", func(t *testing.T) {
		onlyFail(t, Verify(nitroEvidence(t, openNitro(t, newTPM(), snpFiles(t, "weightz")), nonce, nil), expect()), "measured model")
	})
	t.Run("terminator key", func(t *testing.T) {
		e := expect()
		e.TLSKey = strings.Repeat("ee", 32)
		onlyFail(t, Verify(ev, e), "measured TLS key")
	})
	t.Run("PCR", func(t *testing.T) {
		e := expect()
		e.PCRs = map[int]string{4: strings.Repeat("00", 48)}
		onlyFail(t, Verify(ev, e), "PCR 4 equals the pinned value")
		for _, p := range []int{0, 16, 23, 31, -1} { // resettable, or not there
			e2 := *ev
			e2.PCR = p
			onlyFail(t, Verify(&e2, expect()), "one software cannot reset")
		}
		m := newTPM()
		d := openNitro(t, m, snpFiles(t, "weights"))
		m.Edit = func(d *attest.NitroDocument) { d.Digest = "SHA256" }
		onlyFail(t, Verify(nitroEvidence(t, d, nonce, nil), expect()), "SHA-384 values")
		m.Edit = nil
		m.SHA384[15][0]++ // extended by something else since the start
		onlyFail(t, Verify(nitroEvidence(t, d, nonce, nil), expect()), "events replay")
	})
	t.Run("a confidential VM asked for", func(t *testing.T) {
		for _, p := range [][]string{nil, {"sev-snp", "azure-sev-snp"}} {
			e := expect()
			e.Platforms = p
			r := Verify(ev, e)
			for _, want := range []string{"not a confidential VM", "AWS vouches", "not encrypted against AWS", "--attest-platform nitrotpm"} {
				onlyFail(t, r, want)
			}
		}
		e := expect()
		e.SNPMeasurements = []string{snpMeasurement}
		onlyFail(t, Verify(ev, e), "not from a confidential VM")
		e = expect()
		e.ImageDigests = []string{strings.Repeat("00", 32)}
		onlyFail(t, Verify(ev, e), "bare-metal image")
		e2 := *ev
		e2.Kind = attest.KindBareMetal
		mustFail(t, Verify(&e2, expect()), "it holds SHA-256(nonce)") // the no-OS image never has a client's own bytes signed
		mustFail(t, Verify(&e2, expect()), "events: engine, server")
		e2 = *ev
		p := *ev.Platform
		p.Type = "sev-snp" // called what it is not
		e2.Platform = &p
		mustFail(t, Verify(&e2, Expect{Nonce: nonce}), "SEV-SNP report parses")
	})
	t.Run("restart", func(t *testing.T) { // the PCR goes on from where the last start left it
		m := newTPM()
		first := nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil)
		second := nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil)
		if first.PCRBase == second.PCRBase {
			t.Fatal("the same base twice")
		}
		if r := Verify(second, expect()); !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
	})
}

// How the document is asked for.
func TestNitroTPMRequest(t *testing.T) {
	signer := nitroSigner(t)
	open := func(m *nitrotest.TPM, raw bool) error {
		m.Signer, m.Now = signer, nitroNow
		opt := attest.Options{PCR: 15, Files: snpFiles(t, "weights")}
		rawTPM := m.Raw
		if !raw {
			rawTPM = nil
		}
		_, err := attest.OpenNitroTPM(m.RM(), rawTPM, opt)
		if n := len(m.NV) - m.Taken; err != nil && m.NV != nil && n != 0 {
			t.Errorf("%d NV indices left behind after %v", n, err)
		}
		return err
	}
	for _, c := range []struct {
		what   string
		tpm    *nitrotest.TPM
		raw    bool
		vendor string
		err    string
	}{
		{"Linux 6.3 or later", &nitrotest.TPM{}, true, "rm", ""},
		{"an older kernel", &nitrotest.TPM{OldKernel: true}, true, "rm raw", ""},
		{"an older kernel, /dev/tpm0 not there", &nitrotest.TPM{OldKernel: true}, false, "rm", "Linux before 6.3"},
		{"NV indices in use", &nitrotest.TPM{Taken: 3}, true, "rm", ""},
		{"no NV index free", &nitrotest.TPM{Taken: 300}, true, "", "no free NV index"},
		{"busy", &nitrotest.TPM{Retry: 4}, true, "rm rm rm rm rm", ""},
		{"busy for good", &nitrotest.TPM{Retry: 99}, true, "rm rm rm rm rm", "the command"},
		{"an instance type without documents", &nitrotest.TPM{NVIndexMax: 2048}, true, "", "at most 2048 bytes"},
		{"refused", &nitrotest.TPM{Refuse: "InternalError"}, true, "rm", `refused: "InternalError"`},
		{"a document without the PCR", &nitrotest.TPM{Edit: func(d *attest.NitroDocument) { delete(d.PCRs, 15) }}, true, "rm", "does not hold PCR 15"},
	} {
		err := open(c.tpm, c.raw)
		if got := strings.Join(c.tpm.Vendor, " "); got != c.vendor {
			t.Errorf("%s: the command went to %q, want %q", c.what, got, c.vendor)
		}
		if (err == nil) != (c.err == "") || err != nil && !strings.Contains(err.Error(), c.err) {
			t.Errorf("%s: %v, want %q", c.what, err, c.err)
		}
	}
}

// A signed receipt against the evidence of its start, weeks after AWS's
// signing certificate expired.
func TestNitroTPMReceipt(t *testing.T) {
	signer := nitroSigner(t)
	build := `{"engine":{"version":"1.2.3","revision":"abc"},"model":{"sha256":"` + hexSHA("weights") + `"}}`
	m := &nitrotest.TPM{Signer: signer, Now: nitroNow}
	start := func() (*attest.Device, *attest.Evidence) {
		files := snpFiles(t, "weights")
		bs := sha256.Sum256([]byte(build))
		files[2].Digest = bs[:]
		d := openNitro(t, m, files)
		return d, nitroEvidence(t, d, []byte("whoever asked, whenever, 32 byte"), []byte(build))
	}
	d, ev := start()
	exp := Expect{nitroRoots: signer.Roots(), Manifest: []byte(build), Platforms: []string{"nitrotpm"}} // Now: today
	const request = `{"messages":[]}`
	signed := d.SignReceipt([]byte(unsigned("weights", request)))
	r := VerifyReceipt(signed, []byte(request), ev, exp)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	if !strings.Contains(strings.Join(checkTexts(r), "\n"), "as of the document's own time") {
		t.Errorf("does not say which time: %q", checkTexts(r))
	}
	unnamed := exp
	unnamed.Platforms = nil
	onlyFail(t, VerifyReceipt(signed, nil, ev, unnamed), "--attest-platform nitrotpm")
	onlyFail(t, VerifyReceipt([]byte(strings.Replace(string(signed), `"tokens":2`, `"tokens":3`, 1)), nil, ev, exp), "the signature is its key's")

	d2, ev2 := start()
	onlyFail(t, VerifyReceipt(signed, nil, ev2, exp), "another start")
	onlyFail(t, VerifyReceipt(d2.SignReceipt([]byte(unsigned("weights", request))), nil, ev, exp), "another start")
	ev2.Events[len(ev2.Events)-2] = ev.Events[len(ev.Events)-2] // the key written in
	onlyFail(t, VerifyReceipt(signed, nil, ev2, exp), "events replay")

	late := exp
	late.Now = nitroNow.Add(24 * time.Hour) // --at, a time the certificate does not cover
	onlyFail(t, VerifyReceipt(signed, nil, ev, late), "expired or is not yet valid")
}
