package verify

// Nothing of the evidence that the hardware hasn't signed may turn a check that failed
// into one that passes: the names of the measurements, the value they start from, the
// server's architecture, and what is left out.

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
)

// older makes sev-snp evidence as a server gave it that didn't measure the names.
func older(t *testing.T, f *fakeSNP, ev *attest.Evidence, nonce []byte) *attest.Evidence {
	t.Helper()
	e := *ev
	if n := len(e.Events) - 1; e.Events[n].Name == "start" {
		e.Events = e.Events[:n]
	}
	value := must(attest.Replay(make([]byte, 32), e.Events))
	p := *e.Platform
	p.Report = must(f.quote(attest.SNPReportData(nonce, value)))[:abi.ReportSize]
	e.Platform = &p
	return &e
}

func renamed(ev *attest.Evidence, from, to string) *attest.Evidence {
	e := *ev
	e.Events = append([]attest.Event(nil), ev.Events...)
	for i := range e.Events {
		if e.Events[i].Name == from {
			e.Events[i].Name = to
		}
	}
	return &e
}

func TestManifestLeftOut(t *testing.T) {
	for _, name := range []string{"aws-snp", "aws-snp-tampered", "gcp-snp-tampered"} {
		ev, nonce := load(t, name)
		exp := Expect{Nonce: nonce, Now: awsRecorded, TLSKey: tlsKey(t, map[bool]string{true: name, false: "aws-snp"}[name != "aws-snp"])}
		ev.Build = nil
		onlyFail(t, Verify(ev, exp), "build manifest present: the server measured one")
	}
	// the no-OS image, whose manifest names the GPU's firmware too
	ev, nonce := load(t, "nitrotpm-bm")
	ev.Build = nil
	r := Verify(ev, Expect{Nonce: nonce, AnyNonce: true, Platforms: []string{"nitrotpm"}})
	mustFail(t, r, "build manifest present: the server measured one")
	mustFail(t, r, "measured GPU firmware")
}

// A server that has none says so, and then the model has to be given.
func TestNoManifestMeasured(t *testing.T) {
	signer, roots := testSigner(t)
	f := &fakeSNP{signer: signer, certs: true}
	files := snpFiles(t, "weights")
	files[2] = attest.File{Name: "manifest", Path: t.TempDir() + "/none", Optional: true}
	nonce := []byte(strings.Repeat("n", 32))
	ev := must(must(attest.OpenSNP(f.quote, nil, attest.Options{Files: files, Arch: "amd64"})).Evidence(nonce, nil))
	exp := Expect{Nonce: nonce, roots: roots, SNPMeasurements: []string{snpMeasurement}, Now: awsRecorded}
	onlyFail(t, Verify(ev, exp), "the server has no build manifest: measured model")
	exp.ModelSHA256 = hexSHA("weights")
	wantNone(t, Verify(ev, exp))
}

func TestNamesNobodySigned(t *testing.T) {
	signer, roots := testSigner(t)
	f := &fakeSNP{signer: signer, certs: true}
	nonce := []byte(strings.Repeat("n", 32))
	exp := Expect{Nonce: nonce, roots: roots, SNPMeasurements: []string{snpMeasurement}, Now: awsRecorded}
	man := []byte(strings.Replace(snpManifest(), "qwen3", "qwen35", 1)) // Qwen4 among others
	sum := func(s string) []byte { h := sha256.Sum256([]byte(s)); return h[:] }
	evidence := func(more ...attest.File) *attest.Evidence {
		files := snpFiles(t, "weights")[:4]
		h := sha256.Sum256(man)
		files[2] = attest.File{Name: "manifest", Digest: h[:]}
		d := must(attest.OpenSNP(f.quote, nil, attest.Options{Files: append(files, more...), Arch: "amd64", Mode: "exact"}))
		return must(d.Evidence(nonce, man))
	}
	table := attest.File{Name: "ple", Digest: sum("a table nobody knows")}
	tls := attest.File{Name: "tls", Digest: sum("key")}
	now := evidence(table, tls)
	onlyFail(t, Verify(now, exp), "names no PLE table")
	old := older(t, f, now, nonce)
	onlyFail(t, Verify(old, exp), "names no PLE table")
	for _, as := range []string{"draft", "kev"} {
		mustFail(t, Verify(renamed(now, "ple", as), exp), "the server measured the names")
		mustFail(t, Verify(renamed(old, "ple", as), exp), "nothing signed says so")
		e := exp
		e.TLSKey = hexSHA("key") // which says nothing of what comes before it
		mustFail(t, Verify(renamed(old, "ple", as), e), "nothing signed says so")
	}
	old = older(t, f, evidence(table), nonce)
	for _, as := range []string{"tls", "machine"} {
		mustFail(t, Verify(renamed(old, "ple", as), exp), "nothing signed says so")
	}
	now = evidence(tls)
	for change, to := range map[string]func(*attest.Evidence){
		"arch":   func(e *attest.Evidence) { e.Arch = "arm64" },
		"mode":   func(e *attest.Evidence) { e.Mode = "fast" },
		"absent": func(e *attest.Evidence) { e.Events[4].Absent = true },
	} {
		e := renamed(now, "", "")
		to(e)
		if Verify(e, exp).OK() {
			t.Errorf("another %s passed", change)
		}
	}

	// a model of another architecture has no such table
	exp.Manifest, man = nil, []byte(snpManifest())
	wantNone(t, Verify(older(t, f, evidence(attest.File{Name: "draft", Digest: sum("draft")}, tls), nonce), exp))
	man = []byte(strings.Replace(snpManifest(), "qwen3", "qwen35", 1))

	// what such a server measured still passes, when its digests bear the names out
	old = older(t, f, now, nonce)
	mustFail(t, Verify(old, exp), "--tls-key")
	e := exp
	e.TLSKey = hexSHA("key")
	wantNone(t, Verify(old, e))
	old = older(t, f, evidence(), nonce)
	wantNone(t, Verify(old, exp))
	old = older(t, f, evidence(attest.File{Name: "draft", Digest: sum("draft")}), nonce)
	mustFail(t, Verify(old, exp), "--draft-sha256")
	e.TLSKey, e.FileSHA256 = "", map[string]string{"draft": hexSHA("draft")}
	wantNone(t, Verify(old, e))
	// and with names measured, one that isn't compared is only a warning
	r := Verify(evidence(attest.File{Name: "draft", Digest: sum("draft")}, tls), exp)
	wantNone(t, r)
	hasCheck(t, r, "warn", "measured draft model")
}

// The value before the first measurement: from a server that measured it, after another
// start on the same TPM, and from one that didn't.
func TestStartsFrom(t *testing.T) {
	m := &nitrotest.TPM{Signer: nitroSigner(t), Now: nitroNow}
	nonce := []byte(strings.Repeat("n", 32))
	man := []byte(snpManifest())
	files := snpFiles(t, "weights")
	h := sha256.Sum256(man)
	files[2] = attest.File{Name: "manifest", Digest: h[:]}
	openNitro(t, m, files)
	ev := nitroEvidence(t, openNitro(t, m, files), nonce, man)
	exp := Expect{Nonce: nonce, nitroRoots: m.Signer.Roots(), Now: nitroNow, Platforms: []string{"nitrotpm"}}
	if strings.Trim(ev.PCRBase, "0") == "" {
		t.Fatal("the second start found zero")
	}
	r := Verify(ev, exp)
	wantNone(t, r)
	hasCheck(t, r, "ok", "the value that the server found in PCR 15")
	// the first measurements counted into the value before, and the rest called by other names
	e := renamed(ev, "", "")
	e.PCRBase = hex.EncodeToString(must(attest.NitroReplay(must(hex.DecodeString(ev.PCRBase)), ev.Events[:1])))
	e.Events = e.Events[1:]
	for i, n := range []string{"engine", "server", "manifest", "model"} {
		e.Events[i].Name = n
	}
	r = Verify(e, exp)
	mustFail(t, r, "the server measured the names")
	exp.PCRBases = []string{strings.Repeat("11", 48)}
	onlyFail(t, Verify(ev, exp), "is an accepted one")

	// recorded from a server that didn't measure it
	for _, name := range []string{"azure-snp-tls", "nitrotpm-restart"} {
		ev, nonce := load(t, name)
		exp := Expect{Nonce: nonce, AnyNonce: true, Platforms: []string{ev.Platform.Type}, Now: recorded, EngineSHA256: ev.Events[0].SHA256,
			TLSKey: ev.Events[4].SHA256}
		if name == "nitrotpm-restart" {
			exp.Now = time.Time{} // the document's own
		}
		onlyFail(t, Verify(ev, exp), "measurements start from a known value")
		exp.PCRBases = []string{ev.PCRBase}
		wantNone(t, Verify(ev, exp))
	}
}

// A no-OS image has the names in its program: its TLS key passes for one when the
// connection had it, or the expected image is known to have HTTPS.
func TestImageKeyNobodyCompared(t *testing.T) {
	r := &Result{}
	ev := &attest.Evidence{Kind: attest.KindBareMetal}
	for _, n := range []string{"config", "manifest", "model", "tls"} {
		ev.Events = append(ev.Events, attest.Event{Name: n, SHA256: hexSHA(n)})
	}
	yes, no := true, false
	for _, c := range []struct {
		exp  Expect
		fail string
	}{
		{Expect{}, "--efi or --expect"},
		{Expect{ImageHTTPS: &no}, "if the expected image has HTTPS"},
		{Expect{ImageHTTPS: &yes}, ""},
		{Expect{TLSKey: hexSHA("tls")}, ""},
	} {
		*r = Result{}
		checkRoles(r, ev, measuredManifest{}, c.exp)
		if c.fail == "" {
			wantNone(t, r)
		} else {
			onlyFail(t, r, c.fail)
		}
	}
	ev.Events = ev.Events[:3]
	*r = Result{}
	checkRoles(r, ev, measuredManifest{}, Expect{ImageHTTPS: &yes})
	onlyFail(t, r, "if the expected image has HTTPS")
}
