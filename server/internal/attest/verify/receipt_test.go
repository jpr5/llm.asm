package verify

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

func hexSHA(b string) string { h := sha256.Sum256([]byte(b)); return hex.EncodeToString(h[:]) }

// unsigned is a receipt as the server writes it before signing.
func unsigned(model, request string) string {
	return `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + hexSHA(model) + `"},` +
		`"engine":{"name":"tie","version":"1.2.3","commit":"abc"},"input":{"sha256":"` + hexSHA(request) + `"},` +
		`"output":{"sha256":"` + hexSHA("out") + `","tokens":2,"finish_reason":"stop"},"created":1797987043}`
}

func onlyFail(t *testing.T, r *Result, substr string) {
	t.Helper()
	mustFail(t, r, substr)
	if f := failedChecks(r); len(f) != 1 {
		t.Fatalf("want exactly one failed check, got %q", f)
	}
}

// A receipt signed by a server start, against evidence of that start.
func TestSNPReceipt(t *testing.T) {
	signer, roots := testSigner(t)
	build := `{"engine":{"version":"1.2.3","revision":"abc"},"model":{"sha256":"` + hexSHA("weights") + `"}}`
	start := func() (*attest.Device, *attest.Evidence) {
		files := snpFiles(t, "weights")
		bs := sha256.Sum256([]byte(build))
		files[2].Digest = bs[:]
		d, err := attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files, Arch: "amd64", Mode: "exact"})
		if err != nil {
			t.Fatal(err)
		}
		ev, err := d.Evidence([]byte("whoever asked, whenever, 32 byte"), []byte(build))
		if err != nil {
			t.Fatal(err)
		}
		return d, ev
	}
	d, ev := start()
	exp := Expect{roots: roots, Manifest: []byte(build), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	const request = `{"messages":[]}`
	plain := unsigned("weights", request)
	signed := string(d.SignReceipt([]byte(plain)))
	check := func(raw string) *Result { return VerifyReceipt([]byte(raw), []byte(request), ev, exp) }

	if !strings.HasPrefix(signed, strings.TrimSuffix(plain, "}")+`,"signature":{"alg":"ed25519","key":"`) {
		t.Fatalf("the signature is not added after the unsigned receipt's bytes: %s", signed)
	}
	if r := check(signed); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}

	t.Run("kept another way", func(t *testing.T) {
		var spaced bytes.Buffer
		json.Indent(&spaced, []byte(signed), "", "  ")
		for _, raw := range []string{spaced.String(), `{"id":"x","receipt":` + signed + `,"usage":{}}`} {
			if r := check(raw); !r.OK() {
				t.Errorf("%s: %q", raw, failedChecks(r))
			}
		}
	})
	t.Run("changed", func(t *testing.T) {
		for _, c := range [][2]string{
			{hexSHA("out"), hexSHA("our")},
			{`"tokens":2`, `"tokens":3`},
			{`"created":1797987043`, `"created":1797987044`},
			{`"spec":"replay-receipt/0",`, `"spec":"replay-receipt/0","note":"mine",`},
			{`"value":"`, `"value":"AAAA`},
		} {
			raw := strings.Replace(signed, c[0], c[1], 1)
			if raw == signed {
				t.Fatalf("%q not in the receipt", c[0])
			}
			onlyFail(t, check(raw), "the signature is its key's")
		}
		twice := [2]string{`,"created":1797987043`, `,"model":{"sha256":"` + hexSHA("weightz") + `"},"created":1797987043`} // a second model
		onlyFail(t, check(strings.Replace(signed, twice[0], twice[1], 1)), `"model" is there twice`)
		// something after the signature is not covered by it
		onlyFail(t, check(strings.TrimSuffix(signed, "}")+`,"note":"mine"}`), "not the receipt's last member")
	})
	t.Run("another start", func(t *testing.T) { // the same engine and model, another key
		d2, ev2 := start()
		onlyFail(t, VerifyReceipt([]byte(signed), nil, ev2, exp), "another start")
		onlyFail(t, check(string(d2.SignReceipt([]byte(plain)))), "another start")
	})
	t.Run("another model", func(t *testing.T) {
		onlyFail(t, check(string(d.SignReceipt([]byte(unsigned("weightz", request))))), "is the measured model")
	})
	t.Run("a PLE table nobody measured", func(t *testing.T) {
		p := strings.Replace(plain, `"},"engine"`, `","ple_sha256":"`+hexSHA("ple")+`"},"engine"`, 1)
		onlyFail(t, check(string(d.SignReceipt([]byte(p)))), "PLE table")
	})
	t.Run("the files beside the model", func(t *testing.T) {
		at := func(build string, beside ...string) (*attest.Device, *attest.Evidence) { // name, content, ...
			t.Helper()
			files := snpFiles(t, "weights")
			bs := sha256.Sum256([]byte(build))
			files[2].Digest = bs[:]
			all := append([]attest.File(nil), files[:4]...)
			for i := 0; i < len(beside); i += 2 {
				h := sha256.Sum256([]byte(beside[i+1]))
				all = append(all, attest.File{Name: beside[i], Digest: h[:]})
			}
			d, err := attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: append(all, files[4:]...), Arch: "amd64", Mode: "exact"})
			if err != nil {
				t.Fatal(err)
			}
			ev, err := d.Evidence([]byte("whoever asked, whenever, 32 byte"), []byte(build))
			if err != nil {
				t.Fatal(err)
			}
			return d, ev
		}
		named := strings.Replace(build, `"}}`, `","ple":{"sha256":"`+hexSHA("table")+`"}}}`, 1)
		withTable := func(table string) []byte {
			return []byte(strings.Replace(plain, `"},"engine"`, `","ple_sha256":"`+hexSHA(table)+`"},"engine"`, 1))
		}
		run := func(build, measured, inReceipt string, pin map[string]string, more ...string) *Result {
			d, ev := at(build, append([]string{"ple", measured}, more...)...)
			e := exp
			e.Manifest, e.FileSHA256 = []byte(build), pin
			return VerifyReceipt(d.SignReceipt(withTable(inReceipt)), []byte(request), ev, e)
		}
		wantNone(t, run(named, "table", "table", nil))
		onlyFail(t, run(named, "other table", "other table", nil), "is the manifest's")
		onlyFail(t, run(named, "table", "other table", nil), "is the measured one")
		onlyFail(t, run(build, "table", "table", nil), "names no PLE table")
		wantNone(t, run(build, "table", "table", map[string]string{"ple": strings.ToUpper(hexSHA("table"))}))
		// the guessing layer: used, or measured and left out by the engine; and a receipt of a server that didn't say it yet
		layered := strings.Replace(build, `"}}`, `","mtp":{"sha256":"`+hexSHA("layer")+`"}}}`, 1)
		withLayer := func(said string) *Result {
			d, ev := at(layered, "mtp", "layer")
			e := exp
			e.Manifest = []byte(layered)
			return VerifyReceipt(d.SignReceipt([]byte(strings.Replace(plain, `"},"engine"`, `"`+said+`},"engine"`, 1))), []byte(request), ev, e)
		}
		sum := `,"mtp_sha256":"` + hexSHA("layer") + `"`
		wantNone(t, withLayer(sum))
		wantNone(t, withLayer(sum+`,"mtp":"used"`))
		left := withLayer(`,"mtp":"not used: guessing is off"`)
		wantNone(t, left)
		hasCheck(t, left, "info", "made no part of this answer")
		onlyFail(t, withLayer(sum+`,"mtp":"not used: guessing is off"`), "names no guessing layer")
		onlyFail(t, withLayer(""), "is the measured one")
		onlyFail(t, withLayer(`,"mtp":"used"`), "is the measured one")
		onlyFail(t, withLayer(`,"mtp":"used","mtp_sha256":"`+hexSHA("other layer")+`"`), "is the measured one")
		onlyFail(t, run(build, "table", "table", map[string]string{"ple": hexSHA("other table")}), "is the expected one")
		r := run(named, "table", "table", nil, "draft", "a draft", "kev", "a head")
		wantNone(t, r)
		hasCheck(t, r, "warn", "NOT compared with anything (--draft-sha256)")
		hasCheck(t, r, "warn", "NOT compared with anything (--kev-sha256)")
		wantNone(t, run(named, "table", "table", map[string]string{"draft": hexSHA("a draft")}, "draft", "a draft"))
		onlyFail(t, run(named, "table", "table", map[string]string{"draft": hexSHA("a draft")}, "draft", "another draft"), "measured draft model")
		e := exp // a manifest that names a table, and a server that has none
		e.Manifest, e.AnyNonce = []byte(named), true
		mustFail(t, Verify(ev, e), "(there is none) is the manifest's")
		// a guessing layer that the image downloads: the manifest's, or none, and no other one
		layer := strings.Replace(build, `"}}`, `","mtp":{"sha256":"`+hexSHA("layer")+`"}}}`, 1)
		with := func(beside ...string) *Result {
			_, ev := at(layer, beside...)
			e := exp
			e.Manifest, e.AnyNonce = []byte(layer), true
			return Verify(ev, e)
		}
		wantNone(t, with("mtp", "layer"))
		mustFail(t, with("mtp", "another layer"), "measured guessing layer")
		none := with()
		wantNone(t, none)
		hasCheck(t, none, "info", "the server started without it")
	})
	t.Run("another engine version", func(t *testing.T) {
		onlyFail(t, check(string(d.SignReceipt([]byte(strings.Replace(plain, "1.2.3", "1.2.4", 1))))), "the measured manifest's")
	})
	t.Run("another engine version, in a manifest nobody measured", func(t *testing.T) {
		other := []byte(strings.Replace(plain, "1.2.3", "1.2.4", 1))
		ev2 := *ev
		ev2.Build = []byte(strings.Replace(build, "1.2.3", "1.2.4", 1)) // served beside the evidence; the client gives the right one
		onlyFail(t, VerifyReceipt(d.SignReceipt(other), nil, &ev2, exp), "the measured manifest's")
		if r := VerifyReceipt([]byte(signed), nil, &ev2, exp); !r.OK() {
			t.Errorf("failed: %q", failedChecks(r))
		}
		ev2.Build = nil // nothing served: the given one is still compared
		onlyFail(t, VerifyReceipt(d.SignReceipt(other), nil, &ev2, exp), "the measured manifest's")
	})
	t.Run("another request", func(t *testing.T) {
		onlyFail(t, VerifyReceipt([]byte(signed), []byte(request+" "), ev, exp), "made for the given request")
	})
	t.Run("unsigned", func(t *testing.T) {
		onlyFail(t, check(plain), "the receipt is not signed")
		if _, _, err := attest.SplitReceipt([]byte(plain)); !errors.Is(err, attest.ErrUnsigned) {
			t.Fatal(err)
		}
		onlyFail(t, check(`{"id":"x"}`), "no receipt in it")
	})
	t.Run("evidence made up", func(t *testing.T) { // the key's digest written into evidence of another start
		_, ev2 := start()
		ev2.Events = append([]attest.Event(nil), ev2.Events...)
		ev2.Events[len(ev2.Events)-2] = ev.Events[len(ev.Events)-2] // before the start event
		onlyFail(t, VerifyReceipt([]byte(signed), nil, ev2, exp), "REPORT_DATA covers the measurements")
		e := exp
		e.roots = nil // AMD's own
		onlyFail(t, VerifyReceipt([]byte(signed), nil, ev, e), "chained to AMD's root")
	})
	t.Run("a certificate that has expired since", func(t *testing.T) {
		e := exp
		e.Now = time.Date(2100, 1, 1, 0, 0, 0, 0, time.UTC)
		onlyFail(t, VerifyReceipt([]byte(signed), nil, ev, e), "chained to AMD's root")
	})
	t.Run("a live check still needs its nonce", func(t *testing.T) {
		mustFail(t, Verify(ev, exp), "nonce is ours")
	})
}

// Evidence recorded on real hardware before receipts were signed: it checks
// out with its own nonce, and names no receipt key.
func TestReceiptOldEvidence(t *testing.T) {
	signer, _ := testSigner(t)
	d, err := attest.OpenSNP((&fakeSNP{signer: signer}).quote, nil, attest.Options{Files: snpFiles(t, "w")})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"azure-snp", "aws-snp", "gcp-snp"} {
		ev, _ := load(t, name)
		raw := d.SignReceipt([]byte(`{"spec":"replay-receipt/0","model":{"sha256":"` + ev.Events[3].SHA256 + `"}}`))
		r := VerifyReceipt(raw, nil, ev, Expect{Now: recorded, PCRBases: recordedBases})
		mustFail(t, r, "names no receipt key")
		for _, f := range failedChecks(r) {
			if !strings.HasPrefix(f, "receipt: ") {
				t.Errorf("%s: %s", name, f)
			}
		}
	}
}
