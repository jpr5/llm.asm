package verify

// The tdx path, offline. NOTHING HERE RAN ON A TDX MACHINE OF OURS. Two kinds
// of quotes:
//
//   - a test-only signer in place of Intel: quotes are made for whatever
//     REPORT_DATA the server asks for, under a root, CA and platform
//     certificate made in the test, so the server side (attest.OpenTDX) and
//     the verifier meet end to end;
//   - genuine quotes and collateral that Google publishes with go-tdx-guest
//     (testing/testdata), under Intel's real root. They were made for other
//     report data, so they verify except for the nonce and the measurements.

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"net/url"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-tdx-guest/abi"
	"github.com/google/go-tdx-guest/pcs"
	pb "github.com/google/go-tdx-guest/proto/tdx"
	tdxtest "github.com/google/go-tdx-guest/testing"
	"github.com/google/go-tdx-guest/testing/testdata"
	tdxverify "github.com/google/go-tdx-guest/verify"
	"llm-asm/server/internal/attest"
)

var (
	tdxDay  = time.Date(2026, 12, 22, 12, 0, 0, 0, time.UTC)
	tdxMRTD = strings.Repeat("ab", 48)
	tdxRTMR = strings.Repeat("cd", 48)
)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// fakeTDX makes quotes as a TDX host's quoting enclave would, from the genuine
// sample quote with every signature replaced.
type fakeTDX struct {
	root, ca, tcb   *x509.Certificate // the last signs collateral
	rootKey, caKey  *ecdsa.PrivateKey
	pckKey, tcbKey  *ecdsa.PrivateKey
	chain           []byte                                         // platform certificate, CA, root (PEM)
	mutate          func(td *pb.TDQuoteBody, qe *pb.EnclaveReport) // before signing
	asked           [][64]byte
	ak              *ecdsa.PrivateKey // of the last quote
	signed, enclave func([]byte)      // change the quote's header and body, the quoting enclave's report: signedAgain
}

const rootCRL = "https://certificates.trustedservices.intel.com/IntelSGXRootCA.der"

func pemOf(cs ...*x509.Certificate) (out []byte) {
	for _, c := range cs {
		out = append(out, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c.Raw})...)
	}
	return
}

func rawSig(k *ecdsa.PrivateKey, msg []byte) []byte {
	h := sha256.Sum256(msg)
	r, s, err := ecdsa.Sign(rand.Reader, k, h[:])
	if err != nil {
		panic(err)
	}
	return append(r.FillBytes(make([]byte, 32)), s.FillBytes(make([]byte, 32))...)
}

func newFakeTDX() *fakeTDX {
	sample := must(abi.QuoteToProto(testdata.RawQuote)).(*pb.QuoteV4)
	genuine := must(tdxverify.ExtractChainFromQuote(sample))
	var sgx pkix.Extension // what the platform certificate says about the platform
	for _, e := range genuine.PCKCertificate.Extensions {
		if e.Id.Equal(pcs.OidSgxExtension) {
			sgx = pkix.Extension{Id: e.Id, Value: e.Value}
		}
	}
	key := func() *ecdsa.PrivateKey { return must(ecdsa.GenerateKey(elliptic.P256(), rand.Reader)) }
	cert := func(n int64, name string, ca bool, k *ecdsa.PrivateKey, parent *x509.Certificate, pk *ecdsa.PrivateKey, ext ...pkix.Extension) *x509.Certificate {
		t := &x509.Certificate{SerialNumber: big.NewInt(n), Subject: pkix.Name{CommonName: name, Organization: []string{"TEST ONLY"}},
			NotBefore: tdxDay.AddDate(-1, 0, 0), NotAfter: tdxDay.AddDate(5, 0, 0), IsCA: ca, BasicConstraintsValid: true,
			KeyUsage: x509.KeyUsageCertSign | x509.KeyUsageCRLSign, SubjectKeyId: []byte{byte(n)},
			CRLDistributionPoints: []string{rootCRL}, ExtraExtensions: ext}
		if !ca {
			t.KeyUsage = x509.KeyUsageDigitalSignature
		}
		if parent == nil {
			parent = t
		}
		return must(x509.ParseCertificate(must(x509.CreateCertificate(rand.Reader, t, parent, &k.PublicKey, pk))))
	}
	f := &fakeTDX{rootKey: key(), caKey: key(), pckKey: key(), tcbKey: key()}
	f.root = cert(1, "Intel SGX Root CA", true, f.rootKey, nil, f.rootKey)
	f.ca = cert(2, "Intel SGX PCK Platform CA", true, f.caKey, f.root, f.rootKey)
	f.tcb = cert(4, "Intel SGX TCB Signing", false, f.tcbKey, f.root, f.rootKey)
	f.chain = pemOf(cert(3, "Intel SGX PCK Certificate", false, f.pckKey, f.ca, f.caKey, sgx), f.ca, f.root)
	return f
}

func (f *fakeTDX) quote(rd [64]byte) ([]byte, error) {
	f.asked = append(f.asked, rd)
	q := must(abi.QuoteToProto(testdata.RawQuote)).(*pb.QuoteV4)
	td, sd := q.TdQuoteBody, q.SignedData
	cd := sd.CertificationData.QeReportCertificationData
	td.ReportData = rd[:]
	td.MrTd = must(hex.DecodeString(tdxMRTD))
	td.Rtmrs[2] = must(hex.DecodeString(tdxRTMR))
	if f.mutate != nil {
		f.mutate(td, cd.QeReport)
	}
	ak := must(ecdsa.GenerateKey(elliptic.P256(), rand.Reader))
	f.ak = ak
	sd.EcdsaAttestationKey = append(ak.X.FillBytes(make([]byte, 32)), ak.Y.FillBytes(make([]byte, 32))...)
	bound := sha256.Sum256(append(slices.Clone(sd.EcdsaAttestationKey), cd.QeAuthData.Data...))
	cd.QeReport.ReportData = append(bound[:], make([]byte, 32)...)
	cd.QeReportSignature = rawSig(f.pckKey, must(abi.EnclaveReportToAbiBytes(cd.QeReport)))
	sd.Signature = rawSig(ak, append(must(abi.HeaderToAbiBytes(q.Header)), must(abi.TdQuoteBodyToAbiBytes(td))...))
	grown := uint32(len(f.chain) - len(cd.PckCertificateChainData.PckCertChain))
	cd.PckCertificateChainData.PckCertChain = f.chain
	cd.PckCertificateChainData.Size += grown
	sd.CertificationData.Size += grown
	q.SignedDataSize += grown
	b, err := abi.QuoteToAbiBytes(q)
	return f.signedAgain(b), err
}

func (f *fakeTDX) open(t *testing.T, model string) *attest.Device {
	t.Helper()
	d, err := attest.OpenTDX(f.quote, attest.Options{Files: snpFiles(t, model), Arch: "amd64", Mode: "exact"})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func (f *fakeTDX) expect() Expect {
	e := Expect{Nonce: []byte(strings.Repeat("n", 32)), Manifest: []byte(snpManifest()), Now: tdxDay,
		TLSKey: hex.EncodeToString(attest.TLSKeyDigest(&x509.Certificate{RawSubjectPublicKeyInfo: []byte("key")}))}
	e.TDXMeasurements, e.RTMRs = []string{tdxMRTD}, map[int]string{2: tdxRTMR}
	e.tdxRoots = x509.NewCertPool()
	e.tdxRoots.AddCert(f.root)
	return e
}

func hasCheck(t *testing.T, r *Result, status, substr string) {
	t.Helper()
	for _, c := range r.Checks {
		if c.Status == status && strings.Contains(c.What, substr) {
			return
		}
	}
	t.Fatalf("no %q line with %q in %q", status, substr, r.Checks)
}

func TestTDXSim(t *testing.T) {
	f := newFakeTDX()
	exp := f.expect()
	evidence := func(f *fakeTDX, model string) *attest.Evidence {
		t.Helper()
		ev, err := f.open(t, model).Evidence(exp.Nonce, nil)
		if err != nil {
			t.Fatal(err)
		}
		// through JSON, as on the wire
		var out attest.Evidence
		if err := json.Unmarshal(must(json.Marshal(ev)), &out); err != nil {
			t.Fatal(err)
		}
		return &out
	}
	ev := evidence(f, "weights")
	r := Verify(ev, exp)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	hasCheck(t, r, "warn", "TCB status NOT checked")
	if ev.Platform.Type != "tdx" || ev.Quote != nil || ev.AK != nil || len(ev.Platform.Report) != 0 {
		t.Fatalf("evidence: %+v", ev.Platform)
	}
	if got, want := f.asked[len(f.asked)-1], attest.SNPReportData(exp.Nonce, r.PCRValue); got != want {
		t.Fatalf("report data %x, want %x", got, want)
	}

	t.Run("nothing pinned", func(t *testing.T) {
		e := exp
		e.TDXMeasurements, e.RTMRs = nil, nil
		r := Verify(ev, e)
		if !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
		hasCheck(t, r, "warn", "MRTD) "+tdxMRTD+" not pinned")
		hasCheck(t, r, "info", "RTMR2 "+tdxRTMR+" not pinned")
	})
	t.Run("RTMRs pinned without MRTD", func(t *testing.T) {
		e := exp
		e.TDXMeasurements = nil // the RTMR's value is right
		onlyFail(t, Verify(ev, e), "RTMRs pinned without the launch measurement (MRTD)")
		onlyFail(t, Verify(ev, e), "--tdx-measurement "+tdxMRTD)
	})
	// each is wrong in one way only and must fail on exactly that
	with := func(change func(*Expect)) Expect {
		e := exp
		change(&e)
		return e
	}
	for _, c := range []struct {
		what string
		exp  Expect
		want string
	}{
		{"wrong root: Intel's own", with(func(e *Expect) { e.tdxRoots = nil }), "chained to Intel's root"},
		{"another TEST root", with(func(e *Expect) { e.tdxRoots = newFakeTDX().expect().tdxRoots }), "chained to Intel's root"},
		{"certificate expired", with(func(e *Expect) { e.Now = tdxDay.AddDate(10, 0, 0) }), "chained to Intel's root"},
		{"launch measurement", with(func(e *Expect) { e.TDXMeasurements = []string{tdxRTMR} }), "launch measurement"},
		{"RTMR", with(func(e *Expect) { e.RTMRs = map[int]string{2: tdxMRTD} }), "RTMR2"},
		{"no such RTMR", with(func(e *Expect) { e.RTMRs = map[int]string{4: tdxMRTD} }), "RTMR4"},
		{"terminator key", with(func(e *Expect) { e.TLSKey = strings.Repeat("ee", 32) }), "measured TLS key"},
		{"SNP value pinned", with(func(e *Expect) { e.SNPMeasurements = []string{snpMeasurement} }), "tdx evidence has none"},
		{"PCR pinned", with(func(e *Expect) { e.PCRs = map[int]string{0: strings.Repeat("00", 32)} }), "tdx evidence has none"},
	} {
		t.Run(c.what, func(t *testing.T) { onlyFail(t, Verify(ev, c.exp), c.want) })
	}
	t.Run("wrong nonce", func(t *testing.T) {
		e := exp
		e.Nonce = []byte(strings.Repeat("m", 32))
		r := Verify(ev, e)
		mustFail(t, r, "nonce is ours")
		mustFail(t, r, "REPORT_DATA starts with SHA-256(nonce)")
		// the nonce written in as well
		e2 := *ev
		e2.Nonce = hex.EncodeToString(e.Nonce)
		onlyFail(t, Verify(&e2, e), "REPORT_DATA starts with SHA-256(nonce)")
	})
	t.Run("swapped measurement", func(t *testing.T) {
		for i := range ev.Events {
			e2 := *ev
			e2.Events = slices.Clone(ev.Events)
			e2.Events[i].SHA256 = strings.Repeat("00", 32)
			mustFail(t, Verify(&e2, exp), "REPORT_DATA covers the measurements")
		}
		e2 := *ev // two digests changed places
		e2.Events = slices.Clone(ev.Events)
		e2.Events[0].SHA256, e2.Events[1].SHA256 = e2.Events[1].SHA256, e2.Events[0].SHA256
		onlyFail(t, Verify(&e2, exp), "REPORT_DATA covers the measurements")
	})
	t.Run("another model", func(t *testing.T) {
		onlyFail(t, Verify(evidence(f, "weightz"), exp), "is the manifest's model")
	})
	t.Run("non-zero base", func(t *testing.T) {
		e2 := *ev
		e2.PCRBase = strings.Repeat("11", 32)
		onlyFail(t, Verify(&e2, exp), "start from zero")
	})
	t.Run("tampered quote", func(t *testing.T) {
		// header, module, MRTD, an RTMR, report data, signature, attestation key, enclave report
		for _, at := range []int{20, 48 + 20, 48 + 136, 48 + 330, 48 + 530, 636 + 5, 636 + 70, 636 + 128 + 6 + 100} {
			e2 := *ev
			p := *ev.Platform
			p.TDQuote = slices.Clone(p.TDQuote)
			p.TDQuote[at] ^= 1
			e2.Platform = &p
			mustFail(t, Verify(&e2, exp), "signed by the platform's quoting enclave")
		}
		for _, q := range [][]byte{nil, ev.Platform.TDQuote[:700], testdata.RawReport} {
			e2 := *ev
			e2.Platform = &attest.Platform{Type: "tdx", TDQuote: q}
			onlyFail(t, Verify(&e2, exp), "TD quote parses")
		}
	})
	// signed correctly, by a platform that should not be believed
	for _, c := range []struct {
		what   string
		mutate func(*pb.TDQuoteBody, *pb.EnclaveReport)
		want   string
	}{
		{"debug TD", func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.TdAttributes[0] |= 1 }, "TD attributes: debugging off"},
		{"migratable TD", func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.TdAttributes[3] |= 1 << 5 }, "TD attributes: no migration"},
		{"debug TDX module", func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.SeamAttributes[0] |= 1 }, "TDX module is Intel's"},
		{"another's TDX module", func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.MrSignerSeam[0] = 1 }, "TDX module is Intel's"},
		{"debug quoting enclave", func(_ *pb.TDQuoteBody, qe *pb.EnclaveReport) { qe.Attributes[0] |= 2 }, "quoting enclave is Intel's"},
		{"another's quoting enclave", func(_ *pb.TDQuoteBody, qe *pb.EnclaveReport) { qe.MrSigner[0] ^= 1 }, "quoting enclave is Intel's"},
		{"another enclave of Intel's", func(_ *pb.TDQuoteBody, qe *pb.EnclaveReport) { qe.IsvProdId = 1 }, "quoting enclave is Intel's"},
	} {
		t.Run(c.what, func(t *testing.T) {
			g := *f
			g.mutate = c.mutate
			onlyFail(t, Verify(evidence(&g, "weights"), exp), c.want)
		})
	}
	t.Run("TDX values pinned, SNP evidence", func(t *testing.T) {
		e2 := *ev
		e2.Platform = &attest.Platform{Type: "sev-snp"}
		mustFail(t, Verify(&e2, exp), "not from a TDX guest")
	})
}

// A receipt signed by a server start on TDX, against evidence of that start.
func TestTDXReceipt(t *testing.T) {
	f := newFakeTDX()
	exp := f.expect()
	exp.Nonce = nil
	d := f.open(t, "weights")
	ev := must(d.Evidence([]byte("whoever asked it"), nil))
	other := must(f.open(t, "weights").Evidence([]byte("whoever asked it"), nil))
	const request = `{"messages":[]}`
	signed := d.SignReceipt([]byte(unsigned("weights", request)))
	if r := VerifyReceipt(signed, []byte(request), ev, exp); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	onlyFail(t, VerifyReceipt(signed, []byte(request), other, exp), "another start")
	onlyFail(t, VerifyReceipt([]byte(strings.Replace(string(signed), `"tokens":2`, `"tokens":3`, 1)), []byte(request), ev, exp), "the receipt was changed")
}

// Genuine quotes, one of them made on Google Cloud, pass every check but those
// of the nonce and the measurements, against Intel's root as go-tdx-guest
// embeds it; that root is the one Intel publishes.
func TestTDXPublishedQuotes(t *testing.T) {
	d := newFakeTDX().open(t, "weights")
	for _, c := range []struct {
		name  string
		quote []byte
		now   time.Time
	}{
		{"go-tdx-guest's sample, version 4", testdata.RawQuote, time.Date(2023, 7, 1, 1, 0, 0, 0, time.UTC)},
		{"Google Cloud, Container-Optimized OS 113", testdata.RawQuoteCCEL, tdxDay},
		{"go-tdx-guest's sample, version 5", testdata.RawQuoteV5, tdxDay},
	} {
		t.Run(c.name, func(t *testing.T) {
			ev := must(d.Evidence([]byte("0123456789abcdef"), []byte(snpManifest())))
			ev.Platform.TDQuote = c.quote
			r := Verify(ev, Expect{Nonce: []byte("0123456789abcdef"), Now: c.now})
			for _, line := range []string{"chained to Intel's root", "the quoting enclave is Intel's", "the TDX module is Intel's", "TD attributes: debugging off"} {
				hasCheck(t, r, "ok", line)
			}
			if got := failedChecks(r); len(got) != 2 || !strings.Contains(got[0], "SHA-256(nonce)") || !strings.Contains(got[1], "covers the measurements") {
				t.Errorf("failed: %q", got)
			}
			root := must(tdxverify.ExtractChainFromQuote(must(abi.QuoteToProto(c.quote)))).RootCertificate
			if h := sha256.Sum256(root.Raw); hex.EncodeToString(h[:]) != "44a0196b2b99f889b8e149e95b807a350e7424964399e885a7cbb8ccfab674d3" {
				t.Errorf("root %x", h)
			}
		})
	}
}

// The collateral: recorded as Intel's service answered (June 2023, published
// with go-tdx-guest), for the version 4 sample.
func TestTDXCollateral(t *testing.T) {
	d := newFakeTDX().open(t, "weights")
	nonce := []byte("0123456789abcdef")
	ev := must(d.Evidence(nonce, nil))
	ev.Platform.TDQuote = testdata.RawQuote
	then := time.Date(2023, 7, 1, 1, 0, 0, 0, time.UTC)
	c, err := fetchTDXCollateral(context.Background(), ev, tdxtest.TestGetter)
	if err != nil {
		t.Fatal(err)
	}
	c.Fetched = then
	verify := func(c *TDXCollateral) *Result {
		e := Expect{Nonce: nonce, Now: then}
		e.TDXCollateral = c
		return Verify(ev, e)
	}
	// kept in a file and read back
	var kept TDXCollateral
	if err := json.Unmarshal(must(json.Marshal(c)), &kept); err != nil {
		t.Fatal(err)
	}
	r := verify(&kept)
	hasCheck(t, r, "ok", "good until ")
	hasCheck(t, r, "ok", "signed by Intel, no certificate revoked")
	// Intel's answer has no level as low as this early machine's: not up to date
	hasCheck(t, r, "FAIL", "TCB status")
	for _, c := range r.Checks {
		if strings.Contains(c.What, "TCB status NOT checked") {
			t.Errorf("%s: %s", c.Status, c.What)
		}
	}

	change := func(part string, f func([]byte) []byte) *TDXCollateral {
		c2 := &TDXCollateral{Fetched: c.Fetched, Responses: map[string]PCSResponse{}}
		found := false
		for u, a := range c.Responses {
			if strings.Contains(u, part) {
				a.Body, found = f(slices.Clone(a.Body)), true
			}
			if a.Body != nil {
				c2.Responses[u] = a
			}
		}
		if !found {
			t.Fatalf("no answer from %s", part)
		}
		return c2
	}
	const collateral = "Intel's collateral"
	t.Run("changed", func(t *testing.T) { // an out-of-date level made up to date, or the reverse: Intel's signature is over it
		mustFail(t, verify(change("/tcb?", func(b []byte) []byte {
			return []byte(strings.Replace(string(b), "UpToDate", "OutOfDate", 1))
		})), collateral)
	})
	t.Run("a part missing", func(t *testing.T) {
		for _, u := range []string{"/tcb?", "/qe/identity", "pckcrl", "IntelSGXRootCA.der"} {
			mustFail(t, verify(change(u, func([]byte) []byte { return nil })), collateral)
		}
	})
	t.Run("Intel does not answer", func(t *testing.T) {
		if _, err := fetchTDXCollateral(context.Background(), ev, &TDXCollateral{}); err == nil {
			t.Fatal("no error")
		}
	})
	// the same answers for a test platform, signed again with its keys
	f := newFakeTDX()
	ev2 := must(f.open(t, "weights").Evidence(nonce, nil))
	e := f.expect()
	e.Nonce = nonce
	t.Run("up to date", func(t *testing.T) {
		e.TDXCollateral = f.collateral(t, c, "UpToDate")
		r := Verify(ev2, e)
		if !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
		hasCheck(t, r, "ok", "TCB status: platform, TDX module and quoting enclave up to date, by what Intel issued on "+tdxDay.AddDate(0, 0, -1).Local().Format(time.DateOnly))
	})
	t.Run("past its date", func(t *testing.T) { // Intel's date, whatever the file says of when it was fetched
		c2 := f.collateral(t, c, "UpToDate")
		e2 := e
		e2.TDXCollateral = c2
		for day, want := range map[int]string{28: "", 30: "ran out on " + tdxDay.AddDate(0, 0, 29).Local().Format(time.DateOnly)} {
			for _, fetched := range []int{0, 20, 60} {
				c2.Fetched, e2.Now = tdxDay.AddDate(0, 0, fetched), tdxDay.AddDate(0, 0, day)
				if r := Verify(ev2, e2); want == "" {
					if !r.OK() {
						t.Errorf("day %d: %q", day, failedChecks(r))
					}
				} else {
					onlyFail(t, r, want)
				}
			}
		}
		// answers beside those the check uses change nothing
		c2.Responses["https://api.trustedservices.intel.com/tdx/certification/v4/tcb?fmspc=000000000000"] = PCSResponse{Body: []byte(`{"tcbInfo":{"issueDate":"2099-01-01T00:00:00Z","nextUpdate":"2000-01-01T00:00:00Z"}}`)}
		e2.Now = tdxDay
		hasCheck(t, Verify(ev2, e2), "ok", "Intel's collateral, issued "+tdxDay.AddDate(0, 0, -1).Local().Format(time.DateOnly))
	})
	for _, status := range []string{"OutOfDate", "ConfigurationNeeded", "Revoked"} {
		t.Run(status, func(t *testing.T) {
			e.TDXCollateral = f.collateral(t, c, status)
			onlyFail(t, Verify(ev2, e), "TCB status")
		})
	}
	t.Run("platform certificate revoked", func(t *testing.T) {
		e.TDXCollateral = f.collateral(t, c, "UpToDate", 3)
		onlyFail(t, Verify(ev2, e), "revoked")
	})
	t.Run("another signer's collateral", func(t *testing.T) {
		e.TDXCollateral = newFakeTDX().collateral(t, c, "UpToDate")
		onlyFail(t, Verify(ev2, e), collateral)
	})
}

// collateral is c with every TCB level lowered to 0 and given the status,
// signed with the test keys; revoked: serial numbers the CA revoked.
func (f *fakeTDX) collateral(t *testing.T, c *TDXCollateral, status string, revoked ...int64) *TDXCollateral {
	t.Helper()
	from, until := tdxDay.AddDate(0, 0, -1), tdxDay.AddDate(0, 0, 29)
	crl := func(ca *x509.Certificate, k *ecdsa.PrivateKey, serials ...int64) []byte {
		l := &x509.RevocationList{Number: big.NewInt(1), ThisUpdate: from, NextUpdate: until}
		for _, n := range serials {
			l.RevokedCertificateEntries = append(l.RevokedCertificateEntries, x509.RevocationListEntry{SerialNumber: big.NewInt(n), RevocationTime: from})
		}
		return must(x509.CreateRevocationList(rand.Reader, l, ca, k))
	}
	out := &TDXCollateral{Fetched: tdxDay, Responses: map[string]PCSResponse{}}
	for u, a := range c.Responses {
		var body []byte
		chain := pemOf(f.tcb, f.root)
		switch {
		case strings.Contains(u, "pckcrl"):
			body, chain = crl(f.ca, f.caKey, revoked...), pemOf(f.ca, f.root)
		case u == rootCRL:
			body = crl(f.root, f.rootKey)
		default:
			var m map[string]any
			if err := json.Unmarshal(a.Body, &m); err != nil {
				t.Fatal(err)
			}
			delete(m, "signature")
			for name, v := range m {
				v := v.(map[string]any)
				v["issueDate"], v["nextUpdate"] = from.Format(time.RFC3339), until.Format(time.RFC3339)
				if name == "tcbInfo" {
					for _, l := range v["tcbLevels"].([]any) {
						l := l.(map[string]any)
						l["tcbStatus"] = status
						tcb := l["tcb"].(map[string]any)
						tcb["pcesvn"] = 0
						for _, k := range []string{"sgxtcbcomponents", "tdxtcbcomponents"} {
							for _, part := range tcb[k].([]any) {
								part.(map[string]any)["svn"] = 0
							}
						}
					}
				}
				inner := must(json.Marshal(v))
				body = []byte(`{"` + name + `":` + string(inner) + `,"signature":"` + hex.EncodeToString(rawSig(f.tcbKey, inner)) + `"}`)
			}
		}
		h := map[string][]string{}
		for k := range a.Header {
			h[k] = []string{url.QueryEscape(string(chain))}
		}
		out.Responses[u] = PCSResponse{Header: h, Body: body}
	}
	return out
}
