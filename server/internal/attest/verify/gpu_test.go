package verify

// testdata/nvidia-*: NVIDIA's own sample evidence, unchanged, from
// github.com/NVIDIA/attestation-sdk a67d0552 (common-test-data; Apache-2.0,
// testdata/NVIDIA-SAMPLES.md): an H100, a Blackwell GB100, and an NVLink
// switch, which is an NVIDIA device but not a GPU.
//
// testdata/google-g4-gpu.json: the report of an RTX PRO 6000 Blackwell (GB202)
// in confidential mode, on a Google Cloud g4-standard-48 Confidential VM
// (us-east5-a, driver 595.112.07), December 23, 2026, for a nonce of ours. The
// GPU was asked through NVIDIA's kernel driver, with no NVIDIA library.

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha512"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

func nvidiaSample(t *testing.T, name string) (*attest.GPUReport, []byte) {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(name, "google-") {
		var f struct {
			attest.GPUReport
			Nonce string
		}
		if err := json.Unmarshal(b, &f); err != nil {
			t.Fatal(err)
		}
		nonce, err := hex.DecodeString(f.Nonce)
		if err != nil {
			t.Fatal(err)
		}
		return &f.GPUReport, nonce
	}
	if strings.HasSuffix(name, ".cmw.json") {
		var f struct {
			Nonce []string
			GPU   struct{ Evidence, Certificate []string } `json:"gpu_0"`
		}
		if err := json.Unmarshal(b, &f); err != nil {
			t.Fatal(err)
		}
		dec := func(s []string) []byte {
			d, err := base64.RawURLEncoding.DecodeString(s[1])
			if err != nil {
				t.Fatal(err)
			}
			return d
		}
		return &attest.GPUReport{Report: dec(f.GPU.Evidence), Chain: string(dec(f.GPU.Certificate))}, dec(f.Nonce)
	}
	var f []struct {
		Evidence, Certificate []byte
		Nonce                 string
	}
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	nonce, err := hex.DecodeString(f[0].Nonce)
	if err != nil {
		t.Fatal(err)
	}
	return &attest.GPUReport{Report: f[0].Evidence, Chain: string(f[0].Certificate)}, nonce
}

func hasLine(r *Result, status, substr string) bool {
	for _, c := range r.Checks {
		if c.Status == status && strings.Contains(c.What, substr) {
			return true
		}
	}
	return false
}

func TestGPUReportSamples(t *testing.T) {
	for _, s := range []struct{ file, gpu string }{
		{"nvidia-hopper.json", "NVIDIA GH100, driver 590.12, VBIOS 96.00.A5.00.01"},
		{"nvidia-blackwell.cmw.json", "NVIDIA GB100, driver 575.32, VBIOS 97.00.88.00.0F"},
		{"google-g4-gpu.json", "NVIDIA GB20X, driver 595.112.07, VBIOS 98.02.C4.00.02"},
	} {
		rep, nonce := nvidiaSample(t, s.file)
		r, ms := VerifyGPU(rep, Expect{Nonce: nonce})
		if !r.OK() || len(ms) != 64 {
			t.Fatalf("%s: %d measurements, failed: %q", s.file, len(ms), failedChecks(r))
		}
		if !hasLine(r, "info", s.gpu) {
			t.Errorf("%s: no line %q in %v", s.file, s.gpu, r.Checks)
		}
		for _, w := range []string{"NOT compared with the values NVIDIA publishes", "not checked for revocation", "or that it computed any answer"} {
			if !hasLine(r, "warn", w) {
				t.Errorf("%s: no warning %q", s.file, w)
			}
		}
	}
}

func TestGPUReportRefused(t *testing.T) {
	rep, nonce := nvidiaSample(t, "nvidia-hopper.json")
	blackwell, _ := nvidiaSample(t, "nvidia-blackwell.cmw.json")
	flip := func(i int) *attest.GPUReport {
		c := *rep
		c.Report = bytes.Clone(rep.Report)
		if i < 0 {
			i += len(c.Report)
		}
		c.Report[i] ^= 1
		return &c
	}
	other := bytes.Clone(nonce)
	other[0] ^= 1

	r, _ := VerifyGPU(rep, Expect{Nonce: other})
	mustFailOnly(t, r, "made for this nonce")
	r, _ = VerifyGPU(flip(37+8+20), Expect{Nonce: nonce}) // in the first measurement
	mustFailOnly(t, r, "signed by that key")
	r, _ = VerifyGPU(flip(-1), Expect{Nonce: nonce}) // in the signature
	mustFailOnly(t, r, "signed by that key")

	// another GPU's certificates: neither its signature nor its firmware
	r, _ = VerifyGPU(&attest.GPUReport{Report: rep.Report, Chain: blackwell.Chain}, Expect{Nonce: nonce})
	if f := failedChecks(r); len(f) != 2 || !strings.Contains(f[0], "signed by that key") || !strings.Contains(f[1], "firmware") {
		t.Errorf("another GPU's chain: %q", f)
	}
	// the same root and the same kind of report, but not a GPU
	sw, swNonce := nvidiaSample(t, "nvidia-switch-ls10.json")
	r, _ = VerifyGPU(sw, Expect{Nonce: swNonce})
	mustFailOnly(t, r, "not a GPU")
	// a chain with a root of its own
	fake := newFakeGPU(t, "GH100 A01 GSP BROM")
	r, _ = VerifyGPU(fake.report(nonce), Expect{Nonce: nonce, Now: gpuTestNow})
	mustFailOnly(t, r, "certified by NVIDIA for a GPU")
	r, _ = VerifyGPU(&attest.GPUReport{Report: rep.Report}, Expect{Nonce: nonce})
	mustFailOnly(t, r, "no certificate chain")
	// the chip's own certificate is not one for reports
	_, after, _ := strings.Cut(rep.Chain, "-----END CERTIFICATE-----\n")
	r, _ = VerifyGPU(&attest.GPUReport{Report: rep.Report, Chain: after}, Expect{Nonce: nonce})
	mustFailOnly(t, r, "not one for signing reports")

	// cut anywhere: an error, not a panic, and never a pass
	g4, _ := nvidiaSample(t, "google-g4-gpu.json")
	for _, b := range [][]byte{rep.Report, g4.Report} {
		for n := range b {
			if _, err := parseGPUReport(b[:n]); err == nil {
				t.Fatalf("a report cut to %d bytes parses", n)
			}
		}
	}
	// a later version of the opaque data
	b := bytes.Clone(g4.Report)
	b[bytes.Index(b, []byte("NVDAOD"))+8] = 3
	if _, err := parseGPUReport(b); err == nil || !strings.Contains(err.Error(), "version 3") {
		t.Errorf("opaque data of version 3: %v", err)
	}
}

func FuzzParseGPUReport(f *testing.F) {
	b, err := os.ReadFile("testdata/nvidia-hopper.json")
	if err != nil {
		f.Fatal(err)
	}
	var s []struct{ Evidence []byte }
	json.Unmarshal(b, &s)
	f.Add(s[0].Evidence)
	if b, err = os.ReadFile("testdata/google-g4-gpu.json"); err != nil {
		f.Fatal(err)
	}
	var g attest.GPUReport
	json.Unmarshal(b, &g)
	f.Add(g.Report)
	f.Fuzz(func(t *testing.T, b []byte) {
		if g, err := parseGPUReport(b); err == nil {
			g.text(gpuDriverVersion)
			g.vbios()
		}
	})
}

// a time at which the recorded AWS certificates are valid
var gpuTestNow = time.Date(2026, 12, 23, 0, 0, 0, 0, time.UTC)

// fakeGPU signs reports with a chain of its own, laid out as NVIDIA's.
type fakeGPU struct {
	key      *ecdsa.PrivateKey
	chain    string
	roots    *x509.CertPool
	firmware []byte
}

func newFakeGPU(t *testing.T, chip string) *fakeGPU {
	t.Helper()
	g := &fakeGPU{roots: x509.NewCertPool(), firmware: bytes.Repeat([]byte{0x5a}, 48)}
	var parent *x509.Certificate
	var parentKey *ecdsa.PrivateKey
	for i, cn := range []string{"Test Device Identity CA", chip, "GH100 A01 GSP FMC LF"} {
		key, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		c := &x509.Certificate{SerialNumber: big.NewInt(int64(i + 1)), Subject: pkix.Name{CommonName: cn},
			NotBefore: gpuTestNow.AddDate(-1, 0, 0), NotAfter: gpuTestNow.AddDate(90, 0, 0),
			IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign}
		if i == 2 {
			c.IsCA, c.BasicConstraintsValid, c.KeyUsage = false, false, x509.KeyUsageDigitalSignature
			c.ExtraExtensions = []pkix.Extension{{Id: diceOID, Value: append(bytes.Clone(sha384Digest), g.firmware...)}}
		}
		if parent == nil {
			parent, parentKey = c, key
		}
		der, err := x509.CreateCertificate(rand.Reader, c, parent, &key.PublicKey, parentKey)
		if err != nil {
			t.Fatal(err)
		}
		cert, err := x509.ParseCertificate(der)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			g.roots.AddCert(cert)
		}
		g.chain = string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})) + g.chain
		parent, parentKey, g.key = cert, key, key
	}
	return g
}

func (g *fakeGPU) report(nonce []byte) *attest.GPUReport {
	b := append([]byte{spdmVersion, spdmGetMeasurements, 1, 0xff}, nonce...)
	b = append(b, 0) // slot
	rec := append([]byte{1, 1, 51, 0, 1, 48, 0}, make([]byte, 48)...)
	b = append(b, spdmVersion, spdmMeasurements, 0, 0, 1, byte(len(rec)), 0, 0)
	b = append(b, rec...)
	b = append(b, make([]byte, 32)...)
	op := append([]byte{gpuFWID, 0, 48, 0}, g.firmware...)
	b = binary.LittleEndian.AppendUint16(b, uint16(len(op)))
	b = append(b, op...)
	h := sha512.Sum384(b)
	r, s, err := ecdsa.Sign(rand.Reader, g.key, h[:])
	if err != nil {
		panic(err)
	}
	sig := make([]byte, spdmSignatureSize)
	r.FillBytes(sig[:48])
	s.FillBytes(sig[48:])
	return &attest.GPUReport{Report: append(b, sig...), Chain: g.chain}
}

// A GPU report inside a server's evidence: real SEV-SNP evidence, with a
// report from a made-up GPU over the nonce the server would have asked it with.
func TestGPUReportInEvidence(t *testing.T) {
	ev, nonce := load(t, "aws-snp")
	gpu := newFakeGPU(t, "GB202 A01 GSP BROM")
	exp := Expect{Nonce: nonce, Now: gpuTestNow, nvidiaRoots: gpu.roots}
	if before := Verify(ev, exp); !before.OK() {
		t.Fatalf("without a GPU: %q", failedChecks(before))
	} else if hasLine(before, "ok", "GPU") || hasLine(before, "warn", "GPU") {
		t.Fatal("a GPU line without a GPU report")
	}
	value, err := attest.Replay(make([]byte, 32), ev.Events)
	if err != nil {
		t.Fatal(err)
	}
	ev.GPU = gpu.report(attest.GPUNonce(nonce, value))
	r := Verify(ev, exp)
	if !r.OK() || !hasLine(r, "ok", "made for this nonce and these measurements") || !hasLine(r, "warn", "or that it computed any answer") {
		t.Fatalf("failed: %q, %v", failedChecks(r), r.Checks)
	}
	// later, for a receipt: with the evidence's own nonce
	if r := Verify(ev, Expect{AnyNonce: true, Now: gpuTestNow, nvidiaRoots: gpu.roots}); !r.OK() {
		t.Fatalf("any nonce: %q", failedChecks(r))
	}
	// made for the client's nonce, but not for these measurements
	ev.GPU = gpu.report(attest.GPUNonce(nonce, make([]byte, 32)))
	mustFailOnly(t, Verify(ev, exp), "these measurements")
	ev.GPU = gpu.report(nonce)
	mustFailOnly(t, Verify(ev, exp), "these measurements")
	// NVIDIA's root, not the test's
	ev.GPU = gpu.report(attest.GPUNonce(nonce, value))
	exp.nvidiaRoots = nil
	mustFailOnly(t, Verify(ev, exp), "certified by NVIDIA for a GPU")
}
