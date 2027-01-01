package verify

// google-vtpm. fakeGoogle is Google's side made up: a CA with an intermediate,
// a VM's attestation key with a certificate that names the VM, and quotes over
// the PCRs that a boot log gives. The boot logs and the certificates in
// testdata/google-* are Google's own samples (testdata/GOOGLE-SAMPLES.md).

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/asn1"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math/big"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"

	"llm-asm/server/internal/attest"
)

var googleNow = time.Date(2026, 12, 23, 18, 0, 0, 0, time.UTC)

const (
	googleRootURL = "http://ca.test/root.crt"
	googleMidURL  = "http://ca.test/intermediate.crt"
)

type fakeGoogle struct {
	root, mid       *x509.Certificate
	rootKey, midKey *ecdsa.PrivateKey
	key             *ecdsa.PrivateKey // the attestation key of quote
	cert            []byte
	gpu             *fakeGPU
	log             []byte
	late            bool // the TPM has no certificate until arrive (bootGPUCC)
}

func sampleFile(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func newFakeGoogle(t *testing.T) *fakeGoogle {
	g := &fakeGoogle{gpu: newFakeGPU(t, "GB20X A01 GSP BROM"), log: sampleFile(t, "google-ubuntu-1804-sev.eventlog")}
	key := func() *ecdsa.PrivateKey { return must(ecdsa.GenerateKey(elliptic.P256(), rand.Reader)) }
	g.rootKey, g.midKey, g.key = key(), key(), key()
	ca := func(name string, n int64) *x509.Certificate {
		return &x509.Certificate{SerialNumber: big.NewInt(n), Subject: pkix.Name{CommonName: name}, IsCA: true, BasicConstraintsValid: true,
			KeyUsage: x509.KeyUsageCertSign, NotBefore: googleNow.AddDate(-4, 0, 0), NotAfter: googleNow.AddDate(90, 0, 0)}
	}
	sign := func(c, by *x509.Certificate, pub *ecdsa.PublicKey, k *ecdsa.PrivateKey) *x509.Certificate {
		return must(x509.ParseCertificate(must(x509.CreateCertificate(rand.Reader, c, by, pub, k))))
	}
	r := ca("Test EK/AK CA Root", 1)
	g.root = sign(r, r, &g.rootKey.PublicKey, g.rootKey)
	m := ca("Test EK/AK CA Intermediate", 2)
	m.IssuingCertificateURL = []string{googleRootURL}
	g.mid = sign(m, g.root, &g.midKey.PublicKey, g.rootKey)
	g.cert = g.certify(&g.key.PublicKey, nil)
	return g
}

// certify makes an attestation key's certificate; change, when not nil, first
// changes what it says.
func (g *fakeGoogle) certify(pub *ecdsa.PublicKey, change func(*x509.Certificate, *attest.GoogleVM)) []byte {
	vm := &attest.GoogleVM{Zone: "us-test1-a", ProjectNumber: 12, ProjectID: "a-project", InstanceID: 34, Instance: "a-vm"}
	vm.Security.Production = true
	c := &x509.Certificate{SerialNumber: big.NewInt(3), KeyUsage: x509.KeyUsageDigitalSignature, BasicConstraintsValid: true,
		NotBefore: googleNow.AddDate(0, 0, -1), NotAfter: googleNow.AddDate(30, 0, 0), IssuingCertificateURL: []string{googleMidURL}}
	if change != nil {
		change(c, vm)
	}
	if vm.Zone != "" {
		c.ExtraExtensions = []pkix.Extension{{Id: asn1.ObjectIdentifier{1, 3, 6, 1, 4, 1, 11129, 2, 1, 21}, Value: must(asn1.Marshal(*vm))}}
	}
	return must(x509.CreateCertificate(rand.Reader, c, g.mid, pub, g.midKey))
}

func (g *fakeGoogle) fetch(url string) ([]byte, error) {
	switch url {
	case googleRootURL:
		return g.root.Raw, nil
	case googleMidURL:
		return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: g.mid.Raw}), nil
	}
	return nil, fmt.Errorf("%s: nobody there", url)
}

// akTemplate is an attestation key's public area as Google's: P-256, signing,
// restricted.
func akTemplate() tpm2.TPMTPublic {
	attributes := attest.AKTemplate.ObjectAttributes
	attributes.NoDA = false // as Google's, 0x00050072 on a VM on December 29, 2026: a TPM that has locked itself doesn't sign with it
	return tpm2.TPMTPublic{Type: tpm2.TPMAlgECC, NameAlg: tpm2.TPMAlgSHA256, ObjectAttributes: attributes,
		Parameters: tpm2.NewTPMUPublicParms(tpm2.TPMAlgECC, &tpm2.TPMSECCParms{CurveID: tpm2.TPMECCNistP256,
			Scheme: tpm2.TPMTECCScheme{Scheme: tpm2.TPMAlgECDSA, Details: tpm2.NewTPMUAsymScheme(tpm2.TPMAlgECDSA, &tpm2.TPMSSigSchemeECDSA{HashAlg: tpm2.TPMAlgSHA256})}}),
		Unique: tpm2.NewTPMUPublicID(tpm2.TPMAlgECC, &tpm2.TPMSECCPoint{X: tpm2.TPM2BECCParameter{Buffer: make([]byte, 32)}, Y: tpm2.TPM2BECCParameter{Buffer: make([]byte, 32)}})}
}

func eccPublic(k *ecdsa.PublicKey) []byte {
	p := akTemplate()
	p.Unique = tpm2.NewTPMUPublicID(tpm2.TPMAlgECC, &tpm2.TPMSECCPoint{
		X: tpm2.TPM2BECCParameter{Buffer: k.X.FillBytes(make([]byte, 32))}, Y: tpm2.TPM2BECCParameter{Buffer: k.Y.FillBytes(make([]byte, 32))}})
	return tpm2.Marshal(&p)
}

// quote puts a TPM's quote over ev.PCRs into ev, for the PCRs given, and for the GPU's report that is in ev.
func quote(ev *attest.Evidence, k *ecdsa.PrivateKey, pcrs []int) {
	nonce := must(hex.DecodeString(ev.Nonce))
	signed := attest.QualifyingData(nonce)
	if ev.GPU != nil && ev.Kind == "" {
		signed = attest.WithGPU(nonce, ev.GPU)
	}
	quoteOver(ev, k, pcrs, signed)
}

func quoteOver(ev *attest.Evidence, k *ecdsa.PrivateKey, pcrs []int, signed []byte) {
	var sel []uint
	h := sha256.New()
	for p := 0; p < 24; p++ {
		for _, q := range pcrs {
			if q == p {
				sel = append(sel, uint(p))
				h.Write(must(hex.DecodeString(ev.PCRs[strconv.Itoa(p)])))
			}
		}
	}
	a := tpm2.TPMSAttest{Magic: tpm2.TPMGeneratedValue, Type: tpm2.TPMSTAttestQuote, ExtraData: tpm2.TPM2BData{Buffer: signed},
		Attested: tpm2.NewTPMUAttest(tpm2.TPMSTAttestQuote, &tpm2.TPMSQuoteInfo{
			PCRSelect: tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{{Hash: tpm2.TPMAlgSHA256, PCRSelect: tpm2.PCClientCompatible.PCRs(sel...)}}},
			PCRDigest: tpm2.TPM2BDigest{Buffer: h.Sum(nil)}})}
	ev.Quote = &attest.Signed{Attest: tpm2.Marshal(&a)}
	signQuote(ev, k)
}

// signQuote signs what is in ev's quote.
func signQuote(ev *attest.Evidence, k *ecdsa.PrivateKey) {
	d := sha256.Sum256(ev.Quote.Attest)
	r, s, err := ecdsa.Sign(rand.Reader, k, d[:])
	must(0, err)
	ev.Quote.Signature = tpm2.Marshal(&tpm2.TPMTSignature{SigAlg: tpm2.TPMAlgECDSA,
		Signature: tpm2.NewTPMUSignature(tpm2.TPMAlgECDSA, &tpm2.TPMSSignatureECC{Hash: tpm2.TPMAlgSHA256,
			SignatureR: tpm2.TPM2BECCParameter{Buffer: r.Bytes()}, SignatureS: tpm2.TPM2BECCParameter{Buffer: s.Bytes()}})})
	ev.AK.Public = eccPublic(&k.PublicKey)
}

var googleQuoted = append([]int{15}, attest.GooglePCRs...)

// evidence as a server on such a VM gives it.
func (g *fakeGoogle) evidence(t *testing.T, nonce []byte) *attest.Evidence {
	t.Helper()
	ev := &attest.Evidence{Schema: attest.Schema, Nonce: hex.EncodeToString(nonce), Arch: "amd64", PCR: 15, PCRBase: strings.Repeat("00", 32),
		PCRs: map[string]string{}, AK: &attest.Key{Cert: g.cert}, EventLog: g.log, Build: []byte(snpManifest()),
		Platform: &attest.Platform{Type: attest.PlatformGoogleVTPM, Chain: string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: g.mid.Raw}))}}
	for _, e := range []struct{ name, data string }{{"engine", "engine"}, {"server", "server"}, {"manifest", snpManifest()}, {"model", "weights"}, {"tls", "key"}} {
		ev.Events = append(ev.Events, attest.Event{Name: e.name, SHA256: hexSHA(e.data)})
	}
	g.seal(t, ev)
	return ev
}

// seal makes the PCRs, the quote and the GPU's report fit ev's log, events and
// nonce.
func (g *fakeGoogle) seal(t *testing.T, ev *attest.Evidence) {
	t.Helper()
	log, err := attest.ParseEventLog(ev.EventLog)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range attest.GooglePCRs {
		ev.PCRs[strconv.Itoa(p)] = hex.EncodeToString(attest.ReplayLog(log, uint32(p)))
	}
	ev.PCRs["15"] = hex.EncodeToString(must(attest.Replay(must(hex.DecodeString(ev.PCRBase)), ev.Events)))
	ev.GPU = g.gpu.report(attest.GPUNonce(must(hex.DecodeString(ev.Nonce)), must(attest.Replay(make([]byte, 32), ev.Events))))
	quote(ev, g.key, googleQuoted)
}

func (g *fakeGoogle) expect() Expect {
	roots := x509.NewCertPool()
	roots.AddCert(g.root)
	return Expect{Nonce: []byte(strings.Repeat("n", 32)), Manifest: []byte(snpManifest()), Now: googleNow,
		Platforms: []string{attest.PlatformGoogleVTPM}, googleRoots: roots, nvidiaRoots: g.gpu.roots}
}

func cloned(ev *attest.Evidence) *attest.Evidence {
	var e attest.Evidence
	must(0, json.Unmarshal(must(json.Marshal(ev)), &e))
	return &e
}

// logWith changes one event of a boot log: the first of a type in a PCR.
func logWith(t *testing.T, log []byte, pcr, kind uint32, change func(data []byte), rehash bool) []byte {
	t.Helper()
	out := bytes.Clone(log)
	events, err := attest.ParseEventLog(out)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range events { // its slices lie in out
		if e.PCR == pcr && e.Type == kind {
			change(e.Data)
			if rehash {
				h := sha256.Sum256(e.Data)
				copy(e.Digest, h[:])
			}
			return out
		}
	}
	t.Fatalf("no event %#x in PCR %d", kind, pcr)
	return nil
}

// The sealed image (scripts/gpu/cc-image.sh): PCR 12 has what its boot file was given beside
// itself, which could be another system to start. It is looked at whether anybody asks or not.
func TestGoogleBesideTheBootFile(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	resealed := func(e *attest.Evidence) *attest.Evidence { // seal would take the log's
		e.PCRs["15"] = hex.EncodeToString(must(attest.Replay(must(hex.DecodeString(e.PCRBase)), e.Events)))
		e.GPU = g.gpu.report(attest.GPUNonce(exp.Nonce, must(attest.Replay(make([]byte, 32), e.Events))))
		quote(e, g.key, googleQuoted)
		return e
	}
	for _, p := range []string{"12", "13"} {
		ev := g.evidence(t, exp.Nonce)
		ev.PCRs[p] = strings.Repeat("5a", 32)
		resealed(ev)
		onlyFail(t, Verify(ev, exp), "nothing was given to the boot file beside itself: PCR "+p)
		pinned := g.expect()
		pinned.PCRs = map[int]string{must(strconv.Atoi(p)): strings.Repeat("5a", 32)}
		wantNone(t, Verify(ev, pinned))
	}
	ev := g.evidence(t, exp.Nonce)
	ev.Build = []byte(`{"form":"gpu-cc-image","model":{"sha256":"` + hexSHA("weights") + `"}}`)
	ev.Events[2].SHA256 = hexSHA(string(ev.Build))
	resealed(ev)
	exp.TLSKey = hexSHA("key")
	for _, man := range [][]byte{nil, ev.Build} {
		exp.Manifest, exp.PCRs = man, nil
		onlyFail(t, Verify(ev, exp), "the sealed image's PCR 4 and 7 are given")
		exp.PCRs = map[int]string{4: ev.PCRs["4"]}
		onlyFail(t, Verify(ev, exp), "the sealed image's PCR 4 and 7 are given")
		exp.PCRs[7] = ev.PCRs["7"]
		wantNone(t, Verify(ev, exp))
	}
}

func TestGoogle(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	ev := g.evidence(t, exp.Nonce)
	r := Verify(ev, exp)
	wantNone(t, r)
	for _, l := range [][2]string{
		{"warn", "Google says that this VM booted this, and NVIDIA says that this GPU is genuine"},
		{"warn", "does not protect against Google"},
		{"ok", "attestation key: by its description in the evidence, which nobody signed, "},
		{"ok", "chained to Google's root"},
		{"ok", "for the key that signed the quote"},
		{"ok", "Google's firmware says AMD SEV"},
		{"ok", "GPU report made for this nonce and these measurements"},
		{"info", `"a-vm" in project "a-project"`},
		{"warn", "Secure Boot was off"},
		{"info", "kernel command line (boot log): \"/boot/vmlinuz-5.4.0-1046-gcp root="},
		{"warn", "and so is the NVIDIA driver that asked the GPU: not pinned here: --pcr 4=HEX, --pcr 7=HEX, --pcr 8=HEX, --pcr 9=HEX"},
	} {
		if !hasLine(r, l[0], l[1]) {
			t.Errorf("no %s line with %q in %q", l[0], l[1], r.Checks)
		}
	}
	with := func(c func(*Expect)) Expect {
		e := exp
		c(&e)
		return e
	}
	change := func(c func(*attest.Evidence)) *attest.Evidence {
		e := cloned(ev)
		c(e)
		return e
	}
	sealed := func(c func(*attest.Evidence)) *attest.Evidence {
		return change(func(e *attest.Evidence) { c(e); g.seal(t, e) })
	}

	t.Run("only when asked for by name", func(t *testing.T) {
		for _, names := range [][]string{nil, {"sev-snp"}, {"nitrotpm"}, {"azure-sev-snp", "tdx"}} {
			onlyFail(t, Verify(ev, with(func(e *Expect) { e.Platforms = names })), "platform google-vtpm is not accepted")
		}
		if r := Verify(ev, with(func(e *Expect) { e.Platforms = nil })); hasLine(r, "warn", "platform google-vtpm") {
			t.Error("the claim is made although the platform was not asked for")
		}
	})
	t.Run("the boot log", func(t *testing.T) {
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.EventLog = nil }), exp), "boot log present (without it nothing says that the VM's memory is encrypted)")
		none := sealed(func(e *attest.Evidence) { e.EventLog = sampleFile(t, "google-ubuntu-2104-none.eventlog") })
		onlyFail(t, Verify(none, exp), `the boot log says "none" for memory encryption`)
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.EventLog = e.EventLog[:len(e.EventLog)-3] }), exp), "boot log parses")
		// another machine's whose firmware is the same: PCR 0 fits, and nothing else is read from it
		if r := Verify(change(func(e *attest.Evidence) { e.EventLog = sampleFile(t, "google-cos-101-sev.eventlog") }), exp); hasLine(r, "info", "Secure Boot") || hasLine(r, "info", "kernel command line") {
			t.Errorf("read from another machine's log: %q", r.Checks)
		}
		// one that was written over: SEV into a log that says none
		lie := func(b []byte) { b[16] = 1 }
		onlyFail(t, Verify(change(func(e *attest.Evidence) {
			*e = *cloned(none)
			e.EventLog = logWith(t, e.EventLog, 0, attest.EvNonHostInfo, lie, true)
		}), exp), "replays to the quoted PCR 0")
		onlyFail(t, Verify(change(func(e *attest.Evidence) {
			*e = *cloned(none)
			e.EventLog = logWith(t, e.EventLog, 0, attest.EvNonHostInfo, lie, false)
		}), exp), "not what was measured")
		onlyFail(t, Verify(sealed(func(e *attest.Evidence) {
			e.EventLog = logWith(t, e.EventLog, 0, attest.EvNonHostInfo, func(b []byte) { b[16] = 5 }, true)
		}), exp), "memory encryption 5")
		onlyFail(t, Verify(sealed(func(e *attest.Evidence) {
			e.EventLog = logWith(t, e.EventLog, 0, attest.EvNonHostInfo, func(b []byte) { b[0] = 'g' }, true)
		}), exp), "not what was measured")
		// Secure Boot and the command line are read only from what replays
		r := Verify(sealed(func(e *attest.Evidence) { e.EventLog = sampleFile(t, "google-cos-101-sev.eventlog") }), exp)
		wantNone(t, r)
		if !hasLine(r, "info", "Secure Boot was on") {
			t.Errorf("Secure Boot: %q", r.Checks)
		}
		e := cloned(ev)
		e.PCRs["7"], e.PCRs["8"] = strings.Repeat("11", 32), strings.Repeat("22", 32)
		quote(e, g.key, googleQuoted)
		r = Verify(e, exp)
		wantNone(t, r)
		if !hasLine(r, "warn", "Secure Boot: the boot log does not say") || hasLine(r, "info", "kernel command line") {
			t.Errorf("read from a log that does not replay: %q", r.Checks)
		}
	})
	t.Run("a manifest that names no model", func(t *testing.T) { // the system image's (scripts/gpu/cc-image.sh)
		e := change(func(e *attest.Evidence) {
			e.Build = []byte(`{"form":"gpu-cc-image","engine_sha256":"aa"}`)
			h := sha256.Sum256(e.Build)
			e.Events[2].SHA256 = hex.EncodeToString(h[:])
			g.seal(t, e)
		})
		model := func(own bool, h string) *Result {
			return Verify(e, with(func(x *Expect) {
				x.TLSKey, x.PCRs = hexSHA("key"), map[int]string{4: e.PCRs["4"], 7: e.PCRs["7"]}
				if x.ModelSHA256 = h; !own {
					x.Manifest = nil
				} else {
					x.Manifest = e.Build
				}
			}))
		}
		for _, own := range []bool{true, false} {
			onlyFail(t, model(own, ""), "the build manifest names no model")
			onlyFail(t, model(own, hexSHA("other weights")), "measured model is the expected one")
			wantNone(t, model(own, strings.ToUpper(hexSHA("weights"))))
		}
		onlyFail(t, Verify(ev, with(func(x *Expect) { x.ModelSHA256 = hexSHA("other weights") })), "measured model is the expected one")
	})
	t.Run("the GPU", func(t *testing.T) {
		mustFail(t, Verify(change(func(e *attest.Evidence) { e.GPU = nil }), exp), "GPU report present")
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.GPU = g.gpu.report(exp.Nonce); quote(e, g.key, googleQuoted) }), exp), "GPU report made for this nonce and these measurements")
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.nvidiaRoots = nil })), "certified by NVIDIA for a GPU")
	})
	t.Run("the key and its certificate", func(t *testing.T) {
		stranger := must(ecdsa.GenerateKey(elliptic.P256(), rand.Reader))
		onlyFail(t, Verify(change(func(e *attest.Evidence) { quote(e, stranger, googleQuoted) }), exp), "for the key that signed the quote")
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.AK.Cert = nil }), exp), "chained to Google's root: there is none")
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.Platform.Chain = "" }), exp), "chained to Google's root")
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.googleRoots = nil })), "chained to Google's root")
		mustFail(t, Verify(ev, with(func(e *Expect) { e.Now = googleNow.AddDate(40, 0, 0) })), "chained to Google's root: x509: certificate has expired")
		other := func(c func(*x509.Certificate, *attest.GoogleVM)) *attest.Evidence {
			return change(func(e *attest.Evidence) { e.AK.Cert = g.certify(&g.key.PublicKey, c) })
		}
		onlyFail(t, Verify(other(func(c *x509.Certificate, _ *attest.GoogleVM) { c.KeyUsage = x509.KeyUsageKeyAgreement }), exp), "not for a key that signs")
		onlyFail(t, Verify(other(func(_ *x509.Certificate, vm *attest.GoogleVM) { vm.Security.Production = false }), exp), "in production")
		onlyFail(t, Verify(other(func(_ *x509.Certificate, vm *attest.GoogleVM) { vm.Zone = "" }), exp), "names no Compute Engine VM")
	})
	t.Run("the quote", func(t *testing.T) {
		// a value served beside the quote, not signed
		for _, p := range attest.GooglePCRs {
			var some []int
			for _, q := range googleQuoted {
				if q != p {
					some = append(some, q)
				}
			}
			onlyFail(t, Verify(change(func(e *attest.Evidence) { quote(e, g.key, some) }), exp), "quote covers the boot's PCRs: not "+strconv.Itoa(p))
		}
		mustFail(t, Verify(change(func(e *attest.Evidence) { e.Quote.Signature[20] ^= 1 }), exp), "quote is signed by the attestation key")
		mustFail(t, Verify(change(func(e *attest.Evidence) { e.Events[3].SHA256 = strings.Repeat("00", 32) }), exp), "events replay to the quoted PCR 15")
		mustFail(t, Verify(ev, with(func(e *Expect) { e.Nonce = []byte("quite another nonce") })), "quote covers SHA-256(nonce)")
	})
	t.Run("pins", func(t *testing.T) {
		pin := func(n int, v string) Expect { return with(func(e *Expect) { e.PCRs = map[int]string{n: v} }) }
		for _, p := range attest.GooglePCRs {
			wantNone(t, Verify(ev, pin(p, ev.PCRs[strconv.Itoa(p)])))
			onlyFail(t, Verify(ev, pin(p, strings.Repeat("5a", 32))), fmt.Sprintf("PCR %d equals the pinned value", p))
		}
		onlyFail(t, Verify(ev, pin(10, strings.Repeat("00", 32))), "PCR 10 pinned, but the quote does not cover it")
		all := with(func(e *Expect) {
			e.PCRs = map[int]string{4: ev.PCRs["4"], 7: ev.PCRs["7"], 8: ev.PCRs["8"], 9: ev.PCRs["9"]}
		})
		if r := Verify(ev, all); !r.OK() || hasLine(r, "warn", "not pinned") {
			t.Errorf("all pinned: %q", r.Checks)
		}
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.SNPMeasurements = []string{snpMeasurement} })), "SEV-SNP launch measurement pinned")
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.TDXMeasurements = []string{tdxMRTD} })), "not from a TDX guest")
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.ImageDigests = []string{strings.Repeat("5a", 32)} })), "not from the bare-metal image")
	})
	t.Run("passed off as another platform", func(t *testing.T) {
		for _, p := range attest.Platforms {
			if p == attest.PlatformGoogleVTPM {
				continue
			}
			other := change(func(e *attest.Evidence) { e.Platform.Type = p })
			for _, names := range [][]string{nil, {p}, exp.Platforms} {
				if Verify(other, with(func(e *Expect) { e.Platforms = names })).OK() {
					t.Errorf("accepted as %s", p)
				}
			}
		}
		if Verify(change(func(e *attest.Evidence) { e.Kind = attest.KindBareMetal }), exp).OK() {
			t.Error("accepted as the bare-metal image's")
		}
	})
}

// extended is a boot log with one more event at its end, as a program on the machine can add it.
func extended(log []byte, pcr, kind uint32, data []byte) []byte {
	le := binary.LittleEndian
	h := sha256.Sum256(data)
	b := le.AppendUint32(le.AppendUint32(bytes.Clone(log), pcr), kind)
	b = append(le.AppendUint16(le.AppendUint32(b, 1), attest.AlgSHA256), h[:]...)
	return append(le.AppendUint32(b, uint32(len(data))), data...)
}

// secureBoot is the entry on that variable, with the value's length and bytes given.
func secureBoot(size uint64, value ...byte) []byte {
	b := append([]byte("0123456789abcdef"), binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint64(nil, 10), size)...)
	for _, c := range "SecureBoot" {
		b = append(b, byte(c), 0)
	}
	return append(b, value...)
}

// An entry whose lengths don't fit what is there is passed over, also when their sum is too large for 64 bits.
func TestGoogleLogLengths(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	name := append([]byte("0123456789abcdef"), binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint64(nil, 64), ^uint64(0)-117)...)
	for _, data := range [][]byte{append(name, make([]byte, 10)...), secureBoot(^uint64(0) - 19)[:32], secureBoot(1), secureBoot(2, 1)} {
		first := attest.LogEvent{PCR: 7, Type: attest.EvEFIVariable, Data: data, Digest: must(hex.DecodeString(hexSHA(string(data))))}
		log := append([]attest.LogEvent{first}, must(attest.ParseEventLog(g.log))...)
		if on, found := attest.SecureBoot(log); on || !found { // the firmware's own, which comes after it
			t.Errorf("%x: on %v, found %v", data, on, found)
		}
		ev := g.evidence(t, exp.Nonce)
		ev.EventLog = extended(g.log, 7, attest.EvEFIVariable, data)
		g.seal(t, ev)
		wantNone(t, Verify(ev, exp))
	}
}

// What the firmware says of the machine counts from the firmware alone: its PCRs can be extended later too.
func TestGoogleFirmwarePart(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	check := func(log []byte) *Result {
		ev := g.evidence(t, exp.Nonce)
		ev.EventLog = log
		g.seal(t, ev)
		return Verify(ev, exp)
	}
	word := append([]byte("GCE NonHostInfo\x00\x01"), make([]byte, 15)...)
	none := sampleFile(t, "google-ubuntu-2104-none.eventlog")
	retyped := func(log []byte, pcr, kind, to uint32) []byte { // the type is in front of the digests, and nobody signs it
		out := bytes.Clone(log)
		for _, e := range must(attest.ParseEventLog(log)) {
			if e.PCR == pcr && e.Type == kind {
				head := binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, pcr), kind)
				at := bytes.LastIndex(out[:cap(log)-cap(e.Digest)], head)
				binary.LittleEndian.PutUint32(out[at+4:], to)
				return out
			}
		}
		t.Fatal("no such event")
		return nil
	}
	t.Run("said again", func(t *testing.T) { // no harm: the firmware has said it
		wantNone(t, check(extended(g.log, 0, attest.EvNonHostInfo, word)))
		onlyFail(t, check(extended(none, 0, attest.EvNonHostInfo, word)), `the boot log says "none"`)
	})
	hidden := retyped(none, 0, attest.EvNonHostInfo, 8)
	t.Run("said by another", func(t *testing.T) {
		onlyFail(t, check(extended(hidden, 0, attest.EvNonHostInfo, word)), "no entry from Google on memory encryption")
	})
	// a separator of one's own, and the firmware's under another type
	again := extended(extended(hidden, 0, attest.EvNonHostInfo, word), 0, 4, make([]byte, 4))
	t.Run("with a separator", func(t *testing.T) {
		onlyFail(t, check(again), "no entry from Google on memory encryption")
		onlyFail(t, check(retyped(again, 0, 4, 8)), "no entry from Google on memory encryption")
	})

	t.Run("Secure Boot", func(t *testing.T) {
		if r := check(extended(retyped(g.log, 7, attest.EvEFIVariable, 8), 7, attest.EvEFIVariable, secureBoot(1, 1))); hasLine(r, "info", "Secure Boot was on") || !hasLine(r, "warn", "Secure Boot: the boot log does not say") {
			t.Errorf("%q", r.Checks)
		}
	})
}

func wantNone(t *testing.T, r *Result) {
	t.Helper()
	if f := failedChecks(r); len(f) != 0 {
		t.Fatalf("failed: %q", f)
	}
}

// The root in the source is Google's: a certificate that Google gave a VM of
// its own chains to it, through the intermediate of that time.
func TestGoogleRoot(t *testing.T) {
	cert := func(name string) []byte {
		b, _ := pem.Decode(sampleFile(t, name))
		return b.Bytes
	}
	at := time.Date(2026, 12, 23, 0, 0, 0, 0, time.UTC)
	ev := &attest.Evidence{AK: &attest.Key{Cert: cert("google-ak-cert.pem")}, Platform: &attest.Platform{Chain: string(sampleFile(t, "google-intermediate-v3.pem"))}}
	c, err := googleKey(ev, Expect{Now: at})
	if err != nil {
		t.Fatal(err)
	}
	vm, err := attest.GoogleVMOf(c)
	if err != nil || vm.Zone != "us-central1-a" || vm.Instance != "cs-debug-pca" || !vm.Security.Production {
		t.Fatalf("%+v %v", vm, err)
	}
	// the same VM's encryption key is Google's too, but signs nothing
	ev.AK.Cert = cert("google-ek-cert.pem")
	if _, err := googleKey(ev, Expect{Now: at}); err == nil || !strings.Contains(err.Error(), "not for a key that signs") {
		t.Errorf("the encryption key: %v", err)
	}
	// the root is only what the pin says
	was := googleRootPEM
	defer func() { googleRootPEM = was }()
	googleRootPEM = sampleFile(t, "google-intermediate-v3.pem")
	if _, err := googleRoots(); err == nil || !strings.Contains(err.Error(), "not the pinned one") {
		t.Errorf("another root: %v", err)
	}
}

// TestGoogleG4Log: the boot log of a real G4 (g4-standard-48, AMD SEV, Ubuntu's
// stock image, December 23, 2026) replays to the PCRs that its TPM signed.
func TestGoogleG4Log(t *testing.T) {
	log, err := attest.ParseEventLog(sampleFile(t, "google-g4-ubuntu.eventlog"))
	if err != nil {
		t.Fatal(err)
	}
	for pcr, want := range map[uint32]string{
		0:  "a0b5ff3383a1116bd7dc6df177c0c2d433b9ee1813ea958fa5d166a202cb2a85",
		1:  "8243a5a051ebed4698215b8cd1a45d6c4e9d0742615ff47c1c564d83a74b32af",
		2:  "3d458cfe55cc03ea1f443f1562beec8df51c75e14a9fcf9a7234a13f198e7969",
		4:  "5b65d2d390d40a5dffb29675a90939615b25aaf164a8b493743242e6f5e84389",
		5:  "9375bb181a553f553bb5e02180e03c887c36afd9c3b25e9bb279195d43244a97",
		7:  "353ed445dac520bb6bffeb9f232943c00d9d3b5536a50f1958e5583956cefc76",
		8:  "9d507ef0474d56193071b47d5b111006b65dc97267c88b7452468a69ff12c751",
		9:  "ff97c27136abfdaa59068ef9a113307a393ef7df07de2c0ea5b5c5bf260e45e2",
		14: "306f9d8b94f17d93dc6e7cf8f5c79d652eb4c6c4d13de2dddc24af416e13ecaf",
	} {
		if got := hex.EncodeToString(attest.ReplayLog(log, pcr)); got != want {
			t.Errorf("PCR %d replays to %s, the TPM signed %s", pcr, got, want)
		}
	}
	if kind, err := attest.GoogleMemoryEncryption(log); err != nil || kind != "AMD SEV" {
		t.Errorf("memory encryption: %q, %v", kind, err)
	}
	if on, found := attest.SecureBoot(log); on || !found {
		t.Errorf("Secure Boot: on %v, found %v", on, found)
	}
	if got := attest.KernelCommandLine(log); !strings.HasPrefix(got, "/vmlinuz-7.0.0-1022-gcp root=") {
		t.Errorf("command line: %q", got)
	}
}

// A TPM signs with a restricted key what it has made itself, which begins with TPM_GENERATED, and also what it was given to
// hash, unless that begins so.  So the first word is all that tells a quote from a text that a program in the VM has written.
func TestQuoteIsTheTPMsOwn(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	for i := range 4 {
		ev := g.evidence(t, exp.Nonce)
		wantNone(t, Verify(ev, exp))
		ev.Quote.Attest[i] ^= 1
		signQuote(ev, g.key)
		onlyFail(t, Verify(ev, exp), "the quote is one that the TPM made itself")
	}
}
