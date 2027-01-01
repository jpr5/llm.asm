//go:build tpmsim

package verify

// Azure's paravisor in software: the TCG reference TPM with Azure's attestation
// key and NV indices in it, whose HCL report is made anew when it is read, around
// a hardware report from a test-only signer (fakeTDX, fakeSNP). So the server's
// side of azure-tdx and azure-sev-snp and the verifier meet end to end.

import (
	"bytes"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"
	pb "github.com/google/go-tdx-guest/proto/tdx"
	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
)

type paravisor struct {
	transport.TPMCloser
	kind   uint32                              // of hardware report
	report func(rd [64]byte) ([]byte, error)   // the hardware's
	quoted func(report []byte) ([]byte, error) // the host's quoting service, TDX
	akN    string
	stale  int // reads of the report that still give the one before
	last   []byte
}

func do[T any](t *testing.T, v T, err error) T {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	return v
}

var owner = tpm2.AuthHandle{Handle: tpm2.TPMRHOwner, Auth: tpm2.PasswordAuth(nil)}

func newParavisor(t *testing.T, kind uint32) *paravisor {
	p := &paravisor{TPMCloser: openSim(t), kind: kind}
	if has, err := attest.HasAzureKey(p.TPMCloser); has || err != nil {
		t.Error("a TPM without Azure's key passes for one of Azure's")
	}
	k, err := tpm2.CreatePrimary{PrimaryHandle: tpm2.TPMRHEndorsement, InPublic: tpm2.New2B(attest.AKTemplate)}.Execute(p.TPMCloser)
	do(t, 0, err)
	pub, err := k.OutPublic.Contents()
	do(t, pub, err)
	n, err := pub.Unique.RSA()
	p.akN = base64.RawURLEncoding.EncodeToString(do(t, n, err).Buffer)
	_, err = tpm2.EvictControl{Auth: owner, ObjectHandle: &tpm2.NamedHandle{Handle: k.ObjectHandle, Name: k.Name}, PersistentHandle: attest.AzureAKHandle}.Execute(p.TPMCloser)
	do(t, 0, err)
	_, err = tpm2.FlushContext{FlushHandle: k.ObjectHandle}.Execute(p.TPMCloser)
	do(t, 0, err)
	_, err = tpm2.NVDefineSpace{AuthHandle: owner, PublicInfo: tpm2.New2B(tpm2.TPMSNVPublic{
		NVIndex: attest.AzureReportIndex, NameAlg: tpm2.TPMAlgSHA256, DataSize: 2000,
		Attributes: tpm2.TPMANV{OwnerWrite: true, OwnerRead: true, NoDA: true, NT: tpm2.TPMNTOrdinary}})}.Execute(p.TPMCloser)
	do(t, 0, err)
	if has, err := attest.HasAzureKey(p.TPMCloser); !has || err != nil {
		t.Error("Azure's TPM isn't known as one")
	}
	return p
}

// hcl is an HCL report over the user data now in NV 0x01400002.
func (p *paravisor) hcl() ([]byte, error) {
	user := make([]byte, 64)
	nv := func(i uint32) tpm2.NamedHandle {
		r, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(i)}.Execute(p.TPMCloser)
		if err != nil {
			return tpm2.NamedHandle{}
		}
		return tpm2.NamedHandle{Handle: tpm2.TPMHandle(i), Name: r.NVName}
	}
	if h := nv(attest.AzureUserDataIndex); h.Handle != 0 {
		r, err := tpm2.NVRead{AuthHandle: owner, NVIndex: h, Size: 64}.Execute(p.TPMCloser)
		if err != nil {
			return nil, err
		}
		user = r.Data.Buffer
	}
	claims := []byte(fmt.Sprintf(`{"keys":[{"kid":"HCLAkPub","key_ops":["sign"],"kty":"RSA","e":"AQAB","n":"%s"}],`+
		`"vm-configuration":{"secure-boot":true,"vmUniqueId":"none"},"user-data":"%X"}`, p.akN, user))
	var rd [64]byte
	h := sha256.Sum256(claims)
	copy(rd[:], h[:])
	hw, err := p.report(rd)
	if err != nil {
		return nil, err
	}
	b := make([]byte, 2000)
	copy(b, "HCLA")
	copy(b[32:], hw)
	for i, v := range []uint32{uint32(20 + len(claims)), 1, p.kind, attest.HCLHashSHA256, uint32(len(claims))} {
		binary.LittleEndian.PutUint32(b[1216+4*i:], v)
	}
	copy(b[1236:], claims)
	for off := 0; off < len(b); off += 500 {
		if _, err := (tpm2.NVWrite{AuthHandle: owner, NVIndex: nv(attest.AzureReportIndex), Offset: uint16(off),
			Data: tpm2.TPM2BMaxNVBuffer{Buffer: b[off : off+500]}}).Execute(p.TPMCloser); err != nil {
			return nil, err
		}
	}
	return b, nil
}

// Send makes the report anew before the read of its first bytes.
func (p *paravisor) Send(cmd []byte) ([]byte, error) {
	if len(cmd) > 18 && binary.BigEndian.Uint32(cmd[6:]) == uint32(tpm2.TPMCCNVRead) &&
		binary.BigEndian.Uint32(cmd[14:]) == attest.AzureReportIndex && bytes.HasSuffix(cmd, []byte{0, 0}) {
		if p.stale > 0 && p.last != nil {
			p.stale--
		} else {
			b, err := p.hcl()
			if err != nil {
				return nil, err
			}
			p.last = b
		}
	}
	return p.TPMCloser.Send(cmd)
}

func (*paravisor) Close() error { return nil } // the test closes the simulator

func (p *paravisor) open(t *testing.T, model string) *attest.Device {
	t.Helper()
	d, err := attest.Open(p, attest.Options{PCR: 15, Files: snpFiles(t, model), Arch: "amd64", Mode: "exact", TDQuote: p.quoted})
	return do(t, d, err)
}

func azureTDX(t *testing.T) (*paravisor, *fakeTDX, Expect) {
	f := newFakeTDX()
	p := newParavisor(t, attest.HCLReportTypeTDX)
	p.report = func(rd [64]byte) ([]byte, error) {
		r := make([]byte, 1024)
		r[0] = 0x81
		copy(r[128:], rd[:])
		return r, nil
	}
	p.quoted = func(r []byte) ([]byte, error) {
		if len(r) != 1024 || r[0] != 0x81 {
			return nil, errors.New("not a TD report")
		}
		return f.quote([64]byte(r[128:192]))
	}
	return p, f, f.expect()
}

func TestSimAzureTDX(t *testing.T) {
	p, f, exp := azureTDX(t)
	d := p.open(t, "weights")
	if d.AzurePlatform() != "azure-tdx" {
		t.Fatalf("platform %q", d.AzurePlatform())
	}
	ev := evidence(t, d, exp.Nonce, nil)
	r := Verify(ev, exp)
	wantOK(t, r)
	hasCheck(t, r, "warn", "TCB status NOT checked")
	hasCheck(t, r, "ok", "REPORT_DATA covers the runtime data")
	hasCheck(t, r, "ok", "HCLAkPub is the key that signed the quote")
	hasCheck(t, r, "ok", "platform report is fresh")
	if ev.Platform.Type != "azure-tdx" || ev.Platform.VCEK != "" || len(ev.Platform.TDQuote) == 0 || ev.PCR != 15 {
		t.Fatalf("evidence: %+v", ev.Platform)
	}
	// change returns a copy of ev to change
	change := func(c func(*attest.Evidence)) *attest.Evidence {
		var e attest.Evidence
		if err := json.Unmarshal(must(json.Marshal(ev)), &e); err != nil {
			t.Fatal(err)
		}
		c(&e)
		return &e
	}
	with := func(c func(*Expect)) Expect {
		e := exp
		c(&e)
		return e
	}

	t.Run("nothing pinned", func(t *testing.T) { // a paravisor TIE has not seen
		onlyFail(t, Verify(ev, with(func(e *Expect) { e.TDXMeasurements, e.RTMRs = nil, nil })), "--tdx-measurement "+tdxMRTD)
	})
	t.Run("pinned", func(t *testing.T) {
		for what, c := range map[string]struct {
			exp  Expect
			want string
		}{
			"MRTD":                  {with(func(e *Expect) { e.TDXMeasurements = []string{tdxRTMR} }), "launch measurement (MRTD)"},
			"RTMR":                  {with(func(e *Expect) { e.RTMRs = map[int]string{0: tdxMRTD} }), "RTMR0 equals"},
			"no such RTMR":          {with(func(e *Expect) { e.RTMRs = map[int]string{4: tdxMRTD} }), "RTMR4 equals"},
			"an SNP measurement":    {with(func(e *Expect) { e.SNPMeasurements = []string{snpMeasurement} }), "SEV-SNP launch measurement pinned"},
			"PCR":                   {with(func(e *Expect) { e.PCRs = map[int]string{4: strings.Repeat("5a", 32)} }), "PCR 4 equals"},
			"a PCR not quoted":      {with(func(e *Expect) { e.PCRs = map[int]string{9: strings.Repeat("00", 32)} }), "PCR 9 pinned, but"},
			"a boot image":          {with(func(e *Expect) { e.ImageDigests = []string{strings.Repeat("5a", 32)} }), "not from the bare-metal image"},
			"engine":                {with(func(e *Expect) { e.EngineSHA256 = strings.Repeat("5a", 32) }), "measured engine"},
			"a terminator's key":    {with(func(e *Expect) { e.TLSKey = strings.Repeat("ee", 32) }), "measured TLS key"},
			"the other Azure":       {with(func(e *Expect) { e.Platforms = []string{"azure-sev-snp"} }), "platform azure-tdx is an accepted one (azure-sev-snp)"},
			"Google's TDX":          {with(func(e *Expect) { e.Platforms = []string{"tdx"} }), "platform azure-tdx is an accepted one (tdx)"},
			"Intel's own root":      {with(func(e *Expect) { e.tdxRoots = nil }), "chained to Intel's root"},
			"an expired platform":   {with(func(e *Expect) { e.Now = tdxDay.AddDate(10, 0, 0) }), "chained to Intel's root"},
			"another build's bytes": {with(func(e *Expect) { e.Manifest = []byte(snpManifest() + " ") }), "measured build manifest"},
		} {
			t.Run(what, func(t *testing.T) { onlyFail(t, Verify(ev, c.exp), c.want) })
		}
		wantOK(t, Verify(ev, with(func(e *Expect) {
			e.PCRs, e.Platforms = map[int]string{4: strings.Repeat("00", 32)}, []string{"azure-tdx"}
		})))
	})
	t.Run("another nonce", func(t *testing.T) {
		e := with(func(e *Expect) { e.Nonce = []byte(strings.Repeat("m", 32)) })
		got := failedChecks(Verify(change(func(ev *attest.Evidence) { ev.Nonce = hex.EncodeToString(e.Nonce) }), e))
		if len(got) != 2 || !strings.Contains(got[0], "quote covers SHA-256(nonce)") || !strings.Contains(got[1], "platform report is fresh") {
			t.Fatalf("failed: %q", got)
		}
	})
	t.Run("an older platform report", func(t *testing.T) {
		old := evidence(t, d, []byte("the nonce before this one"), nil)
		onlyFail(t, Verify(change(func(ev *attest.Evidence) { ev.Platform = old.Platform }), exp), "platform report is fresh")
	})
	t.Run("another PCR base", func(t *testing.T) {
		r := Verify(change(func(e *attest.Evidence) { e.PCRBase = strings.Repeat("11", 32) }), exp)
		mustFail(t, r, "events replay to the quoted PCR 15")
		mustFail(t, r, "the server measured the names")
	})
	t.Run("changed", func(t *testing.T) {
		stranger := must(rsa.GenerateKey(rand.Reader, 2048))
		for what, c := range map[string]struct {
			change func(*attest.Evidence)
			want   string
		}{
			"no TD quote":    {func(e *attest.Evidence) { e.Platform.TDQuote = nil }, "TD quote parses"},
			"the quote":      {func(e *attest.Evidence) { e.Platform.TDQuote[48+130] ^= 1 }, "quoting enclave, chained"},
			"another report": {func(e *attest.Evidence) { e.Platform.TDQuote = must(f.quote([64]byte{1})) }, "REPORT_DATA covers the runtime data"},
			"runtime data": {func(e *attest.Evidence) {
				h := e.Platform.HCLReport
				copy(h[bytes.Index(h, []byte(`"vmUniqueId":"none"`))+14:], "nine")
			}, "REPORT_DATA covers the runtime data"},
			"called SEV-SNP inside": {func(e *attest.Evidence) { e.Platform.HCLReport[1224] = attest.HCLReportTypeSNP }, "HCL report: Intel TDX"},
			"another hash":          {func(e *attest.Evidence) { e.Platform.HCLReport[1228] = 2 }, "HCL report: Intel TDX"},
			"no HCL report":         {func(e *attest.Evidence) { e.Platform.HCLReport = nil }, "HCL report parses"},
			"a measurement":         {func(e *attest.Evidence) { e.Events[0].SHA256 = strings.Repeat("00", 32) }, "events replay to the quoted PCR 15"},
			"a PCR value":           {func(e *attest.Evidence) { e.PCRs["7"] = strings.Repeat("11", 32) }, "PCR values match"},
			"the TPM's signature":   {func(e *attest.Evidence) { e.Quote.Signature[20] ^= 1 }, "quote is signed by the attestation key"},
			"a key of one's own": {func(e *attest.Evidence) { // the TPM's words, signed again
				pub := attest.AKTemplate
				pub.Unique = tpm2.NewTPMUPublicID(tpm2.TPMAlgRSA, &tpm2.TPM2BPublicKeyRSA{Buffer: stranger.N.Bytes()})
				e.AK.Public = tpm2.Marshal(&pub)
				h := sha256.Sum256(e.Quote.Attest)
				e.Quote.Signature = tpm2.Marshal(&tpm2.TPMTSignature{SigAlg: tpm2.TPMAlgRSASSA, Signature: tpm2.NewTPMUSignature(tpm2.TPMAlgRSASSA,
					&tpm2.TPMSSignatureRSA{Hash: tpm2.TPMAlgSHA256, Sig: tpm2.TPM2BPublicKeyRSA{Buffer: must(rsa.SignPKCS1v15(nil, stranger, crypto.SHA256, h[:]))}})})
			}, "HCLAkPub is the key that signed the quote"},
		} {
			t.Run(what, func(t *testing.T) { onlyFail(t, Verify(change(c.change), exp), c.want) })
		}
	})
	t.Run("passed off as another platform", func(t *testing.T) {
		for _, p := range attest.Platforms {
			if p != ev.Platform.Type && Verify(change(func(e *attest.Evidence) { e.Platform.Type = p }), exp).OK() {
				t.Errorf("accepted as %s", p)
			}
		}
	})
	t.Run("a debug TD", func(t *testing.T) {
		f.mutate = func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.TdAttributes[0] |= 1 }
		defer func() { f.mutate = nil }()
		onlyFail(t, Verify(evidence(t, d, exp.Nonce, nil), exp), "TD attributes: debugging off")
	})
	t.Run("the paravisor is slow to make a new report", func(t *testing.T) {
		p.stale = 2
		nonce := []byte("a nonce right after another one")
		wantOK(t, Verify(evidence(t, d, nonce, nil), with(func(e *Expect) { e.Nonce = nonce })))
		if p.stale != 0 {
			t.Fatal("the older report was not read")
		}
	})
	t.Run("receipts, and another start", func(t *testing.T) {
		const request = `{"messages":[]}`
		signed := d.SignReceipt([]byte(unsigned("weights", request)))
		wantOK(t, VerifyReceipt(signed, []byte(request), ev, exp))
		d2 := p.open(t, "weights") // the PCR goes on from the first start's value
		ev2 := evidence(t, d2, exp.Nonce, nil)
		wantOK(t, Verify(ev2, exp))
		onlyFail(t, VerifyReceipt(signed, []byte(request), ev2, exp), "another start")
		onlyFail(t, VerifyReceipt(d2.SignReceipt([]byte(unsigned("weights", request))), nil, ev, exp), "another start")
		// the first start's PCR is gone: something extended it since
		mustFail(t, Verify(evidence(t, d, exp.Nonce, nil), exp), "events replay")
	})
	t.Run("another model", func(t *testing.T) {
		onlyFail(t, Verify(evidence(t, p.open(t, "weightz"), exp.Nonce, nil), exp), "is the manifest's model")
	})
	t.Run("the server does not start", func(t *testing.T) {
		opt := attest.Options{PCR: 15, Files: snpFiles(t, "weights")}
		for want, q := range map[string]func([]byte) ([]byte, error){
			"no quoting service": nil,
			"nobody there":       func([]byte) ([]byte, error) { return nil, errors.New("nobody there") },
			"other report data":  func([]byte) ([]byte, error) { return f.quote([64]byte{}) },
		} {
			opt.TDQuote = q
			if _, err := attest.Open(p, opt); err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("want %q, got %v", want, err)
			}
		}
		p.kind = 5 // Arm CCA, one day
		if _, err := attest.Open(p, opt); err == nil || !strings.Contains(err.Error(), "type 5") {
			t.Errorf("%v", err)
		}
	})
}

// The same paravisor on SEV-SNP: the shared part, with the other report.
func TestSimAzureSNP(t *testing.T) {
	signer, roots := testSigner(t)
	p := newParavisor(t, attest.HCLReportTypeSNP)
	p.report = (&fakeSNP{signer: signer}).quote
	d, err := attest.Open(p, attest.Options{PCR: 15, Files: snpFiles(t, "weights"), Arch: "amd64", PlatformCerts: func() (string, string, error) {
		return string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: signer.Vcek.Raw})), "", nil
	}})
	do(t, d, err)
	nonce := []byte(strings.Repeat("n", 32))
	exp := Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	ev := evidence(t, d, nonce, nil)
	wantOK(t, Verify(ev, exp))
	if ev.Platform.Type != "azure-sev-snp" || ev.Platform.TDQuote != nil || len(ev.Platform.HCLReport) < abi.ReportSize {
		t.Fatalf("evidence: %+v", ev.Platform)
	}
	e := exp
	e.TDXMeasurements = []string{tdxMRTD}
	onlyFail(t, Verify(ev, e), "not from a TDX guest")
	e = exp
	e.SNPMeasurements = []string{tdxRTMR}
	onlyFail(t, Verify(ev, e), "launch measurement")
}
