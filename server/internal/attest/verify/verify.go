package verify

// The client side: check evidence. Signatures are checked with crypto/rsa and
// crypto/ecdsa, certificates with crypto/x509 and
// go-sev-guest (AMD's chain: ARK -> ASK -> VCEK -> SNP report), TPM
// structures parsed with go-tpm.

import (
	"bytes"
	"crypto"
	"crypto/ecdsa"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/asn1"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/google/go-sev-guest/abi"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	snpverify "github.com/google/go-sev-guest/verify"
	"github.com/google/go-sev-guest/verify/trust"
	"github.com/google/go-tpm/tpm2"
	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/once"
)

// Expect is what the verifier holds the evidence to.
type Expect struct {
	Nonce []byte
	// AnyNonce: take the evidence with the nonce it was made for (Nonce is
	// not read). It then shows what was measured, not that it is fresh:
	// enough for a receipt (VerifyReceipt), not for a live server.
	AnyNonce bool
	// Receipt: SHA-256 of the receipt that the evidence has to be for
	// (attest.ReceiptBinding); empty: it has to be for the nonce alone. Set by
	// VerifyReceipt.
	Receipt []byte
	// Saved: the evidence was kept from an earlier check. One thing that fails
	// on a live server is then a warning: a platform report that was not made
	// for the nonce.
	Saved bool
	// Manifest: the build manifest (BUILD.JSON bytes) the client expects;
	// nil: the one in the evidence is used, which checks only that the
	// server measured what it serves.
	Manifest []byte
	// EngineSHA256, ServerSHA256: expected digests of /asm-llm and /server;
	// empty: compared with the manifest's reference engine where it names
	// the same platform, otherwise reported only.
	EngineSHA256 string
	ServerSHA256 string
	// ModelSHA256: the expected digest of the model file; empty: the
	// manifest's. A manifest that names no model (an image that fetches the
	// model at start) fails without it.
	ModelSHA256 string
	// FileSHA256: the same for the files beside the model, by the name of
	// their event (ple, draft, kev). A PLE table changes the answers, so one that
	// neither this nor the manifest names fails, as the model does.
	FileSHA256 map[string]string
	// Steer: the steering files that you expect. A model that is steered fails without its file here, and one that isn't
	// fails with one. On a server whose requests choose, every file that they can choose has to be here; for an answer
	// of such a server the one that it used.
	Steer      []SteerFile
	steerAlpha bool // a strength was asked for by itself, not taken from the file (ExpectAlpha)
	answer     bool // what is checked is one answer (VerifyReceipt)
	// SNPMeasurements: accepted SEV-SNP launch measurements (hex, 48
	// bytes). Empty: not pinned; on Azure it must then be one of SeenOnAzure,
	// elsewhere it is reported with a warning.
	SNPMeasurements []string
	// Platforms: the accepted Platform.Types, and no other. Empty: the
	// confidential VMs. nitrotpm and google-vtpm, which the cloud vouches for
	// and no CPU vendor, pass only when they are named here.
	Platforms []string
	// PCRs: pinned values of quoted PCRs (index -> hex).
	PCRs map[int]string
	// PCRBases: accepted values (hex) of the measurement PCR before the server's first
	// measurement. Empty: zero, or what the server has measured itself (attest.StartEvent).
	PCRBases []string
	// NeedGPU: the evidence has to have the report of an NVIDIA GPU, beside what the platform signs.
	NeedGPU bool
	// AllowNoPlatform: accept evidence without a platform report (a TPM
	// simulator); such evidence proves nothing about the hardware.
	AllowNoPlatform bool
	// FetchCerts: let go-sev-guest fetch a missing VCEK from AMD's KDS.
	FetchCerts bool
	// AMDRevocation: AMD's revocation list for the chip's product line, DER
	// (FetchAMDRevocation); nil: not checked, and a warning says so.
	AMDRevocation []byte
	// GPUReference: NVIDIA's reference values and revocation answers for the
	// GPU's report; nil: not compared, and warnings say so.
	GPUReference GPUReference
	// TLSKey: TLSKeyDigest (hex) of the certificate the client's TLS
	// connection to the server was made with; the measured tls event must
	// equal it. Empty: the tls event, if any, is reported only.
	TLSKey string
	// MachineID: the machine it has to be, by the cloud's own name for it, which has to
	// come from the cloud and not from the server: on Azure the VM's id (vmId), on AWS
	// (nitrotpm) the instance's, on Google Cloud's TDX PROJECTNUMBER/ZONE/INSTANCEID.
	MachineID string
	// MachineSecret: what whoever started the machine gave it (attest.MachineBinding).
	MachineSecret []byte
	// ImageDigests: accepted Authenticode digests (hex) of the bare-metal
	// image's BOOTX64.EFI (ImageDigestsFile): SHA-256s, checked against PCR 4's
	// boot application events, and on platform tdx SHA-384s, against RTMR1's.
	// Empty: reported with a warning.
	ImageDigests []string
	// ConfigSHA256: expected SHA-256 of the bare-metal image's LLM.CFG;
	// empty: reported only.
	ConfigSHA256 string
	// ImageHTTPS: whether that image measures the key of its HTTPS (HasHTTPS); nil: not known.
	ImageHTTPS *bool
	// Now: time for certificate validity; zero: now.
	Now     time.Time
	tdxPins // the same for Intel TDX (tdx.go)
	// roots replaces AMD's roots (tests with a test-only signer).
	roots map[string][]*trust.AMDRootCerts
	// nitroRoots replaces AWS's Nitro root (tests).
	nitroRoots *x509.CertPool
	// googleRoots replaces Google's root (tests).
	googleRoots *x509.CertPool
	// nvidiaRoots replaces NVIDIA's device root (tests).
	nvidiaRoots *x509.CertPool
}

// fresh is what a report over the nonce is.
func (e *Expect) fresh() string {
	if e.AnyNonce {
		return "for that nonce"
	}
	return "fresh"
}

// Check is one line of the verdict.
type Check struct {
	Status string `json:"status"` // ok, FAIL, warn, info
	What   string `json:"what"`
}

// Result of Verify.
type Result struct {
	Checks      []Check
	PCRValue    []byte
	ModelSHA256 string
	machine     string // as the signed part of the evidence names it: checkMachine
	named       bool   // the names of the measurements are measured too: checkStart
	gpuJudged   bool   // whether the GPU's report is this machine's has been checked: checkSigned, checkGPUSession
}

// OK: no check failed.
func (r *Result) OK() bool {
	for _, c := range r.Checks {
		if c.Status == "FAIL" {
			return false
		}
	}
	return true
}

func (r *Result) add(ok bool, format string, a ...any) bool {
	s := "ok"
	if !ok {
		s = "FAIL"
	}
	r.Checks = append(r.Checks, Check{s, fmt.Sprintf(format, a...)})
	return ok
}

func (r *Result) note(status, format string, a ...any) {
	r.Checks = append(r.Checks, Check{status, fmt.Sprintf(format, a...)})
}

// VerifySignature checks a TPMT_SIGNATURE (RSASSA or ECDSA, SHA-256) by the
// key whose public area is pub over msg.
func VerifySignature(pub *tpm2.TPMTPublic, msg, sigWire []byte) error {
	sig, err := tpm2.Unmarshal[tpm2.TPMTSignature](sigWire)
	if err != nil {
		return fmt.Errorf("signature: %v", err)
	}
	key, err := tpm2.Pub(*pub)
	if err != nil {
		return err
	}
	h := sha256.Sum256(msg)
	switch k := key.(type) {
	case *rsa.PublicKey:
		s, err := sig.Signature.RSASSA()
		if err != nil {
			return fmt.Errorf("signature is not RSASSA: %v", err)
		}
		if s.Hash != tpm2.TPMAlgSHA256 {
			return errors.New("signature hash is not SHA-256")
		}
		return rsa.VerifyPKCS1v15(k, crypto.SHA256, h[:], s.Sig.Buffer)
	case *ecdsa.PublicKey:
		s, err := sig.Signature.ECDSA()
		if err != nil {
			return fmt.Errorf("signature is not ECDSA: %v", err)
		}
		if s.Hash != tpm2.TPMAlgSHA256 {
			return errors.New("signature hash is not SHA-256")
		}
		if !ecdsa.Verify(k, h[:], new(big.Int).SetBytes(s.SignatureR.Buffer), new(big.Int).SetBytes(s.SignatureS.Buffer)) {
			return errors.New("ECDSA signature does not verify")
		}
		return nil
	}
	return fmt.Errorf("unsupported key type %T", key)
}

func selectedPCRs(sel tpm2.TPMLPCRSelection) ([]int, error) {
	if len(sel.PCRSelections) != 1 || sel.PCRSelections[0].Hash != tpm2.TPMAlgSHA256 {
		return nil, errors.New("quote does not select one SHA-256 bank")
	}
	var out []int
	for i, b := range sel.PCRSelections[0].PCRSelect {
		for bit := 0; bit < 8; bit++ {
			if b&(1<<bit) != 0 {
				out = append(out, i*8+bit)
			}
		}
	}
	return out, nil
}

func pemBlocks(s string) []*x509.Certificate {
	var out []*x509.Certificate
	rest := []byte(s)
	for {
		var b *pem.Block
		b, rest = pem.Decode(rest)
		if b == nil {
			return out
		}
		if c, err := x509.ParseCertificate(b.Bytes); err == nil {
			out = append(out, c)
		}
	}
}

// Verify checks evidence against exp. Every check is listed in the result;
// OK() is false if any failed.
func Verify(ev *attest.Evidence, exp Expect) *Result {
	r := verifyMachine(ev, exp)
	if ev.GPU == nil && ev.Platform != nil && ev.Platform.Type == attest.PlatformGoogleVTPM {
		r.add(false, "GPU report present (google-vtpm claims a genuine GPU)")
	} else if ev.GPU == nil && exp.NeedGPU {
		r.add(false, "GPU report present (--need-gpu): the evidence has none")
	}
	verifyGPU(r, ev, exp)
	if ev.GPU != nil && !r.gpuJudged { // on whatever platform, also one that comes later
		r.add(false, "the GPU's report is this machine's: nothing that the machine had signed names it.  A server up to v0.9.3 made this evidence, "+
			"or somebody added the report, which the owner of any such GPU can get.  So this proves nothing about the machine's GPU")
	}
	checkMachine(r, ev, exp)
	return r
}

// verifyMachine: all but the GPU report.
func verifyMachine(ev *attest.Evidence, exp Expect) *Result {
	r := &Result{}
	if !r.add(ev.Schema == attest.Schema, "schema %s", ev.Schema) {
		return r
	}
	if exp.AnyNonce {
		n, err := hex.DecodeString(ev.Nonce)
		if !r.add(err == nil, "nonce %s: the evidence's own (it says what was measured, not when)", short(ev.Nonce)) {
			return r
		}
		exp.Nonce = n
	} else {
		r.add(ev.Nonce == hex.EncodeToString(exp.Nonce), "nonce is ours")
	}
	if n := len(exp.Nonce); n < attest.MinNonce || n > attest.MaxNonce {
		r.add(false, "nonce of %d to %d bytes: it has %d", attest.MinNonce, attest.MaxNonce, n)
		return r
	}
	if len(exp.PCRBases) > 0 {
		r.add(slices.ContainsFunc(exp.PCRBases, func(b string) bool { return strings.EqualFold(b, ev.PCRBase) }),
			"the value before the measurements, %s, is an accepted one", short(ev.PCRBase))
	}
	accepted := checkPlatform(r, ev, exp)
	// nobody signs the kind, and it decides what is compared (nitrotpm: verifyNitroTPM)
	bare := ev.Kind == attest.KindBareMetal && (ev.Platform == nil || ev.Platform.Type != "sev-snp")
	if ev.Kind != "" && !bare {
		r.add(false, "evidence of kind %q, which there is not on this platform", ev.Kind)
	}
	if !forReceipt(r, ev, bare, exp) {
		return r
	}
	if ev.Platform != nil && ev.Platform.Type == attest.PlatformTDX {
		verifyTDX(r, ev, bare, exp)
		return r
	}
	if !ev.Platform.HasTDQuote() && (len(exp.TDXMeasurements) > 0 || len(exp.RTMRs) > 0) {
		r.add(false, "TDX values pinned, but the evidence is not from a TDX guest")
	}
	if ev.Platform != nil && ev.Platform.Type == attest.PlatformNitroTPM {
		verifyNitroTPM(r, ev, exp, accepted)
		return r
	}
	if ev.Platform != nil && ev.Platform.Type == "sev-snp" {
		verifySNP(r, ev, exp)
		return r
	}
	if !r.add(ev.AK != nil && ev.Quote != nil, "TPM quote and attestation key present") {
		return r
	}
	akPub, err := tpm2.Unmarshal[tpm2.TPMTPublic](ev.AK.Public)
	if !r.add(err == nil, "attestation key public area parses") {
		return r
	}
	r.add(akPub.ObjectAttributes.Restricted && akPub.ObjectAttributes.SignEncrypt && akPub.ObjectAttributes.FixedTPM,
		"attestation key: by its description in the evidence, which nobody signed, a restricted signing key that cannot leave its TPM")

	// 1. The quote: signed by the AK over our nonce, covering the PCRs given.
	qa, err := tpm2.Unmarshal[tpm2.TPMSAttest](ev.Quote.Attest)
	if !r.add(err == nil && qa.Type == tpm2.TPMSTAttestQuote, "TPM quote parses (type quote)") {
		return r
	}
	// go-tpm reads this word and doesn't compare it.  A TPM signs with the same key what a program gave it, but never with this in front
	r.add(qa.Magic.Check() == nil, "the quote is one that the TPM made itself (TPM_GENERATED), not a text that it was given to sign")
	r.add(VerifySignature(akPub, ev.Quote.Attest, ev.Quote.Signature) == nil, "quote is signed by the attestation key")
	checkSigned(r, qa.ExtraData.Buffer, ev, exp, "quote covers %s")
	qi, err := qa.Attested.Quote()
	var sel []int
	if err == nil {
		sel, err = selectedPCRs(qi.PCRSelect)
	}
	if !r.add(err == nil, "quote selects SHA-256 PCRs %v", sel) {
		return r
	}
	h := sha256.New()
	haveTIE := false
	for _, p := range sel {
		v, err := hex.DecodeString(ev.PCRs[strconv.Itoa(p)])
		if err != nil || len(v) != sha256.Size {
			r.add(false, "PCR %d value given", p)
			return r
		}
		h.Write(v)
		haveTIE = haveTIE || p == ev.PCR
	}
	r.add(bytes.Equal(h.Sum(nil), qi.PCRDigest.Buffer), "PCR values match the quoted digest")
	if !r.add(haveTIE, "quote includes the measurement PCR %d", ev.PCR) {
		return r
	}
	for p, want := range exp.PCRs {
		if !slices.Contains(sel, p) { // a value served beside the quote is nobody's word
			r.add(false, "PCR %d pinned, but the quote does not cover it", p)
			continue
		}
		r.add(strings.EqualFold(ev.PCRs[strconv.Itoa(p)], want), "PCR %d equals the pinned value", p)
	}

	// 2. TIE's measurements: the events replayed onto the base give the
	// quoted PCR value, so they were the last things extended into it.
	value, _ := hex.DecodeString(ev.PCRs[strconv.Itoa(ev.PCR)])
	r.PCRValue = value
	base, err := hex.DecodeString(ev.PCRBase)
	if bare {
		// measured into a PCR that is zero at boot: no base to take on trust
		r.add(err == nil && bytes.Equal(base, make([]byte, sha256.Size)), "measurements start from zero")
		err := attest.CheckBareMetalEvents(ev.Events)
		if ev.Platform != nil && ev.Platform.Type == attest.PlatformGoogleVTPM { // with a GPU in confidential mode
			err = attest.CheckGPUSessionEvents(ev.Events) // the replay below holds their number to the PCR
		}
		r.events(err, ev.Events)
	} else {
		r.add(ev.PCR >= 8 && ev.PCR <= 15, "PCR %d is one software cannot reset", ev.PCR)
		r.events(attest.CheckEventNames(ev.Events), ev.Events)
		checkStart(r, ev, exp, sha256.Size)
	}
	replayed, err := attest.Replay(base, ev.Events)
	r.add(err == nil && bytes.Equal(replayed, value), "events replay to the quoted PCR %d value", ev.PCR)
	for _, e := range ev.Events {
		if e.Name == "model" {
			r.ModelSHA256 = e.SHA256
		}
	}

	// 3. The platform: AMD's or Intel's signature over a report that covers the AK.
	if ev.Platform != nil && ev.Platform.Type == attest.PlatformGoogleVTPM {
		verifyGoogle(r, ev, akPub, sel, bare, exp)
	} else {
		verifyPlatform(r, ev, akPub, exp)
	}
	if bare {
		verifyBareMetal(r, ev, sel, exp)
	} else {
		if len(exp.ImageDigests) > 0 || exp.ConfigSHA256 != "" {
			r.add(false, "boot image or LLM.CFG pinned, but the evidence is not from the bare-metal image")
		}
		checkSystem(r, ev, exp, func(p int) string {
			if !slices.Contains(sel, p) {
				return ""
			}
			return ev.PCRs[strconv.Itoa(p)]
		})
	}

	// 4. What was measured against what the client expects.
	verifyExpectations(r, ev, exp)
	return r
}

// forReceipt: evidence for a receipt is taken for that receipt and nothing
// else, and evidence for a nonce alone never for a receipt. What the evidence says of
// itself only makes the message; the hardware's signature is over signed().
func forReceipt(r *Result, ev *attest.Evidence, bare bool, exp Expect) bool {
	switch {
	case ev.Receipt == "" && len(exp.Receipt) == 0:
		return true
	case !bare:
		return r.add(false, "evidence for a receipt: only the no-OS image gives that")
	case len(exp.Receipt) == 0:
		return r.add(false, "evidence for the nonce alone: this was made for a receipt too, %s (check it with the receipt)", short(ev.Receipt))
	case ev.Receipt == "":
		return r.add(false, "evidence for the receipt: this was made for a nonce alone, so nothing ties the receipt to the server")
	}
	return r.add(ev.Receipt == hex.EncodeToString(exp.Receipt), "evidence for this receipt, %s: it says %s", short(hex.EncodeToString(exp.Receipt)), short(ev.Receipt))
}

// signed is what the hardware has signed for the nonce, and for the receipt when there is one.
func (e *Expect) signed() ([]byte, string) { // (but for a GPU's report: checkSigned)
	if len(e.Receipt) == sha256.Size {
		return attest.ReceiptBinding(e.Nonce, [sha256.Size]byte(e.Receipt)), "the hash of the nonce and the receipt"
	}
	return attest.QualifyingData(e.Nonce), "SHA-256(nonce)"
}

// events: the measurements are the ones that belong there (err nil). One that this tie has
// never heard of may be a newer release's, and that isn't said like a forgery; it fails all the same.
func (r *Result) events(err error, ev []attest.Event) {
	var unknown []string
	for _, e := range ev {
		if !attest.KnownEvent(e.Name) {
			unknown = append(unknown, strconv.Quote(e.Name))
		}
	}
	if err != nil && len(unknown) > 0 {
		r.add(false, "events: this version of tie doesn't know %s, so it can't check this evidence.  Update tie to the server's release or a newer one, and check again",
			strings.Join(unknown, ", "))
		return
	}
	r.add(err == nil, "events: %s", eventNames(ev))
}

func eventNames(ev []attest.Event) string {
	n := make([]string, len(ev))
	for i, e := range ev {
		n[i] = e.Name
	}
	return strings.Join(n, ", ")
}

func verifyPlatform(r *Result, ev *attest.Evidence, akPub *tpm2.TPMTPublic, exp Expect) {
	if ev.Platform == nil {
		if len(exp.SNPMeasurements) > 0 {
			r.add(false, "launch measurement pinned, but the evidence has no platform report")
		}
		if exp.AllowNoPlatform {
			r.note("warn", "no platform report: the attestation key is not tied to confidential-computing hardware")
		} else {
			r.add(false, "platform report present (an attestation key not tied to hardware proves nothing)")
		}
		return
	}
	tdx := ev.Platform.Type == attest.PlatformAzureTDX
	if !r.add(tdx || ev.Platform.Type == attest.PlatformAzureSNP, "platform %s", ev.Platform.Type) {
		return
	}
	hcl, err := attest.ParseHCLReport(ev.Platform.HCLReport)
	if !r.add(err == nil, "HCL report parses") {
		return
	}
	var reportData []byte
	if tdx {
		if len(exp.SNPMeasurements) > 0 {
			r.add(false, "SEV-SNP launch measurement pinned, but the evidence is from an Intel TDX guest (pin with --tdx-measurement)")
		}
		r.add(hcl.ReportType == attest.HCLReportTypeTDX && hcl.HashType == attest.HCLHashSHA256, "HCL report: Intel TDX, REPORT_DATA = SHA-256(runtime data)")
		// the TD report in the HCL report is not looked at: nobody signed it.
		// The quote is the same report, signed.
		if td := verifyTDQuote(r, ev.Platform, false, exp); td != nil {
			reportData = td.GetReportData()
		}
	} else {
		r.add(hcl.ReportType == attest.HCLReportTypeSNP && hcl.HashType == attest.HCLHashSHA256, "HCL report: SEV-SNP, REPORT_DATA = SHA-256(runtime data)")
		reportData = verifyAzureSNP(r, ev, hcl, exp)
	}
	if reportData == nil {
		return
	}
	rd := sha256.Sum256(hcl.RuntimeData)
	r.add(bytes.HasPrefix(reportData, rd[:]), "REPORT_DATA covers the runtime data")
	verifyRuntimeData(r, ev, hcl.RuntimeData, akPub, exp)
}

// verifyAzureSNP checks the SNP report in an HCL report and returns its
// REPORT_DATA, nil if it does not parse.
func verifyAzureSNP(r *Result, ev *attest.Evidence, hcl *attest.HCLReport, exp Expect) []byte {
	rep, err := abi.ReportToProto(hcl.HWReport)
	if !r.add(err == nil, "SEV-SNP report parses") {
		return nil
	}
	chain := &spb.CertificateChain{}
	if c := pemBlocks(ev.Platform.VCEK); len(c) == 1 {
		chain.VcekCert = c[0].Raw
	}
	for _, c := range pemBlocks(ev.Platform.Chain) {
		if strings.HasPrefix(c.Subject.CommonName, "ARK-") {
			chain.ArkCert = c.Raw
		} else {
			chain.AskCert = c.Raw
		}
	}
	err = snpverify.SnpAttestation(&spb.Attestation{Report: rep, CertificateChain: chain}, snpOptions(exp))
	r.add(err == nil, "SEV-SNP report signed by the chip's VCEK, chained to AMD's root%s", errSuffix(err))
	checkSNPPolicy(r, rep.GetPolicy())
	checkAMD(r, rep, chain.VcekCert, abi.VcekReportSigner, exp)
	r.add(rep.GetVmpl() == 0, "report from VMPL0 (the paravisor), VMPL %d", rep.GetVmpl())
	checkLaunch(r, ev.Platform.Type, hex.EncodeToString(rep.GetMeasurement()), exp.SNPMeasurements, false)
	return rep.GetReportData()
}

// verifyRuntimeData: what Azure's paravisor says in the runtime data, which
// the hardware's report covers: the vTPM's attestation key and the nonce.
func verifyRuntimeData(r *Result, ev *attest.Evidence, runtimeData []byte, akPub *tpm2.TPMTPublic, exp Expect) {
	var rt attest.RuntimeData
	if !r.add(once.Unmarshal(runtimeData, &rt) == nil, "runtime data parses") {
		return
	}
	akKey, _ := tpm2.Pub(*akPub)
	akRSA, _ := akKey.(*rsa.PublicKey)
	match := false
	for _, k := range rt.Keys {
		if k.Kid != "HCLAkPub" || k.Kty != "RSA" || akRSA == nil {
			continue
		}
		n, err1 := base64.RawURLEncoding.DecodeString(strings.TrimRight(k.N, "="))
		e, err2 := base64.RawURLEncoding.DecodeString(strings.TrimRight(k.E, "="))
		if err1 == nil && err2 == nil {
			match = new(big.Int).SetBytes(n).Cmp(akRSA.N) == 0 && new(big.Int).SetBytes(e).Int64() == int64(akRSA.E)
		}
	}
	r.add(match, "runtime data's HCLAkPub is the key that signed the quote")
	r.machine, _ = rt.VMConfiguration["vmUniqueId"].(string)
	if len(rt.VMConfiguration) > 0 {
		keys := make([]string, 0, len(rt.VMConfiguration))
		for k := range rt.VMConfiguration {
			if k != "vmUniqueId" && k != "root-cert-thumbprint" {
				keys = append(keys, fmt.Sprintf("%s=%v", k, rt.VMConfiguration[k]))
			}
		}
		sort.Strings(keys)
		r.note("info", "VM configuration (from the paravisor): %s", strings.Join(keys, " "))
	}
	want := hex.EncodeToString(attest.UserData(exp.Nonce))
	ok := strings.EqualFold(rt.UserData, want) && (ev.Platform.UserData == "" || strings.EqualFold(ev.Platform.UserData, want))
	if !ok && ev.Platform.UserData == "" && (exp.Saved || exp.AnyNonce) {
		r.note("warn", "platform report NOT made for this nonce: only the TPM's quote was. The firmware and launch measurement above are "+
			"those of some earlier time, which nothing here gives; a live server is refused for this")
	} else {
		r.add(ok, "platform report is %s: its user data is SHA-256(nonce)", exp.fresh())
	}
	if len(ev.AK.Cert) > 0 {
		var der asn1.RawValue
		if _, err := asn1.Unmarshal(ev.AK.Cert, &der); err != nil {
			der.FullBytes = ev.AK.Cert
		}
		if c, err := x509.ParseCertificate(der.FullBytes); err == nil {
			same := false
			if p, ok := c.PublicKey.(*rsa.PublicKey); ok && akRSA != nil {
				same = p.Equal(akRSA)
			}
			r.note("info", "AK certificate from %q (subject %q), same key: %v (issuer not checked)",
				c.Issuer.CommonName, c.Subject.CommonName, same)
		}
	}
}

func errSuffix(err error) string {
	if err == nil {
		return ""
	}
	return ": " + err.Error()
}

// measuredManifest is what the check reads of BUILD.JSON.
type measuredManifest struct {
	Engine struct {
		Version string            `json:"version"`
		Own     map[string]string `json:"own"`
	} `json:"engine"`
	Model struct {
		SHA256 string `json:"sha256"`
		Arch   string `json:"arch"`
		PLE    struct {
			SHA256 string `json:"sha256"`
		} `json:"ple"`
		MTP struct {
			SHA256 string `json:"sha256"`
		} `json:"mtp"`
	} `json:"model"`
	GPU struct {
		Family   string `json:"family"`
		Program  string `json:"program_sha256"` // a GPU container's engine
		Firmware struct {
			SHA256 string `json:"sha256"`
		} `json:"firmware"`
	} `json:"gpu"`
	Reference struct {
		Platform     string `json:"platform"`
		EngineSHA256 string `json:"engine_sha256"`
	} `json:"reference"`
}

// onlyConfidential begins the family of an engine that takes no GPU but one in confidential mode (scripts/gpu/cc.sh).
const onlyConfidential = "nvidia-cc"

func verifyExpectations(r *Result, ev *attest.Evidence, exp Expect) {
	events := map[string]attest.Event{}
	nothing := sha256.Sum256(nil)
	for _, e := range ev.Events {
		events[e.Name] = e
		if e.Absent && !strings.EqualFold(e.SHA256, hex.EncodeToString(nothing[:])) {
			r.add(false, "measured %s is said to be absent, but %s is the SHA-256 of something", e.Name, short(e.SHA256)) // nobody signs the word
		}
	}
	hasNone := strings.EqualFold(events["manifest"].SHA256, hex.EncodeToString(nothing[:]))
	man, src := exp.Manifest, "the given manifest"
	if man == nil {
		man, src = ev.Build, "the served manifest"
		if man != nil {
			r.note("warn", "the build manifest is the server's own: what follows shows which model it measured, not that it is the one you expect (--manifest)")
		}
	}
	var m measuredManifest
	if man == nil {
		if !hasNone {
			r.add(false, "build manifest present: the server measured one, sha256 %s, and it is not in the evidence, so nothing here is compared with it (--manifest)", orNone(events["manifest"].SHA256))
		} else if exp.ModelSHA256 == "" {
			r.add(false, "the server has no build manifest: measured model %s is compared with nothing (--model-sha256)", events["model"].SHA256)
		}
	} else {
		ms := sha256.Sum256(man)
		r.add(!events["manifest"].Absent && events["manifest"].SHA256 == hex.EncodeToString(ms[:]),
			"measured build manifest is %s", src)
		if r.add(once.Unmarshal(man, &m) == nil, "build manifest parses") {
			for _, own := range OwnPrograms(m.Engine.Version, m.Engine.Own) {
				r.note("warn", "%s", own)
			}
			if m.Model.SHA256 != "" {
				r.add(events["model"].SHA256 == m.Model.SHA256,
					"measured model %s is the manifest's model %s", short(events["model"].SHA256), short(m.Model.SHA256))
			} else if exp.ModelSHA256 == "" {
				r.add(false, "the build manifest names no model: measured model %s is compared with nothing (--model-sha256)", events["model"].SHA256)
			}
			if ple := events["ple"]; m.Model.PLE.SHA256 != "" {
				r.add(ple.SHA256 == m.Model.PLE.SHA256, "measured PLE table %s is the manifest's %s", orNone(ple.SHA256), short(m.Model.PLE.SHA256))
			}
			if mtp, has := events["mtp"]; !has && m.Model.MTP.SHA256 != "" { // (an image that downloads it starts without where it can't be had)
				r.note("info", "the manifest's guessing layer %s isn't measured: the server started without it, which changes no answer", short(m.Model.MTP.SHA256))
			} else if has && m.Model.MTP.SHA256 != "" {
				r.add(mtp.SHA256 == m.Model.MTP.SHA256, "measured guessing layer %s is the manifest's %s", orNone(mtp.SHA256), short(m.Model.MTP.SHA256))
			}
			if fw, has := events["firmware"]; has && m.GPU.Firmware.SHA256 != "" {
				r.add(fw.SHA256 == m.GPU.Firmware.SHA256, "measured GPU firmware %s is the manifest's %s", short(fw.SHA256), short(m.GPU.Firmware.SHA256))
			} else if has && !fw.Absent {
				r.add(false, "the build manifest names no GPU firmware: the measured one, %s, is compared with nothing", fw.SHA256)
			} else if !has && m.GPU.Firmware.SHA256 != "" && ev.Kind == attest.KindBareMetal {
				r.add(false, "the build manifest is a GPU image's: it names GPU firmware, and this image measured none")
			}
			if ev.Kind != attest.KindBareMetal && m.GPU.Program != "" && ev.GPU == nil && strings.HasPrefix(m.GPU.Family, onlyConfidential) {
				r.add(false, "GPU report present: the engine is one for a GPU in confidential mode alone, and the evidence has none")
			} else if ev.Kind != attest.KindBareMetal && m.GPU.Program != "" && ev.GPU == nil { // whatever is pinned, on whatever platform
				r.note("warn", "the model runs on a GPU, and nothing here says that it is a genuine one, in confidential mode, or what else is on it")
			}
			if ev.Kind != attest.KindBareMetal && exp.EngineSHA256 == "" {
				if arch, sure := r.arch(ev); m.GPU.Program != "" {
					r.add(events["engine"].SHA256 == m.GPU.Program, "measured engine is the manifest's program for the GPU")
				} else if m.Reference.EngineSHA256 == "" {
					r.note("warn", "measured engine NOT compared: the manifest has no digest of one (--engine-sha256)")
				} else if m.Reference.Platform == "linux/"+arch {
					r.add(events["engine"].SHA256 == m.Reference.EngineSHA256, "measured engine is the one the manifest's reference was recorded with")
				} else if sure {
					r.note("warn", "measured engine NOT compared: the manifest's is for %s, this machine is linux/%s (--engine-sha256)", m.Reference.Platform, arch)
				} else {
					r.add(false, "measured engine compared: the manifest's is for %s, and the server says it is linux/%s, which nobody signed (--engine-sha256)", m.Reference.Platform, arch)
				}
			}
		}
	}
	if ple, has := events["ple"]; has && m.Model.PLE.SHA256 == "" && exp.FileSHA256["ple"] == "" {
		r.add(false, "the build manifest names no PLE table: the measured one, %s, is compared with nothing (--ple-sha256)", ple.SHA256)
	}
	if ev.Kind != attest.KindBareMetal && exp.ServerSHA256 == "" {
		r.note("warn", "measured server %s NOT compared with anything: it is the program that answers, and what it measured is its word (--server-sha256)", short(events["server"].SHA256))
	}
	if exp.ModelSHA256 != "" {
		r.add(strings.EqualFold(events["model"].SHA256, exp.ModelSHA256), "measured model is the expected one")
	}
	for _, f := range []struct{ name, what string }{{"ple", "PLE table"}, {"mtp", "guessing layer"}, {"draft", "draft model"}, {"kev", "Kev head"}} {
		e, has := events[f.name]
		if want := exp.FileSHA256[f.name]; want != "" {
			r.add(has && strings.EqualFold(e.SHA256, want), "measured %s %s is the expected one", f.what, orNone(e.SHA256))
		} else if has && f.name != "ple" && (f.name != "mtp" || m.Model.MTP.SHA256 == "") {
			r.note("warn", "measured %s %s NOT compared with anything (--%s-sha256)", f.what, short(e.SHA256), f.name)
		}
	}
	checkSteering(r, ev, exp)
	if fw, has := events["firmware"]; has && !fw.Absent && man == nil {
		r.add(false, "measured GPU firmware %s is compared with nothing (--manifest)", short(fw.SHA256))
	}
	if exp.EngineSHA256 != "" {
		r.add(strings.EqualFold(events["engine"].SHA256, exp.EngineSHA256), "measured engine is the expected one")
	}
	if exp.ServerSHA256 != "" {
		r.add(strings.EqualFold(events["server"].SHA256, exp.ServerSHA256), "measured server is the expected one")
	}
	if exp.TLSKey != "" {
		e, ok := events["tls"]
		r.add(ok && strings.EqualFold(e.SHA256, exp.TLSKey),
			"measured TLS key is the one this connection was made with (%s)", short(exp.TLSKey))
	}
	checkRoles(r, ev, m, exp)
	names := make([]string, 0, len(events))
	for n := range events {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		path := events[n].Path
		if path != "" {
			path = " (" + path + " by the server's word)"
		}
		r.note("info", "measured %-8s %s%s", n, events[n].SHA256, path)
	}
}

// arch is the architecture the evidence is from. The hardware of a
// confidential VM says so itself: SEV-SNP and TDX are x86-64. Elsewhere the server
// says it, and has measured that it did (attest.StartEvent), or sure is false.
func (r *Result) arch(ev *attest.Evidence) (arch string, sure bool) {
	if ev.Platform != nil && ev.Platform.Type != attest.PlatformNitroTPM {
		return "amd64", true
	}
	return ev.Arch, r.named
}

func orNone(h string) string {
	if h == "" {
		return "(there is none)"
	}
	return short(h)
}

func short(h string) string {
	if len(h) > 16 {
		return h[:16] + "…"
	}
	return h
}
