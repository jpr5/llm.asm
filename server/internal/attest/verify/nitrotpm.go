package verify

// Evidence from an AWS instance's NitroTPM (platform "nitrotpm"): an
// attestation document, COSE_Sign1 over CBOR, that the Nitro hypervisor signs
// under AWS's Nitro root. The signature is checked with crypto/ecdsa, the
// certificates with crypto/x509 against the root below; CBOR is read by
// fxamacker/cbor. What it proves is AWS's word, not a CPU vendor's.

import (
	"bytes"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha512"
	"crypto/x509"
	"encoding/hex"
	"errors"
	"fmt"
	"math/big"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/attest"
)

// NitroRootPEM is AWS's root for attestation documents,
// AWS_NitroEnclaves_Root-G1 (CN=aws.nitro-enclaves, valid to 2049-10-28).
// AWS publishes its SHA-256 fingerprint, NitroRootSHA256, in the EC2 user
// guide, "Validate a NitroTPM Attestation Document"; a test compares them.
const (
	NitroRootSHA256 = "641a0321a3e244efe456463195d606317ed7cdcc3c1756e09893f3c68f79bb5b"
	NitroRootPEM    = `-----BEGIN CERTIFICATE-----
MIICETCCAZagAwIBAgIRAPkxdWgbkK/hHUbMtOTn+FYwCgYIKoZIzj0EAwMwSTEL
MAkGA1UEBhMCVVMxDzANBgNVBAoMBkFtYXpvbjEMMAoGA1UECwwDQVdTMRswGQYD
VQQDDBJhd3Mubml0cm8tZW5jbGF2ZXMwHhcNMTkxMDI4MTMyODA1WhcNNDkxMDI4
MTQyODA1WjBJMQswCQYDVQQGEwJVUzEPMA0GA1UECgwGQW1hem9uMQwwCgYDVQQL
DANBV1MxGzAZBgNVBAMMEmF3cy5uaXRyby1lbmNsYXZlczB2MBAGByqGSM49AgEG
BSuBBAAiA2IABPwCVOumCMHzaHDimtqQvkY4MpJzbolL//Zy2YlES1BR5TSksfbb
48C8WBoyt7F2Bw7eEtaaP+ohG2bnUs990d0JX28TcPQXCEPZ3BABIeTPYwEoCWZE
h8l5YoQwTcU/9KNCMEAwDwYDVR0TAQH/BAUwAwEB/zAdBgNVHQ4EFgQUkCW1DdkF
R+eWw5b6cp3PmanfS5YwDgYDVR0PAQH/BAQDAgGGMAoGCCqGSM49BAMDA2kAMGYC
MQCjfy+Rocm9Xue4YnwWmNJVA44fA0P5W2OpYow9OYCVRaEevL8uO1XYru5xtMPW
rfMCMQCi85sWBbJwKKXdS6BptQFuZbT73o/gBh1qUxl/nNr12UO8Yfwr6wPLb+6N
IwLz3/Y=
-----END CERTIFICATE-----
`
)

const coseES384 = -35 // ECDSA with SHA-384 (RFC 9053)

// (a variable for the test in nitroroot_tpmsim.go)
var nitroRoots = func() *x509.CertPool {
	p := x509.NewCertPool()
	p.AppendCertsFromPEM([]byte(NitroRootPEM))
	return p
}

// nitroChain: the signing certificate chains to roots at the given time.
// The bundle's certificates only fill the chain; its root is not trusted.
func nitroChain(doc *attest.NitroDocument, roots *x509.CertPool, at time.Time) (*x509.Certificate, error) {
	leaf, err := x509.ParseCertificate(doc.Certificate)
	if err != nil {
		return nil, err
	}
	inter := x509.NewCertPool()
	for _, b := range doc.CABundle {
		c, err := x509.ParseCertificate(b)
		if err != nil {
			return nil, fmt.Errorf("CA bundle: %v", err)
		}
		inter.AddCert(c)
	}
	_, err = leaf.Verify(x509.VerifyOptions{Roots: roots, Intermediates: inter, CurrentTime: at,
		KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageAny}})
	return leaf, err
}

// nitroSignature: the document is signed by the certificate's key.
func nitroSignature(s *attest.NitroSign1, leaf *x509.Certificate) error {
	alg, err := s.Algorithm()
	if err != nil {
		return err
	}
	if alg != coseES384 {
		return fmt.Errorf("COSE algorithm %d, want %d (ES384)", alg, coseES384)
	}
	key, ok := leaf.PublicKey.(*ecdsa.PublicKey)
	if !ok || key.Curve != elliptic.P384() {
		return errors.New("the signing certificate's key is not on P-384")
	}
	if len(s.Signature) != 96 {
		return fmt.Errorf("a signature of %d bytes, want 96", len(s.Signature))
	}
	msg, err := s.Signed()
	if err != nil {
		return err
	}
	h := sha512.Sum384(msg)
	if !ecdsa.Verify(key, h[:], new(big.Int).SetBytes(s.Signature[:48]), new(big.Int).SetBytes(s.Signature[48:])) {
		return errors.New("it does not fit: the document was changed, or another key signed it")
	}
	return nil
}

// checkPlatform holds the evidence's platform to exp.Platforms. It says
// nothing when none were named and the default accepts it.
func checkPlatform(r *Result, ev *attest.Evidence, exp Expect) bool {
	p := "none"
	if ev.Platform != nil {
		p = ev.Platform.Type
	}
	named := slices.Contains(exp.Platforms, p)
	switch {
	case named:
		return r.add(true, "platform %s is an accepted one (%s)", p, strings.Join(exp.Platforms, ", "))
	case p == attest.PlatformNitroTPM:
		return r.add(false, "platform nitrotpm is not accepted: it is not a confidential VM. AWS vouches for these measurements, "+
			"no CPU vendor does, and the instance's memory is not encrypted against AWS. If that is enough: --attest-platform nitrotpm")
	case p == attest.PlatformGoogleVTPM:
		return r.add(false, "platform google-vtpm is not accepted: Google says that this VM booted this, and NVIDIA says that this GPU is genuine. "+
			"No CPU vendor signs, so it does not protect against Google. If that is enough: --attest-platform google-vtpm")
	case len(exp.Platforms) > 0:
		return r.add(false, "platform %s is an accepted one (%s)", p, strings.Join(exp.Platforms, ", "))
	}
	return true
}

// accepted: the caller named nitrotpm (checkPlatform). If not, that has failed
// already and the other checks are for information.
func verifyNitroTPM(r *Result, ev *attest.Evidence, exp Expect, accepted bool) {
	if accepted {
		r.note("warn", "platform nitrotpm: AWS signs this evidence and vouches for the measurements. It is not a confidential VM: "+
			"no CPU vendor signs, and the instance's memory is not encrypted against AWS")
	}
	if len(exp.SNPMeasurements) > 0 {
		r.add(false, "SEV-SNP launch measurement pinned, but nitrotpm evidence is not from a confidential VM")
	}
	bare := ev.Kind == attest.KindBareMetal
	if !bare && (len(exp.ImageDigests) > 0 || exp.ConfigSHA256 != "") {
		r.add(false, "boot image or LLM.CFG pinned, but the evidence is not from the bare-metal image")
	}

	// 1. The document: AWS's signature, our nonce.
	sign1, doc, err := attest.ParseNitroDocument(ev.Platform.Document)
	if !r.add(err == nil, "NitroTPM attestation document parses%s", errSuffix(err)) {
		return
	}
	if !r.add(len(doc.EnclavePCRs) == 0 && len(doc.PCRs) > 0, "document is a NitroTPM's, not a Nitro Enclave's") {
		return
	}
	made := time.UnixMilli(int64(doc.Timestamp)).UTC()
	at := exp.Now
	if at.IsZero() {
		at = time.Now()
		if exp.AnyNonce {
			// The signing certificate lives for hours, the receipt for as
			// long as its owner keeps it.
			at = made
			r.note("info", "certificates checked as of the document's own time, %s (AWS's signing certificates last hours)", made.Format(time.RFC3339))
		}
	}
	roots := exp.nitroRoots
	if roots == nil {
		roots = nitroRoots()
	}
	leaf, err := nitroChain(doc, roots, at)
	r.add(err == nil, "signing certificate chained to AWS's Nitro root, valid on %s%s", at.UTC().Format(time.RFC3339), errSuffix(err))
	if leaf == nil {
		return
	}
	err = nitroSignature(sign1, leaf)
	r.add(err == nil, "document signed by that certificate's key (ES384)%s", errSuffix(err))
	if bare {
		// never the client's own bytes: it could send as a nonce what names a receipt
		signed, what := exp.signed()
		r.add(bytes.Equal(doc.Nonce, signed), "document is %s: it holds %s", exp.fresh(), what)
	} else {
		r.add(len(exp.Nonce) > 0 && bytes.Equal(doc.Nonce, exp.Nonce), "document is %s: it holds the nonce", exp.fresh())
	}

	// 2. The measurements: the events replayed onto the base give the
	// signed PCR value, so they were the last things extended into it.
	ok := doc.Digest == attest.NitroDigest
	for _, v := range doc.PCRs {
		ok = ok && len(v) == sha512.Size384
	}
	if !r.add(ok, "document's PCRs are SHA-384 values") {
		return
	}
	value := doc.PCRs[uint32(ev.PCR)]
	if !r.add(ev.PCR >= 8 && ev.PCR <= 15 && value != nil,
		"document includes the measurement PCR %d, one software cannot reset", ev.PCR) {
		return
	}
	r.PCRValue = value
	base, err := hex.DecodeString(ev.PCRBase)
	if bare {
		r.add(ev.PCR == bareMetalPCR, "the measurement PCR is %d, the image's", bareMetalPCR)
		r.add(err == nil && bytes.Equal(base, make([]byte, sha512.Size384)), "measurements start from zero")
		want := attest.BareMetalEvents
		events := attest.BeforeTLS(ev.Events)
		if n := len(attest.GPUImageEvents); len(events) >= n { // a GPU's image; the replay below holds the number of events to the PCR
			want = attest.GPUImageEvents
			if len(events) > n { // a Qwen4 model has its PLE table measured after them
				want = append(slices.Clone(want), "ple")
			}
		}
		r.events(attest.CheckEventsAre(events, want), ev.Events)
	} else {
		r.add(err == nil && len(base) == sha512.Size384, "PCR %d base value given", ev.PCR)
		r.events(attest.CheckEventNames(ev.Events), ev.Events)
	}
	replayed, err := attest.NitroReplay(base, ev.Events)
	r.add(err == nil && bytes.Equal(replayed, value), "events replay to the signed PCR %d value", ev.PCR)
	for _, e := range ev.Events {
		if e.Name == "model" {
			r.ModelSHA256 = e.SHA256
		}
	}

	// 3. The boot chain, as far as it is pinned.
	for p, want := range exp.PCRs {
		v := doc.PCRs[uint32(p)]
		r.add(v != nil && strings.EqualFold(hex.EncodeToString(v), want), "PCR %d equals the pinned value", p)
	}
	if bare {
		verifyNitroBoot(r, ev, doc, exp)
	} else if exp.PCRs[4] == "" && exp.PCRs[7] == "" {
		r.note("warn", "operating system not pinned: PCR 4 (what booted) and PCR 7 (secure boot) are as the instance has them (pin with --pcr N=HEX)")
	}
	for _, p := range []uint32{4, 7, 12} {
		if v := doc.PCRs[p]; v != nil {
			r.note("info", "PCR %d (SHA-384) %x", p, v)
		}
	}
	r.machine, _, _ = strings.Cut(doc.ModuleID, "-tpm") // i-INSTANCE-tpmNUMBER
	r.note("info", "document from %q, made %s", doc.ModuleID, made.Format(time.RFC3339))

	// 4. What was measured against what the client expects.
	verifyExpectations(r, ev, exp)
}

// verifyNitroBoot: what an instance with the no-OS image booted. PCR 4 has the
// Authenticode SHA-384 of every program that the firmware started, and the event log says
// what went into it. Nobody signs the log: it counts because it replays to the PCR.
func verifyNitroBoot(r *Result, ev *attest.Evidence, doc *attest.NitroDocument, exp Expect) {
	log, err := parseEventLog(ev.EventLog, algSHA384)
	if !r.add(err == nil && len(log) > 0, "event log parses (%d events)%s", len(log), errSuffix(err)) {
		return
	}
	pcr4 := make([]byte, sha512.Size384)
	for _, e := range log {
		if e.PCR == 4 && e.Type != evNoAction && e.Digest != nil {
			pcr4 = extendRTMR(pcr4, e.Digest) // SHA-384 of both, as a TPM does it
		}
	}
	r.add(bytes.Equal(pcr4, doc.PCRs[4]), "event log replays to the signed PCR 4")
	checkBooted(r, ev, "PCR 4", "sha384", booted(log, crypto.SHA384), exp)
	checkDrivers(r, attest.PlatformNitroTPM, hex.EncodeToString(doc.PCRs[2]), true, exp)
	checkConfig(r, ev, exp)
}
