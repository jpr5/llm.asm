//go:build !nocvm

package attest

// Google Cloud VMs with an NVIDIA GPU in confidential mode on a machine whose
// memory AMD SEV encrypts (g4-standard-48). SEV without SNP signs nothing, so
// there is no hardware to ask. What there is:
//
//   - Google's virtual TPM. It holds the boot measurements, and its
//     attestation key has a certificate from Google. The server extends its
//     measurements into a PCR and has the TPM quote all of them over the
//     client's nonce, as on Azure.
//   - the firmware's boot log, which says in an event of PCR 0 which kind of
//     memory encryption is on;
//   - the GPU's own report, signed under NVIDIA's root, over GPUNonce.
//
// The claim is: Google says that this VM booted this, and NVIDIA says that
// this GPU is genuine. No CPU vendor signs anything, so it does not protect
// against Google. The verifier takes it only when asked for by name.
//
// The certificate names the Google Cloud project and the VM in clear text
// (GoogleVM), and Google's signature covers them.

import (
	"bytes"
	"crypto"
	"crypto/x509"
	"encoding/asn1"
	"encoding/binary"
	"encoding/pem"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf16"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"
)

// GooglePCRs are quoted, with the measurement PCR: firmware, boot loader,
// Secure Boot, GRUB's commands and files (8, 9) or a unified kernel image's
// (11, 12, 13), added keys (14). Not 10: Linux extends it while it runs.
var GooglePCRs = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14}

type googleState struct {
	chain string // PEM, without the root
	log   []byte
}

// GoogleVM is what the attestation key's certificate says about its VM.
type GoogleVM struct {
	Zone          string `asn1:"utf8"`
	ProjectNumber int64
	ProjectID     string `asn1:"utf8"`
	InstanceID    int64
	Instance      string `asn1:"utf8"`
	Security      struct {
		Version    int64 `asn1:"explicit,tag:0,optional"`
		Production bool  `asn1:"explicit,tag:1,optional"`
	} `asn1:"explicit,optional"`
}

// "cloudComputeInstanceIdentifier" in Google's go-tpm-tools, server/verify.go,
// which is also where the fields are from.
var googleVMOID = asn1.ObjectIdentifier{1, 3, 6, 1, 4, 1, 11129, 2, 1, 21}

// GoogleVMOf reads GoogleVM from a certificate. It checks no signature.
func GoogleVMOf(c *x509.Certificate) (*GoogleVM, error) {
	for _, e := range c.Extensions {
		if !e.Id.Equal(googleVMOID) {
			continue
		}
		vm := &GoogleVM{}
		rest, err := asn1.Unmarshal(e.Value, vm)
		if err != nil || len(rest) != 0 {
			return nil, fmt.Errorf("the VM's identity does not parse: %v", err)
		}
		return vm, nil
	}
	return nil, errors.New("it names no Compute Engine VM")
}

const googleNonHostInfo = "GCE NonHostInfo\x00"

// googleMemory: the technologies in that event (go-tpm-tools,
// GCEConfidentialTechnology).
var googleMemory = []string{"none", "AMD SEV", "AMD SEV-ES", "Intel TDX", "AMD SEV-SNP"}

// GoogleMemoryEncryption reads from a boot log which memory encryption
// Google's firmware says is on. An error: it says "none", or nothing. The log
// must have been replayed to a PCR 0 somebody signed.
func GoogleMemoryEncryption(log []LogEvent) (string, error) {
	firmware, err := FirmwarePart(log, 0)
	if err != nil {
		return "", err
	}
	kind := ""
	for i := range firmware {
		e := &firmware[i]
		if e.Type != EvNonHostInfo {
			continue
		}
		if !e.Holds(e.Data) || len(e.Data) != 32 || !bytes.HasPrefix(e.Data, []byte(googleNonHostInfo)) {
			return "", errors.New("the boot log's entry on memory encryption is not what was measured")
		}
		if kind != "" {
			return "", errors.New("the boot log has two entries on memory encryption")
		}
		n := int(e.Data[len(googleNonHostInfo)])
		if n >= len(googleMemory) {
			return "", fmt.Errorf("the boot log names memory encryption %d, which TIE does not know", n)
		}
		kind = googleMemory[n]
	}
	switch kind {
	case "":
		return "", errors.New("the boot log has no entry from Google on memory encryption")
	case "none":
		return "", errors.New(`the boot log says "none" for memory encryption: this is not a Confidential VM`)
	}
	return kind, nil
}

// SecureBoot reads from a boot log whether the firmware had Secure Boot on. The
// log must have been replayed to a PCR 7 somebody signed.
func SecureBoot(log []LogEvent) (on, found bool) {
	firmware, err := FirmwarePart(log, 7)
	if err != nil {
		return false, false
	}
	for i := range firmware {
		e := &firmware[i]
		if e.Type != EvEFIVariable || len(e.Data) < 32 || !e.Holds(e.Data) {
			continue
		}
		// UEFI_VARIABLE_DATA: GUID, lengths of the name (in UTF-16 units) and
		// of the value, name, value
		n, v := binary.LittleEndian.Uint64(e.Data[16:]), binary.LittleEndian.Uint64(e.Data[24:])
		rest := e.Data[32:]
		if n > 64 || uint64(len(rest)) < 2*n || uint64(len(rest))-2*n != v { // (2*n+v could wrap)
			continue
		}
		u := make([]uint16, n)
		for i := range u {
			u[i] = binary.LittleEndian.Uint16(rest[2*i:])
		}
		if string(utf16.Decode(u)) == "SecureBoot" {
			return v == 1 && rest[2*n] == 1, true
		}
	}
	return false, false
}

// KernelCommandLine is what GRUB measured into PCR 8 as the kernel's command
// line; "" if there is none.
func KernelCommandLine(log []LogEvent) string {
	const prefix = "kernel_cmdline: "
	for i := range log {
		e := &log[i]
		if s, ok := strings.CutPrefix(strings.TrimRight(string(e.Data), "\x00"), prefix); ok &&
			e.PCR == 8 && e.Type == EvIPL && e.Holds([]byte(s)) {
			return s
		}
	}
	return ""
}

// OpenGoogleVTPM measures opt.Files into the TPM's PCR, makes Google's
// attestation key and gets the certificates above it, and asks the GPU for one
// report, so that a server which cannot give evidence stops at its start. t is
// closed by Close (also when OpenGoogleVTPM fails).
func OpenGoogleVTPM(t transport.TPMCloser, opt Options) (*Device, error) {
	log, err := ParseEventLog(opt.EventLog)
	if err == nil {
		_, err = GoogleMemoryEncryption(log)
	}
	if err == nil && opt.GPU == nil {
		err = errors.New("no NVIDIA GPU to ask for a report")
	}
	if err != nil {
		t.Close()
		return nil, err
	}
	return openTPM(t, opt, func(d *Device) error {
		pcr0, err := readPCR(t, 0)
		if err != nil {
			return err
		}
		if !bytes.Equal(ReplayLog(log, 0), pcr0) {
			return errors.New("the boot log does not replay to the TPM's PCR 0: it is not this start's, or not this machine's")
		}
		d.google = &googleState{log: opt.EventLog}
		return d.openGoogleAK()
	})
}

// GoogleCertWait is how long a server waits at its start for the certificate, which Google may put
// into the TPM after the machine has started: a no-OS image on a g4-standard-48 was there before it.
var GoogleCertWait = time.Minute

func (d *Device) openGoogleAK() error {
	if err := unlock(d.t); err != nil {
		return err
	}
	never := ""
	for end := time.Now().Add(GoogleCertWait); ; time.Sleep(GoogleCertWait / 60) {
		there, err := hasIndex(d.t, GoogleAKCertIndex)
		if err == nil && !there && !time.Now().Before(end) {
			never = fmt.Sprintf(". It didn't come within %v either. After most restarts of a machine it's there at once, after a few it never came: stop the machine and start it again", GoogleCertWait)
			break
		}
		if err != nil || there {
			break // (what is wrong, the read below says)
		}
	}
	raw, err := nvRead(d.t, GoogleAKCertIndex)
	if err != nil {
		return fmt.Errorf("no attestation key certificate of Google's in this TPM (NV %#08x): %v%s", GoogleAKCertIndex, err, never)
	}
	d.akCert = firstDER(raw)
	cert, err := x509.ParseCertificate(d.akCert)
	if err != nil {
		return fmt.Errorf("Google's attestation key certificate: %v", err)
	}
	if raw, err = nvRead(d.t, GoogleAKTemplateIndex); err != nil {
		return fmt.Errorf("Google's attestation key template (NV %#08x): %v", GoogleAKTemplateIndex, err)
	}
	template, err := tpm2.Unmarshal[tpm2.TPMTPublic](raw)
	if err != nil {
		return fmt.Errorf("Google's attestation key template: %v", err)
	}
	cp, err := tpm2.CreatePrimary{PrimaryHandle: tpm2.TPMRHEndorsement, InPublic: tpm2.New2B(*template)}.Execute(d.t)
	if err != nil {
		return fmt.Errorf("make Google's attestation key: %v", err)
	}
	d.ak, d.akFlush = tpm2.NamedHandle{Handle: cp.ObjectHandle, Name: cp.Name}, true
	pub, err := cp.OutPublic.Contents()
	if err != nil {
		return err
	}
	d.akPub = *pub
	if !SameKey(pub, cert) {
		return errors.New("the attestation key is not the one Google's certificate is for")
	}
	d.google.chain, err = CAChain(cert, d.opt.CACert)
	return err
}

// SameKey: a TPM key is the one a certificate is for.
func SameKey(pub *tpm2.TPMTPublic, c *x509.Certificate) bool {
	key, err := tpm2.Pub(*pub)
	if err != nil {
		return false
	}
	k, ok := c.PublicKey.(interface{ Equal(crypto.PublicKey) bool })
	return ok && k.Equal(key)
}

// CAChain follows the addresses that certificates name for their issuers, up
// to one that is its own issuer, and returns what lies between as PEM. Nothing
// fetched is trusted: the verifier has its own copy of the root.
func CAChain(c *x509.Certificate, get func(url string) ([]byte, error)) (string, error) {
	var out strings.Builder
	for range 4 {
		if len(c.IssuingCertificateURL) == 0 || get == nil {
			return "", fmt.Errorf("no address for the certificate of %q", c.Issuer.CommonName)
		}
		url := c.IssuingCertificateURL[0]
		b, err := get(url)
		if err != nil {
			return "", fmt.Errorf("the certificate of %q: %v", c.Issuer.CommonName, err)
		}
		if p, _ := pem.Decode(b); p != nil {
			b = p.Bytes
		}
		up, err := x509.ParseCertificate(b)
		if err != nil {
			return "", fmt.Errorf("the certificate at %s: %v", url, err)
		}
		if err := c.CheckSignatureFrom(up); err != nil {
			return "", fmt.Errorf("the certificate at %s: %v", url, err)
		}
		if bytes.Equal(up.RawIssuer, up.RawSubject) {
			return out.String(), nil
		}
		pem.Encode(&out, &pem.Block{Type: "CERTIFICATE", Bytes: up.Raw})
		c = up
	}
	return "", errors.New("too many certificates above the attestation key's")
}

func (d *Device) googleEvidence(ev *Evidence) {
	ev.Platform = &Platform{Type: PlatformGoogleVTPM, Chain: d.google.chain}
	ev.EventLog = d.google.log
}

// GoogleVM is what the evidence tells whoever asks for it about this VM; nil
// on another platform.
func (d *Device) GoogleVM() *GoogleVM {
	if d.google == nil {
		return nil
	}
	c, err := x509.ParseCertificate(d.akCert)
	if err != nil {
		return nil
	}
	vm, _ := GoogleVMOf(c)
	return vm
}
