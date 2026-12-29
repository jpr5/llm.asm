package verify

// Evidence from a Google Cloud VM's virtual TPM (platform "google-vtpm",
// attest/google.go). The quote and the measurements are checked as on Azure
// (verifyMachine); here: Google's certificate for the key that signed it, the
// boot log, and that a GPU report came with it. crypto/x509 checks the
// certificates. What it proves is Google's word about the VM and NVIDIA's
// about the GPU, not a CPU vendor's.

import (
	"bytes"
	"crypto/sha256"
	"crypto/x509"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/google/go-tpm/tpm2"

	"llm-asm/server/internal/attest"
)

// GoogleRootSHA256 pins the root of the certificates Google gives the
// attestation keys of its VMs: "EK/AK CA Root", valid from 2022-07-08 to
// 2122-07-08. Google's documentation prints no fingerprint that we found. The
// certificate itself is in two places, with the same bytes in both on December
// 23, 2026:
//
//   - Google's go-tpm-tools, server/ca-certs/gcp_ek_ak_ca_root.crt, at commit
//     df0d6752310165fd126de104877a313eb15ee91f
//     (https://github.com/google/go-tpm-tools);
//   - the address that Google's intermediate certificates name for their
//     issuer, http://privateca-content-62d71773-0000-21da-852e-f4f5e80d7778.storage.googleapis.com/032bf9d39db4fa06aade/ca.crt.
//
// google-root.pem is that certificate; it counts only while it has this digest.
const GoogleRootSHA256 = "594759594b9b61524f6c8ef668f7177f7b9066bc0674f2f49fe9e052be78beb2"

//go:embed google-root.pem
var googleRootPEM []byte

var googleRoots = func() (*x509.CertPool, error) { // (a variable for tests)
	b, _ := pem.Decode(googleRootPEM)
	if b == nil {
		return nil, errors.New("the built-in Google root does not parse")
	}
	if h := sha256.Sum256(b.Bytes); hex.EncodeToString(h[:]) != GoogleRootSHA256 {
		return nil, errors.New("the built-in Google root is not the pinned one")
	}
	c, err := x509.ParseCertificate(b.Bytes)
	if err != nil {
		return nil, err
	}
	p := x509.NewCertPool()
	p.AddCert(c)
	return p, nil
}

var googleMemory = attest.GoogleMemoryEncryption // (a variable for tests)

// FillGoogleCA: the no-OS image doesn't fetch the certificates between its VM's key and
// Google's root, so they are fetched here, from the addresses that the certificates name, and
// put in the evidence. Nothing fetched is trusted: the root is ours.
func FillGoogleCA(ev *attest.Evidence, get func(url string) ([]byte, error)) error {
	if ev.Platform == nil || ev.Platform.Type != attest.PlatformGoogleVTPM || ev.Platform.Chain != "" || ev.AK == nil {
		return nil
	}
	c, err := x509.ParseCertificate(ev.AK.Cert)
	if err != nil {
		return fmt.Errorf("the certificate of the VM's key: %v", err)
	}
	ev.Platform.Chain, err = attest.CAChain(c, get)
	return err
}

// googleKey: the certificate is Google's, for a key that signs.
func googleKey(ev *attest.Evidence, exp Expect) (*x509.Certificate, error) {
	if len(ev.AK.Cert) == 0 {
		return nil, errors.New("there is none")
	}
	c, err := x509.ParseCertificate(ev.AK.Cert)
	if err != nil {
		return nil, err
	}
	roots := exp.googleRoots
	if roots == nil {
		if roots, err = googleRoots(); err != nil {
			return nil, err
		}
	}
	mid := x509.NewCertPool()
	for _, m := range pemBlocks(ev.Platform.Chain) {
		mid.AddCert(m)
	}
	if _, err := c.Verify(x509.VerifyOptions{Roots: roots, Intermediates: mid, CurrentTime: exp.Now,
		KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageAny}}); err != nil {
		if ev.Platform.Chain == "" {
			err = errors.New("the evidence has none of the certificates above it (--fetch-certs gets them from Google)")
		}
		return nil, err
	}
	// the same CA certifies the TPM's encryption key
	if c.IsCA || c.KeyUsage&x509.KeyUsageDigitalSignature == 0 {
		return nil, errors.New("it is not for a key that signs")
	}
	return c, nil
}

// sealedImage: the build manifest is one of scripts/gpu/cc-image.sh.
func sealedImage(ev *attest.Evidence, exp Expect) bool {
	man := exp.Manifest
	if man == nil {
		man = ev.Build
	}
	var m struct {
		Form string `json:"form"`
	}
	return json.Unmarshal(man, &m) == nil && m.Form == "gpu-cc-image"
}

// quoted: the PCRs that the quote covers. A value of another one, served beside
// it, is nobody's word.
func verifyGoogle(r *Result, ev *attest.Evidence, akPub *tpm2.TPMTPublic, quoted []int, bare bool, exp Expect) {
	if slices.Contains(exp.Platforms, attest.PlatformGoogleVTPM) { // else checkPlatform has failed it
		r.note("warn", "platform google-vtpm: Google says that this VM booted this, and NVIDIA says that this GPU is genuine. "+
			"No CPU vendor signs, so it does not protect against Google")
	}
	if len(exp.SNPMeasurements) > 0 {
		r.add(false, "SEV-SNP launch measurement pinned, but google-vtpm evidence has no hardware report")
	}

	// 1. Google's word for the key.
	cert, err := googleKey(ev, exp)
	r.add(err == nil, "attestation key's certificate chained to Google's root%s", errSuffix(err))
	if cert != nil {
		r.add(attest.SameKey(akPub, cert), "that certificate is for the key that signed the quote")
		vm, err := attest.GoogleVMOf(cert)
		if r.add(err == nil && vm.Security.Production, "the certificate is for a Compute Engine VM, in production%s", errSuffix(err)) {
			r.machine = fmt.Sprintf("%d/%s/%d", vm.ProjectNumber, vm.Zone, vm.InstanceID)
			r.note("info", "VM: %q in project %q, %s (Google's certificate says so to everyone who has this evidence)", vm.Instance, vm.ProjectID, vm.Zone)
		}
	}

	// 2. The boot log, as far as it replays to what the TPM signed.
	for _, p := range attest.GooglePCRs {
		if !slices.Contains(quoted, p) {
			r.add(false, "quote covers the boot's PCRs: not %d", p)
			return
		}
	}
	replays := func(log []attest.LogEvent, p int) bool {
		v, err := hex.DecodeString(ev.PCRs[strconv.Itoa(p)])
		return err == nil && bytes.Equal(attest.ReplayLog(log, uint32(p)), v)
	}
	if !r.add(len(ev.EventLog) > 0, "boot log present (without it nothing says that the VM's memory is encrypted)") {
		return
	}
	log, err := attest.ParseEventLog(ev.EventLog)
	if !r.add(err == nil, "boot log parses%s", errSuffix(err)) ||
		!r.add(replays(log, 0), "boot log replays to the quoted PCR 0") {
		return
	}
	kind, err := googleMemory(log)
	if err != nil {
		r.add(false, "memory encryption: %s", err)
	} else {
		r.add(true, "memory encryption: Google's firmware says %s", kind)
	}
	if bare { // our own program, and no Linux: PCR 4 is held to it (verifyBareMetal)
		return
	}
	on, found := false, false
	if replays(log, 7) {
		on, found = attest.SecureBoot(log)
	}
	if !found {
		r.note("warn", "Secure Boot: the boot log does not say")
	} else if on {
		r.note("info", "Secure Boot was on (boot log)")
	} else {
		r.note("warn", "Secure Boot was off: the VM would have started any system")
	}
	// What a boot file is given beside itself, words for the kernel's command line among them,
	// goes into 12 and 13. It can start another system than the file has, so there is none unless it's pinned.
	for _, p := range []int{12, 13} {
		if v := ev.PCRs[strconv.Itoa(p)]; exp.PCRs[p] == "" {
			r.add(v == strings.Repeat("0", 2*sha256.Size), "nothing was given to the boot file beside itself: PCR %d is zero (%s)", p, short(v))
		}
	}
	grub := strings.Trim(ev.PCRs["8"], "0") != "" // GRUB measures into 8 and 9
	if replays(log, 8) {
		if line := attest.KernelCommandLine(log); line != "" {
			r.note("info", "kernel command line (boot log): %q", line)
		}
	}

	// 3. What booted is a matter of pins.
	need := []int{4, 7}
	if grub {
		need = []int{4, 7, 8, 9}
	}
	var open []string
	for _, p := range need {
		if exp.PCRs[p] == "" {
			open = append(open, strconv.Itoa(p))
		}
		r.note("info", "PCR %d %s", p, ev.PCRs[strconv.Itoa(p)])
	}
	if sealedImage(ev, exp) {
		// the one image whose values are known before it starts: they are beside it, and say that it's this one
		r.add(exp.PCRs[4] != "" && exp.PCRs[7] != "", "the sealed image's PCR 4 and 7 are given (--pcr 4=HEX --pcr 7=HEX, from the .img.json beside the image)")
	}
	if len(open) > 0 {
		r.note("warn", "PCR %s not pinned (--pcr N=HEX): what the VM booted is as it says, and so is the NVIDIA driver that checked the GPU",
			strings.Join(open, ", "))
	}
}
