//go:build tpmsim

package verify

// Tests alone are built with this tag. It lets a whole tie, not only this package, take the
// stand-ins for NitroTPM (attest/nitrotest), for Google's virtual TPM and for NVIDIA's card, whose roots the test names.

import (
	"crypto/x509"
	"os"
	"slices"

	"llm-asm/server/internal/attest"
)

func init() {
	aws := nitroRoots
	nitroRoots = func() *x509.CertPool {
		p := aws()
		if b, err := os.ReadFile(os.Getenv("TIE_TEST_NITRO_ROOT")); err == nil {
			p.AppendCertsFromPEM(b)
		}
		return p
	}
	// and the stand-ins for Google's virtual TPM and NVIDIA's card
	google, nvidia := googleRoots, nvidiaRoots
	googleRoots = func() (*x509.CertPool, error) {
		p, err := google()
		if b, e := os.ReadFile(os.Getenv("TIE_TEST_GOOGLE_ROOT")); err == nil && e == nil {
			p.AppendCertsFromPEM(b)
		}
		return p, err
	}
	// The no-OS image's test runs on OVMF, which has no word on the memory's encryption: the test image writes
	// one, when the firmware's part of the log has ended.
	googleMemory = func(log []attest.LogEvent) (string, error) {
		if os.Getenv("TIE_TEST_GOOGLE_WORD") == "" {
			return attest.GoogleMemoryEncryption(log)
		}
		word := func(e attest.LogEvent) bool { return e.PCR == 0 && e.Type == attest.EvNonHostInfo }
		at := slices.IndexFunc(log, word)
		if at < 0 {
			return attest.GoogleMemoryEncryption(log)
		}
		return attest.GoogleMemoryEncryption(slices.Insert(slices.DeleteFunc(slices.Clone(log), word), 0, log[at]))
	}
	nvidiaRoots = func() *x509.CertPool {
		p := nvidia()
		if b, err := os.ReadFile(os.Getenv("TIE_TEST_NVIDIA_ROOT")); err == nil {
			p.AppendCertsFromPEM(b)
		}
		return p
	}
}
