//go:build tpmsim

package verify

// Tests alone are built with this tag. It lets a whole tie, not only this package, take the
// stand-ins for NitroTPM (attest/nitrotest), for Google's virtual TPM and for NVIDIA's card, whose roots the test names.

import (
	"crypto/x509"
	"os"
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
	nvidiaRoots = func() *x509.CertPool {
		p := nvidia()
		if b, err := os.ReadFile(os.Getenv("TIE_TEST_NVIDIA_ROOT")); err == nil {
			p.AppendCertsFromPEM(b)
		}
		return p
	}
}
