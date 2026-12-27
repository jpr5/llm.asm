//go:build tpmsim

package verify

// Tests alone are built with this tag. It lets a whole tie, not only this package, take the
// stand-in for NitroTPM (attest/nitrotest), whose root the test names.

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
}
