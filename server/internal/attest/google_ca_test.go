//go:build !nocvm

package attest

import (
	"strings"
	"testing"
)

// The address comes out of a certificate that nobody has checked yet: it leads nowhere but to Google.
func TestFetchGoogleCARefuses(t *testing.T) {
	for _, a := range []string{"", "pki.goog", "ftp://pki.goog/ca.crt", "file:///etc/passwd", "http://127.0.0.1/ca.crt", "http://169.254.169.254/", "http://pki.goog.example.com/ca.crt",
		"http://example.com/x.storage.googleapis.com", "http://example.com/?.storage.googleapis.com", "http://pki.goog@example.com/ca.crt", "http://user@pki.goog/ca.crt", "http://pki.goog:22/",
		"http://x.storage.googleapis.com:8080/", "http://storage.googleapis.com/x", "http://evilstorage.googleapis.com/x", "http://[::1]/.storage.googleapis.com", "http://pki.goog\r\nHost: example.com/"} {
		if b, err := FetchGoogleCA(a); err == nil {
			t.Errorf("%q: %d bytes", a, len(b))
		} else if s := err.Error(); !strings.Contains(s, "not an address of Google's CA") && !strings.HasPrefix(s, "parse ") {
			t.Errorf("%q was asked for: %v", a, err)
		}
	}
}
