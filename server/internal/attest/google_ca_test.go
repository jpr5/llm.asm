//go:build !nocvm

package attest

import (
	"crypto/x509"
	"encoding/pem"
	"os"
	"strings"
	"testing"
)

// The address comes out of a certificate that nobody has checked yet: it leads nowhere but to Google.
func TestFetchGoogleCARefuses(t *testing.T) {
	const good = "http://privateca-content-633beb94-0000-25c1-a9d7-001a114ba6e8.storage.googleapis.com/c59a22589ab43a57e3a4/ca.crt"
	for _, a := range []string{"", "pki.goog", "ftp://pki.goog/ca.crt", "file:///etc/passwd", "http://127.0.0.1/ca.crt", "http://169.254.169.254/", "http://pki.goog.example.com/ca.crt",
		"http://example.com/x.storage.googleapis.com", "http://example.com/?.storage.googleapis.com", "http://pki.goog@example.com/ca.crt", "http://user@pki.goog/ca.crt", "http://pki.goog:22/",
		"http://[::ffff:127.0.0.1%25x.storage.googleapis.com]/ca.crt", "http://[::1%25.storage.googleapis.com]/", "http://somebody.storage.googleapis.com/x/ca.crt", "http://pki.goog/ca.crt",
		"http://privateca-content-x.storage.googleapis.com/c59a22589ab43a57e3a4/ca.crt", good + "?x=1", good + "#x", good + "\n", "http://127.0.0.1/" + good, strings.Replace(good, ".com/", ".com:80/", 1),
		strings.Replace(good, "ca.crt", "../x", 1), strings.Replace(good, "-0000-", "x0000-", 1), strings.Replace(good, "a4/", "g4/", 1), strings.Replace(good, "http://", "http://u@", 1), "http://x.storage.googleapis.com:8080/", "http://storage.googleapis.com/x", "http://evilstorage.googleapis.com/x", "http://[::1]/.storage.googleapis.com", "http://pki.goog\r\nHost: example.com/"} {
		if b, err := FetchGoogleCA(a); err == nil {
			t.Errorf("%q: %d bytes", a, len(b))
		} else if !strings.Contains(err.Error(), "not an address of Google's CA") {
			t.Errorf("%q was asked for: %v", a, err)
		}
	}
	// and what Google's own certificates name is taken
	for _, f := range []string{"google-ak-cert.pem", "google-ek-cert.pem", "google-intermediate-v3.pem"} {
		text, err := os.ReadFile("verify/testdata/" + f)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := pem.Decode(text)
		c, err := x509.ParseCertificate(b.Bytes)
		if err != nil || len(c.IssuingCertificateURL) != 1 || !googleCA(c.IssuingCertificateURL[0]) {
			t.Errorf("%s: %v %q", f, err, c.IssuingCertificateURL)
		}
	}
}
