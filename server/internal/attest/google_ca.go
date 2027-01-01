//go:build !nocvm

package attest

import (
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// googleCA: the address is one of Google's certificate service, all of it: that has a bucket for each CA, named by a UUID, with one file for each
// certificate.  The address comes out of a certificate that nobody has checked yet.  Anybody can have another bucket there, and a name that ends
// like Google's can also stand in an IPv6 address.
func googleCA(address string) bool {
	a, ok := strings.CutPrefix(address, "https://")
	if !ok {
		a, ok = strings.CutPrefix(address, "http://")
	}
	a, name := strings.CutPrefix(a, "privateca-content-")
	ca, a, host := strings.Cut(a, ".storage.googleapis.com/")
	file, end := strings.CutSuffix(a, "/ca.crt")
	return ok && name && host && end && hexLike(ca, "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx") && hexLike(file, "xxxxxxxxxxxxxxxxxxxx")
}

// hexLike: s is form, with a digit of a hex number for each x.
func hexLike(s, form string) bool {
	if len(s) != len(form) {
		return false
	}
	for i := range len(s) {
		if form[i] == 'x' != strings.Contains("0123456789abcdef", s[i:i+1]) || form[i] != 'x' && form[i] != s[i] {
			return false
		}
	}
	return true
}

// FetchGoogleCA gets one of Google's CA certificates from the address that a
// certificate names. They are served over plain HTTP; the verifier checks them
// against its own copy of the root, so nothing here is trusted.
func FetchGoogleCA(address string) ([]byte, error) {
	if !googleCA(address) {
		return nil, fmt.Errorf("%.200q: not an address of Google's CA", address)
	}
	c := http.Client{Timeout: 10 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	r, err := c.Get(address)
	if err != nil {
		return nil, err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", address, r.Status)
	}
	return io.ReadAll(io.LimitReader(r.Body, 64<<10))
}
