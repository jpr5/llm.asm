//go:build !nocvm

package attest

import (
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// FetchGoogleCA gets one of Google's CA certificates from the address that a
// certificate names. They are served over plain HTTP; the verifier checks them
// against its own copy of the root, so nothing here is trusted.
func FetchGoogleCA(address string) ([]byte, error) {
	u, err := url.Parse(address)
	if err != nil {
		return nil, err
	}
	if h := u.Hostname(); u.Scheme != "http" && u.Scheme != "https" || u.Port() != "" || u.User != nil || !strings.HasSuffix(h, ".storage.googleapis.com") && h != "pki.goog" {
		return nil, fmt.Errorf("%s: not an address of Google's CA", address)
	}
	c := http.Client{Timeout: 10 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	r, err := c.Get(u.String())
	if err != nil {
		return nil, err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", address, r.Status)
	}
	return io.ReadAll(io.LimitReader(r.Body, 64<<10))
}
