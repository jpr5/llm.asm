package nvrim

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/shown"
)

// NVIDIA's public services. The first sees which driver and VBIOS are asked
// about, the second the serial numbers of the GPU's certificates.
const (
	rimService  = "https://rim.attestation.nvidia.com/v1/rim/"
	ocspService = "https://ocsp.ndis.nvidia.com/"
)

type doer interface {
	Do(*http.Request) (*http.Response, error)
}

// Fetch gets from NVIDIA what the check of a report needs. It is not checked
// here, only read as far as needed to know which certificates to ask about.
func Fetch(ctx context.Context, g verify.GPUFacts) (*Collateral, error) {
	c := &http.Client{CheckRedirect: func(r *http.Request, _ []*http.Request) error {
		return fmt.Errorf("it redirects to %s", r.URL.Redacted())
	}}
	return fetch(ctx, c, g)
}

func fetch(ctx context.Context, web doer, g verify.GPUFacts) (*Collateral, error) {
	refs, err := references(g)
	if err != nil {
		return nil, err
	}
	roots, err := rimRoots()
	if err != nil {
		return nil, err
	}
	c := &Collateral{Fetched: time.Now().UTC().Truncate(time.Second), RIMs: map[string][]byte{}, OCSP: map[string][]byte{}}
	chains := []chain{{certs: g.Chain[1:]}}
	for _, ref := range refs {
		b, err := ask(ctx, web, "GET", rimService+ref.id, nil)
		if err != nil {
			return nil, fmt.Errorf("NVIDIA's reference values for %s: %v", ref.what, err)
		}
		var a struct {
			RIM []byte `json:"rim"`
		}
		if err := once.Unmarshal(b, &a); err != nil || len(a.RIM) == 0 {
			return nil, errors.Join(fmt.Errorf("NVIDIA's reference values for %s: not the answer expected", ref.what), err)
		}
		r, err := readRIM(a.RIM, roots, g.Now)
		if err != nil {
			return nil, fmt.Errorf("NVIDIA's reference values for %s: %v", ref.what, err)
		}
		c.RIMs[ref.id] = a.RIM
		chains = append(chains, chain{certs: r.chain})
	}
	for _, ch := range chains {
		for i, cert := range ch.certs[:len(ch.certs)-1] {
			if c.OCSP[key(cert)] != nil {
				continue
			}
			q, err := request(cert, ch.certs[i+1])
			if err != nil {
				return nil, err
			}
			if c.OCSP[key(cert)], err = ask(ctx, web, "POST", ocspService, q); err != nil {
				return nil, fmt.Errorf("NVIDIA's revocation service, for %q: %v", cert.Subject.CommonName, err)
			}
		}
	}
	return c, nil
}

func ask(ctx context.Context, web doer, method, url string, body []byte) ([]byte, error) {
	r, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return nil, shown.Error(err)
	}
	if body != nil {
		r.Header.Set("Content-Type", "application/ocsp-request")
	}
	a, err := web.Do(r)
	if err != nil {
		return nil, shown.Error(err)
	}
	defer a.Body.Close()
	if a.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", url, a.Status)
	}
	return io.ReadAll(io.LimitReader(a.Body, 4<<20))
}
