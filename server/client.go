package main

// Who a request is from, for the turns that clients take (queue.go, admit.go). There is one
// token for all, so it doesn't tell them apart. In this order:
//
//   - behind a load balancer named in TRUSTED_PROXIES: the address that it gives in
//     X-Forwarded-For. Without that setting the header isn't looked at, since anybody can
//     write one, and all that comes through a load balancer is one client: a plain queue
//   - the client certificate, where they are asked for (TLS_CLIENT_CA)
//   - the address of the connection: an IPv6 one counts by its /64, which one host has whole
//
// Several addresses are several clients: this keeps one client from the others' places, and
// not somebody who has many addresses.

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/netip"
	"strings"
)

func (s *Server) clientOf(r *http.Request) string {
	from := parseClient(r.RemoteAddr)
	if trusted(from, s.cfg.TrustedProxies) {
		// each proxy adds the address it was asked from at the end: the last one that is no
		// proxy of ours is the client's, and what is before it anybody can have written
		hops := strings.Split(strings.Join(r.Header.Values("X-Forwarded-For"), ","), ",")
		for i := len(hops) - 1; i >= 0 && trusted(from, s.cfg.TrustedProxies); i-- {
			a := parseClient(strings.TrimSpace(hops[i]))
			if !a.IsValid() {
				break
			}
			from = a
		}
	} else if r.TLS != nil && len(r.TLS.VerifiedChains) > 0 && len(r.TLS.VerifiedChains[0]) > 0 {
		h := sha256.Sum256(r.TLS.VerifiedChains[0][0].Raw)
		return "certificate " + hex.EncodeToString(h[:])
	}
	if from.Is6() {
		p, _ := from.Prefix(64)
		return p.String()
	}
	return from.String()
}

// parseClient takes an address with or without a port.
func parseClient(s string) netip.Addr {
	a, err := netip.ParseAddr(strings.Trim(s, "[]"))
	if err != nil {
		p, err := netip.ParseAddrPort(s)
		if err != nil {
			return netip.Addr{}
		}
		a = p.Addr()
	}
	return a.Unmap().WithZone("")
}

// sameAddress is what the log says at the start of a server that knows its clients by their address
// alone, and has no load balancer named: whoever comes from one address is one client.
func sameAddress(c Config) string {
	if c.APIKey != "" || c.TLSClientCA != "" || len(c.TrustedProxies) > 0 {
		return ""
	}
	shared := "kept prompts and turns in the queue"
	if c.PromptCache != keepByToken {
		shared = "turns in the queue"
	}
	return "no token is set: requests from one address are one client and share " + shared + "; behind a load balancer that is everybody, unless TRUSTED_PROXIES names it"
}

func trusted(a netip.Addr, proxies []netip.Prefix) bool {
	for _, p := range proxies {
		if p.Contains(a) {
			return true
		}
	}
	return false
}

// parseProxies: TRUSTED_PROXIES, addresses and ranges with commas between them.
func parseProxies(v string) ([]netip.Prefix, error) {
	var out []netip.Prefix
	for _, w := range strings.Split(v, ",") {
		if w = strings.TrimSpace(w); w == "" {
			continue
		}
		p, err := netip.ParsePrefix(w)
		if err != nil {
			a, err := netip.ParseAddr(w)
			if err != nil {
				return nil, fmt.Errorf("%q is no address and no range such as 10.0.0.0/8", w)
			}
			p = netip.PrefixFrom(a, a.BitLen())
		}
		out = append(out, p.Masked())
	}
	return out, nil
}
