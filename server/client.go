package main

// Who a request is from. There is one
// token for all, so it doesn't tell them apart. In this order:
//
//   - behind a load balancer named in TIE_TRUSTED_PROXIES: the address that it gives in
//     X-Forwarded-For. Without that setting the header isn't looked at, since anybody can
//     write one, and all that comes through a load balancer is one client: a plain queue
//   - the client certificate, where they are asked for (TIE_TLS_CLIENT_CA)
//   - the address of the connection
//
// Several addresses are several clients: this keeps one client from the others' places, and
// not somebody who has many addresses.

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/netip"
	"slices"
	"strings"
)

// sender is who a request is from: the one answer to that in this server, for the kept prompts (keep.go), the queue, the
// places, the memory for answers and the log.
type sender struct {
	addr netip.Addr // what the connection or the load balancer says
	cert string     // a digest of his own certificate: then that is who he is, from any address
	// by: the proxies on the way that TIE_TRUSTED_PROXIES names only by a range, the nearest first. Whoever is in that range can
	// write any client's address into the header, past the load balancer or through it, but not take his own address out of the
	// way. So he never is another client, and all that he makes up counts as his (fair.go).
	by []netip.Addr
}

func (s *Server) clientOf(r *http.Request) sender {
	from, by := s.addressOf(r)
	c := sender{addr: from}
	if cert := certOf(r); len(by) == 0 && cert != nil {
		h := sha256.Sum256(cert)
		c.cert = hex.EncodeToString(h[:])
	}
	for _, p := range by {
		if !slices.Contains(s.cfg.TrustedProxies, netip.PrefixFrom(p, p.BitLen())) {
			c.by = append(c.by, p)
		}
	}
	return c
}

// clientBehind is for the log, which has the connection's own address: the client that a load balancer names, or "".
func (s *Server) clientBehind(r *http.Request) string {
	if _, by := s.addressOf(r); len(by) == 0 {
		return ""
	}
	return s.clientOf(r).String()
}

// String is the client where one mustn't be taken for another: the whole address, since a /64 can be the network of many machines.
func (c sender) String() string { return c.name(c.addr.String()) }

// turn is the client where one mustn't be many: an IPv6 address counts by its /64, which one host has whole.
func (c sender) turn() string {
	if c.addr.Is6() {
		p, _ := c.addr.Prefix(64)
		return c.name(p.String())
	}
	return c.name(c.addr.String())
}

func (c sender) name(addr string) string {
	if c.cert != "" {
		return "certificate " + c.cert
	}
	var b strings.Builder
	for _, p := range c.by {
		b.WriteString(p.String() + within)
	}
	return b.String() + addr
}

// addressOf is the address that a request comes from, and the proxies of ours that it came by, the nearest first.
func (s *Server) addressOf(r *http.Request) (from netip.Addr, by []netip.Addr) {
	from = parseClient(r.RemoteAddr)
	if !trusted(from, s.cfg.TrustedProxies) {
		return from, nil
	}
	by = append(by, from)
	// each proxy adds the address it was asked from at the end: the last one that is no
	// proxy of ours is the client's, and what is before it anybody can have written
	hops := strings.Split(strings.Join(r.Header.Values("X-Forwarded-For"), ","), ",")
	for i := len(hops) - 1; i >= 0; i-- {
		a := parseClient(strings.TrimSpace(hops[i]))
		if !a.IsValid() {
			break
		}
		if from = a; !trusted(a, s.cfg.TrustedProxies) {
			break
		}
		by = append(by, a)
	}
	return from, by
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
	if c.PromptCache != keepByClient && c.PromptCache != keepByToken {
		shared = "turns in the queue"
	}
	return "no token is set: requests from one address are one client and share " + shared + "; behind a load balancer that is everybody, unless TIE_TRUSTED_PROXIES names it"
}

func trusted(a netip.Addr, proxies []netip.Prefix) bool {
	for _, p := range proxies {
		if p.Contains(a) {
			return true
		}
	}
	return false
}

// parseProxies: TIE_TRUSTED_PROXIES, addresses and ranges with commas between them.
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
		if a := p.Addr(); a.Is4In6() && p.Bits() >= 96 { // clients are compared as 10.0.0.1 (parseClient), and this is another way to write it
			p = netip.PrefixFrom(a.Unmap(), p.Bits()-96)
		}
		out = append(out, p.Masked())
	}
	return out, nil
}

// certOf is the client certificate that the request came with, or nil.
func certOf(r *http.Request) []byte {
	if r.TLS != nil && len(r.TLS.VerifiedChains) > 0 && len(r.TLS.VerifiedChains[0]) > 0 {
		return r.TLS.VerifiedChains[0][0].Raw
	}
	return nil
}

// digest of the parts under this process's key.
func digest(parts ...string) *[32]byte {
	h := hmac.New(sha256.New, ownerSecret)
	for _, part := range parts {
		d := sha256.Sum256([]byte(part)) // of one length each: no two lists of parts look the same
		h.Write(d[:])
	}
	var o [32]byte
	h.Sum(o[:0])
	return &o
}

var ownerSecret = func() []byte {
	k := make([]byte, 32)
	rand.Read(k)
	return k
}()

// maxCacheKey: a prompt_cache_key's longest, in bytes.
const maxCacheKey = 512

// cacheKey is a request's prompt_cache_key, "" for none.
func cacheKey(key *string) (string, *apiError) {
	if key == nil {
		return "", nil
	}
	if len(*key) > maxCacheKey {
		return "", badRequest("prompt_cache_key", "invalid_value", "prompt_cache_key must be at most %d bytes", maxCacheKey)
	}
	return *key, nil
}
