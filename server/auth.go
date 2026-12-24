package main

// Bearer token, as the bare-metal image's token=: with API_KEY set every
// request needs "Authorization: Bearer <token>", except the health endpoints and,
// with ATTEST_OPEN=1, the evidence.

import (
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// readAPIKey -> the first line of the file, without surrounding blanks.
func readAPIKey(file string) (string, error) {
	b, err := os.ReadFile(file)
	if err != nil {
		return "", err
	}
	line, _, _ := strings.Cut(strings.TrimLeft(string(b), " \t\r\n"), "\n")
	if line = strings.TrimSpace(line); line == "" {
		return "", errors.New(file + ": empty")
	}
	return line, nil
}

// requireAPIKey answers 401 unless the request carries the token. GET
// /healthz and GET /readyz are exempt. The comparison is of two digests in
// constant time, so its duration says nothing about the token or its length.
// With client certificates required as well, a request needs both; the
// certificate is checked first.
//
// open, unless it is nil, lets GET /v1/attestation through without a token.
func requireAPIKey(key string, open *evidenceLimit, next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(key))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && (r.URL.Path == "/healthz" || r.URL.Path == "/readyz") {
			next.ServeHTTP(w, r)
			return
		}
		if open != nil && r.Method == http.MethodGet && r.URL.Path == "/v1/attestation" && len(r.Header.Values("Authorization")) == 0 {
			if wait := open.take(time.Now()); wait > 0 {
				w.Header().Set("Retry-After", strconv.Itoa(int((wait+time.Second-1)/time.Second)))
				writeError(w, http.StatusTooManyRequests, "invalid_request_error", "rate_limited", "", "evidence without a token: too many requests")
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		scheme, token, _ := strings.Cut(r.Header.Get("Authorization"), " ")
		got := sha256.Sum256([]byte(strings.TrimSpace(token)))
		if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeError(w, http.StatusUnauthorized, "invalid_request_error", "invalid_api_key", "", "missing or wrong bearer token")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// evidenceLimit holds back requests for evidence without a token, from all clients
// together: each keeps the TPM or the secure processor busy, up to seconds on Azure, and
// they answer one at a time. A request with the token isn't counted.
type evidenceLimit struct {
	mu   sync.Mutex
	last time.Time
	left int
}

const (
	evidenceBurst = 5
	evidenceEvery = 10 * time.Second
)

// take uses up one request; it gives the time to wait when there is none.
func (l *evidenceLimit) take(now time.Time) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.last.IsZero() {
		l.last, l.left = now, evidenceBurst
	}
	if n := int(now.Sub(l.last) / evidenceEvery); n > 0 {
		l.left, l.last = min(evidenceBurst, l.left+n), l.last.Add(time.Duration(n)*evidenceEvery)
	}
	if l.left == 0 {
		return l.last.Add(evidenceEvery).Sub(now)
	}
	l.left--
	return 0
}

// apiKeyInClear: a token is set, TLS is off and the listen address is not a
// loopback address, so the token can be read on the network.
func apiKeyInClear(c Config) bool {
	return c.APIKey != "" && c.TLSCert == "" && !loopback(c.Listen)
}

// openToAll: neither a token nor a client certificate is asked for on an address that is not
// loopback, and nobody has said that this is meant.
func openToAll(c Config) bool {
	return c.APIKey == "" && c.TLSClientCA == "" && !c.NoAPIKey && !loopback(c.Listen)
}

func loopback(listen string) bool {
	host, _, err := net.SplitHostPort(listen)
	if err != nil {
		return false
	}
	ip := net.ParseIP(host)
	return host == "localhost" || ip != nil && ip.IsLoopback()
}
