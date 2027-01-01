package main

// Bearer token, as the bare-metal image's token=: with TIE_API_KEY set every
// request needs "Authorization: Bearer <token>", except the health endpoints and,
// with TIE_ATTEST_OPEN=1, the evidence.

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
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
func (s *Server) requireAPIKey(key string, open *evidenceLimit, next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(key))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && (r.URL.Path == "/healthz" || r.URL.Path == "/readyz") {
			next.ServeHTTP(w, r)
			return
		}
		if open != nil && r.Method == http.MethodGet && r.URL.Path == "/v1/attestation" && len(r.Header.Values("Authorization")) == 0 {
			// one that is refused for what it asks keeps no hardware busy: it takes nobody's place
			_, bad := evidenceNonce(r)
			if bad != nil {
				next.ServeHTTP(w, r)
				return
			}
			if wait := open.take(time.Now()); wait > 0 {
				w.Header().Set("Retry-After", strconv.Itoa(int((wait+time.Second-1)/time.Second)))
				s.fail(w, r, &apiError{http.StatusTooManyRequests, "invalid_request_error", "rate_limited", "", "evidence without a token: too many requests"})
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		scheme, token, _ := strings.Cut(r.Header.Get("Authorization"), " ")
		got := sha256.Sum256([]byte(strings.TrimSpace(token)))
		if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			s.fail(w, r, &apiError{http.StatusUnauthorized, "invalid_request_error", "invalid_api_key", "", "missing or wrong bearer token"})
			return
		}
		next.ServeHTTP(w, r)
	})
}

// The nonce's length in bytes, as internal/attest has it (MinNonce, MaxNonce), which this
// file can't import: only a server built with -tags attest links that.
const minNonce, maxNonce = 16, 64

// evidenceNonce is the nonce of a request for evidence, or why there is no evidence for it.
func evidenceNonce(r *http.Request) ([]byte, *apiError) {
	q := r.URL.Query()
	nonce, err := hex.DecodeString(q.Get("nonce"))
	if err != nil || len(nonce) < minNonce || len(nonce) > maxNonce {
		return nil, badRequest("nonce", "invalid_nonce", "nonce must be 16 to 64 bytes in hex")
	}
	if q.Has("receipt") { // what the no-OS image takes, which has no key to sign with
		return nil, badRequest("receipt", "unsupported_parameter", "this server signs its receipts: ask for evidence with a nonce alone")
	}
	return nonce, nil
}

// writeNoProof answers a request for evidence where there is none. It is an error with a code of its own, so
// that nothing takes it for evidence.
func (s *Server) writeNoProof(w http.ResponseWriter, r *http.Request) {
	why := s.noProof
	if why == "" {
		why = "attestation is off"
	}
	s.fail(w, r, &apiError{http.StatusNotFound, "invalid_request_error", "no_proof", "", "NO PROOF: this server can't prove what it runs.  Why: " + why})
}

// evidenceWaiting: requests for evidence that may wait for the one being answered.
const evidenceWaiting = 4

// turns lets one request through at a time and a few wait; the rest are
// turned away. The TPM takes up to seconds for one answer: without this one
// client could queue up hours of work for it, also after it has gone.
type turns struct{ wait, one chan struct{} }

func newTurns(waiting int) turns {
	return turns{make(chan struct{}, waiting+1), make(chan struct{}, 1)}
}

// take -> the function that ends the turn; nil: too many wait, or ctx ended.
func (t turns) take(ctx context.Context) func() {
	select {
	case t.wait <- struct{}{}:
	default:
		return nil
	}
	select {
	case t.one <- struct{}{}:
		return func() { <-t.one; <-t.wait }
	case <-ctx.Done():
		<-t.wait
		return nil
	}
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

// protected: a server that asks for neither a token nor a client certificate starts only when
// somebody has said that this is meant, on every address: a container's port, a proxy or a tunnel
// makes loopback everybody's.
func protected(c Config) error {
	if c.APIKey != "" || c.TLSClientCA != "" || c.NoAPIKey {
		return nil
	}
	return errors.New(`no token is set, so everyone who reaches the port could use this server. It does not start. Choose one:
  with a token:      export TIE_API_KEY=$(openssl rand -hex 32)    # docker run: add  -e TIE_API_KEY
  open, on purpose:  export TIE_NO_API_KEY=1                       # docker run: add  -e TIE_NO_API_KEY=1`)
}

func loopback(listen string) bool {
	host, _, err := net.SplitHostPort(listen)
	if err != nil {
		return false
	}
	ip := net.ParseIP(host)
	return host == "localhost" || ip != nil && ip.IsLoopback()
}
