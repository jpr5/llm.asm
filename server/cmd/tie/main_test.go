package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// The client records the key of the server certificate it connected to,
// which is what the measured tls event is checked against; without
// --insecure-tls a certificate no CA signed is refused with a hint.
func TestClientRecordsTLSKey(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("{}")) }))
	defer ts.Close()
	if _, err := newClient(false).request("GET", ts.URL, "", nil); err == nil || !strings.Contains(err.Error(), "--insecure-tls") {
		t.Fatalf("self-signed accepted or no hint: %v", err)
	}
	c := newClient(true)
	if _, err := c.request("GET", ts.URL, "", nil); err != nil {
		t.Fatal(err)
	}
	if want := attest.TLSKeyDigest(ts.Certificate()); !bytes.Equal(c.peer, want) {
		t.Fatalf("peer key %x, want %x", c.peer, want)
	}
}

// Evidence comes over the connection whose key is checked, not from where that
// server points; the token goes nowhere else either.
func TestClientFollowsNoRedirect(t *testing.T) {
	asked := false
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { asked = true; w.Write([]byte("{}")) }))
	defer plain.Close()
	ts := httptest.NewTLSServer(http.RedirectHandler(plain.URL+"/v1/attestation", http.StatusFound))
	defer ts.Close()
	if _, err := newClient(true).request("GET", ts.URL, "secret", nil); err == nil || !strings.Contains(err.Error(), "redirects to "+plain.URL) || asked {
		t.Fatalf("followed: %v, %v", asked, err)
	}
}

// A server that holds evidence back from strangers is asked again, and gets the token only
// when patience is over.
func TestVerifyHeldBack(t *testing.T) {
	defer func(d time.Duration) { patience = d }(patience)
	for name, c := range map[string]struct {
		held     int // how many times without the token
		again    string
		patience time.Duration
		token    string
		want     []string // what was sent
	}{
		"once":            {1, "1", 5 * time.Second, "secret", []string{"", ""}},
		"for good":        {99, "1", 1500 * time.Millisecond, "secret", []string{"", "", "Bearer secret"}},
		"for long":        {99, "4000", time.Minute, "secret", []string{"", "Bearer secret"}},
		"without a token": {99, "", 1500 * time.Millisecond, "", []string{"", ""}},
		"a slow answer":   {98, "1", 1500 * time.Millisecond, "secret", []string{"", "Bearer secret"}},
	} {
		t.Run(name, func(t *testing.T) {
			patience = c.patience
			var sent []string
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				a := r.Header.Get("Authorization")
				if sent = append(sent, a); a == "" && len(sent) <= c.held {
					if c.held == 98 { // (its own time counts, too)
						time.Sleep(700 * time.Millisecond)
					}
					w.Header().Set("Retry-After", c.again)
					http.Error(w, "held back", http.StatusTooManyRequests)
					return
				}
				w.Write([]byte("no evidence"))
			}))
			defer ts.Close()
			_, err := cmdVerify([]string{"--attest", ts.URL, "--token", c.token})
			if err == nil || strings.Contains(err.Error(), "held back") != (c.token == "") || !slices.Equal(sent, c.want) {
				t.Errorf("sent %q: %v", sent, err)
			}
		})
	}
}
