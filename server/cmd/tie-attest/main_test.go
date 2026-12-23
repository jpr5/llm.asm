package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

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
