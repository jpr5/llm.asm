//go:build nohttps

package main

import (
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// A server without the module starts with nothing that asks for HTTPS, and says why; and nobody gets past a client certificate that is asked for.
func TestNoHTTPS(t *testing.T) {
	for _, c := range []Config{{TLSCert: "a", TLSKey: "b"}, {TLSCert: "a"}, {TLSKey: "b"}, {TLSClientCA: "c"}} {
		if tc, r, err := newTLSConfig(c, slog.Default()); tc != nil || r != nil || err == nil || !strings.Contains(err.Error(), "built without https") {
			t.Errorf("%+v: %v", c, err)
		}
	}
	if tc, r, err := newTLSConfig(Config{}, slog.Default()); tc != nil || r != nil || err != nil {
		t.Errorf("plain HTTP: %v", err)
	}
	s := NewServer(testConfig(), newFake("x"), slog.Default())
	w := httptest.NewRecorder()
	s.requireClientCert(http.NotFoundHandler()).ServeHTTP(w, httptest.NewRequest("GET", "/healthz", nil))
	if w.Code != http.StatusUnauthorized {
		t.Errorf("without a certificate: %d", w.Code)
	}
}
