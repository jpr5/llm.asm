//go:build nohttps

package main

// A server without the module that serves HTTPS: whoever gives it a certificate hears so, and it doesn't start.

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"log/slog"
	"net/http"
	"time"
)

type certReloader struct{}

func (*certReloader) measured(bool) *x509.Certificate      { return nil }
func (*certReloader) watch(context.Context, time.Duration) {}

func newTLSConfig(c Config, _ *slog.Logger) (*tls.Config, *certReloader, error) {
	if c.TLSCert != "" || c.TLSKey != "" || c.TLSClientCA != "" {
		return nil, nil, errors.New("TIE_TLS_CERT, TIE_TLS_KEY, TIE_TLS_CLIENT_CA: this server was built without https (make HTTPS=1)")
	}
	return nil, nil, nil
}

// requireClientCert: nobody has one here (newTLSConfig ends the start before this)
func (s *Server) requireClientCert(http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.fail(w, r, &apiError{http.StatusUnauthorized, "invalid_request_error", "client_certificate_required", "", "a client certificate is required"})
	})
}
