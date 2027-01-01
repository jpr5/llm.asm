//go:build !attest

package main

// A plain go build has no attestation and links no TPM code: TIE_ATTEST=1
// stops the server at start, GET /v1/attestation answers 404. attest.go
// (-tags attest, as in every image) is the real thing.

import (
	"crypto/x509"
	"log/slog"
	"net/http"
)

const attestBuilt = false

type attDevice struct{}

func (*attDevice) Close() error { return nil }

// SignReceipt is never called: without attestation there is no attDevice and
// a receipt is not signed.
func (*attDevice) SignReceipt(b []byte) []byte { return b }

func startAttestation(Config, *slog.Logger, *x509.Certificate) (*attDevice, error) {
	return nil, errNoAttest
}

func findProof(*Config) string { return "this server was built without attestation" }

func (s *Server) handleAttestation(w http.ResponseWriter, r *http.Request) { s.writeNoProof(w, r) }
