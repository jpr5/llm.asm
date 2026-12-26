package verify

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/x509"
	_ "embed"
	"encoding/pem"
	"errors"
	"fmt"
	"time"
)

// NVIDIA's two certificates between its root and a GB202 (RTX PRO 6000
// Blackwell). The GPU doesn't send them. From the report of a real one
// (testdata/google-g4-gpu.json); NVIDIA's open driver has the same two.
//
//go:embed nvidia-gb202.pem
var nvidiaGB202 string

// SessionKey checks the certificates that a GPU gives when a session is opened
// (package spdm: the chip's own, then the one that signs) up to NVIDIA's root,
// as checkGPU does for a report. It returns the key that signs, and the whole
// chain as GPUReport.Chain has it, for the reports of this session.
//
// NVIDIA's driver checks that a chain is well signed, and leaves it to others
// whether the root is NVIDIA's. Here nothing goes to the GPU before that.
func SessionKey(certs [][]byte, now time.Time) (*ecdsa.PublicKey, string, error) {
	return sessionKey(certs, nvidiaGB202+string(nvidiaDeviceRoot), nil, now)
}

func sessionKey(certs [][]byte, above string, roots *x509.CertPool, now time.Time) (*ecdsa.PublicKey, string, error) {
	if len(certs) != 2 {
		return nil, "", fmt.Errorf("the GPU gives %d certificates, not its two", len(certs))
	}
	var chain string
	for _, c := range [][]byte{certs[1], certs[0]} {
		if _, err := x509.ParseCertificate(c); err != nil {
			return nil, "", err
		}
		chain += string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c}))
	}
	chain += above
	path, chip, err := gpuSigner(chain, roots, now)
	if err != nil {
		return nil, "", err
	}
	if chip != "GB20X" {
		return nil, "", fmt.Errorf("the GPU is a %s, and this driver knows only GB202", chip)
	}
	key, ok := path[0].PublicKey.(*ecdsa.PublicKey)
	if !ok || key.Curve != elliptic.P384() {
		return nil, "", errors.New("the key is not ECDSA P-384")
	}
	return key, chain, nil
}
