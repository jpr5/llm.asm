package attest

import "crypto/sha256"

// GPUReport is a report signed by an NVIDIA GPU: which chip answered a nonce,
// and what it measured of its own firmware and settings. It names neither the
// machine the GPU is in nor anything the GPU computed. The server serves one
// on google-vtpm (docs/ATTESTATION.md, "NVIDIA GPU reports").
type GPUReport struct {
	// Report: the SPDM 1.1 GET_MEASUREMENTS request and the GPU's signed
	// response, one after the other, as NVIDIA's driver returns them.
	Report []byte `json:"report"`
	// Chain: the certificates (PEM) from the key that signed the report up,
	// as the driver returns them. The verifier trusts its own copy of
	// NVIDIA's root, not the one in here.
	Chain string `json:"chain"`
}

const gpuNonceLabel = "TIE GPU nonce v1\x00"

// GPUNonce is what the GPU is asked to sign for a client's nonce: a hash over
// it and the measurements (replayed from zero, so the TLS and receipt keys
// among them). A report made for another request, or for a server that
// measured something else, does not carry it.
func GPUNonce(nonce, value []byte) []byte {
	h := sha256.New()
	h.Write([]byte(gpuNonceLabel))
	h.Write(QualifyingData(nonce))
	h.Write(value)
	return h.Sum(nil)
}
