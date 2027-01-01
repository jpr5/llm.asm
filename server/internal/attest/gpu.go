package attest

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
)

// GPUReport is a report signed by an NVIDIA GPU: which chip answered a nonce,
// and what it measured of its own firmware and settings. It names neither the
// machine the GPU is in nor anything the GPU computed. The server serves one
// beside what the platform signs, when the machine has such a GPU in confidential
// mode (docs/ATTESTATION.md, "NVIDIA GPU reports").
type GPUReport struct {
	// Report: the SPDM 1.1 GET_MEASUREMENTS request and the GPU's signed
	// response, one after the other, as NVIDIA's driver returns them.
	Report []byte `json:"report"`
	// Chain: the certificates (PEM) from the key that signed the report up,
	// as the driver returns them. The verifier trusts its own copy of
	// NVIDIA's root, not the one in here.
	Chain string `json:"chain"`
	// Session: from the no-OS image, which opens the session with the GPU itself: the
	// messages that opened it, up to the GPU's half of the key exchange, and the
	// GPU's signature over them, 96 bytes. It is measured (GPUSessionEvent).
	Session []byte `json:"session,omitempty"`
}

const gpuNonceLabel = "TIE GPU nonce v1\x00"

// GPUNonce is what the GPU is asked to sign for a client's nonce: a hash over
// it and the measurements (replayed from zero, so the TLS and receipt keys
// among them). A report made for another request, or for a server that
// measured something else, does not carry it.
func GPUNonce(nonce, value []byte) []byte { return GPUNonceOver(QualifyingData(nonce), value) }

// GPUNonceOver is the same for what the TPM signs in place of a nonce alone
// (ReceiptBinding).
func GPUNonceOver(signed, value []byte) []byte {
	h := sha256.New()
	h.Write([]byte(gpuNonceLabel))
	h.Write(signed)
	h.Write(value)
	return h.Sum(nil)
}

const (
	gpuReportLabel = "TIE GPU report v1\x00"
	withGPULabel   = "TIE evidence with a GPU v1\x00"
)

// Digest is over all of the report: every part with its length before it.
func (r *GPUReport) Digest() []byte {
	h := sha256.New()
	h.Write([]byte(gpuReportLabel))
	for _, b := range [][]byte{r.Report, []byte(r.Chain), r.Session} {
		h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(b))))
		h.Write(b)
	}
	return h.Sum(nil)
}

// WithGPU is what the platform signs in place of QualifyingData(nonce) when a GPU's report goes with the evidence.
// The GPU signs for the nonce and the measurements, and all of that is in the evidence for everybody to read: the owner
// of another genuine GPU can have it sign the same. So the CPU maker, the TPM or Google has to sign which report
// it was, and then none can be put in, exchanged or cut out. Without a GPU they sign QualifyingData(nonce), as
// ever: that says that there was none, but for a server up to v0.9.3 on google-vtpm, which didn't have its report signed for.
//
// The two can't be taken for each other: this is a SHA-256 of 91 bytes, a nonce has 64 at the most, and a server
// that is asked for more refuses.
func WithGPU(nonce []byte, r *GPUReport) []byte {
	b := append([]byte(withGPULabel), QualifyingData(nonce)...)
	s := sha256.Sum256(append(b, r.Digest()...))
	return s[:]
}

// gpuReport has the GPU sign for a client's nonce and these measurements.
func (d *Device) gpuReport(nonce []byte) (*GPUReport, error) {
	value, err := Replay(make([]byte, 32), d.events)
	if err != nil {
		return nil, err
	}
	r, err := d.opt.GPU(GPUNonce(nonce, value))
	if err != nil {
		return nil, fmt.Errorf("the GPU's report: %v", err)
	}
	return r, nil
}

// tryGPU: a server whose GPU gives no report stops at its start, not at the first question.
func (d *Device) tryGPU() error {
	if d.opt.GPU == nil {
		return nil
	}
	_, err := d.gpuReport(make([]byte, 32))
	return err
}
