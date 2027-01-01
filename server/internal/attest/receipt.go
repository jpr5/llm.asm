package attest

// Signed replay receipts (docs/RECEIPTS.md, "Signed receipts"). At start the
// server makes an Ed25519 key in memory and measures it as the "receipt"
// event, as it measures the key of its TLS certificate, so the evidence of
// that start names it. Every receipt is signed with it. The key is never
// written anywhere: when the server stops, no more receipts of that start can
// be made. crypto/ed25519 does the signing; nothing is implemented here.

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"

	"llm-asm/server/internal/once"
)

// ReceiptEvent is the name of the receipt key's measurement.
const ReceiptEvent = "receipt"

// ReceiptAlg is the one signature algorithm.
const ReceiptAlg = "ed25519"

// ReceiptSignature is the last member, "signature", of a signed receipt. What
// is signed is the receipt without it: the bytes a server that does not
// attest would have written.
type ReceiptSignature struct {
	Alg string `json:"alg"`
	// Key: the public key, SubjectPublicKeyInfo (DER). Its SHA-256 is the
	// receipt event of the evidence it belongs to.
	Key   []byte `json:"key"`
	Value []byte `json:"value"`
}

// KeyDigest is the receipt event's digest for the key.
func (s *ReceiptSignature) KeyDigest() []byte {
	d := sha256.Sum256(s.Key)
	return d[:]
}

// Verify: the signature over signed is the key's.
func (s *ReceiptSignature) Verify(signed []byte) error {
	if s.Alg != ReceiptAlg {
		return fmt.Errorf("algorithm %q, want %q", s.Alg, ReceiptAlg)
	}
	k, err := x509.ParsePKIXPublicKey(s.Key)
	if err != nil {
		return err
	}
	pub, ok := k.(ed25519.PublicKey)
	if !ok {
		return fmt.Errorf("the key is not an Ed25519 key (%T)", k)
	}
	if !ed25519.Verify(pub, signed, s.Value) {
		return errors.New("the signature does not fit: the receipt was changed, or another key signed it")
	}
	return nil
}

// newReceiptKey makes the key of this start and its measurement.
func (d *Device) newReceiptKey() (File, error) {
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return File{}, fmt.Errorf("receipt key: %v", err)
	}
	if d.receiptPub, err = x509.MarshalPKIXPublicKey(pub); err != nil {
		return File{}, fmt.Errorf("receipt key: %v", err)
	}
	d.receiptKey = priv
	h := sha256.Sum256(d.receiptPub)
	return File{Name: ReceiptEvent, Digest: h[:]}, nil
}

// SignReceipt returns the receipt (one JSON object without blanks) with its
// signature as the last member.
func (d *Device) SignReceipt(receipt []byte) []byte {
	// a struct of a string and two byte slices always marshals
	sig, _ := json.Marshal(ReceiptSignature{Alg: ReceiptAlg, Key: d.receiptPub, Value: ed25519.Sign(d.receiptKey, receipt)})
	out := append([]byte(nil), receipt[:len(receipt)-1]...)
	out = append(append(out, `,"signature":`...), sig...)
	return append(out, '}')
}

// ErrUnsigned: a receipt without a signature.
var ErrUnsigned = errors.New("the receipt is not signed: the server that made it did not attest, or the signature was taken out")

// SplitReceipt takes a signed receipt apart: the bytes that were signed, and
// the signature. raw is the receipt or the whole answer that carried it.
// Blanks between the parts of the JSON do not matter; anything else that
// differs from what the server wrote (the order of the keys, too) is a
// change, and Verify says so.
func SplitReceipt(raw []byte) ([]byte, *ReceiptSignature, error) {
	c, err := ReceiptBytes(raw)
	if err != nil {
		return nil, nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(c))
	if t, err := dec.Token(); err != nil || t != json.Delim('{') {
		return nil, nil, errors.New("the receipt is not a JSON object")
	}
	for dec.More() {
		end := dec.InputOffset() // of the member before
		name, err := dec.Token()
		if err != nil {
			return nil, nil, fmt.Errorf("receipt: %v", err)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, nil, fmt.Errorf("receipt: %v", err)
		}
		if name != "signature" {
			continue
		}
		if dec.More() {
			return nil, nil, errors.New("the signature is not the receipt's last member")
		}
		sig := &ReceiptSignature{}
		if err := once.Unmarshal(v, sig); err != nil {
			return nil, nil, fmt.Errorf("the receipt's signature: %v", err)
		}
		return append(append([]byte(nil), c[:end]...), '}'), sig, nil
	}
	return nil, nil, ErrUnsigned
}

// ReceiptBytes is the receipt as the server wrote it, without blanks. raw is
// the receipt or the whole answer that carried it.
func ReceiptBytes(raw []byte) ([]byte, error) {
	var top map[string]json.RawMessage
	if err := once.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("receipt: %v", err)
	}
	if _, ok := top["spec"]; !ok {
		if raw, ok = top["receipt"]; !ok {
			return nil, errors.New("no receipt in it")
		}
	}
	var c bytes.Buffer
	if err := json.Compact(&c, raw); err != nil {
		return nil, fmt.Errorf("receipt: %v", err)
	}
	return c.Bytes(), nil
}
