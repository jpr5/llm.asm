// Package gpucc puts work and data into an NVIDIA GPU in confidential mode:
// it encrypts and signs what a channel of the GPU reads from shared memory,
// and decrypts what a copy engine writes there. docs/GPU-CC.md describes the
// scheme. The cryptography is Go's standard library: AES-256-GCM and
// HMAC-SHA-256; this package only counts IVs and lays out bytes.
package gpucc

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"errors"
)

const (
	TagSize  = 16 // AES-GCM's
	SignSize = 32 // HMAC-SHA-256's
	ivSize   = 12

	// KeysSize is the size of a channel's keys as the driver returns them:
	// {iv, key, IV mask} for what the CPU encrypts, then either the same for
	// what it decrypts (a copy channel) or {nonce, key} for what it signs (a
	// security-engine channel), then which of the two it is.
	KeysSize = 124
)

// ErrSpent: the channel's 32-bit message counter is used up. The driver must
// rotate the channel's IV before anything more is encrypted with this key.
var ErrSpent = errors.New("gpucc: the channel's IVs are used up")

// ErrAuth: what came from the GPU does not carry the tag for the next IV: it
// was changed, replayed, reordered or not written yet.
var ErrAuth = errors.New("gpucc: a message from the GPU did not verify")

// gcm is one direction of a channel: a key, a 96-bit IV whose first 32 bits
// count the messages, and a mask the IV is XORed with.
type gcm struct {
	aead cipher.AEAD
	iv   [ivSize]byte
	mask [ivSize]byte
}

func newGCM(b []byte) (*gcm, error) { // iv, key, mask
	c, err := aes.NewCipher(b[ivSize : ivSize+32])
	if err != nil {
		return nil, err
	}
	a, err := cipher.NewGCM(c)
	if err != nil {
		return nil, err
	}
	g := &gcm{aead: a}
	copy(g.iv[:], b)
	copy(g.mask[:], b[ivSize+32:])
	return g, nil
}

// next counts one message and returns its IV. Both ends count, so an IV is
// never sent and never used twice.
func (g *gcm) next() ([]byte, error) {
	n := binary.LittleEndian.Uint32(g.iv[:])
	if n == ^uint32(0) {
		return nil, ErrSpent
	}
	binary.LittleEndian.PutUint32(g.iv[:], n+1)
	iv := make([]byte, ivSize)
	for i := range iv {
		iv[i] = g.iv[i] ^ g.mask[i]
	}
	return iv, nil
}

// Keys is a channel's key material on the CPU's side.
type Keys struct {
	enc     *gcm
	dec     *gcm // a copy channel's
	signKey []byte
	nonce   [32]byte // the first 192 bits count the signatures
}

// ParseKeys reads the driver's key bundle and wipes it.
func ParseKeys(b []byte) (*Keys, error) {
	if len(b) < KeysSize {
		return nil, errors.New("gpucc: short key bundle")
	}
	defer clear(b[:KeysSize])
	var zero [32]byte
	if hmac.Equal(b[12:44], zero[:]) {
		return nil, errors.New("gpucc: the channel has no key")
	}
	k := &Keys{}
	var err error
	if k.enc, err = newGCM(b[:56]); err != nil {
		return nil, err
	}
	if b[120] != 0 {
		copy(k.nonce[:], b[56:88])
		k.signKey = append([]byte(nil), b[88:120]...)
		return k, nil
	}
	k.dec, err = newGCM(b[56:112])
	return k, err
}

// Signs says whether the channel is a security engine's.
func (k *Keys) Signs() bool { return k.signKey != nil }

// Seal encrypts plain into dst (as long) and its tag into tag. The GPU must
// decrypt messages in the order they were sealed.
func (k *Keys) Seal(dst, tag, plain []byte) error {
	iv, err := k.enc.next()
	if err != nil {
		return err
	}
	out := k.enc.aead.Seal(nil, iv, plain, nil)
	copy(dst, out[:len(plain)])
	copy(tag, out[len(plain):])
	return nil
}

// Open decrypts the GPU's next message. It copies the shared memory first, so
// what is checked is what is returned.
func (k *Keys) Open(sealed, tag []byte) ([]byte, error) {
	if k.dec == nil {
		return nil, errors.New("gpucc: the channel does not encrypt for the CPU")
	}
	iv, err := k.dec.next()
	if err != nil {
		return nil, err
	}
	in := make([]byte, 0, len(sealed)+TagSize)
	in = append(append(in, sealed...), tag[:TagSize]...)
	out, err := k.dec.aead.Open(in[:0], iv, in, nil)
	if err != nil {
		return nil, ErrAuth
	}
	return out, nil
}

// sign returns the tag of a security engine's operation: HMAC-SHA-256 over
// the operation's methods and the next nonce.
func (k *Keys) sign(methods []byte) ([]byte, error) {
	if k.signKey == nil {
		return nil, errors.New("gpucc: the channel does not sign")
	}
	i := 0
	for ; i < 24; i++ {
		k.nonce[i]++
		if k.nonce[i] != 0 {
			break
		}
	}
	if i == 24 {
		return nil, ErrSpent
	}
	m := hmac.New(sha256.New, k.signKey)
	m.Write(methods)
	m.Write(k.nonce[:])
	return m.Sum(nil), nil
}
