package spdm

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/hmac"
	"crypto/sha512"
	"encoding/binary"
	"errors"
	"math"
)

const hashSize = sha512.Size384

func hash(parts ...[]byte) []byte {
	h := sha512.New384()
	for _, p := range parts {
		h.Write(p)
	}
	return h.Sum(nil)
}

func mac(key, data []byte) []byte {
	h := hmac.New(sha512.New384, key)
	h.Write(data)
	return h.Sum(nil)
}

// expand is HKDF-Expand with DSP0274's info: the length, "spdm1.1 ", the label
// and a transcript's hash.
func expand(secret []byte, label string, context []byte, n int) []byte {
	info := binary.LittleEndian.AppendUint16(nil, uint16(n))
	info = append(append(append(info, "spdm1.1 "...), label...), context...)
	out, err := hkdf.Expand(sha512.New384, secret, string(info), n)
	if err != nil {
		panic(err) // n is one of ours
	}
	return out
}

func extract(secret, salt []byte) []byte {
	out, err := hkdf.Extract(sha512.New384, secret, salt)
	if err != nil {
		panic(err)
	}
	return out
}

// Direction is one way of a session: a key, an IV and the number of the next
// record, which both ends count and nobody sends.
type Direction struct {
	secret []byte // of which the next key is made
	aead   cipher.AEAD
	iv     []byte
	next   uint64
}

// NewDirection makes the key and the IV of a traffic secret.
func NewDirection(secret []byte) *Direction {
	c, err := aes.NewCipher(expand(secret, "key", nil, 32))
	if err != nil {
		panic(err)
	}
	a, err := cipher.NewGCM(c)
	if err != nil {
		panic(err)
	}
	return &Direction{secret: secret, aead: a, iv: expand(secret, "iv", nil, 12)}
}

// Update is the direction after a KEY_UPDATE.
func (d *Direction) Update() *Direction {
	return NewDirection(expand(d.secret, "traffic upd", nil, hashSize))
}

func (d *Direction) nonce() ([]byte, error) {
	if d.next == math.MaxUint64 {
		return nil, errors.New("spdm: a key has done all the records it may")
	}
	n := append([]byte(nil), d.iv...)
	binary.LittleEndian.PutUint64(n, binary.LittleEndian.Uint64(n)^d.next)
	d.next++
	return n, nil
}

const recordHeader = 6 // session 4, length 2

// Seal makes a record of DSP0277: the session's number and the length in the
// clear, then the message's own length and the message, encrypted, and the tag.
func (d *Direction) Seal(session uint32, msg []byte) ([]byte, error) {
	if len(msg) > math.MaxUint16-18 {
		return nil, errors.New("spdm: a message too long for a record")
	}
	iv, err := d.nonce()
	if err != nil {
		return nil, err
	}
	rec := binary.LittleEndian.AppendUint32(nil, session)
	rec = binary.LittleEndian.AppendUint16(rec, uint16(2+len(msg)+16))
	plain := append(binary.LittleEndian.AppendUint16(nil, uint16(len(msg))), msg...)
	return d.aead.Seal(rec, iv, plain, rec[:recordHeader]), nil
}

// ErrRecord: a record that is not the other side's next one.
var ErrRecord = errors.New("spdm: a record is not the other side's next one: changed, repeated, missing or out of order")

// Open is Seal's other end. rec is not shared memory any more.
func (d *Direction) Open(session uint32, rec []byte) ([]byte, error) {
	if len(rec) < recordHeader+2+16 || binary.LittleEndian.Uint32(rec) != session || int(binary.LittleEndian.Uint16(rec[4:])) != len(rec)-recordHeader {
		return nil, ErrRecord
	}
	iv, err := d.nonce()
	if err != nil {
		return nil, err
	}
	plain, err := d.aead.Open(nil, iv, rec[recordHeader:], rec[:recordHeader])
	if err != nil {
		return nil, ErrRecord
	}
	n := int(binary.LittleEndian.Uint16(plain))
	if n > len(plain)-2 {
		return nil, ErrRecord
	}
	return plain[2 : 2+n], nil
}

// Schedule is a session's key schedule, the same on both sides (DSP0274,
// 1.1). It starts with the key exchange's secret.
type Schedule struct{ handshake []byte }

// NewSchedule takes the X of the shared point.
func NewSchedule(shared []byte) *Schedule {
	return &Schedule{extract(shared, make([]byte, hashSize))}
}

// Phase is what both sides hold for one phase of the session.
type Phase struct {
	Request, Response                 *Direction
	RequestFinished, ResponseFinished []byte // keys of the two proofs that end the handshake
}

// Handshake gives the keys for FINISH, from the transcript up to the card's signature.
func (s *Schedule) Handshake(th1 []byte) Phase {
	req, rsp := expand(s.handshake, "req hs data", th1, hashSize), expand(s.handshake, "rsp hs data", th1, hashSize)
	return Phase{NewDirection(req), NewDirection(rsp), expand(req, "finished", nil, hashSize), expand(rsp, "finished", nil, hashSize)}
}

// Data gives the keys for all that follows, from the whole transcript, and the
// secret that the card's other keys are made of.
func (s *Schedule) Data(th2 []byte) (Phase, []byte) {
	master := extract(make([]byte, hashSize), expand(s.handshake, "derived", nil, hashSize))
	clear(s.handshake)
	return Phase{Request: NewDirection(expand(master, "req app data", th2, hashSize)), Response: NewDirection(expand(master, "rsp app data", th2, hashSize))},
		expand(master, "exp master", th2, hashSize)
}
