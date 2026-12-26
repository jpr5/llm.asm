// Package spdm opens a session with an NVIDIA GPU in confidential mode the way
// the GPU's firmware wants it from a driver: SPDM 1.1 (DMTF DSP0274) with
// secured messages (DSP0277), one set of algorithms, no login of the host. The
// session gives a secret of which all other keys of the GPU are made (package
// gpucc, keys.go), and the GPU's signed report. docs/GPU-CC.md has the steps.
//
// Written from DMTF's two standards and from what NVIDIA's open kernel module
// does with them (595.112.07, src/nvidia/src/kernel/gpu/spdm, MIT). The
// cryptography is Go's standard library; this package lays out bytes, keeps the
// transcript and compares. No GPU has seen it yet: it runs against DMTF's own
// libspdm and against a model of the GPU (gpucctest).
package spdm

import (
	"bytes"
	"crypto/ecdh"
	"crypto/ecdsa"
	"crypto/hmac"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/big"
)

var le = binary.LittleEndian

const version = 0x11

// Message codes: a request's, and its answer's is 0x80 less.
const (
	getCertificate  = 0x82
	getVersion      = 0x84
	getMeasurements = 0xe0
	getCapabilities = 0xe1
	negotiate       = 0xe3
	keyExchange     = 0xe4
	finish          = 0xe5
	heartbeat       = 0xe8
	keyUpdate       = 0xe9
	errorCode       = 0x7f
)

// The capabilities. Ours are what NVIDIA's driver says on Blackwell. The GPU
// has to say exactly its set: also that it could check a host's certificate
// (0x100), which on Blackwell it doesn't ask for.
const (
	hostCaps = 0x72c2 // certificates, encryption, MACs, key exchange, encapsulated requests, heartbeat, key update
	cardCaps = 0x73f2 // the same, signed and fresh measurements, and 0x100
)

// Algorithms: ECDSA and ECDHE on P-384, SHA-384, AES-256-GCM.
const (
	asymP384    = 0x80
	hashSHA384  = 0x2
	measuredBy  = 0x4 // SHA-384, in the numbering of measurements
	dheP384     = 0x10
	aeadAES256  = 0x2
	scheduleOne = 0x1
	pointSize   = 96
	signSize    = 96
)

// HeartbeatSeconds is the period the GPU has to answer with. Half of it is a good pace.
const HeartbeatSeconds = 4

const (
	maxChain = 0x1000 // of certificates
	chunk    = 0x1000 // of it, for one GET_CERTIFICATE, as NVIDIA's driver asks
)

// Kind of a frame (NVIDIA's header).
const (
	Normal      = 0 // SPDM in the clear
	Secured     = 1 // SPDM in a record of the session
	Application = 2 // other bytes in a record of the session
)

const (
	frameHeader  = 12
	frameVersion = 0x10
	// FrameSize is the most the GPU takes and gives, header included.
	FrameSize = 0x1200
)

// Frame puts NVIDIA's header before a message: kind, length, version.
func Frame(kind uint32, msg []byte) ([]byte, error) {
	if frameHeader+len(msg) > FrameSize {
		return nil, fmt.Errorf("spdm: a message of %d bytes is too long for the GPU's buffer", len(msg))
	}
	b := le.AppendUint32(nil, kind)
	b = le.AppendUint32(b, uint32(len(msg)))
	return append(le.AppendUint32(b, frameVersion), msg...), nil
}

// Unframe takes the header off. What follows the message is left out.
func Unframe(b []byte) (kind uint32, msg []byte, err error) {
	if len(b) < frameHeader || le.Uint32(b[8:]) != frameVersion || uint64(le.Uint32(b[4:])) > uint64(min(len(b), FrameSize)-frameHeader) {
		return 0, nil, errors.New("spdm: that is no frame of the GPU's")
	}
	return le.Uint32(b), b[frameHeader : frameHeader+le.Uint32(b[4:])], nil
}

// Config is what Open needs.
type Config struct {
	// Exchange sends a frame to the GPU and returns its answer, in memory
	// that nobody else can change.
	Exchange func(frame []byte) ([]byte, error)
	// Trust checks the certificates the GPU gave (DER, the one that signs
	// last) up to a root of its own, and returns the signing key. Nothing
	// secret has been sent before.
	Trust func(certs [][]byte) (*ecdsa.PublicKey, error)
	Rand  io.Reader // nil: crypto/rand
}

// Session is an open session.
type Session struct {
	c     Config
	id    uint32
	keys  Phase
	err   error // the first failure; nothing goes on after it
	Certs [][]byte
	// Export is the secret of which both sides make the GPU's other keys.
	// Take it once, then clear it.
	Export []byte
}

// ErrHostLogin: the GPU wants the host to prove who it is. The Hopper driver
// does so with a key of NVIDIA's; TIE has none and takes none.
var ErrHostLogin = errors.New("spdm: the GPU asks the host for a certificate, and TIE has none")

// Refused is an ERROR message: the GPU's code for why it did not do a request.
type Refused struct{ Request, Code, Data byte }

func (e Refused) Error() string {
	return fmt.Sprintf("spdm: the GPU refuses request %#x: error %#x, %#x", e.Request, e.Code, e.Data)
}

func header(code, p1, p2 byte) []byte { return []byte{version, code, p1, p2} }

// plain exchanges one message without a session, and checks the answer's head.
func (c *Config) plain(req []byte, least int) ([]byte, error) {
	f, err := Frame(Normal, req)
	if err != nil {
		return nil, err
	}
	if f, err = c.Exchange(f); err != nil {
		return nil, err
	}
	kind, rsp, err := Unframe(f)
	if err != nil {
		return nil, err
	}
	if kind != Normal {
		return nil, fmt.Errorf("spdm: an answer of kind %d before there is a session", kind)
	}
	return rsp, head(req, rsp, least)
}

func head(req, rsp []byte, least int) error {
	switch {
	case len(rsp) < 4:
		return errors.New("spdm: a cut answer")
	case rsp[1] == errorCode:
		return Refused{req[1], rsp[2], rsp[3]}
	case rsp[0] != req[0] || rsp[1] != req[1]&0x7f:
		return fmt.Errorf("spdm: the answer to %#x is %#x of version %#x", req[1], rsp[1], rsp[0])
	case len(rsp) < least:
		return fmt.Errorf("spdm: the answer to %#x is cut", req[1])
	}
	return nil
}

func table(kind byte, alg uint16) []byte { return le.AppendUint16([]byte{kind, 0x20}, alg) }

// hello agrees on the version, the capabilities and the algorithms. It takes
// one set of each. vca is the transcript of it.
func (c *Config) hello() (vca []byte, err error) {
	ask := func(req []byte, least int) []byte {
		if err != nil {
			return nil
		}
		var rsp []byte
		if rsp, err = c.plain(req, least); err == nil {
			vca = append(append(vca, req...), rsp...)
		}
		return rsp
	}
	v := ask([]byte{0x10, getVersion, 0, 0}, 6)
	if err != nil {
		return nil, err
	}
	n, has := int(v[5]), false
	if len(v) != 6+2*n {
		return nil, errors.New("spdm: a list of versions of the wrong length")
	}
	for i := range n {
		has = has || v[7+2*i] == version
	}
	if !has {
		return nil, fmt.Errorf("spdm: the GPU does not speak version 1.1: %x", v[6:])
	}

	caps := ask(le.AppendUint32(append(header(getCapabilities, 0, 0), 0, 31, 0, 0), hostCaps), 12)
	if err != nil {
		return nil, err
	}
	if len(caps) != 12 || caps[5] != 31 || le.Uint32(caps[8:]) != cardCaps {
		return nil, fmt.Errorf("spdm: capabilities this driver does not know: %x", caps[4:])
	}

	req := append(header(negotiate, 3, 0), 44, 0, 1, 0)
	req = le.AppendUint32(le.AppendUint32(req, asymP384), hashSHA384)
	req = append(req, make([]byte, 16)...)
	want := append(append(table(2, dheP384), table(3, aeadAES256)...), table(5, scheduleOne)...)
	a := ask(append(req, want...), 36)
	if err != nil {
		return nil, err
	}
	// The GPU may list more tables than it was asked for only with nothing chosen in them.
	good := int(le.Uint16(a[4:])) == len(a) && a[6] == 1 && le.Uint32(a[8:]) == measuredBy && le.Uint32(a[12:]) == asymP384 &&
		le.Uint32(a[16:]) == hashSHA384 && a[32] == 0 && a[33] == 0 && len(a) == 36+4*int(a[2])
	if good {
		var got []byte
		for t := a[36:]; len(t) > 0; t = t[4:] {
			if t[1] != 0x20 {
				good = false
			} else if le.Uint16(t[2:]) != 0 {
				got = append(got, t[:4]...)
			}
		}
		good = good && bytes.Equal(got, want)
	}
	if !good {
		return nil, fmt.Errorf("spdm: the GPU chose other algorithms: %x", a)
	}
	return vca, nil
}

// certificates fetches the chain of slot 0: what is hashed into the
// transcript, and the certificates in it.
func (c *Config) certificates() (raw []byte, certs [][]byte, err error) {
	for want := chunk; ; {
		req := le.AppendUint16(header(getCertificate, 0, 0), uint16(len(raw)))
		rsp, err := c.plain(le.AppendUint16(req, uint16(want)), 8)
		if err != nil {
			return nil, nil, err
		}
		n, left := int(le.Uint16(rsp[4:])), int(le.Uint16(rsp[6:]))
		if n == 0 || n > want || len(rsp) != 8+n || rsp[2]&15 != 0 || len(raw)+n+left > maxChain {
			return nil, nil, errors.New("spdm: a part of the certificates that does not fit")
		}
		if raw = append(raw, rsp[8:]...); left == 0 {
			break
		}
		want = min(chunk, left)
	}
	// length 2, reserved 2, the root's hash, then the certificates
	if len(raw) < 4+hashSize || int(le.Uint16(raw)) != len(raw) {
		return nil, nil, errors.New("spdm: the certificates' length is wrong")
	}
	for b := raw[4+hashSize:]; len(b) > 0; {
		if len(b) < 4 || b[0] != 0x30 || b[1] != 0x82 {
			return nil, nil, errors.New("spdm: that is no certificate")
		}
		n := 4 + int(binary.BigEndian.Uint16(b[2:]))
		if n > len(b) {
			return nil, nil, errors.New("spdm: a cut certificate")
		}
		certs, b = append(certs, b[:n]), b[n:]
	}
	return raw, certs, nil
}

// The opaque data of the key exchange (DSP0277): ours lists the versions of
// secured messages, the GPU's names the one it takes. They differ in nothing
// that is used here.
var (
	opaqueHead = []byte{'F', 'T', 'M', 'D', 1, 1, 0, 0}
	offer      = append(bytes.Clone(opaqueHead), 0, 0, 9, 0, 1, 1, 3, 0, 0x10, 0, 0x11, 0, 0x12, 0, 0, 0)
)

func chosen(b []byte) bool {
	want := append(bytes.Clone(opaqueHead), 0, 0, 4, 0, 1, 0, 0)
	return len(b) == 16 && bytes.Equal(b[:15], want) && b[15] >= 0x10 && b[15] <= 0x12
}

// Open opens a session. The GPU's firmware has to wait for it (Buffer.Ready).
func Open(c Config) (*Session, error) {
	if c.Rand == nil {
		c.Rand = rand.Reader
	}
	vca, err := c.hello()
	if err != nil {
		return nil, err
	}
	raw, certs, err := c.certificates()
	if err != nil {
		return nil, err
	}
	key, err := c.Trust(certs)
	if err != nil {
		return nil, err
	}

	mine, err := ecdh.P384().GenerateKey(c.Rand)
	if err != nil {
		return nil, err
	}
	req := append(header(keyExchange, 0, 0), 0xff, 0xff, 0, 0) // no summary of measurements, slot 0; our half of the session's number
	req = append(req, make([]byte, 32)...)
	if _, err := io.ReadFull(c.Rand, req[8:]); err != nil {
		return nil, err
	}
	req = append(req, mine.PublicKey().Bytes()[1:]...)
	req = append(le.AppendUint16(req, uint16(len(offer))), offer...)
	const fixed = 8 + 32 + pointSize + 2
	rsp, err := c.plain(req, fixed+signSize+hashSize)
	if err != nil {
		return nil, err
	}
	if rsp[6] != 0 {
		return nil, ErrHostLogin
	}
	n := int(le.Uint16(rsp[fixed-2:]))
	if len(rsp) != fixed+n+signSize+hashSize || !chosen(rsp[fixed:fixed+n]) || rsp[2] != HeartbeatSeconds {
		return nil, errors.New("spdm: an answer to the key exchange that this driver does not know")
	}
	signed, sig, proof := rsp[:fixed+n], rsp[fixed+n:fixed+n+signSize], rsp[fixed+n+signSize:]

	// The transcript: the hello, the certificates' hash, the key exchange, FINISH
	th := append(append(append(bytes.Clone(vca), hash(raw)...), req...), signed...)
	if !ecdsa.Verify(key, hash(th), new(big.Int).SetBytes(sig[:signSize/2]), new(big.Int).SetBytes(sig[signSize/2:])) {
		return nil, errors.New("spdm: the key exchange is not signed by the GPU's key")
	}
	th = append(th, sig...)
	theirs, err := ecdh.P384().NewPublicKey(append([]byte{4}, rsp[40:40+pointSize]...))
	if err != nil {
		return nil, errors.New("spdm: the GPU's half of the key exchange is no point of the curve")
	}
	shared, err := mine.ECDH(theirs)
	if err != nil {
		return nil, err
	}
	sched := NewSchedule(shared)
	clear(shared)
	s := &Session{c: c, id: uint32(le.Uint16(rsp[4:]))<<16 | 0xffff, keys: sched.Handshake(hash(th)), Certs: certs}
	if !hmac.Equal(proof, mac(s.keys.ResponseFinished, hash(th))) {
		return nil, errors.New("spdm: the GPU has another secret than this driver")
	}
	th = append(th, proof...)

	req = header(finish, 0, 0)
	th = append(th, req...)
	fin := mac(s.keys.RequestFinished, hash(th))
	rsp, err = s.ask(append(req, fin...), 4)
	if err != nil {
		return nil, err
	}
	if len(rsp) != 4 {
		return nil, s.fail(errors.New("spdm: an answer to FINISH of the wrong length"))
	}
	th = append(append(th, fin...), rsp...)
	s.keys, s.Export = sched.Data(hash(th))
	return s, nil
}

// ID is the session's number, the GPU's half above ours.
func (s *Session) ID() uint32 { return s.id }

func (s *Session) fail(err error) error {
	if s.err == nil {
		s.err = err
	}
	return s.err
}

// ask exchanges one message inside the session. After any failure the two
// sides' counts may differ, so the session is over.
func (s *Session) ask(req []byte, least int) ([]byte, error) {
	rsp, err := s.record(Secured, req)
	if err == nil {
		err = head(req, rsp, least)
	}
	if err != nil {
		return nil, s.fail(err)
	}
	return rsp, nil
}

func (s *Session) record(kind uint32, msg []byte) ([]byte, error) {
	if s.err != nil {
		return nil, s.err
	}
	rec, err := s.keys.Request.Seal(s.id, msg)
	if err != nil {
		return nil, err
	}
	f, err := Frame(kind, rec)
	if err != nil {
		return nil, err
	}
	if f, err = s.c.Exchange(f); err != nil {
		return nil, err
	}
	k, rec, err := Unframe(f)
	if err != nil {
		return nil, err
	}
	if k != kind {
		return nil, fmt.Errorf("spdm: an answer of kind %d inside the session", k)
	}
	return s.keys.Response.Open(s.id, rec)
}

// Report asks for the GPU's signed report over a nonce of 32 bytes, in the
// form that attest.GPUReport has: the request, then the answer. It checks only
// the form; package verify checks what it says.
func (s *Session) Report(nonce [32]byte) ([]byte, error) {
	req := append(append(header(getMeasurements, 1, 0xff), nonce[:]...), 0) // signed, all of them, slot 0
	rsp, err := s.ask(req, 8)
	if err != nil {
		return nil, err
	}
	return append(req, rsp...), nil
}

// Heartbeat tells the GPU that the host is still there.
func (s *Session) Heartbeat() error {
	rsp, err := s.ask(header(heartbeat, 0, 0), 4)
	if err == nil && len(rsp) != 4 {
		err = s.fail(errors.New("spdm: an answer to HEARTBEAT of the wrong length"))
	}
	return err
}

// Rekey gives both directions of the session new keys.
func (s *Session) Rekey() error {
	var tag [2]byte
	if _, err := io.ReadFull(s.c.Rand, tag[:]); err != nil {
		return s.fail(err)
	}
	ask := func(op, tag byte) error {
		req := header(keyUpdate, op, tag)
		rsp, err := s.ask(req, 4)
		if err == nil && (len(rsp) != 4 || rsp[2] != op || rsp[3] != tag) {
			err = s.fail(errors.New("spdm: an answer to KEY_UPDATE that does not fit"))
		}
		return err
	}
	if s.err != nil {
		return s.err
	}
	s.keys.Response = s.keys.Response.Update() // the answer comes with the new key already
	if err := ask(2, tag[0]); err != nil {     // both directions
		return err
	}
	s.keys.Request = s.keys.Request.Update()
	return ask(3, tag[1]) // the first message with the new key
}
