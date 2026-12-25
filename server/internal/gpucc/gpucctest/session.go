package gpucctest

import (
	"bytes"
	"crypto/ecdh"
	"crypto/ecdsa"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha512"
	"encoding/hex"
	"errors"
	"fmt"

	"llm-asm/server/internal/gpucc/spdm"
)

// Session is the GPU's side of an SPDM session, as strict as we know how: it
// takes the messages that NVIDIA's driver sends, in its order and with its
// values, and stops at the first that is anything else. DMTF's libspdm opens a
// session with it too (package spdm's tests), so the two sides here don't just
// share a mistake.
type Session struct {
	Key   *ecdsa.PrivateKey // signs the key exchange and reports
	Chain []byte            // the certificates as SPDM has them
	// Tamper may change an answer before it is framed or sealed.
	Tamper func(msg []byte) []byte
	// Opaque is NVIDIA's own data in a report.
	Opaque []byte

	Export  []byte // the secret, once there is a session
	Beats   int
	Rekeyed int
	Refused string // why it stopped

	step  int // of the opening
	sent  int // of the chain
	th    []byte
	id    uint32
	data  spdm.Phase
	sched *spdm.Schedule
	proof bool // new keys wait for their first message
}

func unhex(s string) []byte {
	b, err := hex.DecodeString(s)
	if err != nil {
		panic(err)
	}
	return b
}

// What the driver sends and gets in the clear, but for what is random.
var (
	askVersion = unhex("10840000")
	theVersion = unhex("100400000001" + "0011")
	askCaps    = unhex("11e10000" + "001f0000" + "c2720000")
	theCaps    = unhex("11610000" + "001f0000" + "f2730000")
	tables     = "02201000" + "03200200" + "05200100"
	askAlgs    = unhex("11e30300" + "2c000100" + "80000000" + "02000000" + "000000000000000000000000" + "00000000" + tables)
	theAlgs    = unhex("11630300" + "30000100" + "04000000" + "80000000" + "02000000" + "000000000000000000000000" + "00000000" + tables)
	hostOpaque = unhex("1800" + "46544d4401010000" + "00000900" + "010103001000110012" + "000000")
	cardOpaque = unhex("1000" + "46544d4401010000" + "00000400" + "01000011")
)

func (s *Session) hash() []byte { h := sha512.Sum384(s.th); return h[:] }

func (s *Session) sign(b []byte) []byte {
	h := sha512.Sum384(b)
	r, x, err := ecdsa.Sign(rand.Reader, s.Key, h[:])
	if err != nil {
		panic(err)
	}
	sig := make([]byte, 96)
	r.FillBytes(sig[:48])
	x.FillBytes(sig[48:])
	return sig
}

func proof(key, h []byte) []byte {
	m := hmac.New(sha512.New384, key)
	m.Write(h)
	return m.Sum(nil)
}

// Exchange takes one frame and answers it. After an error the session is gone,
// as after one on the GPU.
func (s *Session) Exchange(frame []byte) ([]byte, error) {
	f, err := s.exchange(frame)
	if err != nil && s.Refused == "" {
		s.Refused = err.Error()
	}
	return f, err
}

func (s *Session) exchange(frame []byte) ([]byte, error) {
	if s.Refused != "" {
		return nil, errors.New("the GPU does not answer")
	}
	kind, msg, err := spdm.Unframe(frame)
	if err != nil {
		return nil, err
	}
	if s.step < 5 {
		if kind != spdm.Normal {
			return nil, errors.New("a record before the session")
		}
		rsp, err := s.open(msg)
		if err != nil {
			return nil, err
		}
		return spdm.Frame(spdm.Normal, rsp)
	}
	if kind != spdm.Secured {
		return nil, fmt.Errorf("a frame of kind %d in the session", kind)
	}
	if msg, err = s.data.Request.Open(s.id, msg); err != nil {
		return nil, err
	}
	rsp, err := s.answer(msg)
	if err != nil {
		return nil, err
	}
	if s.Tamper != nil {
		rsp = s.Tamper(rsp)
	}
	if rsp, err = s.data.Response.Seal(s.id, rsp); err != nil {
		return nil, err
	}
	if s.step == 5 { // FINISH is answered with the handshake's keys, and the next come after it
		s.step, s.data = 6, spdm.Phase{}
		s.data, s.Export = s.sched.Data(s.hash())
	}
	return spdm.Frame(spdm.Secured, rsp)
}

func (s *Session) open(msg []byte) ([]byte, error) {
	fixed := func(want, rsp []byte) ([]byte, error) {
		if !bytes.Equal(msg, want) {
			return nil, fmt.Errorf("step %d of the opening: %x, not %x", s.step, msg, want)
		}
		if s.Tamper != nil {
			rsp = s.Tamper(bytes.Clone(rsp))
		}
		s.th = append(append(s.th, msg...), rsp...)
		s.step++
		return rsp, nil
	}
	switch s.step {
	case 0:
		return fixed(askVersion, theVersion)
	case 1:
		return fixed(askCaps, theCaps)
	case 2:
		return fixed(askAlgs, theAlgs)
	case 3:
		const most = 0x1000
		want := le.AppendUint16(unhex("11820000"), uint16(s.sent))
		n := most // as NVIDIA's driver asks: 4096, then no more than is left
		if s.sent > 0 {
			n = min(most, len(s.Chain)-s.sent)
		}
		if want = le.AppendUint16(want, uint16(n)); !bytes.Equal(msg, want) {
			return nil, fmt.Errorf("certificates: %x, not %x", msg, want)
		}
		n = min(n, len(s.Chain)-s.sent)
		s.sent += n
		if s.sent == len(s.Chain) {
			s.step++
		}
		rsp := le.AppendUint16(le.AppendUint16(unhex("11020000"), uint16(n)), uint16(len(s.Chain)-s.sent))
		rsp = append(rsp, s.Chain[s.sent-n:s.sent]...)
		if s.Tamper != nil {
			rsp = s.Tamper(rsp)
		}
		return rsp, nil
	}

	// KEY_EXCHANGE: header 4, session 2, policy 2, random 32, point 96, opaque
	if len(msg) != 136+len(hostOpaque) || !bytes.Equal(msg[:4], unhex("11e40000")) || msg[6] != 0 || msg[7] != 0 || !bytes.Equal(msg[136:], hostOpaque) {
		return nil, fmt.Errorf("key exchange: %x", msg)
	}
	host, err := ecdh.P384().NewPublicKey(append([]byte{4}, msg[40:136]...))
	if err != nil {
		return nil, err
	}
	mine, err := ecdh.P384().GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	shared, err := mine.ECDH(host)
	if err != nil {
		return nil, err
	}
	rsp := unhex("11640400" + "fffe" + "0000") // heartbeat every 4 s; our half of the number; no certificate wanted
	random := make([]byte, 32)
	rand.Read(random)
	rsp = append(append(append(rsp, random...), mine.PublicKey().Bytes()[1:]...), cardOpaque...)
	if s.Tamper != nil {
		rsp = s.Tamper(rsp)
	}
	s.id = uint32(le.Uint16(rsp[4:]))<<16 | uint32(le.Uint16(msg[4:]))
	h := sha512.Sum384(s.Chain)
	s.th = append(append(append(s.th, h[:]...), msg...), rsp...)
	sig := s.sign(s.th)
	s.th = append(s.th, sig...)
	s.sched = spdm.NewSchedule(shared)
	s.data = s.sched.Handshake(s.hash())
	end := proof(s.data.ResponseFinished, s.hash())
	s.th = append(s.th, end...)
	s.step++
	return append(append(rsp, sig...), end...), nil
}

func (s *Session) answer(msg []byte) ([]byte, error) {
	if len(msg) < 4 || msg[0] != 0x11 {
		return nil, fmt.Errorf("a message in the session: %x", msg)
	}
	if s.step == 5 {
		s.th = append(s.th, msg[:4]...)
		if !bytes.Equal(msg[:4], unhex("11e50000")) || !hmac.Equal(msg[4:], proof(s.data.RequestFinished, s.hash())) {
			return nil, errors.New("FINISH does not prove the host's transcript")
		}
		rsp := unhex("11650000")
		s.th = append(append(s.th, msg[4:]...), rsp...)
		return rsp, nil
	}
	if s.proof && (msg[1] != 0xe9 || msg[2] != 3) {
		return nil, errors.New("new keys, and no proof of them")
	}
	switch {
	case bytes.Equal(msg, unhex("11e80000")): // HEARTBEAT
		s.Beats++
		return unhex("11680000"), nil
	case msg[1] == 0xe9 && len(msg) == 4 && msg[2] == 2 && !s.proof: // KEY_UPDATE, both ways; answered with the new key
		s.proof = true
		s.data.Request, s.data.Response = s.data.Request.Update(), s.data.Response.Update()
		return []byte{0x11, 0x69, 2, msg[3]}, nil
	case msg[1] == 0xe9 && len(msg) == 4 && msg[2] == 3 && s.proof:
		s.proof = false
		s.Rekeyed++
		return []byte{0x11, 0x69, 3, msg[3]}, nil
	case len(msg) == 37 && bytes.Equal(msg[:4], unhex("11e001ff")) && msg[36] == 0: // GET_MEASUREMENTS
		var rec []byte
		for i := byte(1); i <= 64; i++ {
			rec = append(append(rec, i, 1, 51, 0, 1, 48, 0), bytes.Repeat([]byte{i}, 48)...)
		}
		rsp := append(unhex("11600000"), 64, byte(len(rec)), byte(len(rec)>>8), 0)
		random := make([]byte, 32)
		rand.Read(random)
		rsp = append(le.AppendUint16(append(append(rsp, rec...), random...), uint16(len(s.Opaque))), s.Opaque...)
		return append(rsp, s.sign(append(bytes.Clone(msg), rsp...))...), nil
	}
	return nil, fmt.Errorf("a request in the session: %x", msg)
}
