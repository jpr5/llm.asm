// Package gpucctest is a card in confidential mode, in software, for tests:
// written from docs/GPU-CC.md, with its own copy of the method numbers. It
// executes the pushbuffers of the three kinds of channel, checks every
// signature and tag with counters of its own before it writes anything, and
// stops the test at what the hardware does not allow.
package gpucctest

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"slices"
)

var le = binary.LittleEndian

// Side is a channel's keys on the card.
type Side struct {
	in, out     cipher.AEAD
	inIV, outIV [12]byte
	inMask      [12]byte
	outMask     [12]byte
	sign        []byte
	nonce       [32]byte
}

func aead(k []byte) cipher.AEAD {
	a, _ := aes.NewCipher(k)
	g, _ := cipher.NewGCM(a)
	return g
}

// Bundle makes keys as the driver returns them, for a security-engine channel
// or a copy channel, and the card's side of them.
func Bundle(security bool) ([]byte, *Side) {
	b := make([]byte, 124)
	rand.Read(b)
	clear(b[:4]) // nothing sent yet
	clear(b[56:60])
	b[11], b[67] = 0, 0 // the channel's count can grow
	b[120] = 0
	s := &Side{in: aead(b[12:44])}
	copy(s.inIV[:], b)
	copy(s.inMask[:], b[44:])
	if security {
		b[120] = 1
		for i := 56; i < 63; i++ {
			b[i] = 0xff // the count carries
		}
		copy(s.nonce[:], b[56:])
		s.sign = append(s.sign, b[88:120]...)
	} else {
		s.out = aead(b[68:100])
		copy(s.outIV[:], b[56:])
		copy(s.outMask[:], b[100:])
	}
	return b, s
}

// NewIV moves a direction to its next channel count and writes the IV where
// the driver's bundle has it.
func (s *Side) NewIV(b []byte, in bool) {
	iv, at := &s.inIV, 0
	if !in {
		iv, at = &s.outIV, 56
	}
	clear(iv[:4])
	le.PutUint64(iv[4:], le.Uint64(iv[4:])+1)
	copy(b[at:], iv[:])
}

// IV returns a direction's IV as it is.
func (s *Side) IV(in bool) []byte {
	if in {
		return append([]byte(nil), s.inIV[:]...)
	}
	return append([]byte(nil), s.outIV[:]...)
}

func step(iv *[12]byte, mask [12]byte) []byte {
	le.PutUint32(iv[:], le.Uint32(iv[:])+1)
	r := make([]byte, 12)
	for i := range r {
		r[i] = iv[i] ^ mask[i]
	}
	return r
}

// Card executes pushbuffers.
type Card struct {
	Again   func() bool // after Run has returned false: from that semaphore on
	Mem     func(va uint64, n int) (b []byte, shared bool)
	Bell    uint64            // the doorbell's address for the GPU
	Launch  func(desc uint64) // the compute channel's launch
	Fatal   func(format string, a ...any)
	Rung    []uint32 // doorbells the GPU rang
	Refused string   // why a message was not taken; nothing runs after it
}

func (c *Card) at(va uint64, n int, shared bool) []byte {
	b, s := c.Mem(va, n)
	if s != shared {
		c.Fatal("%#x: in shared memory %v, not %v", va, s, shared)
	}
	return b
}

// Kind of channel.
type Kind int

const (
	Security Kind = iota
	Copy
	Compute
)

const (
	host = 1 << 16 // added to the host methods' addresses

	secTag, secSign, secSem, secPayload, secRelease, secExec = 0x414, 0x41c, 0x440, 0x448, 0x450, 0x470

	copySem, copyGo, copyFrom, copyTo, copySize = 0x240, 0x300, 0x400, 0x408, 0x418
	copyMode, copyTagIn, copyTagOut, copyIVOut  = 0x500, 0x514, 0x530, 0x538

	semaphore = host | 0x5c
	pcas      = 0x2b4
	pcasGo    = 0x2c0
)

// Run executes a pushbuffer. It returns false at a semaphore that is not
// there yet, before anything of what follows; a caller runs it again.
func (c *Card) Run(pb []byte, k Kind, s *Side) bool { return c.run(pb, k, s, map[uint32]uint32{}) }

func (c *Card) run(pb []byte, k Kind, s *Side, reg map[uint32]uint32) bool {
	addr := func(h uint32) uint64 { return uint64(reg[h])<<32 | uint64(reg[h+4]) }
	sub := map[Kind]uint32{Security: 1, Copy: 4, Compute: 1}[k]
	var signed []byte
	for len(pb) > 0 {
		h := le.Uint32(pb)
		n, a := int(h>>16&0x1fff), h&0xfff<<2
		if h>>29 != 1 || len(pb) < 4+4*n || h>>13&7 != sub && h>>13&7 != 0 {
			c.Fatal("header %#x on channel kind %d", h, k)
		}
		if h>>13&7 == 0 {
			a |= host
		}
		for i := 0; i < n; i++ {
			m, d := a+uint32(4*i), le.Uint32(pb[4+4*i:])
			reg[m] = d
			switch {
			case k == Security:
				if n != 1 || m&host != 0 {
					c.Fatal("security engine: method %#x of %d", m, n)
				}
				signed = le.AppendUint32(le.AppendUint32(signed, m), d)
				if m != secExec && m != secRelease {
					continue
				}
				for j := range s.nonce[:24] {
					if s.nonce[j]++; s.nonce[j] != 0 {
						break
					}
				}
				h := hmac.New(sha256.New, s.sign)
				h.Write(signed)
				h.Write(s.nonce[:])
				signed = nil
				if !hmac.Equal(h.Sum(nil), c.at(addr(secSign), 32, true)) {
					c.Refused = "signature"
					return true
				}
				if m == secRelease {
					b, _ := c.Mem(addr(secSem), 4)
					le.PutUint32(b, reg[secPayload])
				} else if !c.decrypt(s, addr(copyTo), addr(copyFrom), int(reg[0x410]), addr(secTag)) {
					return true
				}
			case m == semaphore+16:
				w := uint64(reg[semaphore+4])<<32 | uint64(reg[semaphore])
				v := uint64(reg[semaphore+12])<<32 | uint64(reg[semaphore+8])
				b := c.at(w, 8, false)
				switch d {
				case 1 | 1<<20 | 1<<24:
					le.PutUint64(b, v)
				case 3 | 1<<24:
					if int64(le.Uint64(b)-v) < 0 {
						c.Again = func() bool { return c.run(pb, k, s, reg) }
						return false
					}
				default:
					c.Fatal("semaphore operation %#x", d)
				}
			case k == Compute && m == pcasGo:
				c.Launch(uint64(reg[pcas]) << 8)
			case k == Copy && m == copyGo:
				if !c.copy(s, d, reg, addr) {
					return true
				}
			}
		}
		pb = pb[4+4*n:]
	}
	return true
}

func (c *Card) copy(s *Side, how uint32, reg map[uint32]uint32, addr func(uint32) uint64) bool {
	n := int(reg[copySize])
	src, dst := addr(copyFrom), addr(copyTo)
	switch how {
	case 0x400000c: // set a word
		if va := addr(copySem); va == c.Bell {
			c.Rung = append(c.Rung, reg[copySem+8])
		} else {
			le.PutUint32(c.at(va, 4, false), reg[copySem+8])
		}
	case 0x40D800c: // add one, back to 0 after the value
		w := c.at(addr(copySem), 4, false)
		x := le.Uint32(w) + 1
		if x > reg[copySem+8] {
			x = 0
		}
		le.PutUint32(w, x)
	case 0x4000186: // both sides protected
		copy(c.at(dst, n, false), c.at(src, n, false))
	case 0x4200186: // both sides shared
		copy(c.at(dst, n, true), c.at(src, n, true))
	case 0x4100186: // across, encrypted
		if n > 32 && (src|dst)&31 != 0 || src&31+uint64(n) > 32 && src&31 != 0 || dst&31+uint64(n) > 32 && dst&31 != 0 {
			c.Fatal("an encrypted copy that is not aligned: %#x to %#x, %d", src, dst, n)
		}
		if reg[copyMode] == 1 {
			return c.decrypt(s, dst, src, n, addr(copyTagIn))
		}
		out := s.out.Seal(nil, step(&s.outIV, s.outMask), answered(c.at(src, n, false)), nil)
		copy(c.at(dst, n, true), out)
		copy(c.at(addr(copyTagOut), 16, true), out[n:])
		copy(c.at(addr(copyIVOut), 12, true), s.outIV[:])
	default:
		c.Fatal("copy launch %#x", how)
	}
	return true
}

// answered is what a host is given of a result: nobody computes here, and an engine takes logits that are all zeros for a GPU that
// computes wrongly (gpu/bm/prove.inc). So of that many zeros the first number is a 1.
func answered(b []byte) []byte {
	if len(b) < 1024 || slices.ContainsFunc(b, func(x byte) bool { return x != 0 }) {
		return b
	}
	b = bytes.Clone(b)
	binary.LittleEndian.PutUint32(b, math.Float32bits(1))
	return b
}

func (c *Card) decrypt(s *Side, dst, src uint64, n int, tag uint64) bool {
	if (dst|src|tag)&15 != 0 {
		c.Fatal("a decryption that is not aligned: %#x to %#x, tag %#x", src, dst, tag)
	}
	in := append(append([]byte(nil), c.at(src, n, true)...), c.at(tag, 16, true)...)
	p, err := s.in.Open(nil, step(&s.inIV, s.inMask), in, nil)
	if err != nil {
		c.Refused = "tag"
		return false
	}
	copy(c.at(dst, n, false), p)
	return true
}

// Open decrypts the channel's next message to the card, its tag behind it.
func (s *Side) Open(b []byte) ([]byte, error) { return s.in.Open(nil, step(&s.inIV, s.inMask), b, nil) }

// Seal encrypts the channel's next message from the card, its tag behind it.
func (s *Side) Seal(b []byte) []byte { return s.out.Seal(nil, step(&s.outIV, s.outMask), b, nil) }

// Starts says whether a channel's first IV and nonce are these: the driver gives
// them to the firmware when it asks for the channel.
func (s *Side) Starts(iv, nonce []byte) bool {
	return bytes.Equal(iv, s.inIV[:]) && bytes.Equal(nonce, s.nonce[:])
}

// Signed checks the next signature on the channel.
func (s *Side) Signed(methods, sign []byte) bool {
	for j := range s.nonce[:24] {
		if s.nonce[j]++; s.nonce[j] != 0 {
			break
		}
	}
	h := hmac.New(sha256.New, s.sign)
	h.Write(methods)
	h.Write(s.nonce[:])
	return hmac.Equal(h.Sum(nil), sign)
}
