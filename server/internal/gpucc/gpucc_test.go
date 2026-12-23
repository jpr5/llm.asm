package gpucc

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"testing"
)

// card is the GPU's side in software, written from docs/GPU-CC.md: it reads a
// pushbuffer from shared memory, checks each signature and tag with counters
// of its own, and only then writes protected memory.
type card struct {
	t           *testing.T
	shared      []byte // at base
	protected   map[uint64][]byte
	in, out     cipher.AEAD
	inIV, outIV [12]byte
	inMask      [12]byte
	outMask     [12]byte
	sign        []byte
	nonce       [32]byte
	sem         map[uint64]uint32
	refused     string
}

const base = 0x1000000000

func (c *card) at(va uint64, n int) []byte { return c.shared[va-base:][:n] }

func step(iv *[12]byte, mask [12]byte) []byte {
	binary.LittleEndian.PutUint32(iv[:], binary.LittleEndian.Uint32(iv[:])+1)
	r := make([]byte, 12)
	for i := range r {
		r[i] = iv[i] ^ mask[i]
	}
	return r
}

func (c *card) run(pb []byte, sec bool) {
	reg := map[uint32]uint32{}
	addr := func(h, l uint32) uint64 { return uint64(reg[h])<<32 | uint64(reg[l]) }
	var signed []byte
	for len(pb) > 0 {
		h := binary.LittleEndian.Uint32(pb)
		n, a, sub := int(h>>16&0x1fff), h&0xfff<<2, h>>13&7
		if h>>29 != 1 {
			c.t.Fatalf("header %#x", h)
		}
		for i := 0; i < n; i++ {
			m, d := a+uint32(4*i), binary.LittleEndian.Uint32(pb[4+4*i:])
			reg[m] = d
			if sec {
				if n != 1 || sub != 1 {
					c.t.Fatalf("security engine: %d methods on %d", n, sub)
				}
				signed = binary.LittleEndian.AppendUint32(signed, m)
				signed = binary.LittleEndian.AppendUint32(signed, d)
				if m != secExecute && m != secSemRelease {
					continue
				}
				for j := range c.nonce[:24] {
					if c.nonce[j]++; c.nonce[j] != 0 {
						break
					}
				}
				h := hmac.New(sha256.New, c.sign)
				h.Write(signed)
				h.Write(c.nonce[:])
				signed = nil
				if !hmac.Equal(h.Sum(nil), c.at(addr(secSignHi, secSignLo), 32)) {
					c.refused = "signature"
					return
				}
				if m == secSemRelease {
					c.sem[addr(secSemHi, secSemLo)] = reg[secSemPayload]
					continue
				}
				if !c.decrypt(addr(secDstHi, secDstLo), addr(secSrcHi, secSrcLo), int(reg[secSize]), addr(secTagHi, secTagLo)) {
					return
				}
				continue
			}
			if m != copyLaunch || sub != subCopy {
				continue
			}
			src, dst, size := addr(copyInHi, copyInHi+4), addr(copyInHi+8, copyInHi+12), int(reg[copyLength])
			switch {
			case d>>20&3 == 2:
				copy(c.at(dst, size), c.at(src, size))
			case d>>20&3 == 1 && reg[copyMode] == 1:
				if !c.decrypt(dst, src, size, addr(copyDecryptTag, copyDecryptTag+4)) {
					return
				}
			case d>>20&3 == 1:
				s := c.out.Seal(nil, step(&c.outIV, c.outMask), c.protected[src][:size], nil)
				copy(c.at(dst, size), s)
				copy(c.at(addr(copyEncryptTag, copyEncryptTag+4), 16), s[size:])
				copy(c.at(addr(copyEncryptTag+8, copyEncryptTag+12), 12), c.outIV[:])
			}
		}
		pb = pb[4+4*n:]
	}
}

func (c *card) decrypt(dst, src uint64, n int, tag uint64) bool {
	in := append(bytes.Clone(c.at(src, n)), c.at(tag, 16)...)
	p, err := c.in.Open(nil, step(&c.inIV, c.inMask), in, nil)
	if err != nil {
		c.refused = "tag"
		return false
	}
	c.protected[dst] = p
	return true
}

func pair(t *testing.T, sec bool) (*Keys, *card) {
	b := make([]byte, KeysSize)
	rand.Read(b)
	binary.LittleEndian.PutUint32(b, 0)
	binary.LittleEndian.PutUint32(b[56:], 0)
	b[120] = 0
	aead := func(k []byte) cipher.AEAD {
		a, _ := aes.NewCipher(k)
		g, _ := cipher.NewGCM(a)
		return g
	}
	c := &card{t: t, shared: make([]byte, 1<<16), protected: map[uint64][]byte{}, sem: map[uint64]uint32{}}
	c.in = aead(b[12:44])
	copy(c.inIV[:], b)
	copy(c.inMask[:], b[44:])
	if sec {
		b[120] = 1
		copy(b[56:], bytes.Repeat([]byte{0xff}, 7)) // the count carries
		copy(c.nonce[:], b[56:])
		c.sign = bytes.Clone(b[88:120])
	} else {
		c.out = aead(b[68:100])
		copy(c.outIV[:], b[56:])
		copy(c.outMask[:], b[100:])
	}
	k, err := ParseKeys(b)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b, make([]byte, KeysSize)) {
		t.Error("the bundle is not wiped")
	}
	if k.Signs() != sec {
		t.Error("kind of channel")
	}
	return k, c
}

// A decryption and a semaphore through the security engine, and every way of
// touching them refused.
func TestSecurityEngine(t *testing.T) {
	msg := bytes.Repeat([]byte("sixteen bytes of"), 4)
	for _, bad := range []string{"", "text", "tag", "signature", "address", "replay"} {
		k, c := pair(t, true)
		var s Stream
		if err := k.Seal(c.shared[0x100:0x140], c.shared[0x200:], msg); err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(c.shared, msg[:16]) {
			t.Fatal("clear text in shared memory")
		}
		if err := s.SecDecrypt(k, 0x2000000000, base+0x100, 64, base+0x200, base+0x300, c.shared[0x300:]); err != nil {
			t.Fatal(err)
		}
		first := len(s.B)
		if err := s.SecRelease(k, base+0x400, 7, base+0x320, c.shared[0x320:]); err != nil {
			t.Fatal(err)
		}
		switch bad {
		case "text":
			c.shared[0x13f] ^= 1
		case "tag":
			c.shared[0x200] ^= 1
		case "signature":
			c.shared[0x31f] ^= 1
		case "address":
			s.B[7*4] ^= 0x10 // the destination
		case "replay":
			c.run(s.B[:first], true)
			delete(c.protected, 0x2000000000)
			s.B = s.B[:first]
		}
		c.run(s.B, true)
		got, sem := c.protected[0x2000000000], c.sem[base+0x400]
		if bad == "" && (!bytes.Equal(got, msg) || sem != 7 || c.refused != "") {
			t.Errorf("not decrypted: %q, semaphore %d, %s", got, sem, c.refused)
		}
		if bad != "" && (got != nil || sem != 0 || c.refused == "") {
			t.Errorf("%s: not refused", bad)
		}
	}
}

func TestCopyEngine(t *testing.T) {
	k, c := pair(t, false)
	msg := make([]byte, 4096)
	rand.Read(msg)
	for i := uint32(1); i <= 3; i++ {
		var s Stream
		if err := k.Seal(c.shared[0x1000:0x2000], c.shared[0x100:], msg); err != nil {
			t.Fatal(err)
		}
		binary.LittleEndian.PutUint32(c.shared[0x300:], i)
		s.CopyIn(0x2000000000, base+0x1000, 4096, base+0x100)
		s.CopyOut(base+0x4000, 0x2000000000, 4096, base+0x200, base+0x280)
		s.CopyShared(base+0x340, base+0x300, 4)
		c.run(s.B, false)
		if c.refused != "" || binary.LittleEndian.Uint32(c.shared[0x340:]) != i {
			t.Fatalf("round %d: %s", i, c.refused)
		}
		got, err := k.Open(c.shared[0x4000:0x5000], c.shared[0x200:])
		if err != nil || !bytes.Equal(got, msg) {
			t.Fatalf("round %d: %v", i, err)
		}
	}
	// the last answer again: its IV has passed
	if _, err := k.Open(c.shared[0x4000:0x5000], c.shared[0x200:]); err != ErrAuth {
		t.Errorf("a replayed answer: %v", err)
	}
}

func TestSpent(t *testing.T) {
	k, _ := pair(t, true)
	binary.LittleEndian.PutUint32(k.enc.iv[:], ^uint32(0)-1)
	b := make([]byte, 64)
	if err := k.Seal(b, b[32:], b[:16]); err != nil {
		t.Fatal(err)
	}
	if err := k.Seal(b, b[32:], b[:16]); err != ErrSpent {
		t.Errorf("an IV used twice: %v", err)
	}
	for i := range k.nonce[:24] {
		k.nonce[i] = 0xff
	}
	if _, err := k.sign(b); err != ErrSpent {
		t.Errorf("a nonce used twice: %v", err)
	}
	if _, err := ParseKeys(make([]byte, KeysSize)); err == nil {
		t.Error("a bundle without a key taken")
	}
}

func BenchmarkTurn(b *testing.B) { // a token in and a token out
	var kb [KeysSize]byte
	rand.Read(kb[:])
	clear(kb[:4])
	clear(kb[56:60])
	kb[120] = 0
	k, _ := ParseKeys(kb[:])
	buf := make([]byte, 64)
	for i := 0; i < b.N; i++ {
		k.Seal(buf, buf[32:], buf[:32])
		k.Open(buf[:32], buf[32:])
	}
}

func BenchmarkSeal2MiB(b *testing.B) { // a model on its way in
	kb := bytes.Repeat([]byte{1}, KeysSize)
	k, _ := ParseKeys(kb)
	buf, dst, tag := make([]byte, 2<<20), make([]byte, 2<<20), make([]byte, 16)
	b.SetBytes(2 << 20)
	for i := 0; i < b.N; i++ {
		k.Seal(dst, tag, buf)
	}
}
