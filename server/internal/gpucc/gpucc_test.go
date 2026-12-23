package gpucc

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"testing"

	"llm-asm/server/internal/gpucc/gpucctest"
)

const (
	base  = 0x1000000000
	vault = 0x2000000000
	bell  = 0x3000000090
)

// card is a card with one block of shared memory at base and one of
// protected memory at vault.
type card struct {
	*gpucctest.Card
	side              *gpucctest.Side
	shared, protected []byte
}

func newCard(t *testing.T) *card {
	c := &card{shared: make([]byte, 1<<16), protected: make([]byte, 1<<20)}
	c.Card = &gpucctest.Card{Bell: bell, Fatal: t.Fatalf, Mem: func(va uint64, n int) ([]byte, bool) {
		if va >= vault {
			return c.protected[va-vault:][:n], false
		}
		return c.shared[va-base:][:n], true
	}}
	return c
}

func pair(t *testing.T, sec bool) (*Keys, *card) {
	b, side := gpucctest.Bundle(sec)
	c := newCard(t)
	c.side = side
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
		if err := s.SecDecrypt(k, vault, base+0x100, 64, base+0x200, base+0x300, c.shared[0x300:]); err != nil {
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
			c.Run(s.B[:first], gpucctest.Security, c.side)
			clear(c.protected)
			s.B = s.B[:first]
		}
		c.Run(s.B, gpucctest.Security, c.side)
		got, sem := c.protected[:64], binary.LittleEndian.Uint32(c.shared[0x400:])
		if bad == "" && (!bytes.Equal(got, msg) || sem != 7 || c.Refused != "") {
			t.Errorf("not decrypted: %q, semaphore %d, %s", got, sem, c.Refused)
		}
		if bad != "" && (!bytes.Equal(got, make([]byte, 64)) || sem != 0 || c.Refused == "") {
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
		s.CopyIn(vault, base+0x1000, 4096, base+0x100)
		s.CopyOut(base+0x4000, vault, 4096, base+0x200, base+0x280)
		s.CopyShared(base+0x340, base+0x300, 4)
		c.Run(s.B, gpucctest.Copy, c.side)
		if c.Refused != "" || binary.LittleEndian.Uint32(c.shared[0x340:]) != i {
			t.Fatalf("round %d: %s", i, c.Refused)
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

// rig is a Turn's three queues on the card: what has run of each, and where
// each one ends.
type rig struct {
	*card
	turn   Turn
	keys   [2]*Keys // of the first and the second copy channel
	sides  [2]*gpucctest.Side
	pushes [3][]byte
	get    [3]uint32
	armed  [3]uint32 // the queue's end when its doorbell last rang
	runs   int
}

const entriesT = 8

func newRig(t *testing.T, doorbell bool) *rig {
	r := &rig{card: newCard(t)}
	r.turn = Turn{Size: 32, In: base + 0x1000, InTag: base + 0x1100, State: vault + 0x1000,
		Done: vault + 0x2000, Answer: vault + 0x3000, Out: base + 0x2000, OutTag: base + 0x2100,
		OutIV: base + 0x2200, Note: base + 0x3000, Seen: base + 0x3100, Entries: entriesT,
		First: Next{vault + 0x100, 11}, Compute: Next{vault + 0x200, 12}, Second: Next{vault + 0x300, 13}}
	if doorbell {
		r.turn.Doorbell = bell
	}
	for i := range r.keys {
		b, s := gpucctest.Bundle(false)
		r.keys[i], _ = ParseKeys(b)
		r.sides[i] = s
	}
	take, give := r.turn.Take(), r.turn.Give()
	var work Stream
	work.Launch(vault + 0x4000)
	r.pushes = [3][]byte{take.B, work.B, give.B}
	r.Launch = func(uint64) { // answers with the message's bytes, each plus one
		r.runs++
		for i := 0; i < 32; i++ {
			r.protected[0x3000+i] = r.protected[0x1000+i] + 1
		}
		r.protected[0x2000] = 1
	}
	r.protected[0x100] = 1 // one entry ahead
	return r
}

func (r *rig) put(i int) uint32 {
	return binary.LittleEndian.Uint32(r.protected[[]Next{r.turn.First, r.turn.Compute, r.turn.Second}[i].Put-vault:])
}

// ring starts what token names and lets everything run that can.
func (r *rig) ring(token uint32) {
	r.Rung = append(r.Rung, token)
	for busy := true; busy && r.Refused == ""; {
		for len(r.Rung) > 0 {
			i := r.Rung[0] - 11
			r.Rung, r.armed[i] = r.Rung[1:], r.put(int(i))
		}
		busy = false
		for i := range r.pushes {
			if r.get[i] == r.armed[i] {
				continue
			}
			kind, side := gpucctest.Copy, r.sides[i/2]
			if i == 1 {
				kind, side = gpucctest.Compute, nil
			}
			if !r.Run(r.pushes[i], kind, side) {
				continue // waits for a semaphore
			}
			if r.Refused != "" {
				return
			}
			r.get[i], busy = (r.get[i]+1)%entriesT, true
		}
	}
}

func (r *rig) token(n uint32, msg []byte) ([]byte, error) {
	if err := r.keys[0].Seal(r.shared[0x1000:0x1020], r.shared[0x1100:], msg); err != nil {
		return nil, err
	}
	binary.LittleEndian.PutUint32(r.shared[0x3000:], n)
	r.ring(11)
	if r.turn.Doorbell == 0 {
		r.ring(12)
		r.ring(13)
	}
	if binary.LittleEndian.Uint32(r.shared[0x3100:]) != n {
		return nil, ErrAuth
	}
	return r.keys[1].Open(r.shared[0x2000:0x2020], r.shared[0x2100:])
}

// Many turns, more than the queues are long; doorbells rung too often or
// early start nothing; a changed or repeated message runs nothing.
func TestTurn(t *testing.T) {
	for _, doorbell := range []bool{true, false} {
		r := newRig(t, doorbell)
		msg := make([]byte, 32)
		for n := uint32(1); n <= 3*entriesT+1; n++ {
			for _, early := range []uint32{12, 13} {
				r.ring(early)
			}
			rand.Read(msg)
			got, err := r.token(n, msg)
			if err != nil {
				t.Fatalf("turn %d: %v %s", n, err, r.Refused)
			}
			for i := range msg {
				if got[i] != msg[i]+1 {
					t.Fatalf("turn %d: wrong answer", n)
				}
			}
			if r.runs != int(n) || bytes.Contains(r.shared, msg) || bytes.Contains(r.shared, got) {
				t.Fatalf("turn %d: %d launches, or clear text", n, r.runs)
			}
		}
		runs := r.runs
		r.ring(11) // by the host, with the last message again
		if r.Refused == "" || r.runs != runs {
			t.Error("a repeated message ran")
		}
		r = newRig(t, doorbell)
		r.keys[0].Seal(r.shared[0x1000:0x1020], r.shared[0x1100:], msg)
		r.shared[0x1005] ^= 1
		r.ring(11)
		if r.Refused == "" || r.runs != 0 {
			t.Error("a changed message ran")
		}
	}
}

// New IVs and new keys between turns; what was sent before does not count.
func TestRotation(t *testing.T) {
	r := newRig(t, true)
	msg := make([]byte, 32)
	n := uint32(0)
	turns := func(when string) {
		for i := 0; i < 3; i++ {
			n++
			if _, err := r.token(n, msg); err != nil {
				t.Fatalf("%s: %v %s", when, err, r.Refused)
			}
		}
	}
	turns("before")
	for i, in := range []bool{true, false} {
		k, b := r.keys[i], make([]byte, KeysSize)
		copy(b[56*i:], r.sides[i].IV(in))
		if k.SetIV(b, in) == nil {
			t.Error("an IV already used taken")
		}
		r.sides[i].NewIV(b, in)
		if err := k.SetIV(b, in); err != nil {
			t.Fatal(err)
		}
	}
	turns("after new IVs")
	old := *r.keys[1]
	for i := range r.keys {
		b, s := gpucctest.Bundle(false)
		k, _ := ParseKeys(b)
		if k.Same(r.keys[i]) || !k.Same(k) {
			t.Error("Same")
		}
		r.keys[i], r.sides[i] = k, s
	}
	turns("after new keys")
	if _, err := old.Open(r.shared[0x2000:0x2020], r.shared[0x2100:]); err != ErrAuth {
		t.Error("the old key opens a new answer")
	}
}

func TestDue(t *testing.T) {
	k, _ := pair(t, false)
	rep := make([]byte, CountersSize)
	k.Report(rep)
	buf := make([]byte, 64)
	for i := 0; i < 3; i++ {
		k.Seal(buf, buf[48:], buf[:32])
	}
	if binary.LittleEndian.Uint64(rep) != 3 || binary.LittleEndian.Uint64(rep[16:]) != 96 || binary.LittleEndian.Uint64(rep[8:]) != 0 {
		t.Errorf("counters % x", rep)
	}
	if in, out, keys := k.Due(10); in || out || keys { // 3 messages, 6 blocks
		t.Error("due too early")
	}
	if _, _, keys := k.Due(9); !keys {
		t.Error("the key is not due")
	}
	binary.LittleEndian.PutUint32(k.dec.iv[:], 1<<31)
	if in, out, _ := k.Due(1 << 40); in || !out {
		t.Error("the IV is not due")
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
