package gpucc

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"testing"

	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/gpucc/spdm"
)

// secret is what a session between our two sides exports.
func secret(t *testing.T) (host, card []byte) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	chain := append(make([]byte, 52), 0x30, 0x82, 0, 0) // no certificate: Trust below knows the key
	chain[0] = byte(len(chain))
	c := &gpucctest.Session{Key: key, Chain: chain}
	s, err := spdm.Open(spdm.Config{Exchange: c.Exchange, Trust: func([][]byte) (*ecdsa.PublicKey, error) { return &key.PublicKey, nil }})
	if err != nil {
		t.Fatal(err)
	}
	return s.Export, c.Export
}

// The keys by their names, against values computed with Python's hmac.
func TestKeyNames(t *testing.T) {
	m := make([]byte, 48)
	for i := range m {
		m[i] = byte(i)
	}
	export := bytes.Clone(m)
	c, err := NewCardKeys(export)
	if err != nil || !bytes.Equal(export, make([]byte, 48)) {
		t.Fatal(err, "or the export secret is not wiped")
	}
	same := func(what string, got []byte, want string) {
		t.Helper()
		if hex.EncodeToString(got) != want {
			t.Errorf("%s: %x, not %s", what, got, want)
		}
	}
	same("to the firmware", derive(m[:32], "cpu_gsp_locked_rpc"), "fbbf9718624cfb5ee544c231078eb10527b4c102cd3533c158164e6aff060334")
	same("from the firmware", derive(m[:32], "gsp_cpu_locked_rpc"), "68bb5c3e23762c5a7737832202061e33eee5f195da31342fd1758c0cbf1a8827")
	b, _ := c.Security(Process, [12]byte{1})
	same("a program's data", b[12:44], "bc14efa9e56fe6c039cb81821220016c93eb5a3a9189c45ae0c4d1bd9829b8e4")
	b, _ = c.Security(Kernel, [12]byte{1})
	same("the driver's signatures", b[88:120], "2b3c6c5fdb7e48ec40e129533a0f8f54c448c2fb87f7314d5dd9fb566ba9e4e6")
	for i, want := range [][2]string{
		{"e3f1fc594115791c7ad6176d02e696533329d4c7eb7fbad9a70882c246d8b794", "6b7ac6d072e898c454c348459297ce32234b47cacdedf388267c20decc436456"},
		{"8c4a13fc1a49362fae39113b4d31000417252647ea7c108e6e741e3dea1ed9af", "0a895801d543bbc35c5bfe388f844f9744551037dd7843bd2092b3e10f3c007d"},
		{"ed01dc39319ca6b41158d19f50d616d30e3dd241bc01b5f1ca2faeabde6c86cc", "9cab9d4b9d422f21fa3d722b72a8172e2ac88d8ec354b3527bb058d902ccb92b"},
	} {
		b := c.Copy()
		same("copy channel in", b[12:44], want[0])
		same("copy channel out", b[68:100], want[1])
		if b[120] != 0 || i < 0 {
			t.Error("a copy channel does not sign")
		}
	}
	mem, err := c.MemoryKeys()
	if err != nil {
		t.Fatal(err)
	}
	same("memory in", mem[12:44], "670f32fa4f470400f253d81c95c0a78c5b87a9e7514ad8bc670e0e03e516368a")
	same("memory out", mem[68:100], "475fbe4d163dc7850bd54090414ab691e9512ede912989d88c9336971aad3513")
	c.Forget()
	if _, err := c.MemoryKeys(); err == nil {
		t.Error("memory keys after the master key is gone")
	}
	if _, _, err := c.Queues(Queue595); err == nil {
		t.Error("a queue after the master key is gone")
	}
}

// From the session to the work: keys that nobody handed over carry a message in
// through the security engine and through copy channels, and out again. A channel
// that one side opens and the other doesn't puts every later one out of step.
func TestFromSessionToChannels(t *testing.T) {
	host, card := secret(t)
	f := gpucctest.NewFirmware(card, false)
	k, err := NewCardKeys(host)
	if err != nil {
		t.Fatal(err)
	}
	msg := bytes.Repeat([]byte("sixteen bytes of"), 4)
	take := func(b []byte, side *gpucctest.Side) (*Keys, *cardWith) {
		keys, err := ParseKeys(b)
		if err != nil {
			t.Fatal(err)
		}
		return keys, &cardWith{newCard(t), side}
	}
	for i := range 6 { // each kind twice: the channel's count moves
		b, err := k.Security(User(i%3), f.Masks[i%3])
		if err != nil {
			t.Fatal(err)
		}
		keys, c := take(b, f.Security(i%3))
		var s Stream
		if err := keys.Seal(c.shared[0x100:0x140], c.shared[0x200:], msg); err != nil {
			t.Fatal(err)
		}
		if err := s.SecDecrypt(keys, vault, base+0x100, 64, base+0x200, base+0x300, c.shared[0x300:]); err != nil {
			t.Fatal(err)
		}
		if c.Run(s.B, gpucctest.Security, c.side); c.Refused != "" || !bytes.Equal(c.protected[:64], msg) {
			t.Fatalf("security engine, channel %d: %s", i, c.Refused)
		}
	}
	through := func(b []byte, side *gpucctest.Side) bool {
		keys, c := take(b, side)
		var s Stream
		if err := keys.Seal(c.shared[0x1000:0x1040], c.shared[0x100:], msg); err != nil {
			t.Fatal(err)
		}
		s.CopyIn(vault, base+0x1000, 64, base+0x100)
		s.CopyOut(base+0x4000, vault, 64, base+0x200, base+0x280)
		c.Run(s.B, gpucctest.Copy, c.side)
		got, err := keys.Open(c.shared[0x4000:0x4040], c.shared[0x200:])
		return c.Refused == "" && err == nil && bytes.Equal(got, msg)
	}
	for i := range 5 {
		if !through(k.Copy(), f.Copy()) {
			t.Fatalf("copy channel %d", i)
		}
	}
	f.Copy()
	for range 3 {
		if through(k.Copy(), f.Copy()) {
			t.Fatal("out of step, and nobody noticed")
		}
	}
}

type cardWith struct {
	*card
	side *gpucctest.Side
}

func call(n int, fill byte) []byte { // a message to the firmware: 32 bytes of head, the length at 8
	b := bytes.Repeat([]byte{fill}, n)
	binary.LittleEndian.PutUint32(b[8:], uint32(n))
	return b
}

func TestQueue(t *testing.T) {
	for _, l := range []Layout{Queue595, Queue610} {
		start := func() (*Queue, *Queue, *gpucctest.Firmware) {
			host, card := secret(t)
			k, err := NewCardKeys(host)
			if err != nil {
				t.Fatal(err)
			}
			to, from, err := k.Queues(l)
			if err != nil {
				t.Fatal(err)
			}
			return to, from, gpucctest.NewFirmware(card, l == Queue610)
		}
		to, from, f := start()
		_, _, _, _, body := l.at()
		for i, n := range []int{32, 100, 4096 - body, 4096 - body + 1, 16*4096 - body, 32} {
			b, err := to.Seal(call(n, byte(i)))
			if err != nil {
				t.Fatal(err)
			}
			if got, err := f.Read(b); err != nil || !bytes.Equal(got, call(n, byte(i))) {
				t.Fatalf("layout %d, %d bytes to the firmware: %v", l, n, err)
			}
			b = f.Write(call(n, byte(i)+100))
			if p, err := from.Pages(b); err != nil || p != len(b)/4096 {
				t.Fatalf("%d pages, %v", p, err)
			}
			if got, err := from.Open(b); err != nil || !bytes.Equal(got, call(n, byte(i)+100)) {
				t.Fatalf("layout %d, %d bytes from the firmware: %v", l, n, err)
			}
			if _, err := from.Open(b); err != ErrNotThere {
				t.Errorf("the same message again: %v", err)
			}
		}
		for _, n := range []int{0, 31, 16*4096 - body + 1} {
			if _, err := to.Seal(make([]byte, n)); err == nil {
				t.Errorf("a message of %d bytes", n)
			}
		}

		// half written pages are read again, and count nothing
		b := f.Write(call(5000, 1))
		half := append(bytes.Clone(b[:4096]), make([]byte, 4096)...)
		if _, err := from.Open(half); err != ErrNotThere {
			t.Errorf("half a message: %v", err)
		}
		if _, err := from.Open(b); err != nil {
			t.Errorf("then the whole: %v", err)
		}

		// what the host changes with a good check sum
		fix := func(b []byte) []byte {
			_, _, sum, _, _ := l.at()
			binary.LittleEndian.PutUint32(b[sum:], 0)
			binary.LittleEndian.PutUint32(b[sum:], checkSum(b))
			return b
		}
		tag, extra, _, _, _ := l.at()
		for what, at := range map[string]int{"the message": body + 9, "the end": 4095, "the tag": tag, "the extra data": extra} {
			to, from, f := start()
			b, _ := to.Seal(call(64, 1))
			b[at] ^= 1
			if _, err := f.Read(fix(b)); err == nil {
				t.Errorf("layout %d: %s changed, and the firmware took it", l, what)
			}
			b = f.Write(call(64, 1))
			b[at] ^= 1
			if _, err := from.Open(fix(b)); err != ErrAuth {
				t.Errorf("layout %d: %s changed: %v", l, what, err)
			}
		}
	}
}

func FuzzQueue(f *testing.F) {
	k, _ := NewCardKeys(make([]byte, 48))
	fw := gpucctest.NewFirmware(make([]byte, 48), false)
	f.Add(fw.Write(call(64, 1)), false)
	f.Add(make([]byte, 4096), true)
	f.Fuzz(func(t *testing.T, b []byte, later bool) {
		l := Queue595
		if later {
			l = Queue610
		}
		_, from, _ := k.Queues(l)
		from.Open(b)
	})
}
