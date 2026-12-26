package recording

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/gpucc/spdm"
)

// made is a recording of our own two sides, in the form of the driver's.
func made(t *testing.T) ([]Record, func([][]byte) (*ecdsa.PublicKey, error)) {
	key, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	chain := append(make([]byte, 52), 0x30, 0x82, 0, 0)
	chain[0] = byte(len(chain))
	card := &gpucctest.Session{Key: key, Chain: chain}
	trust := func([][]byte) (*ecdsa.PublicKey, error) { return &key.PublicKey, nil }
	p := make([]byte, 88+256)
	for at, v := range map[int]uint64{0: 0x40, 128: 503808, 136: 0xb300, 144: 0xa00, 192: 0x300000, 216: 0x8400000, 248: 0x100000, 280: 0x20000} {
		le.PutUint64(p[at:], v)
	}
	le.PutUint32(p[56:], 1)
	le.PutUint64(p[64:], 0x12345000)
	le.PutUint32(p[72:], 0x1200)
	b := Append(nil, Written, []byte{0xc0, 0x2a, 0x8f, 0, 1, 0, 0, 0})
	b = Append(b, Start, p)
	s, err := spdm.Open(spdm.Config{Trust: trust, Exchange: func(f []byte) ([]byte, error) {
		b = Append(b, ToGPU, f)
		a, err := card.Exchange(f)
		b = Append(b, FromGPU, a)
		return a, err
	}})
	if err != nil {
		t.Fatal(err)
	}
	b = Append(b, Secret, s.Export[:32])
	c, err := gpucc.NewCardKeys(slices.Clone(s.Export))
	if err != nil {
		t.Fatal(err)
	}
	seal := func(kind uint32, key []byte, n uint64, extra, plain []byte) {
		iv := append(le.AppendUint64(nil, n), 0, 0, 0, 0)
		b = Append(b, kind, key, iv, le.AppendUint32(nil, uint32(len(extra))), extra, plain)
		if kind == Encrypted {
			k, _ := aes.NewCipher(key)
			g, _ := cipher.NewGCM(k)
			b = Append(b, Tag, g.Seal(nil, iv, plain, extra)[len(plain):])
		}
	}
	to, _, err := c.Queues(gpucc.Queue595)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		m := make([]byte, 4096-48)
		le.PutUint32(m[8:], 200)
		le.PutUint32(m[12:], 76)
		le.PutUint32(m[40:], gpucc.MemoryCommand)
		seq := append([]byte{byte(i)}, make([]byte, 15)...)
		seal(Encrypted, c.Named("cpu_gsp_dma"), uint64(i+1), nil, make([]byte, 4096))
		seal(Encrypted, c.Named("cpu_gsp_locked_rpc"), uint64(i+1), seq, m)
		pages, err := to.Seal(m[:200])
		if err != nil {
			t.Fatal(err)
		}
		b = Append(b, Sent, pages[:64])
		seal(Decrypted, c.Named("gsp_cpu_locked_rpc"), uint64(i+1), seq, m)
	}
	for i := range 2 { // two operations of the security engine
		nonce := make([]byte, 32)
		nonce[0], nonce[24] = byte(i+1), 1
		methods := le.AppendUint32(le.AppendUint32(nil, 0x470), 0)
		h := hmac.New(sha256.New, c.Named("cpu_sec2_hmac_user"))
		h.Write(append(slices.Clone(methods), nonce...))
		b = Append(b, Signed, c.Named("cpu_sec2_hmac_user"), methods, nonce, h.Sum(nil))
	}
	c.Copy()
	seal(Encrypted, c.Copy()[12:44], 1, nil, []byte("sixteen bytes of"))
	rs, err := Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	return rs, trust
}

func TestRecording(t *testing.T) {
	if f := os.Getenv("TIE_CC_RECORDING"); f != "" { // a real one
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		rs, err := Parse(b)
		if err != nil {
			t.Error(err)
		}
		var w strings.Builder
		err = Check(rs, func(c [][]byte) (*ecdsa.PublicKey, error) {
			k, _, err := verify.SessionKey(c, time.Now())
			return k, err
		}, &w)
		t.Log("\n" + w.String())
		if err != nil {
			t.Error(err)
		}
		return
	}
	rs, trust := made(t)
	var w strings.Builder
	if err := Check(rs, trust, &w); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"register write 0x8f2ac0 0x00000001", "our 4 requests are the driver's", "to   function 76, 200 bytes, result 0x0: command 0x20800afa",
		"cpu_gsp_dma: 3 messages, 12288 bytes", "copy channel's key 1, in: 1 messages",
		"3 messages to the firmware have our head (48 bytes; 0 with", "cpu_sec2_hmac_user, channel 1: 2 signatures"} {
		if !strings.Contains(w.String(), s) {
			t.Errorf("no %q in\n%s", s, w.String())
		}
	}
	// anything that isn't as ours is found
	at := func(kind uint32, n int) int {
		for i, r := range rs {
			if r.Kind == kind {
				if n--; n < 0 {
					return i
				}
			}
		}
		t.Fatal("no such record")
		return 0
	}
	for name, c := range map[string]struct {
		rec, off int
		want     string
	}{
		"another request":            {at(ToGPU, 1), 20, "request 1 differs"},
		"another offer":              {at(ToGPU, 4), 12 + 140, "request 4 differs"},
		"the session buffer":         {at(Start, 0), 72, "session buffer"},
		"another second stage":       {at(Start, 0), 128, "second stage's size"},
		"another secret":             {at(Secret, 0), 0, "a key that we don't make"},
		"an IV that isn't the count": {at(Encrypted, 2), 32, "has the IV"},
		"another sequence number":    {at(Decrypted, 1), 48, "extra data"},
		"a tag":                      {at(Tag, 6), 3, "another tag"},
		"the head of a message":      {at(Sent, 1), 40, "another head"},
		"a signature":                {at(Signed, 0), 32 + 8 + 32 + 5, "another signature"},
	} {
		x := slices.Clone(rs)
		x[c.rec].Data = bytes.Clone(x[c.rec].Data)
		x[c.rec].Data[c.off] ^= 0x40
		if err := Check(x, trust, &strings.Builder{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Parse([]byte{1, 0, 0, 0, 9, 0, 0, 0}); err == nil {
		t.Error("a recording that is cut off")
	}
}
