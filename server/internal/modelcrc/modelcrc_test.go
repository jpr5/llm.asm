package modelcrc

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestSumCheckValue(t *testing.T) {
	// the CRC-32C check value (RFC 3720, appendix B.4)
	if got := Sum([]byte("123456789")); got != 0xE3069283 {
		t.Fatalf("Sum = %#x, want 0xe3069283", got)
	}
}

func model(t *testing.T, n int) (string, []byte) {
	t.Helper()
	b := make([]byte, n)
	rand.New(rand.NewSource(int64(n))).Read(b)
	p := filepath.Join(t.TempDir(), "m.asmbin")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p, b
}

func TestRoundTripAndBlockSizes(t *testing.T) {
	for _, n := range []int{1, 4095, 4096, 65536, 65537, 300001} {
		p, b := model(t, n)
		for _, bs := range []int{4096, DefaultBlock, MaxBlock} {
			s, err := Build(p, bs)
			if err != nil {
				t.Fatal(err)
			}
			if want := (n + bs - 1) / bs; len(s.CRCs) != want || s.Size != int64(n) {
				t.Fatalf("n=%d bs=%d: %d blocks of size %d", n, bs, len(s.CRCs), s.Size)
			}
			for i, c := range s.CRCs {
				if c != Sum(b[i*bs:min((i+1)*bs, n)]) {
					t.Fatalf("n=%d bs=%d block %d", n, bs, i)
				}
			}
			m := s.Marshal()
			if len(m) != HeaderBytes+4*len(s.CRCs) || binary.LittleEndian.Uint32(m) != Magic {
				t.Fatalf("marshal: %d bytes", len(m))
			}
			s2, err := Parse(m)
			if err != nil || s2.Size != s.Size || s2.Block != bs || len(s2.CRCs) != len(s.CRCs) {
				t.Fatalf("parse: %v", err)
			}
			if err := Check(p, s2); err != nil {
				t.Fatalf("check: %v", err)
			}
		}
	}
	if _, err := Build("x", 1000); err == nil {
		t.Fatal("block size 1000 accepted")
	}
}

func TestWriterMatchesBuildInPieces(t *testing.T) {
	p, b := model(t, 200000)
	want, _ := Build(p, 0)
	w := NewWriter(0)
	for i := 0; i < len(b); i += 7777 {
		w.Write(b[i:min(i+7777, len(b))])
	}
	if !bytes.Equal(w.Sidecar().Marshal(), want.Marshal()) {
		t.Fatal("writer in pieces differs from Build")
	}
}

func TestParseRefusesDamage(t *testing.T) {
	p, _ := model(t, 100000)
	s, _ := Build(p, 0)
	good := s.Marshal()
	cases := map[string][]byte{
		"empty":       nil,
		"cut short":   good[:len(good)-4],
		"one longer":  append(append([]byte(nil), good...), 0),
		"bad magic":   func() []byte { b := bytes.Clone(good); b[0] ^= 1; return b }(),
		"table":       func() []byte { b := bytes.Clone(good); b[HeaderBytes+1] ^= 1; return b }(),
		"block count": func() []byte { b := bytes.Clone(good); b[20]++; return b }(),
		"block size":  func() []byte { b := bytes.Clone(good); binary.LittleEndian.PutUint32(b[16:], 3000); return b }(),
	}
	for name, b := range cases {
		if _, err := Parse(b); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
	b := bytes.Clone(good)
	binary.LittleEndian.PutUint32(b[4:], 2)
	if _, err := Parse(b); err == nil || errors.Is(err, ErrDamaged) {
		t.Errorf("version 2: %v", err)
	}
}

func TestCheckFindsDamage(t *testing.T) {
	p, b := model(t, 1<<20)
	s, _ := Build(p, 0)
	var m *MismatchError
	// one byte flipped in the middle: its block
	f := bytes.Clone(b)
	f[600000] ^= 0x10
	os.WriteFile(p, f, 0o644)
	if err := Check(p, s); !errors.As(err, &m) || m.Offset != 600000/DefaultBlock*DefaultBlock {
		t.Fatalf("flipped byte: %v", err)
	}
	// the last 75% zeroed: the first block that differs
	z := append(bytes.Clone(b[:len(b)/4]), make([]byte, len(b)-len(b)/4)...)
	os.WriteFile(p, z, 0o644)
	if err := Check(p, s); !errors.As(err, &m) || m.Offset != int64(len(b)/4) {
		t.Fatalf("zeroed tail: %v", err)
	}
	// cut short, and longer
	os.WriteFile(p, b[:1000], 0o644)
	if err := Check(p, s); !errors.As(err, &m) || m.Offset != 1000 {
		t.Fatalf("cut short: %v", err)
	}
	os.WriteFile(p, append(bytes.Clone(b), 1), 0o644)
	if err := Check(p, s); !errors.As(err, &m) {
		t.Fatalf("longer: %v", err)
	}
}

func TestCheckFile(t *testing.T) {
	p, b := model(t, 70000)
	if r, err := CheckFile(p); r != Unverified || err != nil {
		t.Fatalf("no check file: %v %v", r, err)
	}
	s, _ := Build(p, 0)
	if err := WriteFile(p+Suffix, s); err != nil {
		t.Fatal(err)
	}
	if r, err := CheckFile(p); r != Verified || err != nil {
		t.Fatalf("clean: %v %v", r, err)
	}
	b[69999] ^= 1
	os.WriteFile(p, b, 0o644)
	if _, err := CheckFile(p); err == nil {
		t.Fatal("damaged file passed")
	}
	os.WriteFile(p+Suffix, []byte("junk"), 0o644)
	if _, err := CheckFile(p); !errors.Is(err, ErrDamaged) {
		t.Fatalf("junk check file: %v", err)
	}
}
