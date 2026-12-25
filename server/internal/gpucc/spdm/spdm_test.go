package spdm_test

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha512"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/binary"
	"encoding/pem"
	"errors"
	"io"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc/gpucctest"
	. "llm-asm/server/internal/gpucc/spdm"
)

var le = binary.LittleEndian

func hash(b []byte) []byte { h := sha512.Sum384(b); return h[:] }

// ids makes certificates as the GPU has them: the chip's own and the one that
// signs, and the chain as SPDM sends it.
func ids(t *testing.T) (key *ecdsa.PrivateKey, raw []byte) {
	t.Helper()
	var der [][]byte
	var up *x509.Certificate
	var upKey *ecdsa.PrivateKey
	for i, name := range []string{"root", "GB20X A01 GSP BROM", "GB20X A01 AK"} {
		k, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		c := &x509.Certificate{SerialNumber: big.NewInt(int64(i + 1)), Subject: pkix.Name{CommonName: name, Organization: []string{strings.Repeat("long ", 40)}}, NotBefore: time.Unix(0, 0),
			NotAfter: time.Unix(1<<33, 0), IsCA: i < 2, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageDigitalSignature}
		if i < 2 {
			c.KeyUsage = x509.KeyUsageCertSign
		}
		if up == nil {
			up, upKey = c, k
		}
		b, err := x509.CreateCertificate(rand.Reader, c, up, &k.PublicKey, upKey)
		if err != nil {
			t.Fatal(err)
		}
		up, _ = x509.ParseCertificate(b)
		upKey, key = k, k
		der = append(der, b)
	}
	root := sha512.Sum384(der[0])
	raw = append([]byte{0, 0, 0, 0}, root[:]...)
	raw = append(append(raw, der[1]...), der[2]...)
	le.PutUint16(raw, uint16(len(raw)))
	return key, raw
}

func leaf(certs [][]byte) (*ecdsa.PublicKey, error) {
	c, err := x509.ParseCertificate(certs[len(certs)-1])
	if err != nil {
		return nil, err
	}
	return c.PublicKey.(*ecdsa.PublicKey), nil
}

// peer starts DMTF's libspdm (testdata/libspdm).
func peer(t *testing.T, args ...string) (send func([]byte) error, receive func() ([]byte, error)) {
	t.Helper()
	p := os.Getenv("LIBSPDM_PEER")
	if p == "" {
		t.Skip("LIBSPDM_PEER is not set (testdata/libspdm/build.sh)")
	}
	cmd := exec.Command(p, args...)
	cmd.Stderr = os.Stderr
	in, _ := cmd.StdinPipe()
	out, _ := cmd.StdoutPipe()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { in.Close(); cmd.Wait() })
	return func(b []byte) error {
			_, err := in.Write(append(le.AppendUint32(nil, uint32(len(b))), b...))
			return err
		}, func() ([]byte, error) {
			var n [4]byte
			if _, err := io.ReadFull(out, n[:]); err != nil {
				return nil, err
			}
			b := make([]byte, le.Uint32(n[:]))
			_, err := io.ReadFull(out, b)
			return b, err
		}
}

// Our side against DMTF's card.
func TestLibspdmCard(t *testing.T) {
	key, raw := ids(t)
	dir := t.TempDir()
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "chain"), raw, 0o600)
	os.WriteFile(filepath.Join(dir, "key"), pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0o600)
	send, receive := peer(t, "card", filepath.Join(dir, "chain"), filepath.Join(dir, "key"))
	exchange := func(f []byte) ([]byte, error) {
		if err := send(f); err != nil {
			return nil, err
		}
		return receive()
	}
	s, err := Open(Config{Exchange: exchange, Trust: leaf})
	if err != nil {
		t.Fatal(err)
	}
	f, _ := Frame(0x100, le.AppendUint32(nil, s.ID()))
	if f, err = exchange(f); err != nil || !bytes.Equal(f[12:], s.Export) {
		t.Fatalf("another export secret: %x, %x, %v", f, s.Export, err)
	}
	nonce := [32]byte{1, 2, 3}
	for range 3 {
		rep, err := s.Report(nonce)
		if err != nil {
			t.Fatal(err)
		}
		n := len(rep) - 96
		if !bytes.Equal(rep[4:36], nonce[:]) || !ecdsa.Verify(&key.PublicKey, hash(rep[:n]), new(big.Int).SetBytes(rep[n:n+48]), new(big.Int).SetBytes(rep[n+48:])) {
			t.Fatal("the report's signature")
		}
		for _, f := range []func() error{s.Heartbeat, s.Rekey, s.Heartbeat} {
			if err := f(); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func card(t *testing.T) *gpucctest.Session {
	key, raw := ids(t)
	return &gpucctest.Session{Key: key, Chain: raw}
}

// DMTF's host, set up as NVIDIA's driver does it, against our model of the GPU.
// The model takes nothing but the driver's bytes, so this also shows that they are.
func TestLibspdmHost(t *testing.T) {
	c := card(t)
	send, receive := peer(t, "driver")
	for {
		f, err := receive()
		if err != nil {
			t.Fatalf("%v; the model: %s", err, c.Refused)
		}
		if le.Uint32(f) == 0x100 {
			if !bytes.Equal(f[12:], c.Export) {
				t.Fatal("another export secret")
			}
			break
		}
		if f, err = c.Exchange(f); err != nil {
			t.Fatal(err)
		}
		if err := send(f); err != nil {
			t.Fatal(err)
		}
	}
	if c.Beats != 2 || c.Rekeyed != 1 {
		t.Fatalf("%d heartbeats, %d changes of keys", c.Beats, c.Rekeyed)
	}
}

// Our two sides.
func TestSession(t *testing.T) {
	c := card(t)
	s, err := Open(Config{Exchange: c.Exchange, Trust: leaf})
	if err != nil {
		t.Fatal(err, c.Refused)
	}
	if !bytes.Equal(s.Export, c.Export) || len(s.Export) != 48 {
		t.Fatal("another export secret")
	}
	if _, err := s.Report([32]byte{1}); err != nil {
		t.Fatal(err)
	}
	for i := range 5 {
		if err := errors.Join(s.Heartbeat(), s.Rekey()); err != nil || c.Rekeyed != i+1 {
			t.Fatal(err)
		}
	}
}

// Whatever the host in between does to a frame, in either direction and in
// every message, the session ends, no secret comes out, and nothing more is sent.
func TestTampered(t *testing.T) {
	const messages = 11 // 7 to open it, with a chain in two parts; a report, a heartbeat, 2 for new keys
	run := func(at int, change func(f, before []byte) []byte, toCard bool) (*gpucctest.Session, *Session, int, error) {
		c, n := card(t), 0
		var before, last []byte
		s, err := Open(Config{Trust: leaf, Exchange: func(f []byte) ([]byte, error) {
			n++
			var err error
			if n == at && toCard {
				f = change(bytes.Clone(f), last)
			}
			last = f
			if f, err = c.Exchange(f); err != nil {
				return nil, err
			}
			if n == at && !toCard {
				f = change(bytes.Clone(f), before)
			}
			before = f
			return f, nil
		}})
		if err == nil {
			_, err = s.Report([32]byte{1})
		}
		if err == nil {
			err = s.Heartbeat()
		}
		if err == nil {
			err = s.Rekey()
		}
		return c, s, n, err
	}
	_, _, all, err := run(0, nil, true)
	if err != nil || all != messages {
		t.Fatalf("%d messages, %v", all, err)
	}
	for at := 1; at <= all; at++ {
		for _, toCard := range []bool{true, false} {
			for name, change := range map[string]func(f, before []byte) []byte{
				"a bit at the start":  func(f, _ []byte) []byte { f[12] ^= 1; return f },
				"a bit in the middle": func(f, _ []byte) []byte { f[12+(len(f)-12)/2] ^= 1; return f },
				"a bit at the end":    func(f, _ []byte) []byte { f[len(f)-1] ^= 1; return f },
				"cut":                 func(f, _ []byte) []byte { return f[:len(f)-1] },
				"shorter":             func(f, _ []byte) []byte { le.PutUint32(f[4:], le.Uint32(f[4:])-1); return f },
				"longer":              func(f, _ []byte) []byte { le.PutUint32(f[4:], ^uint32(0)); return f },
				"another kind":        func(f, _ []byte) []byte { f[0] ^= 1; return f },
				"another version":     func(f, _ []byte) []byte { f[8] ^= 1; return f },
				"the one before":      func(_, before []byte) []byte { return bytes.Clone(before) },
				"nothing":             func(_, _ []byte) []byte { return nil },
			} {
				_, s, n, err := run(at, change, toCard)
				if err == nil {
					t.Fatalf("message %d, to the card %v, %s: nobody noticed", at, toCard, name)
				}
				if n > max(at, 6) { // in the clear the transcript shows it, at the key exchange
					t.Errorf("message %d, to the card %v, %s: %d more messages", at, toCard, name, n-at)
				}
				if s != nil && (s.Heartbeat() == nil || s.Rekey() == nil) {
					t.Errorf("message %d, %s: the session goes on", at, name)
				}
			}
		}
	}
}

// Answers that are well formed and signed, but not what this driver takes.
func TestOtherCards(t *testing.T) {
	for _, c := range []struct {
		what string
		code byte
		do   func(m []byte) []byte
		want string
	}{
		{"asks the host for a certificate", 0x64, func(m []byte) []byte { m[6] = 1; return m }, "asks the host for a certificate"},
		{"asks for it later", 0x64, func(m []byte) []byte { m[6] = 2; return m }, "asks the host for a certificate"},
		{"version 1.2 only", 0x04, func(m []byte) []byte { m[7] = 0x12; return m }, "does not speak version 1.1"},
		{"no fresh measurements", 0x61, func(m []byte) []byte { m[8] &^= 0x20; return m }, "capabilities"},
		{"the handshake in the clear", 0x61, func(m []byte) []byte { m[9] |= 0x80; return m }, "capabilities"},
		{"another hash", 0x63, func(m []byte) []byte { m[16] = 1; return m }, "other algorithms"},
		{"another cipher", 0x63, func(m []byte) []byte { m[42] = 1; return m }, "other algorithms"},
		{"wants the host's algorithm", 0x63, func(m []byte) []byte {
			m[2], m[4] = 4, 52
			return slices.Insert(m, 44, 4, 0x20, 0x20, 0)
		}, "other algorithms"},
		{"another heartbeat", 0x64, func(m []byte) []byte { m[2] = 0; return m }, "does not know"},
		{"an unknown record version", 0x64, func(m []byte) []byte { m[len(m)-1] = 0x20; return m }, "does not know"},
		{"an error", 0x65, func(m []byte) []byte { return []byte{0x11, 0x7f, 5, 0} }, "refuses request 0xe5: error 0x5"},
		{"another tag", 0x69, func(m []byte) []byte { m[3] ^= 1; return m }, "KEY_UPDATE"},
	} {
		g := card(t)
		g.Tamper = func(m []byte) []byte {
			if m[1] == c.code {
				m = c.do(m)
			}
			return m
		}
		s, err := Open(Config{Exchange: g.Exchange, Trust: leaf})
		if err == nil {
			err = s.Rekey()
		}
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", c.what, err)
		}
	}
	// an empty table for the host's algorithm is what "none" looks like
	g := card(t)
	g.Tamper = func(m []byte) []byte {
		if m[1] == 0x63 {
			m[2], m[4] = 4, 52
			m = slices.Insert(m, 44, 4, 0x20, 0, 0)
		}
		return m
	}
	if _, err := Open(Config{Exchange: g.Exchange, Trust: leaf}); err != nil {
		t.Error(err)
	}
	// certificates that nobody vouches for: no key exchange
	g = card(t)
	if _, err := Open(Config{Exchange: g.Exchange, Trust: func([][]byte) (*ecdsa.PublicKey, error) { return nil, errors.New("no") }}); err == nil || g.Export != nil {
		t.Error("an unknown certificate")
	}
	// somebody else's key under good certificates
	g, other := card(t), card(t)
	g.Key = other.Key
	if _, err := Open(Config{Exchange: g.Exchange, Trust: leaf}); err == nil || !strings.Contains(err.Error(), "not signed by the GPU's key") {
		t.Error(err)
	}
}

// No answer, whatever it is, makes this side panic.
func FuzzAnswers(f *testing.F) {
	f.Add(uint8(1), []byte{0x11, 4, 0, 0, 0, 1, 0, 0x11})
	f.Add(uint8(3), []byte{0x11, 0x63})
	f.Add(uint8(4), []byte{0x11, 2, 0, 0, 0, 4, 0, 0})
	f.Add(uint8(5), make([]byte, 400))
	f.Fuzz(func(t *testing.T, at uint8, msg []byte) {
		c, n := card(t), uint8(0)
		Open(Config{Trust: leaf, Exchange: func(b []byte) ([]byte, error) {
			if n++; n == at {
				b, _ := Frame(Normal, msg[:min(len(msg), FrameSize-12)])
				return b, nil
			}
			return c.Exchange(b)
		}})
	})
}
