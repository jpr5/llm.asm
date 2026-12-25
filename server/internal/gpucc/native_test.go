package gpucc

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha512"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/binary"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// The no-OS image's own session (gpu/cc/session: Rust, ring and webpki), as a
// Linux program, against the same model of the GPU as the Go side.

type native struct {
	card   *gpucctest.Session
	anchor string // file
}

func newNative(t *testing.T) *native {
	t.Helper()
	n := &native{card: &gpucctest.Session{}, anchor: filepath.Join(t.TempDir(), "anchor.der")}
	var up *x509.Certificate
	var upKey *ecdsa.PrivateKey
	var der [][]byte
	for i, name := range []string{"Test Provisioner", "GB20X A01 GSP BROM", "GB20X A01 GSP FMC LF"} {
		k, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		c := &x509.Certificate{SerialNumber: big.NewInt(int64(i + 1)), Subject: pkix.Name{CommonName: name, Organization: []string{string(bytes.Repeat([]byte("long "), 40))}},
			NotBefore: time.Unix(0, 0), NotAfter: time.Unix(1<<33, 0), IsCA: i < 2, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageDigitalSignature}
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
		upKey, n.card.Key = k, k
		der = append(der, b)
	}
	if err := os.WriteFile(n.anchor, der[0], 0o600); err != nil {
		t.Fatal(err)
	}
	n.card.Chain = append(append(make([]byte, 52), der[1]...), der[2]...)
	binary.LittleEndian.PutUint16(n.card.Chain, uint16(len(n.card.Chain)))
	return n
}

// run starts the program. each gets what it writes and gives the answer; nil: none
// is wanted. It returns the error that the program tells, 0 for none.
func (n *native) run(t *testing.T, driver string, each func(b []byte) []byte) int32 {
	t.Helper()
	cmd := exec.Command(os.Getenv("CC_SESSION"), n.anchor, driver)
	cmd.Stderr = os.Stderr
	in, _ := cmd.StdinPipe()
	out, _ := cmd.StdoutPipe()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		in.Close()
		if err := cmd.Wait(); err != nil && cmd.ProcessState.ExitCode() != 1 {
			t.Fatal(err)
		}
	}()
	for {
		var l [4]byte
		if _, err := io.ReadFull(out, l[:]); err != nil {
			return 1
		}
		b := make([]byte, binary.LittleEndian.Uint32(l[:]))
		if _, err := io.ReadFull(out, b); err != nil {
			t.Fatal(err)
		}
		switch binary.LittleEndian.Uint32(b) {
		case 0x1ff:
			return int32(binary.LittleEndian.Uint32(b[4:]))
		case 0x1fe:
			return 0
		}
		if a := each(b); a != nil {
			in.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(a))), a...))
		}
	}
}

func needNative(t *testing.T) {
	if os.Getenv("CC_SESSION") == "" {
		t.Skip("CC_SESSION is not set (gpu/cc/session/build.sh)")
	}
}

// signed: the last 96 bytes are the key's signature over the others.
func signed(key *ecdsa.PublicKey, b []byte) bool {
	end := len(b) - 96
	h := sha512.Sum384(b[:end])
	return ecdsa.Verify(key, h[:], new(big.Int).SetBytes(b[end:end+48]), new(big.Int).SetBytes(b[end+48:]))
}

func TestNative(t *testing.T) {
	needNative(t)
	for _, driver := range []string{"595", "610"} {
		n := newNative(t)
		var f *gpucctest.Firmware
		var side *gpucctest.Side
		told := map[uint32]int{}
		status := n.run(t, driver, func(b []byte) []byte {
			what := binary.LittleEndian.Uint32(b)
			if what < 0x100 {
				a, err := n.card.Exchange(b)
				if err != nil {
					t.Fatal(err)
				}
				return a
			}
			if f == nil {
				f = gpucctest.NewFirmware(n.card.Export, driver == "610")
				for i := range f.Masks {
					f.Masks[i] = [12]byte{4, 5, 6}
				}
			}
			b = b[4:]
			i := told[what]
			told[what]++
			switch what {
			case 0x100: // a report
				if b[4] != 1 || b[6] != 3 || !signed(&n.card.Key.PublicKey, b) {
					t.Error("the report")
				}
			case 0x101: // what the GPU signed for this session
				if !bytes.Equal(b[:4], []byte{0x10, 0x84, 0, 0}) || !signed(&n.card.Key.PublicKey, b) {
					t.Error("the session's signature")
				}
			case 0x102:
				if !bytes.Equal(b, n.card.Chain[52:]) {
					t.Error("the certificates")
				}
			case 0x110: // a message to the firmware, which answers with it, changed
				m, err := f.Read(b)
				if err != nil {
					t.Fatal(err)
				}
				for k := range m[12:] {
					if m[12+k] != byte(i) {
						t.Fatal("the message to the firmware")
					}
				}
				return f.Write(call(len(m), byte(i)+50))
			case 0x111:
				if !bytes.Equal(b, call(len(b), byte(i)+50)) {
					t.Error("the message from the firmware")
				}
			case 0x120: // a security-engine channel's first message and signature
				s := f.Security(i % 3)
				got, err := s.Open(b[:80])
				if err != nil || !bytes.Equal(got, bytes.Repeat([]byte{byte(i)}, 64)) || !s.Signed([]byte("methods."), b[80:112]) {
					t.Errorf("security engine, channel %d: %v", i, err)
				}
			case 0x140: // bytes for the GPU's memory, and some out of it
				got, err := f.Mover().Open(b)
				if err != nil || !bytes.Equal(got, bytes.Repeat([]byte{byte(i)}, 4096)) {
					t.Errorf("memory, message %d: %v", i, err)
				}
				return f.Mover().Seal(bytes.Repeat([]byte{byte(i) + 7}, 4096))
			case 0x141:
				if !bytes.Equal(b, bytes.Repeat([]byte{byte(i) + 7}, 4096)) {
					t.Errorf("memory, answer %d", i)
				}
			case 0x130: // a copy channel's message in, and one out
				if i%3 == 0 {
					side = f.Copy()
				}
				got, err := side.Open(b)
				if err != nil || !bytes.Equal(got, bytes.Repeat([]byte{byte(i/3 + i%3)}, 4096)) {
					t.Errorf("copy channel, message %d: %v", i, err)
				}
				return side.Seal(bytes.Repeat([]byte{byte(i) + 100}, 4096))
			case 0x131:
				if !bytes.Equal(b, bytes.Repeat([]byte{byte(i) + 100}, 4096)) {
					t.Errorf("copy channel, answer %d", i)
				}
			}
			return nil
		})
		if status != 0 || n.card.Beats != 2 || n.card.Rekeyed != 1 {
			t.Errorf("driver %s: status %d, %d heartbeats, %d changes of keys", driver, status, n.card.Beats, n.card.Rekeyed)
		}
		if fmt.Sprint(told) != "map[256:1 257:1 258:1 272:5 273:5 288:6 304:9 305:9 320:2 321:2]" {
			t.Errorf("driver %s: %v", driver, told)
		}
	}
}

// As TestTampered of package spdm.
func TestNativeTampered(t *testing.T) {
	needNative(t)
	n := newNative(t)
	run := func(at int, toCard bool, change func(b, before []byte) []byte) (int, int32) {
		key, chain := n.card.Key, n.card.Chain
		n.card = &gpucctest.Session{Key: key, Chain: chain}
		count, before, last := 0, []byte(nil), []byte(nil)
		status := n.run(t, "595", func(b []byte) []byte {
			if binary.LittleEndian.Uint32(b) == 0x110 {
				return []byte{} // far enough
			}
			if b[1] == 1 {
				return nil
			}
			if count++; count == at && toCard {
				b = change(bytes.Clone(b), last)
			}
			last = b
			a, err := n.card.Exchange(b)
			if err != nil {
				return []byte{}
			}
			if count == at && !toCard {
				a = change(bytes.Clone(a), before)
			}
			before = a
			return a
		})
		return count, status
	}
	all, _ := run(0, true, nil)
	if all != 13 { // 6 to open it; three reports, a heartbeat, 2 for new keys, a heartbeat
		t.Fatalf("%d messages: %s", all, n.card.Refused)
	}
	le := binary.LittleEndian
	for at := 1; at <= all; at++ {
		for _, toCard := range []bool{true, false} {
			for name, change := range map[string]func(b, before []byte) []byte{
				"a bit at the start":  func(b, _ []byte) []byte { b[12] ^= 1; return b },
				"a bit in the middle": func(b, _ []byte) []byte { b[12+(len(b)-12)/2] ^= 1; return b },
				"a bit at the end":    func(b, _ []byte) []byte { b[len(b)-1] ^= 1; return b },
				"cut":                 func(b, _ []byte) []byte { return b[:len(b)-1] },
				"shorter":             func(b, _ []byte) []byte { le.PutUint32(b[4:], le.Uint32(b[4:])-1); return b },
				"longer":              func(b, _ []byte) []byte { le.PutUint32(b[4:], ^uint32(0)); return b },
				"another kind":        func(b, _ []byte) []byte { b[0] ^= 1; return b },
				"another version":     func(b, _ []byte) []byte { b[8] ^= 1; return b },
				"the one before":      func(_, before []byte) []byte { return append([]byte{}, before...) },
				"nothing":             func(_, _ []byte) []byte { return []byte{} },
			} {
				count, status := run(at, toCard, change)
				if status >= 0 || count > max(at, 5) {
					t.Errorf("message %d, to the card %v, %s: status %d after %d messages", at, toCard, name, status, count)
				}
			}
		}
	}
}

// Cards that this driver must not take, by the error it gives (gpu/cc/session/cc.h).
func TestNativeOtherCards(t *testing.T) {
	needNative(t)
	good := newNative(t)
	open := func(n *native) int32 {
		return n.run(t, "595", func(b []byte) []byte {
			if b[1] == 1 {
				if binary.LittleEndian.Uint32(b) == 0x110 {
					return []byte{}
				}
				return nil
			}
			a, _ := n.card.Exchange(b)
			return append([]byte{}, a...)
		})
	}
	for _, c := range []struct {
		what   string
		code   byte
		do     func(m []byte) []byte
		status int32
	}{
		{"asks the host for a certificate", 0x64, func(m []byte) []byte { m[6] = 1; return m }, -7},
		{"version 1.2 only", 0x04, func(m []byte) []byte { m[7] = 0x12; return m }, -4},
		{"another capability", 0x61, func(m []byte) []byte { m[9] |= 0x80; return m }, -4},
		{"another hash", 0x63, func(m []byte) []byte { m[16] = 1; return m }, -4},
		{"another cipher", 0x63, func(m []byte) []byte { m[42] = 1; return m }, -4},
		{"another heartbeat", 0x64, func(m []byte) []byte { m[2] = 0; return m }, -2},
		{"an error", 0x65, func(m []byte) []byte { return []byte{0x11, 0x7f, 5, 0} }, -3},
	} {
		n := &native{card: &gpucctest.Session{Key: good.card.Key, Chain: good.card.Chain}, anchor: good.anchor}
		n.card.Tamper = func(m []byte) []byte {
			if m[1] == c.code {
				m = c.do(m)
			}
			return m
		}
		if s := open(n); s != c.status {
			t.Errorf("%s: %d, not %d", c.what, s, c.status)
		}
	}
	other := newNative(t)
	if s := open(&native{card: &gpucctest.Session{Key: good.card.Key, Chain: good.card.Chain}, anchor: other.anchor}); s != -5 {
		t.Errorf("somebody else's certificates: %d", s)
	}
	if s := open(&native{card: &gpucctest.Session{Key: other.card.Key, Chain: good.card.Chain}, anchor: good.anchor}); s != -6 {
		t.Errorf("somebody else's key: %d", s)
	}

	// A real card's certificates under NVIDIA's own: they are taken, and then the model can't sign for them.
	b, err := os.ReadFile("../attest/verify/testdata/google-g4-gpu.json")
	if err != nil {
		t.Fatal(err)
	}
	var g4 struct{ Chain string }
	if err := json.Unmarshal(b, &g4); err != nil {
		t.Fatal(err)
	}
	signs, rest := pem.Decode([]byte(g4.Chain))
	chip, _ := pem.Decode(rest)
	raw := append(append(make([]byte, 52), chip.Bytes...), signs.Bytes...)
	binary.LittleEndian.PutUint16(raw, uint16(len(raw)))
	if s := open(&native{card: &gpucctest.Session{Key: good.card.Key, Chain: raw}}); s != -6 {
		t.Errorf("a real card's certificates: %d", s)
	}
	raw[len(raw)-1] ^= 1
	if s := open(&native{card: &gpucctest.Session{Key: good.card.Key, Chain: raw}}); s != -5 {
		t.Errorf("a real card's certificates, one changed: %d", s)
	}
}

// And against DMTF's libspdm in the GPU's place.
func TestNativeLibspdm(t *testing.T) {
	needNative(t)
	if os.Getenv("LIBSPDM_PEER") == "" {
		t.Skip("LIBSPDM_PEER is not set (spdm/testdata/libspdm/build.sh)")
	}
	n := newNative(t)
	dir := t.TempDir()
	der, err := x509.MarshalPKCS8PrivateKey(n.card.Key)
	if err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "chain"), n.card.Chain, 0o600)
	os.WriteFile(filepath.Join(dir, "key"), pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0o600)
	peer := exec.Command(os.Getenv("LIBSPDM_PEER"), "card", filepath.Join(dir, "chain"), filepath.Join(dir, "key"))
	peer.Stderr = os.Stderr
	in, _ := peer.StdinPipe()
	out, _ := peer.StdoutPipe()
	if err := peer.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { in.Close(); peer.Wait() }()
	ask := func(b []byte) []byte {
		in.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(b))), b...))
		var l [4]byte
		if _, err := io.ReadFull(out, l[:]); err != nil {
			t.Fatal(err)
		}
		b = make([]byte, binary.LittleEndian.Uint32(l[:]))
		io.ReadFull(out, b)
		return b
	}
	var id []byte
	queued := false
	n.run(t, "595", func(b []byte) []byte {
		switch what := binary.LittleEndian.Uint32(b); {
		case what < 0x100:
			if what == 1 && id == nil {
				id = bytes.Clone(b[12:16])
			}
			return ask(b)
		case what == 0x110: // the first message to the firmware is under a key of libspdm's export secret
			f := binary.LittleEndian.AppendUint32(nil, 0x100)
			f = append(append(f, 4, 0, 0, 0, 0x10, 0, 0, 0), id...)
			_, err := gpucctest.NewFirmware(ask(f)[12:], false).Read(b[4:])
			if queued = err == nil; err != nil {
				t.Error(err)
			}
			return []byte{}
		}
		return nil
	})
	if !queued {
		t.Error("no message under the session's keys")
	}
}
