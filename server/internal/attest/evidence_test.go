//go:build !nocvm

package attest

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"math/big"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestReplay(t *testing.T) {
	base := make([]byte, 32)
	a, b := sha256.Sum256([]byte("a")), sha256.Sum256([]byte("b"))
	got, err := Replay(base, []Event{{Name: "x", SHA256: hex.EncodeToString(a[:])}, {Name: "y", SHA256: hex.EncodeToString(b[:])}})
	if err != nil {
		t.Fatal(err)
	}
	s1 := sha256.Sum256(append(append([]byte(nil), base...), a[:]...))
	s2 := sha256.Sum256(append(s1[:], b[:]...))
	if hex.EncodeToString(got) != hex.EncodeToString(s2[:]) {
		t.Fatalf("replay %x, want %x", got, s2)
	}
	if _, err := Replay(base, []Event{{Name: "x", SHA256: "abcd"}}); err == nil {
		t.Fatal("short digest accepted")
	}
}

func TestCheckBareMetalEvents(t *testing.T) {
	ev := func(names ...string) []Event {
		var out []Event
		for _, n := range names {
			out = append(out, Event{Name: n, SHA256: strings.Repeat("0", 64)})
		}
		return out
	}
	for _, ok := range [][]Event{ev("config", "manifest", "model"), ev("config", "manifest", "model", "tls")} {
		if err := CheckBareMetalEvents(ok); err != nil {
			t.Error(err)
		}
	}
	absent := ev("config", "manifest", "model", "tls")
	absent[3].Absent = true
	for _, bad := range [][]Event{nil, ev("config", "manifest"), ev("tls", "config", "manifest", "model"), ev("config", "manifest", "tls"),
		ev("config", "manifest", "model", "tls", "tls"), ev("config", "manifest", "model", "firmware"), absent} {
		if CheckBareMetalEvents(bad) == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}

func TestCheckEventNames(t *testing.T) {
	ev := func(names ...string) []Event {
		out := make([]Event, len(names))
		for i, n := range names {
			out[i] = Event{Name: n}
		}
		return out
	}
	for _, ok := range [][]string{
		{"engine", "server", "manifest", "model"},
		{"engine", "server", "manifest", "model", "draft"},
		{"engine", "server", "manifest", "model", "kev"},
		{"engine", "server", "manifest", "model", "draft", "kev"},
		{"engine", "server", "manifest", "model", "tls"},
		{"engine", "server", "manifest", "model", "ple"},
		{"engine", "server", "manifest", "model", "ple", "draft", "kev", "tls"},
		{"engine", "server", "manifest", "model", "draft", "kev", "tls"},
	} {
		if err := CheckEventNames(ev(ok...)); err != nil {
			t.Errorf("%v: %v", ok, err)
		}
	}
	for _, bad := range [][]string{
		{"engine", "server", "model"},
		{"server", "engine", "manifest", "model"},
		{"engine", "server", "manifest", "model", "kev", "draft"},
		{"engine", "server", "manifest", "model", "model"},
		{"engine", "server", "manifest", "model", "draft", "draft"},
		{"engine", "server", "manifest", "model", "tls", "kev"},
		{"engine", "server", "manifest", "model", "draft", "ple"},
	} {
		if err := CheckEventNames(ev(bad...)); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}

func hclReport(runtime string, declared uint32) []byte {
	b := make([]byte, hclHeaderSize+hclHWReportSize+hclReqDataHdr+len(runtime))
	binary.LittleEndian.PutUint32(b, hclSignature)
	rd := b[hclHeaderSize+hclHWReportSize:]
	binary.LittleEndian.PutUint32(rd[8:], HCLReportTypeSNP)
	binary.LittleEndian.PutUint32(rd[12:], HCLHashSHA256)
	binary.LittleEndian.PutUint32(rd[16:], declared)
	copy(rd[hclReqDataHdr:], runtime)
	return b
}

func TestParseHCLReport(t *testing.T) {
	r, err := ParseHCLReport(hclReport(`{"keys":[]}`, 11))
	if err != nil || string(r.RuntimeData) != `{"keys":[]}` || r.ReportType != HCLReportTypeSNP || len(r.HWReport) != 1184 {
		t.Fatalf("parse: %v %+v", err, r)
	}
	if _, err := ParseHCLReport(hclReport(`{}`, 3)); err == nil {
		t.Fatal("runtime data longer than the buffer accepted")
	}
	b := hclReport(`{}`, 2)
	b[0] = 'X'
	if _, err := ParseHCLReport(b); err == nil || !strings.Contains(err.Error(), "HCLA") {
		t.Fatalf("bad signature: %v", err)
	}
	if _, err := ParseHCLReport(b[:100]); err == nil {
		t.Fatal("short report accepted")
	}
}

func TestQualifyingData(t *testing.T) {
	n := []byte("nonce")
	if len(QualifyingData(n)) != 32 || len(UserData(n)) != 64 || string(UserData(n)[:32]) != string(QualifyingData(n)) {
		t.Fatal("sizes")
	}
}

// The tls digest covers the key, not the certificate: a renewal with the
// same key keeps it, another key changes it.
func TestTLSKeyDigest(t *testing.T) {
	k1, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	k2, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	cert := func(k *ecdsa.PrivateKey, serial int64) *x509.Certificate {
		tmpl := &x509.Certificate{SerialNumber: big.NewInt(serial), NotBefore: time.Now(), NotAfter: time.Now().Add(time.Hour)}
		der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &k.PublicKey, k)
		if err != nil {
			t.Fatal(err)
		}
		c, _ := x509.ParseCertificate(der)
		return c
	}
	a, b, c := TLSKeyDigest(cert(k1, 1)), TLSKeyDigest(cert(k1, 2)), TLSKeyDigest(cert(k2, 1))
	if len(a) != 32 || hex.EncodeToString(a) != hex.EncodeToString(b) || hex.EncodeToString(a) == hex.EncodeToString(c) {
		t.Fatal("digest does not follow the key")
	}
}

func TestSteeredImage(t *testing.T) {
	event := func(names ...string) (l []Event) {
		for _, n := range names {
			l = append(l, Event{Name: n})
		}
		return
	}
	for _, c := range []struct {
		events  []Event
		steered bool
		ok      bool
	}{
		{event("config", "manifest", "model"), false, true},
		{event("config", "manifest", "model", "tls"), false, true},
		{event("config", "manifest", "model", "steer"), true, true},
		{event("config", "manifest", "model", "steer", "tls"), true, true},
		{event("config", "manifest", "model", "tls", "steer"), true, false},
		{event("config", "manifest", "steer", "model"), false, false},
		{event("config", "manifest", "steer"), true, false},
		{event("config", "manifest", "model", "steer", "steer"), true, false},
		{event("config", "manifest", "model", "firmware"), false, false},
		{[]Event{{Name: "config"}, {Name: "manifest"}, {Name: "model"}, {Name: "steer", Absent: true}}, false, false},
	} {
		_, steered := ImageFiles(c.events)
		if err := CheckBareMetalEvents(c.events); (err == nil) != c.ok || steered != c.steered {
			t.Errorf("%v: %v, steered %v", c.events, err, steered)
		}
	}
}

// Evidence comes from whoever is to be checked: what it takes to read is bounded by counting it first.
func TestReadEvidenceBounded(t *testing.T) {
	if ev, err := ReadEvidence([]byte(`{"nonce":"00","events":[{"name":"a, [b {","sha256":"\","}]}`)); err != nil || len(ev.Events) != 1 {
		t.Fatal(ev, err)
	}
	list := func(e string, size int) []byte { // as large as evidence may be, or as many as fit
		return []byte(`{"events":[` + strings.Repeat(e+",", (size-20)/(len(e)+1)-1) + e + `]}`)
	}
	for _, e := range []string{"0", `""`, "{}", "[]", "null", `{"name":""}`} {
		var before, after runtime.MemStats
		b := list(e, maxEvidence)
		runtime.ReadMemStats(&before)
		_, err := ReadEvidence(b)
		runtime.ReadMemStats(&after)
		if took := after.TotalAlloc - before.TotalAlloc; err == nil || took > 1<<20 {
			t.Errorf("a list of %s: %v, %d MiB", e, err, took>>20)
		}
	}
	for what, b := range map[string][]byte{"too long": []byte(`{"nonce":"` + strings.Repeat("a", maxEvidence) + `"}`), "not UTF-8": []byte("{\"nonce\":\"\xff\"}")} {
		if _, err := ReadEvidence(b); err == nil {
			t.Error(what, "is taken")
		}
	}
}
