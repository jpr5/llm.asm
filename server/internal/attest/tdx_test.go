//go:build !nocvm

package attest

// Asking configfs-tsm for quotes, against go-configfs-tsm's fake of it; and the
// checks of what comes back. The verifier's side, with signatures, is in
// verify/tdx_test.go. Nothing here ran on a TDX machine.

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-configfs-tsm/configfs/configfsi"
	"github.com/google/go-configfs-tsm/configfs/faketsm"
)

// tdQuote is a TD quote in shape only: header, body, nothing signed.
func tdQuote(version uint16, rd []byte) []byte {
	body := map[uint16]int{4: 48, 5: 54}[version]
	q := make([]byte, body+600)
	binary.LittleEndian.PutUint16(q, version)
	binary.LittleEndian.PutUint32(q[4:], 0x81)
	copy(q[body+520:], rd)
	return q
}

func fakeTSM(provider string) (*faketsm.Client, *faketsm.ReportSubsystem) {
	sub := faketsm.ReportV7(0)
	make := sub.MakeEntry
	sub.MakeEntry = func() *faketsm.ReportEntry {
		e := make()
		e.ROAttrs = map[string][]byte{"provider": []byte(provider + "\n")} // readable before anything is written
		return e
	}
	read := sub.ReadAttr
	sub.ReadAttr = func(e *faketsm.ReportEntry, attr string) ([]byte, error) {
		switch attr {
		case "provider":
			return []byte(provider + "\n"), nil
		case "outblob":
			return tdQuote(4, e.InAttrs["inblob"].Value), nil
		}
		return read(e, attr)
	}
	return &faketsm.Client{Subsystems: map[string]configfsi.Client{"report": sub}}, sub
}

func tdxOptions(t *testing.T) Options {
	p := filepath.Join(t.TempDir(), "f")
	os.WriteFile(p, []byte("x"), 0o644)
	return Options{Files: []File{{Name: "engine", Path: p}, {Name: "server", Path: p}, {Name: "manifest", Path: p}, {Name: "model", Path: p}}}
}

func TestTSMQuotes(t *testing.T) {
	c, sub := fakeTSM("tdx_guest")
	guest, err := TSMQuotes(c)
	if err != nil {
		t.Fatal(err)
	}
	d, err := OpenTDX(guest, tdxOptions(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"nonce one", "nonce two"} {
		ev, err := d.Evidence([]byte(n), nil)
		if err != nil {
			t.Fatal(err)
		}
		want := SNPReportData([]byte(n), d.PCRValue())
		if got, _ := tdxQuoteReportData(ev.Platform.TDQuote); !bytes.Equal(got, want[:]) || ev.PCRBase != strings.Repeat("00", 32) {
			t.Fatalf("report data %x, want %x, base %s", got, want, ev.PCRBase)
		}
	}
	if len(sub.Entries) != 0 {
		t.Fatalf("%d report entries left behind", len(sub.Entries))
	}
	snp, sub := fakeTSM("sev_guest")
	if _, err := TSMQuotes(snp); err == nil || !strings.Contains(err.Error(), "sev_guest") || len(sub.Entries) != 0 {
		t.Fatalf("an SEV-SNP guest taken for a TDX one, or its entry left: %v", err)
	}
}

// One entry made beforehand, as a container has it.
func TestTSMEntryQuotes(t *testing.T) {
	c, sub := fakeTSM("tdx_guest")
	sub.Entries = map[string]*faketsm.ReportEntry{"tie": sub.MakeEntry()}
	guest, err := entryQuotes(c)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		rd := [64]byte{byte(i + 1)}
		q, err := guest(rd)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := tdxQuoteReportData(q); !bytes.Equal(got, rd[:]) {
			t.Fatalf("report data %x", got)
		}
	}
	if len(sub.Entries) != 1 {
		t.Fatal("the entry was removed")
	}
	// somebody else writes to it between our write and our read
	read := sub.ReadAttr
	sub.ReadAttr = func(e *faketsm.ReportEntry, attr string) ([]byte, error) {
		b, err := read(e, attr)
		if attr == "outblob" {
			e.WriteGeneration++
		}
		return b, err
	}
	if _, err := guest([64]byte{9}); err == nil || !strings.Contains(err.Error(), "generation") {
		t.Fatalf("a quote for someone else's report data: %v", err)
	}
}

// The directory an entry is mounted at: its files are read and written there
// and nothing is made or removed. (An ordinary directory has no kernel behind
// it to answer.)
func TestTSMEntryDir(t *testing.T) {
	dir := t.TempDir()
	if _, err := TSMEntryQuotes(dir); err == nil {
		t.Fatal("an empty directory taken for a report entry")
	}
	for n, s := range map[string]string{"generation": "7\n", "provider": "tdx_guest\n", "inblob": "", "outblob": ""} {
		os.WriteFile(filepath.Join(dir, n), []byte(s), 0o600)
	}
	guest, err := TSMEntryQuotes(dir)
	if err != nil {
		t.Fatal(err)
	}
	rd := [64]byte{1, 2, 3}
	if _, err := guest(rd); err == nil || !strings.Contains(err.Error(), "generation was 7 when expecting 8") {
		t.Fatalf("the write did not count, yet: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "inblob")); !bytes.Equal(b, rd[:]) {
		t.Fatalf("inblob %x", b)
	}
	if err := (tsmEntry(filepath.Join(dir, "x"))).WriteFile("inblob", rd[:]); !os.IsNotExist(err) {
		t.Fatalf("made a file that was not there: %v", err)
	}
}

func TestOpenTDXRefuses(t *testing.T) {
	v5 := func(rd [64]byte) ([]byte, error) { return tdQuote(5, rd[:]), nil }
	if _, err := OpenTDX(v5, tdxOptions(t)); err != nil {
		t.Errorf("version 5: %v", err)
	}
	for want, guest := range map[string]TDXGuest{
		"other report data": func([64]byte) ([]byte, error) { return tdQuote(4, []byte("old")), nil },
		"quote version 3": func(rd [64]byte) ([]byte, error) {
			q := tdQuote(4, rd[:])
			q[0] = 3
			return q, nil
		},
		"TEE type 0x0": func(rd [64]byte) ([]byte, error) { // an SGX quote
			q := tdQuote(4, rd[:])
			q[4] = 0
			return q, nil
		},
		"short":       func(rd [64]byte) ([]byte, error) { return tdQuote(4, rd[:])[:600], nil },
		"not exist":   func([64]byte) ([]byte, error) { return nil, os.ErrNotExist },
		"TD quote: s": func([64]byte) ([]byte, error) { return nil, nil },
	} {
		if _, err := OpenTDX(guest, tdxOptions(t)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want %q, got %v", want, err)
		}
	}
}
