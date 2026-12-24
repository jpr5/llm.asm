package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// Which collateral a check uses: the file given, else the one saved beside the
// evidence; none is a nil the verifier warns about; one asked for and not to be
// had is an error.
func TestTDXFlags(t *testing.T) {
	ev := &attest.Evidence{Platform: &attest.Platform{Type: "tdx"}}
	dir := t.TempDir()
	day := time.Date(2026, 12, 22, 0, 0, 0, 0, time.UTC)
	expect := func(f tdxFlags, ev *attest.Evidence, dir string, fetch bool) (verify.Expect, error) {
		var e verify.Expect
		err := f.expect(&e, ev, dir, fetch)
		return e, err
	}
	if e, err := expect(tdxFlags{}, ev, dir, false); err != nil || e.TDXCollateral != nil {
		t.Fatalf("nothing saved: %v, %v", e.TDXCollateral, err)
	}
	if err := saveCollateral(dir, &verify.TDXCollateral{Fetched: day}); err != nil {
		t.Fatal(err)
	}
	if e, err := expect(tdxFlags{}, ev, dir, false); err != nil || e.TDXCollateral == nil || !e.TDXCollateral.Fetched.Equal(day) {
		t.Fatalf("beside the evidence: %v, %v", e.TDXCollateral, err)
	}
	other := filepath.Join(t.TempDir(), "c.json")
	b, _ := json.Marshal(verify.TDXCollateral{Fetched: day.AddDate(0, 0, 1)})
	os.WriteFile(other, b, 0o644)
	if e, err := expect(tdxFlags{collateral: other}, ev, dir, false); err != nil || e.TDXCollateral.Fetched.Equal(day) {
		t.Fatalf("the file given: %v, %v", e.TDXCollateral, err)
	}
	azure := &attest.Evidence{Platform: &attest.Platform{Type: "azure-tdx"}}
	if e, err := expect(tdxFlags{}, azure, dir, false); err != nil || e.TDXCollateral == nil {
		t.Fatalf("azure-tdx: %v, %v", e.TDXCollateral, err)
	}
	// evidence saved again there without collateral: the old file is not its
	if err := saveCollateral(dir, nil); err != nil {
		t.Fatal(err)
	}
	if e, err := expect(tdxFlags{}, ev, dir, false); err != nil || e.TDXCollateral != nil {
		t.Fatalf("a stale file was kept: %v, %v", e.TDXCollateral, err)
	}
	if e, err := expect(tdxFlags{rtmrs: list{"1=aa", "2=bb"}, mrtds: list{"cc"}}, ev, dir, false); err != nil ||
		e.RTMRs[1] != "aa" || e.RTMRs[2] != "bb" || len(e.TDXMeasurements) != 1 {
		t.Fatalf("pins: %+v, %v", e, err)
	}
	for want, c := range map[string]struct {
		f     tdxFlags
		ev    *attest.Evidence
		fetch bool
	}{
		"want N=HEX":            {tdxFlags{rtmrs: list{"x"}}, ev, false},
		"no such file":          {tdxFlags{collateral: filepath.Join(dir, "none")}, ev, false},
		"not from an Intel TDX": {tdxFlags{collateral: other}, &attest.Evidence{Platform: &attest.Platform{Type: "sev-snp"}}, false},
		"Intel's collateral":    {tdxFlags{}, ev, true}, // no quote to fetch it for: nothing is asked of the network
	} {
		if _, err := expect(c.f, c.ev, dir, c.fetch); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want %q, got %v", want, err)
		}
	}
}
