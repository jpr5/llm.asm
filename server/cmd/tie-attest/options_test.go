package main

// Every option given is applied, or the command fails: through scripts/tie and
// without it.

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// The test binary stands in for tie-attest when a test, or scripts/tie, runs it.
func TestMain(m *testing.M) {
	if os.Getenv("TIE_ATTEST_TEST_MAIN") != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

const testdata = "../../internal/attest/verify/testdata/"

func runWith(t *testing.T, name string, args ...string) (int, string) {
	t.Helper()
	c := exec.Command(name, args...)
	c.Env = append(os.Environ(), "TIE_ATTEST_BIN="+os.Args[0], "TIE_ATTEST_TEST_MAIN=1", "TIE_TOKEN=")
	out, _ := c.CombinedOutput()
	return c.ProcessState.ExitCode(), string(out)
}

func nonceOf(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(testdata + name + "-nonce.hex")
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

func TestOptionsNeverDropped(t *testing.T) {
	aws := []string{"offline", "--evidence", testdata + "aws-snp-evidence.json", "--nonce", nonceOf(t, "aws-snp"), "--at", "2026-12-09"}
	tdx := []string{"offline", "--evidence", testdata + "gcp-tdx-evidence.json", "--nonce", nonceOf(t, "gcp-tdx"), "--at", "2026-12-23"}
	azure := []string{"offline", "--evidence", testdata + "azure-snp-tls-evidence.json", "--nonce", nonceOf(t, "azure-snp-tls"), "--at", "2026-12-09"}
	receipt := []string{"receipt", "--receipt", testdata + "aws-snp-receipt-answer.json", "--evidence", testdata + "aws-snp-receipt-evidence.json", "--at", "2026-12-23"}
	wrong := strings.Repeat("5a", 32)
	for _, c := range []struct {
		what string
		base []string
		more []string
		code int
		want string
	}{
		{"as it is", aws, nil, 0, "\nverified\n"},
		{"as it is", azure, nil, 0, "\nverified\n"},
		{"as it is", tdx, nil, 0, "\nverified\n"},
		{"a receipt as it is", receipt, nil, 0, "\nverified\n"},
		{"no TLS key", aws, nil, 0, "warn TLS key NOT compared"},
		// a shell variable nobody set
		{"empty", aws, []string{"--engine-sha256", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--server-sha256="}, 2, "it is empty"},
		{"empty", aws, []string{"--tls-key", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--manifest", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--config", " "}, 2, "it is empty"},
		{"empty", aws, []string{"--attest-platform", ""}, 2, "it is empty"},
		{"empty", aws, []string{"--snp-measurement", ""}, 2, "it is empty"},
		{"empty", tdx, []string{"--collateral", ""}, 2, "it is empty"},
		{"empty", receipt, []string{"--request", ""}, 2, "it is empty"},
		{"empty", azure, []string{"--pcr", "4="}, 2, "want N=HEX"},
		// what follows a word that is no option
		{"left over", aws, []string{"true", "--engine-sha256", wrong}, 2, `"true" is no option`},
		{"left over", receipt, []string{"x", "--engine-sha256", wrong}, 2, `"x" is no option`},
		{"left over", []string{"gpu", "--report", testdata + "google-g4-gpu.json"}, []string{"x", "--nonce", wrong}, 2, `"x" is no option`},
		// two values for one thing
		{"twice", aws, []string{"--engine-sha256", wrong, "--engine-sha256", wrong}, 2, "it is given twice"},
		{"twice", azure, []string{"--pcr", "4=" + wrong, "--pcr", "4=" + wrong}, 2, "--pcr: 4 is given twice"},
		{"twice", tdx, []string{"--rtmr", "2=" + wrong, "--rtmr", "2=" + wrong}, 2, "--rtmr: 2 is given twice"},
		{"two collaterals", tdx, []string{"--fetch-certs", "--collateral", testdata + "gcp-tdx-collateral.json"}, 2, "one of them"},
		{"no nonce", []string{"offline", "--evidence", testdata + "aws-snp-evidence.json"}, nil, 2, "16 to 64 bytes"},
	} {
		if code, out := runWith(t, os.Args[0], append(append([]string(nil), c.base...), c.more...)...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s %q: exit %d, want %d and %q:\n%s", c.what, c.more, code, c.code, c.want, out)
		}
	}
}
