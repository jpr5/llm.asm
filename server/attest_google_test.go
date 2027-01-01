//go:build attest && !nocvm

package main

import (
	"io"
	"log/slog"
	"os"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

func TestAttestGoogleConfig(t *testing.T) {
	var usage strings.Builder
	parseConfig([]string{"-h"}, &usage)
	if !strings.Contains(usage.String(), "PRIVACY: Google's certificate names the project and the VM in clear text") {
		t.Error("the usage text does not say what the evidence gives away")
	}
	c, _, err := parseConfig([]string{"-attest", "-attest-platform", "google-vtpm"}, io.Discard)
	if err != nil || c.AttestPlatform != attest.PlatformGoogleVTPM || c.AttestEventLog != "/sys/kernel/security/tpm0/binary_bios_measurements" {
		t.Fatalf("%v %+v", err, c)
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	dir := t.TempDir()
	c.AttestEventLog = dir + "/log"
	if _, err := startAttestation(c, log, nil); err == nil || !strings.Contains(err.Error(), "the boot log") || !strings.Contains(err.Error(), "-e TIE_ATTEST_EVENT_LOG=") {
		t.Errorf("no boot log: %v", err)
	}
	os.WriteFile(c.AttestEventLog, []byte("x"), 0o644)
	if _, err := os.Stat("/dev/nvidiactl"); err != nil { // no GPU here
		if _, err := startAttestation(c, log, nil); err == nil || !strings.Contains(err.Error(), "the GPU") {
			t.Errorf("no GPU: %v", err)
		}
	}
	// the server follows no other address than Google's
	for _, a := range []string{"http://169.254.169.254/x", "file:///etc/passwd", "http://storage.googleapis.com.test/ca.crt", "http://ca.test/ca.crt"} {
		if _, err := attest.FetchGoogleCA(a); err == nil || !strings.Contains(err.Error(), "not an address of Google's CA") {
			t.Errorf("%s: %v", a, err)
		}
	}
}
