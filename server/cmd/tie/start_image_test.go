//go:build tpmsim

package main

// tie start, tie verify NAME and tie stop to their end against a real no-OS image with HTTPS: in QEMU, with a
// stand-in for AWS's NitroTPM (make test-baremetal-tls-nitro-x86). The aws command is start_test.go's. What
// tie asks for, what the image gives without its token and what only with it, has to fit together.

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/nvrim"
	"llm-asm/server/internal/start"
)

func TestStartImage(t *testing.T) {
	if os.Getenv("TIE_NITRO_IMAGE") == "" || os.Getenv("TIE_IMAGE_TLS") == "" {
		t.Skip("make test-baremetal-tls-nitro-x86 runs it")
	}
	const id, public = "i-0123456789abcdef0", "192.0.2.9" // nitrotest's instance, and an address for it
	dir := t.TempDir()
	at := fmt.Sprintf("127.%d.%d.%d:8443", 10+os.Getpid()%200, os.Getpid()/200%250, 1+os.Getpid()/50000%250) // every one of these is this machine's
	var said bytes.Buffer
	machine := exec.Command("go", "test", "-count=1", "-v", "-tags", "tpmsim", "-timeout", "20m", "-run", "^TestNitroMachine$", "llm-asm/server/internal/attest/verify")
	machine.Env = append(os.Environ(), "TIE_NITRO_MACHINE="+dir, "TIE_FORWARD="+at, "TIE_PUBLIC="+public)
	machine.Stdout, machine.Stderr = &said, &said
	if err := machine.Start(); err != nil {
		t.Fatal(err)
	}
	put := func(name string) {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Error(err)
		}
	}
	defer func() {
		put("stop")
		if err := machine.Wait(); err != nil || t.Failed() {
			t.Errorf("the machine: %v\n%s", err, said.String())
		}
	}()
	expect := filepath.Join(dir, "expect.json")
	for end := time.Now().Add(5 * time.Minute); !exists(expect); time.Sleep(100 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatal("no machine")
		}
	}
	t.Setenv("TIE_TEST_NITRO_ROOT", filepath.Join(dir, "root.pem"))
	t.Setenv("TIE_API_KEY", "of another server")

	w := newWorld(t, up)
	w.write("tpm", "v2.0")
	w.write("machine", id+" "+public)
	w.write("serve", filepath.Join(dir, "user-data"))
	serverURL, pollEvery, upWithin, lookAfter = func(*start.Server) string { return "https://" + at }, 200*time.Millisecond, 4*time.Minute, time.Hour
	ok, out, errs := w.run(cmdStart, "", "aws", "--gpu", "g6.xlarge", "--region", "us-west-2", "--image", "ami-07070707", "--expect", expect,
		"--allow", "203.0.113.5", "--yes", "--account", "111122223333", "--name", "tie-i")
	if !ok {
		t.Fatalf("start:\n%s%s", out, errs)
	}
	wants(t, "start", errs, "port 8443 (https)")
	wants(t, "start", out, "The server: ", "The answer: ", "AWS vouches that this machine started this image", "The connection ends in the image, with a key that is in its evidence", "\nOthers  base URL ")
	s, err := load("tie-i")
	if err != nil {
		t.Fatal(err)
	}
	for _, no := range []string{"NOT ENCRYPTED", "NOT all", "FAIL", "BEFORE this check", s.Token} {
		if strings.Contains(out+errs+w.log(), no) {
			t.Errorf("%q in\n%s%s", no, out, errs)
		}
	}
	crt := filepath.Join(w.home, "tie-i", certificate)
	first, _ := os.ReadFile(crt)
	again := func(args []string) (bool, error) { return verifyNamed("tie-i", args) }
	if ok, out, errs := w.run(again, ""); !ok || !strings.Contains(out, "The answer: ") {
		t.Fatalf("verify NAME:\n%s%s", out, errs)
	}
	// after a restart the image has another key
	put("again-1")
	for !exists(filepath.Join(dir, "console")) {
		time.Sleep(100 * time.Millisecond)
	}
	if ok, out, errs := w.run(again, ""); !ok || !strings.Contains(out, "The answer: ") {
		t.Fatalf("verify NAME after a restart:\n%s%s", out, errs)
	}
	if b, _ := os.ReadFile(crt); len(first) == 0 || bytes.Equal(b, first) {
		t.Error("server.crt is the one from before the restart")
	}
	// another machine's evidence, however good, is not this one's
	w.write("machine", "i-0fedcba9876543210 "+public)
	s.Machine, s.Instance = "i-0fedcba9876543210", "i-0fedcba9876543210"
	saveServer(s)
	if ok, out, _ := w.run(again, ""); ok || !strings.Contains(out, "FAIL") || strings.Contains(out, "The answer: ") {
		t.Errorf("another machine: %v\n%s", ok, out)
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-i"); !ok || w.things() != "" {
		t.Errorf("stop: %v, there is %q\n%s", ok, w.things(), errs)
	}
}

// The same on Google Cloud, with a GPU in confidential mode: the image with the simulated card, a stand-in for Google's
// virtual TPM, and Google's metadata service (make test-gpu-gb20x-cc). NVIDIA knows nothing of that card, so
// here its report is held against no reference values; the tests of internal/nvrim do that with the report of a real one.
func TestStartGPUCCImage(t *testing.T) {
	if os.Getenv("TIE_GPUCC_START") == "" {
		t.Skip("make test-gpu-gb20x-cc runs it")
	}
	const vm, public = "123/us-central1-f/456", "192.0.2.8" // start_test.go's project and machine
	dir := t.TempDir()
	var said bytes.Buffer
	machine := exec.Command("go", "test", "-count=1", "-v", "-tags", "ccimage tpmsim", "-timeout", "40m", "-run", "^TestGPUCCMachine$", "llm-asm/server/internal/attest/verify")
	machine.Env = append(os.Environ(), "CGO_ENABLED=1", "TIE_GPUCC_MACHINE="+dir, "TIE_GPUCC_VM="+vm, "TIE_PUBLIC="+public)
	machine.Stdout, machine.Stderr = &said, &said
	if err := machine.Start(); err != nil {
		t.Fatal(err)
	}
	ended := make(chan error, 1)
	go func() { ended <- machine.Wait() }()
	put := func(name string) { os.WriteFile(filepath.Join(dir, name), nil, 0o644) }
	defer func() {
		put("stop")
		if err := <-ended; err != nil || t.Failed() {
			t.Errorf("the machine: %v\n%s", err, said.String())
		}
	}()
	expect := filepath.Join(dir, "expect.json")
	for !exists(expect) {
		select {
		case err := <-ended:
			ended <- err
			t.Fatal("no machine")
		case <-time.After(100 * time.Millisecond):
		}
	}
	t.Setenv("TIE_TEST_GOOGLE_ROOT", filepath.Join(dir, "google.pem"))
	t.Setenv("TIE_TEST_GOOGLE_WORD", "1")
	t.Setenv("TIE_TEST_NVIDIA_ROOT", filepath.Join(dir, "nvidia.pem"))
	oldNVIDIA, oldGoogle := fetchNVIDIA, fetchGoogleCA
	defer func() { fetchNVIDIA, fetchGoogleCA = oldNVIDIA, oldGoogle }()
	asked := 0
	fetchNVIDIA = func(context.Context, verify.GPUFacts) (*nvrim.Collateral, error) { asked++; return nil, nil }
	fetchGoogleCA = func(url string) ([]byte, error) {
		return os.ReadFile(filepath.Join(dir, map[bool]string{true: "google-mid.pem", false: "google.pem"}[strings.Contains(url, "intermediate")]))
	}

	w := newWorld(t, up)
	w.write("serve", filepath.Join(dir, "user-data"))
	serverURL, pollEvery, upWithin, lookAfter = func(*start.Server) string {
		b, _ := os.ReadFile(filepath.Join(dir, "url"))
		return string(b)
	}, 200*time.Millisecond, 20*time.Minute, time.Hour
	ok, out, errs := w.run(cmdStart, "", "google", "--gpu", "g4-standard-48", "--image", "proj/img", "--expect", expect, "--off-after", "2h",
		"--allow", "203.0.113.5", "--yes", "--account", "test-project", "--name", "tie-i")
	if !ok {
		t.Fatalf("start:\n%s%s", out, errs)
	}
	wants(t, "start", errs, "port 8443 (https)", "about $5.03 an hour", "Google Cloud deletes it 2 hours after its start")
	wants(t, "start", out, "The server: ", "The answer: ", "Google vouches that this machine started this image", "NVIDIA vouches for its GPU", "The connection ends in the image, with a key that is in its evidence", "\nOthers  base URL ")
	s, err := load("tie-i")
	if err != nil {
		t.Fatal(err)
	}
	if s.Machine != vm || asked == 0 {
		t.Errorf("the machine is %q; NVIDIA was asked %d times", s.Machine, asked)
	}
	for _, no := range []string{"NOT ENCRYPTED", "NOT all", "FAIL", s.Token} {
		if strings.Contains(out+errs+w.log(), no) {
			t.Errorf("%q in\n%s%s", no, out, errs)
		}
	}
	crt := filepath.Join(w.home, "tie-i", certificate)
	first, _ := os.ReadFile(crt)
	again := func(args []string) (bool, error) { return verifyNamed("tie-i", args) }
	put("again-1") // another start: another key, another session with the GPU
	for !exists(filepath.Join(dir, "console")) || !exists(filepath.Join(dir, "url")) {
		time.Sleep(100 * time.Millisecond)
	}
	if ok, out, errs := w.run(again, ""); !ok || !strings.Contains(out, "The answer: ") {
		t.Fatalf("verify NAME after a restart:\n%s%s", out, errs)
	}
	if b, _ := os.ReadFile(crt); len(first) == 0 || bytes.Equal(b, first) {
		t.Error("server.crt is the one from before the restart")
	}
	// another VM's evidence, however good, is not this one's: no token for it, and no question
	s.Machine = "123/us-central1-f/457"
	saveServer(s)
	if ok, out, _ := w.run(again, ""); ok || !strings.Contains(out, "FAIL") || strings.Contains(out, "The answer: ") {
		t.Errorf("another machine: %v\n%s", ok, out)
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-i"); !ok || w.things() != "" {
		t.Errorf("stop: %v, there is %q\n%s", ok, w.things(), errs)
	}
}
