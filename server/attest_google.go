//go:build attest

package main

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/nvgpu"
)

// openGoogleVTPM: a Google Cloud VM with an NVIDIA GPU in confidential mode,
// where Google signs for the VM and NVIDIA for the GPU (attest/google.go).
func openGoogleVTPM(cfg Config, opt attest.Options, log *slog.Logger) (*attest.Device, error) {
	var err error
	if opt.EventLog, err = os.ReadFile(cfg.AttestEventLog); err != nil {
		return nil, fmt.Errorf("the boot log: %v (only root and its group may read it; in a container: "+
			"-v /sys/kernel/security/tpm0:/sys/kernel/security/tpm0:ro --group-add 0)", err)
	}
	gpu, err := nvgpu.Open()
	if err != nil {
		return nil, fmt.Errorf("the GPU: %v", err)
	}
	opt.GPU = func(nonce []byte) (*attest.GPUReport, error) {
		report, chain, err := gpu.Report(nonce)
		return &attest.GPUReport{Report: report, Chain: chain}, err
	}
	opt.CACert = fetchGoogleCA
	t, err := linuxtpm.Open(cfg.AttestTPM)
	if err != nil {
		gpu.Close()
		return nil, fmt.Errorf("open %s: %v (is the VM's virtual TPM on: --shielded-vtpm?)", cfg.AttestTPM, err)
	}
	d, err := attest.OpenGoogleVTPM(t, opt)
	if err != nil {
		gpu.Close()
		return nil, err
	}
	log.Warn("google-vtpm: Google says that this VM booted this, and NVIDIA says that this GPU is genuine; it does not protect against Google")
	if vm := d.GoogleVM(); vm != nil {
		log.Warn("google-vtpm: Google's certificate names this project and VM in clear text, and everyone who gets the evidence can read them",
			"project", vm.ProjectID, "project_number", vm.ProjectNumber, "vm", vm.Instance, "vm_id", vm.InstanceID, "zone", vm.Zone)
	}
	return d, nil
}

// fetchGoogleCA gets one of Google's CA certificates from the address that a
// certificate names. They are served over plain HTTP; the verifier checks them
// against its own copy of the root, so nothing here is trusted.
func fetchGoogleCA(address string) ([]byte, error) {
	u, err := url.Parse(address)
	if err != nil {
		return nil, err
	}
	if h := u.Hostname(); u.Scheme != "http" && u.Scheme != "https" || !strings.HasSuffix(h, ".storage.googleapis.com") && h != "pki.goog" {
		return nil, fmt.Errorf("%s: not an address of Google's CA", address)
	}
	c := http.Client{Timeout: 10 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	r, err := c.Get(u.String())
	if err != nil {
		return nil, err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", address, r.Status)
	}
	return io.ReadAll(io.LimitReader(r.Body, 64<<10))
}
