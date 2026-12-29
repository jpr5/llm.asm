//go:build attest

package main

// Attestation (TIE_ATTEST=1, off by default; in the binary only when built
// with -tags attest: tie build --attest, attest_off.go otherwise).
// Once, at start, the server hashes the engine, itself, the build manifest
// and the model, with TLS the key of its certificate, and a key made at that
// moment that signs its replay receipts (receipt.go). On an Azure
// confidential VM it extends a vTPM PCR with each and serves GET
// /v1/attestation?nonce=HEX as a TPM quote over the nonce plus the platform
// report that ties the vTPM's attestation key to AMD's or Intel's signature chain. On
// an SEV-SNP guest that reaches the AMD secure processor itself (AWS,
// Google Cloud: /dev/sev-guest) each answer is an SNP report whose
// REPORT_DATA holds the nonce and the measurements; on an Intel TDX guest
// (Google Cloud, attest_tdx.go) a TD quote with the same (attest_cvm.go; not in the
// server of an ARM64 image, -tags nocvm). On an AWS Graviton
// instance AWS's NitroTPM signs instead (attest_nitrotpm.go), and on a Google
// Cloud VM with an NVIDIA GPU Google and NVIDIA do (attest_google.go), when
// asked for by name. docs/ATTESTATION.md;
// server/internal/attest does the work.

import (
	"crypto/x509"
	"encoding/hex"
	"log/slog"
	"net/http"
	"os"
	"runtime"

	"llm-asm/server/internal/attest"
)

// attestBuilt: this binary can attest (built with -tags attest).
const attestBuilt = true

type attDevice = attest.Device

// attestFiles: what is measured, in event order. tlsCert: the serving
// certificate when the server serves HTTPS (its key is the tls event).
func attestFiles(cfg Config, tlsCert *x509.Certificate) []attest.File {
	exe, err := os.Executable()
	if err != nil {
		exe = os.Args[0]
	}
	files := []attest.File{
		{Name: "engine", Path: cfg.EnginePath},
		{Name: "server", Path: exe},
		{Name: "manifest", Path: cfg.BuildManifest, Optional: true},
		{Name: "model", Path: cfg.ModelPath},
	}
	if cfg.PLEPath != "" {
		files = append(files, attest.File{Name: "ple", Path: cfg.PLEPath})
	}
	if cfg.DraftModel != "" {
		files = append(files, attest.File{Name: "draft", Path: cfg.DraftModel})
	}
	if cfg.KevHead != "" {
		files = append(files, attest.File{Name: "kev", Path: cfg.KevHead})
	}
	if tlsCert != nil {
		key := attest.TLSKeyDigest(tlsCert)
		files = append(files, attest.File{Name: "tls", Path: cfg.TLSCert, Digest: key})
		if len(cfg.AttestMachine) > 0 {
			files = append(files, attest.File{Name: attest.MachineEvent, Digest: attest.MachineBinding(cfg.AttestMachine, key)})
		}
	}
	return files
}

// startAttestation measures and opens the TPM, the SEV-SNP guest device or TDX quotes;
// any failure stops the server (a server asked to attest does not run
// unattested).
func startAttestation(cfg Config, log *slog.Logger, tlsCert *x509.Certificate) (*attDevice, error) {
	if cfg.AttestMachineFile != "" {
		var err error
		if cfg.AttestMachine, err = attest.ReadMachineSecret(cfg.AttestMachineFile); err != nil {
			return nil, err
		}
	}
	opt := attest.Options{
		PCR: cfg.AttestPCR, Files: attestFiles(cfg, tlsCert),
		Arch: runtime.GOARCH, Mode: cfg.PromptMode,
	}
	platform := cfg.AttestPlatform
	if platform == "auto" && runtime.GOARCH == "arm64" {
		// the only one there is on ARM. On x86-64 it must be asked for: an
		// instance started without SEV-SNP by mistake must not pass for less
		platform = attest.PlatformNitroTPM
	}
	var d *attest.Device
	var err error
	if platform == attest.PlatformNitroTPM {
		d, err = openNitroTPM(cfg.AttestTPM, opt)
	} else {
		d, platform, err = openCVM(cfg, opt, platform, log)
	}
	if err != nil {
		return nil, err
	}
	for _, e := range d.Events() {
		log.Info("measured", "platform", platform, "name", e.Name, "path", e.Path, "sha256", e.SHA256, "absent", e.Absent)
	}
	log.Info("attestation on", "platform", platform, "value", hex.EncodeToString(d.PCRValue()), "tls_key_bound", tlsCert != nil)
	return d, nil
}

func (s *Server) handleAttestation(w http.ResponseWriter, r *http.Request) {
	if s.att == nil {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "attestation is off (TIE_ATTEST=1)")
		return
	}
	nonce, bad := evidenceNonce(r)
	if bad != nil {
		s.fail(w, r, bad)
		return
	}
	done := s.evidence.take(r.Context())
	if done == nil {
		s.fail(w, r, &apiError{http.StatusServiceUnavailable, "server_error", "evidence_busy", "", "too many requests for evidence; retry later"})
		return
	}
	use := connOf(r)
	use.working()
	ev, err := func() (*attest.Evidence, error) {
		defer use.answering()
		defer done() // (also when it panics, which logRequests answers: the turn would be gone for good)
		return s.att.Evidence(nonce, s.build)
	}()
	if err != nil {
		s.log.Error("attestation", "err", err)
		writeError(w, http.StatusInternalServerError, "server_error", "attestation_failed", "", "the TPM did not produce evidence")
		return
	}
	writeJSON(w, http.StatusOK, ev)
}
