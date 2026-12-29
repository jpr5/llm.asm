//go:build attest && !nocvm

package main

// The evidence that only x86-64 machines give: Azure's vTPM, SEV-SNP reports, TD quotes, and
// Google's virtual TPM with an NVIDIA GPU. The server of an ARM64 image has attest_nocvm.go.

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/client"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/verify/trust"
	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

// openCVM finds the platform's evidence, any but NitroTPM's, and says which it is.
func openCVM(cfg Config, opt attest.Options, platform string, log *slog.Logger) (*attest.Device, string, error) {
	opt.PlatformCerts = func() (string, string, error) { return attest.FetchAzureCerts(context.Background()) }
	opt.TDQuote = func(r []byte) ([]byte, error) { return attest.FetchAzureTDQuote(context.Background(), r) }
	var td attest.TDXGuest
	if platform == "auto" || platform == attest.PlatformTDX {
		g, err := tdxGuest(cfg.AttestTSM)
		switch {
		case err == nil:
			td, platform = g, attest.PlatformTDX
		case platform == attest.PlatformTDX:
			return nil, "", fmt.Errorf("no Intel TDX guest quotes (configfs-tsm, the tdx_guest driver): %v", err)
		}
	}
	var qp client.QuoteProvider
	if platform == "auto" || platform == "sev-snp" {
		p, err := client.GetQuoteProvider()
		switch {
		case err == nil:
			qp, platform = p, "sev-snp"
		case platform == "sev-snp":
			return nil, "", fmt.Errorf("no SEV-SNP guest device (/dev/sev-guest or configfs-tsm): %v", err)
		default:
			platform = "azure"
		}
	}
	var d *attest.Device
	if platform == attest.PlatformTDX {
		var err error
		if d, err = attest.OpenTDX(td, opt); err != nil {
			return nil, "", err
		}
	} else if platform == attest.PlatformGoogleVTPM {
		var err error
		if d, err = openGoogleVTPM(cfg, opt, log); err != nil {
			return nil, "", err
		}
	} else if platform == "sev-snp" {
		var err error
		d, err = attest.OpenSNP(qp.GetRawQuote, fetchSNPCerts, opt)
		if err != nil {
			return nil, "", err
		}
	} else {
		t, err := linuxtpm.Open(cfg.AttestTPM)
		if err != nil {
			return nil, "", fmt.Errorf("open %s: %v", cfg.AttestTPM, err)
		}
		if d, err = attest.Open(t, opt); err != nil {
			return nil, "", err
		}
		platform = d.AzurePlatform()
	}
	return d, platform, nil
}

// fetchSNPCerts: the VCEK and its ASK/ARK from AMD's KDS, for a host whose
// certificate table has none (Google Cloud). A VLEK cannot be fetched.
// The verifier checks them against AMD's roots; nothing here is trusted.
func fetchSNPCerts(att *spb.Attestation) (*spb.CertificateChain, error) {
	rep := att.GetReport()
	line := kds.ProductLineFromFms(rep.GetCpuid1EaxFms())
	if rep.GetCpuid1EaxFms() == 0 {
		line = kds.ProductLine(abi.SevProduct()) // a version 2 report: this CPU's
	}
	get := trust.DefaultHTTPSGetter()
	vcek, err := get.Get(kds.VCEKCertURL(line, rep.GetChipId(), kds.TCBVersion(rep.GetReportedTcb())))
	if err != nil {
		return nil, fmt.Errorf("VCEK from AMD's KDS: %v", err)
	}
	c := &spb.CertificateChain{VcekCert: vcek}
	if pc, err := trust.GetProductChain(line, abi.VcekReportSigner, get); err == nil {
		c.AskCert, c.ArkCert = pc.Ask.Raw, pc.Ark.Raw
	}
	return c, nil
}
