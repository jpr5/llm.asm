//go:build attest && !nocvm

package main

// The evidence that only x86-64 machines give: Azure's vTPM, SEV-SNP reports, TD quotes, and
// Google's virtual TPM with an NVIDIA GPU. The server of an ARM64 image has attest_nocvm.go.

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/client"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/verify/trust"
	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

const cvmBuilt = true

// provableCVM is provable for these. Both "": this isn't one of theirs.
func provableCVM(cfg Config, m machine) (platform, why string) {
	_, noQuotes := tdxGuest(cfg.AttestTSM)
	if noQuotes == nil {
		return attest.PlatformTDX, ""
	}
	if _, err := client.GetQuoteProvider(); err == nil {
		return "sev-snp", ""
	}
	vendor := m.dmi("sys_vendor")
	if vendor == vendorAzure && m.dmi("product_name") == "Virtual Machine" {
		if !m.has("sys/class/tpm/tpm0") {
			return "", "this machine of Azure's or Hyper-V's has no TPM; a confidential VM has"
		}
		if why := reach(cfg.AttestTPM); why != "" {
			return "", "this machine of Azure's or Hyper-V's has a TPM, which signs in a confidential VM, but " + why
		}
		ours, err := azureKey(cfg.AttestTPM)
		if err != nil {
			return "", "this machine's TPM: " + err.Error()
		}
		if !ours {
			return "", "this machine of Azure's or Hyper-V's is no confidential VM, so no CPU maker signs for it"
		}
		return "azure", ""
	}
	if m.has("sys/class/misc/tdx_guest") {
		return "", "this is an Intel TDX confidential VM, but its quotes aren't within reach (" + noQuotes.Error() + ").  " +
			"In a container it takes a report entry of the host's as a volume, and TIE_ATTEST_TSM (docs/ATTESTATION.md, Intel TDX)"
	}
	if m.has("sys/class/misc/sev-guest") {
		return "", "this is an AMD SEV-SNP confidential VM, but " + reach("/dev/sev-guest")
	}
	if vendor == vendorGoogle {
		return "", "this Google Cloud machine is no confidential VM with AMD SEV-SNP or Intel TDX.  One with an NVIDIA GPU in confidential mode " +
			"can prove something with TIE_ATTEST_PLATFORM=google-vtpm, which has to be asked for: that proof names your project"
	}
	return "", ""
}

// noTPM: the TPM was the last thing to try.  On a machine with a proof of another kind that this server can't reach, the
// missing TPM isn't what whoever set TIE_ATTEST=1 has to look for.
func noTPM(cfg Config, m machine, err error) error {
	if cfg.AttestPlatform == "auto" {
		if _, why := provableCVM(cfg, m); why != "" {
			return errors.New(why)
		}
	}
	return fmt.Errorf("open %s: %v", cfg.AttestTPM, err)
}

// openCVM finds the platform's evidence, any but NitroTPM's, and says which it is.
func openCVM(cfg Config, opt attest.Options, platform string, log *slog.Logger) (_ *attest.Device, _ string, err error) {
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
	if platform != attest.PlatformGoogleVTPM { // which opens it itself: there is no proof there without it
		if gpu := confidentialGPU(log); gpu != nil {
			opt.GPU = gpuReports(gpu)
			defer func() {
				if err != nil {
					gpu.Close()
				}
			}()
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
		get := trust.DefaultHTTPSGetter()
		if !cfg.Attest { // nobody asked for it: AMD's service, if it can't be reached, doesn't hold the start up for long
			get = &trust.RetryHTTPSGetter{Timeout: 10 * time.Second, MaxRetryDelay: 5 * time.Second, Getter: &trust.SimpleHTTPSGetter{}}
		}
		d, err = attest.OpenSNP(qp.GetRawQuote, func(a *spb.Attestation) (*spb.CertificateChain, error) { return fetchSNPCerts(a, get) }, opt)
		if err != nil {
			return nil, "", err
		}
	} else {
		t, err := linuxtpm.Open(cfg.AttestTPM)
		if err != nil {
			return nil, "", noTPM(cfg, "/", err)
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
func fetchSNPCerts(att *spb.Attestation, get trust.HTTPSGetter) (*spb.CertificateChain, error) {
	rep := att.GetReport()
	line := kds.ProductLineFromFms(rep.GetCpuid1EaxFms())
	if rep.GetCpuid1EaxFms() == 0 {
		line = kds.ProductLine(abi.SevProduct()) // a version 2 report: this CPU's
	}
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
