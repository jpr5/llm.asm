package verify

// Evidence from an SEV-SNP guest without a vTPM in its trust boundary
// (platform "sev-snp": AWS, Google Cloud). The SNP report is the whole
// proof: AMD's signature chain over a report whose REPORT_DATA is
// SHA-256(nonce) followed by the measurements replayed from zero.

import (
	"bytes"
	"crypto/x509"
	"encoding/hex"
	"time"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	snpverify "github.com/google/go-sev-guest/verify"
	"llm-asm/server/internal/attest"
)

func verifySNP(r *Result, ev *attest.Evidence, exp Expect) {
	p := ev.Platform
	// 1. The measurements, replayed from zero: there is no register that
	// could carry anything from before this start.
	base, err := hex.DecodeString(ev.PCRBase)
	zeroBase := r.add(err == nil && bytes.Equal(base, make([]byte, 32)), "measurements start from zero")
	r.events(attest.CheckEventNames(ev.Events), ev.Events)
	if zeroBase {
		checkStart(r, ev, exp, 32)
	}
	value, err := attest.Replay(make([]byte, 32), ev.Events)
	if !r.add(err == nil, "events replay") {
		return
	}
	r.PCRValue = value
	for _, e := range ev.Events {
		if e.Name == "model" {
			r.ModelSHA256 = e.SHA256
		}
	}
	if len(exp.PCRs) > 0 {
		r.add(false, "PCR values pinned, but sev-snp evidence has no TPM quote")
	}
	if len(exp.ImageDigests) > 0 || exp.ConfigSHA256 != "" {
		r.add(false, "boot image or LLM.CFG pinned, but the evidence is not from the bare-metal image")
	}

	// 2. The report: AMD's signature, the guest policy, and REPORT_DATA.
	rep, err := abi.ReportToProto(p.Report)
	if !r.add(err == nil, "platform sev-snp: SEV-SNP report parses") {
		return
	}
	info, err := abi.ParseSignerInfo(rep.GetSignerInfo())
	if !r.add(err == nil && (info.SigningKey == abi.VcekReportSigner || info.SigningKey == abi.VlekReportSigner),
		"report signed by a VCEK or VLEK (%v)", info.SigningKey) {
		return
	}
	chain := &spb.CertificateChain{}
	if c := pemBlocks(p.VCEK); len(c) == 1 {
		chain.VcekCert = c[0].Raw
	}
	if c := pemBlocks(p.VLEK); len(c) == 1 {
		chain.VlekCert = c[0].Raw
	}
	key := "the chip's VCEK"
	if info.SigningKey == abi.VlekReportSigner {
		key = "the cloud's VLEK (AMD issues it to the cloud provider)"
	}
	err = snpverify.SnpAttestation(&spb.Attestation{Report: rep, CertificateChain: chain}, snpOptions(exp))
	r.add(err == nil, "SEV-SNP report signed by %s, chained to AMD's root%s", key, errSuffix(err))
	checkSNPPolicy(r, rep.GetPolicy())
	signer := chain.VcekCert
	if info.SigningKey == abi.VlekReportSigner {
		signer = chain.VlekCert
	}
	checkAMD(r, rep, signer, info.SigningKey, exp)
	r.add(rep.GetVmpl() == 0, "report from VMPL0 (the guest kernel), VMPL %d", rep.GetVmpl())
	rd := rep.GetReportData()
	r.add(len(rd) == 64 && bytes.Equal(rd[:32], attest.QualifyingData(exp.Nonce)), "report is %s: REPORT_DATA starts with SHA-256(nonce)", exp.fresh())
	r.add(len(rd) == 64 && bytes.Equal(rd[32:], value), "REPORT_DATA covers the measurements")
	checkLaunch(r, p.Type, hex.EncodeToString(rep.GetMeasurement()), exp.SNPMeasurements, false)
	line := ""
	if fms := rep.GetCpuid1EaxFms(); fms != 0 {
		line = kds.ProductLineFromFms(fms) + ", "
	}
	r.note("info", "SEV-SNP: %sreport version %d, reported TCB %016x, policy %#x",
		line, rep.GetVersion(), rep.GetReportedTcb(), rep.GetPolicy())

	// 3. What was measured against what the client expects.
	verifyExpectations(r, ev, exp)
}

// checkSNPPolicy: what the guest was started with that lets others at its
// memory. The launch measurement does not cover the policy, so a guest with the
// right firmware can have either.
func checkSNPPolicy(r *Result, policy uint64) {
	p, err := abi.ParseSnpPolicy(policy)
	r.add(err == nil && !p.Debug, "guest policy: debugging off")
	// a migration agent is a VM the host picks; it gets the guest's memory
	r.add(err == nil && !p.MigrateMA, "guest policy: no migration agent")
}

// checkAMD: what AMD says beside its signature (amd.go).
func checkAMD(r *Result, rep *spb.Report, signer []byte, key abi.ReportSigner, exp Expect) {
	now := exp.Now
	if now.IsZero() {
		now = time.Now()
	}
	cert, _ := x509.ParseCertificate(signer)
	line := amdLine(rep, cert, key)
	if checkAMDLevels(r, rep, cert, line, key) {
		checkSNPFirmware(r, rep, line, now)
	}
	checkAMDRevocation(r, line, key, exp, now)
}
