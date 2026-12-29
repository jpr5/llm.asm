package verify

// Evidence from the bare-metal image on an Azure confidential VM (kind
// "baremetal", x86/baremetal/platform/attest.asm). The quote, the HCL
// report and its binding to the attestation key are checked as for the
// server (Verify); here: the TCG event log the image copied before it left
// boot services, PCR 4 and PCR 15 replayed from it, PCR 15's events as the
// measurements, and the boot image (BOOTX64.EFI) as the Authenticode digest
// the firmware recorded in PCR 4. The event log's own SHA-256 replay uses
// crypto/sha256; the Authenticode digest of an image file is computed with
// github.com/foxboron/go-uefi.

import (
	"bytes"
	"crypto"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/foxboron/go-uefi/authenticode"
	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/kds"
	"github.com/google/go-sev-guest/verify/trust"
	"llm-asm/server/internal/attest"
)

// The event log (attest/eventlog.go), under the names it had here.
type LogEvent = attest.LogEvent

const (
	evNoAction = attest.EvNoAction
	evIPL      = attest.EvIPL

	algSHA256 = attest.AlgSHA256
	algSHA384 = attest.AlgSHA384

	bareMetalPCR = 15 // the image's measurements, attest.asm
)

// bootMarks are the texts the firmware measures into PCR 4 around what it boots.
var bootMarks = []string{"Calling EFI Application from Boot Option", "Returning from EFI Application from Boot Option",
	"\x00\x00\x00\x00"} // the separator

var (
	ParseEventLog = attest.ParseEventLog
	parseEventLog = attest.ParseEventLogOf
	ReplayLog     = attest.ReplayLog
)

// ImageDigest is the Authenticode SHA-256 of a PE/COFF image (what UEFI
// firmware measures into PCR 4 for a boot application), hex.
func ImageDigest(r io.ReaderAt) (string, error) {
	p, err := authenticode.Parse(r)
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(p.Hash(crypto.SHA256)), nil
}

// ImageDigestFile is ImageDigest of a file.
func ImageDigestFile(path string) (string, error) {
	d, err := ImageDigestsFile(path)
	if err != nil {
		return "", err
	}
	return d[0], nil
}

// ImageDigestsFile is ImageDigests of a file.
func ImageDigestsFile(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ImageDigests(b)
}

// ImageDigests are the digests of a boot file that a check may need: its
// Authenticode SHA-256 (PCR 4) and SHA-384 (RTMR1 on Intel TDX), hex.
func ImageDigests(program []byte) ([]string, error) {
	p, err := authenticode.Parse(bytes.NewReader(program))
	if err != nil {
		return nil, err
	}
	return []string{hex.EncodeToString(p.Hash(crypto.SHA256)), hex.EncodeToString(p.Hash(crypto.SHA384))}, nil
}

// FillVCEK: for azure-sev-snp evidence without the chip's certificate (the
// bare-metal image does not ask the Azure host for it), fetch the VCEK and
// its ASK/ARK from AMD's key distribution service and put them in the
// evidence as PEM. Nothing fetched is trusted: the verifier checks the
// VCEK against AMD's roots embedded in go-sev-guest.
func FillVCEK(ev *attest.Evidence) error {
	if ev.Platform == nil || ev.Platform.Type != attest.PlatformAzureSNP || ev.Platform.VCEK != "" {
		return nil
	}
	hcl, err := attest.ParseHCLReport(ev.Platform.HCLReport)
	if err != nil {
		return err
	}
	rep, err := abi.ReportToProto(hcl.HWReport)
	if err != nil {
		return err
	}
	lines := []string{"Milan", "Genoa", "Turin"}
	if fms := rep.GetCpuid1EaxFms(); fms != 0 {
		lines = []string{kds.ProductLineFromFms(fms)}
	}
	get := trust.DefaultHTTPSGetter()
	var first error
	for _, line := range lines {
		vcek, err := get.Get(kds.VCEKCertURL(line, rep.GetChipId(), kds.TCBVersion(rep.GetReportedTcb())))
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		ev.Platform.VCEK = string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: vcek}))
		if pc, err := trust.GetProductChain(line, abi.VcekReportSigner, get); err == nil {
			ev.Platform.Chain = string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: pc.Ask.Raw})) +
				string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: pc.Ark.Raw}))
		}
		return nil
	}
	return fmt.Errorf("VCEK from AMD's KDS: %v", first)
}

// booted are the digests in PCR 4 of everything but bootMarks. A TPM keeps
// digests only: the type of an event and its data are the word of whoever serves
// the log. So a mark is known by the digest of its text, and anything else
// counts as a program that ran, whatever the log calls it.
func booted(log []LogEvent, alg crypto.Hash) []string {
	marks := map[string]bool{}
	for _, m := range bootMarks {
		h := alg.New()
		io.WriteString(h, m)
		marks[string(h.Sum(nil))] = true
	}
	var out []string
	for _, e := range log {
		if e.PCR == 4 && e.Type != evNoAction && e.Digest != nil && !marks[string(e.Digest)] {
			out = append(out, hex.EncodeToString(e.Digest))
		}
	}
	return out
}

// verifyBareMetal: the bare-metal checks, after the quote's (Verify). quoted:
// the PCRs the quote covers.
func verifyBareMetal(r *Result, ev *attest.Evidence, quoted []int, exp Expect) {
	r.add(ev.PCR == bareMetalPCR, "the measurement PCR is %d, the image's", bareMetalPCR)
	if !r.add(slices.Contains(quoted, 4) && slices.Contains(quoted, bareMetalPCR), "quote covers PCR 4 and PCR %d", bareMetalPCR) {
		return // their values beside the quote are nobody's word
	}
	log, err := ParseEventLog(ev.EventLog)
	if !r.add(err == nil && len(log) > 0, "event log parses (%d events)%s", len(log), errSuffix(err)) {
		return
	}
	google := ev.Platform != nil && ev.Platform.Type == attest.PlatformGoogleVTPM
	logged := []uint32{4, bareMetalPCR}
	if google {
		logged = logged[:1] // that image extends PCR 15 itself, without the firmware's log: the events replay to it (Verify)
	}
	for _, p := range logged {
		want, _ := hex.DecodeString(ev.PCRs[strconv.Itoa(int(p))])
		r.add(bytes.Equal(ReplayLog(log, p), want), "event log replays to the quoted PCR %d", p)
	}

	if !google {
		// PCR 15: the image's EV_IPL events, and nothing else
		var ipl []LogEvent
		other := 0
		for _, e := range log {
			if e.PCR != uint32(ev.PCR) || e.Type == evNoAction {
				continue
			}
			if e.Type == evIPL && strings.HasPrefix(string(e.Data), "tie:") {
				ipl = append(ipl, e)
			} else {
				other++
			}
		}
		match := len(ipl) == len(ev.Events) && other == 0
		for i := 0; match && i < len(ipl); i++ {
			match = string(ipl[i].Data) == "tie:"+ev.Events[i].Name && hex.EncodeToString(ipl[i].Digest) == ev.Events[i].SHA256
		}
		names := make([]string, len(ev.Events))
		for i, e := range ev.Events {
			names[i] = "tie:" + e.Name
		}
		r.add(match, "event log's PCR %d events are the measurements, in order (%s)", ev.PCR, strings.Join(names, ", "))
	}

	// PCR 4: what the firmware booted
	checkBooted(r, ev, "PCR 4", "sha256", booted(log, crypto.SHA256), exp)

	platform := ""
	if ev.Platform != nil {
		platform = ev.Platform.Type
	}
	checkDrivers(r, platform, ev.PCRs["2"], slices.Contains(quoted, 2), exp)
	checkConfig(r, ev, exp)
}

// checkBooted holds the programs that ran (their Authenticode digests, as
// register records them) to the images the client expects: every one of them.
func checkBooted(r *Result, ev *attest.Evidence, register, alg string, apps []string, exp Expect) {
	file := "BOOTX64.EFI"
	if ev.Arch == "arm64" { // (its own word, for the name in the sentence alone)
		file = "BOOTAA64.EFI"
	}
	switch {
	case len(apps) == 0:
		r.add(false, "%s records the boot image", register)
	case len(exp.ImageDigests) == 0 && slices.ContainsFunc(apps, func(a string) bool { return a != apps[0] }):
		r.add(false, "one program booted: %s records several (%s), and none is pinned", register, strings.Join(apps, ", "))
	case len(exp.ImageDigests) == 0:
		r.note("warn", "boot image %s not pinned (--efi "+file+" or --image-digest)", strings.Join(apps, ", "))
	default:
		ok := true
		for _, a := range apps {
			ok = ok && slices.ContainsFunc(exp.ImageDigests, func(w string) bool { return strings.EqualFold(a, w) })
		}
		r.add(ok, "boot image is the expected "+file+" (Authenticode %s %s)", alg, strings.Join(apps, ", "))
	}
}

// checkConfig holds the measured LLM.CFG to the client's.
func checkConfig(r *Result, ev *attest.Evidence, exp Expect) {
	if exp.ConfigSHA256 == "" {
		r.note("warn", "LLM.CFG NOT compared with anything (--config)")
		return
	}
	for _, e := range ev.Events {
		if e.Name == "config" {
			r.add(strings.EqualFold(e.SHA256, exp.ConfigSHA256), "measured LLM.CFG is the expected one")
		}
	}
}

// CheckBareMetalConfig refuses an LLM.CFG that sets token=: the confidential
// VM image measures LLM.CFG into PCR 15 and does not start with a token in it
// (x86/baremetal/platform/efi.asm), so the measurement stays the same across
// deployments and the token is never part of measured data; the image takes
// it as TIE_TOKEN from the VM's user data. Lines are read as cfg.asm reads
// them: CR or LF ends a line, '#' starts a comment, the key is what comes
// before the first '=' (a NUL before it makes the line no key at all).
func CheckBareMetalConfig(b []byte) error {
	for _, line := range bytes.FieldsFunc(b, func(r rune) bool { return r == '\n' || r == '\r' }) {
		if line[0] == '#' {
			continue
		}
		k, _, ok := bytes.Cut(line, []byte("="))
		if ok && bytes.IndexByte(k, 0) < 0 && string(k) == "token" {
			return errors.New("LLM.CFG sets token=: the confidential VM image measures LLM.CFG and refuses a token in it; give TIE_TOKEN in the user data")
		}
	}
	return nil
}
