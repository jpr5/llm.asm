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
	"cmp"
	"crypto"
	"debug/pe"
	"encoding/binary"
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

// mostSections is what Windows loads at most; the boot files that we know have fewer than 20.
const mostSections = 96

// readBoot reads a boot file (PE/COFF).  authenticode takes the header at its word: a size in it that is larger than the file ends the
// program, and sections that lie over each other are read as often as there are of them.  So the header is held to the file first.
func readBoot(b []byte) (*authenticode.PECOFFBinary, error) {
	bad := func(why string) (*authenticode.PECOFFBinary, error) {
		return nil, errors.New("it is no boot file: " + why)
	}
	le := binary.LittleEndian
	if len(b) < 96 || string(b[:2]) != "MZ" {
		return bad("it doesn't begin like one")
	}
	at := int64(le.Uint32(b[0x3c:]))
	if at+24 > int64(len(b)) || string(b[at:at+4]) != "PE\x00\x00" {
		return bad("it has no PE header")
	}
	if n := le.Uint16(b[at+6:]); n > mostSections { // before debug/pe reads what each of them names
		return bad(fmt.Sprintf("%d sections", n))
	}
	f, err := pe.NewFile(bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	var sum, tables int64
	var signatures pe.DataDirectory // where they are in the file
	switch o := f.OptionalHeader.(type) {
	case *pe.OptionalHeader32:
		sum, tables, signatures = int64(o.SizeOfHeaders), int64(o.NumberOfRvaAndSizes), o.DataDirectory[4]
	case *pe.OptionalHeader64:
		sum, tables, signatures = int64(o.SizeOfHeaders), int64(o.NumberOfRvaAndSizes), o.DataDirectory[4]
	default:
		return bad("it has no optional header")
	}
	if tables < 5 {
		return bad("its header names no place for signatures")
	}
	if first := at + 24 + int64(f.SizeOfOptionalHeader) + 40*int64(len(f.Sections)); sum < first || sum > int64(len(b)) {
		return bad("the size of its header")
	}
	end := sum
	for _, s := range slices.SortedFunc(slices.Values(f.Sections), func(a, b *pe.Section) int { return cmp.Compare(a.Offset, b.Offset) }) {
		if s.Size == 0 {
			continue
		}
		if int64(s.Offset) < end || int64(s.Offset)+int64(s.Size) > int64(len(b)) {
			return bad(fmt.Sprintf("section %q lies over something else, or past the end", s.Name))
		}
		end = int64(s.Offset) + int64(s.Size)
		sum += int64(s.Size)
	}
	if n := int64(signatures.Size); n > 0 && (n > int64(len(b))-end || int64(signatures.VirtualAddress)+n > int64(len(b))) {
		return bad("the size of its signatures")
	}
	return authenticode.Parse(bytes.NewReader(b))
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
	p, err := readBoot(program)
	if err != nil {
		return nil, err
	}
	d := []string{hex.EncodeToString(p.Hash(crypto.SHA256)), hex.EncodeToString(p.Hash(crypto.SHA384))}
	if len(d[0]) != 64 || len(d[1]) != 96 {
		return nil, errors.New("the boot file has no digest")
	}
	return d, nil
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

// CheckBareMetalConfig refuses an LLM.CFG that sets api_key=: the confidential
// VM image measures LLM.CFG into PCR 15 and does not start with a token in it
// (x86/baremetal/platform/efi.asm), so the measurement stays the same across
// deployments and the token is never part of measured data; the image takes
// it as TIE_API_KEY from the VM's user data.
func CheckBareMetalConfig(b []byte) error {
	if _, ok := Settings(b)["api_key"]; ok {
		return errors.New("LLM.CFG sets api_key=: the confidential VM image measures LLM.CFG and refuses a token in it; give TIE_API_KEY in the user data")
	}
	return nil
}

// Settings are what an LLM.CFG sets, as the images read it (cfg.asm, cfg.s; TestSettingsAsm holds them to it): CR or LF ends a line, one with
// '#' in front is a comment, the key is what comes before the first '=' and the value the rest of the line, blanks and all, up to a zero
// byte. A zero byte before the '=' makes the line none at all. The last line of a key counts.
func Settings(b []byte) map[string]string {
	m := map[string]string{}
	for _, line := range bytes.FieldsFunc(b, func(r rune) bool { return r == '\n' || r == '\r' }) {
		line, _, _ = bytes.Cut(line, []byte{0})
		if k, v, ok := bytes.Cut(line, []byte("=")); ok && line[0] != '#' {
			m[string(k)] = string(v)
		}
	}
	return m
}
