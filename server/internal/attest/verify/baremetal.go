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
	"crypto/sha256"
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

// TCG event types used here (TCG PC Client Platform Firmware Profile).
const (
	evNoAction = 0x00000003
	evIPL      = 0x0000000D

	algSHA256 = 0x000B

	bareMetalPCR = 15 // the image's measurements, attest.asm
)

// bootMarks are the texts the firmware measures into PCR 4 around what it boots.
var bootMarks = []string{"Calling EFI Application from Boot Option", "Returning from EFI Application from Boot Option",
	"\x00\x00\x00\x00"} // the separator

// LogEvent is one TCG_PCR_EVENT2 of a crypto-agile event log, with its
// SHA-256 digest (nil if the event has none).
type LogEvent struct {
	PCR    uint32
	Type   uint32
	SHA256 []byte
	Data   []byte
}

// ParseEventLog parses a crypto-agile (TCG 2.0) event log: the spec id
// event in the SHA-1 layout, then TCG_PCR_EVENT2s. Every length is checked
// against the buffer.
func ParseEventLog(b []byte) ([]LogEvent, error) {
	r := &logReader{b: b}
	r.u32()                    // PCR
	if r.u32() != evNoAction { // the spec id event
		return nil, errors.New("event log: first event is not the spec id event")
	}
	r.take(20)
	spec := r.take(int(r.u32()))
	if r.err != nil {
		return nil, r.err
	}
	sizes, err := specSizes(spec)
	if err != nil {
		return nil, err
	}
	var out []LogEvent
	for r.err == nil && r.off < len(b) {
		e := LogEvent{PCR: r.u32(), Type: r.u32()}
		n := r.u32()
		if n > 16 {
			return nil, fmt.Errorf("event log: event %d has %d digests", len(out)+1, n)
		}
		for i := uint32(0); i < n && r.err == nil; i++ {
			alg := r.u16()
			sz, ok := sizes[alg]
			if !ok {
				return nil, fmt.Errorf("event log: event %d: algorithm %#x not in the spec id event", len(out)+1, alg)
			}
			d := r.take(int(sz))
			if alg == algSHA256 {
				e.SHA256 = d
			}
		}
		e.Data = r.take(int(r.u32()))
		if r.err == nil {
			out = append(out, e)
		}
	}
	return out, r.err
}

// specSizes reads the digest sizes from a TCG_EfiSpecIDEvent.
func specSizes(s []byte) (map[uint16]uint16, error) {
	r := &logReader{b: s}
	sig := r.take(16)
	r.take(8) // platform class, version, errata, uintn size
	n := r.u32()
	if r.err != nil || !bytes.HasPrefix(sig, []byte("Spec ID Event03")) {
		return nil, errors.New("event log: not a crypto-agile log (no Spec ID Event03)")
	}
	if n == 0 || n > 16 {
		return nil, fmt.Errorf("event log: %d algorithms", n)
	}
	m := map[uint16]uint16{}
	for i := uint32(0); i < n; i++ {
		alg, sz := r.u16(), r.u16()
		m[alg] = sz
	}
	return m, r.err
}

type logReader struct {
	b   []byte
	off int
	err error
}

func (r *logReader) take(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n < 0 || n > len(r.b)-r.off {
		r.err = fmt.Errorf("event log: %d bytes at offset %d run past the end (%d)", n, r.off, len(r.b))
		return nil
	}
	v := r.b[r.off : r.off+n]
	r.off += n
	return v
}
func (r *logReader) u16() uint16 {
	if v := r.take(2); v != nil {
		return binary.LittleEndian.Uint16(v)
	}
	return 0
}
func (r *logReader) u32() uint32 {
	if v := r.take(4); v != nil {
		return binary.LittleEndian.Uint32(v)
	}
	return 0
}

// ReplayLog extends the SHA-256 digests of the events of one PCR from zero
// (EV_NO_ACTION events are not extended).
func ReplayLog(events []LogEvent, pcr uint32) []byte {
	v := make([]byte, sha256.Size)
	for _, e := range events {
		if e.PCR != pcr || e.Type == evNoAction || e.SHA256 == nil {
			continue
		}
		h := sha256.New()
		h.Write(v)
		h.Write(e.SHA256)
		v = h.Sum(nil)
	}
	return v
}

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
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	return ImageDigest(f)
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
func booted(log []LogEvent) []string {
	marks := map[string]bool{}
	for _, m := range bootMarks {
		d := sha256.Sum256([]byte(m))
		marks[string(d[:])] = true
	}
	var out []string
	for _, e := range log {
		if e.PCR == 4 && e.Type != evNoAction && e.SHA256 != nil && !marks[string(e.SHA256)] {
			out = append(out, hex.EncodeToString(e.SHA256))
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
	for _, p := range []uint32{4, bareMetalPCR} {
		want, _ := hex.DecodeString(ev.PCRs[strconv.Itoa(int(p))])
		r.add(bytes.Equal(ReplayLog(log, p), want), "event log replays to the quoted PCR %d", p)
	}

	// PCR 15: the image's three EV_IPL events, and nothing else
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
		match = string(ipl[i].Data) == "tie:"+ev.Events[i].Name && hex.EncodeToString(ipl[i].SHA256) == ev.Events[i].SHA256
	}
	r.add(match, "event log's PCR %d events are the measurements, in order (tie:%s)", ev.PCR,
		strings.Join(attest.BareMetalEvents, ", tie:"))

	// PCR 4: what the firmware booted
	apps := booted(log)
	switch {
	case len(apps) == 0:
		r.add(false, "PCR 4 records the boot image")
	case len(exp.ImageDigests) == 0:
		r.note("warn", "boot image %s not pinned (--efi BOOTX64.EFI or --image-digest)", strings.Join(apps, ", "))
	default:
		ok := true
		for _, a := range apps {
			found := false
			for _, w := range exp.ImageDigests {
				found = found || strings.EqualFold(a, w)
			}
			ok = ok && found
		}
		r.add(ok, "boot image is the expected BOOTX64.EFI (Authenticode sha256 %s)", strings.Join(apps, ", "))
	}

	if exp.PCRs[2] == "" {
		r.note("warn", "PCR 2 not pinned: it holds the drivers the firmware loaded, and one of somebody else's would run before the boot image without showing in PCR 4 (--pcr 2=%s)", ev.PCRs["2"])
	}
	if exp.ConfigSHA256 == "" {
		r.note("warn", "LLM.CFG NOT compared with anything (--config)")
	} else {
		for _, e := range ev.Events {
			if e.Name == "config" {
				r.add(strings.EqualFold(e.SHA256, exp.ConfigSHA256), "measured LLM.CFG is the expected one")
			}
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
