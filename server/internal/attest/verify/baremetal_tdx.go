package verify

// Evidence from the bare-metal image on Google Cloud's Intel TDX (kind
// "baremetal", platform "tdx"; x86/baremetal/platform/attest.asm, tdx.asm). There
// is no vTPM to trust, and no TPM quote. What the TD quote says of the boot:
//
//	MRTD    Google's guest firmware, which has to be a known one (checkLaunch):
//	        it is the firmware that records what boots
//	RTMR0   its settings, and the ACPI tables, which are the host's
//	RTMR1   every driver and program the firmware ran, by its Authenticode
//	        SHA-384, among fixed texts and the disk's partition table
//	RTMR2   nothing of this image's
//	RTMR3   the image's measurements: LLM.CFG, the build manifest and the model
//
// The quote has the registers; the firmware's event log (the one the ACPI table
// CCEL points at) has what went into RTMR1. Nobody signs the log: a digest in it
// counts because the log replays to the register, and its type, its text and
// its order count for nothing.

import (
	"bytes"
	"crypto/sha512"
	"encoding/binary"
	"encoding/hex"
	"fmt"

	"llm-asm/server/internal/attest"
)

const (
	rtmrBoot  = 1 // what the firmware ran
	rtmrImage = 3 // the image's measurements
)

// tdxBootMarks are the texts the firmware measures into RTMR1 around what it runs.
var tdxBootMarks = append([]string{"Exit Boot Services Invocation", "Exit Boot Services Returned with Success"}, bootMarks...)

// extendRTMR is the TDX module's extend: SHA-384(value || digest).
func extendRTMR(v, digest []byte) []byte {
	h := sha512.New384()
	h.Write(v)
	h.Write(digest)
	return h.Sum(nil)
}

// ReplayRTMR replays the SHA-384 digests a TDX event log has for one RTMR.
func ReplayRTMR(events []LogEvent, rtmr uint32) []byte {
	v := make([]byte, sha512.Size384)
	for _, e := range events {
		if e.PCR == rtmr+1 && e.Type != evNoAction && e.Digest != nil {
			v = extendRTMR(v, e.Digest)
		}
	}
	return v
}

// ImageRTMR is RTMR3 after the image's measurements: each file's SHA-256 with
// 16 zero bytes behind it, extended in order from zero.
func ImageRTMR(events []attest.Event) ([]byte, error) {
	v := make([]byte, sha512.Size384)
	for _, e := range events {
		d, err := hex.DecodeString(e.SHA256)
		if err != nil || len(d) != 32 {
			return nil, fmt.Errorf("event %s: not a SHA-256", e.Name)
		}
		v = extendRTMR(v, append(d, make([]byte, 16)...))
	}
	return v, nil
}

// isPartitionTable: b is a UEFI_GPT_DATA, whole: the GPT header, the number of
// partitions, and that many entries. No program starts like that: a PE image
// starts with "MZ" or "PE", a TE image with "VZ".
func isPartitionTable(b []byte) bool {
	const header, entry = 92, 128
	if len(b) < header+8 || !bytes.HasPrefix(b, []byte("EFI PART")) || binary.LittleEndian.Uint32(b[84:]) != entry {
		return false
	}
	n := binary.LittleEndian.Uint64(b[header:])
	return n <= 128 && uint64(len(b)) == header+8+n*entry
}

// ran are the digests in RTMR1 of everything that may be a program: all but
// tdxBootMarks and partition tables. A mark is known by the digest of its text. A
// partition table differs from disk to disk, so the log has to give it, and
// then its digest must be that of the bytes given. That alone would not do: an
// Authenticode digest is a digest of bytes too, those of the file without its
// checksum and signature, so a log could give a program's bytes as the "data"
// of some event. Only bytes that cannot be a program are passed over.
func ran(log []LogEvent) []string {
	marks := map[[sha512.Size384]byte]bool{}
	for _, m := range tdxBootMarks {
		marks[sha512.Sum384([]byte(m))] = true
	}
	var out []string
	for _, e := range log {
		if e.PCR != rtmrBoot+1 || e.Type == evNoAction || e.Digest == nil {
			continue
		}
		data := sha512.Sum384(e.Data)
		if len(e.Digest) == len(data) && (marks[[sha512.Size384]byte(e.Digest)] || bytes.Equal(data[:], e.Digest) && isPartitionTable(e.Data)) {
			continue
		}
		out = append(out, hex.EncodeToString(e.Digest))
	}
	return out
}

// verifyTDXBoot: the bare-metal checks, after the quote's (verifyTDX).
func verifyTDXBoot(r *Result, ev *attest.Evidence, rtmrs [][]byte, exp Expect) {
	if !r.add(len(rtmrs) == 4, "the quote has four RTMRs") {
		return
	}
	// The measurements are in REPORT_DATA already, on the word of the software
	// that asked for the quote. In RTMR3 they were put before the image left the
	// firmware, and nothing takes them out again.
	v, err := ImageRTMR(ev.Events)
	r.add(err == nil && bytes.Equal(v, rtmrs[rtmrImage]), "events replay to the quoted RTMR3")

	log, err := parseEventLog(ev.EventLog, algSHA384)
	if !r.add(err == nil && len(log) > 0, "event log parses (%d events)%s", len(log), errSuffix(err)) {
		return
	}
	r.add(bytes.Equal(ReplayRTMR(log, rtmrBoot), rtmrs[rtmrBoot]), "event log replays to the quoted RTMR1")
	checkBooted(r, ev, "RTMR1", "sha384", ran(log), exp)
	if _, ok := exp.RTMRs[0]; !ok {
		r.note("warn", "RTMR0 not pinned: it holds the firmware's settings and the ACPI tables, which the host writes (--rtmr 0=%x)", rtmrs[0])
	}
	checkConfig(r, ev, exp)
}
