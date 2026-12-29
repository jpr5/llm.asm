package attest

// The firmware's boot log (TCG PC Client event log, crypto-agile format): what
// was extended into which PCR, in order. The bare-metal image's evidence and
// Google's (google.go) carry it. Nothing in it is worth more than its replay
// to a PCR somebody signed; the data of an event, only when its digest is the
// data's (LogEvent.Holds).

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
)

// TCG event types used here (TCG PC Client Platform Firmware Profile).
const (
	EvNoAction       = 0x00000003
	EvIPL            = 0x0000000D
	EvNonHostInfo    = 0x00000011
	EvEFIVariable    = 0x80000001
	EvEFIBootSvcsApp = 0x80000003

	AlgSHA256 = 0x000B
	AlgSHA384 = 0x000C
)

// LogEvent is one TCG_PCR_EVENT2 of a crypto-agile event log, with its
// digest of the algorithm the log was read for (nil if the event has none). In
// Intel TDX's log PCR is the measurement register's index: 0 MRTD, 1 to 4
// RTMR0 to 3.
type LogEvent struct {
	PCR    uint32
	Type   uint32
	Digest []byte
	Data   []byte
}

// ParseEventLog parses a crypto-agile (TCG 2.0) event log for its SHA-256
// digests.
func ParseEventLog(b []byte) ([]LogEvent, error) { return ParseEventLogOf(b, AlgSHA256) }

// ParseEventLogOf parses one for the digests of an algorithm: the spec id
// event in the SHA-1 layout, then TCG_PCR_EVENT2s. Every length is checked
// against the buffer.
func ParseEventLogOf(b []byte, want uint16) ([]LogEvent, error) {
	r := &logReader{b: b}
	r.u32()                    // PCR
	if r.u32() != EvNoAction { // the spec id event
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
			if alg == want {
				e.Digest = d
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
		if e.PCR != pcr || e.Type == EvNoAction || e.Digest == nil {
			continue
		}
		h := sha256.New()
		h.Write(v)
		h.Write(e.Digest)
		v = h.Sum(nil)
	}
	return v
}

// FirmwarePart is what the firmware measured into one of its PCRs (0 to 7) before it
// started any program: the events up to the separator that it puts there then. Whatever
// runs on the machine can extend these PCRs later, so an event behind the separator is not
// the firmware's word, whatever it says. The separator is known by its digest, since the
// log's types are the word of whoever serves the log; a second one changes nothing. The
// log must have been replayed to a PCR somebody signed.
func FirmwarePart(log []LogEvent, pcr uint32) ([]LogEvent, error) {
	var out []LogEvent
	for _, e := range log {
		if e.PCR != pcr || e.Type == EvNoAction || e.Digest == nil { // as ReplayLog
			continue
		}
		if e.Holds(make([]byte, 4)) {
			return out, nil
		}
		out = append(out, e)
	}
	return nil, fmt.Errorf("the boot log has no separator in PCR %d, so nothing says what the firmware itself measured", pcr)
}

// Holds: the event's digest is the SHA-256 of b, so b is what was measured.
func (e *LogEvent) Holds(b []byte) bool {
	h := sha256.Sum256(b)
	return bytes.Equal(h[:], e.Digest)
}
