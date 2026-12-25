// Package recording holds what NVIDIA's driver and a GPU in confidential mode
// said to each other (gpu/cc/record/record.py makes such a recording) against
// our own side of it: the same requests, the same keys, the same counts.
package recording

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdsa"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"

	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/gpucc/spdm"
)

// The kinds of a record.
const (
	ToGPU       = 1  // a frame of the session
	FromGPU     = 2  // its answer
	Secret      = 3  // what the session exports
	Encrypted   = 4  // key, IV, length of the extra data, extra data, plain text
	Decrypted   = 5  // the same
	ChannelKeys = 6  // a copy channel gets its keys: engine, which ones
	Written     = 7  // a register: address, value
	Read        = 8  // the same, when it differs from the last
	Start       = 9  // the firmware's start parameters, then its layout
	ToFSP       = 10 // a message to the GPU's security processor: type, message
	Tag         = 11 // of the encrypted text before
)

// Record is one of them.
type Record struct {
	Kind uint32
	Time uint64 // nanoseconds
	Data []byte
}

var le = binary.LittleEndian

// Parse reads a recording.
func Parse(b []byte) (rs []Record, err error) {
	for len(b) > 0 {
		if len(b) < 16 || uint64(len(b)-16) < uint64(le.Uint32(b[4:])) {
			return rs, fmt.Errorf("recording: cut off after %d records", len(rs))
		}
		n := 16 + int(le.Uint32(b[4:]))
		rs = append(rs, Record{le.Uint32(b), le.Uint64(b[8:]), b[16:n]})
		b = b[n:]
	}
	return rs, nil
}

// Append adds a record to a recording.
func Append(b []byte, kind uint32, parts ...[]byte) []byte {
	d := bytes.Join(parts, nil)
	b = le.AppendUint32(le.AppendUint32(b, kind), uint32(len(d)))
	return append(le.AppendUint64(b, 0), d...)
}

var errThere = errors.New("as far as a recording goes")

const keyExchange = 0xe4

// session asks as our side does, and gets the recorded answers. Up to the key
// exchange every byte is given; that one has the driver's random numbers.
func session(rs []Record, trust func([][]byte) (*ecdsa.PublicKey, error), w io.Writer) error {
	var ask, answer [][]byte
	for _, r := range rs {
		switch r.Kind {
		case ToGPU:
			ask = append(ask, r.Data)
		case FromGPU:
			answer = append(answer, r.Data)
		}
	}
	n := 0
	_, err := spdm.Open(spdm.Config{Trust: trust, Exchange: func(f []byte) ([]byte, error) {
		if n >= len(ask) || n >= len(answer) {
			return nil, fmt.Errorf("request %d is not in the recording", n)
		}
		theirs, msg, err := spdm.Unframe(ask[n])
		if err != nil {
			return nil, err
		}
		if _, ours, _ := spdm.Unframe(f); len(msg) > 136 && len(ours) == len(msg) && msg[1] == keyExchange {
			a, b := slices.Clone(msg), slices.Clone(ours)
			clear(a[8:136]) // 32 random bytes and a point
			clear(b[8:136])
			if theirs == spdm.Normal && bytes.Equal(a, b) {
				return nil, errThere
			}
		}
		if !bytes.Equal(f, ask[n]) {
			return nil, fmt.Errorf("request %d differs:\n  the driver's %x\n  ours         %x", n, ask[n], f)
		}
		n++
		return answer[n-1], nil
	}})
	if !errors.Is(err, errThere) {
		return fmt.Errorf("the session: %w", err)
	}
	fmt.Fprintf(w, "session: our %d requests are the driver's, the key exchange but for its random numbers; the certificates are good\n", n)
	return nil
}

type use struct {
	name    string
	counted bool // its IV is a count from 1, without a mask
	count   uint64
	data    int
}

func names(secret []byte) (map[string]*use, error) {
	c, err := gpucc.NewCardKeys(slices.Clone(secret))
	if err != nil {
		return nil, err
	}
	m := map[string]*use{}
	for _, n := range []string{"cpu_gsp_locked_rpc", "gsp_cpu_locked_rpc", "cpu_gsp_dma", "gsp_cpu_dma"} {
		m[string(c.Named(n))] = &use{name: n, counted: true}
	}
	for _, n := range []string{"gsp_cpu_replayable_fault", "gsp_cpu_non_replayable_fault", "cpu_gsp_nvle_p2p_wrapping",
		"cpu_sec2_data_user", "cpu_sec2_data_kernel", "cpu_sec2_data_scrubber"} {
		m[string(c.Named(n))] = &use{name: n}
	}
	for i := range 4096 {
		b := c.Copy()
		m[string(b[12:44])] = &use{name: fmt.Sprintf("copy channel's key %d, in", i)}
		m[string(b[68:100])] = &use{name: fmt.Sprintf("copy channel's key %d, out", i)}
	}
	return m, nil
}

// messages looks at everything that was encrypted: with keys that we make too,
// under the count that we expect, to the tag that we get.
func messages(rs []Record, w io.Writer) error {
	i := slices.IndexFunc(rs, func(r Record) bool { return r.Kind == Secret })
	if i < 0 {
		return errors.New("no export secret in the recording")
	}
	keys, err := names(rs[i].Data)
	if err != nil {
		return err
	}
	var used []*use
	for i, r := range rs {
		if r.Kind != Encrypted && r.Kind != Decrypted {
			continue
		}
		if len(r.Data) < 48 || uint64(len(r.Data)-48) < uint64(le.Uint32(r.Data[44:])) {
			return fmt.Errorf("record %d is too short", i)
		}
		key, iv, extra := r.Data[:32], r.Data[32:44], r.Data[48:48+le.Uint32(r.Data[44:])]
		plain := r.Data[48+len(extra):]
		u := keys[string(key)]
		if u == nil {
			return fmt.Errorf("record %d: %d bytes with a key that we don't make", i, len(plain))
		}
		if u.count++; u.count == 1 {
			used = append(used, u)
		}
		u.data += len(plain)
		if u.counted && (le.Uint64(iv) != u.count || le.Uint32(iv[8:]) != 0) {
			return fmt.Errorf("record %d: %s: message %d has the IV %x", i, u.name, u.count, iv)
		}
		if u.name == "cpu_gsp_locked_rpc" || u.name == "gsp_cpu_locked_rpc" {
			if len(extra) != 16 || uint64(le.Uint32(extra)) != u.count-1 {
				return fmt.Errorf("record %d: %s: message %d has the extra data %x", i, u.name, u.count, extra)
			}
			fmt.Fprintln(w, "  "+call(u.name, plain))
		}
		if t := slices.IndexFunc(rs[i:min(i+20, len(rs))], func(r Record) bool { return r.Kind == Tag }); r.Kind == Encrypted && t > 0 {
			c, _ := aes.NewCipher(key)
			g, _ := cipher.NewGCM(c)
			s := g.Seal(nil, iv, plain, extra)
			if !bytes.Equal(s[len(plain):], rs[i+t].Data) {
				return fmt.Errorf("record %d: %s: another tag than ours", i, u.name)
			}
		}
	}
	for _, u := range used {
		fmt.Fprintf(w, "%s: %d messages, %d bytes\n", u.name, u.count, u.data)
	}
	return nil
}

// call names a message of the firmware's queue: its function, and for a command
// or a new object which.
func call(queue string, m []byte) string {
	to := "to  "
	if queue[0] == 'g' {
		to = "from"
	}
	if len(m) < 32 {
		return to + " (short)"
	}
	s := fmt.Sprintf("%s function %d, %d bytes, result 0x%x", to, le.Uint32(m[12:]), le.Uint32(m[8:]), le.Uint32(m[16:]))
	switch f := le.Uint32(m[12:]); {
	case f == 76 && len(m) >= 48:
		s += fmt.Sprintf(": command 0x%08x on 0x%08x", le.Uint32(m[40:]), le.Uint32(m[36:]))
	case f == 103 && len(m) >= 48:
		s += fmt.Sprintf(": a new 0x%04x 0x%08x under 0x%08x", le.Uint32(m[44:]), le.Uint32(m[40:]), le.Uint32(m[36:]))
	}
	return s
}

func start(rs []Record, w io.Writer) error {
	i := slices.IndexFunc(rs, func(r Record) bool { return r.Kind == Start })
	if i < 0 || len(rs[i].Data) < 88 {
		return errors.New("no start parameters in the recording")
	}
	p := rs[i].Data
	fmt.Fprintf(w, "start: settings 0x%x, layout at 0x%x (%d bytes, memory %d), arguments at 0x%x (memory %d), session buffer at 0x%x (%d bytes, memory %d), flushes to 0x%x\n",
		le.Uint32(p), le.Uint64(p[16:]), le.Uint32(p[12:]), le.Uint32(p[8:]), le.Uint64(p[48:]), le.Uint32(p[40:]),
		le.Uint64(p[64:]), le.Uint32(p[72:]), le.Uint32(p[56:]), le.Uint64(p[80:]))
	if le.Uint32(p[56:]) != 1 || le.Uint32(p[72:]) != spdm.FrameSize || le.Uint64(p[64:]) == 0 {
		return errors.New("the session buffer is not where we have it in the start parameters")
	}
	return nil
}

// Check holds a recording against our side and tells what is in it. trust is
// what the session's certificates are checked with.
func Check(rs []Record, trust func([][]byte) (*ecdsa.PublicKey, error), w io.Writer) error {
	first := slices.IndexFunc(rs, func(r Record) bool { return r.Kind == ToGPU })
	for _, r := range rs[:max(first, 0)] {
		switch r.Kind {
		case Written, Read:
			fmt.Fprintf(w, "  register %s 0x%06x 0x%08x\n", map[uint32]string{Written: "write", Read: "read "}[r.Kind], le.Uint32(r.Data), le.Uint32(r.Data[4:]))
		case ToFSP:
			fmt.Fprintf(w, "  to the security processor: type 0x%x, %x\n", le.Uint32(r.Data), r.Data[4:])
		}
	}
	return errors.Join(start(rs, w), session(rs, trust, w), messages(rs, w))
}
