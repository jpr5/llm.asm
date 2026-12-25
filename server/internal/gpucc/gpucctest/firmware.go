package gpucctest

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
)

// Firmware is the GPU's side of what follows the session: it makes its keys
// from the export secret with code of its own, gives channels, and reads and
// writes the encrypted message queue.
type Firmware struct {
	Masks   [3][12]byte // of the security engine's keys: user, kernel, scrubber
	Refused string

	master, seed []byte
	opened       [3]byte
	in, out      struct {
		key    []byte
		count  uint64
		number uint32
	}
	later bool // the queue as driver 610 has it
}

// one block of HKDF-Expand
func named(key []byte, name string) []byte {
	m := hmac.New(sha256.New, key)
	m.Write(append([]byte(name), 1))
	return m.Sum(nil)
}

// NewFirmware starts with the session's export secret.
func NewFirmware(export []byte, driver610 bool) *Firmware {
	f := &Firmware{master: append([]byte(nil), export[:32]...), later: driver610}
	f.seed = named(f.master, "ce_channel")
	f.in.key, f.out.key = named(f.master, "cpu_gsp_locked_rpc"), named(f.master, "gsp_cpu_locked_rpc")
	for i := range f.Masks {
		rand.Read(f.Masks[i][:])
	}
	return f
}

// Security gives a security-engine channel: 0 a program's, 1 the driver's, 2 the scrubber's.
func (f *Firmware) Security(kind int) *Side {
	name := []string{"user", "kernel", "scrubber"}[kind]
	f.opened[kind]++
	s := &Side{in: aead(named(f.master, "cpu_sec2_data_"+name)), inMask: f.Masks[kind], sign: named(f.master, "cpu_sec2_hmac_"+name)}
	s.inIV[4], s.nonce[24] = f.opened[kind], f.opened[kind]
	return s
}

// Copy gives a copy channel, or new keys for one, and moves the seed.
func (f *Firmware) Copy() *Side {
	s := &Side{in: aead(named(f.seed, "update_key1")), out: aead(named(f.seed, "update_key2"))}
	f.seed = named(f.seed, "update_keyseeed")
	return s
}

func fold(b []byte) (x uint32) {
	for i := 0; i < len(b); i += 4 {
		x ^= le.Uint32(b[i:])
	}
	return
}

func count(n *uint64) []byte {
	*n++
	return append(le.AppendUint64(nil, *n), 0, 0, 0, 0)
}

// Read takes the driver's next message off the queue. After an error the
// firmware takes nothing more.
func (f *Firmware) Read(b []byte) ([]byte, error) {
	fail := func(format string, a ...any) ([]byte, error) {
		f.Refused = fmt.Sprintf(format, a...)
		return nil, errors.New(f.Refused)
	}
	if f.Refused != "" {
		return nil, errors.New(f.Refused)
	}
	if len(b) == 0 || len(b)%4096 != 0 || fold(b) != 0 {
		return fail("%d bytes, check sum %#x", len(b), fold(b))
	}
	var tag, extra, body []byte
	var number uint32
	if f.later {
		if le.Uint32(b) != 0xc0000001 || le.Uint32(b[4:]) != 0x2510de7e || int(le.Uint32(b[16:])) != len(b)-56 || le.Uint32(b[20:]) != 0 {
			return fail("the head %x", b[:24])
		}
		number, tag, extra, body = le.Uint32(b[12:]), b[24:40], b[40:56], b[56:]
	} else {
		if int(le.Uint32(b[40:])) != len(b)/4096 {
			return fail("%d pages, the head says %d", len(b)/4096, le.Uint32(b[40:]))
		}
		tag, extra, number, body = b[:16], b[16:32], le.Uint32(b[36:]), b[48:]
	}
	if number != f.in.number || le.Uint32(extra) != number {
		return fail("message %d, not %d", number, f.in.number)
	}
	msg, err := aead(f.in.key).Open(nil, count(&f.in.count), append(append([]byte(nil), body...), tag...), extra)
	if err != nil {
		return fail("tag")
	}
	f.in.number++
	return msg[:le.Uint32(msg[8:])], nil
}

// Write puts a message for the driver on the queue.
func (f *Firmware) Write(msg []byte) []byte {
	head := 48
	if f.later {
		head = 56
	}
	b := make([]byte, (head+len(msg)+4095)/4096*4096)
	copy(b[head:], msg)
	extra := append(le.AppendUint32(nil, f.out.number), make([]byte, 12)...)
	body := aead(f.out.key).Seal(nil, count(&f.out.count), b[head:], extra)
	tag := body[len(body)-16:]
	copy(b[head:], body[:len(body)-16])
	sum := 32
	if f.later {
		le.PutUint32(b, 0xc0000001)
		le.PutUint32(b[4:], 0x2510de7e)
		le.PutUint32(b[12:], f.out.number)
		le.PutUint32(b[16:], uint32(len(b)-56))
		copy(b[24:], tag)
		copy(b[40:], extra)
		sum = 8
	} else {
		copy(b, tag)
		copy(b[16:], extra)
		le.PutUint32(b[36:], f.out.number)
		le.PutUint32(b[40:], uint32(len(b)/4096))
	}
	le.PutUint32(b[sum:], fold(b))
	f.out.number++
	return b
}
