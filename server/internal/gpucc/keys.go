package gpucc

import (
	"crypto/hkdf"
	"crypto/sha256"
	"encoding/binary"
	"errors"
)

// Without NVIDIA's driver, the keys of all channels are made here. Both sides
// make them from the secret that the session exports (package spdm), each key by
// its name, and a GPU of the Blackwell family makes those of a copy channel from
// a seed that moves on with every such channel.
//
// From NVIDIA's open kernel module, 595.112.07, the same in 610.57.04 (MIT):
// src/nvidia/src/kernel/gpu/conf_compute, conf_compute_keystore_gh100.c and
// _gb100.c, conf_compute.c, and cc_keystore.h for the names.

// MasterSize is how much of the export secret is used: the first 32 of its 48 bytes.
const MasterSize = 32

func derive(from []byte, name string) []byte {
	k, err := hkdf.Expand(sha256.New, from, name, 32)
	if err != nil {
		panic(err)
	}
	return k
}

// CardKeys makes a session's keys.
type CardKeys struct {
	master, seed []byte
	opened       [3]uint64 // security-engine channels, by kind
}

// NewCardKeys takes the session's export secret and wipes it.
func NewCardKeys(export []byte) (*CardKeys, error) {
	if len(export) < MasterSize {
		return nil, errors.New("gpucc: a short export secret")
	}
	defer clear(export)
	m := append([]byte(nil), export[:MasterSize]...)
	return &CardKeys{master: m, seed: derive(m, "ce_channel")}, nil
}

// User is one of the security engine's three pairs of keys. The firmware takes
// each for channels of its own kind.
type User int

const (
	Process  User = iota // a program's
	Kernel               // the driver's
	Scrubber             // the memory scrubber's
)

// Security returns the keys of the next security-engine channel of a kind, in
// the form the driver returns them. mask is the firmware's for that kind.
func (c *CardKeys) Security(u User, mask [ivSize]byte) ([]byte, error) {
	if c.master == nil {
		return nil, errors.New("gpucc: the master key is gone")
	}
	name := [...]string{"user", "kernel", "scrubber"}[u]
	c.opened[u]++
	b := make([]byte, KeysSize)
	binary.LittleEndian.PutUint64(b[4:], c.opened[u])
	copy(b[12:], derive(c.master, "cpu_sec2_data_"+name))
	copy(b[44:], mask[:])
	binary.LittleEndian.PutUint64(b[56+24:], c.opened[u])
	copy(b[88:], derive(c.master, "cpu_sec2_hmac_"+name))
	b[120] = 1
	return b, nil
}

// Copy returns the keys of the next copy channel, or new ones for a channel
// that is there. The firmware moves its seed at the same moment, so call it
// once for each, in the order in which the firmware got the requests.
func (c *CardKeys) Copy() []byte {
	b := make([]byte, KeysSize) // IVs and masks start as zeros
	copy(b[12:], derive(c.seed, "update_key1"))
	copy(b[56+12:], derive(c.seed, "update_key2"))
	next := derive(c.seed, "update_keyseeed") // so spelled
	clear(c.seed)
	c.seed = next
	return b
}

// Forget wipes the master key. No Queue or Security after that.
func (c *CardKeys) Forget() {
	clear(c.master)
	c.master = nil
}

// Layout is how a driver version writes an element of the firmware's queues.
type Layout int

const (
	Queue595 Layout = iota // 595.112.07: tag, sequence number as extra data, check sum, number, count of pages
	Queue610               // 610.57.04: two headers (MCTP, NVDM), check sum, number, then the encrypted size, tag, extra data
)

const (
	pageSize = 4096
	maxPages = 16

	mctpHead = 0xc0000001 // one packet, start and end; version 1
	nvdmHead = 0x2510de7e // NVIDIA's messages, type 0x25: a call to the firmware
)

func (l Layout) at() (tag, extra, sum, number, body int) {
	if l == Queue610 {
		return 24, 40, 8, 12, 56
	}
	return 0, 16, 32, 36, 48
}

// Queue is one direction of the messages between the driver and the firmware
// (GSP-RM), encrypted. A message is a number of whole pages.
type Queue struct {
	layout Layout
	g      *gcm
	number uint32
}

// Queues returns the two directions: to the firmware, and from it.
func (c *CardKeys) Queues(l Layout) (to, from *Queue, err error) {
	return c.pair(l, "cpu_gsp_locked_rpc", "gsp_cpu_locked_rpc")
}

func (c *CardKeys) pair(l Layout, to, from string) (*Queue, *Queue, error) {
	if c.master == nil {
		return nil, nil, errors.New("gpucc: the master key is gone")
	}
	one := func(name string) *Queue {
		b := make([]byte, 56)
		copy(b[ivSize:], derive(c.master, name))
		g, err := newGCM(b)
		if err != nil {
			panic(err)
		}
		return &Queue{layout: l, g: g}
	}
	return one(to), one(from), nil
}

// queueLimit is the work after which the driver would change these keys (24.3
// billion blocks and messages). Nothing here comes near it, so it is an end.
const queueLimit = 24296003999

func (q *Queue) next(n int) ([]byte, error) {
	if q.g.msgs++; (q.g.size+uint64(n))/16+q.g.msgs > queueLimit {
		return nil, ErrSpent
	}
	q.g.size += uint64(n)
	iv := make([]byte, ivSize)
	binary.LittleEndian.PutUint64(iv, q.g.msgs) // 64 bits of count, and no mask
	return iv, nil
}

func checkSum(b []byte) uint32 {
	var x uint64
	for ; len(b) > 0; b = b[8:] {
		x ^= binary.LittleEndian.Uint64(b)
	}
	return uint32(x>>32) ^ uint32(x)
}

// Seal makes the pages of a message, which starts with its own header (the
// length at 8, header included).
func (q *Queue) Seal(msg []byte) ([]byte, error) {
	tag, extra, sum, number, body := q.layout.at()
	pages := (body + len(msg) + pageSize - 1) / pageSize
	if pages > maxPages || len(msg) < 32 || int(binary.LittleEndian.Uint32(msg[8:])) != len(msg) {
		return nil, errors.New("gpucc: a message to the firmware of a wrong length")
	}
	b := make([]byte, pages*pageSize)
	binary.LittleEndian.PutUint32(b[number:], q.number)
	binary.LittleEndian.PutUint32(b[extra:], q.number)
	if q.layout == Queue610 {
		binary.LittleEndian.PutUint32(b, mctpHead)
		binary.LittleEndian.PutUint32(b[4:], nvdmHead)
		binary.LittleEndian.PutUint32(b[16:], uint32(len(b)-body))
	} else {
		binary.LittleEndian.PutUint32(b[40:], uint32(pages))
	}
	copy(b[body:], msg)
	iv, err := q.next(len(b) - body)
	if err != nil {
		return nil, err
	}
	sealed := q.g.aead.Seal(nil, iv, b[body:], b[extra:extra+16])
	copy(b[body:], sealed[:len(b)-body])
	copy(b[tag:], sealed[len(b)-body:])
	binary.LittleEndian.PutUint32(b[sum:], checkSum(b))
	q.number++
	return b, nil
}

// ErrNotThere: the pages do not hold the next message yet. Nothing was
// counted, so they can be read again.
var ErrNotThere = errors.New("gpucc: the firmware's next message is not there yet")

// Pages reads from a message's first page how many it has.
func (q *Queue) Pages(first []byte) (int, error) {
	if len(first) < pageSize {
		return 0, ErrNotThere
	}
	_, _, _, _, body := q.layout.at()
	n := uint64(binary.LittleEndian.Uint32(first[40:]))
	if q.layout == Queue610 {
		n = (uint64(body) + uint64(binary.LittleEndian.Uint32(first[16:])) + pageSize - 1) / pageSize
	}
	if n == 0 || n > maxPages {
		return 0, ErrNotThere
	}
	return int(n), nil
}

// Open takes a message's pages, copied out of shared memory, and returns the
// message. A wrong check sum or number is ErrNotThere; a wrong tag is ErrAuth,
// after which the session is over.
func (q *Queue) Open(b []byte) ([]byte, error) {
	tag, extra, _, number, body := q.layout.at()
	n, err := q.Pages(b)
	if err != nil {
		return nil, err
	}
	if len(b) != n*pageSize || checkSum(b) != 0 || binary.LittleEndian.Uint32(b[number:]) != q.number {
		return nil, ErrNotThere
	}
	if q.layout == Queue610 && (b[0]&15 != 1 || binary.LittleEndian.Uint32(b[4:])&0x00ffff00 != nvdmHead&0x00ffff00 ||
		int(binary.LittleEndian.Uint32(b[16:])) != len(b)-body) {
		return nil, ErrNotThere
	}
	iv, err := q.next(len(b) - body)
	if err != nil {
		return nil, err
	}
	msg, err := q.g.aead.Open(nil, iv, append(append([]byte(nil), b[body:]...), b[tag:tag+16]...), b[extra:extra+16])
	if err != nil {
		return nil, ErrAuth
	}
	q.number++
	if l := binary.LittleEndian.Uint32(msg[8:]); l < 32 || uint64(l) > uint64(len(msg)) {
		return nil, ErrAuth
	}
	return msg[:binary.LittleEndian.Uint32(msg[8:])], nil
}

// Named is a key as both sides make it from the session's secret by its name.
func (c *CardKeys) Named(name string) []byte { return derive(c.master, name) }
