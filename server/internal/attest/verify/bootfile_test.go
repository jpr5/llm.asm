package verify

import (
	"bytes"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/binary"
	"encoding/hex"
	"slices"
	"strings"
	"testing"
	"time"
)

// bootFile is a PE file of 512 bytes of header and a section for each of sizes, with signatures of so many bytes behind them.
func bootFile(signed int, sizes ...int) []byte {
	le := binary.LittleEndian
	b := make([]byte, 512)
	copy(b, "MZ")
	le.PutUint32(b[0x3c:], 64)
	copy(b[64:], "PE\x00\x00")
	le.PutUint16(b[68:], 0x8664)
	le.PutUint16(b[70:], uint16(len(sizes)))
	le.PutUint16(b[84:], 240) // the optional header
	le.PutUint16(b[88:], 0x20b)
	le.PutUint32(b[88+60:], 512)
	le.PutUint32(b[88+108:], 16)
	for i, n := range sizes {
		s := b[88+240+40*i:]
		s[0] = byte('a' + i)
		le.PutUint32(s[16:], uint32(n))
		le.PutUint32(s[20:], uint32(len(b)))
		b = append(b, bytes.Repeat([]byte{byte(i + 1)}, n)...)
	}
	if signed > 0 {
		le.PutUint32(b[88+112+32:], uint32(len(b)))
		le.PutUint32(b[88+112+36:], uint32(signed))
		b = append(b, bytes.Repeat([]byte{0xee}, signed)...)
	}
	return b
}

// A boot file is the user's own, and may still be damaged, or somebody else's making.
func TestBootFileHeader(t *testing.T) {
	const sum, table = 88 + 64, 88 + 112 + 32 // what the digest leaves out: the checksum and the place of the signatures
	for _, signed := range []int{0, 8, 4096} {
		b := bootFile(signed, 1024, 512)
		d, err := ImageDigests(b)
		counts := slices.Concat(b[:sum], b[sum+4:table], b[table+8:len(b)-signed])
		h2, h3 := sha256.Sum256(counts), sha512.Sum384(counts)
		if err != nil || d[0] != hex.EncodeToString(h2[:]) || d[1] != hex.EncodeToString(h3[:]) {
			t.Errorf("%d bytes of signatures: %v %v", signed, d, err)
		}
	}
	put := func(b []byte, at int, v uint32) []byte {
		b = slices.Clone(b)
		binary.LittleEndian.PutUint32(b[at:], v)
		return b
	}
	good, signed := bootFile(0, 1024, 512), bootFile(64, 1024)
	const size, second = 88 + 112 + 36, 88 + 240 + 40
	many := bootFile(0, 1<<20)
	many[70], many[71] = 0xff, 0xff
	over := bootFile(0, 1<<20)
	over[70] = mostSections // (its header is longer than it says)
	for what, b := range map[string][]byte{
		"nothing":                          nil,
		"a short one":                      []byte("MZ"),
		"no header":                        put(good, 0x3c, 0xfffffff0),
		"a header at the end":              put(good, 0x3c, uint32(len(good)-8)),
		"signatures of a byte, and none":   put(good, size, 1),
		"signatures larger than the file":  put(signed, size, 1<<31),
		"signatures larger than the rest":  put(signed, size, 65),
		"signatures elsewhere":             put(signed, size-4, 1<<30),
		"no tables":                        put(good, 88+108, 4),
		"a header larger than the file":    put(good, 88+60, 1<<30),
		"a header over a section":          put(good, 88+60, 513),
		"no header at all":                 put(good, 88+60, 0),
		"a section over another":           put(good, second+20, 512),
		"a section over the header":        put(good, second+20, 0),
		"a section past the end":           put(good, second+16, 513),
		"a section far past the end":       put(good, second+20, 0xffffffff),
		"65,535 sections":                  many,
		"sections where the header is not": over,
	} {
		began := time.Now()
		if d, err := ImageDigests(b); err == nil || time.Since(began) > 5*time.Second {
			t.Errorf("%s: %v, after %v", what, d, time.Since(began))
		} else if strings.Contains(err.Error(), "no digest") {
			t.Errorf("%s: %v", what, err)
		}
	}
	for i := range good[:512] { // no byte of the header ends the program
		for _, v := range []byte{0, 1, 0x7f, 0x80, 0xff} {
			b := slices.Clone(good)
			b[i] = v
			ImageDigests(b)
		}
	}
}
