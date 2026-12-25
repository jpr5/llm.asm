package gpucc

import (
	"bytes"
	"encoding/binary"
	"testing"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// A page table goes into the GPU's memory by the firmware, over the encrypted
// queue, and comes back the same. What was changed on the way isn't written.
func TestMemory(t *testing.T) {
	host, card := secret(t)
	f := gpucctest.NewFirmware(card, true)
	f.Memory, f.Shared, f.SharedAt = make([]byte, 1<<20), make([]byte, 64<<10), base
	c, err := NewCardKeys(host)
	if err != nil {
		t.Fatal(err)
	}
	b, err := c.MemoryKeys()
	if err != nil {
		t.Fatal(err)
	}
	k, err := ParseKeys(b)
	if err != nil {
		t.Fatal(err)
	}
	to, from, err := c.Queues(Queue610)
	if err != nil {
		t.Fatal(err)
	}
	ask := func(params []byte) []byte { // in a message to the firmware, and its answer
		m := append(make([]byte, 32), params...)
		binary.LittleEndian.PutUint32(m[8:], uint32(len(m)))
		p, err := to.Seal(m)
		if err != nil {
			t.Fatal(err)
		}
		if m, err = f.Read(p); err != nil {
			t.Fatal(err)
		}
		m = append(m[:32:32], f.Transfer(m[32:])...)
		if m, err = from.Open(f.Write(m)); err != nil {
			t.Fatal(err)
		}
		return m[32:]
	}
	table := bytes.Repeat([]byte("8 bytes "), 512)
	for i := range 3 {
		tag := make([]byte, 16)
		if err := k.Seal(f.Shared[0x1000:0x2000], tag, table); err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(f.Shared, table[:16]) {
			t.Fatal("the table is in shared memory as it is")
		}
		ask(MemoryWrite(uint64(0x4000+i*0x1000), base+0x1000, len(table), tag))
	}
	ask(MemoryFill(0x8000, 0x1000, 0xdeadbeef))
	if f.Refused != "" || !bytes.Equal(f.Memory[0x4000:0x7000], bytes.Repeat(table, 3)) ||
		!bytes.Equal(f.Memory[0x8000:0x9000], bytes.Repeat([]byte{0xef, 0xbe, 0xad, 0xde}, 1024)) || f.Memory[0x7000] != 0 || f.Memory[0x9000] != 0 {
		t.Fatalf("not as it was sent: %s", f.Refused)
	}
	for i := range 2 {
		a := ask(MemoryRead(0x4000, base+0x3000, len(table)))
		got, err := k.Open(f.Shared[0x3000:0x4000], MemoryTag(a))
		if err != nil || !bytes.Equal(got, table) {
			t.Fatalf("read %d: %v", i, err)
		}
	}
	// from here on something is wrong each time
	tag := make([]byte, 16)
	k.Seal(f.Shared[0x1000:0x2000], tag, table)
	good := MemoryWrite(0xa000, base+0x1000, len(table), tag)
	put := binary.LittleEndian.PutUint64
	for name, change := range map[string]func(p, shared []byte){
		"":                      func(p, shared []byte) {},
		"a tag":                 func(p, shared []byte) { p[32] ^= 1 },
		"the data":              func(p, shared []byte) { shared[0x1800] ^= 1 },
		"past the end":          func(p, shared []byte) { put(p[48:], 1<<20-0x800) },
		"not shared":            func(p, shared []byte) { put(p, 0x123000) },
		"more than there is":    func(p, shared []byte) { put(p[80:], 0x2000) },
		"system to system":      func(p, shared []byte) { p[72] = 1 },
		"another operation":     func(p, shared []byte) { p[92] = 2 },
		"no bytes":              func(p, shared []byte) { clear(p[80:88]) },
		"an address that wraps": func(p, shared []byte) { put(p[64:], ^uint64(0)-0x100) },
	} {
		p, g := bytes.Clone(good), f.Try()
		change(p, g.Shared)
		g.Transfer(p)
		if changed := !bytes.Equal(g.Memory, f.Memory); changed != (name == "") || (g.Refused == "") != (name == "") {
			t.Errorf("%q: written %v, refused %q", name, changed, g.Refused)
		}
	}
}
