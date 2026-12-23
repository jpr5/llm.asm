package nvgpu

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// driver answers as NVIDIA's does, checking what it is given against the
// layouts in its headers.
type driver struct {
	t     *testing.T
	cards int
	mode  [6]byte
	fail  uint32 // the control that is refused
	size  uint32 // of the report, when not 0
	mem   []byte
	files map[int]string
	next  uint32
	class map[uint32]uint32
	nonce []byte
}

func newDriver(t *testing.T) *driver {
	return &driver{t: t, cards: 1, mode: [6]byte{1, 2, 2, 2, 0, 0}, files: map[int]string{},
		class: map[uint32]uint32{}}
}

func (d *driver) open(path string) (int, error) {
	fd := 10 + len(d.files)
	d.files[fd] = path
	return fd, nil
}
func (d *driver) close(fd int)                 { delete(d.files, fd) }
func (d *driver) memory(n int) ([]byte, error) { d.mem = make([]byte, n); return d.mem, nil }
func (d *driver) release([]byte)               { d.mem = nil }
func (d *driver) addr(b []byte) uint64 { // an address is a place in mem, plus 1<<40
	return 1<<40 + uint64(len(d.mem)-cap(b))
}

func (d *driver) at(b []byte) []byte {
	a := uint64(g32(b, 16)) | uint64(g32(b, 20))<<32
	if a == 0 {
		return nil
	}
	return d.mem[a-1<<40:][:g32(b, 24)]
}

func (d *driver) ioctl(fd int, req uint32, b []byte) error {
	switch req {
	case escCardInfo:
		for i := 0; i < d.cards; i++ {
			c := b[72*(2*i+1):] // not in the first place
			c[0] = 1
			p32(c, 16, 0x500)
			p32(c, 56, 3)
		}
	case escRegister:
		if d.files[fd] != "/dev/nvidia3" || d.files[int(g32(b, 0))] != "/dev/nvidiactl" {
			d.t.Errorf("registered %q", d.files[fd])
		}
	case escAlloc:
		d.next++
		h, class := 0xc0000000+d.next, g32(b, 12)
		if class != classRoot && d.class[g32(b, 0)] != classRoot {
			d.t.Errorf("class %#x without a client", class)
		}
		if class == classSubdevice && d.class[g32(b, 4)] != classDevice || class == classConf && d.class[g32(b, 4)] != classRoot {
			d.t.Errorf("class %#x under class %#x", class, d.class[g32(b, 4)])
		}
		d.class[h] = class
		p32(b, 8, h)
	case escControl:
		if g32(b, 8) == d.fail {
			p32(b, 28, 0x57)
			return nil
		}
		p32(b, 28, d.control(d.class[g32(b, 4)], g32(b, 8), d.at(b)))
	default:
		return errors.New("no such ioctl")
	}
	return nil
}

func (d *driver) control(class, cmd uint32, p []byte) uint32 {
	want := map[uint32]int{cmdGPUInfo: 32, cmdCapabilities: 6, cmdReport: 12336, cmdCertificate: 9228}[cmd]
	if len(p) != want {
		d.t.Errorf("control %#x with %d bytes, want %d", cmd, len(p), want)
	}
	switch cmd {
	case cmdGPUInfo:
		if g32(p, 0) != 0x500 {
			return 0x1f
		}
		return 0
	case cmdCapabilities:
		copy(p, d.mode[:])
		return 0
	}
	if class != classConf || d.class[g32(p, 0)] != classSubdevice {
		return 0x33
	}
	if cmd == cmdReport {
		d.nonce = bytes.Clone(p[4:36])
		n := copy(p[36:36+8192], "the report")
		p32(p, 8228, max(uint32(n), d.size))
	} else {
		copy(p[4:], "the device's own chain")
		p32(p, 4100, 22)
		p32(p, 9224, uint32(copy(p[4104:9224], "the chain")))
	}
	return 0
}

func TestReport(t *testing.T) {
	d := newDriver(t)
	g, err := open(d)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"a", "b"} { // more than once
		nonce := []byte(strings.Repeat(c, 32))
		rep, chain, err := g.Report(nonce)
		if err != nil || string(rep) != "the report" || chain != "the chain" || !bytes.Equal(d.nonce, nonce) {
			t.Fatalf("%q %q %v, nonce %q", rep, chain, err, d.nonce)
		}
	}
	if _, _, err := g.Report([]byte("short")); err == nil {
		t.Error("a short nonce")
	}
	for i, want := range map[int]string{3: "not in confidential mode", 4: "developer mode", 2: "production"} {
		was := d.mode
		d.mode[i] ^= 1
		if _, _, err := g.Report(make([]byte, 32)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want %q, got %v", want, err)
		}
		d.mode = was
		other := newDriver(t)
		other.mode[i] ^= 1
		if _, err := open(other); err == nil || !strings.Contains(err.Error(), want) || len(other.files) != 0 {
			t.Errorf("open: want %q, got %v", want, err)
		}
	}
	d.size = 8193
	if _, _, err := g.Report(make([]byte, 32)); err == nil {
		t.Error("a report longer than its place")
	}
	d.size = 0
	for _, cmd := range []uint32{cmdReport, cmdCertificate} {
		d.fail = cmd
		if _, _, err := g.Report(make([]byte, 32)); err == nil || !strings.Contains(err.Error(), "0x57") {
			t.Errorf("control %#x refused: %v", cmd, err)
		}
	}
}

func TestOpenClosesAll(t *testing.T) {
	for _, n := range []int{0, 2} {
		d := newDriver(t)
		d.cards = n
		if _, err := open(d); err == nil || !strings.Contains(err.Error(), "exactly one") {
			t.Errorf("%d GPUs: %v", n, err)
		}
		if len(d.files) != 0 || d.mem != nil {
			t.Errorf("%d GPUs: left open: %v", n, d.files)
		}
	}
	d := newDriver(t)
	g, err := open(d)
	if err != nil {
		t.Fatal(err)
	}
	g.Close()
	if len(d.files) != 0 || d.mem != nil {
		t.Errorf("left open: %v", d.files)
	}
}
