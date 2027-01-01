//go:build linux && amd64

package card

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// driver is NVIDIA's driver and a card behind it, as far as the probe uses
// them: objects, mappings, channels, keys. The card is gpucctest's.
type driver struct {
	t       *testing.T
	card    *gpucctest.Card
	next    uint32
	objects map[uint32]*object
	files   map[int]*object
	maps    []mapping
	chans   []*gpuChannel
	bell    bool              // whether the doorbells can be mapped for the GPU
	launch  func(desc uint64) // of an engine's; the probe's own is played here
	compute func(pb []byte)   // sees what the compute channel is about to run
	others  []uint32          // processes with work on the card
	freed   []uint32
	reset   uint32
	noKeys  bool // refuses to change them
	two     bool // two GPUs in the machine
	full    bool // the clocks are held at their maximum
	noClock bool // refuses to
	hopper  hopperKeys
}

type object struct {
	class            uint32
	mem              []byte
	shared, notifier bool
	engine           uint32
	on               *bool
}

type mapping struct {
	va uint64
	o  *object
}

type gpuChannel struct {
	h, token uint32
	kind     gpucctest.Kind
	group    *object
	queue    uint64
	userd    []byte
	n        uint32
	get, put uint32
	fetched  [][]byte // pushbuffers read ahead, as the card does
	side     *gpucctest.Side
	bundle   []byte
	counters []byte
	note     []byte
	off      bool // reported idle, for new keys
}

func raw(p uint64, n int) []byte {
	return unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&p))), n)
}

func (d *driver) at(va uint64, n int) ([]byte, bool) {
	for _, m := range d.maps {
		if va >= m.va && va+uint64(n) <= m.va+uint64(len(m.o.mem)) {
			return m.o.mem[va-m.va:][:n], m.o.shared
		}
	}
	d.t.Fatalf("GPU address %#x (%d bytes) is not mapped", va, n)
	return nil, false
}

func (d *driver) channel(h uint32) *gpuChannel {
	for _, c := range d.chans {
		if c.h == h {
			return c
		}
	}
	d.t.Fatalf("no channel %d", h)
	return nil
}

func (d *driver) ioctl(fd int, req uint32, b []byte) error {
	switch req {
	case escCardInfo:
		b[72], b[72+16], b[72+56] = 1, 9, 3
		if d.two {
			b[2*72], b[2*72+16], b[2*72+56] = 1, 10, 4
		}
	case escRegister, uvmInit, uvmMMInit, uvmRegGPU, uvmRegSpace, uvmRegChan, uvmExtRange:
	case uvmUnregChan:
		*d.channel(g32(b, 4)).group.on = false
	case escAlloc:
		d.next++
		p32(b, 8, d.next)
		p32(b, 28, d.alloc(d.next, g32(b, 4), g32(b, 12), raw(g64(b, 16), int(g32(b, 24)))))
	case escMap:
		d.files[int(g32(b, 48))] = d.objects[g32(b, 8)]
	case uvmMapExt:
		o := d.objects[g32(b, 9256)]
		if o.class == 0xc661 && !d.bell {
			p32(b, 9260, 0x56)
			return nil
		}
		d.maps = append(d.maps, mapping{g64(b, 0), o})
	case escFree:
		d.freed = append(d.freed, g32(b, 8))
	case escControl:
		p32(b, 28, d.control(g32(b, 4), g32(b, 8), raw(g64(b, 16), int(g32(b, 24)))))
	default:
		d.t.Fatalf("ioctl %#x", req)
	}
	return nil
}

func (d *driver) alloc(h, parent, class uint32, p []byte) uint32 {
	o := &object{class: class}
	d.objects[h] = o
	switch class {
	case 0x3e, 0x40:
		o.mem = make([]byte, g64(p, 64))
		o.shared = class == 0x3e && g32(p, 28)>>25&3 == 2
		o.notifier = class == 0x3e && g32(p, 4) == 13
	case 0xc461, 0xc661:
		o.mem = make([]byte, 1<<16)
	case 0xa06c:
		o.engine, o.on = g32(p, 12), new(bool)
	case 0xc56f:
		g := d.objects[parent]
		c := &gpuChannel{h: h, token: 0x100 + h, group: g, queue: g64(p, 8), n: g32(p, 16),
			userd: d.objects[g32(p, 32)].mem[g64(p, 64):][:512], note: d.objects[g32(p, 0)].mem}
		c.kind = gpucctest.Copy
		switch g.engine {
		case engSec2:
			c.kind = gpucctest.Security
		case engGraphics:
			c.kind = gpucctest.Compute
		}
		if d.objects[g32(p, 32)].shared != (c.kind == gpucctest.Security) || (g32(p, 20)&4 != 0) != (c.kind != gpucctest.Compute) {
			return 0x1f
		}
		if c.kind != gpucctest.Compute {
			c.bundle, c.side = gpucctest.Bundle(c.kind == gpucctest.Security)
		}
		d.chans = append(d.chans, c)
	}
	return 0
}

func (d *driver) idle(c *gpuChannel) {
	if c.get != c.put {
		d.t.Fatal("keys or IVs changed under a channel that runs")
	}
}

func (d *driver) control(h, cmd uint32, p []byte) uint32 {
	switch cmd {
	case 0x205, 0x2080014a:
	case 0x2080200a:
		if len(p) != 8 || g32(p, 0) != 2 || g32(p, 4) != ^uint32(0) {
			return 0x1f
		}
		if d.noClock {
			return 0x56
		}
		d.full = true
	case 0x20802a03:
		if p32At := g32(p, 0); p32At == engCopy0+4 {
			p[4], p[5] = 0xe4, 7
		}
	case 0x2080018d:
		p32(p, 8, uint32(len(d.others)))
		for i, pid := range d.others {
			p32(p, 12+4*i, pid)
		}
	case 0x20801201:
		l := raw(g64(p, 8), 16)
		p32(l, 4, 40)
		p32(l, 12, 2)
	case 0x20801301:
		if l := raw(g64(p, 8), 8); g32(l, 0) == 0x16 {
			p32(l, 4, 97<<20) // KiB
		}
	case 0xa06c0101:
		if !d.full && !d.noClock {
			d.t.Error("work for the card before its clocks are up")
		}
		*d.objects[h].on = p[0] == 1
	case 0xc36f0108:
		p32(p, 0, d.channel(h).token)
	case 0xc56f010b:
		c := d.channel(h)
		if o := g32(p, 124); o != 0 {
			if c.counters = d.objects[o].mem; d.objects[o].shared {
				d.t.Error("the count buffer is in shared memory")
			}
			if d.objects[o].notifier { // the driver has it mapped already
				return 0x40
			}
		}
		if driverCounts {
			if c.counters == nil { // the driver goes on, with failed assertions in its log, and can't count
				d.t.Error("a channel without a count buffer")
			}
			if c.off || c.kind == gpucctest.Copy && d.hopper.due {
				return uint32(changing)
			}
		} else if (c.counters != nil) != (c.kind == gpucctest.Security) {
			d.t.Error("the security engine's channel, and no other, needs a count buffer")
		}
		clear(c.counters[:min(32, len(c.counters))])
		copy(p, c.bundle)
		lower, upper := d.limits()
		p64(p, 128, lower)
		p64(p, 136, upper)
	case 0xc56f010c:
		c := d.channel(h)
		d.idle(c)
		c.side.NewIV(p[4:], g32(p, 0) == 0)
	case 0x2080111a:
		return d.reportIdle(p)
	case 0x2080111c:
		if driverCounts {
			return 0x1b // for the kernel's own channels alone
		}
		if d.noKeys {
			return 0x56
		}
		if len(p) != 520 || p[516] != 1 {
			return 0x1f
		}
		for i := uint32(0); i < g32(p, 0); i++ {
			c := d.channel(g32(p, int(260+4*i)))
			d.idle(c)
			c.bundle, c.side = gpucctest.Bundle(c.kind == gpucctest.Security)
		}
	case 0x906f0102:
		d.reset = h
	default:
		d.t.Fatalf("control %#x", cmd)
	}
	return 0
}

// ring is a doorbell: the channel sees its queue's new end, and everything
// runs that can.
func (d *driver) ring(_ *rm, token uint32) {
	d.card.Rung = append(d.card.Rung, token)
	for busy := true; busy && d.card.Refused == ""; {
		for len(d.card.Rung) > 0 {
			for _, c := range d.chans {
				if c.token == d.card.Rung[0] {
					// The card reads the entries up to the new end, and their
					// pushbuffers, at once: before any of them has run, and
					// whatever a semaphore in one of them waits for.
					for at := (c.get + uint32(len(c.fetched))) % c.n; at != g32(c.userd, 0x8c); at = (at + 1) % c.n {
						q, s1 := d.at(c.queue+8*uint64(at), 8)
						e := g64(q, 0)
						pb, s2 := d.at(e&(1<<40-1), int(e>>42)*4)
						if s1 != (c.kind == gpucctest.Security) || s2 != s1 {
							d.t.Fatalf("a queue or pushbuffer in the wrong memory, channel kind %d", c.kind)
						}
						c.fetched = append(c.fetched, append([]byte(nil), pb...))
					}
					c.put = g32(c.userd, 0x8c)
				}
			}
			d.card.Rung = d.card.Rung[1:]
		}
		busy = false
		for _, c := range d.chans {
			if c.get == c.put || !*c.group.on {
				continue
			}
			pb := c.fetched[0]
			if d.compute != nil && c.kind == gpucctest.Compute {
				d.compute(pb)
			}
			if !d.card.Run(pb, c.kind, c.side) {
				continue
			}
			if d.card.Refused != "" {
				p32(c.note, 8, 60)
				return
			}
			c.get, busy, c.fetched = (c.get+1)%c.n, true, c.fetched[1:]
		}
	}
}

func fake(t *testing.T, bell bool) *driver {
	d := &driver{t: t, objects: map[uint32]*object{}, files: map[int]*object{}, bell: bell}
	d.card = &gpucctest.Card{Mem: d.at, Bell: bellVA + 0x90, Fatal: t.Fatalf, Launch: func(desc uint64) {
		if desc != pageVA+pLaunch {
			if d.launch == nil {
				t.Fatalf("launch of %#x", desc)
			}
			d.launch(desc)
			return
		}
		pg, _ := d.at(pageVA, pageN)
		out, _ := d.at(g64(pg, pArgs), 1024)
		for i := uint32(0); i < 256; i++ {
			p32(out, int(4*i), 3*i+g32(pg, pArgs+8))
		}
		p64(pg, pSem, 1)
	}}
	fd := 100
	was := []any{ioctl, openFile, mapFile, closeFile, ring, patience}
	ioctl, ring, patience = d.ioctl, d.ring, 20*time.Millisecond
	openFile = func(string) (int, error) { fd++; return fd, nil }
	mapFile = func(fd, n int) ([]byte, error) { return d.files[fd].mem[:n:n], nil }
	closeFile = func(int) error { return nil }
	t.Cleanup(func() {
		ioctl, openFile, mapFile = was[0].(func(int, uint32, []byte) error), was[1].(func(string) (int, error)), was[2].(func(int, int) ([]byte, error))
		closeFile, ring, patience = was[3].(func(int) error), was[4].(func(*rm, uint32)), was[5].(time.Duration)
	})
	return d
}

// The whole probe, more turns than the queues are long.
func TestProbe(t *testing.T) {
	for _, bell := range []bool{true, false} {
		fake(t, bell)
		p := &probe{}
		if err := p.run(options{rounds: 600, turns: 1200, rotate: 2, bell: "gpu", secKey: true, again: 2, idle: time.Millisecond}); err != nil {
			t.Fatal(err)
		}
		if (p.turn.Doorbell != 0) != bell {
			t.Error("who rings")
		}
		p.r.close(nil)
	}
}

// The clocks are up before the card's first work (the driver above looks), and
// a driver that doesn't raise them is told of, not a reason to end.
func TestClocks(t *testing.T) {
	for _, refuses := range []bool{false, true} {
		d := fake(t, true)
		d.noClock = refuses
		var said strings.Builder
		was := ok
		ok = func(f string, a ...any) { fmt.Fprintf(&said, f+"\n", a...) }
		p := &probe{alone: true}
		err := p.open()
		ok = was
		if err != nil {
			t.Fatal(err)
		}
		p.r.close(nil)
		if d.full == refuses || strings.Contains(said.String(), "clocks can't be held") != refuses {
			t.Errorf("refuses %v: full %v, %q", refuses, d.full, said.String())
		}
	}
}

// A refused message ends the run as what it is, and the channel that failed
// is reset and given back first.
func TestRefused(t *testing.T) {
	for _, engine := range []string{"copy", "security"} {
		d := fake(t, true)
		p := &probe{}
		err := p.run(options{rounds: 1, turns: 1, bell: "gpu", tamper: engine})
		var ref *refusal
		if !errors.As(err, &ref) || d.card.Refused != "tag" || !strings.Contains(err.Error(), "error 60") {
			t.Fatalf("%s: %v", engine, err)
		}
		p.r.close(ref.c)
		if d.reset != ref.c.h || d.freed[0] != ref.c.h || len(d.freed) != 5 {
			t.Errorf("%s: reset %d, freed %v", engine, d.reset, d.freed)
		}
	}
}

// TestMain: with GPUCC_CHILD set this binary is the probe's child, played.
func TestMain(m *testing.M) {
	if os.Getenv(hostChild) != "" {
		playInner()
	}
	if os.Getenv("GPUCC_CHILD") == "" {
		os.Exit(m.Run())
	}
	fmt.Println("ok  a line")
	switch os.Getenv("GPUCC_PLAY") {
	case "pass":
		fmt.Println("end PASS")
	case "stuck": // refused, and the driver holds the process
		fmt.Println("end REFUSED why")
		time.Sleep(time.Minute)
	case "silent":
		time.Sleep(time.Minute)
	case "crash":
		syscall.Kill(os.Getpid(), syscall.SIGKILL)
		time.Sleep(time.Minute)
	}
	os.Exit(0)
}

func TestSupervise(t *testing.T) {
	var left []*os.Process
	defer func() {
		for _, p := range left {
			p.Kill()
		}
	}()
	kill := func(p *os.Process) { p.Kill() }
	keep := func(p *os.Process) { left = append(left, p) }
	for _, x := range []struct {
		play string
		kill func(*os.Process)
		code int
		says string
	}{
		{"pass", kill, 0, "\nPASS\n"},
		{"stuck", kill, exitLost, "\nREFUSED why\n"},
		{"stuck", keep, exitLost, "ends when it does. The card needs a reset."},
		{"silent", kill, exitLost, "REFUSED no word for"},
		{"silent", keep, exitLost, "The card needs a reset."},
		{"crash", kill, exitFail, "FAIL signal"},
	} {
		t.Setenv("GPUCC_PLAY", x.play)
		r, w, _ := os.Pipe()
		was, wasErr := os.Stdout, os.Stderr
		os.Stdout, os.Stderr = w, w
		at := time.Now()
		code := superviseWith(2*time.Second, 2*time.Second, x.kill)
		took := time.Since(at)
		os.Stdout, os.Stderr = was, wasErr
		w.Close()
		r.SetReadDeadline(time.Now().Add(time.Second)) // a child that is left must not hold it
		out, err := io.ReadAll(r)
		if err != nil {
			t.Errorf("%s: the caller's output is still open: %v", x.play, err)
		}
		if code != x.code || !strings.Contains(string(out), x.says) || took > 6*time.Second {
			t.Errorf("%s: code %d after %v, %q", x.play, code, took, out)
		}
	}
}
