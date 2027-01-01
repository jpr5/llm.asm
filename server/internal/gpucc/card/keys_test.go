//go:build linux && amd64

package card

import (
	"bytes"
	"encoding/binary"
	"math/rand"
	"os/exec"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/gpucc/worker"
)

// hopperKeys is what NVIDIA's driver does with the copy channels' keys on
// Hopper, read in its source (conf_compute_key_rotation_gh100.c, 580.196.07 and
// 610.43.02): both channels have one pair of keys; it counts from their buffers
// when second is called; it changes the keys once all have reported idle.
type hopperKeys struct {
	lower, upper uint64
	before       uint64 // what a process that has ended did with these keys
	due          bool
	quiet        bool // the host keeps its word from us
	changes      int
}

func (d *driver) limits() (uint64, uint64) {
	if d.hopper.upper != 0 {
		return d.hopper.lower, d.hopper.upper
	}
	return 23e9, 24e9
}

func (d *driver) copies() (cs []*gpuChannel) {
	for _, c := range d.chans {
		if c.kind == gpucctest.Copy {
			cs = append(cs, c)
		}
	}
	return
}

func (d *driver) say(status uint16) {
	for _, c := range d.copies() {
		if !d.hopper.quiet {
			binary.LittleEndian.PutUint16(c.note[2*16+14:], status)
		}
	}
}

// second is the driver's look at the counts, once a second.
func (d *driver) second() {
	work := [2]uint64{d.hopper.before, d.hopper.before}
	for _, c := range d.copies() {
		for i := range work {
			work[i] += g64(c.counters, 8*i) + g64(c.counters, 16+8*i)/16
		}
	}
	if lower, _ := d.limits(); max(work[0], work[1]) > lower && !d.hopper.due {
		d.hopper.due = true
		d.say(1)
	}
}

func (d *driver) reportIdle(p []byte) uint32 {
	if !driverCounts || len(p) != 520 || p[516] != 1 {
		return 0x1f
	}
	for i := uint32(0); i < g32(p, 0); i++ {
		c := d.channel(g32(p, int(260+4*i)))
		d.idle(c)
		c.off = true
	}
	for _, c := range d.copies() {
		if !c.off || !d.hopper.due {
			return 0
		}
	}
	for _, c := range d.copies() {
		c.bundle, c.side = gpucctest.Bundle(false)
		c.off = false
		clear(c.counters[:gpucc.CountersSize])
	}
	d.hopper.due, d.hopper.before = false, 0
	d.hopper.changes++
	d.say(0)
	return 0
}

func hopper(t *testing.T, lower, upper uint64) (*driver, *Card) {
	t.Helper()
	return opened(t, true, lower, upper)
}

func opened(t *testing.T, counts bool, lower, upper uint64) (*driver, *Card) {
	t.Helper()
	d := fake(t, true)
	d.hopper.lower, d.hopper.upper = lower, upper
	was, wasTake, wasWait := driverCounts, takeCard, rekeying
	driverCounts, rekeying = counts, 50*time.Millisecond
	takeCard = func() (int, error) { return -1, nil }
	t.Cleanup(func() { driverCounts, takeCard, rekeying = was, wasTake, wasWait })
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return d, c
}

// TestDriverCounts: on Hopper the keys change when the driver says so, whether
// data is on its way, a token is, or nothing; the driver knows how much every
// key has done; and what went over is right before and after.
func TestDriverCounts(t *testing.T) {
	const n = 1 << 20
	d, c := hopper(t, 3*n/16, 30*n/16)
	va, err := c.Alloc(n)
	if err != nil {
		t.Fatal(err)
	}
	b, out := make([]byte, n), make([]byte, n)
	rnd := rand.New(rand.NewSource(2))
	trip := func() {
		t.Helper()
		rnd.Read(b)
		if err := c.Send(va, b); err != nil {
			t.Fatal(err)
		}
		if err := c.Fetch(out, va); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(b, out) {
			t.Fatal("what came back is not what was sent")
		}
	}
	changed := func(want int, when string) {
		t.Helper()
		if d.hopper.changes != want || c.NewKeys() != want {
			t.Fatalf("%s: the driver changed the keys %d times, we took new ones %d times, not %d", when, d.hopper.changes, c.NewKeys(), want)
		}
	}
	for i := 0; i < 2; i++ {
		trip()
		d.second()
	}
	trip()
	changed(0, "before the limit")
	trip()
	d.second()
	trip()
	changed(1, "with data on its way")

	d.hopper.before = 1 << 30 // an earlier process's, which the driver adds up at some moment of its own
	d.second()
	if err := c.disarm(); err != nil {
		t.Fatal(err)
	}
	around := struct{ worker.GPU }{c} // whatever stands around the card
	if ended, err := c.Run(around, exec.Command("sleep", "0.8")); ended != nil || err != nil {
		t.Fatal(ended, err)
	}
	changed(2, "while the engine asks for nothing")
	trip()

	// a token by the fixed schedule, whose work here is none: the state block comes back as it went
	done := va + n - worker.Align
	var work gpucc.Stream
	work.Release(done, 1)
	if err := c.Arm(work.B, va, 64, done); err != nil {
		t.Fatal(err)
	}
	turn := func() {
		t.Helper()
		b := make([]byte, 64)
		rnd.Read(b)
		got := bytes.Clone(b)
		if did, err := c.Turn(got); err != nil || !did {
			t.Fatal(did, err)
		}
		if !bytes.Equal(got, b) {
			t.Fatal("another state came back")
		}
	}
	turn()
	d.hopper.before = 1 << 30
	d.second()
	for i := 0; i < 5; i++ {
		turn()
	}
	changed(3, "between two tokens")
	if !c.armed {
		t.Error("the schedule was given up")
	}
	trip()
}

// TestDriverNotHeard: a host that keeps the driver's word from us, or puts one
// there that isn't the driver's, ends the session, and no key does more than it
// may.
func TestDriverNotHeard(t *testing.T) {
	const n = 1 << 20
	t.Run("kept", func(t *testing.T) {
		d, c := hopper(t, 2*n/16, 4*n/16)
		d.hopper.quiet = true
		va, err := c.Alloc(n)
		for i := 0; i < 12 && err == nil; i++ {
			if err = c.Send(va, make([]byte, n)); err == nil {
				if err = c.flush(); err == nil {
					err = c.rotate()
				}
			}
			d.second()
		}
		if err == nil || !strings.Contains(err.Error(), "all that they may") {
			t.Error(err)
		}
	})
	t.Run("made up", func(t *testing.T) {
		d, c := hopper(t, 1<<30, 1<<31)
		d.say(1)
		start := time.Now()
		if _, err := c.Run(c, exec.Command("sleep", "20")); err == nil || !strings.Contains(err.Error(), "0x7d") || time.Since(start) > 10*time.Second {
			t.Error(err, time.Since(start))
		}
	})
}

// TestProbeDriverCounts: the probe where the driver counts: every channel has a
// count buffer, and nothing asks for new keys before the driver does.
func TestProbeDriverCounts(t *testing.T) {
	was := driverCounts
	driverCounts = true
	defer func() { driverCounts = was }()
	fake(t, true)
	p := &probe{}
	if err := p.run(options{rounds: 100, turns: 200, rotate: 2, bell: "gpu"}); err != nil {
		t.Fatal(err)
	}
	p.r.close(nil)
}

// TestMove: the test that a card gets, with limits of a few MiB: on Blackwell's way and on Hopper's.
func TestMove(t *testing.T) {
	for _, way := range []string{"Blackwell", "Hopper"} {
		t.Run(way, func(t *testing.T) {
			d, c := opened(t, way == "Hopper", 100<<20/16, 300<<20/16) // the limit that Blackwell's client goes by, too
			if driverCounts {                                          // the driver's look, once in every 40 MiB
				rung := 0
				was := ring
				ring = func(r *rm, token uint32) {
					was(r, token)
					if token == c.p.a.token {
						if rung++; rung%20 == 0 {
							d.second()
						}
					}
				}
			}
			var heard []uint64
			if err := c.Move(512<<20, func(moved uint64, changes int) { heard = append(heard, moved>>20) }); err != nil {
				t.Fatal(err)
			}
			if len(heard) < 3 || len(heard) > 5 || heard[0] < 100 || heard[0] > 200 {
				t.Errorf("new keys after %v MiB", heard)
			}
		})
	}
}
