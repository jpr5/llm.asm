//go:build linux && amd64

package worker

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"
)

// instant is a card that is done at once: what is left is the handover.
type instant struct {
	t    *testing.T
	next uint64
	seen uint64
	sent int
}

func (g *instant) Alloc(n uint64) (uint64, error) {
	va := 0x4000000000 + g.next
	g.next += (n + 2<<20 - 1) &^ (2<<20 - 1)
	return va, nil
}
func (g *instant) Send(_ uint64, b []byte) error {
	if g.sent++; g.sent%2 == 1 { // the token; then the pushbuffer
		g.seen = binary.LittleEndian.Uint64(b)
	}
	return nil
}
func (g *instant) Fetch([]byte, uint64) error            { return nil }
func (g *instant) Copy(uint64, uint64, uint64) error     { return nil }
func (g *instant) Arm([]byte, uint64, int, uint64) error { return nil }
func (g *instant) Turn([]byte) (bool, error)             { return true, nil }
func (g *instant) Submit(uint64, int) error              { return nil }
func (g *instant) Wait(_, v uint64, _ []Back) error {
	if g.seen != v {
		g.t.Errorf("token %d: the server saw %d", v, g.seen)
	}
	return nil
}

// build assembles programs of gpu/bm/cc; without nasm and ld the test is
// skipped.
func build(t testing.TB, name string, files ...string) string {
	for _, p := range []string{"nasm", "ld"} {
		if _, err := exec.LookPath(p); err != nil {
			t.Skip("no " + p)
		}
	}
	dir, args := t.TempDir(), []string{"-static", "-nostdlib", "-z", "noexecstack", "-o"}
	out := filepath.Join(dir, name)
	args = append(args, out)
	for _, f := range files {
		o := filepath.Join(dir, f+".o")
		if b, err := exec.Command("nasm", "-Werror", "-f", "elf64", "-o", o, "../../../../gpu/bm/cc/"+f+".asm").CombinedOutput(); err != nil {
			t.Fatalf("%s: %v\n%s", f, err, b)
		}
		args = append(args, o)
	}
	if b, err := exec.Command("ld", args...).CombinedOutput(); err != nil {
		t.Fatalf("ld: %v\n%s", err, b)
	}
	return out
}

// TestHandover: every token arrives, and what two calls cost (-v).
func TestHandover(t *testing.T) {
	prog := build(t, "handover", "handover", "client")
	for _, c := range []struct {
		what          string
		tokens, pause int
	}{{"back to back", 100000, 0}, {"with work of the engine's between", 2000, 20000}, {"after the server has gone to sleep", 100, 2000000}} {
		b, err := NewBlock(1<<20, 1, 0)
		if err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(prog, strconv.Itoa(c.tokens), strconv.Itoa(c.pause))
		cmd.ExtraFiles, cmd.Stderr = []*os.File{b.File}, os.Stderr
		g := &timed{instant: &instant{t: t}}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()
		var ended error
		runtime.LockOSThread()
		err = b.Serve(g, func() bool {
			select {
			case ended = <-done:
				return true
			default:
				return false
			}
		})
		runtime.UnlockOSThread()
		if err != nil || ended != nil || g.seen != uint64(c.tokens) {
			t.Fatalf("%s: %v, %v, last token %d", c.what, err, ended, g.seen)
		}
		if c.pause == 0 {
			t.Logf("%s: %d tokens, %.2f us each", c.what, c.tokens, float64(g.last.Sub(g.first).Nanoseconds())/1000/float64(c.tokens-1))
		} else {
			slices.Sort(g.turn)
			at := func(q float64) time.Duration { return g.turn[int(q*float64(len(g.turn)-1))] }
			t.Logf("%s: %d tokens, from a token's submit to its wait: median %v, 99%% within %v, worst %v", c.what, c.tokens, at(0.5), at(0.99), at(1))
		}
		b.Close()
	}
}

type timed struct {
	*instant
	first, last, submitted time.Time
	turn                   []time.Duration
}

func (g *timed) Submit(uint64, int) error {
	g.submitted = time.Now()
	if g.first.IsZero() {
		g.first = g.submitted
	}
	return nil
}
func (g *timed) Wait(va, v uint64, back []Back) error {
	g.last = time.Now()
	g.turn = append(g.turn, g.last.Sub(g.submitted))
	return g.instant.Wait(va, v, back)
}

type sent struct {
	instant
	got []Range
}

func (g *sent) Send(va uint64, b []byte) error {
	g.got = append(g.got, Range{va, uint64(len(b))})
	return nil
}

// TestRanges: what is sent are whole blocks around what the engine named, and
// nothing that it does not have.
func TestRanges(t *testing.T) {
	b, err := NewBlock(1<<20, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	g := &sent{instant: instant{t: t}}
	va, _, err := b.one(g, opAlloc, [3]uint64{8192, 11})
	if err != nil {
		t.Fatal(err)
	}
	alone, _, _ := b.one(g, opAlloc, [3]uint64{8192, 0})
	name := func(va, n uint64) error {
		*b.u32(bNSend), *b.u64(bSend), *b.u64(bSend + 8) = 1, va, n
		_, _, err := b.one(g, opSend, [3]uint64{})
		return err
	}
	if err := name(va+68, 8); err != nil || g.got[0] != (Range{va + 64, 32}) {
		t.Errorf("%v, %#x", err, g.got)
	}
	if err := name(va+30, 40); err != nil || g.got[1] != (Range{va, 96}) {
		t.Errorf("%v, %#x", err, g.got)
	}
	for _, bad := range []Range{{va + 8190, 4}, {va - 4, 8}, {alone, 32}, {va, 1 << 63}, {^uint64(0) - 3, 8}} {
		if name(bad.VA, bad.N) == nil {
			t.Errorf("%#x: taken", bad)
		}
	}
	if len(g.got) != 2 {
		t.Errorf("%#x", g.got)
	}
	for _, a := range [][3]uint64{{0, 11}, {1 << 41, 0}, {2 << 20, 11}} {
		if _, _, err := b.one(g, opAlloc, a); err == nil {
			t.Errorf("an allocation of %d: given", a[0])
		}
	}
	for op, a := range map[uint32][3]uint64{opSubmit: {alone, 8}, opWait: {alone, 1}, opBack: {alone, 32}, opArm: {va, 8, va}, 99: {}} {
		if _, _, err := b.one(g, op, a); err == nil {
			t.Errorf("call %d on what the engine does not have: done", op)
		}
	}
}
