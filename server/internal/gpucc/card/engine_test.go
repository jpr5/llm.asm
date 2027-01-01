//go:build linux && amd64

package card

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/gpucc/worker"
)

// These tests run TIE's GPU engine, the program itself, against the model of
// a card in confidential mode, and hold it against the same engine as it is
// today: linked with scripts/gpu/trace's recorder, which writes down every
// launch and every byte that the engine puts where the GPU reads it. `make
// test-gpu-cc` builds both and small models; without them the tests skip.
const top = "../../../../"

func built(t *testing.T, name string) string {
	if raced {
		t.Skip("too much memory under the race detector")
	}
	p, _ := filepath.Abs(filepath.Join(top, name))
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no %s: make test-gpu-cc", name)
	}
	return p
}

// trace is what the recorder wrote, read as it goes.
type trace struct {
	t    *testing.T
	b    []byte
	mem  []area // every allocation as the GPU would see it
	push []byte // the last submit's
	run  []launch
}

type area struct {
	va uint64
	b  []byte
}

type launch struct {
	va   uint64
	slot []byte // descriptor (v3) and constants, 1 KiB
}

func (r *trace) take(n int) []byte {
	b := r.b[:n]
	r.b = r.b[n:]
	return b
}

func (r *trace) at(va uint64, n int) []byte {
	for _, a := range r.mem {
		if va >= a.va && va-a.va+uint64(n) <= uint64(len(a.b)) {
			return a.b[va-a.va:][:n]
		}
	}
	r.t.Fatalf("the recorder wrote to %#x, which was not allocated", va)
	return nil
}

// next goes on to the next submit that launches something; false at the end.
func (r *trace) next() bool {
	r.push, r.run = nil, nil
	for len(r.b) > 0 {
		k := r.b[0]
		if k != 'L' && len(r.run) > 0 {
			return true
		}
		if k == 'L' {
			l := launch{va: g64(r.take(16), 8)}
			l.slot = r.take(1024)
			r.run = append(r.run, l)
			continue
		}
		h := r.take(32)
		x, y := g64(h, 8), int(g64(h, 16))
		switch k {
		case 'A':
			r.mem = append(r.mem, area{x, make([]byte, y)})
		case 'D', 'H':
			copy(r.at(x, y), r.take((y + 7) &^ 7)[:y])
		case 'S':
			r.push = r.take(4 * int(x))
		case 'W':
		default:
			r.t.Fatalf("record %q", k)
		}
	}
	return len(r.run) > 0
}

const slotN, v5 = 2048, 1024

// chain follows the launch descriptors in protected memory (v5: qmd_v5_table).
func chain(d *driver, desc uint64) (slots [][]byte) {
	for {
		q, shared := d.at(desc-v5, slotN)
		if shared {
			d.t.Fatal("a launch descriptor in shared memory")
		}
		slots = append(slots, q)
		if q[v5+42]&1 == 0 {
			return
		}
		if next := uint64(g32(q, v5+48)) << 8; next != desc+slotN {
			d.t.Fatalf("the chain goes from %#x to %#x", desc, next)
		}
		desc += slotN
	}
}

// release does what the last launch of a chain does at its end, and for each one what gpucctest.Written says.
func release(d *driver, slots [][]byte) {
	for _, s := range slots {
		gpucctest.Written(s[v5:], func(va uint64, n int) []byte {
			for _, m := range d.maps {
				if all := uint64(len(m.o.mem)); va >= m.va && va-m.va < all && uint64(n) <= all-(va-m.va) {
					return m.o.mem[va-m.va:][:n]
				}
			}
			return nil
		})
	}
	q := slots[len(slots)-1][v5:]
	w, _ := d.at(uint64(g32(q, 60))|uint64(q[64])<<32, 8)
	copy(w, q[68:76])
}

type run struct {
	d     *driver
	c     *Card
	b     *worker.Block
	out   string
	err   error // Serve's
	ended error // the engine's
}

// engine runs the program with args on a card of the model's.
func engine(t *testing.T, bell bool, prepare func(*run), args ...string) *run {
	return program(t, "build/gpu/ops_sm120/tieops", bell, prepare, args...)
}

// program does it with a program of one's own.
func program(t *testing.T, path string, bell bool, prepare func(*run), args ...string) *run {
	prog := built(t, path)
	r := &run{d: fake(t, bell)}
	was, wasOK, wasLong := takeCard, ok, LaunchPatience
	takeCard, LaunchPatience = func() (int, error) { return -1, nil }, 5*time.Second
	defer func() { takeCard, ok, LaunchPatience = was, wasOK, wasLong }()
	var err error
	if r.c, err = Open(t.Logf); err != nil {
		t.Fatal(err)
	}
	if r.c.SMs() != 80 {
		t.Errorf("%d shader units", r.c.SMs())
	}
	if r.b, err = worker.NewBlock(64<<20, r.c.SMs(), r.c.Free()); err != nil {
		t.Fatal(err)
	}
	defer r.b.Close()
	prepare(r)
	cmd := exec.Command(prog, args...)
	cmd.Dir, cmd.ExtraFiles = t.TempDir(), []*os.File{r.b.File}
	cmd.Env = append(os.Environ(), "TIE_CC_FD=3", "TIE_CHUNK=200")
	var out bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &out
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	gone := false
	r.err = r.b.Serve(r.c, func() bool {
		select {
		case r.ended = <-done:
			gone = true
		default:
		}
		return gone
	})
	if !gone {
		r.ended = <-done
	}
	r.out = out.String()
	r.c.Close()
	return r
}

func ids(t *testing.T, s string) string {
	p := filepath.Join(t.TempDir(), "ids")
	if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func tokens(out string) string {
	if strings.Contains(out, "AGAIN ") { // a line for each prompt, and how long it took, which is another's
		return strings.Join(strings.Split(regexp.MustCompile(`again: read \d+ tokens us \d+\n`).ReplaceAllString(out[strings.Index(out, "AGAIN "):], ""), "\n"), " ")
	}
	_, s, _ := strings.Cut(out, "GEN_TOKENS:")
	s, _, _ = strings.Cut(s, "\n")
	return s
}

// TestSameMemory is the gate: before every launch the card's protected memory
// holds, byte for byte, what today's engine would have put there.
func TestSameMemory(t *testing.T) {
	rec := built(t, "build/gpu/ops_sm120/trace")
	long := strings.TrimSpace(strings.Repeat("7 21 300 42 5 ", 90)) // 450 ids: three chunks, each in two parts
	for _, c := range []struct {
		model string
		args  []string // of the engine's harness (gpu/bm/linux/main.asm)
		env   string   // settings, a space between two
	}{
		{"synth-g4-mix", []string{"ids", ids(t, "1 5 9 200 77"), "12"}, ""},
		{"synth-g4-mix", []string{"ids", ids(t, long), "6"}, ""},
		{"synth-u3-q6k", []string{"ids", ids(t, "3 1 4 1 5"), "4"}, ""},
		{"synth-q3-q4km", []string{"ids", ids(t, "3 1 4 1 5"), "6"}, ""},
		// prompts between tokens, and more tokens than the queues are long
		{"synth-g4-mix", []string{"bench", "250", "150", "5"}, ""},
		{"synth-q3-q4km", []string{"bench", "30", "20", "3"}, ""},
		// what else the CPU writes for a pass: a position's angles, a new sequence's zeros, a prompt that goes on from one before it, and
		// Qwen4's rows of a table that stays in the computer's memory.  (Blackwell's kernels run no other family that differs in this)
		{"synth-q35-g4", []string{"ids", ids(t, "1 5 9 200 77"), "12"}, ""},
		{"synth-q35-g4", []string{"ids", ids(t, long), "6"}, "TIE_EXACT=1"},
		{"synth-q35-g4", []string{"score", ids(t, "1 5 9 200 77 3 1 4 1"), "3", "1", "1"}, "TIE_DUMP_LOGITS=/dev/null"},
		{"synth-q35moe-f4", []string{"ids", ids(t, long), "8"}, ""},
		{"synth-ll-g4", []string{"again", ids(t, long), "5", ids(t, long+" 8 9 10"), "5"}, ""},
		{"qwen4-ud", []string{"ids", ids(t, "1 5 9 200 77 3 1 4 1"), "8"}, "TIE_EXACT=t TIE_LANES=0"}, // (rows under test have lanes, but not here)
	} {
		t.Run(c.model+" "+c.args[0]+" "+c.env, func(t *testing.T) {
			for _, e := range strings.Fields(c.env) {
				name, value, _ := strings.Cut(e, "=")
				t.Setenv(name, value)
			}
			if _, err := os.Stat(filepath.Join(top, "build/gguf", c.model+".gguf.ple")); err == nil {
				t.Setenv("TIE_PLE_PATH", built(t, "build/gguf/"+c.model+".gguf.ple"))
			}
			model := built(t, "build/gguf/"+c.model+".gguf")
			args := append([]string{model}, c.args...)
			cmd := exec.Command(rec, args...)
			cmd.Dir, cmd.Env = t.TempDir(), append(os.Environ(), "TIE_CHUNK=200")
			want, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("today's engine: %v\n%s", err, want)
			}
			b, err := os.ReadFile(cmd.Dir + "/trace.bin")
			if err != nil {
				t.Fatal(err)
			}
			tr, submits, launches, bad := &trace{t: t, b: b}, 0, 0, 0
			differ := func(format string, a ...any) {
				if bad++; bad < 10 {
					t.Errorf("%s, submit %d: "+format, append([]any{c.model, submits}, a...)...)
				}
			}
			var push, secret []byte
			r := engine(t, true, func(r *run) {
				r.d.compute = func(pb []byte) { push = append(push[:0], pb...) }
				r.d.launch = func(desc uint64) {
					submits++
					if !tr.next() {
						t.Fatal("more launches than today's engine makes")
					}
					if !bytes.Equal(push, tr.push) {
						differ("the pushbuffer is % x, not % x", push, tr.push)
					}
					slots := chain(r.d, desc)
					launches += len(slots)
					if len(slots) != len(tr.run) || desc-v5 != tr.run[0].va {
						differ("%d launches at %#x, not %d at %#x", len(slots), desc-v5, len(tr.run), tr.run[0].va)
						return
					}
					for i, s := range slots {
						if !bytes.Equal(s[:v5], tr.run[i].slot) {
							at := 0
							for s[at] == tr.run[i].slot[at] {
								at++
							}
							differ("launch %d differs from today's, at %#x: % x, not % x", i, at, s[at&^3:][:8], tr.run[i].slot[at&^3:][:8])
						}
						if h := r.b.Host(tr.run[i].va, slotN); h == nil || !bytes.Equal(s, h) {
							differ("launch %d is not what the engine wrote", i)
						}
					}
					for i, a := range tr.mem {
						if i < 3 {
							continue // staging; semaphores and pushbuffers; the slots
						}
						got, _ := r.d.at(a.va, len(a.b))
						if !bytes.Equal(got, a.b) {
							at := 0
							for got[at] == a.b[at] {
								at++
							}
							differ("allocation %d, %#x, %d bytes, differs from byte %d on", i, a.va, len(a.b), at)
						}
						if secret == nil && len(a.b) > 1<<20 && !bytes.Equal(a.b[4096:4128], make([]byte, 32)) {
							secret = bytes.Clone(a.b[4096:4128])
						}
					}
					release(r.d, slots)
				}
			}, args...)
			if r.err != nil || r.ended != nil {
				t.Fatalf("%s: %v, %v\n%s", c.model, r.err, r.ended, r.out)
			}
			if tr.next() {
				t.Errorf("%s: today's engine makes more launches", c.model)
			}
			if (tokens(r.out) == "") == (c.args[0] == "ids" || c.args[0] == "again") || tokens(r.out) != tokens(string(want)) {
				t.Errorf("%s: tokens %q, today's %q", c.model, tokens(r.out), tokens(string(want)))
			}
			if r.c.short == 0 {
				t.Errorf("%s: no token went the short way", c.model)
			}
			if secret == nil || bytes.Contains(r.c.p.m, secret) {
				t.Errorf("%s: weights in the clear in shared memory, or none seen", c.model)
			}
			t.Logf("%d submits, %d launches, %d allocations the same; %d tokens the short way", submits, launches, len(tr.mem)-3, r.c.short)
		})
	}
}

// TestTokens: the token that the card chooses comes back and goes in again,
// with the GPU ringing the doorbells and with the CPU doing it.
func TestTokens(t *testing.T) {
	model, prompt := built(t, "build/gguf/synth-g4-mix.gguf"), ids(t, "1 5 9 200 77")
	for _, bell := range []bool{true, false} {
		var want []string
		r := engine(t, bell, func(r *run) {
			r.d.launch = func(desc uint64) {
				slots := chain(r.d, desc)
				// the state block: the prompt's launch reads ids, a token's the token
				var state []byte
				for _, h := range r.d.maps {
					if len(h.o.mem) == 16384 && h.va >= engineVA && !h.o.shared {
						if b := r.b.Host(h.va, 96); b != nil {
							state = h.o.mem
						}
					}
				}
				tok := (binary.LittleEndian.Uint32(state)*7 + binary.LittleEndian.Uint32(state[4:])*13 + 11) % 900
				p32(state, 8, tok)
				want = append(want, itoa(tok))
				release(r.d, slots)
			}
		}, model, "ids", prompt, "40")
		if r.err != nil || r.ended != nil {
			t.Fatalf("%v, %v\n%s", r.err, r.ended, r.out)
		}
		if got := tokens(r.out); got != strings.Join(want[len(want)-40:], ",") {
			t.Errorf("bell %v: tokens %s, the card chose %s", bell, got, want)
		}
	}
}

// TestTokensOfSeveral: two requests that share the model's passes (TIE_SLOTS) have the tokens that each of them has alone.  The card chooses
// each one by what it finds in the request's own part of the state block: the last row's position, and the token when it is one that the
// card gave (400 and up; a prompt's first id is there or isn't, by how it is read).
func TestTokensOfSeveral(t *testing.T) {
	const pass, block, head, last, out = 0x400, 192, 96, 32, 8 // (runtime/ops/slots.inc SL_STATE, SL_BLOCK, SL_HEAD; ops.inc HEAD_STATE; the token)
	model := built(t, "build/gguf/synth-g4-mix.gguf")
	t.Setenv("TIE_EXACT", "t")
	files := []string{ids(t, "1 5 9 200 77 3"), ids(t, "7 21 300 42 5 6 8")}
	first := []string{"3", "4"} // ids of its prompt, the rest are read as written ones
	told := func(who ...int) map[int][]string {
		args := []string{model, "slots"}
		for _, q := range who {
			args = append(args, "0", first[q], files[q])
		}
		r := engine(t, true, func(r *run) {
			r.d.launch = func(desc uint64) {
				slots := chain(r.d, desc)
				for _, h := range r.d.maps {
					if len(h.o.mem) != 16384 || h.va < engineVA || h.o.shared || r.b.Host(h.va, 96) == nil {
						continue
					}
					choose := func(at, row int) {
						tok, pos := binary.LittleEndian.Uint32(h.o.mem[row:]), binary.LittleEndian.Uint32(h.o.mem[row+4:])
						pos += binary.LittleEndian.Uint32(h.o.mem[row+16:]) - 1 // (the first row's, and how many)
						if tok < 400 {
							tok = 0
						}
						p32(h.o.mem, at+out, 400+(tok*7+pos*13)%500)
					}
					choose(0, last)
					for k := range 16 {
						choose(pass+block*k+head, pass+block*k)
					}
				}
				release(r.d, slots)
			}
		}, args...)
		if r.err != nil || r.ended != nil {
			t.Fatalf("%v, %v\n%s", r.err, r.ended, r.out)
		}
		n := regexp.MustCompile(`slots: (\d+) passes, (\d+) tokens written`).FindStringSubmatch(r.out)
		if n == nil {
			t.Fatalf("no passes counted:\n%s", r.out)
		}
		passes, _ := strconv.Atoi(n[1])
		wrote, _ := strconv.Atoi(n[2])
		if (wrote > passes) != (len(who) > 1) {
			t.Errorf("%d requests: %d passes, %d tokens written\n%s", len(who), passes, wrote, r.out)
		}
		said := map[int][]string{}
		for _, m := range regexp.MustCompile(`(?m)^SLOT (\d+) (\d+ \d+)$`).FindAllStringSubmatch(r.out, -1) {
			q := who[int(m[1][0]-'0')]
			said[q] = append(said[q], m[2])
		}
		return said
	}
	both := told(0, 1)
	for q := range files {
		alone := told(q)[q]
		if len(alone) != 4 || strings.Join(both[q], ", ") != strings.Join(alone, ", ") {
			t.Errorf("request %d beside another one: %q, alone: %q", q, both[q], alone)
		}
	}
}

func itoa(v uint32) string { return strings.TrimSpace(string(appendInt(nil, v))) }
func appendInt(b []byte, v uint32) []byte {
	if v >= 10 {
		b = appendInt(b, v/10)
	}
	return append(b, byte('0'+v%10))
}

// TestChangedMessage: the host changes one bit while tokens are being made.
// The engine ends, and the error is one that says the session is over.
func TestChangedMessage(t *testing.T) {
	model, prompt := built(t, "build/gguf/synth-g4-mix.gguf"), ids(t, "1 5 9 200 77")
	for _, where := range []int{oTurn, oTurn + 0x200} { // a message in, an answer out
		n := 0
		r := engine(t, true, func(r *run) {
			rings := ring
			ring = func(x *rm, token uint32) {
				if n > 5 && where == oTurn {
					r.c.p.m[where] ^= 1
				}
				rings(x, token)
				if n > 5 && where != oTurn {
					r.c.p.m[where] ^= 1
				}
			}
			r.d.launch = func(desc uint64) {
				n++
				release(r.d, chain(r.d, desc))
			}
		}, model, "ids", prompt, "40")
		if !Refused(r.err) || r.ended == nil {
			t.Errorf("%v; the engine: %v\n%s", r.err, r.ended, r.out)
		}
	}
}

// TestLaunchWaits: a launch does not start before what was sent for it is
// there, its pushbuffer included, which the card reads as soon as it is rung.
func TestLaunchWaits(t *testing.T) {
	if raced {
		t.Skip("the model writes memory as a card does, and the race detector takes that for a race")
	}
	d := fake(t, true)
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	va, err := c.Alloc(8192)
	if err != nil {
		t.Fatal(err)
	}
	ran := false
	d.launch = func(uint64) {
		ran = true
		if m, _ := d.at(va, 4096); m[17] != 0xab {
			t.Error("the launch ran before its data was there")
		}
	}
	rings, late := ring, make(chan bool, 1)
	ring = func(r *rm, token uint32) {
		if token == c.p.a.token { // its doorbell takes longer to arrive
			go func() {
				time.Sleep(5 * time.Millisecond)
				rings(r, token)
				late <- true
			}()
			return
		}
		rings(r, token)
	}
	if err := c.Send(va, bytes.Repeat([]byte{0xab}, 4096)); err != nil {
		t.Fatal(err)
	}
	var pb gpucc.Stream
	pb.Launch(va)
	if err := c.Send(va+4096, pb.B); err != nil {
		t.Fatal(err)
	}
	if err := c.Submit(va+4096, len(pb.B)/4); err != nil {
		t.Fatal(err)
	}
	if <-late; !ran {
		t.Error("nothing ran")
	}
}

// TestForgedAnswer: the host says that copies are done which it still holds up, and rings for everybody.  No launch
// starts before what was sent for it is there, and nothing comes out that is older than what went in.
func TestForgedAnswer(t *testing.T) {
	if raced {
		t.Skip("the model writes memory as a card does, and the race detector takes that for a race")
	}
	d := fake(t, true)
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	va, err := c.Alloc(4 << 20)
	if err != nil {
		t.Fatal(err)
	}
	const pb = 8192
	ran, want := 0, byte(0)
	d.launch = func(uint64) {
		ran++
		if m, _ := d.at(va, 4096); m[17] != want {
			t.Errorf("launch %d ran before its data was there", ran)
		}
	}
	var work gpucc.Stream
	work.Launch(va)
	send := func() {
		t.Helper()
		want++
		if err := c.Send(va, bytes.Repeat([]byte{want}, 4096)); err != nil {
			t.Fatal(err)
		}
		if err := c.Send(va+pb, work.B); err != nil {
			t.Fatal(err)
		}
	}
	// the pushbuffer of the first is what the card would find there if it read the second's too early
	send()
	if err := c.Submit(va+pb, len(work.B)/4); err != nil || ran != 1 {
		t.Fatalf("%v, %d launches", err, ran)
	}
	rings, held := ring, 0
	forge := func() {
		for i := 0; i < 3*64; i++ { // every channel's
			copy(c.p.m[oDone+4*i:][:4], c.p.m[oNotes+4*i:])
		}
	}
	ring = func(r *rm, token uint32) {
		if token == c.p.a.token {
			held++
			forge()
			return
		}
		rings(r, token)
	}
	send()
	if err := c.Submit(va+pb, len(work.B)/4); err != nil {
		t.Fatal(err)
	}
	if held != 1 || ran != 1 {
		t.Errorf("%d messages held up, %d launches", held, ran)
	}
	rings(c.p.r, c.p.a.token) // now it lets them through
	rings(c.p.r, c.p.g.token)
	if ran != 2 {
		t.Errorf("%d launches in the end", ran)
	}

	// copies within the card leave no message that a tag protects: more of them than there are pushbuffers
	const n = 40
	given := 0
	for ; given < n; given++ {
		if err := c.Copy(va+uint64(1<<20+4096*given), va, 4096); err != nil {
			if !Refused(err) {
				t.Fatal(err)
			}
			break // the card's own answer did not come
		}
	}
	rings(c.p.r, c.p.a.token)
	done := 0
	for m, _ := d.at(va+1<<20, 4096*n); done < n && m[4096*done] == want; done++ {
	}
	if given == 0 || done != given {
		t.Errorf("%d copies done of %d", done, given)
	}
	if d.card.Refused != "" {
		t.Error(d.card.Refused)
	}
}

// TestAnswersApart: two channels that count their answers for themselves don't take each other's for their own, however long
// they go on. A model of some 400 MB on its way in used to be enough: the card had answered, and the other's number stood there.
func TestAnswersApart(t *testing.T) {
	fake(t, true)
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	va, err := c.Alloc(8192)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 1100; i++ { // the message channel asks the other for an answer now and then: every distance between the two counts
		if err := c.Copy(va+4096, va, 4096); err != nil {
			t.Fatalf("after %d copies: %v", i, err)
		}
	}
}

// TestOldAnswer: what comes out is not older than what went in, though the host says so.
func TestOldAnswer(t *testing.T) {
	if raced {
		t.Skip("as TestForgedAnswer")
	}
	fake(t, true)
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	va, err := c.Alloc(4096)
	if err != nil {
		t.Fatal(err)
	}
	rings, late := ring, make(chan bool, 1)
	ring = func(r *rm, token uint32) {
		if token != c.p.a.token {
			rings(r, token)
			return
		}
		for i := 0; i < 3*64; i++ { // every channel's
			copy(c.p.m[oDone+4*i:][:4], c.p.m[oNotes+4*i:])
		}
		go func() {
			time.Sleep(5 * time.Millisecond)
			rings(r, token)
			late <- true
		}()
	}
	if err := c.Send(va, bytes.Repeat([]byte{0xab}, 4096)); err != nil {
		t.Fatal(err)
	}
	b := make([]byte, 4096)
	err = c.Fetch(b, va)
	if err != nil {
		t.Fatal(err)
	}
	if b[17] != 0xab {
		t.Error("bytes came out from before the copy")
	}
	<-late
}

// TestCopies: any address and any length in and out, and the keys and IVs
// changed on the way whenever they are due.
func TestCopies(t *testing.T) {
	d := fake(t, true)
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	c, err := Open(t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	const n = 9 << 20
	va, err := c.Alloc(n)
	if err != nil {
		t.Fatal(err)
	}
	c.p.limit = 1 << 16 // 1 MiB
	keys, changes := c.p.a.keys, 0
	want, rnd := make([]byte, n), rand.New(rand.NewSource(1))
	for i := 0; i < 60; i++ {
		at, k := rnd.Intn(n), 1+rnd.Intn(1<<uint(1+rnd.Intn(22)))
		if i%3 == 0 {
			at &^= 31
		}
		k = min(k, n-at)
		b := make([]byte, k)
		rnd.Read(b)
		if err := c.Send(va+uint64(at), b); err != nil {
			t.Fatal(err)
		}
		copy(want[at:], b)
		if i%5 == 0 { // within the card
			to, k := rnd.Intn(n/2), rnd.Intn(n/4)
			if err := c.Copy(va+uint64(to), va+n/2, uint64(k)); err != nil {
				t.Fatal(err)
			}
			copy(want[to:to+k], want[n/2:])
		}
		if err := c.flush(); err != nil {
			t.Fatal(err)
		}
		if err := c.rotate(); err != nil {
			t.Fatal(err)
		}
		if c.p.a.keys != keys {
			keys, changes = c.p.a.keys, changes+1
		}
	}
	got, _ := d.at(va, n)
	if !bytes.Equal(got, want) {
		t.Error("the card's memory is not what was sent")
	}
	out := make([]byte, n-7)
	if err := c.Fetch(out, va); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out, want[:n-7]) {
		t.Error("what came out is not what is there")
	}
	if changes < 2 {
		t.Errorf("new keys %d times", changes)
	}
}

// TestOneGPU: with a second one in the machine nothing would say which of them the proof's report is from.
func TestOneGPU(t *testing.T) {
	d := fake(t, true)
	d.two = true
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	if _, err := Open(t.Logf); err == nil || !strings.Contains(err.Error(), "2 NVIDIA GPUs") {
		t.Error(err)
	}
}

// TestOneProcess: a card on which somebody else has work is not taken.
func TestOneProcess(t *testing.T) {
	d := fake(t, true)
	d.others = []uint32{uint32(os.Getpid()), 4711}
	was := takeCard
	takeCard = func() (int, error) { return -1, nil }
	defer func() { takeCard = was }()
	if _, err := Open(t.Logf); !errors.Is(err, ErrTaken) || !strings.Contains(err.Error(), "4711") {
		t.Errorf("%v", err)
	}
}
