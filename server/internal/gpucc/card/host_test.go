//go:build linux && amd64

package card

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"testing"
	"time"
)

// played is a worker (tie-gpu, scripts/gpu/vfio.sh nvidia-cc) under Host on a
// card of the model's.
type played struct {
	d      *driver
	c      *Card
	in     *os.File // the server's end of its stdin
	frames chan answerFrame
	word   string
	code   chan int
	log    *bytes.Buffer
}

type answerFrame struct {
	kind byte
	p    []byte
}

func hosted(t *testing.T, model string, prepare func(*played)) *played {
	prog := built(t, "build/gpu/vfio/nvidia-cc/tie-gpu")
	file := built(t, "build/gguf/"+model+".gguf")
	r := &played{d: fake(t, true), frames: make(chan answerFrame, 1024), code: make(chan int, 1), log: &bytes.Buffer{}}
	was, wasOK, wasLong := takeCard, ok, LaunchPatience
	takeCard, LaunchPatience = func() (int, error) { return -1, nil }, 500*time.Millisecond
	inR, inW, _ := os.Pipe()
	outR, outW, _ := os.Pipe()
	wordR, wordW, _ := os.Pipe()
	r.in = inW
	h := &Host{Name: "host", Engine: func() (*exec.Cmd, error) {
		cmd := exec.Command(prog, "-m", file, "-c", "auto", "-t", "1", "--fast", "--worker")
		cmd.Stdin, cmd.Stdout, cmd.Stderr = inR, outW, r.log
		return cmd, nil
	}, opened: func(c *Card) { r.c = c; prepare(r) }}
	finished := make(chan bool)
	var beating int64
	go func() {
		code := h.serve(beat{&beating}, wordW)
		wordW.Close()
		inR.Close()
		outW.Close()
		b, _ := io.ReadAll(wordR)
		r.word = strings.TrimSpace(string(b))
		if beating != 0 {
			t.Error("the last call to the card did not end")
		}
		r.code <- code
		close(finished)
	}()
	go func() {
		defer close(r.frames)
		for {
			var h [8]byte
			if _, err := io.ReadFull(outR, h[:]); err != nil {
				return
			}
			f := answerFrame{h[5], make([]byte, binary.LittleEndian.Uint32(h[:]))}
			if _, err := io.ReadFull(outR, f.p); err != nil {
				return
			}
			r.frames <- f
		}
	}()
	t.Cleanup(func() {
		inW.Close()
		<-finished
		takeCard, ok, LaunchPatience = was, wasOK, wasLong
	})
	return r
}

// next is the worker's next frame of that kind; what comes before it is counted.
func (r *played) next(t *testing.T, kind byte) (f answerFrame, before int) {
	t.Helper()
	limit := time.After(30 * time.Second)
	for {
		select {
		case f, more := <-r.frames:
			if !more {
				t.Fatalf("no frame %#x: the worker is gone\n%s", kind, r.log)
			}
			if f.kind == kind {
				return f, before
			}
			before++
		case <-limit:
			t.Fatalf("no frame %#x\n%s", kind, r.log)
		}
	}
}

// sampled is generate with a temperature and a seed.
func sampled(ids []uint32, tokens uint32) []byte {
	b := generate(ids, tokens)
	b[8] |= 4
	binary.LittleEndian.PutUint32(b[16:], 0x3f800000)
	b[24] = 7
	return b
}

func generate(ids []uint32, tokens uint32) []byte {
	le := binary.LittleEndian
	b := append(le.AppendUint32(nil, uint32(32+8+4*len(ids))), 1, 1, 0, 0)
	for _, v := range []uint32{1, tokens, 0, 0x3f800000, 0, 0, 1, 0, 1, uint32(len(ids))} { // RESET, temperature 0
		b = le.AppendUint32(b, v)
	}
	for _, v := range ids {
		b = le.AppendUint32(b, v)
	}
	return b
}

// choose puts a token where a launch leaves it: in the state block, one of the
// allocations of that size.
func choose(d *driver, tok uint32) {
	for _, m := range d.maps {
		if len(m.o.mem) == 16384 && m.va >= engineVA && !m.o.shared {
			p32(m.o.mem, 8, tok)
		}
	}
}

const fReady, fToken, fDone = 0x81, 0x82, 0x83

// TestWorker: the server's worker starts the launches that the engine's test
// program does, which TestSameMemory holds against today's engine, and gives
// back the tokens that the card chose.
func TestWorker(t *testing.T) {
	const n = 20
	record := func(d *driver, to *[]string) func(uint64) {
		tok := uint32(40)
		return func(desc uint64) {
			slots := chain(d, desc)
			for _, q := range slots {
				*to = append(*to, string(q))
			}
			tok++
			choose(d, tok)
			release(d, slots)
		}
	}
	var direct, served []string
	// (with the runtime that is in the worker: cut.py has left out what no model reaches, and the kernels lie elsewhere)
	r := program(t, "build/gpu/bm/nvidia-cc/cut/tieops", true, func(r *run) { r.d.launch = record(r.d, &direct) },
		built(t, "build/gguf/synth-g4-mix.gguf"), "ids", ids(t, "1 5 9 200 77"), itoa(n))
	if r.err != nil || r.ended != nil {
		t.Fatalf("%v, %v\n%s", r.err, r.ended, r.out)
	}
	p := hosted(t, "synth-g4-mix", func(p *played) { p.d.launch = record(p.d, &served) })
	p.next(t, fReady)
	p.in.Write(generate([]uint32{1, 5, 9, 200, 77}, n))
	var got []string
	for {
		f := <-p.frames
		if f.kind == fDone {
			break
		}
		if f.kind != fToken {
			t.Fatalf("frame %#x %q\n%s", f.kind, f.p, p.log)
		}
		got = append(got, itoa(binary.LittleEndian.Uint32(f.p)))
	}
	if s := strings.Join(got, ","); s != tokens(r.out) || len(got) != n {
		t.Errorf("tokens %s, the test program's %s", s, tokens(r.out))
	}
	if len(served) != len(direct) {
		t.Errorf("%d launches, the test program's %d", len(served), len(direct))
	}
	for i := range min(len(served), len(direct)) {
		if served[i] != direct[i] {
			t.Fatalf("launch %d differs from the test program's", i)
		}
	}
	p.in.Close() // the server is done with it
	if code := <-p.code; code != 0 || p.word != "" {
		t.Errorf("exit %d, %q\n%s", code, p.word, p.log)
	}
}

// TestSampled: with a temperature the engine draws the token itself, from the
// scores that it fetches out of protected memory after each launch.
func TestSampled(t *testing.T) {
	const vocab = 151936
	n := uint32(0)
	p := hosted(t, "synth-g4-mix", func(p *played) {
		p.d.launch = func(desc uint64) {
			n++
			for _, m := range p.d.maps { // the head's output: one token far above the rest
				if b := m.o.mem; m.va >= engineVA && !m.o.shared && len(b) >= 4*vocab && len(b) < 4*vocab+big {
					clear(b[:4*vocab])
					p32(b, int(4*(300+n)), 0x43000000)
				}
			}
			release(p.d, chain(p.d, desc))
		}
	})
	p.next(t, fReady)
	n = 0
	p.in.Write(sampled([]uint32{1, 5, 9, 200, 77}, 6))
	first, count := uint32(0), uint32(0) // the prompt may take two launches
	for f := range p.frames {
		if f.kind == fDone {
			break
		}
		got := binary.LittleEndian.Uint32(f.p)
		if count == 0 {
			first = got
		}
		if f.kind != fToken || first != 301 && first != 302 || got != first+count {
			t.Fatalf("frame %#x, token %d after %d from %d\n%s", f.kind, got, count, first, p.log)
		}
		count++
	}
	if count != 6 {
		t.Errorf("%d tokens", count)
	}
}

// Whatever happens to the card, the request does not end as if it had been
// answered, and the program says that the card's session is over.
func TestCardLost(t *testing.T) {
	for name, spoil := range map[string]func(p *played, n int) bool{ // after n launches; false: the launch does not end
		"a launch that does not end": func(p *played, n int) bool { return n < 9 },
		"a changed message": func(p *played, n int) bool {
			if n == 9 {
				rings := ring
				ring = func(x *rm, token uint32) {
					p.c.p.m[oTurn] ^= 1
					rings(x, token)
				}
			}
			return true
		},
		"new keys refused": func(p *played, n int) bool {
			if n == 5 {
				p.d.noKeys, p.c.p.limit = true, 1
			}
			return true
		},
	} {
		t.Run(name, func(t *testing.T) {
			n := 0
			p := hosted(t, "synth-g4-mix", func(p *played) {
				p.d.launch = func(desc uint64) {
					n++
					slots := chain(p.d, desc)
					if spoil(p, n) {
						choose(p.d, 41)
						release(p.d, slots)
					}
				}
			})
			p.next(t, fReady)
			p.in.Write(generate([]uint32{1, 5, 9, 200, 77}, 60))
			for f := range p.frames {
				if f.kind != fToken {
					t.Errorf("frame %#x after the card was lost: %q", f.kind, f.p)
				}
			}
			code := <-p.code
			p.code <- code
			if code != ExitRefused || !strings.Contains(p.word, "The card's session is over: restart the machine") {
				t.Errorf("exit %d, %q\n%s", code, p.word, p.log)
			}
			t.Log(p.word)
		})
	}
}

// A worker that dies of itself is no matter of the card's: the server starts
// it again.
func TestWorkerDies(t *testing.T) {
	p := hosted(t, "synth-g4-mix", func(p *played) {
		p.d.launch = func(desc uint64) { release(p.d, chain(p.d, desc)) }
	})
	p.next(t, fReady)
	p.in.Write([]byte{0, 0, 0, 0, 9, 1, 0, 0}) // a protocol version there is not
	code := <-p.code
	p.code <- code
	if code == 0 || code == ExitRefused || p.word != "" {
		t.Errorf("exit %d, %q\n%s", code, p.word, p.log)
	}
}

func TestNotOpened(t *testing.T) {
	h := &Host{Name: "host", Check: func() error { return errors.New("not NVIDIA's") }}
	r, w, _ := os.Pipe()
	var b int64
	if code := h.serve(beat{&b}, w); code != ExitRefused {
		t.Errorf("exit %d", code)
	}
	w.Close()
	if s, _ := io.ReadAll(r); string(s) != "the GPU: not NVIDIA's\n" {
		t.Errorf("%q", s)
	}
}

// playInner is the inner process of Host, played (TestMain).
func playInner() {
	b, _ := mapBeat(os.NewFile(beatFD, "beat"))
	word := os.NewFile(wordFD, "word")
	switch os.Getenv("TIE_CC_PLAY") {
	case "call": // a call to the card that does not come back
		b.within(100 * time.Millisecond)
		time.Sleep(time.Minute)
	case "held": // it says why it ends, and the driver holds it
		word.WriteString("why it ended\n")
		time.Sleep(time.Minute)
	case "lost":
		word.WriteString("why it ended\n")
		os.Exit(ExitRefused)
	case "five":
		os.Exit(5)
	case "crash":
		syscall.Kill(os.Getpid(), syscall.SIGKILL)
		time.Sleep(time.Minute)
	case "copy": // the worker's stdin and stdout are the caller's
		io.Copy(os.Stdout, os.Stdin)
	}
	os.Exit(0)
}

func TestOuter(t *testing.T) {
	was := letGo
	letGo = 500 * time.Millisecond
	defer func() { letGo = was }()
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
		last string // on stderr
	}{
		{"copy", kill, 0, ""},
		{"five", kill, 5, ""},
		{"crash", kill, 1, "the process with the card: signal: killed"},
		{"lost", kill, ExitRefused, "why it ended"},
		{"held", kill, ExitRefused, "why it ended"},
		{"held", keep, ExitRefused, "why it ended"},
		{"call", kill, ExitRefused, "restart the machine"},
		{"call", keep, ExitRefused, "restart the machine"},
	} {
		t.Setenv("TIE_CC_PLAY", x.play)
		self, _ := os.Executable()
		inR, inW, _ := os.Pipe()
		outR, outW, _ := os.Pipe()
		errR, errW, _ := os.Pipe()
		stdin, stdout, stderr := os.Stdin, os.Stdout, os.Stderr
		os.Stdin, os.Stdout, os.Stderr = inR, outW, errW
		inW.WriteString("a frame")
		inW.Close()
		at := time.Now()
		code := (&Host{Name: "host"}).outer(exec.Command(self), x.kill)
		took := time.Since(at)
		os.Stdin, os.Stdout, os.Stderr = stdin, stdout, stderr
		outW.Close()
		errW.Close()
		errR.SetReadDeadline(time.Now().Add(200 * time.Millisecond))
		said, _ := io.ReadAll(errR)
		lines := strings.Split(strings.TrimSpace(string(said)), "\n")
		if code != x.code || !strings.HasSuffix(lines[len(lines)-1], x.last) || x.last == "" && len(said) > 0 || took > 5*time.Second {
			t.Errorf("%s: exit %d after %v, %q", x.play, code, took, said)
		}
		if x.play == "copy" {
			if b, _ := io.ReadAll(outR); string(b) != "a frame" {
				t.Errorf("through: %q", b)
			}
		}
	}
}
