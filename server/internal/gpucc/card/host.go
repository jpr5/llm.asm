//go:build linux && amd64

package card

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"llm-asm/server/internal/gpucc/worker"
	"llm-asm/server/internal/lines"
)

// arena is what the engine and the CPU both touch: 29 MiB on Blackwell, and
// the scores of one token for the sampler.
const arena = 256 << 20

// Run starts the engine and serves its calls to the GPU, through g (the card,
// or something around it), until it has ended. ended is how it did; err is the
// card's: the engine has then been stopped, and the card's session is over.
func (c *Card) Run(g worker.GPU, engine *exec.Cmd) (ended, err error) {
	b, err := worker.NewBlock(arena, c.SMs(), c.Free())
	if err != nil {
		return nil, err
	}
	defer b.Close()
	engine.ExtraFiles = append(engine.ExtraFiles, b.File)
	if engine.Env == nil {
		engine.Env = os.Environ()
	}
	engine.Env = append(engine.Env, fmt.Sprintf("TIE_CC_FD=%d", 2+len(engine.ExtraFiles)))
	engine.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	runtime.LockOSThread() // Pdeathsig is the thread's; and it waits by looking
	defer runtime.UnlockOSThread()
	if err := engine.Start(); err != nil {
		return err, nil
	}
	done := make(chan error, 1)
	go func() { done <- engine.Wait() }()
	gone := false
	var idle error // the card's, while the engine asked for nothing
	t, has := g.(interface{ tend() error })
	if !has {
		t = c
	}
	err = b.Serve(g, func() bool {
		if idle == nil {
			idle = t.tend()
		}
		if idle != nil {
			return true
		}
		if !gone {
			select {
			case ended = <-done:
				gone = true
			default:
			}
		}
		return gone
	})
	if err == nil {
		err = idle
	}
	if !gone {
		if err != nil {
			engine.Process.Kill()
		}
		ended = <-done
	}
	if ended != nil && b.Short != nil {
		ended = fmt.Errorf("%w (%v)", ended, b.Short)
	}
	return ended, err
}

// ExitRefused is a worker's exit status when another start would be the same
// (server/engine.go, engineRefused). The last line on stderr says why.
const ExitRefused = 78

// A Host runs an engine as the server's worker on a card that it owns, in two
// processes: the inner one has the card and the engine, the outer one only
// watches it. NVIDIA's driver can hold a process for good when the card has
// stopped; the outer one then still ends, and says so.
type Host struct {
	Name   string                    // of the program, for its lines
	Check  func() error              // before the card is opened: is it genuine, and is it in confidential mode
	Engine func() (*exec.Cmd, error) // the engine's program and arguments

	opened func(*Card) // tests
}

const (
	hostChild = "TIE_CC_INNER"
	beatFD    = 3
	wordFD    = 4
)

var (
	opening = 90 * time.Second // the check, the card, its self-test
	slack   = 20 * time.Second // a call, beyond what a launch may take
	letGo   = 20 * time.Second // the driver, to take the card back
)

// Main does not return.
func (h *Host) Main() {
	if os.Getenv(hostChild) != "" {
		os.Exit(h.inner())
	}
	self, err := os.Executable()
	if err != nil {
		h.say("%v", err)
		os.Exit(1)
	}
	cmd := exec.Command(self, os.Args[1:]...)
	cmd.Args[0] = os.Args[0]
	os.Exit(h.outer(cmd, func(p *os.Process) { p.Kill() }))
}

func (h *Host) say(f string, a ...any) { fmt.Fprintf(os.Stderr, h.Name+": "+f+"\n", a...) }

// beat is a word in memory that both processes map: when the call to the card
// that is under way has to have ended (nanoseconds of the monotonic clock), 0
// between calls.
type beat struct{ p *int64 }

func (b beat) within(d time.Duration) { atomic.StoreInt64(b.p, now()+int64(d)) }
func (b beat) idle()                  { atomic.StoreInt64(b.p, 0) }
func (b beat) late() bool             { t := atomic.LoadInt64(b.p); return t != 0 && now() > t }

func now() int64 {
	var t syscall.Timespec
	syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 1, uintptr(unsafe.Pointer(&t)), 0)
	return t.Nano()
}

func mapBeat(f *os.File) (beat, error) {
	m, err := syscall.Mmap(int(f.Fd()), 0, 4096, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		return beat{}, err
	}
	return beat{(*int64)(unsafe.Pointer(&m[0]))}, nil
}

// watched is the card with the beat around every call.
type watched struct {
	g worker.GPU
	b beat
	c interface{ tend() error }
}

func (w watched) call() func() { w.b.within(LaunchPatience + slack); return w.b.idle }

func (w watched) Alloc(n uint64) (uint64, error)  { defer w.call()(); return w.g.Alloc(n) }
func (w watched) Send(va uint64, b []byte) error  { defer w.call()(); return w.g.Send(va, b) }
func (w watched) Fetch(b []byte, va uint64) error { defer w.call()(); return w.g.Fetch(b, va) }
func (w watched) Copy(dst, src, n uint64) error   { defer w.call()(); return w.g.Copy(dst, src, n) }
func (w watched) Submit(va uint64, dwords int) error {
	defer w.call()()
	return w.g.Submit(va, dwords)
}
func (w watched) Wait(va, v uint64, back []worker.Back) error {
	defer w.call()()
	return w.g.Wait(va, v, back)
}
func (w watched) Arm(pb []byte, state uint64, n int, done uint64) error {
	defer w.call()()
	return w.g.Arm(pb, state, n, done)
}
func (w watched) tend() error                 { defer w.call()(); return w.c.tend() }
func (w watched) Turn(b []byte) (bool, error) { defer w.call()(); return w.g.Turn(b) }

func (h *Host) inner() int {
	word := os.NewFile(wordFD, "word")
	syscall.CloseOnExec(beatFD)
	syscall.CloseOnExec(wordFD)
	b, err := mapBeat(os.NewFile(beatFD, "beat"))
	if err != nil {
		h.say("%v", err)
		return 1
	}
	return h.serve(b, word)
}

// serve is the inner process's work: its exit status, and on word why the card
// is of no use (any more).
func (h *Host) serve(b beat, word *os.File) int {
	lost := func(f string, a ...any) int {
		fmt.Fprintf(word, "%s\n", strings.ReplaceAll(fmt.Sprintf(f, a...), "\n", " "))
		return ExitRefused
	}
	b.within(opening)
	if h.Check != nil {
		if err := h.Check(); err != nil {
			return lost("the GPU: %v", err)
		}
	}
	at := time.Now()
	c, err := Open(h.say)
	if err != nil {
		if Refused(err) {
			return lost("the card does not work: %v. Restart the machine", err)
		}
		return lost("the card cannot be opened: %v", err)
	}
	h.say("the card is this process's after %v", time.Since(at).Round(time.Millisecond))
	defer func() { b.within(letGo); c.Close(); b.idle() }()
	if h.opened != nil {
		h.opened(c)
	}
	engine, err := h.Engine()
	if err != nil {
		h.say("%v", err)
		return 1
	}
	b.idle()
	stop := make(chan os.Signal, 2)
	signal.Notify(stop, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(stop)
	go func() {
		for range stop {
			if p := engine.Process; p != nil {
				p.Signal(syscall.SIGTERM)
			}
		}
	}()
	ended, err := c.Run(watched{c, b, c}, engine)
	h.say("%s", c)
	if err != nil {
		return lost("the GPU stopped answering, or somebody changed what it was sent: %v. The card's session is over: restart the machine", err)
	}
	var exit *exec.ExitError
	switch {
	case ended == nil:
		return 0
	case errors.As(ended, &exit) && exit.ExitCode() >= 0:
		if exit.ExitCode() != ExitRefused { // whose own last line is to stay the last
			h.say("the engine: %v", ended)
		}
		return exit.ExitCode()
	}
	h.say("the engine: %v", ended)
	return 1
}

// outer starts the inner process with the caller's stdin and stdout, and always
// ends: with it, or when a call to the card takes too long.
func (h *Host) outer(cmd *exec.Cmd, kill func(*os.Process)) int {
	fail := func(err error) int { h.say("%v", err); return 1 }
	name := []byte("beat\x00")
	fd, _, e := syscall.Syscall(319, uintptr(unsafe.Pointer(&name[0])), 1, 0) // memfd_create, close on exec
	if e != 0 {
		return fail(e)
	}
	page := os.NewFile(fd, "beat")
	defer page.Close()
	if err := page.Truncate(4096); err != nil {
		return fail(err)
	}
	b, err := mapBeat(page)
	if err != nil {
		return fail(err)
	}
	r, w, err := os.Pipe()
	if err != nil {
		return fail(err)
	}
	defer r.Close()
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	cmd.ExtraFiles = []*os.File{page, w} // beatFD, wordFD
	cmd.Env = append(os.Environ(), hostChild+"=1")
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cmd.Start(); err != nil {
		w.Close()
		return fail(err)
	}
	w.Close()
	stop := make(chan os.Signal, 2)
	signal.Notify(stop, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(stop)
	words := make(chan string, 1)
	go func() {
		first := true
		lines.Each(r, func(l string) { // (all of it: nobody has to wait for a reader)
			if first {
				words <- l
			}
			first = false
		})
	}()
	gone, look := wait(cmd), time.NewTicker(200*time.Millisecond)
	defer look.Stop()
	why := ""
	for {
		select {
		case s := <-stop:
			cmd.Process.Signal(s)
		case <-gone:
			if why == "" {
				select {
				case why = <-words:
				case <-time.After(100 * time.Millisecond):
				}
			}
			if why != "" {
				h.say("%s", why)
				return ExitRefused
			}
			if code := cmd.ProcessState.ExitCode(); code >= 0 {
				return code
			}
			return fail(errors.New("the process with the card: " + cmd.ProcessState.String()))
		case why = <-words:
			b.within(letGo)
		case <-look.C:
			if !b.late() {
				continue
			}
			if why == "" {
				why = "the GPU, or NVIDIA's driver, has stopped in the middle of a call. The card's session is over: restart the machine"
			}
			kill(cmd.Process)
			select {
			case <-gone:
			case <-time.After(2 * time.Second):
				h.say("the driver has not given the card back: process %d ends when it does", cmd.Process.Pid)
			}
			h.say("%s", why)
			return ExitRefused
		}
	}
}
