//go:build linux && amd64

// Package card drives an NVIDIA GPU in confidential mode through NVIDIA's
// kernel driver, without a library of NVIDIA's (docs/GPU-CC.md): rm.go makes
// the driver's calls, probe.go has the encrypted queues and the proof on a
// card that all of this came from, and card.go is what the GPU engine asks
// for (gpucc/worker). Driver 595, Blackwell.
package card

import (
	"errors"
	"fmt"
	"syscall"
	"time"

	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/gpucc/worker"
)

const (
	engineVA = 0x4000000000 // the engine's memory, as its own driver places it
	big      = 2 << 20

	scratch  = dataVA + big
	scratchN = 1 << 20

	// shared: the bulk copies' tags; the bytes go through oIn (in, two
	// halves) and oOut (out)
	oInTag  = 0x380000
	oOutTag = 0x390000 // tag and IV, 32 bytes each
	half    = 2 << 20
	piece   = 1 << 20 // one encrypted copy at most
	pieces  = 32      // in one pushbuffer
	outN    = 8 << 20
)

// LaunchPatience is how long a launch may take: a long prompt's chunk.
var LaunchPatience = 30 * time.Second

// Card is the machine's GPU, owned by this process alone.
type Card struct {
	p    *probe
	lock int
	next uint64

	changed int // how often the keys have

	s      gpucc.Stream // copies in: encrypted, not started
	at     int          // the half they are in
	used   int          // of it
	copies int
	busy   [2]uint32 // the message channel's answer after which a half is free
	sure   uint32    // the message channel's last answer that the card has vouched for (proved)

	armed        bool
	turns        uint32        // since it was laid out
	short        uint64        // tokens that went by a turn, in all
	sent, starts uint64        // bytes in; launches started the long way
	took, slow   time.Duration // all turns; the slowest
}

var _ worker.GPU = (*Card)(nil)

// ErrTaken: two processes at work on one Blackwell hang now and then, and some
// give wrong answers (docs/GPU-OPS.md). So there is one.
var ErrTaken = errors.New("another process has the GPU: TIE wants it for itself, as two processes on one card hang now and then " +
	"(if it is an engine that ended and cannot give the card back, restart the machine)")

// Open takes the card: channels, keys, and the probe's proof that a copy comes
// back the same and a launch gives the right result.
func Open(log func(format string, a ...any)) (*Card, error) {
	ok = log
	c := &Card{p: &probe{alone: true}, next: engineVA, lock: -1}
	if err := c.open(); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

func (c *Card) open() error {
	var err error
	if c.lock, err = takeCard(); err != nil {
		return err
	}
	if err := c.p.open(); err != nil {
		return err
	}
	if err := c.p.first(); err != nil {
		return err
	}
	c.sure = c.p.a.n
	if err := c.p.r.gpuDoorbell(bellVA); err != nil {
		ok("the doorbells cannot be mapped for the GPU (%v): the CPU rings them", err)
	} else {
		c.p.turn.Doorbell = bellVA + 0x90
	}
	return nil
}

// takeCard: a lock on the device file, which the kernel gives back when this
// process ends, however it ends.
var takeCard = func() (int, error) {
	fd, err := syscall.Open("/dev/nvidiactl", syscall.O_RDWR|syscall.O_CLOEXEC, 0)
	if err != nil {
		return -1, fmt.Errorf("/dev/nvidiactl: %w", err)
	}
	if err := syscall.Flock(fd, syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		syscall.Close(fd)
		if err == syscall.EWOULDBLOCK {
			return -1, ErrTaken
		}
		return -1, fmt.Errorf("/dev/nvidiactl: %w", err)
	}
	return fd, nil
}

// String says what has gone over so far.
func (c *Card) String() string {
	mean := time.Duration(0)
	if c.short > 0 {
		mean = c.took / time.Duration(c.short)
	}
	return fmt.Sprintf("%d MB in, %d launches started the long way, %d by a turn (mean %v, slowest %v, the launch's own time included)",
		c.sent>>20, c.starts, c.short, mean, c.slow)
}

// Close gives the card back.
func (c *Card) Close() {
	if c.p.r != nil {
		c.p.r.close(nil)
		c.p.r = nil
	}
	if c.lock >= 0 {
		syscall.Close(c.lock)
		c.lock = -1
	}
}

// SMs is the number of the GPU's shader units, 0 if the driver does not say.
func (c *Card) SMs() uint32 { return c.p.r.sms() }

// KeysAfter has the copy channels change their keys after n bytes in place of
// the driver's limit, some 370 GB: a test's.
func (c *Card) KeysAfter(n uint64) { c.p.limit = n / 16 }

// NewKeys is how often they have changed.
func (c *Card) NewKeys() int { return c.changed }

// Free is how much of the GPU's memory a model may take.
func (c *Card) Free() uint64 { return c.p.r.room() }

func (c *Card) Alloc(n uint64) (uint64, error) {
	pg := uint64(4096)
	if n >= 4*big {
		pg = big
	}
	va, n := (c.next+pg-1)&^(pg-1), (n+pg-1)&^(pg-1)
	h, err := c.p.r.protected(n, pg)
	if err != nil {
		return 0, fmt.Errorf("%d bytes of the GPU's memory: %w", n, err)
	}
	if err := c.p.r.mapGPU(h, va, int(n)); err != nil {
		return 0, err
	}
	c.next = va + n
	return va, nil
}

// in encrypts b, whole blocks, for protected memory at dst.
func (c *Card) in(dst uint64, b []byte) error {
	for len(b) > 0 {
		n := min(len(b), piece)
		if c.used+n > half || c.copies == pieces {
			if err := c.flush(); err != nil {
				return err
			}
		}
		o, tag := oIn+c.at*half+c.used, oInTag+c.at*16*pieces+16*c.copies
		if err := c.p.a.keys.Seal(c.p.m[o:o+n], c.p.m[tag:tag+16], b[:n]); err != nil {
			return err
		}
		c.s.CopyIn(dst, sharedVA+uint64(o), n, sharedVA+uint64(tag))
		c.used += (n + 255) &^ 255
		c.copies++
		dst, b = dst+uint64(n), b[n:]
	}
	return nil
}

func (c *Card) Send(va uint64, b []byte) error {
	if err := c.disarm(); err != nil {
		return err
	}
	c.sent += uint64(len(b))
	const a = worker.Align
	if va%a == 0 {
		n := len(b) &^ (a - 1)
		if err := c.in(va, b[:n]); err != nil {
			return err
		}
		va, b = va+uint64(n), b[n:]
	}
	for len(b) > 0 { // what does not lie on a boundary goes by way of a place that does
		n := min(len(b), scratchN)
		p := make([]byte, (n+a-1)&^(a-1))
		copy(p, b[:n])
		if err := c.in(scratch, p); err != nil {
			return err
		}
		c.s.CopyInside(va, scratch, n)
		va, b = va+uint64(n), b[n:]
	}
	return nil
}

// taken is a word in protected memory: the number of the message channel's last
// answer. What the CPU sees of an answer (said, copied) is in shared memory,
// where the host can write it too: enough to know when to go on, but whatever
// must not happen before the copies are done waits, on the card, for this.
const taken = queueVA + oTaken

// started takes the copies to the message channel's queue; the security
// engine has still to run.
func (c *Card) started() error {
	if c.p.a.n-c.sure >= pushbuffers-1 { // the place of one that may still have to run
		if err := c.proved(); err != nil {
			return err
		}
	}
	c.s.CopySet(taken, c.p.a.n+1)
	c.p.a.say(&c.s)
	c.busy[c.at] = c.p.a.n
	err := c.p.a.add(&c.s)
	c.s = gpucc.Stream{}
	return err
}

// other goes on in the other half, once the card has read it.
func (c *Card) other() error {
	c.at, c.used, c.copies = 1-c.at, 0, 0
	if n := c.busy[c.at]; n != 0 && !until(word(c.p.m, oDone+4*int(n%64)), n, nil) {
		return &refusal{c.p.a.channel, "the message channel did not answer"}
	}
	c.busy[c.at] = 0
	return nil
}

func (c *Card) flush() error {
	if len(c.s.B) == 0 {
		return nil
	}
	if err := c.started(); err != nil {
		return err
	}
	if err := c.p.e.run(); err != nil {
		return err
	}
	ring(c.p.r, c.p.a.token)
	return c.other()
}

func (c *Card) Copy(dst, src, n uint64) error {
	if err := c.disarm(); err != nil {
		return err
	}
	for n > 0 {
		k := min(n, 1<<30)
		c.s.CopyInside(dst, src, int(k))
		dst, src, n = dst+k, src+k, n-k
	}
	return c.flush()
}

// Submit: the copies, and when they are done, the pushbuffer. The compute
// channel has to wait for them, and a semaphore in its queue would not do: the
// card reads a pushbuffer ahead, as soon as it sees the queue's entry, and this
// one is among what the copies bring. So the message channel itself moves the
// compute channel's queue on, after the copies, as in a turn. A doorbell before
// that finds nothing to run, whatever the host makes of our answers and of when
// anything arrives.
func (c *Card) Submit(va uint64, dwords int) error {
	if err := c.disarm(); err != nil {
		return err
	}
	c.starts++
	if err := c.p.g.slot(va, 4*dwords); err != nil { // there before the message channel has anything to run
		return err
	}
	c.s.CopySet(c.p.g.next().Put, c.p.g.put)
	if err := c.started(); err != nil {
		return err
	}
	if err := c.p.e.run(); err != nil {
		return err
	}
	ring(c.p.r, c.p.a.token)
	if err := c.copied(); err != nil {
		return err
	}
	if err := c.other(); err != nil {
		return err
	}
	ring(c.p.r, c.p.g.token)
	return nil
}

// copied waits until the message channel has done all that it was given.
func (c *Card) copied() error {
	if n := c.p.a.n; n != 0 && !until(word(c.p.m, oDone+4*int(n%64)), n, nil) {
		return &refusal{c.p.a.channel, "the message channel did not answer"}
	}
	return nil
}

// proved is copied by the card's word: an answer that only it can have sealed,
// and that it seals once all of it is done.
func (c *Card) proved() error {
	if err := c.copied(); err != nil || c.sure == c.p.a.n {
		return err
	}
	n := c.p.a.n
	var s gpucc.Stream
	s.Wait(taken, uint64(n))
	if err := c.out(&s, []worker.Back{{VA: taken, B: make([]byte, worker.Align)}}, patience); err != nil {
		return err
	}
	c.sure = n
	return nil
}

// out encrypts ranges of protected memory for the CPU, after s, and opens
// them.
func (c *Card) out(s *gpucc.Stream, back []worker.Back, patience time.Duration) error {
	type part struct {
		b      []byte
		o, tag int
		n      int
	}
	var ps []part
	at := 0
	for _, r := range back {
		if r.VA%worker.Align != 0 {
			return errors.New("a range out that is not aligned")
		}
		for i := 0; i < len(r.B); i += piece {
			b := r.B[i:min(i+piece, len(r.B))]
			n := (len(b) + worker.Align - 1) &^ (worker.Align - 1)
			if at+n > outN || len(ps) == pieces {
				return errors.New("too much to bring out at once")
			}
			p := part{b, oOut + at, oOutTag + 32*len(ps), n}
			s.CopyOut(sharedVA+uint64(p.o), r.VA+uint64(i), n, sharedVA+uint64(p.tag), sharedVA+uint64(p.tag)+16)
			ps, at = append(ps, p), at+n
		}
	}
	c.p.c.say(s)
	if err := c.p.c.submit(s); err != nil {
		return err
	}
	n := c.p.c.n
	if !untilFor(word(c.p.m, oDone+4*int(n%64)), n, nil, patience) {
		return &refusal{c.p.c.channel, fmt.Sprintf("the launch did not end within %v", patience)}
	}
	for _, p := range ps {
		b, err := c.p.c.keys.Open(c.p.m[p.o:p.o+p.n], c.p.m[p.tag:p.tag+16])
		if err != nil {
			return &refusal{c.p.c.channel, err.Error()}
		}
		copy(p.b, b)
	}
	return nil
}

func (c *Card) Wait(va, v uint64, back []worker.Back) error {
	if err := c.disarm(); err != nil {
		return err
	}
	var s gpucc.Stream
	s.Wait(va, v)
	if err := c.out(&s, back, LaunchPatience); err != nil {
		return err
	}
	return c.rotate()
}

func (c *Card) Fetch(b []byte, va uint64) error {
	if err := c.disarm(); err != nil {
		return err
	}
	if err := c.flush(); err != nil {
		return err
	}
	if err := c.proved(); err != nil {
		return err
	}
	for len(b) > 0 {
		n := min(len(b), outN)
		if err := c.out(&gpucc.Stream{}, []worker.Back{{VA: va, B: b[:n]}}, patience); err != nil {
			return err
		}
		va, b = va+uint64(n), b[n:]
	}
	return nil
}

// Arm lays out the fixed schedule of gpucc.Turn. The engine has waited for all
// that it started.
func (c *Card) Arm(pb []byte, state uint64, n int, done uint64) error {
	if err := c.disarm(); err != nil {
		return err
	}
	if (state|uint64(n)|done)%worker.Align != 0 || n > worker.StateMax {
		return errors.New("a state block or a word that is not aligned")
	}
	if err := c.in(done, make([]byte, worker.Align)); err != nil {
		return err
	}
	if err := c.flush(); err != nil {
		return err
	}
	if err := c.proved(); err != nil { // the queue is written over
		return err
	}
	p, bell := c.p, c.p.turn.Doorbell
	const o = sharedVA + oTurn
	p.turn = gpucc.Turn{Size: n,
		In: o, InTag: o + 0x100, State: state, Done: done, Answer: state,
		Out: o + 0x200, OutTag: o + 0x300, OutIV: o + 0x400, Note: o + 0x500, Seen: o + 0x600, Doorbell: bell,
		Entries: entries, First: p.a.next(), Compute: p.g.next(), Second: p.c.next()}
	if err := p.a.fix(p.turn.Take(), 1); err != nil {
		return err
	}
	if err := p.g.fix(gpucc.Stream{B: pb}, 0); err != nil {
		return err
	}
	if err := p.c.fix(p.turn.Give(), 0); err != nil {
		return err
	}
	if err := p.e.run(); err != nil {
		return err
	}
	c.armed, c.turns = true, 0
	return nil
}

func (c *Card) Turn(b []byte) (bool, error) {
	if !c.armed {
		return false, nil
	}
	t, m := time.Now(), c.p.m[oTurn:]
	if len(b) != c.p.turn.Size {
		return false, errors.New("a state block of another size")
	}
	if err := c.p.a.keys.Seal(m[:len(b)], m[0x100:], b); err != nil {
		return false, err
	}
	got, err := c.p.answer()
	if err != nil {
		return false, err
	}
	copy(b, got)
	c.turns++
	c.short++
	d := time.Since(t)
	c.took, c.slow = c.took+d, max(c.slow, d)
	return true, c.rotate()
}

// disarm goes back to queues that are written entry by entry: from where the
// turns have come to. The message channel's queue ends one entry further, which
// has not been rung for; the next entry takes that place.
func (c *Card) disarm() error {
	if !c.armed {
		return nil
	}
	c.armed = false
	for _, q := range []*queue{c.p.a, c.p.g, c.p.c} {
		q.put = (q.put + c.turns) % entries
		q.last = 0
	}
	return nil
}

// rotate gives the copy channels new IVs or keys when they are due. Nothing
// runs on them at that moment.
func (c *Card) rotate() error {
	p := c.p
	inA, _, keysA := p.a.keys.Due(p.limit)
	inC, outC, keysC := p.c.keys.Due(p.limit)
	if !(inA || inC || outC || keysA || keysC) {
		return nil
	}
	if !c.armed {
		if err := c.proved(); err != nil {
			return err
		}
	}
	if keysA || keysC {
		if err := p.r.newKeys(p.a.channel, p.c.channel); err != nil {
			return fmt.Errorf("new keys: %w", err)
		}
		for _, q := range []*queue{p.a, p.c} {
			k, _, err := p.r.takeKeys(q.channel, 0)
			if err != nil {
				return fmt.Errorf("the new keys: %w", err)
			}
			q.keys = k
		}
		c.changed++
		return nil
	}
	if inA {
		if err := p.r.newIV(p.a.channel, p.a.keys, true); err != nil {
			return fmt.Errorf("a new IV: %w", err)
		}
	}
	if outC {
		if err := p.r.newIV(p.c.channel, p.c.keys, false); err != nil {
			return fmt.Errorf("a new IV: %w", err)
		}
	}
	return nil
}

// Refused says whether err means that the card's session is over: nothing but
// a restart of the machine brings it back.
func Refused(err error) bool {
	var r *refusal
	return errors.As(err, &r)
}
