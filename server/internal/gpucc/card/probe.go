//go:build linux && amd64

package card

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"llm-asm/server/internal/gpucc"
	"llm-asm/server/internal/lines"
)

const (
	sharedVA = 0x1000000000 // shared memory, open to the host
	sharedN  = 16 << 20
	queueVA  = 0x1010000000 // protected: queues, control blocks, pushbuffers
	queueN   = 2 << 20
	pageVA   = 0x1020000000 // protected: the launch page
	pageN    = 64 << 10
	localVA  = 0x1030000000 // protected: the shaders' local memory
	localN   = 16 << 20
	dataVA   = 0x1040000000 // protected
	dataN    = 4 << 20
	notifyVA = 0x1050000000 // 1 MiB apart
	bellVA   = 0x1060000000 // the doorbells, for the GPU

	entries     = 512
	pushbuffers = 16 // of a channel, one after the other

	// shared memory
	oSecQueue = 0x0
	oSecUserd = 0x1000
	oSecPush  = 0x2000 // 16 pushbuffers of 1 KiB, then signatures
	oSem      = 0x8000
	oTags     = 0x9000
	oNotes    = 0xa000 // 64 values a channel that the copy engine copies out as "done"
	oDone     = 0xb000
	oTurn     = 0xc000  // the fixed turn's messages, tags and values
	oText     = 0x10000 // 1 MiB of ciphertext in turns
	oIn       = 0x400000
	oOut      = 0x800000

	// protected memory, per channel
	oQueue = 0x0
	oUserd = 0x2000
	oPush  = 0x4000 // 16 pushbuffers of 4 KiB, then the fixed one
	oFixed = 0x14000
	stride = 0x20000

	oSetup = 0x80000 // a semaphore
	oTaken = 0x80100 // how much the message channel has done

	// the launch page
	pArgs   = 0x260 // the kernel's arguments: {u64 out, u32 add}
	pLaunch = 0x500
	pSem    = 0x2000
	pOut    = 0x3000
)

// refusal: the card did not take a message, or its answer did not verify.
// Nothing more can be sent on the channel, and the card's session is over.
type refusal struct {
	c    *channel
	what string
}

func (e *refusal) Error() string {
	return fmt.Sprintf("%s; the driver's notifier for the %s says error %d, status %#x",
		e.what, e.c.name, g32(e.c.note, 8), binary.LittleEndian.Uint16(e.c.note[14:]))
}

type sec struct {
	*channel
	r    *rm
	m    []byte
	keys *gpucc.Keys
	put  uint32
	seq  uint32
	text int // next ciphertext
	tag  int
	sign int
	s    gpucc.Stream
	wait time.Duration
}

func word(b []byte, o int) *uint32 { return (*uint32)(unsafe.Pointer(&b[o])) }

// patience is how long the card may take for one answer.
var patience = 3 * time.Second

// until waits for v; again, if not nil, is done now and then.
func until(p *uint32, v uint32, again func()) bool { return untilFor(p, v, again, patience) }

func untilFor(p *uint32, v uint32, again func(), patience time.Duration) bool {
	t := time.Now()
	for i := 1; atomic.LoadUint32(p) != v; i++ {
		if again != nil && i%64 == 0 {
			again()
		}
		if i%4096 == 0 && time.Since(t) > patience {
			return false
		}
	}
	return true
}

func (e *sec) nextTag() (uint64, []byte) {
	o := oTags + 16*(e.tag%128)
	e.tag++
	return sharedVA + uint64(o), e.m[o:]
}

func (e *sec) nextSign() (uint64, []byte) {
	o := oSecPush + 0x4000 + 32*(e.sign%128)
	e.sign++
	return sharedVA + uint64(o), e.m[o:]
}

// in adds the decryption of plain to dst.
func (e *sec) in(dst uint64, plain []byte) error {
	n := (len(plain) + 15) &^ 15
	p := make([]byte, n)
	copy(p, plain)
	if e.text+n > 0x300000 {
		e.text = 0
	}
	o := oText + e.text
	e.text += (n + 255) &^ 255
	tagVA, tag := e.nextTag()
	if err := e.keys.Seal(e.m[o:o+n], tag, p); err != nil {
		return err
	}
	signVA, sign := e.nextSign()
	return e.s.SecDecrypt(e.keys, dst, sharedVA+uint64(o), n, tagVA, signVA, sign)
}

// run sends what was added and waits for the engine.
func (e *sec) run() error {
	e.seq++
	signVA, sign := e.nextSign()
	if err := e.s.SecRelease(e.keys, sharedVA+oSem, e.seq, signVA, sign); err != nil {
		return err
	}
	o := oSecPush + 1024*(int(e.put)%16)
	if len(e.s.B) > 1024 {
		return errors.New("pushbuffer too long")
	}
	copy(e.m[o:], e.s.B)
	binary.LittleEndian.PutUint64(e.m[oSecQueue+8*int(e.put):], gpucc.GPEntry(sharedVA+uint64(o), len(e.s.B)))
	e.s.B = nil
	e.put = (e.put + 1) % entries
	t := time.Now()
	atomic.StoreUint32(word(e.m, oSecUserd+0x8c), e.put)
	ring(e.r, e.token)
	if !until(word(e.m, oSem), e.seq, nil) {
		return &refusal{e.channel, fmt.Sprintf("the security engine did not answer in %v (message %d; its queue: read to %d, ends at %d)",
			patience, e.seq, atomic.LoadUint32(word(e.m, oSecUserd+0x88)), e.put)}
	}
	if e.wait = time.Since(t); e.wait > 100*time.Millisecond {
		fmt.Printf("    the security engine took %v for message %d\n", e.wait, e.seq)
	}
	return nil
}

// queue is a channel whose queue lies in protected memory: the security
// engine writes every entry.
type queue struct {
	*channel
	e     *sec
	base  uint64
	put   uint32
	last  uint64
	keys  *gpucc.Keys
	n     uint32 // answers
	first uint32 // where its places for them begin, of 64
}

// at is the place of a channel's answer n among its 64 at o. Each channel has its own: two that count for themselves come to
// the same place sooner or later, and one's answer would be lost under the other's.
func (q *queue) at(o int, n uint32) int { return o + 4*int(q.first+n%64) }

func (q *queue) done(n uint32) *uint32 { return word(q.e.m, q.at(oDone, n)) }

func (q *queue) next() gpucc.Next {
	return gpucc.Next{Put: q.base + oUserd + 0x8c, Token: q.token}
}

// end adds the queue's new end: USERD +0x80 holds GET at +8 and PUT at +12.
func (q *queue) end(put uint32) error {
	var ctl [16]byte
	binary.LittleEndian.PutUint32(ctl[8:], put)
	binary.LittleEndian.PutUint32(ctl[12:], put)
	return q.e.in(q.base+oUserd+0x80, ctl[:])
}

// add puts the pushbuffer, its queue entry and the queue's new end into what
// the security engine will do next.
func (q *queue) add(s *gpucc.Stream) error {
	pb := q.base + oPush + 4096*uint64(q.put%pushbuffers)
	if err := q.e.in(pb, s.B); err != nil {
		return err
	}
	return q.entry(pb, len(s.B))
}

// entry is add for n bytes of pushbuffer that are in protected memory.
func (q *queue) entry(pb uint64, n int) error {
	if err := q.slot(pb, n); err != nil {
		return err
	}
	return q.end(q.put)
}

// slot is entry without the queue's new end: the card does not look at it, whoever rings, before put is there.
func (q *queue) slot(pb uint64, n int) error {
	ent := gpucc.GPEntry(pb, n)
	var two [16]byte // the engine writes 16 bytes at a time
	if q.put&1 == 0 {
		binary.LittleEndian.PutUint64(two[:], ent)
	} else {
		binary.LittleEndian.PutUint64(two[:], q.last)
		binary.LittleEndian.PutUint64(two[8:], ent)
	}
	q.last = ent
	if err := q.e.in(q.base+oQueue+8*uint64(q.put&^1), two[:]); err != nil {
		return err
	}
	q.put = (q.put + 1) % entries
	return nil
}

func (q *queue) submit(s *gpucc.Stream) error {
	if err := q.add(s); err != nil {
		return err
	}
	if err := q.e.run(); err != nil {
		return err
	}
	ring(q.e.r, q.token)
	return nil
}

// fix fills the whole queue with one entry for s, and puts its end ahead
// entries past what has run, without ringing.
func (q *queue) fix(s gpucc.Stream, ahead uint32) error {
	if err := q.e.in(q.base+oFixed, s.B); err != nil {
		return err
	}
	all := make([]byte, 8*entries)
	for i := 0; i < entries; i++ {
		binary.LittleEndian.PutUint64(all[8*i:], gpucc.GPEntry(q.base+oFixed, len(s.B)))
	}
	if err := q.e.in(q.base+oQueue, all); err != nil {
		return err
	}
	return q.end((q.put + ahead) % entries)
}

// give adds to s: encrypt n bytes at src for the CPU, and say so.
func (q *queue) give(s *gpucc.Stream, src uint64, n int) {
	s.CopyOut(sharedVA+oOut, src, n, sharedVA+oDone+0x400, sharedVA+oDone+0x500)
	q.say(s)
}

func (q *queue) say(s *gpucc.Stream) {
	q.n++
	note, done := q.at(oNotes, q.n), q.at(oDone, q.n)
	atomic.StoreUint32(word(q.e.m, done), 0)
	atomic.StoreUint32(word(q.e.m, note), q.n)
	s.CopyShared(sharedVA+uint64(done), sharedVA+uint64(note), 4)
}

func (q *queue) said() error {
	if !until(q.done(q.n), q.n, nil) {
		return &refusal{q.channel, "the " + q.name + " did not answer"}
	}
	return nil
}

func (q *queue) take(n int) ([]byte, error) {
	if err := q.said(); err != nil {
		return nil, err
	}
	p, err := q.keys.Open(q.e.m[oOut:oOut+n], q.e.m[oDone+0x400:])
	if err != nil {
		return nil, &refusal{q.channel, err.Error()}
	}
	return p, nil
}

func (q *queue) out(s *gpucc.Stream, src uint64, n int) ([]byte, error) {
	q.give(s, src, n)
	if err := q.submit(s); err != nil {
		return nil, err
	}
	return q.take(n)
}

// ok says what has worked: the probe on its output, a server in its log.
var ok = func(f string, a ...any) { fmt.Printf("ok  "+f+"\n", a...) }

type spread []time.Duration

func (d spread) at(q float64) time.Duration {
	i := int(q * float64(len(d)))
	return d[min(i, len(d)-1)]
}

func (d spread) String() string {
	sort.Slice(d, func(i, j int) bool { return d[i] < d[j] })
	return fmt.Sprintf("median %v, 99%% within %v, worst %v (%d turns)",
		d.at(0.5), d.at(0.99), d[len(d)-1], len(d))
}

type options struct {
	tamper string
	rounds int
	turns  int
	rotate int
	bell   string
	secKey bool
	idle   time.Duration
	again  int
}

// probe is the card, set up.
type probe struct {
	r       *rm
	alone   bool // no other process may have work on the card
	m       []byte
	e       *sec
	c, a, g *queue // copy (answers), copy (messages), compute
	turn    gpucc.Turn
	seen    uint32
	limit   uint64 // the work after which a copy channel's keys are to be changed,
	most    uint64 // and what they may do at all
	secret  []byte
}

// keys takes a new channel's keys. On Blackwell only the security engine's
// channel gets a count buffer: the driver looks at none for a copy channel, and
// never gives one back: it stays mapped in the kernel after the channel is
// gone (confComputeRotationNotifHandler_GB100). Hopper's looks at every one.
func (p *probe) keys(c *channel) (*gpucc.Keys, error) {
	var h uint32
	if c == p.e.channel || driverCounts {
		var err error
		if h, c.count, err = p.r.object(4096, true, false); err != nil { // private: only the driver reads it
			return nil, fmt.Errorf("the count buffer: %w", err)
		}
	}
	k, limit, most, err := p.r.takeKeys(c, h)
	if err != nil {
		return nil, fmt.Errorf("the keys of the %s: %w", c.name, err)
	}
	p.limit, p.most = limit, most
	return k, nil
}

func (p *probe) open() error {
	r, err := newRM()
	if err != nil {
		return err
	}
	p.r = r
	if p.alone {
		pids, err := r.others()
		if err != nil {
			return fmt.Errorf("the processes on the GPU: %w", err)
		}
		if len(pids) > 0 {
			return fmt.Errorf("%w (process %d)", ErrTaken, pids[0])
		}
	}
	ok("driver open as %s", uid())
	if err := r.fullClocks(); err != nil { // before the card's first work
		ok("the card's clocks can't be held at their maximum (%v): it may stop answering while a model loads", err)
	}
	hShared, m, err := r.mem(sharedVA, sharedN, true)
	if err != nil {
		return fmt.Errorf("shared memory: %w", err)
	}
	clear(m)
	p.m = m
	var h [4]uint32
	for i, x := range []struct {
		va uint64
		n  int
	}{{queueVA, queueN}, {pageVA, pageN}, {localVA, localN}, {dataVA, dataN}} {
		if h[i], _, err = r.mem(x.va, x.n, false); err != nil {
			return fmt.Errorf("protected memory: %w", err)
		}
	}

	// the security engine
	sg, err := r.group(engSec2)
	if err != nil {
		return fmt.Errorf("security-engine group: %w", err)
	}
	e := &sec{r: r, m: m}
	p.e = e
	if e.channel, err = r.channel("security-engine channel", sg, gpucc.ClassSec, sharedVA+oSecQueue, entries, hShared, oSecUserd); err != nil {
		return fmt.Errorf("security-engine channel: %w", err)
	}
	if err = r.start(sg, true); err != nil {
		return err
	}
	if e.keys, err = p.keys(e.channel); err != nil {
		return err
	}
	p.secret = make([]byte, 64)
	rand.Read(p.secret)
	if err = e.in(dataVA, p.secret); err != nil {
		return err
	}
	if err = e.in(queueVA, make([]byte, queueN)); err != nil { // clean queues
		return err
	}
	if err = e.run(); err != nil {
		return err
	}
	ok("a security-engine channel, its keys and count buffer; new keys due after %d GB", p.limit*16/1e9)

	// two copy channels on one engine that encrypts
	engine := uint32(0)
	for i := uint32(0); i < 10 && engine == 0; i++ {
		b := r.params(8)
		p32(b, 0, engCopy0+i)
		if r.control(r.sub, 0x20802a03, b) == nil && b[5]&4 != 0 {
			engine = engCopy0 + i
		}
	}
	if engine == 0 {
		return errors.New("no copy engine that encrypts")
	}
	cg, err := r.group(engine)
	if err != nil {
		return fmt.Errorf("copy group: %w", err)
	}
	gg, err := r.group(engGraphics)
	if err != nil {
		return fmt.Errorf("compute group: %w", err)
	}
	for i, x := range []struct {
		q     **queue
		name  string
		g     *group
		class uint32
	}{{&p.c, "answer channel", cg, gpucc.ClassCopy}, {&p.a, "message channel", cg, gpucc.ClassCopy}, {&p.g, "compute channel", gg, gpucc.ClassCompute}} {
		off := uint64(i) * stride
		q := &queue{e: e, base: queueVA + off, first: 64 * uint32(i)}
		if q.channel, err = r.channel(x.name, x.g, x.class, q.base+oQueue, entries, h[0], off+oUserd); err != nil {
			return fmt.Errorf("%s: %w", x.name, err)
		}
		*x.q = q
	}
	for _, g := range []*group{cg, gg} {
		if err = r.start(g, true); err != nil {
			return err
		}
	}
	for _, q := range []*queue{p.c, p.a} {
		if q.keys, err = p.keys(q.channel); err != nil {
			return err
		}
	}
	ok("two copy channels on engine %d and a compute channel, their queues in protected memory", engine-engCopy0)
	return nil
}

// first: each copy channel says that it runs, then one copy both ways, then
// one launch.
func (p *probe) first() error {
	for _, q := range []*queue{p.a, p.c} {
		var s gpucc.Stream
		s.Object(gpucc.ClassCopy)
		q.say(&s)
		if err := q.submit(&s); err != nil {
			return err
		}
		if err := q.said(); err != nil {
			return err
		}
	}
	var s gpucc.Stream
	got, err := p.c.out(&s, dataVA, 64)
	if err != nil {
		return err
	}
	if !bytes.Equal(got, p.secret) {
		return errors.New("64 bytes came back changed")
	}
	big := make([]byte, 4096)
	rand.Read(big)
	if err = p.c.keys.Seal(p.m[oIn:oIn+4096], p.m[oIn-16:], big); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.CopyIn(dataVA+0x1000, sharedVA+oIn, 4096, sharedVA+oIn-16)
	if got, err = p.c.out(&s, dataVA+0x1000, 4096); err != nil {
		return err
	}
	if !bytes.Equal(got, big) {
		return errors.New("4 KiB through the copy engine came back changed")
	}
	ok("64 bytes in by the security engine and out by the copy engine, 4 KiB in and out by the copy engine: the same")

	s = gpucc.Stream{}
	s.ComputeSetup(localVA)
	s.Release(queueVA+oSetup, 1)
	if err = p.g.add(&s); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Wait(queueVA+oSetup, 1)
	p.c.give(&s, queueVA+oSetup, 32)
	if err = p.c.submit(&s); err != nil {
		return err
	}
	ring(p.r, p.g.token)
	if _, err = p.c.take(32); err != nil {
		return err
	}
	full := append(bytes.Clone(page), make([]byte, 0x2000)...)
	for i := pOut; i < pOut+1024; i++ {
		full[i] = 0xee // so the answer can only be the kernel's
	}
	if err = p.e.in(pageVA, full); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Launch(pageVA + pLaunch)
	if err = p.g.submit(&s); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Wait(pageVA+pSem, 1)
	s.Release(pageVA+pSem, 0)
	if got, err = p.c.out(&s, pageVA+pOut, 1024); err != nil {
		return err
	}
	for i := 0; i < 256; i++ {
		if v := binary.LittleEndian.Uint32(got[4*i:]); v != uint32(3*i+0x1000) {
			return fmt.Errorf("thread %d gave %#x, not %#x", i, v, 3*i+0x1000)
		}
	}
	if bytes.Contains(p.m, got[:32]) || bytes.Contains(p.m, p.secret[:32]) || bytes.Contains(p.m, page[0x1000:0x1020]) {
		return errors.New("clear text in shared memory")
	}
	ok("the kernel ran: 256 of 256 results right; no secret, code or result in the clear in shared memory")
	return nil
}

// args is the message of a turn: the kernel's arguments. The kernel adds the
// token to 3 times its thread, so the answer shows that this message was read.
func args(token uint32) []byte {
	b := make([]byte, 32)
	p64(b, 0, pageVA+pOut)
	p32(b, 8, token)
	return b
}

func right(got []byte, token uint32) error {
	for i := uint32(0); i < 8; i++ {
		if v := g32(got, int(4*i)); v != token+3*i {
			return fmt.Errorf("token %#x: thread %d gave %#x", token, i, v)
		}
	}
	return nil
}

// simple runs n turns with every submission through the security engine: in
// one push of its own for both channels, or in two.
func (p *probe) simple(n int, pushes int) (spread, error) {
	var d spread
	var tok [4]byte
	for i := 0; i < n; i++ {
		rand.Read(tok[:])
		token := g32(tok[:], 0)
		t := time.Now()
		if err := p.e.in(pageVA+pArgs, args(token)); err != nil {
			return nil, err
		}
		var s, a gpucc.Stream
		s.Launch(pageVA + pLaunch)
		if err := p.g.add(&s); err != nil {
			return nil, err
		}
		if pushes == 2 {
			if err := p.e.run(); err != nil {
				return nil, err
			}
			ring(p.r, p.g.token)
		}
		a.Wait(pageVA+pSem, 1)
		a.Release(pageVA+pSem, 0)
		p.c.give(&a, pageVA+pOut, 32)
		if err := p.c.add(&a); err != nil {
			return nil, err
		}
		if err := p.e.run(); err != nil {
			return nil, err
		}
		if pushes == 1 {
			ring(p.r, p.g.token)
		}
		ring(p.r, p.c.token)
		got, err := p.c.take(32)
		if err != nil {
			return nil, err
		}
		d = append(d, time.Since(t))
		if err := right(got, token); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// fix sets the fixed turn up; from then on the security engine is not used.
func (p *probe) fix(bell bool) error {
	const o = sharedVA + oTurn
	p.turn = gpucc.Turn{Size: 32,
		In: o, InTag: o + 0x100, State: pageVA + pArgs, Done: pageVA + pSem, Answer: pageVA + pOut,
		Out: o + 0x200, OutTag: o + 0x300, OutIV: o + 0x400, Note: o + 0x500, Seen: o + 0x600,
		Entries: entries, First: p.a.next(), Compute: p.g.next(), Second: p.c.next()}
	if bell {
		p.turn.Doorbell = bellVA + 0x90
	}
	var work gpucc.Stream
	work.Launch(pageVA + pLaunch)
	if err := p.a.fix(p.turn.Take(), 1); err != nil {
		return err
	}
	if err := p.g.fix(work, 0); err != nil {
		return err
	}
	if err := p.c.fix(p.turn.Give(), 0); err != nil {
		return err
	}
	return p.e.run()
}

// token runs one fixed turn.
func (p *probe) token(token uint32) ([]byte, error) {
	m := p.m[oTurn:]
	if err := p.a.keys.Seal(m[:32], m[0x100:], args(token)); err != nil {
		return nil, err
	}
	return p.answer()
}

func (p *probe) answer() ([]byte, error) {
	m := p.m[oTurn:]
	p.seen++
	atomic.StoreUint32(word(m, 0x500), p.seen)
	ring(p.r, p.a.token)
	var again func()
	if p.turn.Doorbell == 0 {
		again = func() { ring(p.r, p.g.token); ring(p.r, p.c.token) }
	}
	if !until(word(m, 0x600), p.seen, again) {
		return nil, &refusal{p.a.channel, "no answer to a message"}
	}
	got, err := p.c.keys.Open(m[0x200:0x200+p.turn.Size], m[0x300:])
	if err != nil {
		return nil, &refusal{p.c.channel, err.Error()}
	}
	return got, nil
}

func (p *probe) fixed(n int) (spread, error) {
	d := make(spread, 0, n)
	var tok [4]byte
	for i := 0; i < n; i++ {
		rand.Read(tok[:])
		token := g32(tok[:], 0)
		t := time.Now()
		got, err := p.token(token)
		if err != nil {
			return nil, err
		}
		d = append(d, time.Since(t))
		if err := right(got, token); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// rotations: new IVs, then new keys, with turns between all of them.
func (p *probe) rotations(n int) error {
	turns := func(when string) error {
		if _, err := p.fixed(20); err != nil {
			return fmt.Errorf("%s: %w", when, err)
		}
		return nil
	}
	var ivs, keys spread
	for i := 0; i < n; i++ {
		for _, x := range []struct {
			q    *queue
			in   bool
			what string
		}{{p.a, true, "a new IV for messages"}, {p.c, false, "a new IV for answers"}} {
			t := time.Now()
			if err := p.r.newIV(x.q.channel, x.q.keys, x.in); err != nil {
				return fmt.Errorf("%s: %w", x.what, err)
			}
			ivs = append(ivs, time.Since(t))
			if err := turns("after " + x.what); err != nil {
				return err
			}
		}
		oldA, oldC := p.a.keys, p.c.keys
		if _, _, due := oldA.Due(1); !due {
			return errors.New("nothing was counted")
		}
		if driverCounts {
			continue // the driver says when, and refuses it before
		}
		t := time.Now()
		if err := p.r.newKeys(p.a.channel, p.c.channel); err != nil {
			return fmt.Errorf("new keys: %w", err)
		}
		for _, q := range []*queue{p.c, p.a} {
			k, _, _, err := p.r.takeKeys(q.channel, 0)
			if err != nil {
				return fmt.Errorf("the new keys: %w", err)
			}
			q.keys = k
		}
		keys = append(keys, time.Since(t))
		if p.a.keys.Same(oldA) || p.c.keys.Same(oldC) || p.a.keys.Same(p.c.keys) {
			return errors.New("a key did not change")
		}
		if err := turns("after new keys"); err != nil {
			return err
		}
		m := p.m[oTurn:]
		if _, err := oldC.Open(m[0x200:0x220], m[0x300:]); err == nil {
			return errors.New("an old key opened a new answer")
		}
	}
	if ok("a new IV, %d times each way, and 20 right turns after each: %v", n, ivs); driverCounts {
		return nil
	}
	ok("%d times: new keys for both channels, and 20 right turns after them", n)
	ok("new keys: %v", keys)
	return nil
}

func g64(b []byte, o int) uint64 { return binary.LittleEndian.Uint64(b[o:]) }

func (p *probe) run(o options) error {
	if err := p.open(); err != nil {
		return err
	}
	if err := p.first(); err != nil {
		return err
	}
	for _, pushes := range []int{2, 1} {
		d, err := p.simple(o.rounds, pushes)
		if err != nil {
			return err
		}
		ok("the simple way, %d security-engine pushes a token: %v", pushes, d)
	}
	bell := o.bell == "gpu"
	if bell {
		if err := p.r.gpuDoorbell(bellVA); err != nil {
			fmt.Printf("    the doorbells cannot be mapped for the GPU (%v): the CPU rings them\n", err)
			bell = false
		}
	}
	if err := p.fix(bell); err != nil {
		return err
	}
	d, err := p.fixed(o.turns)
	if err != nil {
		return err
	}
	who := "the CPU"
	if bell {
		who = "the GPU"
	}
	ok("the fixed schedule, two messages a token, %s ringing: %v", who, d)
	if o.rotate > 0 {
		if err := p.rotations(o.rotate); err != nil {
			return err
		}
		if d, err = p.fixed(o.turns); err != nil {
			return err
		}
		ok("the fixed schedule after them: %v", d)
	}
	for i := 1; i <= o.again; i++ { // does the card still answer after a rest?
		for left := o.idle; left > 0; left -= 5 * time.Second {
			time.Sleep(min(left, 5*time.Second))
			fmt.Println("    idle")
		}
		t := time.Now()
		if err := p.e.in(dataVA, p.secret); err != nil {
			return err
		}
		if err := p.e.run(); err != nil {
			return fmt.Errorf("after rest %d: %w", i, err)
		}
		took := time.Since(t)
		if d, err = p.fixed(o.turns); err != nil {
			return fmt.Errorf("after rest %d: %w", i, err)
		}
		ok("after rest %d of %v: the security engine in %v, the fixed schedule %v", i, o.idle, took, d)
	}
	if o.secKey && driverCounts {
		return errors.New("the security engine's key: on this card the driver says when")
	}
	if o.secKey {
		old := p.e.keys
		if err := p.r.newKeys(p.e.channel); err != nil {
			return fmt.Errorf("new security-engine keys: %w", err)
		}
		k, _, _, err := p.r.takeKeys(p.e.channel, 0)
		if err != nil {
			return fmt.Errorf("new security-engine keys: %w", err)
		}
		p.e.keys = k
		if k.Same(old) {
			return errors.New("the security engine's key did not change")
		}
		if err := p.e.in(dataVA, p.secret); err != nil {
			return err
		}
		if err := p.e.run(); err != nil {
			return err
		}
		ok("new keys for the security engine, and a message taken after them")
	}
	m := p.m[oTurn:]
	switch o.tamper {
	case "":
		return nil
	case "copy":
		if err := p.a.keys.Seal(m[:32], m[0x100:], args(1)); err != nil {
			return err
		}
		m[0x100] ^= 1
		_, err = p.answer()
	case "security":
		if err := p.e.in(dataVA, make([]byte, 64)); err != nil {
			return err
		}
		p.m[oTags+16*((p.e.tag-1)%128)] ^= 1
		err = p.e.run()
	default:
		return fmt.Errorf("-tamper %s", o.tamper)
	}
	if err == nil {
		return errors.New("a changed message was taken")
	}
	ok("a message with one bit of its tag changed: refused")
	return err
}

// The child's last words before it gives the card back, and how it ends.
const (
	verdict  = "end "
	exitFail = 1
	exitLost = 3 // the card's session is over
)

func child(o options) {
	runtime.LockOSThread()
	debug.SetGCPercent(-1) // the times are the card's
	p := &probe{}
	err := p.run(o)
	code, word := 0, "PASS"
	var failed *channel
	var ref *refusal
	switch {
	case errors.As(err, &ref):
		code, word, failed = exitLost, "REFUSED "+err.Error(), ref.c
	case err != nil:
		code, word = exitFail, "FAIL "+err.Error()
	}
	fmt.Println(verdict + word)
	if p.r != nil && p.r.root != 0 {
		p.r.close(failed)
	}
	os.Exit(code)
}

// supervise runs the child and always ends: soon after the child's verdict,
// or when it has said nothing for quiet.
func supervise(quiet, grace time.Duration) int {
	kill := func(p *os.Process) { p.Signal(syscall.SIGKILL) }
	return superviseWith(quiet, grace, kill)
}

func scan(f *os.File) <-chan string {
	said := make(chan string, 256)
	go func() {
		lines.Each(f, func(l string) { said <- l })
		close(said)
	}()
	return said
}

func wait(cmd *exec.Cmd) <-chan struct{} {
	gone := make(chan struct{})
	go func() { cmd.Wait(); close(gone) }()
	return gone
}

func superviseWith(quiet, grace time.Duration, kill func(*os.Process)) int {
	self, err := os.Executable()
	if err != nil {
		fmt.Println("FAIL", err)
		return exitFail
	}
	cmd := exec.Command(self, os.Args[1:]...)
	cmd.Env = append(os.Environ(), "GPUCC_CHILD=1")
	out, w, err := os.Pipe()
	if err != nil {
		fmt.Println("FAIL", err)
		return exitFail
	}
	// Nothing of the caller's: a child stuck in the driver would hold it open.
	cmd.Stdout, cmd.Stderr = w, w
	if err := cmd.Start(); err != nil {
		fmt.Println("FAIL", err)
		return exitFail
	}
	w.Close()
	said, limit := "", time.NewTimer(quiet)
	lines, gone, killed := scan(out), wait(cmd), false
	for lines != nil || gone != nil {
		select {
		case l, more := <-lines:
			if !more {
				lines = nil
				continue
			}
			if v, is := strings.CutPrefix(l, verdict); is {
				said = v
				limit.Reset(grace)
			} else {
				if said == "" {
					limit.Reset(quiet)
				}
				fmt.Println(l)
			}
		case <-gone:
			gone = nil
		case <-limit.C:
			killed = true
			kill(cmd.Process)
			if said == "" {
				said = fmt.Sprintf("REFUSED no word for %v", quiet)
			}
			select {
			case <-gone:
			case <-time.After(2 * time.Second):
				fmt.Printf("%s\nThe driver has not given the card back after %v: process %d ends when it does. The card needs a reset.\n",
					said, grace, cmd.Process.Pid)
				return exitLost
			}
			lines, gone = nil, nil
		}
	}
	code := cmd.ProcessState.ExitCode()
	if said == "" {
		said, code = "FAIL "+cmd.ProcessState.String(), exitFail
	}
	fmt.Println(said)
	if killed {
		fmt.Printf("The work was stopped: it had not ended %v after that.\n", grace)
	}
	if killed || strings.HasPrefix(said, "REFUSED") {
		code = exitLost
	}
	return code
}

// ProbeMain is server/cmd/gpucc-probe: the smallest proof that TIE can start
// work of its own on an NVIDIA GPU in confidential mode (docs/GPU-CC.md).
// Without a library of NVIDIA's it opens a security-engine channel, two copy
// channels and a compute channel, sends data into protected memory and back,
// encrypted both ways, launches a kernel with a known result, runs many
// tokens' worth of turns in two ways and times them, and rotates IVs and keys
// in between. Driver 595.
//
// The work runs in a child process, so that the program ends and says why
// even when the driver does not let go of the card.
func ProbeMain() {
	var o options
	flag.StringVar(&o.tamper, "tamper", "", "last, send the `engine` (security, copy) a changed message; the card may need a reset after it")
	flag.IntVar(&o.rounds, "rounds", 200, "turns of the simple way")
	flag.IntVar(&o.turns, "turns", 2000, "turns of the fixed schedule")
	flag.IntVar(&o.rotate, "rotate", 3, "how often to rotate the IVs and the keys")
	flag.StringVar(&o.bell, "bell", "gpu", "who rings for the compute and the answer channel in the fixed schedule: `gpu` or cpu")
	flag.BoolVar(&o.secKey, "security-key", false, "also rotate the security engine's key, which every user process on the card shares")
	flag.IntVar(&o.again, "again", 0, "then rest and go on, this many times, in the same session")
	flag.DurationVar(&o.idle, "idle", 15*time.Second, "how long each rest is")
	flag.DurationVar(&patience, "patience", patience, "how long the card may take for one answer")
	quiet := flag.Duration("quiet", 30*time.Second, "end after the work has said nothing for this long")
	grace := flag.Duration("grace", 20*time.Second, "how long the driver may take to give the card back")
	flag.Parse()
	if os.Getenv("GPUCC_CHILD") != "" {
		child(o)
	}
	os.Exit(supervise(*quiet, *grace))
}
