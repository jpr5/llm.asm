// gpucc-probe: the smallest proof that TIE can start work of its own on an
// NVIDIA GPU in confidential mode (docs/GPU-CC.md). Without a library of
// NVIDIA's it opens a security-engine channel, a copy channel and a compute
// channel, sends 64 bytes and then 4 KiB into protected memory and back,
// encrypted both ways, launches one kernel with a known result, and last
// changes a message to see it refused. Driver 595.
package main

import (
	"bytes"
	"crypto/rand"
	_ "embed"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"sync/atomic"
	"time"
	"unsafe"

	"llm-asm/server/internal/gpucc"
)

//go:embed launch.bin
var page []byte // gpu/cc/page.asm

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
	notifyVA = 0x1050000000
	notifyN  = 1 << 20

	entries = 512

	// shared memory
	oSecQueue = 0x0
	oSecUserd = 0x1000
	oSecPush  = 0x2000 // 16 pushbuffers of 1 KiB, then signatures
	oSem      = 0x8000
	oTags     = 0x9000
	oNotes    = 0xa000 // 64 values the copy engine copies out as "done"
	oDone     = 0xb000
	oText     = 0x10000 // 1 MiB of ciphertext in turns
	oIn       = 0x400000
	oOut      = 0x800000

	// protected memory, per channel
	oQueue = 0x0
	oUserd = 0x2000
	oPush  = 0x4000 // 16 pushbuffers of 4 KiB
	stride = 0x20000

	oSetup = 0x80000 // a semaphore
)

type sec struct {
	r     *rm
	m     []byte
	keys  *gpucc.Keys
	token uint32
	put   uint32
	seq   uint32
	text  int // next ciphertext
	tag   int
	sign  int
	s     gpucc.Stream
	wait  time.Duration
}

func word(b []byte, o int) *uint32 { return (*uint32)(unsafe.Pointer(&b[o])) }

func ring(r *rm, token uint32) { atomic.StoreUint32(r.doorbell, token) }

func until(p *uint32, v uint32) error {
	for t := time.Now(); atomic.LoadUint32(p) != v; {
		if time.Since(t) > 5*time.Second {
			return fmt.Errorf("no answer in 5 s (%#x, not %#x)", atomic.LoadUint32(p), v)
		}
	}
	return nil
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
	err := until(word(e.m, oSem), e.seq)
	e.wait = time.Since(t)
	return err
}

// queue is a channel whose queue lies in protected memory: the security
// engine writes every entry.
type queue struct {
	e     *sec
	base  uint64
	token uint32
	put   uint32
	last  uint64
}

// submit puts the pushbuffer, the queue entry and the new end of the queue
// into protected memory, then rings.
func (q *queue) submit(s *gpucc.Stream) error {
	pb := q.base + oPush + 4096*uint64(q.put%16)
	if err := q.e.in(pb, s.B); err != nil {
		return err
	}
	ent := gpucc.GPEntry(pb, len(s.B))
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
	var ctl [16]byte // USERD +0x80: GET at +8, PUT at +12
	binary.LittleEndian.PutUint32(ctl[8:], q.put)
	binary.LittleEndian.PutUint32(ctl[12:], q.put)
	if err := q.e.in(q.base+oUserd+0x80, ctl[:]); err != nil {
		return err
	}
	if err := q.e.run(); err != nil {
		return fmt.Errorf("the launch through the security engine: %w", err)
	}
	ring(q.e.r, q.token)
	return nil
}

type copier struct {
	queue
	keys *gpucc.Keys
	n    uint32
}

// out runs s, then encrypts n bytes at src for the CPU and opens them.
func (c *copier) out(s *gpucc.Stream, src uint64, n int) ([]byte, error) {
	c.n++
	note, done := oNotes+4*int(c.n%64), oDone+4*int(c.n%64)
	atomic.StoreUint32(word(c.e.m, done), 0)
	atomic.StoreUint32(word(c.e.m, note), c.n)
	s.CopyOut(sharedVA+oOut, src, n, sharedVA+oDone+0x400, sharedVA+oDone+0x500)
	s.CopyShared(sharedVA+uint64(done), sharedVA+uint64(note), 4)
	if err := c.submit(s); err != nil {
		return nil, err
	}
	if err := until(word(c.e.m, done), c.n); err != nil {
		return nil, fmt.Errorf("the copy engine: %w", err)
	}
	iv := c.e.m[oDone+0x500:][:12]
	if g := binary.LittleEndian.Uint32(iv); g != c.n {
		fmt.Printf("   note: the card wrote IV %x for message %d\n", iv, c.n)
	}
	return c.keys.Open(c.e.m[oOut:oOut+n], c.e.m[oDone+0x400:])
}

func (r *rm) keys(ch uint32) (*gpucc.Keys, uint64, error) {
	b := r.params(144)
	if err := r.control(ch, 0xc56f010b, b); err != nil {
		return nil, 0, err
	}
	limit := binary.LittleEndian.Uint64(b[136:])
	k, err := gpucc.ParseKeys(b)
	return k, limit, err
}

func ok(f string, a ...any) { fmt.Printf("ok  "+f+"\n", a...) }

func median(d []time.Duration) time.Duration {
	sort.Slice(d, func(i, j int) bool { return d[i] < d[j] })
	return d[len(d)/2]
}

func run(tamper string, rounds int) (err error) {
	r, err := newRM()
	if err != nil {
		return err
	}
	ok("driver open as %s", uid())
	hShared, m, err := r.mem(sharedVA, sharedN, true)
	if err != nil {
		return fmt.Errorf("shared memory: %w", err)
	}
	clear(m)
	hNotify, notes, err := r.mem(notifyVA, notifyN, true)
	if err != nil {
		return fmt.Errorf("notifiers: %w", err)
	}
	clear(notes)
	defer func() {
		if err != nil {
			for i := 0; i < 4; i++ {
				fmt.Printf("    notifier %d: % x\n", i, notes[i*16:][:16])
			}
		}
	}()
	var h [4]uint32
	for i, x := range []struct {
		va uint64
		n  int
	}{{queueVA, queueN}, {pageVA, pageN}, {localVA, localN}, {dataVA, dataN}} {
		if h[i], _, err = r.mem(x.va, x.n, false); err != nil {
			return fmt.Errorf("protected memory: %w", err)
		}
	}
	ok("shared and protected memory")

	// 1. the security engine
	e := &sec{r: r, m: m}
	_, ch, token, err := r.channel(engSec2, gpucc.ClassSec, sharedVA+oSecQueue, entries, hShared, oSecUserd, hNotify)
	if err != nil {
		return fmt.Errorf("security-engine channel: %w", err)
	}
	e.token = token
	var limit uint64
	if e.keys, limit, err = r.keys(ch); err != nil {
		return fmt.Errorf("its keys: %w", err)
	}
	if !e.keys.Signs() {
		return errors.New("a security-engine channel without a signing key")
	}
	ok("a security-engine channel and its keys (new keys due after %d GB)", limit*16/1e9)
	secret := make([]byte, 64)
	rand.Read(secret)
	if err = e.in(dataVA, secret); err != nil {
		return err
	}
	if err = e.run(); err != nil {
		return fmt.Errorf("the first decryption: %w", err)
	}
	ok("64 bytes decrypted into protected memory by the security engine, %v", e.wait)
	if err = e.in(queueVA, make([]byte, queueN)); err != nil { // clean queues
		return err
	}
	if err = e.run(); err != nil {
		return fmt.Errorf("2 MiB: %w", err)
	}
	ok("2 MiB decrypted by the security engine, %v (%.2f GB/s)", e.wait, queueN/e.wait.Seconds()/1e9)

	// 2. a copy engine that encrypts
	engine := uint32(0)
	for i := uint32(0); i < 10; i++ {
		b := r.params(8)
		p32(b, 0, engCopy0+i)
		if r.control(r.sub, 0x20802a03, b) != nil {
			continue
		}
		fmt.Printf("    copy engine %d: capabilities %02x %02x\n", i, b[4], b[5])
		if b[5]&4 != 0 && engine == 0 {
			engine = engCopy0 + i
		}
	}
	if engine == 0 {
		return errors.New("no copy engine that encrypts")
	}
	c := &copier{queue: queue{e: e, base: queueVA}}
	if _, ch, c.token, err = r.channel(engine, gpucc.ClassCopy, c.base+oQueue, entries, h[0], oUserd, hNotify); err != nil {
		return fmt.Errorf("copy channel: %w", err)
	}
	if c.keys, _, err = r.keys(ch); err != nil {
		return fmt.Errorf("its keys: %w", err)
	}
	ok("a copy channel on engine %d, its queue in protected memory, and its keys", engine-engCopy0)
	var s gpucc.Stream
	s.Object(gpucc.ClassCopy)
	got, err := c.out(&s, dataVA, 64)
	if err != nil {
		return err
	}
	if !bytes.Equal(got, secret) {
		return fmt.Errorf("came back changed: %x, not %x", got, secret)
	}
	ok("the 64 bytes came back encrypted and are the same")
	big := make([]byte, 4096)
	rand.Read(big)
	if err = c.keys.Seal(m[oIn:oIn+4096], m[oIn-16:], big); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.CopyIn(dataVA+0x1000, sharedVA+oIn, 4096, sharedVA+oIn-16)
	if got, err = c.out(&s, dataVA+0x1000, 4096); err != nil {
		return err
	}
	if !bytes.Equal(got, big) {
		return errors.New("4 KiB through the copy engine came back changed")
	}
	ok("4 KiB in and out through the copy engine, the same")

	// 3. one launch
	g := &queue{e: e, base: queueVA + stride}
	if _, _, g.token, err = r.channel(engGraphics, gpucc.ClassCompute, g.base+oQueue, entries, h[0], stride+oUserd, hNotify); err != nil {
		return fmt.Errorf("compute channel: %w", err)
	}
	ok("a compute channel, its queue in protected memory")
	s = gpucc.Stream{}
	s.ComputeSetup(localVA)
	s.Release(queueVA+oSetup, 1)
	if err = g.submit(&s); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Wait(queueVA+oSetup, 1)
	if _, err = c.out(&s, queueVA+oSetup, 32); err != nil {
		return fmt.Errorf("the compute channel's first work: %w", err)
	}
	ok("the compute channel runs")
	full := append(bytes.Clone(page), make([]byte, 0x2000)...)
	for i := 0x3000; i < 0x3400; i++ {
		full[i] = 0xee // so the answer can only be the kernel's
	}
	if err = e.in(pageVA, full); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Launch(pageVA + 0x500)
	t := time.Now()
	if err = g.submit(&s); err != nil {
		return err
	}
	s = gpucc.Stream{}
	s.Wait(pageVA+0x2000, 1)
	if got, err = c.out(&s, pageVA+0x3000, 1024); err != nil {
		return fmt.Errorf("the launch: %w", err)
	}
	took := time.Since(t)
	for i := 0; i < 256; i++ {
		if v := binary.LittleEndian.Uint32(got[4*i:]); v != uint32(3*i+0x1000) {
			return fmt.Errorf("thread %d gave %#x, not %#x", i, v, 3*i+0x1000)
		}
	}
	ok("the kernel ran: 256 of 256 results right, %v from the first byte sent to the last read", took)
	if bytes.Contains(m, got[:32]) || bytes.Contains(m, secret[:32]) || bytes.Contains(m, page[0x1000:0x1020]) {
		return errors.New("clear text in shared memory")
	}
	ok("no secret, code or result in the clear in shared memory")

	// 4. times
	var ds, dc []time.Duration
	for i := 0; i < rounds; i++ {
		if err = e.in(dataVA, secret); err != nil {
			return err
		}
		if err = e.run(); err != nil {
			return err
		}
		ds = append(ds, e.wait)
		s = gpucc.Stream{}
		t := time.Now()
		if got, err = c.out(&s, dataVA, 32); err != nil {
			return err
		}
		if !bytes.Equal(got, secret[:32]) {
			return fmt.Errorf("round %d came back changed", i)
		}
		dc = append(dc, time.Since(t))
	}
	ok("%d rounds: 64 bytes in by the security engine %v (median); a copy channel's launch through it (3 decryptions) with 32 bytes out %v",
		rounds, median(ds), median(dc))

	// how fast a model could go in: 4 MiB at a time, without the CPU's part
	load := make([]byte, 4<<20)
	rand.Read(load)
	var dl []time.Duration
	for i := 0; i < 20; i++ {
		if err = c.keys.Seal(m[oIn:oIn+len(load)], m[oIn-16:], load); err != nil {
			return err
		}
		s = gpucc.Stream{}
		s.CopyIn(dataVA, sharedVA+oIn, len(load), sharedVA+oIn-16)
		t := time.Now()
		if got, err = c.out(&s, dataVA+4<<20-32, 32); err != nil {
			return err
		}
		dl = append(dl, time.Since(t))
		if !bytes.Equal(got, load[len(load)-32:]) {
			return errors.New("4 MiB came in changed")
		}
	}
	d := median(dl)
	ok("4 MiB in by the copy engine %v (median, its launch included), %.1f GB/s", d, float64(len(load))/(d-median(dc)).Seconds()/1e9)

	// 5. a changed message: refused, and the channel does not live on
	switch tamper {
	case "copy":
		if err = c.keys.Seal(m[oIn:oIn+32], m[oIn-16:], secret[:32]); err != nil {
			return err
		}
		m[oIn-16] ^= 1
		s = gpucc.Stream{}
		s.CopyIn(dataVA, sharedVA+oIn, 32, sharedVA+oIn-16)
		if _, e := c.out(&s, dataVA, 32); e == nil {
			return errors.New("a changed message was taken")
		}
	case "security":
		if err = e.in(dataVA, make([]byte, 64)); err != nil {
			return err
		}
		m[oTags+16*((e.tag-1)%128)] ^= 1
		if e.run() == nil {
			return errors.New("a changed message was taken")
		}
	case "":
		return nil
	default:
		return fmt.Errorf("-tamper %s", tamper)
	}
	ok("a message to the %s engine with one bit of its tag changed: refused", tamper)
	return nil
}

func main() {
	tamper := flag.String("tamper", "", "last, send the `engine` (security, copy) a changed message; the card may need a reset after it")
	rounds := flag.Int("rounds", 200, "how many times to measure")
	flag.Parse()
	if err := run(*tamper, *rounds); err != nil {
		fmt.Println("FAIL", err)
		os.Exit(1)
	}
	fmt.Println("PASS")
}
