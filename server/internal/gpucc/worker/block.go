//go:build linux && amd64

// Package worker is the server's end of the calls that the GPU engine, an
// assembly program of its own, makes to a card in confidential mode
// (gpu/bm/cc/client.asm is the other end; docs/GPU-CC.md). The engine never
// touches the card and never sees a key.
package worker

import (
	"errors"
	"fmt"
	"os"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"
)

// The block, page 0 of a memfd that both map (client.asm has the same).
const (
	bReq, bReqSleep = 0x000, 0x004
	bAns, bAnsSleep = 0x040, 0x044
	bOp             = 0x080
	bArg            = 0x088
	bRes            = 0x0c0
	bSMs, bVRAM     = 0x0f0, 0x0f8
	bNSend, bSend   = 0x100, 0x108
	maxSend         = 64

	opAlloc  = 1
	opDMA    = 2
	opSubmit = 3
	opWait   = 4
	opBack   = 5
	opSend   = 6
	opArm    = 7
	opTurn   = 8

	// flags of an allocation, as the engine's own driver has them
	flagCPU = 2

	page = 4096
	// awake is how long it looks before it sleeps: longer than a token takes,
	// so that nobody is woken up while an answer is being written. After polite
	// looks it lets others run between two looks: the engine may need this CPU.
	awake  = 20 * time.Millisecond
	polite = 2000
)

// Range is a piece of the GPU's address space.
type Range struct{ VA, N uint64 }

// GPU is what the engine asks for. Host is the engine's copy of an
// allocation that it may touch; nil for the card's alone. Every error ends
// the engine.
type GPU interface {
	// Alloc gives protected memory at an address of its choice.
	Alloc(n uint64) (va uint64, err error)
	// Send brings bytes into protected memory before anything that follows.
	Send(va uint64, b []byte) error
	// Fetch brings bytes out, after all that was started before.
	Fetch(b []byte, va uint64) error
	// Copy is a copy within protected memory.
	Copy(dst, src uint64, n uint64) error
	// Submit starts a pushbuffer that is in protected memory already.
	Submit(va uint64, dwords int) error
	// Wait returns when the 64-bit word at va, in protected memory, has
	// reached v, and reads the ranges into the slices given with them.
	Wait(va, v uint64, back []Back) error
	// Arm lays a launch out so that Turn can start it with one message: pb, a
	// pushbuffer, makes a chain that ends by setting the 64-bit word done to
	// 1. The n bytes
	// of protected memory at state are the message and the answer.
	Arm(pb []byte, state uint64, n int, done uint64) error
	// Turn runs it once: b goes to the state, and comes back from there. False:
	// something else was started since, and Arm has to come first.
	Turn(b []byte) (bool, error)
}

// Align is what the copy engine can take on its own: what is sent lies on
// such a boundary and is a multiple of it, but for the CPU's copies.
// (gpu/bm/cc/state.inc has both numbers for the engine and the image; scripts/check_copies.py holds these to them)
const Align = 32

// StateMax is the longest message of a turn.
const StateMax = 256

// Back is a range that comes out after each wait.
type Back struct {
	VA uint64
	B  []byte
}

// Block is the shared memory of one engine.
type Block struct {
	File  *os.File // for the engine, as its descriptor 3
	m     []byte
	used  uint64
	hosts []host
	back  []Back
	req   uint32
	state host  // of the launch that is laid out
	Short error // why the last allocation was not given
}

type host struct {
	va uint64
	b  []byte
}

// NewBlock makes the block and room for arena bytes of what the engine and
// the server both touch. sms: the GPU's shader units, for the engine.
func NewBlock(arena int, sms uint32, free uint64) (*Block, error) {
	name := []byte("tie-gpu\x00")
	const memfdCreate, cloexec = 319, 1
	fd, _, e := syscall.Syscall(memfdCreate, uintptr(unsafe.Pointer(&name[0])), cloexec, 0)
	if e != 0 {
		return nil, fmt.Errorf("memfd: %v", e)
	}
	f := os.NewFile(fd, "tie-gpu")
	n := page + (arena+page-1)&^(page-1)
	if err := f.Truncate(int64(n)); err != nil {
		f.Close()
		return nil, err
	}
	m, err := syscall.Mmap(int(fd), 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return nil, err
	}
	b := &Block{File: f, m: m, used: page}
	*b.u32(bSMs), *b.u64(bVRAM) = sms, free
	return b, nil
}

// Close gives the memory back. No engine may run on it any more.
func (b *Block) Close() error {
	syscall.Munmap(b.m)
	return b.File.Close()
}

// pause is the CPU's hint that this is a loop which waits.
func pause()

func (b *Block) u32(o int) *uint32 { return (*uint32)(unsafe.Pointer(&b.m[o])) }
func (b *Block) u64(o int) *uint64 { return (*uint64)(unsafe.Pointer(&b.m[o])) }

const (
	futexWait = 0
	futexWake = 1
)

func futex(p *uint32, op, v uintptr, t *syscall.Timespec) {
	syscall.Syscall6(syscall.SYS_FUTEX, uintptr(unsafe.Pointer(p)), op, v, uintptr(unsafe.Pointer(t)), 0, 0)
}

var errClosed = errors.New("the engine ended")

// next waits for the engine's next call. gone tells that the engine has
// ended; it is asked about twice a second.
func (b *Block) next(gone func() bool) error {
	want := b.req + 1
	for {
		for start, i := time.Now(), 1; i%1024 != 0 || time.Since(start) < awake; i++ {
			if atomic.LoadUint32(b.u32(bReq)) == want {
				b.req = want
				return nil
			}
			if i < polite {
				pause()
			} else {
				syscall.RawSyscall(syscall.SYS_SCHED_YIELD, 0, 0, 0)
			}
		}
		if gone() {
			return errClosed
		}
		atomic.StoreUint32(b.u32(bReqSleep), 1)
		if atomic.LoadUint32(b.u32(bReq)) != want {
			futex(b.u32(bReq), futexWait, uintptr(b.req), &syscall.Timespec{Nsec: 5e8})
		}
		atomic.StoreUint32(b.u32(bReqSleep), 0)
	}
}

func (b *Block) answer(r1, r2 uint64) {
	*b.u64(bRes), *b.u64(bRes + 8) = r1, r2
	atomic.StoreUint32(b.u32(bAns), b.req)
	if atomic.LoadUint32(b.u32(bAnsSleep)) != 0 {
		futex(b.u32(bAns), futexWake, 1, nil)
	}
}

// Host is the engine's copy of a range, whole or not at all: the engine is
// ours, but what it names decides what leaves this process.
func (b *Block) Host(va, n uint64) []byte {
	for _, h := range b.hosts {
		if va >= h.va && va-h.va <= uint64(len(h.b)) && n <= uint64(len(h.b))-(va-h.va) {
			return h.b[va-h.va:][:n:n]
		}
	}
	return nil
}

// Serve answers the engine's calls until it ends or one of them fails. The
// engine then gets a "no", says that it lost the GPU, and ends itself.
func (b *Block) Serve(g GPU, gone func() bool) error {
	for {
		if err := b.next(gone); err != nil {
			if err == errClosed {
				return nil
			}
			return err
		}
		op := *b.u32(bOp)
		a := [3]uint64{*b.u64(bArg), *b.u64(bArg + 8), *b.u64(bArg + 16)}
		r, off, err := b.one(g, op, a)
		if err != nil {
			b.answer(0, 0)
			return fmt.Errorf("the engine's call %d (%#x, %#x, %#x): %w", op, a[0], a[1], a[2], err)
		}
		b.answer(r, off)
	}
}

func (b *Block) one(g GPU, op uint32, a [3]uint64) (r, off uint64, err error) {
	switch op {
	case opAlloc:
		n := (a[0] + page - 1) &^ (page - 1)
		if a[0] == 0 || a[0] > 1<<40 {
			return 0, 0, errors.New("size")
		}
		var h []byte
		if a[1]&flagCPU != 0 {
			if n > uint64(len(b.m))-b.used {
				return 0, 0, errors.New("too much memory that the CPU may touch")
			}
			off = b.used
			b.used += n
			h = b.m[off:b.used:b.used]
		}
		va, err := g.Alloc(n)
		if err != nil { // the engine says that its memory does not suffice, and ends
			b.Short = err
			return 0, 0, nil
		}
		if h != nil {
			b.hosts = append(b.hosts, host{va, h})
		}
		return va, off, nil
	case opDMA:
		dst, src, n := a[0], a[1], a[2]
		if n == 0 {
			return 1, 0, nil
		}
		hd, hs := b.Host(dst, n), b.Host(src, n)
		switch {
		case hd != nil && hs != nil:
			copy(hd, hs)
		case hs != nil:
			err = g.Send(dst, hs)
		case hd != nil:
			err = g.Fetch(hd, src)
		default:
			err = g.Copy(dst, src, n)
		}
		return 1, 0, err
	case opSend:
		return 1, 0, b.send(g)
	case opSubmit:
		if a[1] == 0 || a[1] > 1<<16 {
			return 0, 0, errors.New("size")
		}
		pb := b.Host(a[0], a[1]*4)
		if pb == nil {
			return 0, 0, errors.New("a pushbuffer that the engine does not have")
		}
		if err := b.send(g); err != nil {
			return 0, 0, err
		}
		if err := g.Send(a[0], pb); err != nil {
			return 0, 0, err
		}
		return 1, 0, g.Submit(a[0], int(a[1]))
	case opArm:
		n := a[1] & 0xffffffff
		pb, st := b.Host(a[0], n*4), []byte(nil)
		for _, r := range b.back {
			if r.VA == a[2] {
				st = r.B
			}
		}
		if n == 0 || n > 1024 || pb == nil || len(st) == 0 || len(st) > StateMax || (a[2]|uint64(len(st)))%Align != 0 {
			return 0, 0, errors.New("a launch that the engine does not have")
		}
		if err := b.send(g); err != nil {
			return 0, 0, err
		}
		b.state = host{a[2], st}
		return 1, 0, g.Arm(pb, a[2], len(st), a[0]+a[1]>>32)
	case opTurn:
		if b.state.b == nil {
			return 2, 0, nil
		}
		// the state goes in with the turn; anything else first, the slow way
		for i, n := 0, int(*b.u32(bNSend)); i < n && i < maxSend; i++ {
			if va, size := *b.u64(bSend + 16*i), *b.u64(bSend + 16*i + 8); va < b.state.va || va-b.state.va+size > uint64(len(b.state.b)) {
				return 2, 0, b.send(g)
			}
		}
		done, err := g.Turn(b.state.b)
		if err != nil {
			return 0, 0, err
		}
		if !done {
			return 2, 0, nil
		}
		*b.u32(bNSend) = 0
		return 1, 0, nil
	case opBack:
		h := b.Host(a[0], a[1])
		if h == nil {
			return 0, 0, errors.New("a range that the engine does not have")
		}
		b.back = append(b.back, Back{a[0], h})
		return 1, 0, nil
	case opWait:
		h := b.Host(a[0], 8)
		if h == nil {
			return 0, 0, errors.New("a word that the engine does not have")
		}
		if err := g.Wait(a[0], a[1], b.back); err != nil {
			return 0, 0, err
		}
		*(*uint64)(unsafe.Pointer(&h[0])) = a[1]
		return 1, 0, nil
	}
	return 0, 0, errors.New("no such call")
}

// send takes the ranges that the engine has named since the last time.
func (b *Block) send(g GPU) error {
	n := *b.u32(bNSend)
	if n > maxSend {
		return fmt.Errorf("%d ranges", n)
	}
	for i := 0; i < int(n); i++ {
		va, size := *b.u64(bSend + 16*i), *b.u64(bSend + 16*i + 8)
		h := []byte(nil)
		if size < 1<<40 && va < 1<<56 { // whole blocks; an allocation is made of them
			end := (va + size + Align - 1) &^ (Align - 1)
			va &^= Align - 1
			h = b.Host(va, end-va)
		}
		if h == nil {
			return fmt.Errorf("range %#x, %d bytes: the engine does not have it", va, size)
		}
		if err := g.Send(va, h); err != nil {
			return err
		}
	}
	*b.u32(bNSend) = 0
	return nil
}
