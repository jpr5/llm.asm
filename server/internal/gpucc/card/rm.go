//go:build linux && amd64

package card

import (
	"encoding/binary"
	"fmt"
	"os"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"llm-asm/server/internal/gpucc"
)

// The driver's interface, as kernels/sm86/dense/nvrm.asm uses it (its
// structures and constants are in nvrm_consts.inc there): ioctls on
// /dev/nvidiactl, /dev/nvidia<n> and /dev/nvidia-uvm. No NVIDIA library.

const (
	escCardInfo  = 0xd20046c8
	escFree      = 0xc0104629
	escRegister  = 0xc00446c9
	escControl   = 0xc020462a
	escAlloc     = 0xc020462b
	escMap       = 0xc038464e
	uvmInit      = 0x30000001
	uvmMMInit    = 0x4b
	uvmRegGPU    = 0x25
	uvmRegSpace  = 0x19
	uvmRegChan   = 0x1b
	uvmUnregChan = 0x1c
	uvmExtRange  = 0x49
	uvmMapExt    = 0x21
	uvmChanRange = 0x4000000

	engGraphics = 0x01
	engSec2     = 0x26
	engCopy0    = 0x09
)

type rm struct {
	ctl, uvm, uvm2, dev    int
	node                   string
	root, device, sub, vas uint32
	uuid                   [16]byte
	doorbell               *uint32
	arena                  []byte // parameters: memory Go does not move
	chanVA                 uint64
	open                   []*channel // in the order they were made
}

// group is a channel group on one engine; channel one of its queues.
type group struct {
	engine, h, share uint32
}

type channel struct {
	name  string
	g     *group
	h     uint32
	token uint32
	note  []byte // the driver's notifiers: 0 is the error, 2 (Hopper) that new keys are due
	count []byte // in which the driver is told what the channel has encrypted, or nil
}

func (r *rm) params(n int) []byte {
	b := r.arena[4096 : 4096+n]
	clear(b)
	return b
}

func addr(b []byte) uint64 { return uint64(uintptr(unsafe.Pointer(&b[0]))) }
func p32(b []byte, o int, v uint32) {
	binary.LittleEndian.PutUint32(b[o:], v)
}
func p64(b []byte, o int, v uint64) {
	binary.LittleEndian.PutUint64(b[o:], v)
}
func g32(b []byte, o int) uint32 { return binary.LittleEndian.Uint32(b[o:]) }

// What reaches the machine; the test puts a driver of its own here.
var (
	ioctl    = realIoctl
	openFile = func(path string) (int, error) { return syscall.Open(path, syscall.O_RDWR|syscall.O_CLOEXEC, 0) }
	mapFile  = func(fd, n int) ([]byte, error) {
		return syscall.Mmap(fd, 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	}
	closeFile = syscall.Close
	ring      = func(r *rm, token uint32) { store(r.doorbell, token) }
)

var fence uint32

// store writes a doorbell with an ordinary store. atomic.StoreUint32 is an XCHG on x86-64, which locks the bus for the
// card's register: a card behind an Intel CPU doesn't take that. The locked additions, on ordinary memory, keep the
// order: what was written before is there first, and nothing of the store waits in a write-combining buffer.
//
//go:noinline
func store(p *uint32, v uint32) {
	atomic.AddUint32(&fence, 1)
	*p = v
	atomic.AddUint32(&fence, 1)
}

func realIoctl(fd int, req uint32, b []byte) error {
	_, _, e := syscall.Syscall(syscall.SYS_IOCTL, uintptr(fd), uintptr(req), uintptr(unsafe.Pointer(&b[0])))
	if e != 0 {
		return e
	}
	return nil
}

func status(what string, err error, s uint32) error {
	if err != nil {
		return fmt.Errorf("%s: %w", what, err)
	}
	if s != 0 {
		return fmt.Errorf("%s: %w", what, rmStatus(s))
	}
	return nil
}

// rmStatus is what the driver answered.
type rmStatus uint32

func (s rmStatus) Error() string { return fmt.Sprintf("status %#x", uint32(s)) }

const changing rmStatus = 0x7d // the channel's keys are being changed

func (r *rm) alloc(parent, class uint32, params []byte) (uint32, error) {
	b := r.arena[:32]
	clear(b)
	p32(b, 0, r.root)
	p32(b, 4, parent)
	p32(b, 12, class)
	if params != nil {
		p64(b, 16, addr(params))
		p32(b, 24, uint32(len(params)))
	}
	err := ioctl(r.ctl, escAlloc, b)
	return g32(b, 8), status(fmt.Sprintf("class %#x", class), err, g32(b, 28))
}

func (r *rm) control(object, cmd uint32, params []byte) error {
	b := r.arena[:32]
	clear(b)
	p32(b, 0, r.root)
	p32(b, 4, object)
	p32(b, 8, cmd)
	p64(b, 16, addr(params))
	p32(b, 24, uint32(len(params)))
	err := ioctl(r.ctl, escControl, b)
	return status(fmt.Sprintf("control %#x", cmd), err, g32(b, 28))
}

func (r *rm) free(parent, object uint32) error {
	b := r.arena[:16]
	clear(b)
	p32(b, 0, r.root)
	p32(b, 4, parent)
	p32(b, 8, object)
	err := ioctl(r.ctl, escFree, b)
	return status("free", err, g32(b, 12))
}

func open(path string) (int, error) {
	fd, err := openFile(path)
	if err != nil {
		err = fmt.Errorf("%s: %w", path, err)
	}
	return fd, err
}

func (r *rm) openDev() (int, error) {
	fd, err := open(r.node)
	if err != nil {
		return fd, err
	}
	b := r.params(4)
	p32(b, 0, uint32(r.ctl))
	return fd, status("register fd", ioctl(fd, escRegister, b), 0)
}

// cpu maps n bytes of an object into this process.
func (r *rm) cpu(parent, object uint32, n int, mmio bool) ([]byte, error) {
	fd, err := open("/dev/nvidiactl")
	if mmio {
		closeFile(fd)
		fd, err = r.openDev()
	}
	if err != nil {
		return nil, err
	}
	defer closeFile(fd)
	b := r.params(56)
	p32(b, 0, r.root)
	p32(b, 4, parent)
	p32(b, 8, object)
	p64(b, 24, uint64(n))
	p32(b, 48, uint32(fd))
	err = ioctl(r.ctl, escMap, b)
	if err = status("map to the CPU", err, g32(b, 40)); err != nil {
		return nil, err
	}
	return mapFile(fd, n)
}

func newRM() (*rm, error) {
	r := &rm{chanVA: 0x1080000000}
	var err error
	if r.arena, err = syscall.Mmap(-1, 0, 1<<16, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON); err != nil {
		return nil, err
	}
	if r.ctl, err = open("/dev/nvidiactl"); err != nil {
		return nil, err
	}
	if r.uvm, err = open("/dev/nvidia-uvm"); err != nil {
		return nil, err
	}
	if r.uvm2, err = open("/dev/nvidia-uvm"); err != nil {
		return nil, err
	}
	if r.root, err = r.alloc(0, 0x41, nil); err != nil {
		return nil, err
	}
	b := r.params(16)
	err = ioctl(r.uvm, uvmInit, b)
	if err = status("uvm initialize", err, g32(b, 8)); err != nil {
		return nil, err
	}
	b = r.params(8)
	p32(b, 0, uint32(r.uvm))
	ioctl(r.uvm2, uvmMMInit, b) // may be refused; nothing here needs it

	cards := r.params(72 * 64)
	if err := ioctl(r.ctl, escCardInfo, cards); err != nil {
		return nil, fmt.Errorf("card info: %w", err)
	}
	var id uint32
	n := 0
	for i := 0; i < 64; i++ {
		if c := cards[72*i:]; c[0] != 0 {
			n++
			id = g32(c, 16)
			r.node = fmt.Sprintf("/dev/nvidia%d", g32(c, 56))
		}
	}
	if r.node == "" {
		return nil, fmt.Errorf("no NVIDIA GPU")
	}
	if n != 1 { // the proof has the report of one (nvgpu): it has to be this one
		return nil, fmt.Errorf("%d NVIDIA GPUs, and which of them signs for the proof isn't known: give this machine one", n)
	}
	if r.dev, err = r.openDev(); err != nil {
		return nil, err
	}
	b = r.params(32)
	p32(b, 0, id)
	if err = r.control(r.root, 0x205, b); err != nil {
		return nil, err
	}
	inst := g32(b, 8)
	b = r.params(56)
	p32(b, 0, inst)
	p32(b, 4, r.root)
	if r.device, err = r.alloc(r.root, 0x80, b); err != nil {
		return nil, err
	}
	if r.sub, err = r.alloc(r.device, 0x2080, r.params(4)); err != nil {
		return nil, err
	}
	if b = nil; len(doorbellParams) > 0 {
		b = r.params(len(doorbellParams))
		copy(b, doorbellParams)
	}
	um, err := r.alloc(r.sub, gpucc.ClassDoorbell, b)
	if err != nil {
		return nil, err
	}
	m, err := r.cpu(r.device, um, 1<<16, true)
	if err != nil {
		return nil, err
	}
	r.doorbell = (*uint32)(unsafe.Pointer(&m[0x90]))

	b = r.params(56)
	p32(b, 4, 0x48)
	p64(b, 8, 0x1fffffb000000)
	p64(b, 40, 0x1000)
	if r.vas, err = r.alloc(r.device, 0x90f1, b); err != nil {
		return nil, err
	}
	b = r.params(268)
	p32(b, 4, 2)
	p32(b, 8, 16)
	if err = r.control(r.sub, 0x2080014a, b); err != nil {
		return nil, err
	}
	copy(r.uuid[:], b[12:])
	b = r.params(40)
	copy(b, r.uuid[:])
	p32(b, 24, ^uint32(0))
	err = ioctl(r.uvm, uvmRegGPU, b)
	if err = status("uvm register gpu", err, g32(b, 36)); err != nil {
		return nil, err
	}
	b = r.params(32)
	copy(b, r.uuid[:])
	p32(b, 16, uint32(r.ctl))
	p32(b, 20, r.root)
	p32(b, 24, r.vas)
	err = ioctl(r.uvm, uvmRegSpace, b)
	return r, status("uvm register address space", err, g32(b, 28))
}

// mem allocates n bytes at the GPU address va: shared memory of the VM, open
// to the host and the GPU's DMA, or the GPU's protected memory.
func (r *rm) mem(va uint64, n int, shared bool) (uint32, []byte, error) {
	h, m, err := r.object(n, shared, shared)
	if err != nil {
		return 0, nil, err
	}
	return h, m, r.mapGPU(h, va, n)
}

// protected allocates protected memory in pages of pg bytes, as nvrm.asm
// allocates the GPU's: 2 MiB or 4 KiB, wherever there are any.
func (r *rm) protected(n, pg uint64) (uint32, error) {
	b := r.params(128)
	p32(b, 0, r.root)
	p32(b, 8, 0x1c101)
	p32(b, 24, 0x18000000)
	p32(b, 28, 5)
	if pg == 2<<20 {
		p32(b, 24, 0x19800000)
		p32(b, 28, 0x100005)
	}
	p32(b, 32, 6)
	p64(b, 64, n)
	p64(b, 72, pg)
	p64(b, 88, n-1)
	return r.alloc(r.device, 0x40, b)
}

// fullClocks has the driver raise the card's clocks to the maximum, and hold
// them there until this process gives the card back; it returns once they are
// up. Any user may ask for it (NV2080_CTRL_CMD_PERF_BOOST).
//
// The clocks of a card at rest go up by themselves, a moment after its work
// begins. On an RTX PRO 6000 in confidential mode the security engine stopped
// for good in that moment, in more than half of the first loads after a start
// (docs/GPU-CC.md). The no-OS driver asks for the same (tie_boost).
func (r *rm) fullClocks() error {
	const toMax, always = 2, ^uint32(0)
	b := r.params(8)
	p32(b, 0, toMax)
	p32(b, 4, always)
	return r.control(r.sub, 0x2080200a, b)
}

// others lists the processes, but this one, that have work on the GPU.
func (r *rm) others() ([]int, error) {
	const most = 950
	b := r.params(12 + 4*most)
	p32(b, 4, gpucc.ClassCompute)
	if err := r.control(r.sub, 0x2080018d, b); err != nil {
		return nil, err
	}
	var pids []int
	for i := 0; i < int(g32(b, 8)) && i < most; i++ {
		if pid := int(g32(b, 12+4*i)); pid != os.Getpid() {
			pids = append(pids, pid)
		}
	}
	return pids, nil
}

// room is the driver's free memory less what page tables and the channels of
// the engine may still take; 0 if the driver does not say.
func (r *rm) room() uint64 {
	b := r.params(24) // {count, list}, the list: {index, KiB}
	p32(b, 0, 1)
	p64(b, 8, addr(b[16:]))
	p32(b, 16, 0x16)
	if r.control(r.sub, 0x20801301, b[:16]) != nil {
		return 0
	}
	n, keep := uint64(g32(b, 20))<<10, uint64(1<<30)
	return max(n, keep) - keep
}

// sms: the shader units, processor clusters times units in each (GR_GET_INFO);
// 0 if the driver does not say.
func (r *rm) sms() uint32 {
	b := r.params(96)
	p32(b, 0, 2)
	p64(b, 8, addr(b[64:]))
	p32(b, 64, 0x09)
	p32(b, 72, 0x20)
	if r.control(r.sub, 0x20801201, b[:32]) != nil {
		return 0
	}
	if n := g32(b, 68) * g32(b, 76); n <= 1024 {
		return n
	}
	return 0
}

// object allocates memory without a GPU address: system memory, private to
// the VM unless shared, or the GPU's.
func (r *rm) object(n int, system, shared bool) (uint32, []byte, error) {
	b := r.params(128)
	p32(b, 0, r.root)
	p32(b, 32, 6)
	p64(b, 64, uint64(n))
	p64(b, 72, 4096)
	p64(b, 88, uint64(n)-1)
	class := uint32(0x40)
	if system {
		class = 0x3e
		p32(b, 8, 0xc101)
		p32(b, 24, 0x1a000000|1<<29) // the CPU caches it, and the GPU's accesses look there
		p32(b, 28, 9)
		if shared {
			p32(b, 4, 13)       // a notifier: the driver maps it for itself, which a count buffer must not be
			p32(b, 28, 9|2<<25) // unprotected
		}
	} else {
		p32(b, 8, 0x1c101)
		p32(b, 24, 0x10000000) // contiguous
		p32(b, 28, 5)          // protected, the default
	}
	h, err := r.alloc(r.device, class, b)
	if err != nil || !system {
		return h, nil, err
	}
	m, err := r.cpu(r.device, h, n, false)
	return h, m, err
}

// mapGPU gives an object the GPU address va, for every channel of ours. The
// memory driver (UVM) keeps their address space. The engine's own driver also
// maps each object in the device's default one (RmMapMemoryDma), which no
// channel uses, in 4 KiB pages. Not here: in this mode the driver has the GSP
// write each page table, and that took most of a model's loading time.
func (r *rm) mapGPU(h uint32, va uint64, n int) error {
	b := r.params(24)
	p64(b, 0, va)
	p64(b, 8, uint64(n))
	err := ioctl(r.uvm, uvmExtRange, b)
	if err = status("uvm range", err, g32(b, 16)); err != nil {
		return err
	}
	b = r.params(9264)
	p64(b, 0, va)
	p64(b, 8, uint64(n))
	copy(b[24:], r.uuid[:])
	p32(b, 40, 1)
	p64(b, 9240, 1)
	p32(b, 9248, uint32(r.ctl))
	p32(b, 9252, r.root)
	p32(b, 9256, h)
	err = ioctl(r.uvm, uvmMapExt, b)
	return status("uvm map", err, g32(b, 9260))
}

// gpuDoorbell maps the doorbells at va, so that a copy engine can ring one.
func (r *rm) gpuDoorbell(va uint64) error {
	b := r.params(2)
	b[0] = 1 // the page behind BAR1; not the privileged one
	h, err := r.alloc(r.sub, 0xc661, b)
	if err != nil {
		return err
	}
	return r.mapGPU(h, va, 1<<16)
}

func (r *rm) group(engine uint32) (*group, error) {
	g := &group{engine: engine}
	b := r.params(20)
	if engine != engGraphics {
		p32(b, 8, r.vas)
	}
	p32(b, 12, engine)
	var err error
	if g.h, err = r.alloc(r.device, 0xa06c, b); err != nil || engine != engGraphics {
		return g, err
	}
	b = r.params(12)
	p32(b, 0, r.vas)
	p32(b, 4, 1)
	g.share, err = r.alloc(g.h, 0x9067, b)
	return g, err
}

// start lets the group's channels run.
func (r *rm) start(g *group, on bool) error {
	b := r.params(3)
	if on {
		b[0] = 1
	}
	return r.control(g.h, 0xa06c0101, b)
}

// channel makes a channel in g: its queue of entries at queueVA, its control
// block at userdOff of the memory object userd. class is what runs on it.
func (r *rm) channel(name string, g *group, class uint32, queueVA uint64, entries int, userd uint32, userdOff uint64) (*channel, error) {
	notify, note, err := r.mem(notifyVA+uint64(len(r.open))<<20, 1<<16, true)
	if err != nil {
		return nil, fmt.Errorf("notifiers: %w", err)
	}
	clear(note)
	c := &channel{name: name, g: g, note: note}
	b := r.params(368) // the 580 and 595 drivers' layout
	p32(b, 0, notify)
	p32(b, 4, userd)
	p64(b, 8, queueVA)
	p32(b, 16, uint32(entries))
	if g.engine != engGraphics {
		p32(b, 20, 1<<2) // a channel with keys
	}
	p32(b, 24, g.share)
	p32(b, 32, userd)
	p64(b, 64, userdOff)
	p32(b, 128, g.engine)
	if c.h, err = r.alloc(g.h, 0xc56f, b); err != nil {
		return nil, err
	}
	r.open = append(r.open, c)
	b = nil
	if g.engine != engGraphics && g.engine != engSec2 {
		b = r.params(8)
		p32(b, 0, 1)
		p32(b, 4, g.engine)
	}
	if _, err = r.alloc(c.h, class, b); err != nil {
		return nil, err
	}
	b = r.params(4)
	p32(b, 0, ^uint32(0))
	if err = r.control(c.h, 0xc36f0108, b); err != nil {
		return nil, err
	}
	c.token = g32(b, 0)
	b = r.params(56)
	copy(b, r.uuid[:])
	p32(b, 16, uint32(r.ctl))
	p32(b, 20, r.root)
	p32(b, 24, c.h)
	p64(b, 32, r.chanVA)
	p64(b, 40, uvmChanRange)
	r.chanVA += uvmChanRange
	err = ioctl(r.uvm, uvmRegChan, b)
	return c, status("uvm register channel", err, g32(b, 48))
}

// takeKeys asks for a channel's keys. counters, the first time, is the object
// in which the driver is told what the channel has encrypted; the driver
// clears it at every call. limit: the work after which new keys are due; most:
// what a key may do at all.
func (r *rm) takeKeys(c *channel, counters uint32) (k *gpucc.Keys, limit, most uint64, err error) {
	b := r.params(144)
	p32(b, 124, counters)
	if err := r.control(c.h, 0xc56f010b, b); err != nil {
		return nil, 0, 0, err
	}
	limit, most = g64(b, 128), g64(b, 136)
	if k, err = gpucc.ParseKeys(b); err == nil && c.count != nil {
		k.Report(c.count)
	}
	return k, limit, most, err
}

// newIV rotates one direction's IV on both sides. The channel must be idle.
func (r *rm) newIV(c *channel, k *gpucc.Keys, in bool) error {
	b := r.params(128)
	if !in {
		p32(b, 0, 1)
	}
	if err := r.control(c.h, 0xc56f010c, b); err != nil {
		return err
	}
	return k.SetIV(b[4:], in)
}

// newKeys makes the driver and the card give the channels new keys. They must
// be idle; the driver takes them off the engine and puts them back.
func (r *rm) newKeys(cs ...*channel) error {
	b := r.params(520)
	p32(b, 0, uint32(len(cs)))
	for i, c := range cs {
		p32(b, 4+4*i, r.root)
		p32(b, 260+4*i, c.h)
	}
	b[516] = 1
	cmd := uint32(0x2080111c)
	if driverCounts {
		cmd = 0x2080111a // these are idle; the driver changes the keys once every channel that has them is
	}
	return r.control(r.sub, cmd, b)
}

// close gives everything back, the channel that failed first: reset, then
// taken off its engine. What the driver answers is printed, with the time.
func (r *rm) close(failed *channel) {
	did := func(what string, f func() error) {
		t := time.Now()
		err := f()
		if d := time.Since(t); err != nil || d > time.Second || failed != nil {
			fmt.Printf("    %s: %v, %v\n", what, d.Round(time.Millisecond), orOK(err))
		}
	}
	if failed != nil {
		did("the "+failed.name+" reset", func() error {
			b := r.params(16)
			p32(b, 0, failed.g.engine)
			return r.control(failed.h, 0x906f0102, b)
		})
	}
	order := append([]*channel(nil), r.open...)
	for i, c := range order {
		if c == failed {
			copy(order[1:i+1], order[:i])
			order[0] = c
		}
	}
	for _, c := range order {
		did("the "+c.name+" given back by the memory driver", func() error { // it stops the channel
			b := r.params(12)
			p32(b, 0, r.root)
			p32(b, 4, c.h)
			return status("uvm unregister channel", ioctl(r.uvm, uvmUnregChan, b), g32(b, 8))
		})
		did("the "+c.name+" freed", func() error { return r.free(c.g.h, c.h) })
	}
	did("everything else freed", func() error { return r.free(0, r.root) })
}

func orOK(err error) any {
	if err == nil {
		return "done"
	}
	return err
}

func uid() string {
	if os.Geteuid() == 0 {
		return "root"
	}
	return fmt.Sprintf("an ordinary user (uid %d)", os.Geteuid())
}
