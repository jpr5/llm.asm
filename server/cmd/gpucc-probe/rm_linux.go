package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

// The driver's interface, as kernels/sm86/dense/nvrm.asm uses it (its
// structures and constants are in nvrm_consts.inc there): ioctls on
// /dev/nvidiactl, /dev/nvidia<n> and /dev/nvidia-uvm. No NVIDIA library.

const (
	escCardInfo  = 0xd20046c8
	escRegister  = 0xc00446c9
	escControl   = 0xc020462a
	escAlloc     = 0xc020462b
	escMap       = 0xc038464e
	escMapDMA    = 0xc0404657
	uvmInit      = 0x30000001
	uvmMMInit    = 0x4b
	uvmRegGPU    = 0x25
	uvmRegSpace  = 0x19
	uvmRegChan   = 0x1b
	uvmExtRange  = 0x49
	uvmMapExt    = 0x21
	uvmChanRange = 0x4000000

	engGraphics = 0x01
	engSec2     = 0x26
	engCopy0    = 0x09
)

type rm struct {
	ctl, uvm, uvm2, dev          int
	node                         string
	root, device, sub, virt, vas uint32
	uuid                         [16]byte
	doorbell                     *uint32
	arena                        []byte // parameters: memory Go does not move
	chanVA                       uint64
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

func ioctl(fd int, req uint32, b []byte) error {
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
		return fmt.Errorf("%s: status %#x", what, s)
	}
	return nil
}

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

func open(path string) (int, error) {
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CLOEXEC, 0)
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
		syscall.Close(fd)
		fd, err = r.openDev()
	}
	if err != nil {
		return nil, err
	}
	defer syscall.Close(fd)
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
	return syscall.Mmap(fd, 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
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
	for i := 0; i < 64 && r.node == ""; i++ {
		if c := cards[72*i:]; c[0] != 0 {
			id = g32(c, 16)
			r.node = fmt.Sprintf("/dev/nvidia%d", g32(c, 56))
		}
	}
	if r.node == "" {
		return nil, fmt.Errorf("no NVIDIA GPU")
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
	b = r.params(24)
	p64(b, 8, 1<<49-1)
	if r.virt, err = r.alloc(r.device, 0x70, b); err != nil {
		return nil, err
	}
	um, err := r.alloc(r.sub, 0xc461, nil)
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
	b := r.params(128)
	p32(b, 0, r.root)
	p32(b, 32, 6)
	p64(b, 64, uint64(n))
	p64(b, 72, 4096)
	p64(b, 88, uint64(n)-1)
	class := uint32(0x40)
	if shared {
		class = 0x3e
		p32(b, 4, 13)
		p32(b, 8, 0xc101)
		p32(b, 24, 0x1a000000)
		p32(b, 28, 9|2<<25) // unprotected
	} else {
		p32(b, 8, 0x1c101)
		p32(b, 24, 0x10000000) // contiguous
		p32(b, 28, 5)          // protected, the default
	}
	h, err := r.alloc(r.device, class, b)
	if err != nil {
		return 0, nil, err
	}
	var m []byte
	if shared {
		if m, err = r.cpu(r.device, h, n, false); err != nil {
			return 0, nil, err
		}
	}
	b = r.params(24)
	p64(b, 0, va)
	p64(b, 8, uint64(n))
	err = ioctl(r.uvm, uvmExtRange, b)
	if err = status("uvm range", err, g32(b, 16)); err != nil {
		return 0, nil, err
	}
	b = r.params(64)
	p32(b, 0, r.root)
	p32(b, 4, r.device)
	p32(b, 8, r.virt)
	p32(b, 12, h)
	p64(b, 24, uint64(n))
	p32(b, 32, 0x8110)
	p64(b, 48, va)
	err = ioctl(r.ctl, escMapDMA, b)
	if err = status("map for the GPU", err, g32(b, 56)); err != nil {
		return 0, nil, err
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
	return h, m, status("uvm map", err, g32(b, 9260))
}

// channel makes a group with one channel on engine: its queue of entries at
// queueVA, its control block at userdOff of the memory object userd, its
// notifiers in notify. class is what runs on it.
func (r *rm) channel(engine, class uint32, queueVA uint64, entries int, userd uint32, userdOff uint64, notify uint32) (group, ch, token uint32, err error) {
	b := r.params(20)
	if engine != engGraphics {
		p32(b, 8, r.vas)
	}
	p32(b, 12, engine)
	if group, err = r.alloc(r.device, 0xa06c, b); err != nil {
		return
	}
	var share uint32
	flags := uint32(1 << 2) // a channel with keys
	if engine == engGraphics {
		flags = 0
		b = r.params(12)
		p32(b, 0, r.vas)
		p32(b, 4, 1)
		if share, err = r.alloc(group, 0x9067, b); err != nil {
			return
		}
	}
	b = r.params(368) // the 580 and 595 drivers' layout
	p32(b, 0, notify)
	p32(b, 4, userd)
	p64(b, 8, queueVA)
	p32(b, 16, uint32(entries))
	p32(b, 20, flags)
	p32(b, 24, share)
	p32(b, 32, userd)
	p64(b, 64, userdOff)
	p32(b, 128, engine)
	if ch, err = r.alloc(group, 0xc56f, b); err != nil {
		return
	}
	b = nil
	if engine != engGraphics && engine != engSec2 {
		b = r.params(8)
		p32(b, 0, 1)
		p32(b, 4, engine)
	}
	if _, err = r.alloc(ch, class, b); err != nil {
		return
	}
	b = r.params(4)
	p32(b, 0, ^uint32(0))
	if err = r.control(ch, 0xc36f0108, b); err != nil {
		return
	}
	token = g32(b, 0)
	b = r.params(56)
	copy(b, r.uuid[:])
	p32(b, 16, uint32(r.ctl))
	p32(b, 20, r.root)
	p32(b, 24, ch)
	p64(b, 32, r.chanVA)
	p64(b, 40, uvmChanRange)
	r.chanVA += uvmChanRange
	err = ioctl(r.uvm, uvmRegChan, b)
	if err = status("uvm register channel", err, g32(b, 48)); err != nil {
		return
	}
	b = r.params(3)
	b[0] = 1
	err = r.control(group, 0xa06c0101, b)
	return
}

func uid() string {
	if os.Geteuid() == 0 {
		return "root"
	}
	return fmt.Sprintf("an ordinary user (uid %d)", os.Geteuid())
}
