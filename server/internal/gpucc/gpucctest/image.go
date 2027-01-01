//go:build ccimage

package gpucctest

// The card that the no-OS Blackwell driver has under QEMU, in confidential mode: the
// registers are upstream's simulated card's, the card's half of the session and its keys are
// here, over the machine's second serial port (gpu/bm/gb20x/cc/gb20x_cc.inc, "The card's side
// under QEMU").

import (
	"bytes"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
)

// ImageCard is that card.
type ImageCard struct {
	S       *Session
	Release string // of its firmware: 595 or 610, as the image's build has it
	f       *Firmware
	Change  func(what byte, b []byte) []byte // of what goes back
	Spoil   func(what byte, b []byte)        // what the host changes before the card reads it
	sec     *Side                            // the security engine's channel
	fb      []byte                           // the card's memory
	tabs    map[uint64][]byte                // its pages that the firmware was asked to write: page tables
	root    uint64                           // the first of them
	area    []byte                           // the shared part of the driver's arena
	stage   []byte                           // and its end, for bulk copies
	stageAt uint64
	at      [3]uint32            // where the next piece of it goes
	Refused error                // by one of its engines
	out     *Side                // the copy channel's
	queues  map[byte]*imageQueue // by the letter of its doorbell
	Did     map[byte]int
	ram     []byte // the machine's memory

	waits *Card // the copy channel, at a semaphore
	Turns int   // tokens by the short way
	Fed   int   // those of them before which the security engine had laid it out anew, with what else the engine had to send
	fed   int

	Launches, Slots int // chains started, launches in them
}

func (c *ImageCard) answer(what byte, b []byte) ([]byte, error) {
	c.Did[what]++
	if what == 'S' {
		a, err := c.S.Exchange(b)
		if c.f != nil { // its session no longer answers, its channels do
			err = nil
		}
		return a, err
	}
	if c.f == nil {
		if c.S.Export == nil {
			return nil, errors.New("a message before the session")
		}
		c.f = NewFirmware(c.S.Export, c.Release == "610")
	}
	switch what {
	case 'R':
		return c.f.Read(b)
	case 'W':
		return c.f.Write(b), nil
	case 'O':
		if len(b) != 4120 {
			return nil, errors.New("no page")
		}
		p, err := c.f.Mover().Open(b[:4112])
		if a := binary.LittleEndian.Uint64(b[4112:]); err == nil {
			if c.tabs == nil {
				c.tabs, c.root = map[uint64][]byte{}, a
			}
			c.root = min(c.root, a)
			c.tabs[a] = bytes.Clone(p)
		}
		return p, err
	case 'E':
		return c.f.Mover().Seal(b), nil
	case 'K': // the driver's own first, then a program's
		return slices.Concat(c.f.Masks[1][:], c.f.Masks[0][:], c.f.Masks[2][:]), nil
	case 'C':
		c.sec = c.f.Security(0)
		if len(b) != 56 || !c.sec.Starts(b[:12], b[24:]) || !bytes.Equal(b[12:24], make([]byte, 12)) {
			return nil, errors.New("another count than the card's")
		}
		return []byte{1}, nil
	case 'N': // new keys for the copy channel, whose counts start again
		if c.out == nil {
			return nil, errors.New("new keys before the channel")
		}
		c.out = c.f.Copy()
		return []byte{1}, nil
	case 'F':
		p, err := c.mem(binary.LittleEndian.Uint64(b), 4096)
		if err != nil {
			return nil, err
		}
		return c.f.Mover().Seal(p), nil
	case 'A':
		c.at = [3]uint32{binary.LittleEndian.Uint32(b), binary.LittleEndian.Uint32(b[4:]), binary.LittleEndian.Uint32(b[8:])}
		c.stageAt = uint64(c.at[0])
		return nil, nil
	case 'B', 'b':
		if what == 'b' {
			c.at = [3]uint32{binary.LittleEndian.Uint32(b), binary.LittleEndian.Uint32(b[4:]), binary.LittleEndian.Uint32(b[8:])}
			c.stageAt = uint64(c.at[0])
		}
		if c.stage == nil {
			c.stage = make([]byte, stageN)
		}
		o, n := c.at[1]-c.at[0], c.at[2]
		if o > stageN || n > stageN-o || what == 'B' && int(n) != len(b) {
			return nil, errors.New("outside the staging")
		}
		if what == 'b' {
			return c.stage[o:][:n], nil
		}
		copy(c.stage[o:], b)
		return nil, nil
	case 'P': // what it refuses it doesn't do, and nothing after it
		if c.Refused != nil {
			return nil, nil
		}
		b, c.Refused = c.security(b)
		return b, nil
	case 'Q', 'U':
		end, err := c.mem(binary.LittleEndian.Uint64(b), 0x200)
		if err != nil {
			return nil, err
		}
		ring, shared, err := c.translate(binary.LittleEndian.Uint64(b[8:]), 8*entriesN)
		if err != nil || shared {
			return nil, fmt.Errorf("a queue outside: %v", err)
		}
		q := &imageQueue{end: end, ring: ring}
		if what == 'Q' {
			c.out = c.f.Copy()
			c.queues = map[byte]*imageQueue{'D': q}
		} else {
			c.queues['G'] = q
		}
		return []byte{1}, nil
	case 'D', 'G':
		if c.Refused != nil {
			return nil, nil
		}
		b, c.Refused = c.work(c.queues[what], map[byte]Kind{'D': Copy, 'G': Compute}[what], b)
		return b, nil
	}
	return nil, errors.New("no such letter")
}

const (
	arenaVA  = 0x1020000000 // upstream's M2_AVA
	areaVA   = arenaVA + 0x170000
	areaN    = 0x10000
	fbN      = 0x800000000 // upstream's simulated card has 32 GB
	stageN   = 8 << 20
	entriesN = 32
)

// security runs a pushbuffer of the security engine: {where, how long} in the
// shared part, then that part. It returns what has become of it.
func (c *ImageCard) security(b []byte) (area []byte, err error) {
	at, n := uint64(binary.LittleEndian.Uint32(b)), uint64(binary.LittleEndian.Uint32(b[4:]))
	area = b[8:]
	if c.sec == nil || len(area) != areaN || at+n > areaN {
		return nil, errors.New("a pushbuffer outside, or before the channel")
	}
	defer func() {
		if r := recover(); r != nil {
			area, err = nil, fmt.Errorf("%v", r)
		}
	}()
	card := c.engine(area)
	card.Run(append([]byte(nil), area[at:][:n]...), Security, c.sec)
	if card.Refused != "" {
		return nil, errors.New(card.Refused)
	}
	return area, nil
}

// imageQueue is a channel's queue in the card's memory: where it is there, and
// where its end pointer is.
type imageQueue struct {
	ring, end []byte
	get       uint32
}

// launch does what upstream's hello kernel does, by the descriptor: a v05 one
// for SM120, its constants, its threads, and the semaphore at the end.
func launch(card *Card, desc uint64) {
	at := func(va uint64, n int) []byte {
		b, shared := card.Mem(va, n)
		if shared {
			card.Fatal("%#x: a launch that reads shared memory", va)
		}
		return b
	}
	d := at(desc, 384)
	bits := func(hi, lo int) (v uint64) {
		for i := hi; i >= lo; i-- {
			v = v<<1 | uint64(d[i/8]>>(i%8)&1)
		}
		return
	}
	if bits(471, 468) != 5 || bits(455, 448) != 0xa4 || bits(153, 151) != 2 || bits(1856, 1856) != 1 {
		card.Fatal("not a launch descriptor for this card")
	}
	at(bits(1076, 1024)<<4, 128) // the program
	args := at(bits(1394, 1344)<<6+0x160, 12)
	n := int(bits(1103, 1088) * bits(1279, 1248))
	out := at(binary.LittleEndian.Uint64(args), 4*n)
	for i := range n {
		binary.LittleEndian.PutUint32(out[4*i:], uint32(3*i)+binary.LittleEndian.Uint32(args[8:]))
	}
	if bits(288, 288) != 1 || bits(300, 300) != 1 {
		card.Fatal("no 64-bit semaphore at the end")
	}
	binary.LittleEndian.PutUint64(at(bits(536, 480), 8), bits(607, 544))
}

// work runs what a queue has, up to its end; the shared part comes and goes as
// for security.
func (c *ImageCard) work(q *imageQueue, kind Kind, area []byte) (_ []byte, err error) {
	if q == nil || len(area) != areaN {
		return nil, errors.New("a doorbell before the channel")
	}
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("%v", r)
		}
	}()
	card := c.engine(area)
	card.Launch = func(desc uint64) {
		if c.Launches++; c.Launches == 1 { // the driver's own, whose answers it looks at
			launch(card, desc)
		} else {
			c.chain(card, desc)
		}
	}
	for put := binary.LittleEndian.Uint32(q.end[0x8c:]); q.get != put; q.get = (q.get + 1) % entriesN {
		e := binary.LittleEndian.Uint64(q.ring[8*q.get:])
		pb, shared := card.Mem(e&(1<<40-1), int(e>>42)*4)
		if shared || put >= entriesN {
			return nil, errors.New("a pushbuffer in shared memory, or an end past the queue")
		}
		if c.waits != nil && kind == Copy {
			return nil, errors.New("a doorbell while the channel waits")
		}
		if !card.Run(append([]byte(nil), pb...), kind, c.out) { // for a launch that nobody has rung for yet
			c.waits = card
			return area, nil
		}
		if card.Refused != "" {
			return nil, errors.New(card.Refused)
		}
	}
	if w, q := c.waits, c.queues['D']; w != nil && kind == Compute && w.Again() {
		if c.waits = nil; w.Refused != "" {
			return nil, errors.New(w.Refused)
		}
		q.get = (q.get + 1) % entriesN
		c.Turns++
		if c.Did['P'] != c.fed {
			c.Fed++
		}
		c.fed = c.Did['P']
	}
	return area, nil
}

// chain is what an engine's launches do at their end; nothing is computed here. A
// slot has the older descriptor, then the one for this card, which names the next
// (runtime/ops/encoders/qmd3.asm).
func (c *ImageCard) chain(card *Card, desc uint64) {
	const slotN, v5 = 2048, 1024
	for {
		q, shared := card.Mem(desc-v5, slotN)
		if shared {
			card.Fatal("a launch descriptor in shared memory")
		}
		c.Slots++
		d := q[v5:]
		Written(d, func(va uint64, n int) []byte {
			w, _, err := c.translate(va, n)
			if err != nil {
				return nil
			}
			return w
		})
		if d[42]&1 == 0 {
			w, shared := card.Mem(uint64(binary.LittleEndian.Uint32(d[60:]))|uint64(d[64])<<32, 8)
			if shared {
				card.Fatal("a semaphore in shared memory")
			}
			copy(w, d[68:76])
			return
		}
		if next := uint64(binary.LittleEndian.Uint32(d[48:])) << 8; next != desc+slotN {
			card.Fatal("the chain goes from %#x to %#x", desc, next)
		}
		desc += slotN
	}
}

// mem is a piece of the card's memory by its own address.
func (c *ImageCard) mem(at uint64, n int) ([]byte, error) {
	if at > fbN || uint64(n) > fbN-at {
		return nil, fmt.Errorf("%#x: the card has no such memory", at)
	}
	if c.fb == nil { // only what is touched takes any of ours
		var err error
		if c.fb, err = syscall.Mmap(-1, 0, fbN, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE|syscall.MAP_NORESERVE); err != nil {
			return nil, err
		}
	}
	return c.fb[at:][:n:n], nil
}

// walk goes through the page tables that the driver had the firmware write, as
// the card does (gh100/dev_mmu.h): where va lies, in system memory or its own,
// and how much of the page is left from there.
func (c *ImageCard) walk(va uint64) (at uint64, system bool, left uint64, err error) {
	const addr = 0x000ffffffffff000
	t := c.root
	entry := func(i uint64) uint64 {
		if p := c.tabs[t]; p != nil {
			return binary.LittleEndian.Uint64(p[8*i:])
		}
		err = fmt.Errorf("%#x: a table at %#x that nobody wrote", va, t)
		return 0
	}
	page := func(e, size uint64) (uint64, bool, uint64, error) {
		ap := e >> 1 & 3
		if err != nil || e&1 == 0 || e>>8&15 != 6 || ap != 0 && ap != 2 || e&addr&(size-1) != 0 {
			return 0, false, 0, fmt.Errorf("%#x: not mapped: entry %#x, %v", va, e, err)
		}
		return e&addr + va&(size-1), ap == 2, size - va&(size-1), nil
	}
	down := func(e uint64) bool {
		if err == nil && (e&1 != 0 || e>>1&3 != 1) {
			err = fmt.Errorf("%#x: not mapped: directory entry %#x", va, e)
		}
		t = e & addr
		return err == nil
	}
	if va>>57 != 0 {
		return 0, false, 0, fmt.Errorf("%#x: no address", va)
	}
	for _, l := range []struct{ shift, mask uint64 }{{56, 1}, {47, 511}, {38, 511}, {29, 511}} {
		if !down(entry(va >> l.shift & l.mask)) {
			return 0, false, 0, err
		}
	}
	i := va >> 21 & 255
	if big := entry(2 * i); big&1 != 0 {
		return page(big, 2<<20)
	}
	if !down(entry(2*i + 1)) {
		return 0, false, 0, err
	}
	return page(entry(va>>12&511), 4096)
}

// translate gives n bytes at an address of the channels'.
func (c *ImageCard) translate(va uint64, n int) ([]byte, bool, error) {
	at, system, left, err := c.walk(va)
	for got := left; err == nil && got < uint64(n); got += left {
		var a uint64
		var s bool
		if a, s, left, err = c.walk(va + got); err == nil && (a != at+got || s != system) {
			err = fmt.Errorf("%#x: %d bytes that don't lie in one piece", va, n)
		}
	}
	if err != nil {
		return nil, false, err
	}
	if !system {
		b, err := c.mem(at, n)
		return b, false, err
	}
	first, _, _, err := c.walk(arenaVA)
	if err != nil {
		return nil, false, err
	}
	o := at - first
	if a := o - (areaVA - arenaVA); o >= areaVA-arenaVA && a+uint64(n) <= areaN {
		return c.area[a:][:n:n], true, nil
	}
	if a := o - c.stageAt; c.stage != nil && o >= c.stageAt && a+uint64(n) <= stageN {
		return c.stage[a:][:n:n], true, nil
	}
	return nil, false, fmt.Errorf("%#x: in shared memory, but nothing for the card is there", va)
}

func (c *ImageCard) engine(area []byte) *Card {
	c.area = area
	card := &Card{Fatal: func(f string, a ...any) { panic(fmt.Sprintf(f, a...)) }}
	card.Mem = func(va uint64, n int) ([]byte, bool) {
		b, shared, err := c.translate(va, n)
		if err != nil {
			panic(err)
		}
		return b, shared
	}
	return card
}

func (c *ImageCard) serve(in io.Reader, out io.Writer) error {
	h := make([]byte, 21)
	for {
		for h[0] = 0; h[0] != 0xFE; { // before it: text of the machine's firmware
			if _, err := io.ReadFull(in, h[:1]); err != nil {
				return nil // the machine is off
			}
		}
		if _, err := io.ReadFull(in, h); err != nil {
			return err
		}
		const own = 1<<45 - 1 // above it is what makes an address of shared memory (platform/cvm.asm)
		n, from, to := uint64(binary.LittleEndian.Uint32(h[1:])), binary.LittleEndian.Uint64(h[5:])&own, binary.LittleEndian.Uint64(h[13:])&own
		if most := uint64(len(c.ram)); from > most || n > most-from || to > most {
			return fmt.Errorf("%d bytes at %#x, for %#x: outside the memory", n, from, to)
		}
		b := bytes.Clone(c.ram[from:][:n])
		if c.Spoil != nil {
			c.Spoil(h[0], b)
		}
		a, err := c.answer(h[0], b)
		if err != nil {
			a = nil // the card says no more
		}
		if c.Change != nil {
			a = c.Change(h[0], a)
		}
		out.Write(binary.LittleEndian.AppendUint32(nil, uint32(copy(c.ram[to:], a))))
		if err != nil {
			return err
		}
	}
}

// Free gives back the memory of both. The machine has to be off.
func (c *ImageCard) Free() {
	for _, m := range []*[]byte{&c.fb, &c.ram} {
		if *m != nil {
			syscall.Munmap(*m)
			*m = nil
		}
	}
}

const ramN = 3 << 30

// share makes the file that a machine has as its memory, and maps it here.
func (c *ImageCard) share(dir string) (string, error) {
	if s, err := os.Stat("/dev/shm"); err == nil && s.IsDir() {
		dir = "/dev/shm"
	}
	f, err := os.CreateTemp(dir, "tie-ram")
	if err != nil {
		return "", err
	}
	defer f.Close()
	if err = f.Truncate(ramN); err == nil {
		c.ram, err = syscall.Mmap(int(f.Fd()), 0, ramN, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	}
	return f.Name(), err
}

// Machine is a virtual machine that has started an image, as one of Google's with a GPU: no
// MCFG table, and the card behind a second root bridge.
type Machine struct {
	URL    string     // its port 8080, or 8443 of an image with HTTPS
	Over   chan error // it has ended
	Served chan error // the card's side has
	serial string
	cmd    *exec.Cmd
}

// ReleaseOf is GB20X_CC, which an image and its card are built for.
func ReleaseOf(t testing.TB) string {
	r := os.Getenv("GB20X_CC")
	if r != "595" && r != "610" {
		t.Skip("GB20X_CC: 595 or 610")
	}
	return r
}

// HTTPS says whether the image under test has HTTPS of its own (NOOS_HTTPS=1, for bm.sh too).
func HTTPS() bool { return os.Getenv("NOOS_HTTPS") == "1" }

// Built is where bm.sh puts the image under test.
func Built(top string) string {
	if HTTPS() {
		return filepath.Join(top, "build/gpu/bm/nvidia-gb20x-https")
	}
	return filepath.Join(top, "build/gpu/bm/nvidia-gb20x")
}

// Port is LLM.CFG's line for its port, as image.sh writes it.
func Port() string {
	if HTTPS() {
		return "port=8443\n"
	}
	return "port=8080\n"
}

// Client talks to it, whoever's key it is: these tests are not about that.
func Client(most time.Duration) *http.Client {
	return &http.Client{Timeout: most, Transport: &http.Transport{DisableKeepAlives: true, TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}}
}

// Start starts a machine with card, whose disk has files (by their name there, from a file of
// ours) and cfg as LLM.CFG. more: further arguments for QEMU.
func Start(t testing.TB, dir string, card *ImageCard, files map[string]string, cfg string, more ...string) *Machine {
	t.Helper()
	fatal := func(err error) {
		if err != nil {
			t.Helper()
			t.Fatal(err)
		}
	}
	free, err := net.Listen("tcp", "127.0.0.1:0")
	fatal(err)
	port := free.Addr().(*net.TCPAddr).Port
	free.Close()
	d, err := os.MkdirTemp(dir, "boot")
	fatal(err)
	disk, sock := filepath.Join(d, "disk"), filepath.Join(SocketDir(t), "com2")
	for to, from := range files {
		b, err := os.ReadFile(from)
		fatal(err)
		to = filepath.Join(disk, to)
		fatal(os.MkdirAll(filepath.Dir(to), 0o755))
		fatal(os.WriteFile(to, b, 0o644))
	}
	fatal(os.WriteFile(filepath.Join(disk, "LLM.CFG"), []byte(cfg), 0o644))
	l, err := net.Listen("unix", sock)
	fatal(err)
	fw := os.Getenv("OVMF")
	if fw == "" {
		fw = "/usr/share/OVMF/OVMF_CODE_4M.fd"
	}
	ram, err := card.share(d)
	if ram != "" {
		defer os.Remove(ram) // QEMU has it open by then
	}
	fatal(err)
	scheme, inside := "http", 8080
	if HTTPS() {
		scheme, inside = "https", 8443
	}
	m := &Machine{URL: fmt.Sprintf("%s://127.0.0.1:%d", scheme, port), Over: make(chan error, 1), Served: make(chan error, 1), serial: filepath.Join(d, "serial")}
	m.cmd = exec.Command("qemu-system-x86_64", append([]string{"-machine", "pc,accel=tcg,memory-backend=ram", "-object", fmt.Sprintf("memory-backend-file,id=ram,size=%d,share=on,mem-path=%s", ramN, ram),
		"-cpu", "max", "-m", "3G", "-smp", "1", "-display", "none", "-monitor", "none", "-no-reboot",
		"-drive", "if=pflash,format=raw,readonly=on,file=" + qemuFile(fw), "-drive", "if=none,id=d0,format=raw,file=fat:rw:" + qemuFile(disk), "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
		"-netdev", fmt.Sprintf("user,id=n0,hostfwd=tcp:127.0.0.1:%d-:%d", port, inside), "-device", "virtio-net-pci,netdev=n0",
		"-device", "pxb,id=far,bus_nr=2,bus=pci.0", "-device", "edu,bus=far", "-serial", "file:" + m.serial, "-serial", "unix:" + sock}, more...)...)
	fatal(m.cmd.Start())
	go func() { m.Over <- m.cmd.Wait(); close(m.Over) }() // (closed: Stop can come after its end)
	started := make(chan bool)
	go func() {
		defer l.Close()
		var h [1]byte
		conn, err := l.Accept()
		if err == nil {
			_, err = conn.Read(h[:]) // its firmware's first letter: it runs
		}
		close(started)
		if err != nil {
			m.Served <- err
			return
		}
		m.Served <- card.serve(io.MultiReader(bytes.NewReader(h[:]), conn), conn)
	}()
	select {
	case <-started:
	case err := <-m.Over:
		l.Close()
		t.Fatalf("QEMU: %v", err)
	case <-time.After(2 * time.Minute):
		m.cmd.Process.Kill()
		t.Fatal("QEMU doesn't start")
	}
	return m
}

// Text is what the console has so far.
func (m *Machine) Text() string {
	b, _ := os.ReadFile(m.serial)
	return strings.ReplaceAll(string(b), "\r", "")
}

// Until waits for a text on the console, the machine's end or the time; ended says whether it is off.
func (m *Machine) Until(text string, most time.Duration) (ended bool) {
	for end := time.Now().Add(most); time.Now().Before(end) && !strings.Contains(m.Text(), text); time.Sleep(200 * time.Millisecond) {
		select {
		case <-m.Over:
			return true
		default:
		}
	}
	return false
}

// Stop switches it off.
func (m *Machine) Stop() {
	m.cmd.Process.Kill()
	<-m.Over
}

// qemuFile is a file's name behind "file=" in one of QEMU's options, where a comma would begin the next one.
func qemuFile(name string) string { return strings.ReplaceAll(name, ",", ",,") }
