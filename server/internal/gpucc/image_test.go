//go:build ccimage

package gpucc

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// The no-OS Blackwell driver on a card in confidential mode, under QEMU: the
// registers are upstream's simulated card's, the card's half of the session and
// its keys are ours, over the second serial port (gpu/bm/gb20x/cc/gb20x_cc.inc,
// "The card's side under QEMU"). make test-gpu-gb20x-cc; needs what
// scripts/gpu/bm.sh needs, QEMU and OVMF.

type imageCard struct {
	n       *native
	f       *gpucctest.Firmware
	change  func(what byte, b []byte) []byte // of what goes back
	spoil   func(what byte, b []byte)        // what the host changes before the card reads it
	sec     *gpucctest.Side                  // the security engine's channel
	own     []byte                           // the card's memory that it writes to
	ownVA   uint64
	refused error                // by one of its engines
	out     *gpucctest.Side      // the copy channel's
	queues  map[byte]*imageQueue // by the letter of its doorbell
	did     map[byte]int
}

func (c *imageCard) answer(what byte, b []byte) ([]byte, error) {
	c.did[what]++
	if what == 'S' {
		return c.n.card.Exchange(b)
	}
	if c.f == nil {
		if c.n.card.Export == nil {
			return nil, errors.New("a message before the session")
		}
		c.f = gpucctest.NewFirmware(c.n.card.Export, true)
	}
	switch what {
	case 'R':
		return c.f.Read(b)
	case 'W':
		return c.f.Write(b), nil
	case 'O':
		return c.f.Mover().Open(b)
	case 'E':
		return c.f.Mover().Seal(b), nil
	case 'K': // the driver's own first, then a program's
		return slices.Concat(c.f.Masks[1][:], c.f.Masks[0][:], c.f.Masks[2][:]), nil
	case 'C':
		c.sec, c.own = c.f.Security(0), make([]byte, ownN)
		if len(b) != 56 || !c.sec.Starts(b[:12], b[24:]) || !bytes.Equal(b[12:24], make([]byte, 12)) {
			return nil, errors.New("another count than the card's")
		}
		return []byte{1}, nil
	case 'F':
		at := binary.LittleEndian.Uint32(b)
		if c.own == nil || at > ownN-4096 {
			return nil, errors.New("no such memory")
		}
		return c.f.Mover().Seal(c.own[at:][:4096]), nil
	case 'P': // what it refuses it doesn't do, and nothing after it
		if c.refused != nil {
			return nil, nil
		}
		b, c.refused = c.security(b)
		return b, nil
	case 'Q', 'U': // both as offsets in the arena, whose card's part is mapped to itself
		at := c.ownVA - arenaVA
		q := &imageQueue{end: binary.LittleEndian.Uint64(b) - at, ring: binary.LittleEndian.Uint64(b[8:]) - at}
		if c.ownVA == 0 || q.end > ownN-0x200 || q.ring > ownN-8*entriesN {
			return nil, errors.New("a queue outside")
		}
		if what == 'Q' {
			c.out = c.f.Copy()
			c.queues = map[byte]*imageQueue{'D': q}
		} else {
			c.queues['G'] = q
		}
		return []byte{1}, nil
	case 'D', 'G':
		if c.refused != nil {
			return nil, nil
		}
		b, c.refused = c.work(c.queues[what], map[byte]gpucctest.Kind{'D': gpucctest.Copy, 'G': gpucctest.Compute}[what], b)
		return b, nil
	}
	return nil, errors.New("no such letter")
}

const (
	arenaVA  = 0x1020000000 // upstream's M2_AVA
	areaVA   = arenaVA + 0x170000
	areaN    = 0x10000
	ownN     = 0x20000
	entriesN = 32
)

// security runs a pushbuffer of the security engine: {where, how long} in the
// shared part, then that part. It returns what has become of it.
func (c *imageCard) security(b []byte) (area []byte, err error) {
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
	card.Run(append([]byte(nil), area[at:][:n]...), gpucctest.Security, c.sec)
	if card.Refused != "" {
		return nil, errors.New(card.Refused)
	}
	return area, nil
}

// imageQueue is a channel's queue in the card's memory: where it is there, and
// where its end pointer is.
type imageQueue struct {
	ring, end uint64
	get       uint32
}

// launch does what upstream's hello kernel does, by the descriptor: a v05 one
// for SM120, its constants, its threads, and the semaphore at the end.
func launch(card *gpucctest.Card, desc uint64) {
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
func (c *imageCard) work(q *imageQueue, kind gpucctest.Kind, area []byte) (_ []byte, err error) {
	if q == nil || len(area) != areaN {
		return nil, errors.New("a doorbell before the channel")
	}
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("%v", r)
		}
	}()
	card := c.engine(area)
	card.Launch = func(desc uint64) { launch(card, desc) }
	for put := binary.LittleEndian.Uint32(c.own[q.end+0x8c:]); q.get != put; q.get = (q.get + 1) % entriesN {
		e := binary.LittleEndian.Uint64(c.own[q.ring+8*uint64(q.get):])
		pb, shared := card.Mem(e&(1<<40-1), int(e>>42)*4)
		if shared || put >= entriesN {
			return nil, errors.New("a pushbuffer in shared memory, or an end past the queue")
		}
		if !card.Run(append([]byte(nil), pb...), kind, c.out) {
			return nil, errors.New("it waits for a semaphore that nobody writes")
		}
		if card.Refused != "" {
			return nil, errors.New(card.Refused)
		}
	}
	return area, nil
}

func (c *imageCard) engine(area []byte) *gpucctest.Card {
	card := &gpucctest.Card{Fatal: func(f string, a ...any) { panic(fmt.Sprintf(f, a...)) }}
	card.Mem = func(va uint64, n int) ([]byte, bool) {
		if o := va - areaVA; o < areaN && o+uint64(n) <= areaN {
			return area[o:][:n], true
		}
		// the card's: the one place there that the driver writes to. Its page tables
		// say where it is, and the first write is at its start
		if c.ownVA == 0 {
			c.ownVA = va
		}
		o := va - c.ownVA
		if va < arenaVA+0x200000 || o > ownN || o+uint64(n) > ownN {
			panic(fmt.Sprintf("%#x: not mapped", va))
		}
		return c.own[o:][:n], false
	}
	return card
}

func (c *imageCard) serve(conn net.Conn) error {
	h := make([]byte, 5)
	for {
		for h[0] = 0; h[0] != 0xFE; { // before it: text of the machine's firmware
			if _, err := io.ReadFull(conn, h[:1]); err != nil {
				return nil // the machine is off
			}
		}
		if _, err := io.ReadFull(conn, h); err != nil {
			return err
		}
		b := make([]byte, binary.LittleEndian.Uint32(h[1:]))
		if _, err := io.ReadFull(conn, b); err != nil {
			return err
		}
		if c.spoil != nil {
			c.spoil(h[0], b)
		}
		a, err := c.answer(h[0], b)
		if err != nil {
			a = nil // the card says no more
		}
		if c.change != nil {
			a = c.change(h[0], a)
		}
		conn.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(a))), a...))
		if err != nil {
			return err
		}
	}
}

func TestImage(t *testing.T) {
	top, _ := filepath.Abs("../../..")
	n := newNative(t)
	dir := t.TempDir()
	build := func(fault string) {
		t.Helper()
		c := exec.Command("sh", "scripts/gpu/bm.sh", "nvidia-gb20x")
		c.Dir = top
		c.Env = append(os.Environ(), "GB20X_CC=1", "GB20X_SIM=1", "GB20X_FAULT="+fault, "GB20X_CC_ANCHOR="+n.anchor)
		if out, err := c.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out[max(0, len(out)-3000):])
		}
	}
	// a start, until a line or the machine's end
	boot := func(until string, change func(byte, []byte) []byte, spoil func(byte, []byte)) (string, *imageCard, error) {
		t.Helper()
		d, _ := os.MkdirTemp(dir, "boot")
		disk, sock, serial := filepath.Join(d, "disk"), filepath.Join(d, "com2"), filepath.Join(d, "serial")
		os.MkdirAll(filepath.Join(disk, "EFI/BOOT"), 0o755)
		for from, to := range map[string]string{"build/gpu/bm/nvidia-gb20x/BOOTX64.EFI": "EFI/BOOT/BOOTX64.EFI", "build/gpu/bm/nvidia-gb20x/GSP.DAT": "GSP.DAT",
			"build/gguf/synth-g4-mix.gguf": "MODEL.GGUF"} {
			b, err := os.ReadFile(filepath.Join(top, from))
			if err != nil {
				t.Fatal(err)
			}
			os.WriteFile(filepath.Join(disk, to), b, 0o644)
		}
		os.WriteFile(filepath.Join(disk, "LLM.CFG"), []byte("mode=server\nmodel=MODEL.GGUF\n"), 0o644)
		l, err := net.Listen("unix", sock)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close()
		fw := os.Getenv("OVMF")
		if fw == "" {
			fw = "/usr/share/OVMF/OVMF_CODE_4M.fd"
		}
		q := exec.Command("qemu-system-x86_64", "-machine", "pc,accel=tcg", // as Google's: no MCFG table, the card behind a second root bridge
			"-cpu", "max", "-m", "3G", "-smp", "1", "-display", "none", "-monitor", "none", "-no-reboot",
			"-drive", "if=pflash,format=raw,readonly=on,file="+fw, "-drive", "if=none,id=d0,format=raw,file=fat:rw:"+disk, "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
			"-netdev", "user,id=n0", "-device", "virtio-net-pci,netdev=n0", "-device", "pxb,id=far,bus_nr=2,bus=pci.0", "-device", "edu,bus=far", "-serial", "file:"+serial, "-serial", "unix:"+sock)
		if err := q.Start(); err != nil {
			t.Fatal(err)
		}
		over := make(chan error, 1)
		go func() { over <- q.Wait() }()
		card := &imageCard{n: n, change: change, spoil: spoil, did: map[byte]int{}}
		n.card = &gpucctest.Session{Key: n.card.Key, Chain: n.card.Chain}
		served := make(chan error, 1)
		go func() {
			conn, err := l.Accept()
			if err != nil {
				served <- err
				return
			}
			served <- card.serve(conn)
		}()
		text := ""
		ended := false
		for end := time.Now().Add(15 * time.Minute); time.Now().Before(end) && !ended && !strings.Contains(text, until); time.Sleep(200 * time.Millisecond) {
			select {
			case <-over:
				ended = true
			default:
			}
			b, _ := os.ReadFile(serial)
			text = strings.ReplaceAll(string(b), "\r", "")
		}
		if !ended {
			q.Process.Kill()
			<-over
		}
		select {
		case err = <-served:
		case <-time.After(2 * time.Second):
			err = nil
		}
		return text, card, err
	}
	has := func(text string, lines ...string) {
		t.Helper()
		for _, l := range lines {
			if !strings.Contains(text, l) {
				t.Errorf("no line %q in\n%s", l, text[max(0, len(text)-4000):])
				return
			}
		}
	}

	build("")
	text, card, err := boot("[exit ", nil, nil)
	if err != nil || n.card.Refused != "" {
		t.Errorf("the card: %v %s", err, n.card.Refused)
	}
	has(text, "sev_sim: ok", "IOMMU: device address != host address", "CC session open", "CC security engine: a page into the card's memory, and the same bytes back",
		"CC copy channel: its queue in the card's memory; a page out, another in and out, the same bytes", "CC compute channel: its queue in the card's memory; the hello kernel ran there, 256 of 256",
		"TIE: the card is ready in confidential mode, and the engine does not run in it yet", "gpu: nvidia-gb20x bring-up stopped")
	if card.refused != nil || card.did['F'] != 1 || card.did['D'] != 4 || card.did['G'] != 2 {
		t.Errorf("the security engine: %v, asked %d times", card.refused, card.did['P'])
	}
	if card.did['S'] < 6 || card.did['R'] < 20 || card.did['O'] < 10 || card.did['E'] < card.did['O'] {
		t.Errorf("the card was asked too little: %v", card.did)
	}
	t.Logf("asked: %v", card.did)

	// one bit changed on the way back: the start ends, and says at what
	nth := func(what byte, at, off int) func(byte, []byte) []byte {
		i := 0
		return func(w byte, b []byte) []byte {
			if w == what {
				if i++; i == at && len(b) > off {
					b[off] ^= 1
				}
			}
			return b
		}
	}
	when := func(what byte, at, off int) func(byte, []byte) {
		i := 0
		return func(w byte, b []byte) {
			if w == what {
				if i++; i == at {
					b[off] ^= 1
				}
			}
		}
	}
	in := func(off int) func(byte, []byte) { // in the security engine's shared part
		return func(w byte, b []byte) {
			if w == 'P' {
				b[8+off] ^= 1 << 4
			}
		}
	}
	for name, c := range map[string]struct {
		change func(byte, []byte) []byte
		spoil  func(byte, []byte)
		line   string
	}{
		"the key exchange":                    {nth('S', 5, 60), nil, "CC FAIL: the session was refused, error "},
		"a message's body":                    {nth('W', 6, 3000), nil, "CC FAIL: a message from the firmware does not verify"},
		"a page of the card's":                {nth('E', 3, 100), nil, "CC FAIL: the firmware did not move a page"},
		"the security engine's IV mask":       {nth('K', 1, 13), nil, "CC FAIL: the security engine did not do what it was sent"},
		"the page that came through it":       {nth('F', 1, 100), nil, "CC FAIL: the firmware did not move a page"},
		"what it reads":                       {nil, in(0x5000 + 77), "CC FAIL: the security engine did not do what it was sent"},
		"a page from the copy engine":         {nth('D', 1, 0xe000+9), nil, "CC FAIL: a page from the copy engine does not verify"},
		"the answers of a launch":             {nth('D', 4, 0xe000+9), nil, "CC FAIL: a page from the copy engine does not verify"},
		"a page to the copy engine":           {nil, when('D', 2, 0xf000+9), "CC FAIL: the copy engine did not do what it was sent"},
		"where it writes to, a signed method": {nil, in(0x2000 + 28), "CC FAIL: the security engine did not do what it was sent"},
	} {
		text, _, _ := boot("[exit ", c.change, c.spoil)
		has(text, c.line, "gpu: nvidia-gb20x bring-up stopped")
		if strings.Contains(text, "TIE: the card is ready") {
			t.Errorf("%s changed: it went on", name)
		}
	}
	for fault, line := range map[string]string{"101": "in the one for developers", "102": "not in confidential mode"} {
		build(fault)
		text, card, _ := boot("[exit ", nil, nil)
		has(text, line, "gpu: nvidia-gb20x bring-up stopped")
		if len(card.did) != 0 {
			t.Errorf("fault %s: the card was asked: %v", fault, card.did)
		}
	}
}
