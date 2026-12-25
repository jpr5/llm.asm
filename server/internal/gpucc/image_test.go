//go:build ccimage

package gpucc

import (
	"encoding/binary"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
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
	n      *native
	f      *gpucctest.Firmware
	change func(what byte, b []byte) []byte // of what goes back
	did    map[byte]int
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
	}
	return nil, errors.New("no such letter")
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
	boot := func(until string, change func(byte, []byte) []byte) (string, *imageCard, error) {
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
		q := exec.Command("qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max", "-m", "3G", "-smp", "1", "-display", "none", "-monitor", "none", "-no-reboot",
			"-drive", "if=pflash,format=raw,readonly=on,file="+fw, "-drive", "if=none,id=d0,format=raw,file=fat:rw:"+disk, "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
			"-netdev", "user,id=n0", "-device", "virtio-net-pci,netdev=n0", "-device", "edu", "-serial", "file:"+serial, "-serial", "unix:"+sock)
		if err := q.Start(); err != nil {
			t.Fatal(err)
		}
		over := make(chan error, 1)
		go func() { over <- q.Wait() }()
		card := &imageCard{n: n, change: change, did: map[byte]int{}}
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
	text, card, err := boot("ops: qwen3", nil)
	if err != nil || n.card.Refused != "" {
		t.Errorf("the card: %v %s", err, n.card.Refused)
	}
	has(text, "CC session open", "M2 ok: compute and copy channels", "gpu: nvidia-gb20x ready: GSP-RM up")
	if card.did['S'] < 6 || card.did['R'] < 20 || card.did['O'] < 20 || card.did['E'] < card.did['O'] {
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
	for name, c := range map[string]struct {
		change func(byte, []byte) []byte
		line   string
	}{
		"the key exchange":     {nth('S', 5, 60), "CC FAIL: the session was refused, error "},
		"a message's body":     {nth('W', 6, 3000), "CC FAIL: a message from the firmware does not verify"},
		"a page of the card's": {nth('E', 3, 100), "CC FAIL: the firmware did not move a page"},
	} {
		text, _, _ := boot("[exit ", c.change)
		has(text, c.line, "gpu: nvidia-gb20x bring-up stopped")
		if strings.Contains(text, "ready: GSP-RM up") {
			t.Errorf("%s changed: it went on", name)
		}
	}
	for fault, line := range map[string]string{"101": "in the one for developers", "102": "not in confidential mode"} {
		build(fault)
		text, card, _ := boot("[exit ", nil)
		has(text, line, "gpu: nvidia-gb20x bring-up stopped")
		if len(card.did) != 0 {
			t.Errorf("fault %s: the card was asked: %v", fault, card.did)
		}
	}
}
