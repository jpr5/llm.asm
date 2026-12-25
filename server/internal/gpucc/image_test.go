//go:build ccimage

package gpucc

import (
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// The no-OS Blackwell driver on a card in confidential mode, under QEMU: the card is
// gpucctest's. make test-gpu-gb20x-cc; needs what scripts/gpu/bm.sh needs, QEMU and OVMF.

func TestImage(t *testing.T) {
	top, _ := filepath.Abs("../../..")
	n, release := newNative(t), gpucctest.ReleaseOf(t)
	dir := t.TempDir()
	build := func(fault string) {
		t.Helper()
		c := exec.Command("sh", "scripts/gpu/bm.sh", "nvidia-gb20x")
		c.Dir = top
		c.Env = append(os.Environ(), "GB20X_SIM=1", "GB20X_FAULT="+fault, "GB20X_CC_ANCHOR="+n.anchor)
		if out, err := c.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out[max(0, len(out)-3000):])
		}
	}
	// a start, until a line or the machine's end
	boot := func(until string, change func(byte, []byte) []byte, spoil func(byte, []byte), then ...func(url string)) (string, *gpucctest.ImageCard, error) {
		t.Helper()
		card := &gpucctest.ImageCard{Release: release, S: &gpucctest.Session{Key: n.card.Key, Chain: n.card.Chain}, Change: change, Spoil: spoil, Did: map[byte]int{}}
		defer card.Free()
		m := gpucctest.Start(t, dir, card, map[string]string{"EFI/BOOT/BOOTX64.EFI": filepath.Join(top, "build/gpu/bm/nvidia-gb20x/BOOTX64.EFI"),
			"GSP.DAT": filepath.Join(top, "build/gpu/bm/nvidia-gb20x/GSP.DAT"), "MODEL.GGUF": filepath.Join(top, "build/gguf/synth-g4-mix.gguf")},
			"mode=server\nmodel=MODEL.GGUF\nname=synth\nmetadata=off\n")
		ended := m.Until(until, 15*time.Minute)
		if !ended && strings.Contains(m.Text(), until) {
			for _, f := range then {
				f(m.URL)
			}
		}
		text := m.Text()
		if !ended {
			m.Stop()
		}
		var err error
		select {
		case err = <-m.Served:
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
	ask := func(url string) {
		c := http.Client{Timeout: 10 * time.Minute}
		r, err := c.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"synth","messages":[{"role":"user","content":"one two three"}],"max_tokens":60,"temperature":0}`))
		if err != nil {
			t.Error(err)
			return
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		if r.StatusCode != 200 || !strings.Contains(string(b), `"choices"`) {
			t.Errorf("a request: %s %s", r.Status, b)
		}
	}
	text, card, err := boot("http: listening on", nil, nil, ask)
	if err != nil || card.S.Refused != "" {
		t.Errorf("the card: %v %s", err, card.S.Refused)
	}
	if !strings.Contains(text, "http: listening on") {
		t.Fatalf("no server:\n%s", text[max(0, len(text)-4000):])
	}
	has(text, "sev_sim: ok", "IOMMU: device address != host address", "CC session open", "CC security engine: a page into the card's memory, and the same bytes back",
		"CC copy channel: its queue in the card's memory; a page out, another in and out, the same bytes", "CC compute channel: its queue in the card's memory; the hello kernel ran there, 256 of 256",
		"gpu: nvidia-gb20x ready")
	if card.Refused != nil || card.Did['F'] != 1 || card.Did['D'] < 4 || card.Did['G'] < 3 {
		t.Errorf("the security engine: %v, asked %d times", card.Refused, card.Did['P'])
	}
	if card.Did['S'] < 6 || card.Did['R'] < 20 || card.Did['O'] < 10 || card.Did['E'] < card.Did['O'] {
		t.Errorf("the card was asked too little: %v", card.Did)
	}
	if card.Did['N'] < 4 { // the model alone has 35 MB, and there are new keys after 8
		t.Errorf("%d times new keys", card.Did['N'])
	}
	if card.Launches < 4 || card.Slots < 10*card.Launches/2 {
		t.Errorf("%d chains, %d launches", card.Launches, card.Slots)
	}
	if card.Turns < 30 { // the first tokens go the long way, and so does one after each change of keys
		t.Errorf("%d tokens the short way", card.Turns)
	}
	t.Logf("asked: %v; %d chains of %d launches, %d tokens the short way", card.Did, card.Launches, card.Slots, card.Turns)

	if os.Getenv("TIE_CC_IMAGE") == "start" { // while working on it
		t.Log(text[max(0, len(text)-3000):])
		return
	}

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
	var all sync.WaitGroup // each start is a machine of its own: some at a time
	turn := make(chan bool, max(1, min(8, runtime.NumCPU()/2)))
	aside := func(f func()) {
		all.Add(1)
		go func() {
			defer all.Done()
			turn <- true
			defer func() { <-turn }()
			f()
		}()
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
		aside(func() {
			text, _, _ := boot("[exit ", c.change, c.spoil)
			has(text, c.line, "gpu: nvidia-gb20x bring-up stopped")
			if strings.Contains(text, "gpu: nvidia-gb20x ready") {
				t.Errorf("%s changed: it went on", name)
			}
		})
	}
	// and once the engine is at work
	ds, gs := 0, 0
	for name, c := range map[string]struct {
		change func(byte, []byte) []byte
		spoil  func(byte, []byte)
		line   string
	}{
		"a piece of the model":          {nil, when('B', 5, 40), "CC FAIL: the copy engine did not do what it was sent"},
		"its tag":                       {nil, when('B', 6, 3), "CC FAIL: the copy engine did not do what it was sent"},
		"what comes back from a launch": {nth('b', 1, 7), nil, "CC FAIL: a page from the copy engine does not verify"},
		"a token to the card": {nil, func(what byte, b []byte) { // (nothing else is in that place after the start)
			if what == 'D' {
				if ds++; ds > 10 {
					b[0xf000+9] ^= 1
				}
			}
		}, "CC FAIL: the copy engine did not do what it was sent"},
		"a token back": {func(what byte, b []byte) []byte {
			if what == 'G' {
				if gs++; gs > 6 {
					b[0xe000+9] ^= 1
				}
			}
			return b
		}, nil, "CC FAIL: a page from the copy engine does not verify"},
		"new keys that it doesn't give": {func(what byte, b []byte) []byte {
			if what == 'N' {
				return nil
			}
			return b
		}, nil, "CC: the firmware gave the copy channel no new keys"},
	} {
		aside(func() {
			text := ""
			if (c.spoil != nil || strings.HasPrefix(name, "new keys")) && !strings.HasPrefix(name, "a token") { // the model doesn't even load
				text, _, _ = boot("[exit ", c.change, c.spoil)
			} else {
				text, _, _ = boot("http: listening on", c.change, c.spoil, func(url string) {
					h := http.Client{Timeout: 5 * time.Minute}
					if r, err := h.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"synth","messages":[{"role":"user","content":"one"}],"max_tokens":8}`)); err == nil {
						r.Body.Close()
						if r.StatusCode == 200 {
							t.Errorf("%s changed: an answer all the same", name)
						}
					}
				})
			}
			has(text, c.line, "CC: nothing more goes to the card after this.")
		})
	}
	all.Wait()
	for fault, line := range map[string]string{"101": "in the one for developers", "102": "not in confidential mode"} {
		build(fault)
		text, card, _ := boot("[exit ", nil, nil)
		has(text, line, "gpu: nvidia-gb20x bring-up stopped")
		if len(card.Did) != 0 {
			t.Errorf("fault %s: the card was asked: %v", fault, card.Did)
		}
	}
}
