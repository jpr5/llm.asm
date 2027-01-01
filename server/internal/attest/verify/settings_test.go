package verify

import (
	"bufio"
	"encoding/binary"
	"io"
	"maps"
	"math/rand"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// What tie says of an LLM.CFG is what an image does with it: Settings against the images' own reader (cfg.asm, cfg.s), over files made up
// at random of the pieces that a reader can stumble over.  CFG_DRV: the drivers' commands, ";" between them (make test-answer-x86, -a64).
func TestSettingsAsm(t *testing.T) {
	cmds := os.Getenv("CFG_DRV")
	if cmds == "" {
		t.Skip("CFG_DRV is not set")
	}
	keys := []string{"mode", "model_path", "threads", "ctx_len", "port", "api_key", "engine_args", "steer", "steering"} // in both images
	pieces := []string{"=", "=", "=", "\n", "\n", "\n", "\r", "\r\n", "#", " ", "\t", "\x00", "--exact", "8443", "8080", "server", "é", "\xff", "\"", "\\", "PORT", "por", "ports", ",", ";"}
	r := rand.New(rand.NewSource(35))
	for _, cmd := range strings.Split(cmds, ";") {
		f := strings.Fields(cmd)
		c := exec.Command(f[0], f[1:]...)
		c.Stderr = os.Stderr
		in, _ := c.StdinPipe()
		pipe, _ := c.StdoutPipe()
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		out := bufio.NewReader(pipe)
		set, wrong := 0, 0
		for range 30000 {
			var b strings.Builder
			for range r.Intn(24) {
				switch r.Intn(6) {
				case 0: // mostly a line as it should be
					b.WriteString("\n" + keys[r.Intn(len(keys))] + "=")
				case 1:
					b.WriteString(keys[r.Intn(len(keys))])
				default:
					b.WriteString(pieces[r.Intn(len(pieces))])
				}
			}
			file := b.String()
			go in.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(file))), file...))
			var n [4]byte
			if _, err := io.ReadFull(out, n[:]); err != nil {
				t.Fatalf("%v at %q", err, file)
			}
			said := make([]byte, binary.LittleEndian.Uint32(n[:]))
			if _, err := io.ReadFull(out, said); err != nil {
				t.Fatal(err)
			}
			image, tie := map[string]string{}, map[string]string{}
			for s := range strings.SplitSeq(strings.TrimSuffix(string(said), "\x00"), "\x00") {
				if k, v, ok := strings.Cut(s, "="); ok {
					image[k] = v
				}
			}
			for k, v := range Settings([]byte(file)) {
				for _, known := range keys {
					if k == known {
						tie[k] = v
					}
				}
			}
			set += len(image)
			if !maps.Equal(image, tie) {
				if wrong++; wrong < 6 {
					t.Errorf("%s: %q\nimage %q\ntie   %q", cmd, file, image, tie)
				}
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(cmd, err)
		}
		if t.Logf("%s: 30000 files, %d settings, %d read in two ways", cmd, set, wrong); set < 5000 {
			t.Error("the files aren't what they were meant to be")
		}
	}
}
