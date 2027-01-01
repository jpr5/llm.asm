//go:build tpmsim

package verify

import (
	"encoding/pem"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"llm-asm/server/internal/attest/nitrotest"
)

// TestNitroMachine is the machine that cmd/tie's TestStartImage starts: a no-OS image in QEMU with
// HTTPS and the stand-in for NitroTPM, as testNitroImage has it. They speak through files in
// TIE_NITRO_MACHINE: this one writes root.pem and expect.json, starts the image once
// there is user-data, again when there is again-N, and ends when there is stop.
func TestNitroMachine(t *testing.T) {
	dir, path := os.Getenv("TIE_NITRO_MACHINE"), os.Getenv("TIE_NITRO_IMAGE")
	if dir == "" {
		t.Skip("TestStartImage of cmd/tie runs it")
	}
	put := func(name string, b []byte) {
		writeFile(t, filepath.Join(dir, name+".new"), b)
		if err := os.Rename(filepath.Join(dir, name+".new"), filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	is := func(name string) bool { _, err := os.Stat(filepath.Join(dir, name)); return err == nil }
	meta := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "PUT /latest/api/token":
			io.WriteString(w, "session")
		case "GET /latest/user-data":
			b, _ := os.ReadFile(filepath.Join(dir, "user-data"))
			w.Write(b)
		case "GET /latest/meta-data/public-ipv4":
			io.WriteString(w, os.Getenv("TIE_PUBLIC"))
		}
	}))
	defer meta.Close()
	signer := must(nitrotest.NewSigner(time.Now()))
	manifest := []byte(fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`, hexSHA("weights"), hexSHA("firmware")))
	cfg := fmt.Sprintf("mode=server\nmodel_path=MODEL.BIN\nport=8443\nip=10.0.2.15/24\ngw=10.0.2.2\nmetadata=aws\nmetadata_addr=10.0.2.2:%d\n", meta.Listener.Addr().(*net.TCPAddr).Port) + receiptCfg()
	put("root.pem", pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: signer.Root.Raw}))
	put("expect.json", must(must(NewImageExpect(path, []byte(cfg), manifest)).JSON()))
	for !is("user-data") {
		if is("stop") {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Setenv("IMAGE_MIB", "600")
	for n := 1; !is("stop"); n++ {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			d := t.TempDir()
			dev := nitroDevice{sim: openSim(t), fake: &nitrotest.TPM{Signer: signer, Now: time.Now()}}
			dev.fake.Real = dev.sim
			writeFile(t, filepath.Join(d, "LICENSES", "BUILD.JSON"), manifest)
			writeFile(t, filepath.Join(d, "weights"), []byte("weights"))
			writeFile(t, filepath.Join(d, "ROOT", "GSP.DAT"), []byte("firmware"))
			m := bootNitro(t, d, path, cfg, "AMAZON", dev, new(sync.Mutex))
			m.says("http: listening on")
			for !is("stop") && !is(fmt.Sprint("again-", n)) {
				time.Sleep(50 * time.Millisecond)
			}
			put("console", []byte(m.text()))
		})
	}
}
