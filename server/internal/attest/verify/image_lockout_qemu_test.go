//go:build tpmsim

package verify

// What power cuts do to a machine's proof (make test-baremetal-nitro-x86, -a64). A TPM counts a wrong password for each start
// after one, if something was used that it guards against guessing; after three it locks itself for a while. The TPM here is
// swtpm, a process of its own with its state in a folder: a power cut ends it and QEMU at once, and the next start has the
// same state. What only NitroTPM has comes from attest/nitrotest, as in image_nitro_qemu_test.go.

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"

	"llm-asm/server/internal/attest/nitrotest"
)

// swtpm is such a TPM. It keeps what the image does with the index of its request; an index of AWS's size is too large for it.
type swtpm struct {
	t     *testing.T
	state string
	cmd   *exec.Cmd
	c     net.Conn
	old   bool // the index as images up to v0.9.1 defined it: without NO_DA
	byes  int  // TPM2_Shutdown
}

func (s *swtpm) power(on bool) {
	s.t.Helper()
	if !on {
		s.c.Close()
		s.cmd.Process.Kill()
		s.cmd.Wait()
		s.cmd = nil
		return
	}
	dir := must(os.MkdirTemp("/tmp", "tie"))
	s.t.Cleanup(func() { os.RemoveAll(dir) })
	data := filepath.Join(dir, "data")
	s.cmd = exec.Command("swtpm", "socket", "--tpm2", "--tpmstate", "dir="+s.state, "--server", "type=unixio,path="+data,
		"--ctrl", "type=unixio,path="+filepath.Join(dir, "ctrl"), "--flags", "not-need-init,startup-clear")
	s.cmd.Stderr = os.Stderr
	if err := s.cmd.Start(); err != nil {
		s.t.Fatal(err)
	}
	for end := time.Now().Add(20 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		c, err := net.Dial("unix", data)
		if err == nil {
			s.c = c
			return
		}
		if time.Now().After(end) {
			s.t.Fatal(err)
		}
	}
}

func (s *swtpm) Send(cmd []byte) ([]byte, error) {
	if tpm2.TPMCC(binary.BigEndian.Uint32(cmd[6:])) == tpm2.TPMCCShutdown {
		s.byes++
	}
	if _, err := s.c.Write(cmd); err != nil {
		return nil, err
	}
	b := make([]byte, 10)
	if _, err := io.ReadFull(s.c, b); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(b[2:])
	if n < 10 || n > 4096 {
		return nil, fmt.Errorf("an answer of %d bytes", n)
	}
	b = append(b, make([]byte, n-10)...)
	_, err := io.ReadFull(s.c, b[10:])
	return b, err
}

// index sends what the image does with its index to this TPM too, smaller: the answer if this TPM refuses, else nil.
func (s *swtpm) index(cmd []byte) ([]byte, error) {
	c := slices.Clone(cmd)
	switch cc := tpm2.TPMCC(binary.BigEndian.Uint32(c[6:])); cc {
	case tpm2.TPMCCNVDefineSpace: // it ends with the index, the hash, the attributes, an empty policy and the size
		n := len(c)
		binary.BigEndian.PutUint16(c[n-2:], 1024)
		if s.old {
			c[n-8] &^= 2
		}
	case tpm2.TPMCCNVRead: // and this with the size and the offset
		binary.BigEndian.PutUint16(c[len(c)-4:], 16)
		binary.BigEndian.PutUint16(c[len(c)-2:], 0)
	case tpm2.TPMCCNVUndefineSpace, tpm2.TPMCCNVWrite:
	default: // AWS's own
		return nil, nil
	}
	r, err := s.Send(c)
	if err == nil && binary.BigEndian.Uint32(r[6:]) == 0 {
		r = nil
	}
	return r, err
}

// property is a number of the TPM's.
func (s *swtpm) property(p tpm2.TPMPT) uint32 {
	s.t.Helper()
	r, err := tpm2.GetCapability{Capability: tpm2.TPMCapTPMProperties, Property: uint32(p), PropertyCount: 1}.Execute(s)
	if err != nil {
		s.t.Fatal(err)
	}
	return must(r.CapabilityData.Data.TPMProperties()).TPMProperty[0].Value
}

func TestNitroPowerCuts(t *testing.T) {
	images := map[string]string{"GPU": os.Getenv("TIE_NITRO_IMAGE"), "CPU": os.Getenv("TIE_NITRO_CPU_IMAGE")}
	if images["GPU"]+images["CPU"] == "" {
		t.Skip("make test-baremetal-nitro-x86 and -a64 run it")
	}
	if _, err := exec.LookPath("swtpm"); err != nil {
		t.Fatal("this test needs swtpm")
	}
	for name, path := range images {
		if path != "" {
			t.Run(name, func(t *testing.T) { testPowerCuts(t, path, name == "GPU") })
		}
	}
}

func testPowerCuts(t *testing.T, path string, gpu bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	image, signer, nonce := must(os.ReadFile(path)), must(nitrotest.NewSigner(time.Now())), strings.Repeat("5a", 32)
	cfg := "mode=server\nmodel=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\nmetadata=off\ntoken=secret\n"
	if gpu {
		t.Setenv("IMAGE_MIB", "600")
	}
	// one start of the machine: whether it proves itself, and its end, a power cut or a stop that it does itself
	once := func(t *testing.T, tpm *swtpm, cut bool) (proves bool) {
		t.Helper()
		t.Run("start", func(t *testing.T) { // (its end is QEMU's)
			tpm.t = t
			tpm.power(true)
			dir, mu := t.TempDir(), new(sync.Mutex)
			dev := nitroDevice{sim: tpm, fake: &nitrotest.TPM{Signer: signer, Now: time.Now(), Real: tpm}, own: tpm.index}
			build := fmt.Sprintf(`{"model":{"sha256":"%s"}}`, hexSHA("weights"))
			if gpu {
				build = fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`, hexSHA("weights"), hexSHA("firmware"))
				writeFile(t, filepath.Join(dir, "ROOT", "GSP.DAT"), []byte("firmware"))
			}
			writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), []byte(build))
			writeFile(t, filepath.Join(dir, "weights"), []byte("weights"))
			m := bootNitro(t, dir, writeFile(t, filepath.Join(dir, "BOOT.EFI"), image), cfg, "AMAZON", dev, mu)
			m.token = "secret"
			m.says("http: listening on")
			m.https(t)
			q := must(http.NewRequestWithContext(ctx, "GET", m.url+"/v1/attestation?nonce="+nonce, nil))
			q.Header.Set("Authorization", "Bearer secret")
			resp := must(m.client.Do(q))
			body := must(io.ReadAll(resp.Body))
			resp.Body.Close()
			if proves = resp.StatusCode == 200; proves {
				wantNone(t, verifyBody(t, body, Expect{Nonce: must(hex.DecodeString(nonce)), Platforms: []string{"nitrotpm"}, nitroRoots: signer.Roots(), Manifest: []byte(build),
					ImageDigests: must(ImageDigestsFile(path)), ImageHTTPS: imageHTTPS(path), ConfigSHA256: hexSHA(cfg)}))
			} else if resp.StatusCode != 500 || !strings.Contains(m.text(), "attest: NV_Write (NitroTPM): rc 0000000000000921") {
				t.Errorf("status %d, and it isn't the TPM's lock: %s", resp.StatusCode, body)
			}
			if !cut {
				q := must(http.NewRequestWithContext(ctx, "POST", m.url+"/v1/internal/poweroff", nil))
				q.Header.Set("Authorization", "Bearer secret")
				if resp, err := m.client.Do(q); err == nil {
					resp.Body.Close()
				}
				select {
				case <-m.exited:
				case <-time.After(60 * time.Second):
					t.Error("it doesn't stop")
				}
			}
			mu.Lock()
			tpm.power(false)
			mu.Unlock()
		})
		return proves
	}
	const starts = 6
	t.Run("power cuts", func(t *testing.T) {
		tpm := &swtpm{state: t.TempDir()}
		for i := range starts {
			if !once(t, tpm, true) {
				t.Fatalf("start %d has no proof", i+1)
			}
		}
	})
	t.Run("locked by an older image", func(t *testing.T) { // which also shows that this test sees what it is for
		tpm := &swtpm{state: t.TempDir(), old: true}
		n := 0
		for n < starts && once(t, tpm, true) {
			n++
		}
		if n == starts || n == 0 {
			t.Fatalf("%d starts with the old index have a proof: this TPM doesn't lock itself as NitroTPM does", n)
		}
		tpm.old = false
		if !once(t, tpm, true) {
			t.Error("this image has no proof on a locked TPM")
		}
		tpm.old = true
		if once(t, tpm, true) {
			t.Error("the TPM wasn't locked any more, so that showed nothing")
		}
	})
	t.Run("stops of its own", func(t *testing.T) { // with TPM2_Shutdown even the old index does no harm
		tpm := &swtpm{state: t.TempDir(), old: true}
		for i := range starts {
			if !once(t, tpm, false) {
				t.Fatalf("start %d has no proof", i+1)
			}
			if tpm.byes != i+1 {
				t.Fatalf("%d TPM2_Shutdown in %d stops", tpm.byes, i+1)
			}
		}
		tpm.t = t
		tpm.power(true)
		if n := tpm.property(tpm2.TPMPTLockoutCounter); n != 0 {
			t.Errorf("the TPM counts %d wrong passwords", n)
		}
		tpm.power(false)
	})
}
