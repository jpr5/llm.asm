package verify

// The system image for AWS's GPU instances under QEMU (make
// test-gpu-aws-image). NOT AWS: this test is the TPM between QEMU and swtpm.
// All that the firmware, the kernel and the server ask of it goes to swtpm,
// but for what makes a NitroTPM of one: large NV indices and AWS's vendor
// command, which attest/nitrotest answers, with documents over swtpm's PCRs
// that a test root signs. When the image serves, the test checks its evidence
// and a signed receipt with the verifier that users run.

import (
	"bytes"
	"crypto/rand"
	"crypto/tls"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
)

// swtpm is the data channel to the real one.
type swtpm struct{ net.Conn }

func (s swtpm) Send(cmd []byte) ([]byte, error) {
	if _, err := s.Write(cmd); err != nil {
		return nil, err
	}
	return tpmMessage(s)
}

func tpmMessage(r io.Reader) ([]byte, error) {
	b := make([]byte, 10)
	if _, err := io.ReadFull(r, b); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(b[2:])
	if n < 10 || n > 1<<16 {
		return nil, fmt.Errorf("a TPM message of %d bytes", n)
	}
	b = append(b, make([]byte, n-10)...)
	_, err := io.ReadFull(r, b[10:])
	return b, err
}

func fdConn(fd int) (net.Conn, error) {
	f := os.NewFile(uintptr(fd), "socket")
	defer f.Close()
	return net.FileConn(f)
}

const (
	nitroVendor  = 0x20000001
	nitroAttr    = nitroVendor | 2<<25 // two handles
	setDataFD    = 16                  // swtpm's CMD_SET_DATAFD
	ptCommands   = 0x129               // TPM_PT_TOTAL_COMMANDS
	capCommands  = 2
	capTPMValues = 6
)

// nitroProxy stands between QEMU's control connection and swtpm's.
type nitroProxy struct {
	t    *testing.T
	fake *nitrotest.TPM
	mu   sync.Mutex
	docs int
}

// control carries QEMU's control messages; the data connection that it hands
// over stays here, and swtpm gets one of ours.
func (p *nitroProxy) control(qemu, tpm *net.UnixConn) {
	go io.Copy(qemu, tpm)
	buf, oob := make([]byte, 1<<16), make([]byte, 64)
	for {
		n, on, _, _, err := qemu.ReadMsgUnix(buf, oob)
		if err != nil || n == 0 {
			tpm.Close()
			return
		}
		out := []byte(nil)
		if on > 0 {
			m, err := syscall.ParseSocketControlMessage(oob[:on])
			if err != nil || len(m) != 1 || n < 4 || binary.BigEndian.Uint32(buf) != setDataFD {
				p.t.Errorf("control message: %v", err)
				return
			}
			fds, _ := syscall.ParseUnixRights(&m[0])
			pair, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM, 0)
			if err != nil {
				p.t.Error(err)
				return
			}
			out = syscall.UnixRights(pair[1])
			go p.data(must(fdConn(fds[0])), swtpm{must(fdConn(pair[0]))})
			defer syscall.Close(pair[1])
		}
		if _, _, err := tpm.WriteMsgUnix(buf[:n], out, nil); err != nil {
			return
		}
	}
}

func (p *nitroProxy) data(qemu net.Conn, real swtpm) {
	p.fake.Real = real
	for {
		cmd, err := tpmMessage(qemu)
		if err != nil {
			return
		}
		out, err := p.answer(cmd, real)
		if err != nil {
			p.t.Errorf("TPM command %x: %v", cmd[:10], err)
			return
		}
		if _, err := qemu.Write(out); err != nil {
			return
		}
	}
}

func (p *nitroProxy) answer(cmd []byte, real swtpm) ([]byte, error) {
	be := binary.BigEndian
	word := func(i int) uint32 {
		if len(cmd) < i+4 {
			return 0
		}
		return be.Uint32(cmd[i:])
	}
	ours := func(h uint32) bool { return h>>8 == 0x01000000>>8 }
	switch cc := be.Uint32(cmd[6:]); tpm2.TPMCC(cc) {
	case nitroVendor:
		p.mu.Lock()
		p.docs++
		p.mu.Unlock()
		p.fake.Now = time.Now()
		return p.fake.RM().Send(cmd)
	case tpm2.TPMCCNVDefineSpace, tpm2.TPMCCNVUndefineSpace:
		return p.fake.RM().Send(cmd)
	case tpm2.TPMCCNVReadPublic:
		if ours(word(10)) {
			return p.fake.RM().Send(cmd)
		}
	case tpm2.TPMCCNVRead, tpm2.TPMCCNVWrite:
		if ours(word(14)) {
			return p.fake.RM().Send(cmd)
		}
	case tpm2.TPMCCGetCapability:
		c, prop, n := word(10), word(14), word(18)
		if c == capTPMValues && n == 1 && (tpm2.TPMPT(prop) == tpm2.TPMPTNVIndexMax || tpm2.TPMPT(prop) == tpm2.TPMPTNVBufferMax) {
			return p.fake.RM().Send(cmd)
		}
		out, err := real.Send(cmd)
		if err != nil || len(out) < 19 {
			return out, err
		}
		// the kernel sends only commands that the TPM lists
		have := be.Uint32(out[15:])
		switch {
		case c == capTPMValues:
			for i := range have {
				if o := 19 + 8*i; be.Uint32(out[o:]) == ptCommands {
					be.PutUint32(out[o+4:], be.Uint32(out[o+4:])+1)
				}
			}
		case c == capCommands && have < n:
			out = be.AppendUint32(out, nitroAttr)
			be.PutUint32(out[15:], have+1)
			be.PutUint32(out[2:], uint32(len(out)))
		}
		return out, nil
	}
	return real.Send(cmd)
}

func TestImageNitroTPM(t *testing.T) {
	sock := os.Getenv("TIE_NITRO_SOCKET")
	if sock == "" {
		t.Skip("part of make test-gpu-aws-image")
	}
	url, token := os.Getenv("TIE_NITRO_URL"), os.Getenv("TIE_NITRO_TOKEN")
	var built struct {
		PCRs map[string]map[string]string `json:"pcrs"`
	}
	image := os.Getenv("TIE_NITRO_IMAGE")
	if err := json.Unmarshal(must(os.ReadFile(image+".json")), &built); err != nil {
		t.Fatal(err)
	}
	manifest := must(os.ReadFile(filepath.Join(filepath.Dir(image), "BUILD.JSON")))
	signer := must(nitrotest.NewSigner(time.Now()))
	p := &nitroProxy{t: t, fake: &nitrotest.TPM{Signer: signer}}
	l := must(net.Listen("unix", sock))
	defer l.Close()
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			d, err := net.Dial("unix", os.Getenv("TIE_NITRO_SWTPM"))
			if err != nil {
				t.Error(err)
				return
			}
			go p.control(c.(*net.UnixConn), d.(*net.UnixConn))
		}
	}()
	c := &http.Client{Timeout: 2 * time.Minute, Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}}
	var peer []byte
	ask := func(method, path string, body []byte) (int, []byte, error) {
		r := must(http.NewRequest(method, url+path, bytes.NewReader(body)))
		r.Header.Set("Authorization", "Bearer "+token)
		r.Header.Set("Content-Type", "application/json")
		a, err := c.Do(r)
		if err != nil {
			return 0, nil, err
		}
		defer a.Body.Close()
		peer = attest.TLSKeyDigest(a.TLS.PeerCertificates[0])
		b, err := io.ReadAll(a.Body)
		return a.StatusCode, b, err
	}
	wait := must(time.ParseDuration(os.Getenv("TIE_NITRO_WAIT")))
	for end := time.Now().Add(wait); ; time.Sleep(time.Second) {
		if s, _, err := ask("GET", "/healthz", nil); err == nil && s == 200 {
			break
		} else if time.Now().After(end) {
			t.Fatalf("the image does not serve after %v: %d %v", wait, s, err)
		}
	}
	nonce := make([]byte, 32)
	rand.Read(nonce)
	status, b, err := ask("GET", "/v1/attestation?nonce="+hex.EncodeToString(nonce), nil)
	if err != nil || status != 200 {
		t.Fatalf("evidence: %d %s %v", status, b, err)
	}
	var ev attest.Evidence
	if err := json.Unmarshal(b, &ev); err != nil {
		t.Fatal(err)
	}
	expect := func(change func(*Expect)) Expect {
		e := Expect{Nonce: nonce, nitroRoots: signer.Roots(), Manifest: manifest, TLSKey: hex.EncodeToString(peer),
			Platforms: []string{"nitrotpm"}, PCRs: map[int]string{}}
		for n, v := range built.PCRs["sha384"] {
			var i int
			fmt.Sscan(n, &i)
			e.PCRs[i] = v
		}
		var m struct {
			Engine string `json:"engine_sha256"`
			Server string `json:"server_sha256"`
		}
		json.Unmarshal(manifest, &m)
		e.EngineSHA256, e.ServerSHA256 = m.Engine, m.Server
		if change != nil {
			change(&e)
		}
		return e
	}
	request := []byte(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"receipt":true}`)
	receipt := func() []byte {
		status, answer, err := ask("POST", "/v1/chat/completions", request)
		if err != nil || status != 200 {
			t.Fatalf("answer: %d %s %v", status, answer, err)
		}
		return answer
	}
	r := Verify(&ev, expect(nil))
	for _, k := range r.Checks {
		t.Logf("%s %s", k.Status, k.What)
	}
	if os.Getenv("TIE_NITRO_CHANGED") != "" {
		// it serves an image that we signed too, with one byte of the model
		// changed; TIE_NITRO_IMAGE is the one that was expected
		failed := strings.Join(failedChecks(r), "\n")
		if r.OK() || !strings.Contains(failed, "PCR 4") || !strings.Contains(failed, "model") || strings.Contains(failed, "PCR 7") {
			t.Fatalf("want PCR 4 and the model to fail, and not PCR 7: %q", failed)
		}
		if VerifyReceipt(receipt(), request, &ev, expect(nil)).OK() {
			t.Error("its receipt passes")
		}
		t.Log("changed image and model refused")
		return
	}
	if !r.OK() || len(expect(nil).PCRs) != 4 {
		t.Fatalf("the image's evidence fails: %q", failedChecks(r))
	}
	for what, change := range map[string]func(*Expect){
		"AWS's own root":    func(e *Expect) { e.nitroRoots = nil },
		"another boot file": func(e *Expect) { e.PCRs[4] = strings.Repeat("ab", 48) },
		"other keys":        func(e *Expect) { e.PCRs[7] = strings.Repeat("ab", 48) },
		"another model":     func(e *Expect) { e.ModelSHA256 = strings.Repeat("ab", 32) },
		"another engine":    func(e *Expect) { e.EngineSHA256 = strings.Repeat("ab", 32) },
		"another nonce":     func(e *Expect) { e.Nonce = make([]byte, 32) },
		"not asked for":     func(e *Expect) { e.Platforms = nil },
	} {
		if Verify(&ev, expect(change)).OK() {
			t.Errorf("%s: passes", what)
		}
	}
	answer := receipt()
	if r := VerifyReceipt(answer, request, &ev, expect(nil)); !r.OK() {
		t.Errorf("the receipt fails: %q", failedChecks(r))
	}
	if VerifyReceipt(answer, append(request, ' '), &ev, expect(nil)).OK() {
		t.Error("the receipt passes for another request")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.docs != 2 {
		t.Error(errors.New("documents asked for: " + fmt.Sprint(p.docs) + ", want one at the start and one for the evidence"))
	}
	t.Logf("signed receipt checked; documents: %d", p.docs)
}
