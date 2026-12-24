//go:build tpmsim

package verify

// The no-OS GPU image's attestation on AWS (x86/baremetal/platform/nitro.asm) under
// QEMU, with the test engine (make test-baremetal-nitro-x86). NOT AWS: the TPM
// behind QEMU's device is the TCG reference TPM, with what makes a NitroTPM of it from
// attest/nitrotest: a large NV index and AWS's command, whose documents a test root
// signs. The firmware is OVMF, and says it is AWS's in its ACPI tables.

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
)

// nitroDevice sends what NitroTPM has beyond a TPM to nitrotest, the rest to sim.
type nitroDevice struct {
	sim  transport.TPM
	fake *nitrotest.TPM
}

func (d nitroDevice) Send(cmd []byte) ([]byte, error) {
	to := d.sim
	switch cc := tpm2.TPMCC(binary.BigEndian.Uint32(cmd[6:])); cc {
	case 0x20000001, tpm2.TPMCCNVDefineSpace, tpm2.TPMCCNVUndefineSpace:
		to = d.fake.RM()
	case tpm2.TPMCCNVRead, tpm2.TPMCCNVWrite:
		if binary.BigEndian.Uint32(cmd[14:]) == 0x01000000 {
			to = d.fake.RM()
		}
	}
	return to.Send(cmd)
}

func TestNitroImage(t *testing.T) {
	path := os.Getenv("TIE_NITRO_IMAGE")
	if path == "" {
		t.Skip("make test-baremetal-nitro-x86 runs it")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	image := must(os.ReadFile(path))
	signer := must(nitrotest.NewSigner(time.Now()))
	manifest := func(model, firmware string) []byte {
		return []byte(fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`, hexSHA(model), hexSHA(firmware)))
	}
	nonce := bytes.Repeat([]byte{0x5A}, 32)
	cfg := "mode=server\nmodel=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\nmetadata=off\ntoken=secret\n"
	type disk struct {
		image           []byte
		cfg             string
		model, firmware string
		oem             string
		build           []byte
	}
	right := disk{image, cfg, "weights", "firmware", "AMAZON", manifest("weights", "firmware")}
	start := func(t *testing.T, d disk) (*qemuGuest, *nitrotest.TPM, *sync.Mutex) {
		t.Helper()
		dir := t.TempDir()
		dev := nitroDevice{sim: openSim(t), fake: &nitrotest.TPM{Signer: signer, Now: time.Now()}}
		dev.fake.Real = dev.sim
		mu := new(sync.Mutex)
		sock := filepath.Join(dir, "tpm")
		emulator(t, dev, mu, sock)
		writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), d.build)
		writeFile(t, filepath.Join(dir, "weights"), []byte(d.model))
		if d.firmware != "" {
			writeFile(t, filepath.Join(dir, "ROOT", "GSP.DAT"), []byte(d.firmware))
		}
		m := boot(t, dir, writeFile(t, filepath.Join(dir, "BOOTX64.EFI"), d.image), d.cfg, 2, "-machine", "x-oem-id="+d.oem,
			"-chardev", "socket,id=tpm,path="+sock, "-tpmdev", "emulator,id=tpm0,chardev=tpm", "-device", "tpm-crb,tpmdev=tpm0")
		m.token = "secret"
		m.says("http: listening on")
		return m, dev.fake, mu
	}
	expect := func(d disk) Expect {
		return Expect{Nonce: nonce, Platforms: []string{"nitrotpm"}, nitroRoots: signer.Roots(), Manifest: manifest("weights", "firmware"),
			ImageDigests: must(ImageDigestsFile(path)), ConfigSHA256: hexSHA(d.cfg)}
	}

	t.Run("right", func(t *testing.T) {
		d := right
		d.cfg += receiptCfg()
		m, fake, mu := start(t, d)
		m.says("attest: PCR 15: config, manifest, model and GPU firmware")
		exp := expect(d)
		body := m.fetch(ctx, t, hex.EncodeToString(nonce), 200)
		r := verifyBody(t, body, exp)
		wantNone(t, r)
		for _, line := range []string{"it holds SHA-256(nonce)", "measurements start from zero", "events: config, manifest, model, firmware", "events replay to the signed PCR 15",
			"event log replays to the signed PCR 4", "boot image is the expected BOOTX64.EFI (Authenticode sha384", "measured LLM.CFG is the expected one",
			"measured model", "measured GPU firmware"} {
			hasCheck(t, r, "ok", line)
		}
		mu.Lock()
		left := len(fake.NV)
		mu.Unlock()
		if left != 0 {
			t.Errorf("%d NV indices left behind", left)
		}
		for name, c := range map[string]struct {
			change func(*Expect)
			fails  string
		}{
			"AWS's own root":   {func(e *Expect) { e.nitroRoots = nil }, "chained to AWS's Nitro root"},
			"not asked for":    {func(e *Expect) { e.Platforms = nil }, "nitrotpm is not accepted"},
			"another nonce":    {func(e *Expect) { e.Nonce = bytes.Repeat([]byte{1}, 32) }, "it holds SHA-256(nonce)"},
			"another PCR 7":    {func(e *Expect) { e.PCRs = map[int]string{7: strings.Repeat("ab", 48)} }, "PCR 7 equals"},
			"another LLM.CFG":  {func(e *Expect) { e.ConfigSHA256 = hexSHA("x") }, "LLM.CFG is the expected"},
			"another model":    {func(e *Expect) { e.ModelSHA256 = hexSHA("x") }, "model is the expected"},
			"another manifest": {func(e *Expect) { e.Manifest = manifest("weights", "x") }, "measured GPU firmware"},
		} {
			t.Run(name, func(t *testing.T) {
				e := expect(d)
				c.change(&e)
				mustFail(t, verifyBody(t, body, e), c.fails)
			})
		}
		// a log that leaves the boot file out does not fit the signed PCR
		var ev attest.Evidence
		if err := json.Unmarshal(body, &ev); err != nil {
			t.Fatal(err)
		}
		digest := must(hex.DecodeString(exp.ImageDigests[1]))
		ev.EventLog = bytes.Replace(ev.EventLog, digest, bytes.Repeat([]byte{7}, 48), 1)
		mustFail(t, Verify(&ev, exp), "event log replays to the signed PCR 4")

		// nobody signs that a file was absent
		if err := json.Unmarshal(body, &ev); err != nil {
			t.Fatal(err)
		}
		ev.Events[3].Absent = true
		mustFail(t, Verify(&ev, exp), "measured firmware is said to be absent")
		// without any manifest the GPU firmware is compared with nothing
		ev.Events[3].Absent, ev.Build = false, nil
		e := exp
		e.Manifest = nil
		hasCheck(t, Verify(&ev, e), "warn", "measured GPU firmware")

		m.receipts(ctx, t, exp, "it holds the hash of the nonce and the receipt", func() int {
			mu.Lock()
			defer mu.Unlock()
			return len(fake.Vendor)
		})
		// what names a receipt, sent as a nonce: the image has another value signed
		var receipt [32]byte
		copy(receipt[:], bytes.Repeat([]byte{9}, 32))
		asked := attest.ReceiptBinding(nonce, receipt)
		if err := json.Unmarshal(m.fetch(ctx, t, hex.EncodeToString(asked), 200), &ev); err != nil {
			t.Fatal(err)
		}
		ev.Nonce, ev.Receipt = hex.EncodeToString(nonce), hex.EncodeToString(receipt[:])
		e = exp
		e.Receipt = receipt[:]
		onlyFail(t, Verify(&ev, e), "it holds the hash of the nonce and the receipt")
		m.fetch(ctx, t, "abcd", 400)

		mu.Lock()
		fake.Retry = 2 // the TPM is busy, twice
		mu.Unlock()
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), exp))
		mu.Lock()
		fake.Refuse = "InternalError"
		mu.Unlock()
		m.fetch(ctx, t, hex.EncodeToString(nonce), 500)
		m.says("attest: NitroTPM gave no document")
		mu.Lock()
		fake.Refuse = ""
		mu.Unlock()
		m.chat(t)
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), exp))
	})

	// each of these starts, serves and gives evidence, and one check fails
	changed := slices.Clone(image)
	i := bytes.Index(changed, []byte("attest: PCR 15"))
	changed[i] ^= 0x20
	for name, c := range map[string]struct {
		change func(*disk)
		fails  string
	}{
		"image":       {func(d *disk) { d.image = changed }, "boot image is the expected"},
		"model":       {func(d *disk) { d.model = "Weights" }, "is the manifest's model"},
		"firmware":    {func(d *disk) { d.firmware = "Firmware" }, "measured GPU firmware"},
		"no firmware": {func(d *disk) { d.firmware = "" }, "measured GPU firmware"},
	} {
		t.Run("changed: "+name, func(t *testing.T) {
			d := right
			c.change(&d)
			m, _, _ := start(t, d)
			onlyFail(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), expect(d)), c.fails)
		})
	}
	t.Run("changed: LLM.CFG", func(t *testing.T) {
		d := right
		d.cfg += "name=other\n"
		m, _, _ := start(t, d)
		onlyFail(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), expect(right)), "LLM.CFG is the expected")
	})
	t.Run("a manifest that is no manifest", func(t *testing.T) { // the evidence would not fit the answer's memory
		d := right
		d.build = bytes.Repeat([]byte{'x'}, 3<<20)
		m, _, _ := start(t, d)
		m.says("attest: cannot use the build manifest")
		m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
		m.chat(t)
	})
	t.Run("not on AWS", func(t *testing.T) {
		d := right
		d.oem = "OTHER"
		m, _, _ := start(t, d)
		m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
		m.chat(t)
	})
}
