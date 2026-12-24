//go:build tpmsim

package verify

// The server's side of google-vtpm on the TCG reference TPM: a boot log
// extended into its PCRs and Google's certificate and key template in its NV
// indices, as on a VM of Google's; the CA and the GPU are fakeGoogle's.

import (
	"crypto/ecdsa"
	"crypto/x509"
	"errors"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
)

func nvPut(t *testing.T, tpm transport.TPM, index uint32, b []byte) {
	t.Helper()
	pub := tpm2.TPMSNVPublic{NVIndex: tpm2.TPMHandle(index), NameAlg: tpm2.TPMAlgSHA256, DataSize: uint16(len(b)),
		Attributes: tpm2.TPMANV{OwnerWrite: true, OwnerRead: true, AuthRead: true, NoDA: true, NT: tpm2.TPMNTOrdinary}}
	_, err := tpm2.NVDefineSpace{AuthHandle: owner, PublicInfo: tpm2.New2B(pub)}.Execute(tpm)
	do(t, 0, err)
	for off := 0; off < len(b); off += 500 {
		r, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(index)}.Execute(tpm)
		do(t, 0, err)
		_, err = tpm2.NVWrite{AuthHandle: owner, NVIndex: tpm2.NamedHandle{Handle: tpm2.TPMHandle(index), Name: r.NVName}, Offset: uint16(off),
			Data: tpm2.TPM2BMaxNVBuffer{Buffer: b[off:min(off+500, len(b))]}}.Execute(tpm)
		do(t, 0, err)
	}
}

func extend(t *testing.T, tpm transport.TPM, pcr uint32, digest []byte) {
	t.Helper()
	_, err := tpm2.PCRExtend{PCRHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(pcr), Auth: tpm2.PasswordAuth(nil)},
		Digests: tpm2.TPMLDigestValues{Digests: []tpm2.TPMTHA{{HashAlg: tpm2.TPMAlgSHA256, Digest: digest}}}}.Execute(tpm)
	do(t, 0, err)
}

func TestSimGoogle(t *testing.T) {
	g := newFakeGoogle(t)
	tpm := openSim(t)
	for _, e := range must(attest.ParseEventLog(g.log)) {
		if e.Type != attest.EvNoAction && e.PCR < 15 {
			extend(t, tpm, e.PCR, e.Digest)
		}
	}
	template := akTemplate()
	k, err := tpm2.CreatePrimary{PrimaryHandle: tpm2.TPMRHEndorsement, InPublic: tpm2.New2B(template)}.Execute(tpm)
	do(t, 0, err)
	pub, err := k.OutPublic.Contents()
	do(t, pub, err)
	key, err := tpm2.Pub(*pub)
	do(t, key, err)
	tpm2.FlushContext{FlushHandle: k.ObjectHandle}.Execute(tpm)
	g.cert = g.certify(key.(*ecdsa.PublicKey), nil)
	nvPut(t, tpm, attest.GoogleAKCertIndex, append(g.cert, make([]byte, 9)...)) // the index may be larger
	nvPut(t, tpm, attest.GoogleAKTemplateIndex, tpm2.Marshal(&template))

	asked := 0
	opt := attest.Options{PCR: 15, Files: snpFiles(t, "weights"), Arch: "amd64", EventLog: g.log, CACert: g.fetch,
		GPU: func(nonce []byte) (*attest.GPUReport, error) { asked++; return g.gpu.report(nonce), nil }}
	open := func(o attest.Options) (*attest.Device, error) { return attest.OpenGoogleVTPM(keepOpen{tpm}, o) }

	t.Run("a server", func(t *testing.T) {
		for range 2 { // a start, and another in the same boot
			d, err := open(opt)
			if err != nil {
				t.Fatal(err)
			}
			if asked == 0 {
				t.Error("the GPU was not asked at the start")
			}
			exp := g.expect()
			ev := evidence(t, d, exp.Nonce, nil)
			wantNone(t, Verify(ev, exp))
			if vm := d.GoogleVM(); vm == nil || vm.ProjectID != "a-project" || vm.Instance != "a-vm" {
				t.Errorf("%+v", vm)
			}
			// another request, another nonce: the GPU signs again
			exp.Nonce = []byte(strings.Repeat("m", 32))
			was := asked
			wantNone(t, Verify(evidence(t, d, exp.Nonce, nil), exp))
			if asked != was+1 {
				t.Errorf("the GPU was asked %d times for one request", asked-was)
			}
			// a receipt, against the evidence of its start
			const request = `{"messages":[]}`
			exp.Nonce = nil
			wantNone(t, VerifyReceipt(d.SignReceipt([]byte(unsigned("weights", request))), []byte(request), ev, exp))
			d.Close()
		}
	})
	t.Run("a server that does not start", func(t *testing.T) {
		for want, c := range map[string]func(*attest.Options){
			"event log":       func(o *attest.Options) { o.EventLog = nil },
			`says "none"`:     func(o *attest.Options) { o.EventLog = sampleFile(t, "google-ubuntu-2104-none.eventlog") },
			"does not replay": func(o *attest.Options) { o.EventLog = logWith(t, g.log, 0, 8, func(b []byte) { b[0] ^= 1 }, true) },
			"no NVIDIA GPU":   func(o *attest.Options) { o.GPU = nil },
			"not in confidential mode": func(o *attest.Options) {
				o.GPU = func([]byte) (*attest.GPUReport, error) { return nil, errors.New("not in confidential mode") }
			},
			"no address for the certifica": func(o *attest.Options) { o.CACert = nil },
			"nobody there": func(o *attest.Options) {
				o.CACert = func(string) ([]byte, error) { return nil, errors.New("nobody there") }
			},
			"ECDSA verification failure": func(o *attest.Options) { o.CACert = func(string) ([]byte, error) { return g.root.Raw, nil } },
		} {
			o := opt
			c(&o)
			if d, err := open(o); err == nil || d != nil || !strings.Contains(err.Error(), want) {
				t.Errorf("want %q, got %v", want, err)
			}
		}
	})
	t.Run("a certificate for another key", func(t *testing.T) {
		tpm2.NVUndefineSpace{AuthHandle: owner, NVIndex: tpm2.NamedHandle{Handle: attest.GoogleAKCertIndex, Name: nvName(t, tpm, attest.GoogleAKCertIndex)}}.Execute(tpm)
		if _, err := open(opt); err == nil || !strings.Contains(err.Error(), "no attestation key certificate of Google's") {
			t.Errorf("no certificate: %v", err)
		}
		nvPut(t, tpm, attest.GoogleAKCertIndex, g.certify(&g.key.PublicKey, func(*x509.Certificate, *attest.GoogleVM) {}))
		if _, err := open(opt); err == nil || !strings.Contains(err.Error(), "not the one Google's certificate is for") {
			t.Errorf("another key: %v", err)
		}
	})
}

func nvName(t *testing.T, tpm transport.TPM, index uint32) tpm2.TPM2BName {
	r, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(index)}.Execute(tpm)
	do(t, 0, err)
	return r.NVName
}
