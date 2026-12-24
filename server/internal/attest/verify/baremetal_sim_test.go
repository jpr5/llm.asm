//go:build tpmsim

package verify

// Evidence that claims to be the bare-metal image's and is made by something
// else: a program with root on an ordinary Azure confidential VM has the genuine
// vTPM, and can extend PCR 4 and PCR 15 and write any event log it likes. What
// the quote does not cover, and what the event log says beside its digests
// (types, names), is only its word.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"

	"llm-asm/server/internal/attest"
)

// logOf is a crypto-agile event log with SHA-256 digests only.
func logOf(events []LogEvent) []byte {
	le := binary.LittleEndian
	spec := append([]byte("Spec ID Event03\x00"), 0, 0, 0, 0, 0, 2, 0, 2)
	spec = le.AppendUint32(spec, 1)
	spec = append(le.AppendUint16(le.AppendUint16(spec, algSHA256), 32), 0)
	b := le.AppendUint32(le.AppendUint32(nil, 0), evNoAction)
	b = append(b, make([]byte, 20)...)
	b = append(le.AppendUint32(b, uint32(len(spec))), spec...)
	for _, e := range events {
		b = le.AppendUint32(le.AppendUint32(le.AppendUint32(b, e.PCR), e.Type), 1)
		b = append(le.AppendUint16(b, algSHA256), e.Digest...)
		b = append(le.AppendUint32(b, uint32(len(e.Data))), e.Data...)
	}
	return b
}

func digest(b string) []byte { h := sha256.Sum256([]byte(b)); return h[:] }

func TestSimBareMetalForged(t *testing.T) {
	signer, roots := testSigner(t)
	const config, model = "mode=server\n", "weights"
	image := digest("the genuine BOOTX64.EFI")
	nonce := []byte(strings.Repeat("n", 32))
	exp := Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement},
		ImageDigests: []string{hex.EncodeToString(image)}, ConfigSHA256: hexSHA(config), PCRs: map[int]string{2: strings.Repeat("00", 32)}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}

	// what the firmware records when it boots an image, and what the image does
	event := func(pcr, kind uint32, sum, data []byte) LogEvent {
		return LogEvent{PCR: pcr, Type: kind, Digest: sum, Data: data}
	}
	boot := func(images ...[]byte) []LogEvent {
		out := []LogEvent{event(4, evEFIAction, digest(bootMarks[0]), []byte(bootMarks[0])), event(4, evSeparator, digest("\x00\x00\x00\x00"), make([]byte, 4))}
		for _, d := range images {
			out = append(out, event(4, evEFIBootSvcsApp, d, nil))
		}
		return out
	}
	tie := func(pcr uint32) []LogEvent {
		return []LogEvent{event(pcr, evIPL, digest(config), []byte("tie:config")), event(pcr, evIPL, digest(snpManifest()), []byte("tie:manifest")),
			event(pcr, evIPL, digest(model), []byte("tie:model"))}
	}
	linux := [][]byte{digest("shim"), digest("grub"), digest("linux")}

	quoted, receipt := attest.QualifyingData(nonce), ""
	// make extends done into a new vTPM, quotes pcrs, and serves log beside it.
	make_ := func(t *testing.T, pcr int, pcrs []int, done, log []LogEvent) *attest.Evidence {
		p := newParavisor(t, attest.HCLReportTypeSNP)
		p.report = (&fakeSNP{signer: signer}).quote
		for _, e := range done {
			_, err := tpm2.PCRExtend{PCRHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(e.PCR), Auth: tpm2.PasswordAuth(nil)},
				Digests: tpm2.TPMLDigestValues{Digests: []tpm2.TPMTHA{{HashAlg: tpm2.TPMAlgSHA256, Digest: e.Digest}}}}.Execute(p.TPMCloser)
			do(t, 0, err)
		}
		ak, err := tpm2.ReadPublic{ObjectHandle: tpm2.TPMHandle(attest.AzureAKHandle)}.Execute(p.TPMCloser)
		do(t, 0, err)
		pub, err := ak.OutPublic.Contents()
		do(t, pub, err)
		user := tpm2.TPMSNVPublic{NVIndex: attest.AzureUserDataIndex, NameAlg: tpm2.TPMAlgSHA256, DataSize: 64,
			Attributes: tpm2.TPMANV{OwnerWrite: true, OwnerRead: true, NoDA: true, NT: tpm2.TPMNTOrdinary}}
		_, err = tpm2.NVDefineSpace{AuthHandle: owner, PublicInfo: tpm2.New2B(user)}.Execute(p.TPMCloser)
		do(t, 0, err)
		nv, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(attest.AzureUserDataIndex)}.Execute(p.TPMCloser)
		do(t, 0, err)
		_, err = tpm2.NVWrite{AuthHandle: owner, NVIndex: tpm2.NamedHandle{Handle: attest.AzureUserDataIndex, Name: nv.NVName},
			Data: tpm2.TPM2BMaxNVBuffer{Buffer: attest.UserData(nonce)}}.Execute(p.TPMCloser)
		do(t, 0, err)
		hcl, err := p.hcl()
		do(t, hcl, err)
		sel := make([]uint, len(pcrs))
		for i, n := range pcrs {
			sel[i] = uint(n)
		}
		selection := tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{{Hash: tpm2.TPMAlgSHA256, PCRSelect: tpm2.PCClientCompatible.PCRs(sel...)}}}
		q, err := tpm2.Quote{SignHandle: tpm2.AuthHandle{Handle: attest.AzureAKHandle, Name: ak.Name, Auth: tpm2.PasswordAuth(nil)},
			QualifyingData: tpm2.TPM2BData{Buffer: quoted}, InScheme: tpm2.TPMTSigScheme{Scheme: tpm2.TPMAlgNull}, PCRSelect: selection}.Execute(p.TPMCloser)
		do(t, 0, err)
		ev := &attest.Evidence{Schema: attest.Schema, Kind: attest.KindBareMetal, Nonce: hex.EncodeToString(nonce), Receipt: receipt, Arch: "amd64", PCR: pcr,
			PCRBase: strings.Repeat("00", 32), PCRs: map[string]string{}, AK: &attest.Key{Public: tpm2.Marshal(pub)},
			Quote: &attest.Signed{Attest: q.Quoted.Bytes(), Signature: tpm2.Marshal(&q.Signature)}, Build: []byte(snpManifest()), EventLog: logOf(log),
			Platform: &attest.Platform{Type: attest.PlatformAzureSNP, HCLReport: hcl, UserData: hex.EncodeToString(attest.UserData(nonce)),
				VCEK: string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: signer.Vcek.Raw}))}}
		// the PCRs quoted as they are, the others as the log wants them
		for _, n := range []uint32{4, 15} {
			ev.PCRs[strconv.Itoa(int(n))] = hex.EncodeToString(ReplayLog(log, n))
		}
		for _, n := range pcrs {
			r, err := tpm2.PCRRead{PCRSelectionIn: tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{
				{Hash: tpm2.TPMAlgSHA256, PCRSelect: tpm2.PCClientCompatible.PCRs(uint(n))}}}}.Execute(p.TPMCloser)
			do(t, 0, err)
			ev.PCRs[strconv.Itoa(n)] = hex.EncodeToString(r.PCRValues.Digests[0].Buffer)
		}
		for _, e := range tie(0) {
			ev.Events = append(ev.Events, attest.Event{Name: strings.TrimPrefix(string(e.Data), "tie:"), SHA256: hex.EncodeToString(e.Digest)})
		}
		var out attest.Evidence
		if err := json.Unmarshal(must(json.Marshal(ev)), &out); err != nil {
			t.Fatal(err)
		}
		return &out
	}
	all := []int{0, 1, 2, 3, 4, 5, 6, 7, 15}
	genuine := append(boot(image), tie(15)...)
	t.Run("the image itself", func(t *testing.T) { wantOK(t, Verify(make_(t, 15, all, genuine, genuine), exp)) })

	// the quote covers the receipt, the paravisor's report the nonce as ever
	var plain, bound *attest.Evidence // one simulator at a time
	rec := unsigned(model, "request")
	h := sha256.Sum256([]byte(rec))
	t.Run("for a nonce", func(t *testing.T) { plain = make_(t, 15, all, genuine, genuine) })
	quoted, receipt = attest.ReceiptBinding(nonce, h), hex.EncodeToString(h[:])
	t.Run("for a receipt", func(t *testing.T) {
		bound = make_(t, 15, all, genuine, genuine)
		wantOK(t, VerifyReceipt([]byte(rec), nil, bound, exp))
		mustFail(t, Verify(bound, exp), "this was made for a receipt too")
		mustFail(t, VerifyReceipt([]byte(rec), nil, plain, exp), "made for a nonce alone")
		plain.Receipt, bound.Receipt = bound.Receipt, ""
		onlyFail(t, VerifyReceipt([]byte(rec), nil, plain, exp), "quote covers the hash of the nonce and the receipt")
		onlyFail(t, Verify(bound, exp), "quote covers SHA-256(nonce)")
	})
	quoted, receipt = attest.QualifyingData(nonce), ""
	t.Run("PCR 4 beside the quote, not in it", func(t *testing.T) {
		ran := append(boot(linux...), tie(15)...)
		onlyFail(t, Verify(make_(t, 15, []int{2, 15}, ran, genuine), exp), "quote covers PCR 4 and PCR 15")
	})
	t.Run("what really booted under another event type", func(t *testing.T) {
		ran := append(append(boot(linux...), event(4, evEFIBootSvcsApp, image, nil)), tie(15)...)
		for name, relabel := range map[string]func(*LogEvent){
			"action":             func(e *LogEvent) { e.Type, e.Data = evEFIAction, []byte(bootMarks[0]) },
			"separator":          func(e *LogEvent) { e.Type, e.Data = evSeparator, make([]byte, 4) },
			"IPL":                func(e *LogEvent) { e.Type = evIPL },
			"another action":     func(e *LogEvent) { e.Type, e.Data = evEFIAction, []byte("Exit Boot Services Invocation") },
			"a type nobody uses": func(e *LogEvent) { e.Type = 0x7fff },
		} {
			t.Run(name, func(t *testing.T) {
				log := append([]LogEvent(nil), ran...)
				for i := range log {
					for _, d := range linux {
						if bytes.Equal(log[i].Digest, d) {
							relabel(&log[i])
						}
					}
				}
				onlyFail(t, Verify(make_(t, 15, all, ran, log), exp), "boot image is the expected")
			})
		}
	})
	t.Run("measurements in a PCR anyone can reset", func(t *testing.T) {
		ran := append(boot(image), tie(23)...)
		mustFail(t, Verify(make_(t, 23, append(all, 23), ran, ran), exp), "measurement PCR is 15")
	})
}
