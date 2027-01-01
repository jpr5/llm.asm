package attest

// AWS instances with NitroTPM, Graviton (arm64) among them. The TPM is the
// Nitro hypervisor's, and so is the signature: the server extends its
// measurements into a PCR and asks NitroTPM for an attestation document, the
// PCRs and the verifier's nonce in CBOR, signed (COSE_Sign1, ECDSA P-384)
// under AWS's Nitro root certificate. AWS vouches for what was measured.
// This is not a confidential VM: no CPU vendor signs anything, and the
// instance's memory is not encrypted against AWS.
//
// The document is asked for the way AWS's nitro-tpm-attest does it
// (github.com/aws/NitroTPM-Tools): the request goes into an NV index of the
// TPM, a vendor command makes the hypervisor replace it with the answer.
// Nothing here signs or checks a signature; crypto/sha512 hashes.

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/fxamacker/cbor/v2"
	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"
)

// PlatformNitroTPM is the Platform.Type of evidence with an attestation
// document from NitroTPM.
const PlatformNitroTPM = "nitrotpm"

// Platforms: every Platform.Type there is.
var Platforms = []string{PlatformAzureSNP, "sev-snp", PlatformAzureTDX, PlatformTDX, PlatformNitroTPM, PlatformGoogleVTPM}

// NitroDigest names the hash of the document's PCRs, the only one AWS
// defines: the TPM's SHA-384 bank.
const NitroDigest = "SHA384"

const (
	nitroRequest    = 0x20000001            // TPM2_VENDOR_AWS_NSM_REQUEST
	nitroBufferBase = 5 * 1024              // room for a document without optional fields
	nitroNVFirst    = 0x01000000            // first NV index handle
	nitroNVTries    = 256                   // handles tried for a free one
	nitroSubmits    = 5                     // of a command the TPM says to send again
	rmCommandCode   = 11<<16 | 0x100 | 0x43 // TPM_RC_COMMAND_CODE from the kernel's resource manager
)

// NitroDocument is the payload of the signed document.
type NitroDocument struct {
	ModuleID  string            `cbor:"module_id"`
	Timestamp uint64            `cbor:"timestamp"` // ms since 1970, the hypervisor's clock
	Digest    string            `cbor:"digest"`
	PCRs      map[uint32][]byte `cbor:"nitrotpm_pcrs"`
	// EnclavePCRs: set in a Nitro Enclave's document. The same root signs
	// those, over registers the enclave's owner names; never accepted here.
	EnclavePCRs cbor.RawMessage `cbor:"pcrs,omitempty"`
	Certificate []byte          `cbor:"certificate"` // of the signing key, DER
	CABundle    [][]byte        `cbor:"cabundle"`    // root first
	PublicKey   []byte          `cbor:"public_key"`
	UserData    []byte          `cbor:"user_data"`
	Nonce       []byte          `cbor:"nonce"`
}

// NitroSign1 is the document's envelope, a COSE_Sign1 (RFC 9052).
type NitroSign1 struct {
	_           struct{} `cbor:",toarray"`
	Protected   []byte
	Unprotected map[any]any
	Payload     []byte
	Signature   []byte
}

var cborMode = func() cbor.DecMode {
	m, err := cbor.DecOptions{
		DupMapKey:         cbor.DupMapKeyEnforcedAPF,
		FieldNameMatching: cbor.FieldNameMatchingCaseSensitive,
	}.DecMode()
	if err != nil {
		panic(err)
	}
	return m
}()

// ParseNitroDocument takes a signed document apart. It checks no signature:
// the verifier does (verify/nitrotpm.go).
func ParseNitroDocument(raw []byte) (*NitroSign1, *NitroDocument, error) {
	body := raw
	if len(raw) > 0 && raw[0]>>5 == 6 { // tagged, which AWS leaves open
		var tag cbor.RawTag
		if err := cborMode.Unmarshal(raw, &tag); err != nil {
			return nil, nil, fmt.Errorf("COSE_Sign1: %v", err)
		}
		if tag.Number != 18 {
			return nil, nil, fmt.Errorf("CBOR tag %d, want 18 (COSE_Sign1)", tag.Number)
		}
		body = tag.Content
	}
	s := &NitroSign1{}
	if err := cborMode.Unmarshal(body, s); err != nil {
		return nil, nil, fmt.Errorf("COSE_Sign1: %v", err)
	}
	d := &NitroDocument{}
	if err := cborMode.Unmarshal(s.Payload, d); err != nil {
		return nil, nil, fmt.Errorf("attestation document: %v", err)
	}
	return s, d, nil
}

// Algorithm is the signature algorithm the protected header names; an error
// if the header holds anything else besides.
func (s *NitroSign1) Algorithm() (int64, error) {
	var h map[int64]int64
	if err := cborMode.Unmarshal(s.Protected, &h); err != nil {
		return 0, fmt.Errorf("COSE protected header: %v", err)
	}
	alg, ok := h[1]
	if !ok || len(h) != 1 {
		return 0, errors.New("COSE protected header: want the algorithm and nothing else")
	}
	return alg, nil
}

// Signed is what the signature is over (RFC 9052, Sig_structure).
func (s *NitroSign1) Signed() ([]byte, error) {
	return cbor.Marshal([]any{"Signature1", s.Protected, []byte{}, s.Payload})
}

// NitroExtend is what a measurement extends into the SHA-384 bank: the
// SHA-384 of the event's 32-byte digest.
func NitroExtend(digest []byte) []byte {
	s := sha512.Sum384(digest)
	return s[:]
}

// NitroReplay extends the events onto base, a SHA-384 PCR value, and
// returns the value they give.
func NitroReplay(base []byte, events []Event) ([]byte, error) {
	v := append([]byte(nil), base...)
	for _, e := range events {
		d, err := hex.DecodeString(e.SHA256)
		if err != nil || len(d) != sha256.Size {
			return nil, fmt.Errorf("event %s: sha256 %q is not 32 bytes of hex", e.Name, e.SHA256)
		}
		h := sha512.New384()
		h.Write(v)
		h.Write(NitroExtend(d))
		v = h.Sum(nil)
	}
	return v, nil
}

type nitroState struct {
	// raw opens the TPM without the kernel's resource manager, which
	// carries vendor commands only from Linux 6.3 on; nil: no such device
	raw func() (transport.TPMCloser, error)
}

func readPCR384(t transport.TPM, pcr int) ([]byte, error) {
	r, err := tpm2.PCRRead{PCRSelectionIn: tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{
		{Hash: tpm2.TPMAlgSHA384, PCRSelect: tpm2.PCClientCompatible.PCRs(uint(pcr))},
	}}}.Execute(t)
	if err != nil {
		return nil, err
	}
	if len(r.PCRValues.Digests) != 1 || len(r.PCRValues.Digests[0].Buffer) != sha512.Size384 {
		return nil, fmt.Errorf("PCR %d: no SHA-384 value, which NitroTPM's documents hold", pcr)
	}
	return r.PCRValues.Digests[0].Buffer, nil
}

// OpenNitroTPM measures opt.Files into the PCR (the SHA-384 and SHA-256
// banks) and asks for one document, to know that this instance gives them
// and that they hold the PCR. raw: see nitroState. t is closed by Close
// (also when OpenNitroTPM fails).
func OpenNitroTPM(t transport.TPMCloser, raw func() (transport.TPMCloser, error), opt Options) (d *Device, err error) {
	dev := &Device{t: t, opt: opt, nitro: &nitroState{raw: raw}}
	defer func() {
		if err != nil {
			dev.Close()
			d = nil
		}
	}()
	if opt.GPU != nil { // a document is over the nonce itself, 64 bytes of anybody's choice: WithGPU couldn't be told from one
		return nil, errors.New("NitroTPM's evidence has no place for a GPU's report")
	}
	if opt.PCR < 8 || opt.PCR > 15 {
		return nil, fmt.Errorf("PCR %d: use 8..15 (not resettable by software)", opt.PCR)
	}
	most, err := tpmProperty(t, tpm2.TPMPTNVIndexMax)
	if err != nil {
		return nil, err
	}
	if need := nitroBufferBase + 64; most < uint32(need) {
		return nil, fmt.Errorf("the TPM holds at most %d bytes per NV index and an attestation document needs %d: "+
			"not a NitroTPM, or an instance type whose NitroTPM gives no documents", most, need)
	}
	if dev.base, err = readPCR384(t, opt.PCR); err != nil {
		return nil, err
	}
	digests, err := dev.measure()
	if err != nil {
		return nil, err
	}
	for i, h := range digests {
		_, err := tpm2.PCRExtend{
			PCRHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(opt.PCR), Auth: tpm2.PasswordAuth(nil)},
			Digests: tpm2.TPMLDigestValues{Digests: []tpm2.TPMTHA{
				{HashAlg: tpm2.TPMAlgSHA384, Digest: NitroExtend(h)},
				{HashAlg: tpm2.TPMAlgSHA256, Digest: h},
			}},
		}.Execute(t)
		if err != nil {
			return nil, fmt.Errorf("extend PCR %d with %s: %v", opt.PCR, dev.events[i].Name, err)
		}
	}
	if dev.value, err = readPCR384(t, opt.PCR); err != nil {
		return nil, err
	}
	want, err := NitroReplay(dev.base, dev.events)
	if err != nil {
		return nil, err
	}
	if string(want) != string(dev.value) {
		return nil, fmt.Errorf("PCR %d changed while TIE measured: something else extends it", opt.PCR)
	}
	raw1, err := dev.nitroDocument(make([]byte, 32))
	if err != nil {
		return nil, err
	}
	_, doc, err := ParseNitroDocument(raw1)
	if err != nil {
		return nil, err
	}
	if doc.Digest != NitroDigest || string(doc.PCRs[uint32(opt.PCR)]) != string(dev.value) {
		return nil, fmt.Errorf("the attestation document does not hold PCR %d's SHA-384 value", opt.PCR)
	}
	return dev, nil
}

func (d *Device) nitroEvidence(nonce, build []byte) (*Evidence, error) {
	doc, err := d.nitroDocument(nonce)
	if err != nil {
		return nil, err
	}
	ev := &Evidence{
		Schema: Schema, Nonce: hex.EncodeToString(nonce), Arch: d.opt.Arch, Mode: d.opt.Mode,
		PCR: d.opt.PCR, PCRBase: hex.EncodeToString(d.base), Events: d.Events(),
		Platform: &Platform{Type: PlatformNitroTPM, Document: doc},
	}
	if len(build) > 0 {
		ev.Build = build
	}
	return ev, nil
}

func tpmProperty(t transport.TPM, p tpm2.TPMPT) (uint32, error) {
	r, err := tpm2.GetCapability{Capability: tpm2.TPMCapTPMProperties, Property: uint32(p), PropertyCount: 1}.Execute(t)
	if err != nil {
		return 0, fmt.Errorf("TPM property %#x: %v", uint32(p), err)
	}
	l, err := r.CapabilityData.Data.TPMProperties()
	if err != nil {
		return 0, err
	}
	if len(l.TPMProperty) == 0 || l.TPMProperty[0].Property != p {
		return 0, fmt.Errorf("TPM property %#x: not reported", uint32(p))
	}
	return l.TPMProperty[0].Value, nil
}

// The request and the answer (github.com/aws/aws-nitro-enclaves-nsm-api).
type nsmAttestation struct {
	UserData  []byte `cbor:"user_data"`
	Nonce     []byte `cbor:"nonce"`
	PublicKey []byte `cbor:"public_key"`
}
type nsmRequest struct {
	Attestation nsmAttestation `cbor:"Attestation"`
}
type nsmResponse struct {
	Attestation struct {
		Document []byte `cbor:"document"`
	} `cbor:"Attestation"`
	Error string `cbor:"Error"`
}

// nitroDocument asks NitroTPM for a document over nonce.
func (d *Device) nitroDocument(nonce []byte) (doc []byte, err error) {
	defer func() {
		if err != nil {
			doc, err = nil, fmt.Errorf("NitroTPM attestation document: %w", err)
		}
	}()
	req, err := cbor.Marshal(nsmRequest{nsmAttestation{Nonce: nonce}})
	if err != nil {
		return nil, err
	}
	chunk, err := tpmProperty(d.t, tpm2.TPMPTNVBufferMax)
	if err != nil {
		return nil, err
	}
	n := int(min(chunk, 1024))
	if n == 0 {
		return nil, errors.New("the TPM reports an NV buffer of 0 bytes")
	}
	// the index is readable and writable with this value only; a TPM drops
	// zeros at the end of one, so the last byte is not zero
	auth := make([]byte, 64)
	if _, err := rand.Read(auth); err != nil {
		return nil, err
	}
	auth[63] |= 1
	owner := tpm2.AuthHandle{Handle: tpm2.TPMRHOwner, Auth: tpm2.PasswordAuth(nil)}
	size := nitroBufferBase + len(nonce)
	index := tpm2.TPMHandle(nitroNVFirst)
	for ; ; index++ {
		_, err := tpm2.NVDefineSpace{
			AuthHandle: owner,
			Auth:       tpm2.TPM2BAuth{Buffer: auth},
			PublicInfo: tpm2.New2B(tpm2.TPMSNVPublic{
				NVIndex: index, NameAlg: tpm2.TPMAlgSHA512, DataSize: uint16(size),
				// NoDA: else the TPM takes each power cut after a request for a wrong password, and after a few of them
				// it lets nobody write there for a while. Nobody guesses 64 random bytes, and the index lives for one request
				Attributes: tpm2.TPMANV{AuthRead: true, AuthWrite: true, NoDA: true, NT: tpm2.TPMNTOrdinary},
			}),
		}.Execute(d.t)
		if err == nil {
			break
		}
		if !errors.Is(err, tpm2.TPMRCNVDefined) {
			return nil, fmt.Errorf("define an NV index of %d bytes: %w", size, err)
		}
		if index == nitroNVFirst+nitroNVTries-1 {
			return nil, errors.New("no free NV index")
		}
	}
	name := tpm2.TPM2BName{}
	defer func() {
		_, e := tpm2.NVUndefineSpace{AuthHandle: owner, NVIndex: tpm2.NamedHandle{Handle: index, Name: name}}.Execute(d.t)
		if err == nil && e != nil {
			err = fmt.Errorf("remove NV index %#x: %w", uint32(index), e)
		}
	}()
	// the name changes with the first write, but goes into no command
	// authorized by a password
	pub, err := tpm2.NVReadPublic{NVIndex: index}.Execute(d.t)
	if err != nil {
		return nil, err
	}
	name = pub.NVName
	self := tpm2.AuthHandle{Handle: index, Name: name, Auth: tpm2.PasswordAuth(auth)}
	nv := tpm2.NamedHandle{Handle: index, Name: name}
	for off := 0; off < len(req); off += n {
		_, err := tpm2.NVWrite{AuthHandle: self, NVIndex: nv, Offset: uint16(off),
			Data: tpm2.TPM2BMaxNVBuffer{Buffer: req[off:min(off+n, len(req))]}}.Execute(d.t)
		if err != nil {
			return nil, fmt.Errorf("write the request: %w", err)
		}
	}
	if err := d.nitroCommand(uint32(index), auth); err != nil {
		return nil, err
	}
	out := make([]byte, 0, size)
	for len(out) < size {
		r, err := tpm2.NVRead{AuthHandle: self, NVIndex: nv, Offset: uint16(len(out)),
			Size: uint16(min(n, size-len(out)))}.Execute(d.t)
		if err != nil {
			return nil, fmt.Errorf("read the answer: %w", err)
		}
		if len(r.Data.Buffer) == 0 {
			return nil, errors.New("read the answer: nothing came")
		}
		out = append(out, r.Data.Buffer...)
	}
	var resp nsmResponse
	if _, err := cborMode.UnmarshalFirst(out, &resp); err != nil {
		return nil, fmt.Errorf("the answer: %w", err)
	}
	if resp.Error != "" {
		return nil, fmt.Errorf("refused: %q", resp.Error)
	}
	if len(resp.Attestation.Document) == 0 {
		return nil, errors.New("the answer holds no document")
	}
	return resp.Attestation.Document, nil
}

// nitroCommand sends the vendor command: through the resource manager, or,
// where the kernel does not carry it there, through the TPM device itself.
func (d *Device) nitroCommand(index uint32, auth []byte) error {
	cmd := nitroCommandBytes(index, auth)
	rc, err := submit(d.t, cmd)
	if err == nil && rc == rmCommandCode {
		if d.nitro.raw == nil {
			return errors.New("this kernel's TPM resource manager does not carry the command (Linux before 6.3): use /dev/tpm0")
		}
		t, err := d.nitro.raw()
		if err != nil {
			return fmt.Errorf("this kernel's TPM resource manager does not carry the command (Linux before 6.3), and the TPM device itself: %w", err)
		}
		defer t.Close()
		rc, err = submit(t, cmd)
		if err != nil {
			return err
		}
	}
	if err != nil {
		return err
	}
	if rc != 0 {
		return fmt.Errorf("the command: %w", tpm2.TPMRC(rc))
	}
	return nil
}

// nitroCommandBytes: go-tpm has no vendor commands, so this one is put
// together here: two handles, one password authorization, no parameters.
func nitroCommandBytes(index uint32, auth []byte) []byte {
	be := binary.BigEndian
	a := be.AppendUint32(nil, uint32(tpm2.TPMRSPW))
	a = be.AppendUint16(a, 0) // nonce
	a = append(a, 0)          // session attributes
	a = append(be.AppendUint16(a, uint16(len(auth))), auth...)
	c := be.AppendUint16(nil, uint16(tpm2.TPMSTSessions))
	c = be.AppendUint32(c, uint32(2+4+4+4+4+4+len(a)))
	c = be.AppendUint32(c, nitroRequest)
	c = be.AppendUint32(c, index) // authorizes
	c = be.AppendUint32(c, index) // holds the request
	c = be.AppendUint32(c, uint32(len(a)))
	return append(c, a...)
}

// submit sends a command, again while the TPM says to, and returns its
// response code.
func submit(t transport.TPM, cmd []byte) (uint32, error) {
	for i := 1; ; i++ {
		r, err := t.Send(cmd)
		if err != nil {
			return 0, err
		}
		if len(r) < 10 {
			return 0, fmt.Errorf("a TPM response of %d bytes", len(r))
		}
		rc := binary.BigEndian.Uint32(r[6:10])
		again := rc == uint32(tpm2.TPMRCRetry) || rc == uint32(tpm2.TPMRCTesting) || rc == uint32(tpm2.TPMRCYielded)
		if !again || i == nitroSubmits {
			return rc, nil
		}
	}
}
