// Package nitrotest is for tests only: a NitroTPM in software, as far as
// attest.OpenNitroTPM uses one, and a certificate chain of its own in place
// of AWS's that signs its attestation documents. It is written from AWS's
// documentation and the source of AWS's nitro-tpm-attest. Nothing in it comes
// from a real instance, and no server links it.
package nitrotest

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/sha512"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/binary"
	"fmt"
	"math/big"
	"time"

	"github.com/fxamacker/cbor/v2"
	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
)

// Signer is a test root, two CAs below it and a signing certificate that is
// valid for three hours, as AWS's are.
type Signer struct {
	Root   *x509.Certificate
	Bundle [][]byte // as the document carries it, root first
	Leaf   []byte
	Key    *ecdsa.PrivateKey
}

// NewSigner makes a chain whose signing certificate is valid from an hour
// before now to two hours after.
func NewSigner(now time.Time) (*Signer, error) {
	s := &Signer{}
	var parent *x509.Certificate
	var parentKey *ecdsa.PrivateKey
	for i, c := range []struct {
		name     string
		from, to time.Duration
	}{
		{"test root", -24 * 365 * time.Hour, 24 * 3650 * time.Hour},
		{"test region", -48 * time.Hour, 240 * time.Hour},
		{"test zone", -12 * time.Hour, 24 * time.Hour},
		{"test instance", -time.Hour, 2 * time.Hour},
	} {
		key, err := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
		if err != nil {
			return nil, err
		}
		t := &x509.Certificate{
			SerialNumber: big.NewInt(int64(i + 1)), Subject: pkix.Name{CommonName: c.name},
			NotBefore: now.Add(c.from), NotAfter: now.Add(c.to),
			BasicConstraintsValid: true, IsCA: i < 3, KeyUsage: x509.KeyUsageCertSign,
			SignatureAlgorithm: x509.ECDSAWithSHA384,
		}
		if i == 3 {
			t.KeyUsage = x509.KeyUsageDigitalSignature
		}
		if parent == nil {
			parent, parentKey = t, key
		}
		der, err := x509.CreateCertificate(rand.Reader, t, parent, &key.PublicKey, parentKey)
		if err != nil {
			return nil, err
		}
		if parent, err = x509.ParseCertificate(der); err != nil {
			return nil, err
		}
		parentKey = key
		if i == 0 {
			s.Root = parent
		}
		if i < 3 {
			s.Bundle = append(s.Bundle, der)
		} else {
			s.Leaf, s.Key = der, key
		}
	}
	return s, nil
}

// Roots holds the test root alone.
func (s *Signer) Roots() *x509.CertPool {
	p := x509.NewCertPool()
	p.AddCert(s.Root)
	return p
}

// Sign wraps a payload in a COSE_Sign1 signed by the key. header: the
// protected header; nil: ES384.
func (s *Signer) Sign(payload []byte, header map[int]int) ([]byte, error) {
	if header == nil {
		header = map[int]int{1: -35}
	}
	prot, err := cbor.Marshal(header)
	if err != nil {
		return nil, err
	}
	c := attest.NitroSign1{Protected: prot, Unprotected: map[any]any{}, Payload: payload}
	msg, err := c.Signed()
	if err != nil {
		return nil, err
	}
	h := sha512.Sum384(msg)
	R, S, err := ecdsa.Sign(rand.Reader, s.Key, h[:])
	if err != nil {
		return nil, err
	}
	c.Signature = append(R.FillBytes(make([]byte, 48)), S.FillBytes(make([]byte, 48))...)
	return cbor.Marshal(c)
}

// TPM is the software NitroTPM. Its fields change how it behaves.
type TPM struct {
	Signer *Signer
	Now    time.Time // the documents' timestamp
	// PCRs of the two banks, 24 each; zero to start with. With Real set,
	// PCR commands go to that TPM (a simulator) instead.
	SHA384 [24][48]byte
	SHA256 [24][32]byte
	Real   transport.TPM

	NVIndexMax uint32                      // default 8192
	Taken      int                         // NV indices already defined by others
	OldKernel  bool                        // the resource manager refuses the vendor command
	Retry      int                         // times the vendor command asks to be sent again
	Refuse     string                      // the NSM's error instead of a document
	Edit       func(*attest.NitroDocument) // changes a document before it is signed

	NV     map[uint32]*Index
	Vendor []string // where vendor commands arrived: "rm", "raw"
}

// Index is an NV index somebody defined.
type Index struct {
	pub  tpm2.TPMSNVPublic
	auth []byte
	data []byte
}

// RM is the TPM as /dev/tpmrm0 shows it, Raw as /dev/tpm0 does.
func (t *TPM) RM() transport.TPMCloser           { return port{t, "rm"} }
func (t *TPM) Raw() (transport.TPMCloser, error) { return port{t, "raw"}, nil }

type port struct {
	t    *TPM
	name string
}

func (port) Close() error { return nil }

const (
	vendorCC = 0x20000001 // TPM2_VENDOR_AWS_NSM_REQUEST
	rmLayer  = 11 << 16
)

func (p port) Send(cmd []byte) ([]byte, error) {
	t := p.t
	if t.NV == nil {
		t.NV = map[uint32]*Index{}
		for i := range t.Taken {
			t.NV[0x01000000+uint32(i)] = &Index{}
		}
	}
	r := &reader{b: cmd}
	sessions := r.u16() == uint16(tpm2.TPMSTSessions)
	if n := r.u32(); int(n) != len(cmd) {
		return nil, fmt.Errorf("a command of %d bytes says %d", len(cmd), n)
	}
	cc := r.u32()
	switch tpm2.TPMCC(cc) {
	case tpm2.TPMCCPCRRead, tpm2.TPMCCPCRExtend:
		if t.Real != nil {
			return t.Real.Send(cmd)
		}
	}
	out, rc := t.run(p.name, tpm2.TPMCC(cc), r)
	if r.bad || len(r.b) != 0 && rc == 0 {
		return nil, fmt.Errorf("command %#x: malformed", cc)
	}
	be := binary.BigEndian
	if rc != 0 {
		b := be.AppendUint16(nil, uint16(tpm2.TPMSTNoSessions))
		return be.AppendUint32(be.AppendUint32(b, 10), uint32(rc)), nil
	}
	b := []byte{0x80, 0x01, 0, 0, 0, 0, 0, 0, 0, 0}
	if sessions {
		b[1] = 2
		b = be.AppendUint32(b, uint32(len(out)))
		b = append(append(b, out...), 0, 0, 1, 0, 0) // no nonce, continueSession, no HMAC
	} else {
		b = append(b, out...)
	}
	be.PutUint32(b[2:], uint32(len(b)))
	return b, nil
}

func (t *TPM) run(port string, cc tpm2.TPMCC, r *reader) ([]byte, tpm2.TPMRC) {
	be := binary.BigEndian
	switch cc {
	case tpm2.TPMCCGetCapability:
		r.u32()
		prop := r.u32()
		r.u32()
		v := map[tpm2.TPMPT]uint32{tpm2.TPMPTNVIndexMax: 8192, tpm2.TPMPTNVBufferMax: 600}[tpm2.TPMPT(prop)]
		if tpm2.TPMPT(prop) == tpm2.TPMPTNVIndexMax && t.NVIndexMax != 0 {
			v = t.NVIndexMax
		}
		out := be.AppendUint32([]byte{0}, uint32(tpm2.TPMCapTPMProperties))
		return be.AppendUint32(be.AppendUint32(be.AppendUint32(out, 1), prop), v), 0
	case tpm2.TPMCCPCRRead:
		sel := r.take(4 + 2 + 1 + 3)
		pcr := 0
		for i := range 24 {
			if sel[7+i/8]>>(i%8)&1 != 0 {
				pcr = i
			}
		}
		v := t.SHA256[pcr][:]
		if tpm2.TPMAlgID(be.Uint16(sel[4:])) == tpm2.TPMAlgSHA384 {
			v = t.SHA384[pcr][:]
		}
		out := append(be.AppendUint32(nil, 1), sel...)
		out = be.AppendUint32(out, 1)
		return append(be.AppendUint16(out, uint16(len(v))), v...), 0
	case tpm2.TPMCCPCRExtend:
		pcr := r.u32()
		r.auth()
		for n := r.u32(); n > 0 && !r.bad; n-- {
			if tpm2.TPMAlgID(r.u16()) == tpm2.TPMAlgSHA384 {
				t.SHA384[pcr] = sha512.Sum384(append(t.SHA384[pcr][:], r.take(48)...))
			} else {
				t.SHA256[pcr] = sha256.Sum256(append(t.SHA256[pcr][:], r.take(32)...))
			}
		}
		return nil, 0
	case tpm2.TPMCCNVDefineSpace:
		r.u32()
		r.auth()
		auth := r.sized()
		pub, err := tpm2.Unmarshal[tpm2.TPMSNVPublic](r.sized())
		if err != nil {
			r.bad = true
			return nil, 0
		}
		if t.NV[uint32(pub.NVIndex)] != nil {
			return nil, tpm2.TPMRCNVDefined
		}
		// (after a few power cuts a TPM lets nobody use an index without it for a while)
		if !pub.Attributes.NoDA {
			return nil, tpm2.TPMRCAttributes
		}
		// a TPM drops zeros at the end of an authorization value
		t.NV[uint32(pub.NVIndex)] = &Index{pub: *pub, auth: bytes.TrimRight(auth, "\x00"), data: make([]byte, pub.DataSize)}
		return nil, 0
	case tpm2.TPMCCNVReadPublic:
		x := t.NV[r.u32()]
		if x == nil {
			return nil, tpm2.TPMRCHandle
		}
		pub := tpm2.Marshal(x.pub)
		out := append(be.AppendUint16(nil, uint16(len(pub))), pub...)
		h := sha512.Sum512(pub)
		out = be.AppendUint16(out, 66)
		return append(be.AppendUint16(out, uint16(tpm2.TPMAlgSHA512)), h[:]...), 0
	case tpm2.TPMCCNVUndefineSpace:
		r.u32()
		i := r.u32()
		r.auth()
		if t.NV[i] == nil {
			return nil, tpm2.TPMRCHandle
		}
		delete(t.NV, i)
		return nil, 0
	}
	// what is left acts on an index, with the index's own authorization
	if cc == vendorCC {
		t.Vendor = append(t.Vendor, port)
		if t.OldKernel && port == "rm" {
			return nil, rmLayer | tpm2.TPMRCCommandCode
		}
		if t.Retry > 0 {
			t.Retry--
			return nil, tpm2.TPMRCRetry
		}
	}
	by, i := r.u32(), r.u32()
	x := t.NV[i]
	if auth := r.auth(); x == nil || by != i || !bytes.Equal(auth, x.auth) {
		return nil, tpm2.TPMRCNVAuthorization
	}
	switch cc {
	case tpm2.TPMCCNVWrite:
		data := r.sized()
		copy(x.data[r.u16():], data)
		return nil, 0
	case tpm2.TPMCCNVRead:
		n, off := int(r.u16()), int(r.u16())
		if off+n > len(x.data) {
			return nil, tpm2.TPMRCNVRange
		}
		return append(be.AppendUint16(nil, uint16(n)), x.data[off:off+n]...), 0
	case vendorCC:
		b, err := t.answer(x.data)
		if err != nil || len(b) > len(x.data) {
			return nil, tpm2.TPMRCFailure
		}
		copy(x.data, b)
		return nil, 0
	}
	return nil, tpm2.TPMRCCommandCode
}

// answer is the hypervisor's to the request in the index.
func (t *TPM) answer(request []byte) ([]byte, error) {
	var req map[string]map[string][]byte
	if _, err := cbor.UnmarshalFirst(request, &req); err != nil {
		return nil, err
	}
	a, ok := req["Attestation"]
	if !ok || len(req) != 1 || len(a) != 3 {
		return nil, fmt.Errorf("request %v", req)
	}
	if t.Refuse != "" {
		return cbor.Marshal(map[string]string{"Error": t.Refuse})
	}
	doc, err := t.Document(a["nonce"])
	if err != nil {
		return nil, err
	}
	return cbor.Marshal(map[string]any{"Attestation": map[string]any{"document": doc}})
}

// Document is the signed document over nonce and the PCRs as they are.
func (t *TPM) Document(nonce []byte) ([]byte, error) {
	d := attest.NitroDocument{
		ModuleID: "i-0123456789abcdef0-tpm0000000000000000", Timestamp: uint64(t.Now.UnixMilli()), Digest: "SHA384",
		PCRs: map[uint32][]byte{}, Certificate: t.Signer.Leaf, CABundle: t.Signer.Bundle, Nonce: nonce,
	}
	for i := range t.SHA384 {
		d.PCRs[uint32(i)] = append([]byte(nil), t.SHA384[i][:]...)
		if t.Real != nil {
			r, err := tpm2.PCRRead{PCRSelectionIn: tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{
				{Hash: tpm2.TPMAlgSHA384, PCRSelect: tpm2.PCClientCompatible.PCRs(uint(i))}}}}.Execute(t.Real)
			if err != nil {
				return nil, err
			}
			d.PCRs[uint32(i)] = r.PCRValues.Digests[0].Buffer
		}
	}
	if t.Edit != nil {
		t.Edit(&d)
	}
	payload, err := cbor.Marshal(d)
	if err != nil {
		return nil, err
	}
	return t.Signer.Sign(payload, nil)
}

type reader struct {
	b   []byte
	bad bool
}

func (r *reader) take(n int) []byte {
	if n > len(r.b) {
		r.bad = true
		return make([]byte, n)
	}
	v := r.b[:n]
	r.b = r.b[n:]
	return v
}
func (r *reader) u16() uint16   { return binary.BigEndian.Uint16(r.take(2)) }
func (r *reader) u32() uint32   { return binary.BigEndian.Uint32(r.take(4)) }
func (r *reader) sized() []byte { return r.take(int(r.u16())) }

// auth reads an authorization area of one password and returns that.
func (r *reader) auth() []byte {
	a := &reader{b: r.take(int(r.u32()))}
	if a.u32() != uint32(tpm2.TPMRSPW) || a.u16() != 0 {
		r.bad = true
	}
	a.take(1)
	p := a.sized()
	if a.bad || len(a.b) != 0 {
		r.bad = true
	}
	return bytes.TrimRight(p, "\x00")
}
