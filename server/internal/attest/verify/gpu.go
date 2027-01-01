package verify

// A report signed by an NVIDIA GPU. Standard library only: crypto/x509 for the
// certificates, crypto/ecdsa and crypto/sha512 for the signature.
//
// What a passing report shows is small, and the lines say so: a key NVIDIA
// certified for a GPU signed these measurements for this nonce. It does not
// show that the measurements are good ones (they are not compared with the
// values NVIDIA publishes), which machine the GPU is in, or that it computed
// anything.
//
// The layout is SPDM 1.1 (DMTF DSP0274, GET_MEASUREMENTS and MEASUREMENTS) with
// NVIDIA's fields in the opaque data, read from NVIDIA's attestation SDK
// (github.com/NVIDIA/attestation-sdk).

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha256"
	"crypto/sha512"
	"crypto/x509"
	_ "embed"
	"encoding/asn1"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math/big"
	"regexp"
	"slices"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/nvdriver"
)

// NVIDIA Device Identity CA, the root of every NVIDIA device's certificates
// (valid to 9999), from NVIDIA's attestation SDK. SHA-256 of the certificate:
// 102bf659d5419614c9d8e6aecebc80454eb26b1df6a769ac720b9a690b167b48.
//
//go:embed nvidia-device-root.pem
var nvidiaDeviceRoot []byte

const (
	spdmVersion         = 0x11
	spdmGetMeasurements = 0xe0
	spdmMeasurements    = 0x60
	spdmRequestSize     = 37 // header 4, nonce 32, certificate slot 1
	spdmSignatureSize   = 96 // ECDSA P-384, r then s
)

// The opaque data's fields that are read (NVIDIA's numbers).
const (
	gpuDriverVersion = 3
	gpuVBIOSVersion  = 6
	gpuFWID          = 20
)

// GPUMeasurement is one measurement in a GPU report. What each index stands for
// is in the reference files NVIDIA publishes, not in the report.
type GPUMeasurement struct {
	Index int    `json:"index"`
	Value string `json:"value"` // hex
}

const gpuNotShown = "not shown by the GPU report: that confidential mode is on, which machine the GPU is in, or that it computed any answer"

type gpuReport struct {
	nonce        []byte
	signed, sig  []byte
	measurements []GPUMeasurement
	opaque       map[uint16][]byte
	kinds        map[uint16]uint16 // the value types, where the report gives them
}

var errShort = errors.New("cut short")

func parseGPUReport(b []byte) (*gpuReport, error) {
	if len(b) < spdmRequestSize+8 {
		return nil, errShort
	}
	req, rsp := b[:spdmRequestSize], b[spdmRequestSize:]
	if req[0] != spdmVersion || req[1] != spdmGetMeasurements {
		return nil, fmt.Errorf("starts with %x, not an SPDM 1.1 GET_MEASUREMENTS request", req[:2])
	}
	if rsp[0] != spdmVersion || rsp[1] != spdmMeasurements {
		return nil, fmt.Errorf("the response starts with %x, not SPDM 1.1 MEASUREMENTS", rsp[:2])
	}
	g := &gpuReport{nonce: req[4:36], opaque: map[uint16][]byte{}, kinds: map[uint16]uint16{}}
	blocks := int(rsp[4])
	recLen := int(rsp[5]) | int(rsp[6])<<8 | int(rsp[7])<<16
	rest := rsp[8:]
	if len(rest) < recLen+32+2 {
		return nil, errShort
	}
	rec, rest := rest[:recLen], rest[recLen+32:] // 32: the GPU's own nonce
	opLen := int(binary.LittleEndian.Uint16(rest))
	rest = rest[2:]
	if len(rest) != opLen+spdmSignatureSize {
		return nil, fmt.Errorf("%d bytes after the measurements, want %d", len(rest), opLen+spdmSignatureSize)
	}
	opaque := rest[:opLen]
	g.sig = rest[opLen:]
	g.signed = b[:len(b)-spdmSignatureSize]

	// index 1, specification 1 (DMTF), size 2; then type 1, size 2, value
	seen := map[byte]bool{}
	for len(rec) > 0 {
		if len(rec) < 7 {
			return nil, errShort
		}
		n, v := int(binary.LittleEndian.Uint16(rec[2:])), int(binary.LittleEndian.Uint16(rec[5:]))
		if rec[1] != 1 || n != v+3 || len(rec) < 4+n {
			return nil, fmt.Errorf("measurement %d is malformed", rec[0])
		}
		if seen[rec[0]] {
			return nil, fmt.Errorf("measurement %d is there twice", rec[0])
		}
		seen[rec[0]] = true
		g.measurements = append(g.measurements, GPUMeasurement{int(rec[0]), hex.EncodeToString(rec[7 : 7+v])})
		rec = rec[4+n:]
	}
	if len(g.measurements) != blocks || blocks == 0 {
		return nil, fmt.Errorf("%d measurements, the header says %d", len(g.measurements), blocks)
	}

	// Fields: type 2, size 2, data. GB20x firmware puts a header before them
	// ("NVDAOD", profile 2, major 1, minor 1, 2 reserved) and a value type of 2
	// bytes between a field's type and its size.
	head := 4
	if bytes.HasPrefix(opaque, []byte("NVDAOD")) {
		if len(opaque) < 12 {
			return nil, errShort
		}
		if p, major := binary.LittleEndian.Uint16(opaque[6:]), opaque[8]; p != 0 || major > 2 {
			return nil, fmt.Errorf("opaque data of profile %d, version %d, which this check does not know", p, major)
		}
		head, opaque = 6, opaque[12:]
	}
	for len(opaque) > 0 {
		if len(opaque) < head {
			return nil, errShort
		}
		t, n := binary.LittleEndian.Uint16(opaque), int(binary.LittleEndian.Uint16(opaque[head-2:]))
		if len(opaque) < head+n {
			return nil, errShort
		}
		if _, twice := g.opaque[t]; twice {
			return nil, fmt.Errorf("opaque field %d is there twice", t)
		}
		g.opaque[t] = opaque[head : head+n]
		if head == 6 {
			g.kinds[t] = binary.LittleEndian.Uint16(opaque[2:])
		}
		opaque = opaque[head+n:]
	}
	return g, nil
}

// text of a NUL-terminated opaque field, printable ASCII only.
func (g *gpuReport) text(t uint16) string {
	b, _, _ := bytes.Cut(g.opaque[t], []byte{0})
	if len(b) == 0 {
		return "not given"
	}
	for _, c := range b {
		if c < 0x20 || c > 0x7e {
			return hex.EncodeToString(b)
		}
	}
	return string(b)
}

// vbios is the version as NVIDIA's tools print it (98.02.AF.00.02): the first
// four bytes from the last to the first, then the fifth.
func (g *gpuReport) vbios() string {
	b := g.opaque[gpuVBIOSVersion]
	if len(b) != 8 {
		return "not given"
	}
	return fmt.Sprintf("%02X.%02X.%02X.%02X.%02X", b[3], b[2], b[1], b[0], b[4])
}

// The chip, from the certificate NVIDIA issued for it: "GH100 A01 GSP BROM",
// "GB20X A01 GSP BROM".
// NVIDIA's NVLink switches (LS_10) have the same root and send the same kind of
// report, so the name decides that this is a GPU.
var gpuChip = regexp.MustCompile(`^(G[A-Z][0-9]{2}[0-9X]) `)

// The leaf's DICE extension (TCG) names the firmware its key was made for, as
// SHA-384 digests: {the hash's OID, OCTET STRING of 48 bytes}. Hopper's and
// Blackwell's extensions differ around them, so the pair is looked for.
var (
	diceOID      = asn1.ObjectIdentifier{2, 23, 133, 5, 4, 1}
	sha384Digest = []byte{0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02, 0x04, 0x30}
)

func certNamesFirmware(c *x509.Certificate, digest []byte) bool {
	if len(digest) != sha512.Size384 {
		return false
	}
	want := append(bytes.Clone(sha384Digest), digest...)
	for _, e := range c.Extensions {
		if len(e.Id) >= len(diceOID) && e.Id[:len(diceOID)].Equal(diceOID) && bytes.Contains(e.Value, want) {
			return true
		}
	}
	return false
}

// nvidiaRoots is the root that is built in (a variable for tests).
var nvidiaRoots = func() *x509.CertPool {
	p := x509.NewCertPool()
	if !p.AppendCertsFromPEM(nvidiaDeviceRoot) {
		return nil
	}
	return p
}

// gpuSigner checks the chain and returns the certificate that signs reports and
// the chip's name. path is from that certificate up to the root.
func gpuSigner(chain string, roots *x509.CertPool, now time.Time) (path []*x509.Certificate, chip string, err error) {
	certs := pemBlocks(chain)
	if len(certs) < 2 {
		return nil, "", errors.New("no certificate chain")
	}
	if roots == nil {
		if roots = nvidiaRoots(); roots == nil {
			return nil, "", errors.New("the built-in NVIDIA root does not parse")
		}
	}
	mid := x509.NewCertPool()
	for _, c := range certs[1:] {
		mid.AddCert(c)
	}
	leaf := certs[0]
	paths, err := leaf.Verify(x509.VerifyOptions{Roots: roots, Intermediates: mid, CurrentTime: now,
		KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageAny}})
	if err != nil {
		return nil, "", err
	}
	if leaf.IsCA || leaf.KeyUsage&x509.KeyUsageDigitalSignature == 0 {
		return nil, "", errors.New("the first certificate is not one for signing reports")
	}
	// paths[0][1] is the chip's own certificate, issued by NVIDIA
	m := gpuChip.FindStringSubmatch(paths[0][1].Subject.CommonName)
	if m == nil {
		return nil, "", fmt.Errorf("%q is an NVIDIA device but not a GPU", paths[0][1].Subject.CommonName)
	}
	return paths[0], m[1], nil
}

func checkGPUSignature(leaf *x509.Certificate, g *gpuReport) error {
	key, ok := leaf.PublicKey.(*ecdsa.PublicKey)
	if !ok || key.Curve != elliptic.P384() {
		return errors.New("the key is not ECDSA P-384")
	}
	h := sha512.Sum384(g.signed)
	if !ecdsa.Verify(key, h[:], new(big.Int).SetBytes(g.sig[:48]), new(big.Int).SetBytes(g.sig[48:])) {
		return errors.New("the signature does not verify")
	}
	return nil
}

// GPUField is one of NVIDIA's own fields in a report.
type GPUField struct {
	Kind  uint16 // the value's type; 0 where the report gives none
	Value []byte
}

// GPUFacts is what a report says, for a comparison with NVIDIA's published
// values (GPUReference).
type GPUFacts struct {
	Chip         string              // from the certificate: "GH100", "GB20X"
	VBIOS        string              // 98.02.C4.00.02
	Chain        []*x509.Certificate // from the one that signs reports up to NVIDIA's root
	Measurements []GPUMeasurement
	Fields       map[uint16]GPUField
	Now          time.Time
}

// GPUReference compares a report, whose signature, chain and nonce are checked,
// with what NVIDIA publishes, and gives its lines of the verdict. It is a
// package of its own (nvrim), so that what it needs is in tie alone.
type GPUReference interface {
	CheckGPU(GPUFacts) []Check
}

func gpuFacts(g *gpuReport, path []*x509.Certificate, chip string, now time.Time) GPUFacts {
	if now.IsZero() {
		now = time.Now()
	}
	f := GPUFacts{Chip: chip, VBIOS: g.vbios(), Chain: path, Measurements: g.measurements, Fields: map[uint16]GPUField{}, Now: now}
	for t, v := range g.opaque {
		f.Fields[t] = GPUField{g.kinds[t], v}
	}
	return f
}

// ReadGPU reads a report without checking its signature or nonce: enough to
// know what to ask NVIDIA for.
func ReadGPU(rep *attest.GPUReport, now time.Time) (GPUFacts, error) {
	g, err := parseGPUReport(rep.Report)
	if err != nil {
		return GPUFacts{}, err
	}
	path, chip, err := gpuSigner(rep.Chain, nil, now)
	if err != nil {
		return GPUFacts{}, err
	}
	return gpuFacts(g, path, chip, now), nil
}

// checkGPU adds the lines for a GPU report that must carry nonce.
func checkGPU(r *Result, rep *attest.GPUReport, nonce []byte, nonceIs string, exp Expect) *gpuReport {
	g, err := parseGPUReport(rep.Report)
	if !r.add(err == nil, "GPU report parses%s", errSuffix(err)) {
		return nil
	}
	path, chip, err := gpuSigner(rep.Chain, exp.nvidiaRoots, exp.Now)
	if !r.add(err == nil, "GPU report: the key that signs it is certified by NVIDIA for a GPU%s", errSuffix(err)) {
		return g
	}
	leaf := path[0]
	err = checkGPUSignature(leaf, g)
	good := r.add(err == nil, "GPU report signed by that key%s", errSuffix(err))
	good = r.add(bytes.Equal(g.nonce, nonce), "GPU report made for %s", nonceIs) && good
	good = r.add(certNamesFirmware(leaf, g.opaque[gpuFWID]), "GPU report comes from the firmware the key was made for") && good
	r.note("info", "GPU: NVIDIA %s, driver %s, VBIOS %s (as the report says)", chip, g.text(gpuDriverVersion), g.vbios())
	if old := nvdriver.Old(g.text(gpuDriverVersion)); old != "" {
		r.note("warn", "%s", old)
	}
	if exp.GPUReference != nil {
		if good { // else what follows would be about somebody's bytes
			r.Checks = append(r.Checks, exp.GPUReference.CheckGPU(gpuFacts(g, path, chip, exp.Now))...)
		}
		r.note("warn", gpuNotShown)
		return g
	}
	h := sha512.New384()
	for _, m := range g.measurements {
		fmt.Fprintf(h, "%d %s\n", m.Index, m.Value)
	}
	r.note("warn", "GPU measurements NOT compared with the values NVIDIA publishes: tampered or outdated GPU firmware would pass here (%d values, digest %s; --fetch-certs)",
		len(g.measurements), short(hex.EncodeToString(h.Sum(nil))))
	r.note("warn", "GPU certificates not checked for revocation (--fetch-certs)")
	r.note("warn", gpuNotShown)
	return g
}

// verifyGPU checks the GPU report in a server's evidence, if there is one: its
// nonce is GPUNonce of the client's nonce and the measurements.
func verifyGPU(r *Result, ev *attest.Evidence, exp Expect) {
	if ev.GPU == nil {
		return
	}
	if exp.AnyNonce {
		exp.Nonce, _ = hex.DecodeString(ev.Nonce)
	}
	signed, _ := exp.signed()
	value, err := attest.Replay(make([]byte, 32), ev.Events)
	if !r.add(err == nil, "events replay, for the GPU report's nonce") {
		return
	}
	what := "this nonce and these measurements"
	if len(exp.Receipt) > 0 {
		what = "this nonce and receipt, and these measurements"
	}
	checkGPU(r, ev.GPU, attest.GPUNonceOver(signed, value), what, exp)
	if p := ev.Platform; p != nil && (p.HasTDQuote() || p.Type == "sev-snp" || p.Type == attest.PlatformAzureSNP) {
		maker := "AMD"
		if p.HasTDQuote() {
			maker = "Intel"
		}
		r.note("info", "two makers' words for one server and one request: %s's for the VM, NVIDIA's for the GPU, whose report %s signed for", maker, maker)
	}
	if ev.Kind == attest.KindBareMetal || len(ev.GPU.Session) > 0 {
		r.gpuJudged = true
		r.add(checkGPUSession(ev, exp), "the GPU that signed the report has the other end of this start's session: "+
			"it signed the key exchange that is measured in the VM's PCR %d", ev.PCR)
		if path, _, err := gpuSigner(ev.GPU.Chain, exp.nvidiaRoots, exp.Now); err == nil {
			r.note("info", "this GPU's own certificate, the same at every start: SHA-256 %x", sha256.Sum256(path[1].Raw))
		}
	}
}

// The end of what a GPU signs when a session is opened (SPDM 1.1): KEY_EXCHANGE, and
// KEY_EXCHANGE_RSP as far as its signature. Each has 40 bytes (32 of them random), a P-384 point
// and the opaque data that NVIDIA's driver and this GPU send.
const (
	spdmKeyExchange    = 0xe4
	spdmKeyExchangeRsp = 0x64
	spdmAsked          = 40 + 96 + 26
	spdmAnswered       = 40 + 96 + 18
)

// checkGPUSession: the messages are measured, they open a session, and the key that
// signed the report signed them.
func checkGPUSession(ev *attest.Evidence, exp Expect) bool {
	s := ev.GPU.Session
	end := len(s) - spdmSignatureSize
	h := sha256.Sum256(s)
	if !slices.ContainsFunc(ev.Events, func(e attest.Event) bool {
		return e.Name == attest.GPUSessionEvent && e.SHA256 == hex.EncodeToString(h[:])
	}) {
		return false
	}
	if end < 4+spdmAsked+spdmAnswered || !bytes.Equal(s[:4], []byte{0x10, 0x84, 0, 0}) { // GET_VERSION
		return false
	}
	asked, answered := s[end-spdmAnswered-spdmAsked:], s[end-spdmAnswered:]
	if asked[0] != spdmVersion || asked[1] != spdmKeyExchange || answered[0] != spdmVersion || answered[1] != spdmKeyExchangeRsp {
		return false
	}
	path, _, err := gpuSigner(ev.GPU.Chain, exp.nvidiaRoots, exp.Now)
	return err == nil && checkGPUSignature(path[0], &gpuReport{signed: s[:end], sig: s[end:]}) == nil
}

// VerifyGPU checks a GPU report on its own, against the nonce the GPU was
// asked with (exp.Nonce), and returns its measurements.
func VerifyGPU(rep *attest.GPUReport, exp Expect) (*Result, []GPUMeasurement) {
	r := &Result{}
	g := checkGPU(r, rep, exp.Nonce, "this nonce", exp)
	if g == nil {
		return r, nil
	}
	return r, g.measurements
}

// checkSigned: the platform signed for this nonce (or receipt), and, if a GPU's report is in the evidence, for this
// report. form says where, with a %s for what. The no-OS image isn't meant: there the GPU's session is measured, and
// the report's key has to be the session's (checkGPUSession).
func checkSigned(r *Result, got []byte, ev *attest.Evidence, exp Expect, form string) {
	want, what := exp.signed()
	if ev.GPU == nil || ev.Kind == attest.KindBareMetal {
		if !bytes.Equal(got, want) && ev.Kind != attest.KindBareMetal {
			what += " (it is for another request, or a GPU's report was taken out)"
		}
		r.add(bytes.Equal(got, want), form, what)
		return
	}
	if bytes.Equal(got, want) { // the nonce alone: Verify says what that means for the GPU
		r.add(true, form, what)
		return
	}
	r.gpuJudged = true
	r.add(bytes.Equal(got, attest.WithGPU(exp.Nonce, ev.GPU)), form, what+" and the GPU's report")
}
