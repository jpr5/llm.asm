// Package nvrim holds a GPU's report against what NVIDIA publishes: the
// reference measurements of its driver and its VBIOS (RIMs, signed XML), and
// whether NVIDIA has revoked the certificates (OCSP). Everything NVIDIA answered
// is in a Collateral, which is fetched only when asked and can be kept, so that
// a check needs no network.
//
// The RIM service, the file names and what is compared are read from NVIDIA's
// nvtrust and attestation-sdk and Google's go-nvattest-tools (all Apache-2.0,
// on GitHub). Signatures are checked with crypto/ecdsa, certificates with
// crypto/x509, OCSP answers with golang.org/x/crypto/ocsp; goxmldsig writes the
// XML in the form that was signed.
package nvrim

import (
	"bytes"
	"crypto"
	"crypto/sha256"
	"crypto/x509"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"golang.org/x/crypto/ocsp"

	"llm-asm/server/internal/attest/verify"
)

// Collateral is what NVIDIA answered for one GPU's report. Nothing in it is
// trusted: every part is signed by NVIDIA and checked.
type Collateral struct {
	Fetched time.Time         `json:"fetched"`
	RIMs    map[string][]byte `json:"rims"` // NVIDIA's name for the file: the XML
	OCSP    map[string][]byte `json:"ocsp"` // SHA-256 of a certificate (hex): the answer for it
}

// NVIDIA CoRIM signing Root CA, the root of the certificates that sign the
// reference files (valid to 2053), from NVIDIA's nvtrust. It counts only while
// it has this digest.
//
//go:embed rim-root.pem
var rimRootPEM []byte

const rimRootSHA256 = "12977b5115acb0381179279fffeb5a8c4d264971ebb32298023a465fa41df5d1"

func rimRoots() (*x509.CertPool, error) {
	b, _ := pem.Decode(rimRootPEM)
	if b == nil {
		return nil, errors.New("the built-in NVIDIA root does not parse")
	}
	if h := sha256.Sum256(b.Bytes); hex.EncodeToString(h[:]) != rimRootSHA256 {
		return nil, errors.New("the built-in NVIDIA root is not the pinned one")
	}
	c, err := x509.ParseCertificate(b.Bytes)
	if err != nil {
		return nil, err
	}
	p := x509.NewCertPool()
	p.AddCert(c)
	return p, nil
}

// The fields of a report that are read here (NVIDIA's numbers).
const (
	fieldDriver     = 3
	fieldVBIOS      = 6
	fieldNVDEC0     = 11
	fieldChipSKU    = 15
	fieldProject    = 17
	fieldProjectSKU = 18
	fieldChip       = 35 // "GB202"; Hopper's reports have none

	kindMinSVN       = 0x87   // the value type of a security version
	opaqueBase       = 0x1000 // reference entries from here on are about fields, not measurements
	nvdec0Entry      = 35     // not measured while NVDEC0 is off
	nvdec0Off   byte = 0x55
)

// reference is one of the two files a report needs.
type reference struct {
	what, id, version, product string
}

func text(g verify.GPUFacts, f uint16) string {
	b, _, _ := bytes.Cut(g.Fields[f].Value, []byte{0})
	return string(b)
}

// references names the files for a GPU as NVIDIA's service does.
func references(g verify.GPUFacts) ([]reference, error) {
	driver := text(g, fieldDriver)
	product, prefix := "GH100", "NV_GPU_DRIVER_GH100_"
	if !strings.HasPrefix(g.Chip, "GH") {
		if product = text(g, fieldChip); product == "" {
			return nil, fmt.Errorf("the report of this %s does not say which chip it is", g.Chip)
		}
		prefix = "NV_GPU_CC_DRIVER_" + product + "_"
	}
	project, sku, chip := text(g, fieldProject), text(g, fieldProjectSKU), text(g, fieldChipSKU)
	for _, x := range [][2]string{{"driver's version", driver}, {"VBIOS", g.VBIOS}, {"board", project}, {"board's variant", sku}, {"chip's variant", chip}} {
		if x[1] == "" {
			return nil, fmt.Errorf("the GPU's report does not name its %s, so NVIDIA's reference values for it can't be found", x[0])
		}
	}
	refs := []reference{
		{"driver " + driver, prefix + driver, driver, product},
		{"VBIOS " + g.VBIOS, strings.ToUpper("NV_GPU_VBIOS_" + project + "_" + sku + "_" + chip + "_" + strings.ReplaceAll(g.VBIOS, ".", "")), g.VBIOS, product},
	}
	for _, r := range refs {
		if strings.Trim(r.id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") != "" {
			return nil, fmt.Errorf("the report gives a name that no file of NVIDIA's has: %q", r.id)
		}
	}
	return refs, nil
}

type lines []verify.Check

func (l *lines) add(ok bool, format string, a ...any) bool {
	s := "ok"
	if !ok {
		s = "FAIL"
	}
	*l = append(*l, verify.Check{Status: s, What: fmt.Sprintf(format, a...)})
	return ok
}

func why(err error) string {
	if err == nil {
		return ""
	}
	return ": " + err.Error()
}

// CheckGPU implements verify.GPUReference: the lines for a report whose
// signature, chain and nonce have been checked.
func (c *Collateral) CheckGPU(g verify.GPUFacts) []verify.Check {
	var l lines
	roots, err := rimRoots()
	if err != nil {
		l.add(false, "NVIDIA's reference values: %v", err)
		return l
	}
	c.check(&l, g, roots)
	return l
}

func (c *Collateral) check(l *lines, g verify.GPUFacts, roots *x509.CertPool) {
	refs, err := references(g)
	if !l.add(err == nil, "NVIDIA's reference files for this GPU are known%s", why(err)) {
		return
	}
	chains := []chain{{"the GPU's", g.Chain[1:]}} // the GPU signs the first certificate itself: NVIDIA has no answer for it
	var want []entry
	good := true
	for _, ref := range refs {
		r, err := readRIM(c.RIMs[ref.id], roots, g.Now)
		if err == nil && (!strings.EqualFold(r.version, ref.version) || r.product != ref.product) {
			err = fmt.Errorf("it is for %s %s", r.product, r.version)
		}
		if !l.add(err == nil, "NVIDIA's reference values for %s, signed by NVIDIA (%s)%s", ref.what, ref.id, why(err)) {
			good = false
			continue
		}
		chains = append(chains, chain{"the " + strings.Fields(ref.what)[0] + " file's", r.chain})
		want = append(want, r.entries...)
	}
	if good {
		compare(l, g, want)
	}
	c.revocation(l, chains, g.Now)
}

// compare holds the report against the active entries of both files.
func compare(l *lines, g verify.GPUFacts, want []entry) {
	have := map[int]string{}
	for _, m := range g.Measurements {
		have[m.Index-1] = m.Value // NVIDIA's files count from 0
	}
	seen, wrong, n := map[int]bool{}, []string{}, 0
	for _, e := range want {
		if seen[e.index] {
			l.add(false, "NVIDIA's reference files: both have entry %d", e.index)
			return
		}
		seen[e.index] = true
		if e.index >= opaqueBase {
			f, ok := g.Fields[uint16(e.index-opaqueBase)]
			if !ok || f.Kind != kindMinSVN || len(f.Value) != 2 {
				l.add(false, "GPU report: %s, for which NVIDIA asks at least %d, is not in it", e.name, e.minSVN)
				continue
			}
			v := uint64(binary.LittleEndian.Uint16(f.Value))
			l.add(v >= e.minSVN, "GPU report: %s is %d, NVIDIA asks at least %d", e.name, v, e.minSVN)
			continue
		}
		if v := g.Fields[fieldNVDEC0].Value; e.index == nvdec0Entry && len(v) == 1 && v[0] == nvdec0Off {
			continue
		}
		n++
		if v, ok := have[e.index]; !ok || !slices.Contains(e.values, v) {
			wrong = append(wrong, fmt.Sprint(e.index+1))
		}
	}
	switch {
	case n == 0:
		l.add(false, "NVIDIA's reference files have no measurement to compare")
	case len(wrong) > 0:
		l.add(false, "GPU measurements are the ones NVIDIA publishes: not %s", strings.Join(wrong, ", "))
	default:
		l.add(true, "GPU measurements are the ones NVIDIA publishes (%d of the report's %d: NVIDIA gives no value for the others)", n, len(have))
	}
}

type chain struct {
	whose string
	certs []*x509.Certificate // from the one that signs up to the root
}

func key(c *x509.Certificate) string {
	h := sha256.Sum256(c.Raw)
	return hex.EncodeToString(h[:])
}

// revocation: NVIDIA's answer for every certificate but the roots.
func (c *Collateral) revocation(l *lines, chains []chain, now time.Time) {
	var oldest time.Time
	n, ok := 0, true
	for _, ch := range chains {
		for i, cert := range ch.certs[:len(ch.certs)-1] {
			n++
			at, err := c.answer(cert, ch.certs[i+1:], now)
			if err != nil {
				ok = l.add(false, "not revoked by NVIDIA: %s certificate %q: %v", ch.whose, cert.Subject.CommonName, err)
			} else if oldest.IsZero() || at.Before(oldest) {
				oldest = at
			}
		}
	}
	if ok {
		l.add(true, "not revoked by NVIDIA: the GPU's and the reference files' certificates (%d, as of %s)", n, oldest.UTC().Format("2006-01-02 15:04 UTC"))
	}
}

var reasons = map[int]string{ocsp.KeyCompromise: "key compromise", ocsp.CACompromise: "CA compromise", ocsp.AffiliationChanged: "affiliation changed",
	ocsp.Superseded: "superseded", ocsp.CessationOfOperation: "no longer used", ocsp.CertificateHold: "on hold"}

// answer checks NVIDIA's answer for a certificate. above are the certificates
// from its issuer up to the root.
func (c *Collateral) answer(cert *x509.Certificate, above []*x509.Certificate, now time.Time) (time.Time, error) {
	raw := c.OCSP[key(cert)]
	if len(raw) == 0 {
		return time.Time{}, errors.New("no answer for it")
	}
	r, err := ocsp.ParseResponseForCert(raw, cert, above[0])
	if err != nil {
		return time.Time{}, err
	}
	if by := r.Certificate; by != nil && !by.Equal(above[0]) { // a key of its own for these answers
		if !slices.Contains(by.ExtKeyUsage, x509.ExtKeyUsageOCSPSigning) { // Verify takes a certificate that names no use
			return time.Time{}, fmt.Errorf("the answer's signer %q is not for such answers", by.Subject.CommonName)
		}
		roots, mid := x509.NewCertPool(), x509.NewCertPool()
		roots.AddCert(above[len(above)-1])
		for _, m := range above {
			mid.AddCert(m)
		}
		if _, err := by.Verify(x509.VerifyOptions{Roots: roots, Intermediates: mid, CurrentTime: now,
			KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageOCSPSigning}}); err != nil {
			return time.Time{}, fmt.Errorf("the answer's signer: %v", err)
		}
	}
	const slack = 5 * time.Minute // between two clocks
	switch {
	case r.ThisUpdate.After(now.Add(slack)):
		return time.Time{}, fmt.Errorf("the answer is from %s, after the time of this check", r.ThisUpdate.UTC().Format(time.RFC3339))
	case r.NextUpdate.IsZero():
		return time.Time{}, errors.New("the answer does not say how long it holds")
	case now.After(r.NextUpdate.Add(slack)):
		return time.Time{}, fmt.Errorf("the answer held until %s (fetch a new one, or give the day you mean with --at)", r.NextUpdate.UTC().Format(time.RFC3339))
	}
	switch r.Status {
	case ocsp.Good:
		return r.ThisUpdate, nil
	case ocsp.Revoked:
		s := reasons[r.RevocationReason]
		if s == "" {
			s = "no reason given"
		}
		return time.Time{}, fmt.Errorf("REVOKED on %s (%s)", r.RevokedAt.UTC().Format(time.DateOnly), s)
	}
	return time.Time{}, errors.New("NVIDIA does not know it")
}

// request is the question about a certificate; NVIDIA's service wants SHA-384.
func request(cert, issuer *x509.Certificate) ([]byte, error) {
	return ocsp.CreateRequest(cert, issuer, &ocsp.RequestOptions{Hash: crypto.SHA384})
}
