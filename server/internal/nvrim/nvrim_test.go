package nvrim

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha512"
	"crypto/x509"
	"crypto/x509/pkix"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/beevik/etree"
	dsig "github.com/russellhaering/goxmldsig"
	"github.com/russellhaering/goxmldsig/etreeutils"
	"golang.org/x/crypto/ocsp"

	"llm-asm/server/internal/attest/verify"
)

var day = time.Date(2026, 12, 23, 12, 0, 0, 0, time.UTC)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

type signer struct {
	key  *ecdsa.PrivateKey
	cert *x509.Certificate
}

var serial int64

func newSigner(name string, by *signer, ca bool, eku ...x509.ExtKeyUsage) *signer {
	serial++
	s := &signer{key: must(ecdsa.GenerateKey(elliptic.P384(), rand.Reader))}
	t := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: name}, NotBefore: day.AddDate(-1, 0, 0), NotAfter: day.AddDate(1, 0, 0),
		IsCA: ca, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: eku}
	if ca {
		t.KeyUsage = x509.KeyUsageCertSign
	}
	parent := &signer{s.key, t}
	if by != nil {
		parent = by
	}
	s.cert = must(x509.ParseCertificate(must(x509.CreateCertificate(rand.Reader, t, parent.cert, &s.key.PublicKey, parent.key))))
	return s
}

// world is an NVIDIA of the test's own, and a GPU with its files.
type world struct {
	root, l3, l4       *signer
	gpuRoot, ica, chip *signer
	roots              *x509.CertPool
	g                  verify.GPUFacts
	c                  *Collateral
}

const (
	driverID = "NV_GPU_CC_DRIVER_GB202_595.1.2"
	vbiosID  = "NV_GPU_VBIOS_G153_0210_895_9802C40002"
)

func hash(b byte) string { return strings.Repeat(fmt.Sprintf("%02x", b), 48) }

func resource(index int, active string, values ...string) string {
	s := fmt.Sprintf(`<ns0:Resource type="Measurement" index="%d" active="%s" alternatives="%d"`, index, active, len(values))
	for i, v := range values {
		s += fmt.Sprintf(` ns2:Hash%d="%s"`, i, v)
	}
	return s + fmt.Sprintf(` name="Measurement_%d" size="48"/>`, index)
}

func minSVN(index, v int) string {
	return fmt.Sprintf(`<ns0:Resource type="Measurement" index="%d" active="True" alternatives="1" ns3:minSvn="%d" name="SVN" size="1"/>`, index, v)
}

// document is a reference file before it is signed, in NVIDIA's shape.
func document(product, version string, resources ...string) string {
	return `<SoftwareIdentity xmlns="` + nsSWID + `" xmlns:ns0="` + nsSWID + `" xmlns:ns2="` + nsSHA384 + `" xmlns:ns3="` + nsOpaque + `" name="` + product + `">
    <ns0:Entity name="a maker"/>
    <ns0:Meta colloquialVersion="` + version + `" product="` + product + `"/>
    <ns0:Payload>
        ` + strings.Join(resources, "\n        ") + `
    </ns0:Payload>
</SoftwareIdentity>`
}

// sign signs a document as NVIDIA does. change edits the signature element
// before SignedInfo is signed.
func sign(xml string, s *signer, above []*signer, change func(sig *etree.Element)) []byte {
	doc := etree.NewDocument()
	must(0, doc.ReadFromString(xml))
	root := doc.Root()
	h := sha512.Sum384(must(dsig.MakeC14N11Canonicalizer().Canonicalize(root)))
	certs := ""
	for _, c := range append([]*signer{s}, above...) {
		certs += "<ds:X509Certificate>" + base64.StdEncoding.EncodeToString(c.cert.Raw) + "</ds:X509Certificate>"
	}
	sd := etree.NewDocument()
	must(0, sd.ReadFromString(`<ds:Signature xmlns:ds="`+nsDsig+`"><ds:SignedInfo><ds:CanonicalizationMethod Algorithm="`+algC14N+`"/><ds:SignatureMethod Algorithm="`+algECDSA+
		`"/><ds:Reference URI=""><ds:Transforms><ds:Transform Algorithm="`+algEnveloped+`"/><ds:Transform Algorithm="`+algC14N+`"/></ds:Transforms><ds:DigestMethod Algorithm="`+algSHA384+
		`"/><ds:DigestValue>`+base64.StdEncoding.EncodeToString(h[:])+`</ds:DigestValue></ds:Reference></ds:SignedInfo><ds:SignatureValue></ds:SignatureValue><ds:KeyInfo><ds:X509Data>`+
		certs+`</ds:X509Data></ds:KeyInfo></ds:Signature>`))
	sig := sd.Root()
	root.AddChild(sig)
	if change != nil {
		change(sig)
	}
	info := sig.FindElement("SignedInfo")
	alone := must(etreeutils.NSDetatch(must(etreeutils.NSBuildParentContext(info)), info))
	h = sha512.Sum384(must(dsig.MakeC14N11Canonicalizer().Canonicalize(alone)))
	r, v, err := ecdsa.Sign(rand.Reader, s.key, h[:])
	must(0, err)
	rs := make([]byte, 96)
	r.FillBytes(rs[:48])
	v.FillBytes(rs[48:])
	sig.FindElement("SignatureValue").SetText(base64.StdEncoding.EncodeToString(rs))
	return must(doc.WriteToBytes())
}

func (w *world) file(xml string) []byte { return sign(xml, w.l4, []*signer{w.l3, w.root}, nil) }

// says makes NVIDIA's answer for a certificate.
func says(cert, issuer, by *signer, change func(*ocsp.Response)) []byte {
	t := ocsp.Response{Status: ocsp.Good, SerialNumber: cert.cert.SerialNumber, ThisUpdate: day.Add(-time.Hour), NextUpdate: day.Add(23 * time.Hour)}
	if by != issuer {
		t.Certificate = by.cert
	}
	if change != nil {
		change(&t)
	}
	return must(ocsp.CreateResponse(issuer.cert, by.cert, t, by.key))
}

func newWorld() *world {
	w := &world{roots: x509.NewCertPool()}
	w.root = newSigner("reference root", nil, true)
	w.l3 = newSigner("reference L3", w.root, true)
	w.l4 = newSigner("reference signer", w.l3, false)
	w.roots.AddCert(w.root.cert)
	w.gpuRoot = newSigner("device root", nil, true)
	w.ica = newSigner("device ICA", w.gpuRoot, true)
	w.chip = newSigner("GB20X", w.ica, true)
	report := newSigner("report", w.chip, false)
	w.g = verify.GPUFacts{Chip: "GB20X", VBIOS: "98.02.C4.00.02", Now: day,
		Chain: []*x509.Certificate{report.cert, w.chip.cert, w.ica.cert, w.gpuRoot.cert},
		Fields: map[uint16]verify.GPUField{fieldDriver: {Value: []byte("595.1.2\x00")}, fieldChipSKU: {Value: []byte("895\x00\x00")}, fieldProject: {Value: []byte("G153\x00")},
			fieldProjectSKU: {Value: []byte("0210\x00")}, fieldChip: {Value: []byte("GB202\x00")}, fieldNVDEC0: {Value: []byte{0xaa}}, 37: {Kind: kindMinSVN, Value: []byte{3, 0}}}}
	for i := 1; i <= 40; i++ {
		w.g.Measurements = append(w.g.Measurements, verify.GPUMeasurement{Index: i, Value: hash(byte(i))})
	}
	w.c = &Collateral{RIMs: map[string][]byte{
		driverID: w.file(document("GB202", "595.1.2", resource(0, "False", hash(0)), resource(1, "True", hash(99), hash(2)), resource(35, "True", hash(36)))),
		vbiosID:  w.file(document("GB202", "98.02.c4.00.02", resource(2, "True", hash(3)), resource(9, "False", hash(0)), minSVN(opaqueBase+37, 3)))},
		OCSP: map[string][]byte{}}
	for _, p := range [][2]*signer{{w.l4, w.l3}, {w.l3, w.root}, {w.chip, w.ica}, {w.ica, w.gpuRoot}} {
		w.c.OCSP[key(p[0].cert)] = says(p[0], p[1], p[1], nil)
	}
	return w
}

func (w *world) check() []verify.Check {
	var l lines
	w.c.check(&l, w.g, w.roots)
	return l
}

func fails(l []verify.Check) (f []string) {
	for _, c := range l {
		if c.Status == "FAIL" {
			f = append(f, c.What)
		}
	}
	return f
}

func TestGood(t *testing.T) {
	l := newWorld().check()
	if f := fails(l); len(f) != 0 {
		t.Fatalf("fails: %q", f)
	}
	all := fmt.Sprint(l)
	for _, s := range []string{driverID, vbiosID, "SVN is 3, NVIDIA asks at least 3", "(3 of the report's 40", "certificates (6, as of 2026-12-23 11:00 UTC)"} {
		if !strings.Contains(all, s) {
			t.Errorf("no %q in %s", s, all)
		}
	}
}

func TestRefused(t *testing.T) {
	driver := func(res ...string) string { return document("GB202", "595.1.2", res...) }
	one := resource(1, "True", hash(2))
	stranger := newSigner("stranger's root", nil, true)
	for _, c := range []struct {
		name   string
		change func(*world)
		want   []string // one failing line each
	}{
		{"no file", func(w *world) { delete(w.c.RIMs, vbiosID) }, []string{"VBIOS 98.02.C4.00.02, signed by NVIDIA (" + vbiosID + "): not there"}},
		{"not XML", func(w *world) { w.c.RIMs[driverID] = []byte("<a><b></a>") }, []string{"for driver 595.1.2"}},
		{"another driver's", func(w *world) { w.c.RIMs[driverID] = w.file(document("GB202", "595.1.3", one)) }, []string{"it is for GB202 595.1.3"}},
		{"another chip's", func(w *world) { w.c.RIMs[driverID] = w.file(document("GB100", "595.1.2", one)) }, []string{"it is for GB100 595.1.2"}},
		{"a value changed after signing", func(w *world) {
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte(hash(99)), []byte(hash(98)), 1)
		}, []string{"the file was changed"}},
		{"an entry switched off after signing", func(w *world) {
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte(`"True"`), []byte(`"False"`), 1)
		}, []string{"the file was changed"}},
		{"the digest changed to fit", func(w *world) {
			other := w.file(driver(resource(1, "True", hash(98))))
			d := func(b []byte) []byte {
				return b[bytes.Index(b, []byte("<ds:DigestValue>")):bytes.Index(b, []byte("</ds:DigestValue>"))]
			}
			b := bytes.Replace(w.c.RIMs[driverID], d(w.c.RIMs[driverID]), d(other), 1)
			w.c.RIMs[driverID] = b
		}, []string{"the signature does not verify"}},
		{"a stranger's signature", func(w *world) { w.c.RIMs[driverID] = sign(driver(one), stranger, nil, nil) }, []string{"unknown authority"}},
		{"a stranger's, with NVIDIA's certificates", func(w *world) {
			w.c.RIMs[driverID] = sign(driver(one), &signer{stranger.key, w.l4.cert}, []*signer{w.l3, w.root}, nil)
		}, []string{"the signature does not verify"}},
		{"an expired signer", func(w *world) { w.g.Now = day.AddDate(2, 0, 0) }, []string{"driver 595.1.2", "VBIOS", `"GB20X"`, `"device ICA"`}},
		{"no signature", func(w *world) { w.c.RIMs[driverID] = []byte(driver(one)) }, []string{"no Signature"}},
		{"two signatures", func(w *world) {
			b := w.c.RIMs[driverID]
			s := b[bytes.Index(b, []byte("<ds:Signature ")):bytes.Index(b, []byte("</SoftwareIdentity>"))]
			w.c.RIMs[driverID] = bytes.Replace(b, s, append(bytes.Clone(s), s...), 1)
		}, []string{"two Signature"}},
		{"the signed document inside another", func(w *world) {
			b := w.c.RIMs[driverID]
			i := bytes.Index(b, []byte("<ds:Signature "))
			sig := b[i:bytes.Index(b, []byte("</SoftwareIdentity>"))]
			evil := driver(resource(1, "True", hash(98)))
			w.c.RIMs[driverID] = []byte(strings.Replace(evil, "</SoftwareIdentity>", string(b)+string(sig)+"</SoftwareIdentity>", 1))
		}, []string{"for driver 595.1.2"}},
		{"the signed document kept inside its signature", func(w *world) {
			b := w.c.RIMs[driverID]
			i := bytes.Index(b, []byte("<ds:Signature "))
			sig := string(b[i:bytes.Index(b, []byte("</SoftwareIdentity>"))])
			sig = strings.Replace(sig, "</ds:Signature>", "<ds:Object>"+string(b)+"</ds:Object></ds:Signature>", 1)
			w.c.RIMs[driverID] = []byte(strings.Replace(driver(resource(1, "True", hash(98))), "</SoftwareIdentity>", sig+"</SoftwareIdentity>", 1))
		}, []string{"the file was changed"}},
		{"a second payload beside the signed one", func(w *world) {
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("<ns0:Payload>"),
				[]byte("<ns0:Payload>"+resource(1, "True", hash(98))+"</ns0:Payload><ns0:Payload>"), 1)
		}, []string{"the file was changed"}},
		{"two payloads, signed", func(w *world) {
			w.c.RIMs[driverID] = w.file(strings.Replace(driver(one), "<ns0:Payload>", "<ns0:Payload>"+one+"</ns0:Payload><ns0:Payload>", 1))
		}, []string{"two Payload"}},
		{"a second reference, signed", func(w *world) {
			w.c.RIMs[driverID] = sign(driver(one), w.l4, []*signer{w.l3, w.root}, func(s *etree.Element) {
				i := s.FindElement("SignedInfo")
				i.AddChild(i.FindElement("Reference").Copy())
			})
		}, []string{"two Reference"}},
		{"a second SignedInfo", func(w *world) {
			b := w.c.RIMs[driverID]
			i := bytes.Index(b, []byte("<ds:SignedInfo>"))
			info := b[i : bytes.Index(b, []byte("</ds:SignedInfo>"))+len("</ds:SignedInfo>")]
			w.c.RIMs[driverID] = bytes.Replace(b, info, append(bytes.Clone(info), info...), 1)
		}, []string{"two SignedInfo"}},
		{"a signature over a part", func(w *world) {
			w.c.RIMs[driverID] = sign(driver(one), w.l4, []*signer{w.l3, w.root}, func(s *etree.Element) { s.FindElement("SignedInfo/Reference").CreateAttr("URI", "#x") })
		}, []string{"not over the whole document"}},
		{"another transform", func(w *world) {
			w.c.RIMs[driverID] = sign(driver(one), w.l4, []*signer{w.l3, w.root}, func(s *etree.Element) {
				s.FindElement("SignedInfo/Reference/Transforms/Transform").CreateAttr("Algorithm", "http://www.w3.org/TR/1999/REC-xslt-19991116")
			})
		}, []string{"in a way this check does not take"}},
		{"another digest", func(w *world) {
			w.c.RIMs[driverID] = sign(driver(one), w.l4, []*signer{w.l3, w.root}, func(s *etree.Element) {
				s.FindElement("SignedInfo/Reference/DigestMethod").CreateAttr("Algorithm", nsDsig+"sha1")
			})
		}, []string{"DigestMethod is"}},
		{"a document type", func(w *world) {
			w.c.RIMs[driverID] = append([]byte(`<!DOCTYPE a [<!ENTITY b "c">]>`), w.c.RIMs[driverID]...)
		}, []string{"it has a document type"}},
		{"deep inside the signed part", func(w *world) {
			deep := strings.Repeat("<a>", 900) + strings.Repeat("<?p?>", 200000) + strings.Repeat("</a>", 900)
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("</ds:SignedInfo>"), []byte(deep+"</ds:SignedInfo>"), 1)
		}, []string{"larger or deeper"}},
		{"deep beside it", func(w *world) {
			deep := strings.Repeat("<a>", 900) + strings.Repeat("<b/>", 200000) + strings.Repeat("</a>", 900)
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("<ds:Signature "), []byte(deep+"<ds:Signature "), 1)
		}, []string{"larger or deeper"}},
		{"wide", func(w *world) {
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("<ds:Signature "), []byte(strings.Repeat("<b/>", mostParts)+"<ds:Signature "), 1)
		}, []string{"larger or deeper"}},
		{"many attributes", func(w *world) {
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("<ds:Signature "), []byte("<b "+strings.Repeat(`c="" `, mostParts)+"/><ds:Signature "), 1)
		}, []string{"larger or deeper"}},
		{"many namespaces", func(w *world) {
			s := ""
			for i := range mostSpaces {
				s += fmt.Sprintf(`xmlns:c%d="d" `, i)
			}
			w.c.RIMs[driverID] = bytes.Replace(w.c.RIMs[driverID], []byte("<ds:Signature "), []byte("<b "+s+"/><ds:Signature "), 1)
		}, []string{"larger or deeper"}},
		{"nothing active", func(w *world) { w.c.RIMs[driverID] = w.file(driver(resource(1, "False", hash(2)))) }, []string{"no active entry"}},
		{"a value too short", func(w *world) { w.c.RIMs[driverID] = w.file(driver(resource(1, "True", "02"))) }, []string{"entry 1: value 0 is not 48 bytes"}},
		{"an entry in both", func(w *world) { w.c.RIMs[driverID] = w.file(driver(resource(2, "True", hash(3)))) }, []string{"both have entry 2"}},
		{"another measurement", func(w *world) { w.g.Measurements[1].Value = hash(77) }, []string{"NVIDIA publishes: not 2"}},
		{"a measurement missing", func(w *world) { w.g.Measurements = w.g.Measurements[:35] }, []string{"NVIDIA publishes: not 36"}},
		{"an old security version", func(w *world) { w.g.Fields[37] = verify.GPUField{Kind: kindMinSVN, Value: []byte{2, 0}} }, []string{"SVN is 2, NVIDIA asks at least 3"}},
		{"no security version", func(w *world) { delete(w.g.Fields, 37) }, []string{"SVN, for which NVIDIA asks at least 3, is not in it"}},
		{"no chip", func(w *world) { delete(w.g.Fields, fieldChip) }, []string{"does not say which chip it is"}},
		{"a name with a path", func(w *world) { w.g.Fields[fieldDriver] = verify.GPUField{Value: []byte("../x")} }, []string{"a name that no file"}},

		{"no answer", func(w *world) { delete(w.c.OCSP, key(w.chip.cert)) }, []string{`the GPU's certificate "GB20X": no answer`}},
		{"revoked", func(w *world) {
			w.c.OCSP[key(w.chip.cert)] = says(w.chip, w.ica, w.ica, func(r *ocsp.Response) {
				r.Status, r.RevokedAt, r.RevocationReason = ocsp.Revoked, day.AddDate(0, 0, -3), ocsp.KeyCompromise
			})
		}, []string{`"GB20X": REVOKED on 2026-12-20 (key compromise)`}},
		{"a file's signer on hold", func(w *world) {
			w.c.OCSP[key(w.l4.cert)] = says(w.l4, w.l3, w.l3, func(r *ocsp.Response) {
				r.Status, r.RevokedAt, r.RevocationReason = ocsp.Revoked, day.AddDate(0, 0, -3), ocsp.CertificateHold
			})
		}, []string{"the driver file's certificate", "the VBIOS file's certificate"}},
		{"unknown", func(w *world) {
			w.c.OCSP[key(w.ica.cert)] = says(w.ica, w.gpuRoot, w.gpuRoot, func(r *ocsp.Response) { r.Status = ocsp.Unknown })
		}, []string{"NVIDIA does not know it"}},
		{"an old answer", func(w *world) {
			w.c.OCSP[key(w.ica.cert)] = says(w.ica, w.gpuRoot, w.gpuRoot, func(r *ocsp.Response) { r.NextUpdate = day.Add(-time.Hour) })
		}, []string{"the answer held until 2026-12-23T11:00:00Z"}},
		{"an answer without an end", func(w *world) {
			w.c.OCSP[key(w.ica.cert)] = says(w.ica, w.gpuRoot, w.gpuRoot, func(r *ocsp.Response) { r.NextUpdate = time.Time{} })
		}, []string{"does not say how long it holds"}},
		{"an answer from later", func(w *world) {
			w.c.OCSP[key(w.ica.cert)] = says(w.ica, w.gpuRoot, w.gpuRoot, func(r *ocsp.Response) { r.ThisUpdate = day.Add(time.Hour) })
		}, []string{"after the time of this check"}},
		{"another certificate's answer", func(w *world) { w.c.OCSP[key(w.chip.cert)] = says(w.l4, w.ica, w.ica, nil) }, []string{"no response matching"}},
		{"a stranger's answer", func(w *world) { w.c.OCSP[key(w.chip.cert)] = says(w.chip, stranger, stranger, nil) }, []string{"bad OCSP signature"}},
		{"signed by a certificate that is not for it", func(w *world) {
			w.c.OCSP[key(w.chip.cert)] = says(w.chip, w.ica, newSigner("another chip", w.ica, true), nil)
		}, []string{"is not for such answers"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			w := newWorld()
			c.change(w)
			f := fails(w.check())
			if len(f) != len(c.want) {
				t.Fatalf("%d lines fail, want %d: %q", len(f), len(c.want), f)
			}
			for i, s := range c.want {
				if !strings.Contains(f[i], s) {
					t.Errorf("no %q in %q", s, f[i])
				}
			}
		})
	}
}

func TestTaken(t *testing.T) {
	for name, change := range map[string]func(*world){
		"an answer by a key for answers": func(w *world) {
			w.c.OCSP[key(w.chip.cert)] = says(w.chip, w.ica, newSigner("answers", w.ica, false, x509.ExtKeyUsageOCSPSigning), nil)
		},
		"a newer security version": func(w *world) { w.g.Fields[37] = verify.GPUField{Kind: kindMinSVN, Value: []byte{4, 0}} },
		"entry 35 while NVDEC0 is off": func(w *world) {
			w.g.Fields[fieldNVDEC0] = verify.GPUField{Value: []byte{nvdec0Off}}
			w.g.Measurements[35].Value = hash(0)
		},
		// comments aren't signed, so they may be anywhere, and nothing is read from them
		"comments added after signing": func(w *world) {
			b := bytes.Replace(w.c.RIMs[driverID], []byte("<ds:DigestValue>"), []byte("<ds:DigestValue><!-- a -->"), 1)
			w.c.RIMs[driverID] = bytes.Replace(b, []byte("<ns0:Payload>"), []byte("<ns0:Payload><!-- "+resource(1, "True", hash(98))+" -->"), 1)
		},
	} {
		w := newWorld()
		change(w)
		if f := fails(w.check()); len(f) != 0 {
			t.Errorf("%s: %q", name, f)
		}
	}
}

func TestNames(t *testing.T) {
	w := newWorld()
	w.g.Chip, w.g.VBIOS = "GH100", "96.00.9F.00.01"
	delete(w.g.Fields, fieldChip)
	w.g.Fields[fieldProject], w.g.Fields[fieldProjectSKU], w.g.Fields[fieldChipSKU] = verify.GPUField{Value: []byte("1010")}, verify.GPUField{Value: []byte("0200")}, verify.GPUField{Value: []byte("882")}
	r := must(references(w.g))
	if r[0].id != "NV_GPU_DRIVER_GH100_595.1.2" || r[1].id != "NV_GPU_VBIOS_1010_0200_882_96009F0001" || r[0].product != "GH100" {
		t.Errorf("%+v", r)
	}
}

//go:embed testdata/NV_GPU_DRIVER_GH100_550.90.07.xml
var sample []byte

// TestSample reads a file that NVIDIA signed, with NVIDIA's root.
func TestSample(t *testing.T) {
	roots, day := must(rimRoots()), time.Date(2025, 6, 1, 0, 0, 0, 0, time.UTC) // its signer's certificate ran out in June 2026
	r, err := readRIM(sample, roots, day)
	if err != nil {
		t.Fatal(err)
	}
	if r.product != "GH100" || r.version != "550.90.07" || len(r.entries) == 0 || len(r.chain) != 4 {
		t.Errorf("%s %s, %d entries, %d certificates", r.product, r.version, len(r.entries), len(r.chain))
	}
	for i := 0; i < len(sample); i += 97 { // a change anywhere is refused, or changes nothing that counts
		b := bytes.Clone(sample)
		b[i] ^= 1
		if x, err := readRIM(b, roots, day); err == nil && fmt.Sprint(x.product, x.version, x.entries) != fmt.Sprint(r.product, r.version, r.entries) {
			t.Fatalf("byte %d changed, and other values were taken", i)
		}
	}
}

type service func(*http.Request) (int, []byte)

func (s service) Do(r *http.Request) (*http.Response, error) {
	code, b := s(r)
	return &http.Response{StatusCode: code, Status: fmt.Sprint(code), Body: io.NopCloser(bytes.NewReader(b))}, nil
}

func TestFetch(t *testing.T) {
	w := newWorld()
	// NVIDIA's own root is asked for in fetch, so this world's files are refused there
	files := service(func(r *http.Request) (int, []byte) {
		id := strings.TrimPrefix(r.URL.String(), rimService)
		return 200, must(json.Marshal(map[string]any{"id": id, "rim": w.c.RIMs[id]}))
	})
	if _, err := fetch(context.Background(), files, w.g); err == nil || !strings.Contains(err.Error(), "unknown authority") {
		t.Errorf("a file that NVIDIA did not sign: %v", err)
	}
	none := service(func(*http.Request) (int, []byte) { return 404, nil })
	if _, err := fetch(context.Background(), none, w.g); err == nil || !strings.Contains(err.Error(), "driver 595.1.2") || !strings.Contains(err.Error(), "404") {
		t.Errorf("no file: %v", err)
	}
}

// more is an answer without an end.
type more struct{ given int }

func (m *more) Read(b []byte) (int, error) { clear(b); m.given += len(b); return len(b), nil }
func (m *more) Close() error               { return nil }
func (m *more) Do(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: http.StatusOK, Body: m}, nil
}

func TestAnswersOfNVIDIAEnd(t *testing.T) {
	m := &more{}
	if b, err := ask(t.Context(), m, "GET", "https://x.invalid/", nil); err != nil || len(b) > 4<<20 || m.given > 9<<20 {
		t.Errorf("%d bytes kept, %d read, %v", len(b), m.given, err)
	}
}
