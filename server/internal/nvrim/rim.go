package nvrim

// One reference file: a SWID tag (ISO 19770-2) in the TCG's RIM form, signed
// with XML-DSig. Only the exact form that NVIDIA writes is taken: one signature
// over the whole document, ECDSA P-384 with SHA-384, C14N 1.1.

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha512"
	"crypto/x509"
	"encoding/base64"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math/big"
	"strconv"
	"strings"
	"time"

	"github.com/beevik/etree"
	dsig "github.com/russellhaering/goxmldsig"
	"github.com/russellhaering/goxmldsig/etreeutils"
)

const (
	nsSWID   = "http://standards.iso.org/iso/19770/-2/2015/schema.xsd"
	nsDsig   = "http://www.w3.org/2000/09/xmldsig#"
	nsSHA384 = "http://www.w3.org/2001/04/xmlenc#sha384"
	nsOpaque = "https://docs.nvidia.com/attestation/specs/latest/opaque-data.html"

	algC14N      = "http://www.w3.org/2006/12/xml-c14n11"
	algEnveloped = "http://www.w3.org/2000/09/xmldsig#enveloped-signature"
	algSHA384    = "http://www.w3.org/2001/04/xmldsig-more#sha384"
	algECDSA     = "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha384"
)

type rim struct {
	product, version string
	entries          []entry // the active ones
	chain            []*x509.Certificate
}

type entry struct {
	index  int
	name   string
	values []string // hex, lower case: any of them
	minSVN uint64   // from opaqueBase on, in place of values
}

func readRIM(b []byte, roots *x509.CertPool, now time.Time) (*rim, error) {
	if len(b) == 0 {
		return nil, errors.New("not there")
	}
	root, chain, err := signed(b, roots, now)
	if err != nil {
		return nil, err
	}
	// from here on only what the signature covers
	if root.Tag != "SoftwareIdentity" || root.NamespaceURI() != nsSWID {
		return nil, errors.New("not a SWID tag")
	}
	meta, err := child(root, nsSWID, "Meta")
	if err != nil {
		return nil, err
	}
	payload, err := child(root, nsSWID, "Payload")
	if err != nil {
		return nil, err
	}
	r := &rim{product: root.SelectAttrValue("name", ""), version: meta.SelectAttrValue("colloquialVersion", ""), chain: chain}
	for _, e := range payload.ChildElements() {
		if !strings.EqualFold(e.SelectAttrValue("active", ""), "true") {
			continue
		}
		x := entry{name: e.SelectAttrValue("name", "")}
		if x.index, err = strconv.Atoi(e.SelectAttrValue("index", "")); err != nil || x.index < 0 || x.index > opaqueBase+0xffff {
			return nil, fmt.Errorf("entry %q has no index", x.name)
		}
		if x.index >= opaqueBase {
			if x.minSVN, err = strconv.ParseUint(attr(e, nsOpaque, "minSvn"), 10, 64); err != nil {
				return nil, fmt.Errorf("entry %d has no security version", x.index)
			}
			r.entries = append(r.entries, x)
			continue
		}
		n, err1 := strconv.Atoi(e.SelectAttrValue("alternatives", ""))
		size, err2 := strconv.Atoi(e.SelectAttrValue("size", ""))
		if err1 != nil || err2 != nil || n < 1 || n > 64 {
			return nil, fmt.Errorf("entry %d is malformed", x.index)
		}
		for i := range n {
			v := strings.ToLower(attr(e, nsSHA384, "Hash"+strconv.Itoa(i)))
			if len(v) != 2*size || v == "" {
				return nil, fmt.Errorf("entry %d: value %d is not %d bytes", x.index, i, size)
			}
			x.values = append(x.values, v)
		}
		r.entries = append(r.entries, x)
	}
	if len(r.entries) == 0 {
		return nil, errors.New("no active entry")
	}
	return r, nil
}

// child is the one child element of that name.
func child(e *etree.Element, ns, tag string) (*etree.Element, error) {
	var found *etree.Element
	for _, c := range e.ChildElements() {
		if c.Tag == tag && c.NamespaceURI() == ns {
			if found != nil {
				return nil, fmt.Errorf("two %s", tag)
			}
			found = c
		}
	}
	if found == nil {
		return nil, fmt.Errorf("no %s", tag)
	}
	return found, nil
}

func attr(e *etree.Element, ns, key string) string {
	for _, a := range e.Attr {
		if a.Key == key && a.NamespaceURI() == ns {
			return a.Value
		}
	}
	return ""
}

// algorithm: the child is there once and names this algorithm.
func algorithm(e *etree.Element, tag, want string) error {
	c, err := child(e, nsDsig, tag)
	if err != nil {
		return err
	}
	if a := c.SelectAttrValue("Algorithm", ""); a != want {
		return fmt.Errorf("%s is %q, which this check does not take", tag, a)
	}
	return nil
}

func value(e *etree.Element, tag string) ([]byte, error) {
	c, err := child(e, nsDsig, tag)
	if err != nil {
		return nil, err
	}
	return base64.StdEncoding.DecodeString(strings.Join(strings.Fields(c.Text()), ""))
}

// The most that a reference file has: NVIDIA's are 4 elements deep, and have some hundred.  C14N copies everything below an element once for
// each element above it, before the signature has been looked at, so a small file could ask for any amount of memory.
const (
	deepest    = 16
	mostParts  = 1 << 14 // elements, attributes, texts
	mostSpaces = 64      // namespaces
)

// shape is asked before a file becomes a tree.
func shape(b []byte) error {
	d := xml.NewDecoder(bytes.NewReader(b))
	deep, parts, spaces := 0, 0, 0
	for {
		t, err := d.RawToken()
		if err == io.EOF {
			return nil
		} else if err != nil {
			return err
		}
		parts++
		switch e := t.(type) {
		case xml.StartElement:
			deep++
			parts += len(e.Attr)
			for _, a := range e.Attr {
				if a.Name.Space == "xmlns" || a.Name.Local == "xmlns" {
					spaces++
				}
			}
		case xml.EndElement:
			deep--
		}
		if deep > deepest || parts > mostParts || spaces > mostSpaces {
			return errors.New("it is larger or deeper than such a file can be")
		}
	}
}

// parse reads one element and nothing beside it.
func parse(b []byte) (*etree.Element, error) {
	if err := shape(b); err != nil {
		return nil, err
	}
	doc := etree.NewDocument()
	if err := doc.ReadFromBytes(b); err != nil {
		return nil, err
	}
	for _, t := range doc.Child {
		if _, dtd := t.(*etree.Directive); dtd {
			return nil, errors.New("it has a document type")
		}
	}
	if len(doc.ChildElements()) != 1 {
		return nil, errors.New("not one document")
	}
	return doc.Root(), nil
}

// signed checks the signature and returns what it covers, the document
// without it, and the certificates from the signer's up to the root. What
// counts is read again from the very bytes that were signed or hashed, never
// from the file: SignedInfo's from those the signature is over, the
// document's from those the digest is of.
func signed(b []byte, roots *x509.CertPool, now time.Time) (*etree.Element, []*x509.Certificate, error) {
	fail := func(err error) (*etree.Element, []*x509.Certificate, error) { return nil, nil, err }
	root, err := parse(b)
	if err != nil {
		return fail(err)
	}
	sig, err := child(root, nsDsig, "Signature")
	if err != nil {
		return fail(err)
	}
	info, err := child(sig, nsDsig, "SignedInfo")
	if err != nil {
		return fail(err)
	}

	// the signer
	info509, err := child(sig, nsDsig, "KeyInfo")
	if err != nil {
		return fail(err)
	}
	data, err := child(info509, nsDsig, "X509Data")
	if err != nil {
		return fail(err)
	}
	var certs []*x509.Certificate
	for _, c := range data.ChildElements() {
		der, err := base64.StdEncoding.DecodeString(strings.Join(strings.Fields(c.Text()), ""))
		if err != nil {
			return fail(err)
		}
		x, err := x509.ParseCertificate(der)
		if err != nil {
			return fail(err)
		}
		certs = append(certs, x)
	}
	if len(certs) == 0 {
		return fail(errors.New("no certificate"))
	}
	mid := x509.NewCertPool()
	for _, c := range certs[1:] {
		mid.AddCert(c)
	}
	paths, err := certs[0].Verify(x509.VerifyOptions{Roots: roots, Intermediates: mid, CurrentTime: now, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageAny}})
	if err != nil {
		return fail(err)
	}
	pub, ok := certs[0].PublicKey.(*ecdsa.PublicKey)
	if !ok || pub.Curve != elliptic.P384() {
		return fail(errors.New("the signer's key is not ECDSA P-384"))
	}

	// the signature over SignedInfo, with the namespaces it stands in
	ctx, err := etreeutils.NSBuildParentContext(info)
	if err != nil {
		return fail(err)
	}
	alone, err := etreeutils.NSDetatch(ctx, info)
	if err != nil {
		return fail(err)
	}
	c14n := dsig.MakeC14N11Canonicalizer()
	msg, err := c14n.Canonicalize(alone)
	if err != nil {
		return fail(err)
	}
	rs, err := value(sig, "SignatureValue")
	if err != nil {
		return fail(err)
	}
	h := sha512.Sum384(msg)
	if len(rs) != 96 || !ecdsa.Verify(pub, h[:], new(big.Int).SetBytes(rs[:48]), new(big.Int).SetBytes(rs[48:])) {
		return fail(errors.New("the signature does not verify"))
	}

	// what it says
	if info, err = parse(msg); err != nil {
		return fail(err)
	}
	ref, err := child(info, nsDsig, "Reference")
	if err != nil {
		return fail(err)
	}
	if err := errors.Join(algorithm(info, "CanonicalizationMethod", algC14N), algorithm(info, "SignatureMethod", algECDSA),
		algorithm(ref, "DigestMethod", algSHA384)); err != nil {
		return fail(err)
	}
	if u := ref.SelectAttr("URI"); u == nil || u.Value != "" {
		return fail(errors.New("the signature is not over the whole document"))
	}
	trs, err := child(ref, nsDsig, "Transforms")
	if err != nil {
		return fail(err)
	}
	if t := trs.ChildElements(); len(t) != 2 || t[0].Tag != "Transform" || t[0].SelectAttrValue("Algorithm", "") != algEnveloped ||
		t[1].Tag != "Transform" || t[1].SelectAttrValue("Algorithm", "") != algC14N {
		return fail(errors.New("the signature changes the document in a way this check does not take"))
	}

	// and the digest in it over the rest
	want, err := value(ref, "DigestValue")
	if err != nil {
		return fail(err)
	}
	root.RemoveChild(sig)
	if msg, err = c14n.Canonicalize(root); err != nil {
		return fail(err)
	}
	if h = sha512.Sum384(msg); string(h[:]) != string(want) {
		return fail(errors.New("the file was changed: its digest is not the signed one"))
	}
	if root, err = parse(msg); err != nil {
		return fail(err)
	}
	return root, paths[0], nil
}
