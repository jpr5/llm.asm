package verify

// TD quotes, from Intel TDX guests: Intel's certificate chain over the
// platform's quoting enclave, which signed a TD report. go-tdx-guest checks the
// signatures and certificates, against Intel's root embedded in it. On
// platform "tdx" (Google Cloud C3, C4) the quote is the whole proof: its
// REPORT_DATA is SHA-256(nonce) followed by the measurements replayed from
// zero (verifyTDX). On "azure-tdx" it covers the vTPM's attestation key
// (verifyPlatform). verifyTDQuote is what both share.
//
// All of that works offline. Whether the platform is up to date (its TCB
// status) and whether its certificates were revoked is not in the quote:
// Intel says so, in signed collateral that expires. Without the collateral the
// result has a warning; with it, both are checks like the others.

import (
	"bytes"
	"context"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/google/go-tdx-guest/abi"
	pb "github.com/google/go-tdx-guest/proto/tdx"
	tdxverify "github.com/google/go-tdx-guest/verify"
	"github.com/google/go-tdx-guest/verify/trust"
	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/once"
)

// tdqeSigner is MRSIGNER of Intel's quoting enclave for TDs, and tdqeProduct
// its ISVPRODID, as Intel publishes them (the "TD_QE" identity:
// https://api.trustedservices.intel.com/tdx/certification/v4/qe/identity).
// The platform's key certifies whichever enclave its owner runs, so a quote
// counts only if that enclave is Intel's. go-tdx-guest compares the two only
// when it has the collateral; here they are always compared.
const (
	tdqeSigner  = "dc9e2a7c6f948f17474e34a7fc43ed030f7c1563f1babddf6340c82e0e54a8c5"
	tdqeProduct = 2
)

// TDXCollateral is what Intel's Provisioning Certification Service answered
// about a quote's platform: TCB info, quoting enclave identity and revocation
// lists, all signed by Intel. The verifier fetches it (FetchTDXCollateral) and
// may keep it; a server's word for it is never taken, since an old answer that
// still checks out could hide a newer one.
type TDXCollateral struct {
	// Fetched is a note for whoever reads the file. Nobody signed it, so the
	// check goes by Intel's own dates (signedDates).
	Fetched   time.Time              `json:"fetched"`
	Responses map[string]PCSResponse `json:"responses"` // by URL
}

// PCSResponse is one answer: the issuer chain headers and the body.
type PCSResponse struct {
	Header map[string][]string `json:"header,omitempty"`
	Body   []byte              `json:"body"`
}

// Get makes the collateral a trust.HTTPSGetter: go-tdx-guest asks it, not the
// network.
func (c *TDXCollateral) Get(url string) (map[string][]string, []byte, error) {
	r, ok := c.Responses[url]
	if !ok {
		return nil, nil, fmt.Errorf("the collateral has no answer for %s", url)
	}
	return r.Header, r.Body, nil
}

// recorder keeps what it fetches.
type recorder struct {
	from trust.HTTPSGetter
	to   *TDXCollateral
	err  error
}

func (g *recorder) Get(url string) (map[string][]string, []byte, error) {
	return g.GetContext(context.Background(), url)
}

func (g *recorder) GetContext(ctx context.Context, url string) (map[string][]string, []byte, error) {
	h, b, err := trust.GetWith(ctx, g.from, url)
	if err != nil {
		g.err = errors.Join(g.err, err)
		return nil, nil, err
	}
	keep := map[string][]string{}
	for k, v := range h {
		if strings.HasSuffix(k, "Issuer-Chain") {
			keep[k] = v
		}
	}
	g.to.Responses[url] = PCSResponse{Header: keep, Body: b}
	return h, b, nil
}

// FetchTDXCollateral gets the collateral for the quote in ev from Intel (HTTPS
// to api.trustedservices.intel.com and certificates.trustedservices.intel.com;
// Intel learns the platform's model, not the quote). Verify checks it.
func FetchTDXCollateral(ctx context.Context, ev *attest.Evidence) (*TDXCollateral, error) {
	return fetchTDXCollateral(ctx, ev, &trust.SimpleHTTPSGetter{})
}

func fetchTDXCollateral(ctx context.Context, ev *attest.Evidence, from trust.HTTPSGetter) (*TDXCollateral, error) {
	if !ev.Platform.HasTDQuote() {
		return nil, errors.New("not TDX evidence")
	}
	c := &TDXCollateral{Fetched: time.Now().UTC().Truncate(time.Second), Responses: map[string]PCSResponse{}}
	rec := &recorder{from: from, to: c}
	// the library knows which answers a quote needs; its verdict is Verify's business
	err := tdxverify.RawTdxQuoteContext(ctx, ev.Platform.TDQuote, &tdxverify.Options{GetCollateral: true, CheckRevocations: true, Getter: rec})
	if rec.err != nil {
		return nil, fmt.Errorf("Intel's collateral: %v", rec.err)
	}
	if len(c.Responses) < 4 { // TCB info, enclave identity, two revocation lists
		return nil, fmt.Errorf("Intel's collateral: %v", err)
	}
	return c, nil
}

// tdBody: what versions 4 and 5 of the quote have in common.
type tdBody interface {
	GetTeeTcbSvn() []byte
	GetMrSignerSeam() []byte
	GetSeamAttributes() []byte
	GetTdAttributes() []byte
	GetMrTd() []byte
	GetMrOwner() []byte
	GetRtmrs() [][]byte
	GetReportData() []byte
}

func zero(b []byte) bool { return len(b) > 0 && len(bytes.Trim(b, "\x00")) == 0 }

// verifyTDX checks evidence of platform tdx; bare: from the bare-metal image,
// which has a boot chain to check too (verifyTDXBoot).
func verifyTDX(r *Result, ev *attest.Evidence, bare bool, exp Expect) {
	// 1. The measurements, replayed from zero, as on sev-snp.
	base, err := hex.DecodeString(ev.PCRBase)
	zeroBase := r.add(err == nil && bytes.Equal(base, make([]byte, 32)), "measurements start from zero")
	if bare {
		r.events(attest.CheckBareMetalEvents(ev.Events), ev.Events)
	} else {
		r.events(attest.CheckEventNames(ev.Events), ev.Events)
		if zeroBase {
			checkStart(r, ev, exp, 32)
		}
	}
	value, err := attest.Replay(make([]byte, 32), ev.Events)
	if !r.add(err == nil, "events replay") {
		return
	}
	r.PCRValue = value
	for _, e := range ev.Events {
		if e.Name == "model" {
			r.ModelSHA256 = e.SHA256
		}
	}
	if len(exp.PCRs) > 0 || len(exp.SNPMeasurements) > 0 || !bare && (len(exp.ImageDigests) > 0 || exp.ConfigSHA256 != "") {
		r.add(false, "PCR, SEV-SNP or bare-metal values pinned, but this tdx evidence has none (pin with --tdx-measurement and --rtmr)")
	}

	// 2. The quote, over the nonce and the measurements.
	td := verifyTDQuote(r, ev.Platform, bare, exp)
	if td == nil {
		return
	}
	rd := td.GetReportData()
	if len(rd) == 64 {
		checkSigned(r, rd[:32], ev, exp, "quote is "+exp.fresh()+": REPORT_DATA starts with %s")
	}
	r.add(len(rd) == 64 && bytes.Equal(rd[32:], value), "REPORT_DATA covers the measurements")

	if bare {
		verifyTDXBoot(r, ev, td.GetRtmrs(), exp)
	} else {
		checkSystem(r, ev, exp, nil)
	}

	// 3. What was measured against what the client expects.
	verifyExpectations(r, ev, exp)
}

// verifyTDQuote checks the TD quote of p and what is pinned of it, all but its
// REPORT_DATA. It returns what the quote is about, nil if it does not parse.
// boot: the check goes on to rely on the RTMRs, so MRTD has to be known.
func verifyTDQuote(r *Result, p *attest.Platform, boot bool, exp Expect) tdBody {
	// 1. Intel's signature chain, and that the parts under it are Intel's and
	// not in debug mode.
	quote, err := abi.QuoteToProto(p.TDQuote)
	if !r.add(err == nil, "platform %s: TD quote parses%s", p.Type, errSuffix(err)) {
		return nil
	}
	var td tdBody
	var qe *pb.EnclaveReport
	switch q := quote.(type) {
	case *pb.QuoteV4:
		td, qe = q.GetTdQuoteBody(), q.GetSignedData().GetCertificationData().GetQeReportCertificationData().GetQeReport()
	case *pb.QuoteV5:
		td, qe = q.GetTdQuoteBodyDescriptor().GetTdQuoteBodyV5(), q.GetSignedData().GetCertificationData().GetQeReportCertificationData().GetQeReport()
	default:
		r.add(false, "TD quote of a known version (%T)", quote)
		return nil
	}
	now := exp.Now
	if now.IsZero() {
		now = time.Now()
	}
	err = tdxverify.TdxQuote(quote, tdxOptions(exp, now, now))
	r.add(err == nil, "TD quote signed by the platform's quoting enclave, chained to Intel's root%s", errSuffix(err))
	at := qe.GetAttributes()
	r.add(hex.EncodeToString(qe.GetMrSigner()) == tdqeSigner && qe.GetIsvProdId() == tdqeProduct && len(at) == 16 && at[0]&2 == 0,
		"the quoting enclave is Intel's, debugging off")
	r.add(zero(td.GetMrSignerSeam()) && zero(td.GetSeamAttributes()), "the TDX module is Intel's, debugging off")
	// bits 0-7 of TD ATTRIBUTES (TUD): any of them set makes the TD's memory readable to the host
	attrs := td.GetTdAttributes()
	r.add(len(attrs) == 8 && attrs[0] == 0, "TD attributes: debugging off")
	// bit 29 (MIGRATABLE): the host picks the service TD that gets the TD's
	// memory, and MRTD does not cover the choice
	r.add(len(attrs) == 8 && attrs[3]&(1<<5) == 0, "TD attributes: no migration")

	// 2. The boot chain: MRTD and the RTMRs mean something only when pinned.
	checkLaunch(r, p.Type, hex.EncodeToString(td.GetMrTd()), exp.TDXMeasurements, boot)
	if p.Type == attest.PlatformTDX && !boot && len(exp.RTMRs) > 0 && len(exp.TDXMeasurements) == 0 {
		// on azure-tdx MRTD is always checked, by a pin or by SeenOnAzure
		r.add(false, "RTMRs pinned without the launch measurement (MRTD): firmware of somebody else's can put any values in them, so they count only together with it. "+
			"Once you trust it: --tdx-measurement %x", td.GetMrTd())
	}
	rtmrs := td.GetRtmrs()
	for i, v := range rtmrs {
		if _, ok := exp.RTMRs[i]; !ok {
			r.note("info", "RTMR%d %x not pinned", i, v)
		}
	}
	for _, i := range slices.Sorted(maps.Keys(exp.RTMRs)) {
		want := exp.RTMRs[i]
		r.add(i >= 0 && i < len(rtmrs) && strings.EqualFold(hex.EncodeToString(rtmrs[i]), want), "RTMR%d equals the pinned value", i)
	}

	// 3. What only Intel's collateral says.
	if c := exp.TDXCollateral; c == nil {
		r.note("warn", "TCB status NOT checked: whether this platform's firmware and TDX module are up to date, and whether its certificates were revoked, takes Intel's collateral (--fetch-certs)")
	} else {
		verifyCollateral(r, quote, c, exp, now)
	}
	if len(attrs) == 8 {
		r.note("info", "TDX: TEE TCB SVN %x, TD attributes %016x", td.GetTeeTcbSvn(), binary.LittleEndian.Uint64(attrs))
	}

	if o := td.GetMrOwner(); len(o) > 0 && !zero(o) {
		// Azure's names the VM in the runtime data.  Whoever runs the host fills this field in.  So it says something only where the rest holds
		// the machine to Google's firmware and to one image (boot), which keeps its key to itself: else another host's machine could say it too
		if p.Type == attest.PlatformTDX && boot {
			r.machine = hex.EncodeToString(o)
		}
		r.note("info", "MR_OWNER %x (Google Cloud: SHA-384 over the VM's instance id, project number and zone; the host sets it)", o)
	}
	return td
}

// used is the collateral, and what of it the library asked for: a file can hold
// other answers besides.
type used struct {
	*TDXCollateral
	bodies [][]byte
}

func (u *used) Get(url string) (map[string][]string, []byte, error) {
	h, b, err := u.TDXCollateral.Get(url)
	if err == nil {
		u.bodies = append(u.bodies, b)
	}
	return h, b, err
}

// signedDates are Intel's, from the bytes it signed: when it issued the TCB info
// and the enclave identity (the older of the two), and the first day on which
// one of the four parts runs out. They count once the signatures are checked.
func (u *used) signedDates() (issued, until time.Time, err error) {
	first := func(t *time.Time, v time.Time) {
		if t.IsZero() || v.Before(*t) {
			*t = v
		}
	}
	for _, b := range u.bodies {
		if l, err := x509.ParseRevocationList(b); err == nil {
			first(&until, l.NextUpdate)
			continue
		}
		var parts map[string]json.RawMessage // names as they are, as go-tdx-guest reads them
		if err := once.Unmarshal(b, &parts); err != nil {
			return issued, until, err
		}
		for _, name := range []string{"tcbInfo", "enclaveIdentity"} {
			if parts[name] == nil {
				continue
			}
			var d struct {
				IssueDate  time.Time `json:"issueDate"`
				NextUpdate time.Time `json:"nextUpdate"`
			}
			if err := once.Unmarshal(parts[name], &d); err != nil {
				return issued, until, err
			}
			first(&issued, d.IssueDate)
			first(&until, d.NextUpdate)
		}
	}
	if issued.IsZero() || until.IsZero() {
		return issued, until, errors.New("no dates in it")
	}
	return issued, until, nil
}

// verifyCollateral checks Intel's collateral as of now, the time of the whole
// check: today, or the day the caller named (Expect.Now).
func verifyCollateral(r *Result, quote any, c *TDXCollateral, exp Expect, now time.Time) {
	check := func(at time.Time, status bool) (*used, error) {
		u := &used{TDXCollateral: c}
		o := tdxOptions(exp, now, at)
		o.Getter, o.GetCollateral, o.CheckRevocations, o.DisableTcbStatusCheck = u, true, true, !status
		return u, tdxverify.TdxQuote(quote, o)
	}
	day := func(t time.Time) string { return t.Local().Format(time.DateOnly) }
	u, err := check(now, false)
	issued, until, dates := u.signedDates()
	if err != nil {
		if dates == nil && now.After(until) {
			if _, old := check(until, false); old == nil { // nothing else is wrong with it
				r.add(false, "Intel's collateral, issued %s, ran out on %s: get it again (--fetch-certs), or check saved evidence as of the day it was saved (--at)", day(issued), day(until))
				return
			}
		}
		r.add(false, "Intel's collateral: signed by Intel, no certificate revoked, enclave and module as it names them%s", errSuffix(err))
		return
	}
	if !r.add(dates == nil, "Intel's collateral, issued %s, good until %s: signed by Intel, no certificate revoked, enclave and module as it names them%s", day(issued), day(until), errSuffix(dates)) {
		return
	}
	_, err = check(now, true)
	r.add(err == nil, "TCB status: platform, TDX module and quoting enclave up to date, by what Intel issued on %s%s", day(issued), errSuffix(err))
}

// tdxOptions: certificates of the quote as of now, collateral as of at; no
// network.
func tdxOptions(exp Expect, now, at time.Time) *tdxverify.Options {
	return &tdxverify.Options{
		Getter:       &TDXCollateral{}, // answers nothing
		TrustedRoots: exp.tdxRoots,     // nil: Intel's, embedded in go-tdx-guest
		Now:          &tdxverify.TimeSet{PckCertChain: now, TcbInfo: at, QeIdentity: at, PckCrl: at, RootCaCrl: at},
	}
}

// tdxPins is the TDX part of Expect.
type tdxPins struct {
	// TDXMeasurements: accepted launch measurements (MRTD, hex, 48 bytes) of
	// a TDX guest. Empty: as SNPMeasurements.
	TDXMeasurements []string
	// RTMRs: pinned values of a TDX guest's runtime registers (index -> hex).
	// On platform tdx they need TDXMeasurements too: the firmware that MRTD
	// measures is what fills them.
	RTMRs map[int]string
	// TDXCollateral: Intel's collateral for the quote's platform. nil: the
	// TCB status and revocation are not checked, and a warning says so.
	TDXCollateral *TDXCollateral
	// tdxRoots replaces Intel's root (tests with a test-only signer).
	tdxRoots *x509.CertPool
}
