package verify

// What AMD says about a chip beside its signature: the firmware levels that fix
// known holes, from AMD's security bulletins, and the certificates it has
// revoked. The levels are a list in this file, since AMD publishes them as web
// pages. The revocation lists come from AMD's key distribution service, only when
// asked (--fetch-certs), and are signed by AMD's root.

import (
	"crypto/x509"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/verify/trust"

	"llm-asm/server/internal/attest"
)

// amdFix is one of AMD's bulletins, and the levels from which a chip has its fix.
type amdFix struct {
	bulletin string
	snp      map[string]uint8 // product line: level of the SNP firmware, TCB[SNP]
	ucode    map[string]uint8 // chip: level of the microcode, TCB[MICROCODE], the last byte of the patch's number
	info     uint64           // a bit that has to be set in the report's PLATFORM_INFO
	forges   bool             // without the fix the host can run microcode of its own: the report's word is worth nothing
}

// amdFixes are the bulletins that name a level a report shows, as of amdFixesAsOf.
// When AMD publishes another, add it here and in docs/ATTESTATION.md, and move the day.
var (
	amdFixesAsOf = time.Date(2026, 12, 30, 0, 0, 0, 0, time.UTC)
	amdFixes     = []amdFix{
		{bulletin: "AMD-SB-3019", forges: true, snp: map[string]uint8{"Milan": 0x18, "Genoa": 0x17},
			ucode: map[string]uint8{"Milan": 0xdb, "Milan-X": 0x44, "Genoa": 0x54, "Genoa-X": 0x4f, "Bergamo or Siena": 0x19, "Turin": 0x47, "Turin Dense": 0x47}},
		{bulletin: "AMD-SB-3020", snp: map[string]uint8{"Milan": 0x1b, "Genoa": 0x1b},
			ucode: map[string]uint8{"Milan": 0xde, "Milan-X": 0x45, "Genoa": 0x56, "Genoa-X": 0x51, "Bergamo or Siena": 0x1b}},
		{bulletin: "AMD-SB-3023", snp: map[string]uint8{"Milan": 0x1b, "Genoa": 0x1b, "Turin": 0x04}},
		{bulletin: "AMD-SB-3027",
			ucode: map[string]uint8{"Milan": 0xde, "Milan-X": 0x47, "Genoa": 0x56, "Genoa-X": 0x51, "Bergamo or Siena": 0x1b, "Turin": 0x51, "Turin Dense": 0x4e}},
		{bulletin: "AMD-SB-3033", info: 1 << 5},
		// AMD-SB-3034 had levels until September 24, 2026, when AMD took them out: no report shows that fix
		{bulletin: "AMD-SB-3037", snp: map[string]uint8{"Milan": 0x1e, "Genoa": 0x1d, "Turin": 0x06}},
		{bulletin: "AMD-SB-3038", snp: map[string]uint8{"Milan": 0x1e, "Genoa": 0x1d, "Turin": 0x07}},
		{bulletin: "AMD-SB-3054", snp: map[string]uint8{"Milan": 0x1e, "Turin": 0x06}},
		{bulletin: "AMD-SB-3058", snp: map[string]uint8{"Turin": 0x05}},
		{bulletin: "AMD-SB-3059", snp: map[string]uint8{"Milan": 0x1f, "Genoa": 0x1e, "Turin": 0x08}},
		{bulletin: "AMD-SB-7073", snp: map[string]uint8{"Turin": 0x06}},
		{bulletin: "AMD-SB-3064", info: 1 << 2}, // memory with error correction, which AMD says to keep on
		{bulletin: "AMD-SB-3061", // gives the patch's number, not the level
			ucode: map[string]uint8{"Milan": 0xe1, "Milan-X": 0x4e, "Genoa": 0x5b, "Genoa-X": 0x5b, "Bergamo or Siena": 0x1f, "Turin": 0x76, "Turin Dense": 0x67}},
	}
)

// amdFixesAge is how long the list counts as current.
const amdFixesAge = 180 * 24 * time.Hour

// amdLine is the chip's product line: by the certificate that signed the report,
// which is AMD's word, or by the report where there is none yet. "": not known.
func amdLine(rep *spb.Report, cert *x509.Certificate, key abi.ReportSigner) string {
	if cert != nil {
		if e, err := kds.CertificateExtensions(cert, key); err == nil {
			line, _, _ := strings.Cut(e.ProductName, "-")
			return line
		}
	}
	if fms := rep.GetCpuid1EaxFms(); fms != 0 {
		family, model, _ := abi.FmsFromCpuid1Eax(fms)
		switch {
		case family == 0x19 && model < 0x10:
			return "Milan"
		case family == 0x19 && (model>>4 == 1 || model>>4 == 0xa):
			return "Genoa"
		case family == 0x1a && model < 0x20:
			return "Turin"
		}
	}
	return ""
}

// amdLevels are the four levels in a report's TCB; Turin has them in another order.
func amdLevels(tcb uint64, line string) kds.TCBParts {
	at := func(n int) uint8 { return uint8(tcb >> (8 * n)) }
	if line == "Turin" {
		return kds.TCBParts{BlSpl: at(1), TeeSpl: at(2), SnpSpl: at(3), UcodeSpl: at(7)}
	}
	return kds.TCBParts{BlSpl: at(0), TeeSpl: at(1), SnpSpl: at(6), UcodeSpl: at(7)}
}

// checkAMDLevels: AMD makes a chip's key for its levels and names them in the
// certificate. A report with others was signed with the key of an older firmware,
// which AMD no longer stands for: its levels are whatever that firmware likes.
// go-sev-guest's verify leaves this to its caller.
func checkAMDLevels(r *Result, rep *spb.Report, cert *x509.Certificate, line string, key abi.ReportSigner) bool {
	const what = "the levels in the report are the ones AMD's certificate for its key names"
	if cert == nil {
		return r.add(false, "%s: no certificate", what)
	}
	e, err := kds.CertificateExtensions(cert, key)
	if err != nil {
		return r.add(false, "%s: %v", what, err)
	}
	c := kds.DecomposeTCBVersion(e.TCBVersion)
	have, want := amdLevels(rep.GetReportedTcb(), line), kds.TCBParts{BlSpl: c.BlSpl, TeeSpl: c.TeeSpl, SnpSpl: c.SnpSpl, UcodeSpl: c.UcodeSpl}
	if have != want {
		return r.add(false, "%s: SNP level %#x and microcode %#x, and the certificate is for %#x and %#x", what, have.SnpSpl, have.UcodeSpl, want.SnpSpl, want.UcodeSpl)
	}
	return r.add(true, "%s", what)
}

// amdChip is the name AMD's bulletins have for the chip; "": not known.
func amdChip(rep *spb.Report) string {
	family, model, stepping := abi.FmsFromCpuid1Eax(rep.GetCpuid1EaxFms())
	return map[[3]byte]string{
		{0x19, 0x01, 1}: "Milan", {0x19, 0x01, 2}: "Milan-X",
		{0x19, 0x11, 1}: "Genoa", {0x19, 0x11, 2}: "Genoa-X", {0x19, 0xa0, 2}: "Bergamo or Siena",
		{0x1a, 0x02, 1}: "Turin", {0x1a, 0x11, 0}: "Turin Dense",
	}[[3]byte{family, model, stepping}]
}

// checkSNPFirmware holds the levels the chip reports to the ones that fix the holes
// AMD has published. It fails where the host could forge the report itself. The
// other holes are a warning that names them: only the cloud can update the chip, and
// it can take months. The reported level counts, which the chip's key is made for,
// not the running one: the host can go back to that.
func checkSNPFirmware(r *Result, rep *spb.Report, line string, now time.Time) {
	tcb := rep.GetReportedTcb()
	levels := amdLevels(tcb, line)
	ucode, snp := levels.UcodeSpl, levels.SnpSpl
	// A host can bring its firmware up to date under a running guest. The levels that the guest was started with say
	// whether its launch measurement was made by firmware that can be made to say anything
	started, repair := "", "Only the cloud can update it"
	if l := amdLevels(rep.GetLaunchTcb(), line); l.UcodeSpl < ucode || l.SnpSpl < snp {
		ucode, snp = min(ucode, l.UcodeSpl), min(snp, l.SnpSpl)
		started, repair = " for the time when it started this VM", "A new start of the VM can end that"
	}
	known := false
	for _, f := range amdFixes {
		known = known || f.snp[line] != 0
	}
	if !known {
		r.note("warn", "SEV-SNP firmware level NOT judged: the chip reports TCB %016x, and this program has no levels of AMD's for it", tcb)
		return
	}
	chip := amdChip(rep)
	name := chip
	if name == "" {
		name = line
	}
	var open, forges []string
	needSNP, needUcode := snp, ucode
	for _, f := range amdFixes {
		if snp >= f.snp[line] && ucode >= f.ucode[chip] && rep.GetPlatformInfo()&f.info == f.info {
			continue
		}
		open = append(open, f.bulletin)
		if f.forges {
			forges = append(forges, f.bulletin)
		}
		needSNP, needUcode = max(needSNP, f.snp[line]), max(needUcode, f.ucode[chip])
	}
	has := fmt.Sprintf("this %s chip reports SNP level %#x and microcode %#x%s", name, snp, ucode, started)
	asks := fmt.Sprintf("AMD's fixes need %#x and %#x", needSNP, needUcode)
	switch {
	case len(forges) > 0:
		r.add(false, "SEV-SNP firmware is new enough that the host can't forge the report: %s, %s (%s)", has, asks, strings.Join(open, ", "))
	case len(open) > 0:
		r.note("warn", "SEV-SNP firmware is behind AMD's fixes: %s, %s (%s). %s", has, asks, strings.Join(open, ", "), repair)
	default:
		r.add(true, "SEV-SNP firmware has the levels that AMD's bulletins ask for, as of %s: %s", amdFixesAsOf.Format("January 2, 2006"), has)
	}
	if chip == "" {
		r.note("warn", "microcode level NOT judged: the report doesn't say which %s chip this is", line)
	}
	if now.After(amdFixesAsOf.Add(amdFixesAge)) {
		r.note("warn", "AMD's firmware levels in this program are of %s: a newer tie knows of later holes", amdFixesAsOf.Format("January 2, 2006"))
	}
}

// checkAMDRevocation holds the certificate that signed the chip's (or the cloud's)
// to AMD's list. AMD's root signs the list, and it is of the certificates the root
// issued. AMD does not revoke a single chip's: it raises the level the chip's key is
// made for (go-sev-guest, verifyCRL).
func checkAMDRevocation(r *Result, line string, key abi.ReportSigner, exp Expect, now time.Time) {
	if len(exp.AMDRevocation) == 0 {
		r.note("warn", "AMD's certificates not checked for revocation (--fetch-certs)")
		return
	}
	issued, until, err := amdRevocation(exp.AMDRevocation, snpOptions(exp).TrustedRoots[line], key, now)
	if err != nil {
		r.add(false, "not revoked by AMD: %v", err)
		return
	}
	r.add(true, "not revoked by AMD: the certificate behind the report's key (AMD's list of %s, good until %s)", issued.Local().Format(time.DateOnly), until.Local().Format(time.DateOnly))
}

func amdRevocation(list []byte, roots []*trust.AMDRootCerts, key abi.ReportSigner, now time.Time) (issued, until time.Time, err error) {
	l, err := x509.ParseRevocationList(list)
	if err != nil {
		return issued, until, fmt.Errorf("AMD's list does not parse: %v", err)
	}
	if len(roots) != 1 || roots[0].ProductCerts == nil || roots[0].ProductCerts.Ark == nil {
		return issued, until, errors.New("no root of AMD's for this chip")
	}
	c := roots[0].ProductCerts
	signer := c.Ask
	if key == abi.VlekReportSigner {
		signer = c.Asvk
	}
	if signer == nil {
		return issued, until, errors.New("no certificate of AMD's to look for")
	}
	if err := l.CheckSignatureFrom(c.Ark); err != nil {
		return issued, until, fmt.Errorf("AMD's list is not signed by its root: %v", err)
	}
	const slack = 5 * time.Minute // between two clocks
	switch {
	case l.ThisUpdate.After(now.Add(slack)):
		return issued, until, fmt.Errorf("AMD's list is from %s, after the time of this check", l.ThisUpdate.Local().Format(time.DateOnly))
	case l.NextUpdate.IsZero():
		return issued, until, errors.New("AMD's list does not say how long it holds")
	case now.After(l.NextUpdate):
		return issued, until, fmt.Errorf("AMD's list ran out on %s: get it again (--fetch-certs), or check saved evidence as of the day it was saved (--at)", l.NextUpdate.Local().Format(time.DateOnly))
	}
	for _, bad := range l.RevokedCertificateEntries {
		for _, cert := range []*x509.Certificate{signer, c.Ark} {
			if cert.SerialNumber.Cmp(bad.SerialNumber) == 0 {
				return issued, until, fmt.Errorf("%q was REVOKED on %s", cert.Subject.CommonName, bad.RevocationTime.Local().Format(time.DateOnly))
			}
		}
	}
	return l.ThisUpdate, l.NextUpdate, nil
}

// AMD's lists of this run: tie start checks twice, and AMD's service limits how often it is asked.
var (
	amdLists     = map[string][]byte{}
	amdListsLock sync.Mutex
)

// FetchAMDRevocation gets AMD's revocation list for the evidence's chip; nil
// without an error: the evidence has no SEV-SNP report. AMD learns the product line.
func FetchAMDRevocation(ev *attest.Evidence) ([]byte, error) {
	return fetchAMDRevocation(ev, trust.DefaultHTTPSGetter())
}

func fetchAMDRevocation(ev *attest.Evidence, get trust.HTTPSGetter) ([]byte, error) {
	if ev.Platform == nil {
		return nil, nil
	}
	var raw []byte
	switch ev.Platform.Type {
	case "sev-snp":
		raw = ev.Platform.Report
	case attest.PlatformAzureSNP:
		hcl, err := attest.ParseHCLReport(ev.Platform.HCLReport)
		if err != nil {
			return nil, err
		}
		raw = hcl.HWReport
	default:
		return nil, nil
	}
	rep, err := abi.ReportToProto(raw)
	if err != nil {
		return nil, err
	}
	info, err := abi.ParseSignerInfo(rep.GetSignerInfo())
	if err != nil {
		return nil, err
	}
	cert := ev.Platform.VCEK
	if info.SigningKey == abi.VlekReportSigner {
		cert = ev.Platform.VLEK
	}
	line := amdLine(rep, onlyCert(cert), info.SigningKey)
	if line == "" {
		return nil, errors.New("AMD's revocation list: the report doesn't say which chip it is from")
	}
	url := kds.CrlLinkByKey(line, info.SigningKey)
	amdListsLock.Lock()
	defer amdListsLock.Unlock()
	if b := amdLists[url]; b != nil {
		return b, nil
	}
	b, err := get.Get(url)
	if err == nil {
		_, err = x509.ParseRevocationList(b)
	}
	if err != nil {
		return nil, fmt.Errorf("AMD's revocation list: %v", err)
	}
	amdLists[url] = b
	return b, nil
}

// onlyCert is the one certificate in the PEM; nil when there are none or several.
func onlyCert(p string) *x509.Certificate {
	if c := pemBlocks(p); len(c) == 1 {
		return c[0]
	}
	return nil
}
