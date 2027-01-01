package verify

import (
	"cmp"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"crypto/x509/pkix"
	"errors"
	"math/big"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/verify/trust"

	"llm-asm/server/internal/attest"
)

// The firmware levels, on chips made up of the numbers a report has.
func TestSNPFirmwareLevels(t *testing.T) {
	const good = 1<<5 | 0x7
	day := amdFixesAsOf.AddDate(0, 0, 1)
	for _, c := range []struct {
		name, line string
		fms        uint32
		tcb, info  uint64
		at         time.Time
		status     string
		want       []string
		not        string
		launch     uint64 // when the VM was started; 0: tcb
	}{
		{"AWS's and Google's", "Milan", 0xa00f11, 0xe11f000000000004, good, day, "ok", []string{"has the levels", "as of December 30, 2026", "Milan chip reports SNP level 0x1f and microcode 0xe1"}, "NOT judged", 0},
		{"Azure's", "Genoa", 0xa10f11, 0x581c00000000000c, good, day, "warn", []string{"behind AMD's fixes: this Genoa chip", "0x1c and microcode 0x58", "need 0x1e and 0x5b", "(AMD-SB-3037, AMD-SB-3038, AMD-SB-3059, AMD-SB-3061)"}, "AMD-SB-3034", 0},
		{"one level short", "Genoa", 0xa10f11, 0x5b1d00000000000c, good, day, "warn", []string{"(AMD-SB-3059)"}, "", 0},
		{"microcode short", "Genoa", 0xa10f11, 0x5a1e00000000000c, good, day, "warn", []string{"(AMD-SB-3061)", "need 0x1e and 0x5b"}, "", 0},
		{"the platform bit", "Genoa", 0xa10f11, 0x5b1e00000000000c, 0x7, day, "warn", []string{"(AMD-SB-3033)"}, "", 0},
		{"memory without error correction", "Genoa", 0xa10f11, 0x5b1e00000000000c, 1<<5 | 3, day, "warn", []string{"(AMD-SB-3064)"}, "", 0},
		{"the host's own microcode", "Genoa", 0xa10f11, 0x5b1600000000000c, good, day, "FAIL", []string{"the host can't forge the report", "AMD-SB-3019"}, "", 0},
		{"the same by the microcode", "Genoa", 0xa10f11, 0x531e00000000000c, good, day, "FAIL", []string{"AMD-SB-3019"}, "", 0},
		{"Milan-X has its own microcode", "Milan", 0xa00f12, 0x4e1f000000000004, good, day, "ok", []string{"Milan-X"}, "", 0},
		{"Milan with Milan-X's", "Milan", 0xa00f11, 0x4e1f000000000004, good, day, "FAIL", []string{"0x4e"}, "", 0},
		{"Turin's order", "Turin", 0xb00f21, 0x7600000008010101, good, day, "ok", []string{"SNP level 0x8 and microcode 0x76"}, "", 0},
		{"Turin read as Genoa would pass", "Turin", 0xb00f21, 0x7608000000010101, good, day, "warn", []string{"SNP level 0x0"}, "", 0},
		{"Turin Dense", "Turin", 0xb10f10, 0x6700000008010101, good, day, "ok", []string{"Turin Dense"}, "", 0},
		{"a stepping nobody listed", "Genoa", 0xa10f14, 0x011e00000000000c, good, day, "warn", []string{"microcode level NOT judged"}, "", 0},
		{"an old report", "Genoa", 0, 0x541600000000000a, good, day, "FAIL", []string{"AMD-SB-3019"}, "", 0},
		{"a chip nobody listed", "Venice", 0, 0xffff000000000000, good, day, "warn", []string{"NOT judged"}, "has the levels", 0},
		{"no line", "", 0xc00f11, 0xffff000000000000, good, day, "warn", []string{"NOT judged"}, "has the levels", 0},
		{"a tie half a year old", "Milan", 0xa00f11, 0xe11f000000000004, good, amdFixesAsOf.Add(amdFixesAge + time.Hour), "warn", []string{"a newer tie knows"}, "", 0},
		{"firmware brought up to date under the VM", "Milan", 0xa00f11, 0xe11f000000000004, good, day, "FAIL", []string{"the host can't forge the report", "0x16 and microcode 0xd5 for the time when it started this VM"}, "", 0xd516000000000004},
		{"the same, and nothing to forge with", "Milan", 0xa00f11, 0xe11f000000000004, good, day, "warn", []string{"0x1d and microcode 0xe1 for the time", "A new start of the VM can end that"}, "", 0xe11d000000000004},
		{"Turin's order at the start", "Turin", 0xb00f21, 0x7600000008010101, good, day, "warn", []string{"SNP level 0x7 and microcode 0x76 for the time"}, "", 0x7600000007010101},
		{"started with newer firmware than it reports", "Milan", 0xa00f11, 0xe11f000000000004, good, day, "ok", []string{"has the levels"}, "", 0xe220000000000004},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := &Result{}
			checkSNPFirmware(r, &spb.Report{ReportedTcb: c.tcb, LaunchTcb: cmp.Or(c.launch, c.tcb), PlatformInfo: c.info, Cpuid1EaxFms: c.fms}, c.line, c.at)
			var all []string
			for _, l := range r.Checks {
				if l.Status == c.status {
					all = append(all, l.What)
				}
			}
			text := strings.Join(all, "\n")
			for _, w := range c.want {
				if !strings.Contains(text, w) {
					t.Errorf("no %s line with %q: %+v", c.status, w, r.Checks)
				}
			}
			if c.not != "" && strings.Contains(text, c.not) {
				t.Errorf("%q in %q", c.not, text)
			}
			if r.OK() != (c.status != "FAIL") {
				t.Errorf("passed: %v", r.OK())
			}
		})
	}
}

// The recordings: what the real machines had.
func TestSNPFirmwareRecorded(t *testing.T) {
	for name, want := range map[string][2]string{
		"aws-snp":           {"ok", "SEV-SNP firmware has the levels"},
		"gcp-snp":           {"ok", "SEV-SNP firmware has the levels"},
		"azure-snp-receipt": {"warn", "SEV-SNP firmware is behind AMD's fixes: this Genoa chip"},
		"azure-bm":          {"warn", "SNP level 0x17 and microcode 0x54"},
	} {
		ev, nonce := load(t, name)
		r := Verify(ev, Expect{Nonce: nonce, Now: time.Date(2026, 12, 23, 6, 0, 0, 0, time.UTC)})
		hasCheck(t, r, want[0], want[1])
		hasCheck(t, r, "ok", "the levels in the report are the ones AMD's certificate for its key names")
	}
}

// A chip on old firmware signs a report that claims new levels. The key is genuine,
// and AMD's certificate says what it is for.
func TestSNPLevelsOfAnOldKey(t *testing.T) {
	nonce := []byte(strings.Repeat("n", 32))
	old := kds.TCBParts{BlSpl: 3, SnpSpl: 0x16, UcodeSpl: 0xd5}
	signer, roots := testSignerFor(t, old)
	for _, vlek := range []bool{false, true} {
		for _, c := range []struct {
			levels *kds.TCBParts
			want   string
		}{
			{nil, "the certificate is for 0x16 and 0xd5"},
			{&old, "the host can't forge the report"},
			{&kds.TCBParts{BlSpl: 4, SnpSpl: 0x16, UcodeSpl: 0xd5}, "AMD's certificate for its key names"}, // another boot loader
		} {
			d := must(attest.OpenSNP((&fakeSNP{signer: signer, vlek: vlek, certs: true, levels: c.levels}).quote, nil,
				attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact"}))
			ev := must(d.Evidence(nonce, nil))
			onlyFail(t, Verify(ev, Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()),
				SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}), c.want)
		}
	}
}

type amdTest struct {
	key  *rsa.PrivateKey
	c    *trust.ProductCerts
	root map[string][]*trust.AMDRootCerts
}

func newAMDTest(t *testing.T) *amdTest {
	t.Helper()
	a := &amdTest{key: must(rsa.GenerateKey(rand.Reader, 2048)), c: &trust.ProductCerts{}}
	cert := func(name string, serial int64) *x509.Certificate {
		tmpl := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: name}, SubjectKeyId: []byte{byte(serial)}, IsCA: true,
			BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign | x509.KeyUsageCRLSign, SignatureAlgorithm: x509.SHA384WithRSAPSS,
			NotBefore: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC), NotAfter: time.Date(2040, 1, 1, 0, 0, 0, 0, time.UTC)}
		parent := a.c.Ark
		if parent == nil {
			parent = tmpl
		}
		return must(x509.ParseCertificate(must(x509.CreateCertificate(rand.Reader, tmpl, parent, &a.key.PublicKey, a.key))))
	}
	a.c.Ark = cert("ARK-Milan", 1)
	a.c.Ask, a.c.Asvk = cert("SEV-Milan", 2), cert("SEV-VLEK-Milan", 3)
	a.root = map[string][]*trust.AMDRootCerts{"Milan": {{ProductLine: "Milan", ProductCerts: a.c}}}
	return a
}

func (a *amdTest) list(from, until time.Time, revoked ...int64) []byte {
	tmpl := &x509.RevocationList{Number: big.NewInt(1), ThisUpdate: from, NextUpdate: until, SignatureAlgorithm: x509.SHA384WithRSAPSS}
	for _, n := range revoked {
		tmpl.RevokedCertificateEntries = append(tmpl.RevokedCertificateEntries, x509.RevocationListEntry{SerialNumber: big.NewInt(n), RevocationTime: from})
	}
	return must(x509.CreateRevocationList(rand.Reader, tmpl, a.c.Ark, a.key))
}

func TestAMDRevocation(t *testing.T) {
	a, other := newAMDTest(t), newAMDTest(t)
	now := time.Date(2026, 12, 23, 12, 0, 0, 0, time.UTC)
	from, until := now.AddDate(0, -1, 0), now.AddDate(0, 5, 0)
	flipped := a.list(from, until)
	flipped[len(flipped)-1] ^= 1
	for _, c := range []struct {
		name string
		list []byte
		key  abi.ReportSigner
		line string
		want string // "": passes
	}{
		{"none revoked", a.list(from, until), abi.VcekReportSigner, "Milan", ""},
		{"another one revoked", a.list(from, until, 9), abi.VcekReportSigner, "Milan", ""},
		{"the chips' signer", a.list(from, until, 9, 2), abi.VcekReportSigner, "Milan", `"SEV-Milan" was REVOKED on 2026-11-23`},
		{"the clouds' signer", a.list(from, until, 3), abi.VlekReportSigner, "Milan", `"SEV-VLEK-Milan" was REVOKED`},
		{"the clouds' signer, a chip's key", a.list(from, until, 3), abi.VcekReportSigner, "Milan", ""},
		{"the root", a.list(from, until, 1), abi.VcekReportSigner, "Milan", `"ARK-Milan" was REVOKED`},
		{"somebody else's list", other.list(from, until), abi.VcekReportSigner, "Milan", "not signed by its root"},
		{"a flipped bit", flipped, abi.VcekReportSigner, "Milan", "not signed by its root"},
		{"ran out", a.list(from, now.Add(-time.Hour)), abi.VcekReportSigner, "Milan", "ran out on"},
		{"from tomorrow", a.list(now.AddDate(0, 0, 1), until), abi.VcekReportSigner, "Milan", "after the time of this check"},
		{"no list at all", []byte("<html>"), abi.VcekReportSigner, "Milan", "does not parse"},
		{"no root for the chip", a.list(from, until), abi.VcekReportSigner, "Genoa", "no root of AMD's"},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := &Result{}
			checkAMDRevocation(r, c.line, c.key, Expect{AMDRevocation: c.list, roots: a.root}, now)
			if c.want == "" {
				hasCheck(t, r, "ok", "not revoked by AMD")
				return
			}
			onlyFail(t, r, c.want)
		})
	}
	r := &Result{}
	checkAMDRevocation(r, "Milan", abi.VcekReportSigner, Expect{}, now)
	hasCheck(t, r, "warn", "not checked for revocation (--fetch-certs)")
}

type amdWeb struct {
	asked []string
	body  []byte
	err   error
}

func (w *amdWeb) Get(url string) ([]byte, error) {
	w.asked = append(w.asked, url)
	return w.body, w.err
}

func TestFetchAMDRevocation(t *testing.T) {
	defer func() { amdLists = map[string][]byte{} }()
	list := newAMDTest(t).list(time.Now(), time.Now().AddDate(0, 1, 0))
	for name, url := range map[string]string{
		"azure-bm": "https://kdsintf.amd.com/vcek/v1/Genoa/crl",
		"aws-snp":  "https://kdsintf.amd.com/vlek/v1/Milan/crl",
		"gcp-snp":  "https://kdsintf.amd.com/vcek/v1/Milan/crl",
	} {
		ev, _ := load(t, name)
		amdLists = map[string][]byte{}
		for _, bad := range []*amdWeb{{err: errors.New("429 Too Many Requests")}, {body: []byte("<html>")}} {
			if b, err := fetchAMDRevocation(ev, bad); err == nil || b != nil {
				t.Errorf("%s: %q, %v", name, b, err)
			}
		}
		w := &amdWeb{body: list}
		for range 2 { // the second answer is the first's
			if b, err := fetchAMDRevocation(ev, w); err != nil || string(b) != string(list) {
				t.Errorf("%s: %v", name, err)
			}
		}
		if len(w.asked) != 1 || w.asked[0] != url {
			t.Errorf("%s asked for %q, want %s once", name, w.asked, url)
		}
	}
	for _, name := range []string{"azure-tdx", "gcp-tdx", "nitrotpm"} {
		ev, _ := load(t, name)
		w := &amdWeb{body: list}
		if b, err := fetchAMDRevocation(ev, w); b != nil || err != nil || w.asked != nil {
			t.Errorf("%s: %v, asked for %q", name, err, w.asked)
		}
	}
}

// PCR 2 on Azure: the value TIE saw, one that it did not, one that is pinned.
func TestDrivers(t *testing.T) {
	seen := SeenDrivers
	defer func() { SeenDrivers = seen }()
	ev, nonce := load(t, "azure-bm")
	r := Verify(ev, bmExpect(t, nonce))
	hasCheck(t, r, "ok", "equal what TIE saw on Azure (westus, ")
	e := bmExpect(t, nonce)
	SeenDrivers = nil
	onlyFail(t, Verify(ev, e), "--pcr 2="+ev.PCRs["2"])
	SeenDrivers = []SeenMeasurement{{attest.PlatformAzureTDX, ev.PCRs["2"], "", ""}} // seen on the other platform
	onlyFail(t, Verify(ev, e), "neither pinned nor one TIE has seen")
	e.PCRs = map[int]string{2: ev.PCRs["2"]}
	if r := Verify(ev, e); !r.OK() {
		t.Errorf("%q", failedChecks(r))
	}
	SeenDrivers = seen
	e.PCRs = map[int]string{2: strings.Repeat("5a", 32)} // what the client asked for goes before the list
	onlyFail(t, Verify(ev, e), "PCR 2 equals the pinned value")

	r = &Result{}
	checkDrivers(r, attest.PlatformAzureSNP, ev.PCRs["2"], false, Expect{}) // beside the quote, not in it
	onlyFail(t, r, "quote covers PCR 2")
	r = &Result{}
	checkDrivers(r, attest.PlatformNitroTPM, "00", true, Expect{})
	hasCheck(t, r, "warn", "PCR 2 not pinned")
}

// docs/ATTESTATION.md has both lists as they are here.
func TestSeenDriversDocs(t *testing.T) {
	doc := string(must(os.ReadFile("../../../../docs/ATTESTATION.md")))
	var table strings.Builder
	for _, s := range SeenDrivers {
		table.WriteString("| `" + s.Platform + "` | `" + s.Value + "` | " + s.Where + " | " + s.When + " |\n")
	}
	if !strings.Contains(doc, "|---|---|---|---|\n"+table.String()+"\n") {
		t.Errorf("docs/ATTESTATION.md does not have this table:\n%s", table.String())
	}
	if !strings.Contains(doc, "as of "+amdFixesAsOf.Format("January 2, 2006")) {
		t.Errorf("docs/ATTESTATION.md does not give the day of AMD's levels, %s", amdFixesAsOf.Format("January 2, 2006"))
	}
	for _, f := range amdFixes {
		if !strings.Contains(doc, f.bulletin) {
			t.Errorf("docs/ATTESTATION.md does not name %s", f.bulletin)
		}
	}
}
