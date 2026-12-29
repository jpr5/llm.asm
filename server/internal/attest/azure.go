package attest

// Azure confidential VMs (AMD SEV-SNP and Intel TDX): the paravisor (HCL)
// runs inside the trust boundary, below the guest OS (at VMPL0; on TDX as the
// TD's first level), owns the vTPM and publishes an HCL report in vTPM NV
// index 0x01400001. The report holds the hardware's report (AMD's SNP
// attestation report, or a TD report) and a JSON "runtime data" document;
// the hardware report's REPORT_DATA starts with the SHA-256 of that JSON,
// and the JSON lists the vTPM's attestation key (HCLAkPub). So the CPU
// vendor's signature covers the key that signs TPM quotes. An SNP report is
// signed as it is. A TD report is not: only the machine it was made on can
// check it, so the server has the Azure host's quoting enclave turn it into a
// TD quote, which Intel's certificates cover (FetchAzureTDQuote).

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Platform.Type of the two kinds of Azure confidential VM.
const (
	PlatformAzureSNP = "azure-sev-snp"
	PlatformAzureTDX = "azure-tdx"
)

const (
	hclSignature    = 0x414c4348 // "HCLA", little-endian
	hclHeaderSize   = 32
	hclHWReportSize = 1184 // SEV-SNP report (0x4A0); a TD report is padded to it
	hclTDReportSize = 1024 // TDREPORT_STRUCT
	hclReqDataHdr   = 20   // data size, version, report type, hash type, variable data size

	// HCLReportTypeSNP is the IGVM request data's report type for SEV-SNP.
	HCLReportTypeSNP = 2
	// HCLReportTypeTDX for Intel TDX.
	HCLReportTypeTDX = 4
	// HCLHashSHA256 is the hash type when REPORT_DATA holds SHA-256(runtime data).
	HCLHashSHA256 = 1
)

// HCLReport is a parsed HCL report.
type HCLReport struct {
	HWReport    []byte // 1184 bytes: the SNP report, or a TD report and zeros
	ReportType  uint32
	HashType    uint32
	RuntimeData []byte // JSON
}

// ParseHCLReport splits an HCL report into its parts, checking every size
// against the buffer.
func ParseHCLReport(b []byte) (*HCLReport, error) {
	if len(b) < hclHeaderSize+hclHWReportSize+hclReqDataHdr {
		return nil, fmt.Errorf("HCL report: %d bytes, too short", len(b))
	}
	if binary.LittleEndian.Uint32(b[0:4]) != hclSignature {
		return nil, errors.New("HCL report: no HCLA signature")
	}
	r := &HCLReport{HWReport: b[hclHeaderSize : hclHeaderSize+hclHWReportSize]}
	rd := b[hclHeaderSize+hclHWReportSize:]
	r.ReportType = binary.LittleEndian.Uint32(rd[8:12])
	r.HashType = binary.LittleEndian.Uint32(rd[12:16])
	n := binary.LittleEndian.Uint32(rd[16:20])
	if uint64(n) > uint64(len(rd)-hclReqDataHdr) {
		return nil, fmt.Errorf("HCL report: runtime data of %d bytes, %d left", n, len(rd)-hclReqDataHdr)
	}
	r.RuntimeData = rd[hclReqDataHdr : hclReqDataHdr+int(n)]
	return r, nil
}

// platform is the Platform.Type of the machine that made the report.
func (r *HCLReport) platform() (string, error) {
	switch r.ReportType {
	case HCLReportTypeSNP:
		return PlatformAzureSNP, nil
	case HCLReportTypeTDX:
		return PlatformAzureTDX, nil
	}
	return "", fmt.Errorf("HCL report: hardware report of type %d, want %d (SEV-SNP) or %d (TDX)", r.ReportType, HCLReportTypeSNP, HCLReportTypeTDX)
}

// RuntimeData is the part of the HCL runtime JSON the verifier reads.
type RuntimeData struct {
	Keys []struct {
		Kid string `json:"kid"`
		Kty string `json:"kty"`
		N   string `json:"n"`
		E   string `json:"e"`
	} `json:"keys"`
	VMConfiguration map[string]any `json:"vm-configuration"`
	UserData        string         `json:"user-data"`
}

// ThimURL is the Azure host's endpoint for the chip's VCEK and its chain,
// reachable only from inside the VM.
const ThimURL = "http://169.254.169.254/metadata/THIM/amd/certification"

// TDQuoteURL is the Azure host's endpoint that turns this VM's TD report into
// a TD quote, reachable only from inside the VM.
const TDQuoteURL = "http://169.254.169.254/acc/tdquote"

// FetchAzureCerts asks the Azure host for the VCEK and chain (PEM).
func FetchAzureCerts(ctx context.Context) (vcek, chain string, err error) {
	var v struct {
		VcekCert         string `json:"vcekCert"`
		CertificateChain string `json:"certificateChain"`
	}
	if err := askHost(ctx, http.MethodGet, ThimURL, nil, &v); err != nil {
		return "", "", err
	}
	return v.VcekCert, v.CertificateChain, nil
}

// FetchAzureTDQuote has the Azure host's quoting enclave sign a TD report.
func FetchAzureTDQuote(ctx context.Context, tdReport []byte) ([]byte, error) {
	return fetchTDQuote(ctx, TDQuoteURL, tdReport)
}

func fetchTDQuote(ctx context.Context, url string, tdReport []byte) ([]byte, error) {
	body, err := json.Marshal(map[string]string{"report": base64.RawURLEncoding.EncodeToString(tdReport)})
	if err != nil {
		return nil, err
	}
	var v struct {
		Quote string `json:"quote"`
	}
	if err := askHost(ctx, http.MethodPost, url, body, &v); err != nil {
		return nil, err
	}
	q, err := base64.RawURLEncoding.DecodeString(strings.TrimRight(v.Quote, "="))
	if err != nil {
		return nil, fmt.Errorf("%s: quote: %v", url, err)
	}
	return q, nil
}

// askHost makes one request to the Azure host's metadata service; answer is
// the JSON it gives.
func askHost(ctx context.Context, method, url string, body []byte, answer any) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Metadata", "true")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	// (the host itself: no proxy, and it sends nobody elsewhere)
	c := http.Client{Transport: &http.Transport{Proxy: nil, DisableKeepAlives: true},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := c.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", url, resp.Status)
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(answer)
}

// azureReport reads the HCL report. userData, when not nil, is what was
// written to NV 0x01400002 for it: the paravisor makes a new report when the
// index is read, but not within two seconds or so of the last one, so an
// older one is read again until it is there. If it never is, the last one is
// returned and the verifier says that it is not fresh.
func (d *Device) azureReport(userData []byte) ([]byte, *HCLReport, error) {
	for try := 0; ; try++ {
		raw, err := nvRead(d.t, AzureReportIndex)
		if err != nil {
			return nil, nil, fmt.Errorf("HCL report: %v", err)
		}
		h, err := ParseHCLReport(raw)
		if err != nil {
			return nil, nil, err
		}
		var rt RuntimeData
		if userData == nil || try == 8 || (json.Unmarshal(h.RuntimeData, &rt) == nil && strings.EqualFold(rt.UserData, hex.EncodeToString(userData))) {
			return raw, h, nil
		}
		time.Sleep(500 * time.Millisecond)
	}
}

// openAzure finds out which kind of Azure VM this is, and on SEV-SNP gets the
// chip's certificates, on TDX checks that the host gives quotes.
func (d *Device) openAzure() error {
	_, h, err := d.azureReport(nil)
	if err != nil {
		return err
	}
	if d.azure, err = h.platform(); err != nil {
		return err
	}
	if d.azure == PlatformAzureTDX {
		_, err := d.azureTDQuote(h)
		return err
	}
	if d.opt.PlatformCerts != nil {
		d.vcek, d.chain, _ = d.opt.PlatformCerts()
	}
	return nil
}

func (d *Device) azureTDQuote(h *HCLReport) ([]byte, error) {
	if d.opt.TDQuote == nil {
		return nil, errors.New("TD quote: no quoting service")
	}
	q, err := d.opt.TDQuote(h.HWReport[:hclTDReportSize])
	if err != nil {
		return nil, fmt.Errorf("TD quote: %v", err)
	}
	want := sha256.Sum256(h.RuntimeData)
	return q, checkTDQuote(q, want[:])
}

// azurePlatform is the platform report for a nonce.
func (d *Device) azurePlatform(nonce []byte) (*Platform, error) {
	p := &Platform{Type: d.azure, VCEK: d.vcek, Chain: d.chain}
	user := UserData(nonce)
	if err := nvWrite(d.t, AzureUserDataIndex, user); err == nil {
		p.UserData = hex.EncodeToString(user)
	} else {
		p.UserDataError, user = err.Error(), nil
	}
	raw, h, err := d.azureReport(user)
	if err != nil {
		return nil, err
	}
	p.HCLReport = raw
	if d.azure == PlatformAzureTDX {
		if p.TDQuote, err = d.azureTDQuote(h); err != nil {
			return nil, err
		}
	}
	return p, nil
}
