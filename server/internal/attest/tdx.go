package attest

// Intel TDX guests that ask the TDX module for their quote themselves (Google
// Cloud C3 and C4 Confidential VMs). As on sev-snp the VM's vTPM is the hypervisor's,
// so the quote carries the measurements: REPORT_DATA = SHA-256(nonce) || the
// events replayed from 32 zero bytes (SNPReportData, the same 64 bytes). The
// kernel's tdx_guest driver has the host's quoting enclave sign the report and
// hands the quote out through configfs-tsm (Linux 6.7 and later,
// Documentation/ABI/testing/configfs-tsm-report). The quote brings its own
// certificates, so nothing is fetched here.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/google/go-configfs-tsm/configfs/configfsi"
	"github.com/google/go-configfs-tsm/report"
)

// PlatformTDX is Platform.Type of a TD quote with the measurements in it.
const PlatformTDX = "tdx"

// TDXGuest gets a TD quote for 64 bytes of report data.
type TDXGuest func(reportData [64]byte) ([]byte, error)

// tdxProvider is what configfs-tsm's provider attribute says in a TD.
const tdxProvider = "tdx_guest"

// TSMQuotes asks configfs-tsm for quotes, each through a report entry of its
// own that is removed again: the caller must be allowed to make directories
// in /sys/kernel/config/tsm/report. An error: not a TDX guest, or no driver.
func TSMQuotes(c configfsi.Client) (TDXGuest, error) {
	r, err := report.CreateOpenReport(c)
	if err != nil {
		return nil, err
	}
	err = checkProvider(r)
	if err := errors.Join(err, r.Destroy()); err != nil {
		return nil, err
	}
	return func(rd [64]byte) ([]byte, error) {
		resp, err := report.Get(c, &report.Request{InBlob: rd[:]})
		if err != nil {
			return nil, err
		}
		return resp.OutBlob, nil
	}, nil
}

// TSMEntryQuotes asks through one report entry made beforehand (mkdir in
// /sys/kernel/config/tsm/report) and found at dir, which is how a container
// that may not write to configfs gets quotes: the entry is mounted into it.
// The entry's generation counter shows if anything else wrote to it meanwhile;
// that is an error.
func TSMEntryQuotes(dir string) (TDXGuest, error) { return entryQuotes(tsmEntry(dir)) }

const entryPath = configfsi.TsmPrefix + "/report/tie"

func entryQuotes(c configfsi.Client) (TDXGuest, error) {
	r, err := report.UnsafeWrap(c, entryPath)
	if err != nil {
		return nil, err
	}
	if err := checkProvider(r); err != nil {
		return nil, err
	}
	return func(rd [64]byte) ([]byte, error) {
		r, err := report.UnsafeWrap(c, entryPath) // reads the generation it is at
		if err != nil {
			return nil, err
		}
		r.InBlob = rd[:]
		resp, err := r.Get()
		if err != nil {
			return nil, err
		}
		return resp.OutBlob, nil
	}, nil
}

func checkProvider(r *report.OpenReport) error {
	p, err := r.ReadOption("provider")
	if err != nil {
		return err
	}
	if s := strings.TrimSpace(string(p)); s != tdxProvider {
		return fmt.Errorf("configfs-tsm reports are from %q, not %q", s, tdxProvider)
	}
	return nil
}

// tsmEntry is a configfsi.Client whose one report entry is the directory.
type tsmEntry string

func (d tsmEntry) file(name string) string { return filepath.Join(string(d), filepath.Base(name)) }

func (d tsmEntry) ReadFile(name string) ([]byte, error) { return os.ReadFile(d.file(name)) }

func (d tsmEntry) WriteFile(name string, b []byte) error {
	f, err := os.OpenFile(d.file(name), os.O_WRONLY, 0)
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	return errors.Join(err, f.Close()) // configfs takes a binary attribute's bytes at close
}

func (d tsmEntry) RemoveAll(string) error                   { return nil } // not ours to remove
func (d tsmEntry) MkdirTemp(string, string) (string, error) { return "", errors.ErrUnsupported }
func (d tsmEntry) ReadDir(string) ([]os.DirEntry, error)    { return nil, errors.ErrUnsupported }

// tdxQuoteReportData finds REPORT_DATA in a quote, or says why it is not a TD
// quote. Layout (Intel TDX DCAP Quoting Library API): a 48-byte
// header (version, key type, TEE type 0x81), in version 5 also the body's type
// and size (6 bytes), then the TD report body, REPORT_DATA at 520.
func tdxQuoteReportData(q []byte) ([]byte, error) {
	if len(q) < 8 {
		return nil, errors.New("short")
	}
	body := 48
	switch v := binary.LittleEndian.Uint16(q); v {
	case 4:
	case 5:
		body += 6
	default:
		return nil, fmt.Errorf("quote version %d, want 4 or 5", v)
	}
	if tee := binary.LittleEndian.Uint32(q[4:]); tee != 0x81 {
		return nil, fmt.Errorf("TEE type %#x, want 0x81 (TDX)", tee)
	}
	if len(q) < body+584 {
		return nil, errors.New("short")
	}
	return q[body+520 : body+584], nil
}

// OpenTDX measures opt.Files and checks the guest gives quotes. opt.PCR is
// ignored, as in OpenSNP.
func OpenTDX(guest TDXGuest, opt Options) (*Device, error) {
	d := &Device{opt: opt, tdx: guest}
	d.opt.PCR = 0
	if _, err := d.measure(); err != nil {
		return nil, err
	}
	d.base = make([]byte, sha256.Size)
	v, err := Replay(d.base, d.events)
	if err != nil {
		return nil, err
	}
	d.value = v
	if _, err := d.tdxQuote(nil); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *Device) tdxQuote(nonce []byte) ([]byte, error) {
	want := SNPReportData(nonce, d.value)
	q, err := d.tdx(want)
	if err != nil {
		return nil, fmt.Errorf("TD quote: %v", err)
	}
	return q, checkTDQuote(q, want[:])
}

// checkTDQuote: q is a TD quote whose REPORT_DATA starts with want.
func checkTDQuote(q, want []byte) error {
	got, err := tdxQuoteReportData(q)
	if err != nil {
		return fmt.Errorf("TD quote: %v", err)
	}
	if !bytes.HasPrefix(got, want) {
		return errors.New("TD quote: made for other report data")
	}
	return nil
}

func (d *Device) tdxEvidence(nonce, build []byte) (*Evidence, error) {
	q, err := d.tdxQuote(nonce)
	if err != nil {
		return nil, err
	}
	ev := &Evidence{
		Schema: Schema, Nonce: hex.EncodeToString(nonce), Arch: d.opt.Arch, Mode: d.opt.Mode,
		PCRBase: hex.EncodeToString(d.base), Events: d.Events(),
		Platform: &Platform{Type: PlatformTDX, TDQuote: q},
	}
	if len(build) > 0 {
		ev.Build = build
	}
	return ev, nil
}
