//go:build nocvm

package attest

// The server of an ARM64 image (-tags attest,nocvm; the Dockerfile sets both): there NitroTPM
// is the only evidence there is. SEV-SNP and TDX are x86-64's, Azure's and Google's virtual
// TPMs count only with them, so none of their code is in it: snp.go, tdx.go, azure.go,
// google.go. No Device of theirs is ever opened, so nothing here is called.

import "errors"

type (
	snpState    struct{}
	googleState struct{}
	TDXGuest    func(reportData [64]byte) ([]byte, error)
)

var (
	errNoCVM   = errors.New("evidence of an x86-64 machine")
	GooglePCRs []int
)

func (d *Device) snpEvidence(nonce, signed, build []byte) (*Evidence, error) { return nil, errNoCVM }
func (d *Device) tdxEvidence(nonce, signed, build []byte) (*Evidence, error) { return nil, errNoCVM }
func (d *Device) azurePlatform(nonce []byte) (*Platform, error)              { return nil, errNoCVM }
func (d *Device) googleEvidence(*Evidence)                                   {}
func (d *Device) openAzure() error                                           { return errNoCVM }
