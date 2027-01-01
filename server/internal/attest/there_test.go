package attest

import (
	"encoding/binary"
	"errors"
	"testing"

	"github.com/google/go-tpm/tpm2"
)

// answers is a TPM that has the same answer for every command: a response code, or an error of the line to it.
type answers struct {
	rc       uint32
	err      error
	commands map[uint32]int
}

func (a *answers) Send(command []byte) ([]byte, error) {
	a.commands[binary.BigEndian.Uint32(command[6:])]++
	out := binary.BigEndian.AppendUint32([]byte{0x80, 0x01, 0, 0, 0, 10}, a.rc)
	return out, a.err
}
func (a *answers) Close() error { return nil }

// Only "there is no such handle" means that a TPM lacks Azure's key, a report or an index; any other error is one.
func TestTPMErrorIsNoNo(t *testing.T) {
	const noHandle, defineSpace = 0x18B, 0x12A
	for _, c := range []struct {
		name string
		rc   uint32
		err  error
		no   bool
	}{{"no such handle", noHandle, nil, true}, {"a failure", 0x101, nil, false}, {"a lockout", 0x921, nil, false}, {"no answer", 0, errors.New("the line is cut"), false}} {
		tpm := &answers{c.rc, c.err, map[uint32]int{}}
		if has, err := HasAzureKey(tpm); has || (err == nil) != c.no {
			t.Errorf("%s: Azure's key: %v, %v", c.name, has, err)
		}
		if has, err := hasIndex(tpm, AzureReportIndex); has || (err == nil) != c.no {
			t.Errorf("%s: the report: %v, %v", c.name, has, err)
		}
		if err := nvWrite(tpm, AzureUserDataIndex, make([]byte, 64)); err == nil || (tpm.commands[defineSpace] > 0) != c.no {
			t.Errorf("%s: the index for user data: made anew %d times, %v", c.name, tpm.commands[defineSpace], err)
		}
		d := &Device{t: tpm, opt: Options{AllowNoAzure: true}}
		if err := d.openAK(); err == nil || (tpm.commands[uint32(tpm2.TPMCCCreatePrimary)] > 0) != c.no {
			t.Errorf("%s: a key of our own in place of Azure's: made %d times, %v", c.name, tpm.commands[uint32(tpm2.TPMCCCreatePrimary)], err)
		}
	}
}
