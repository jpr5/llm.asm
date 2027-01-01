//go:build !nocvm

package attest

// A TPM's lock. A key without noDA, as Google's is, counts each start after a
// hard stop as a wrong password, and after three the TPM signs nothing for a
// while. Whoever has the TPM may end that, unless somebody has set a password
// for it: then the TPM is left as it is.
//
// The image without an operating system does the same (tpm_unlock in
// x86/baremetal/platform/google.asm). What both need is here;
// tpmlock.inc has it for the image, written and checked by TestLockInclude.

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"
)

const (
	lockProperty = 0x200         // TPM_PT_PERMANENT
	lockAnswer   = 27            // the answer's length, with one property,
	lockName     = 19            // which one it is
	lockValue    = 23            // and its value
	lockIs       = 1 << 9        // inLockout
	lockMask     = lockIs | 1<<2 // and lockoutAuthSet: a password for ending it
	lockEnded    = "the TPM had locked itself (hard stops, or wrong passwords): DictionaryAttackLockReset"
	lockKept     = "the TPM has locked itself (hard stops, or wrong passwords), and somebody has set a password for ending that"
)

// a TPM command: its tag, its code and what comes after them
type command struct {
	name string
	tag  uint16
	code tpm2.TPMCC
	body []byte
}

var (
	lockAsk = command{"LOCK_ASK", 0x8001, tpm2.TPMCCGetCapability, words(uint32(tpm2.TPMCapTPMProperties), lockProperty, 1)}
	// the lockout hierarchy, and a session of 9 bytes with an empty password
	lockEnd = command{"LOCK_END", 0x8002, tpm2.TPMCCDictionaryAttackLockReset, append(words(uint32(tpm2.TPMRHLockout), 9, uint32(tpm2.TPMRSPW)), 0, 0, 0, 0, 0)}
)

func words(w ...uint32) (b []byte) {
	for _, x := range w {
		b = binary.BigEndian.AppendUint32(b, x)
	}
	return b
}

func (c command) send(t transport.TPM) ([]byte, error) {
	b := binary.BigEndian.AppendUint16(nil, c.tag)
	b = append(append(b, words(uint32(10+len(c.body)), uint32(c.code))...), c.body...)
	r, err := t.Send(b)
	if err != nil {
		return nil, err
	}
	if len(r) < 10 {
		return nil, errors.New("a short answer")
	}
	if rc := binary.BigEndian.Uint32(r[6:]); rc != 0 {
		return nil, tpm2.TPMRC(rc)
	}
	return r, nil
}

// unlock ends the lock, if there is one and it may.
func unlock(t transport.TPM) error {
	r, err := lockAsk.send(t)
	if err != nil {
		return fmt.Errorf("ask the TPM for its lock: %v", err)
	}
	if len(r) != lockAnswer || binary.BigEndian.Uint32(r[lockName:]) != lockProperty {
		return nil
	}
	switch binary.BigEndian.Uint32(r[lockValue:]) & lockMask {
	case lockIs:
		if _, err := lockEnd.send(t); err != nil {
			return fmt.Errorf("%s: %v", lockEnded, err)
		}
	case lockMask:
		return errors.New(lockKept)
	}
	return nil
}
