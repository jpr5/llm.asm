//go:build !nocvm

package attest

import (
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2"
)

var write = flag.Bool("write", false, "write tpmlock.inc")

// lockInclude is x86/baremetal/platform/tpmlock.inc.
func lockInclude() string {
	var s strings.Builder
	s.WriteString("; generated from server/internal/attest/tpmlock.go; do not edit (go test -run TestLockInclude -args -write, in server/internal/attest)\n")
	for _, d := range []struct {
		name  string
		value int
	}{{"PROPERTY", lockProperty}, {"ANSWER", lockAnswer}, {"NAME", lockName}, {"VALUE", lockValue}, {"IS", lockIs}, {"MASK", lockMask}} {
		fmt.Fprintf(&s, "%%define LOCK_%s 0x%X\n", d.name, d.value)
	}
	s.WriteString("section .rodata\n")
	for _, c := range []command{lockAsk, lockEnd} {
		fmt.Fprintf(&s, "%%define %s_TAG 0x%X\n%%define %s_CODE 0x%X\n%%define %s_LEN %d\n%s: db ", c.name, c.tag, c.name, uint32(c.code), c.name, len(c.body), strings.ToLower(c.name))
		for i, b := range c.body {
			if i > 0 {
				s.WriteString(", ")
			}
			fmt.Fprint(&s, b)
		}
		s.WriteString("\n")
	}
	fmt.Fprintf(&s, "lock_ended: db %q, 0\nlock_kept: db %q, 0\n", lockEnded, lockKept)
	return s.String()
}

func TestLockInclude(t *testing.T) {
	const file = "../../../x86/baremetal/platform/tpmlock.inc"
	if *write {
		if err := os.WriteFile(file, []byte(lockInclude()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if b, err := os.ReadFile(file); err != nil || string(b) != lockInclude() {
		t.Errorf("%s isn't what tpmlock.go says (its first line says how to write it): %v", file, err)
	}
}

// lockedTPM says that it is locked, and whether there is a password for ending that.
type lockedTPM struct {
	value uint32
	sent  []tpm2.TPMCC
}

func (l *lockedTPM) Send(b []byte) ([]byte, error) {
	c := tpm2.TPMCC(binary.BigEndian.Uint32(b[6:]))
	l.sent = append(l.sent, c)
	if c != tpm2.TPMCCGetCapability {
		return append([]byte{0x80, 2}, words(10, 0)...), nil
	}
	return append(append([]byte{0x80, 1}, words(27, 0)...), append([]byte{0}, words(6, 1, 0x200, l.value)...)...), nil
}

// A lock that somebody has a password for isn't touched: a wrong one would lock that password, too. (The TPM's own lock and
// its end: TestSimGoogle.)
func TestLockWithAPassword(t *testing.T) {
	for value, want := range map[uint32]struct {
		sent int
		err  string
	}{0x400: {1, ""}, 0x404: {1, ""}, 0x600: {2, ""}, 0x604: {1, "set a password"}} {
		l := &lockedTPM{value: value}
		err := unlock(l)
		if len(l.sent) != want.sent || (err == nil) != (want.err == "") || err != nil && !strings.Contains(err.Error(), want.err) {
			t.Errorf("%#x: %v, %v", value, l.sent, err)
		}
	}
}
