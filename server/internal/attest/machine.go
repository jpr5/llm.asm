package attest

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"

	"llm-asm/server/internal/once"
)

// Whose machine it is. The hardware says what a machine runs and not which machine
// it is, so somebody on the network with a confidential VM of their own could answer
// in place of the one a user has started. Where the evidence names no machine, this
// does: whoever starts the machine gives it a random secret, and the server measures
// MachineBinding of the secret and of its TLS key. Evidence shows the binding to
// anybody, and it helps nobody: for another key it takes the secret, and the key
// itself is in the machine.

// MachineEvent is the name of that measurement.
const MachineEvent = "machine"

// MachineSecretSize: too long to be guessed from the binding, which is public.
const MachineSecretSize = 32

// MachineBinding is HMAC-SHA256(secret, "tie-start-binding/1" || tlsKey), tlsKey the
// 32 bytes of TLSKeyDigest.
func MachineBinding(secret, tlsKey []byte) []byte {
	h := hmac.New(sha256.New, secret)
	h.Write([]byte("tie-start-binding/1"))
	h.Write(tlsKey)
	return h.Sum(nil)
}

// NewMachineSecret makes one, in hex.
func NewMachineSecret() (string, error) {
	b := make([]byte, MachineSecretSize)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

// ReadMachineSecret reads the secret from its file, 64 hex digits, or from the
// server.json that tie start keeps. No error quotes what is in the file.
func ReadMachineSecret(file string) ([]byte, error) {
	b, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	s := strings.TrimSpace(string(b))
	if strings.HasPrefix(s, "{") {
		var kept struct {
			Secret string `json:"machine_secret"`
		}
		if once.Unmarshal(b, &kept) != nil || kept.Secret == "" {
			return nil, errors.New(file + ": there is no machine_secret in it (a server started by an earlier tie?)")
		}
		s = kept.Secret
	}
	secret, err := hex.DecodeString(s)
	if err != nil || len(secret) != MachineSecretSize {
		return nil, fmt.Errorf("%s: a machine's secret is %d hex digits", file, 2*MachineSecretSize)
	}
	return secret, nil
}
