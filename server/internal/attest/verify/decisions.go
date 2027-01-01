package verify

// The answer of /v1/decide against its receipt (docs/RECEIPTS.md, "Decisions").

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"llm-asm/server/internal/once"
)

// Decisions is what a receipt says of an answer's decisions: how many there are, and the SHA-256 of the
// answer's "decisions", as the server wrote it, without blanks and without the "ms" of each.
type Decisions struct {
	N      int
	SHA256 string
}

// ReadDecisions takes them from a whole answer; nil: there are none in it (a receipt on its own).
func ReadDecisions(answer []byte) (*Decisions, error) {
	top, err := once.Members(answer)
	if err != nil || top["spec"] != nil {
		return nil, err
	}
	if err := lacks(top, "choices", "decisions"); err != nil {
		return nil, err
	}
	for k := range top { // Go's programs read "Decisions" as decisions
		if k != "decisions" && strings.EqualFold(k, "decisions") {
			return nil, fmt.Errorf("it is under %q, and not under decisions", k)
		}
	}
	if top["decisions"] == nil {
		return nil, nil
	}
	var b bytes.Buffer
	var list []json.RawMessage
	if json.Compact(&b, top["decisions"]) != nil || json.Unmarshal(b.Bytes(), &list) != nil {
		return nil, errors.New("its decisions are no list")
	}
	out := []byte{'['}
	for i, d := range list {
		if i > 0 {
			out = append(out, ',')
		}
		if out, err = withoutTime(out, d); err != nil {
			return nil, err
		}
	}
	h := sha256.Sum256(append(out, ']'))
	return &Decisions{len(list), hex.EncodeToString(h[:])}, nil
}

// lacks: an answer of one route can't have what the other route's is made of, whether its own part is there or not: the receipt
// would seem to be for that.
func lacks(top map[string]json.RawMessage, other, own string) error {
	for k := range top {
		if strings.EqualFold(k, other) {
			return fmt.Errorf("it has %q, which a receipt for %s does not cover", k, own)
		}
	}
	return nil
}

// withoutTime appends a decision's bytes but for its "ms", a number.
func withoutTime(out []byte, d json.RawMessage) ([]byte, error) {
	if _, err := once.Members(d); err != nil { // each name once
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(d))
	dec.Token() // {
	out = append(out, '{')
	first := true
	for dec.More() {
		from := dec.InputOffset()
		name, _ := dec.Token()
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		if name == "ms" {
			if v[0] != '-' && (v[0] < '0' || v[0] > '9') {
				return nil, errors.New("a decision's ms is no number")
			}
			continue
		}
		if !first {
			out = append(out, ',')
		}
		first = false
		out = append(out, bytes.TrimPrefix(d[from:dec.InputOffset()], []byte(","))...)
	}
	return append(out, '}'), nil
}

// checkDecisions is checkFacts for what a receipt of /v1/decide says of its answer.
func checkDecisions(r *Result, raw []byte, want Decisions) {
	r.note("info", "receipt: %d decisions, sha256 %s", want.N, want.SHA256)
	have, err := ReadDecisions(raw)
	switch {
	case err != nil:
		r.add(false, "receipt: the answer's decisions: %v", err)
	case have == nil:
		r.note("info", "receipt: there are no decisions here to compare it with")
	default:
		r.add(*have == want, "receipt: the answer's decisions, with every number in them, are the ones it was made for")
		r.note("info", "receipt: what else stands in the answer (its id, model name, times and token counts) is NOT covered: the receipt has its own")
	}
}
