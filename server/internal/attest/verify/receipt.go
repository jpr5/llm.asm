package verify

// A signed replay receipt against the evidence of the server start that made
// it (docs/RECEIPTS.md, "Signed receipts"), offline: the server may be gone.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"llm-asm/server/internal/attest"
)

// VerifyReceipt checks the evidence (Verify, against whatever nonce it was
// made for), then the receipt against it. raw is the receipt or the answer
// that carried it; request, when given, the request body as sent.
//
// The nonce needs no check here: it shows that evidence is fresh, and what a
// receipt needs from the evidence does not age. The key was made at the start
// the evidence is from and measured with the model; evidence of that start
// ties the two together whenever it was asked for.
func VerifyReceipt(raw, request []byte, ev *attest.Evidence, exp Expect) *Result {
	exp.AnyNonce = true
	r := Verify(ev, exp)

	signed, sig, err := attest.SplitReceipt(raw)
	if !r.add(err == nil, "receipt: signed%s", errSuffix(err)) {
		return r
	}
	err = sig.Verify(signed)
	if !r.add(err == nil, "receipt: the signature is its key's%s", errSuffix(err)) {
		return r
	}
	events := map[string]string{}
	for _, e := range ev.Events {
		events[e.Name] = e.SHA256
	}
	key := hex.EncodeToString(sig.KeyDigest())
	switch want := events[attest.ReceiptEvent]; {
	case want == "":
		r.add(false, "receipt: the evidence names no receipt key (a server from before signed receipts, or a bare-metal image)")
	case want != key:
		r.add(false, "receipt: its key %s is not the evidence's %s: the evidence is of another server or another start", short(key), short(want))
	default:
		r.add(true, "receipt: its key %s is the one the attested server measured at start", short(key))
	}

	// the facts, from the bytes the signature covers
	var f struct {
		Model struct {
			SHA256 string `json:"sha256"`
			PLE    string `json:"ple_sha256"`
		} `json:"model"`
		Engine struct {
			Version string `json:"version"`
			Commit  string `json:"commit"`
		} `json:"engine"`
		Input struct {
			SHA256 string `json:"sha256"`
		} `json:"input"`
		Output struct {
			SHA256 string `json:"sha256"`
			Tokens uint64 `json:"tokens"`
		} `json:"output"`
	}
	if !r.add(json.Unmarshal(signed, &f) == nil, "receipt: parses") {
		return r
	}
	r.add(f.Model.SHA256 != "" && f.Model.SHA256 == events["model"],
		"receipt: its model %s is the measured model %s", short(f.Model.SHA256), short(events["model"]))
	if f.Model.PLE != "" || events["ple"] != "" {
		r.add(f.Model.PLE == events["ple"], "receipt: its PLE table %s is the measured one %s", short(f.Model.PLE), short(events["ple"]))
	}
	var m struct {
		Engine struct{ Version, Revision string }
	}
	man := exp.Manifest // what the evidence serves is not looked at when one is given
	if man == nil {
		man = ev.Build
	}
	ms := sha256.Sum256(man)
	if hex.EncodeToString(ms[:]) != events["manifest"] || json.Unmarshal(man, &m) != nil || m.Engine.Version == "" || m.Engine.Revision == "" {
		r.note("warn", "receipt: its engine %q, commit %q, NOT compared: no measured manifest that names one", f.Engine.Version, short(f.Engine.Commit))
	} else {
		r.add(f.Engine.Version == m.Engine.Version && f.Engine.Commit == m.Engine.Revision,
			"receipt: its engine %s, commit %s, is the measured manifest's %s, %s",
			f.Engine.Version, short(f.Engine.Commit), m.Engine.Version, short(m.Engine.Revision))
	}
	if request != nil {
		h := sha256.Sum256(request)
		r.add(f.Input.SHA256 == hex.EncodeToString(h[:]), "receipt: made for the given request, byte for byte")
	} else {
		r.note("info", "receipt: made for the request with sha256 %s", f.Input.SHA256)
	}
	r.note("info", "receipt: %d output tokens, sha256 %s (that the text you hold is these tokens: tie replay)", f.Output.Tokens, f.Output.SHA256)
	return r
}
