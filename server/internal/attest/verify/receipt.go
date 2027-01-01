package verify

// A replay receipt against the evidence of the server that made it
// (docs/RECEIPTS.md, "Signed receipts"), offline: the server may be gone.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/steer"
)

// VerifyReceipt checks the evidence (Verify, against exp.Nonce, or when there is
// none against whatever nonce it was made for), then the receipt against it.
// raw is the receipt or the answer that carried it; request, when given, the
// request body as sent.
//
// A receipt is tied to its server in one of two ways. A container signs it with a
// key that its evidence names. The no-OS image has no key: its evidence is made for the
// one receipt (Evidence.Receipt), so the hardware's own signature covers it.
//
// The nonce shows that evidence is fresh, and what a receipt needs from the
// evidence does not age. The key was made at the start the evidence is from and
// measured with the model; evidence of that start ties the two together
// whenever it was asked for. The image gives evidence only for a receipt that it
// wrote itself since it started.
func VerifyReceipt(raw, request []byte, ev *attest.Evidence, exp Expect) *Result {
	exp.AnyNonce, exp.answer = len(exp.Nonce) == 0, true
	if ev.Receipt != "" || ev.Kind == attest.KindBareMetal {
		return verifyBoundReceipt(raw, request, ev, exp)
	}
	r := Verify(ev, exp)

	signed, sig, err := attest.SplitReceipt(raw)
	if !r.add(err == nil, "receipt: signed%s", errSuffix(err)) {
		return r
	}
	err = sig.Verify(signed)
	if !r.add(err == nil, "receipt: the signature is its key's%s", errSuffix(err)) {
		return r
	}
	key := hex.EncodeToString(sig.KeyDigest())
	switch want := eventDigests(ev)[attest.ReceiptEvent]; {
	case want == "":
		r.add(false, "receipt: the evidence names no receipt key (a server from before signed receipts, or a no-OS image, whose evidence is asked for with the receipt)")
	case want != key:
		r.add(false, "receipt: its key %s is not the evidence's %s: the evidence is of another server or another start", short(key), short(want))
	default:
		r.add(true, "receipt: its key %s is the one the attested server measured at start", short(key))
	}
	checkFacts(r, raw, signed, request, ev, exp)
	return r
}

// verifyBoundReceipt: evidence that the no-OS image gave for one receipt.
func verifyBoundReceipt(raw, request []byte, ev *attest.Evidence, exp Expect) *Result {
	b, err := attest.ReceiptBytes(raw)
	if err != nil {
		r := &Result{}
		r.add(false, "%v", err)
		return r
	}
	h := sha256.Sum256(b)
	exp.Receipt = h[:]
	r := Verify(ev, exp)
	checkFacts(r, raw, b, request, ev, exp)
	return r
}

func eventDigests(ev *attest.Evidence) map[string]string {
	events := map[string]string{}
	for _, e := range ev.Events {
		events[e.Name] = e.SHA256
	}
	return events
}

// checkBeside compares a second file of the model's with the measured one. is: what the receipt says of it, "used" or "not used: " and why; receipts
// up to v0.9.3 say nothing. One that wasn't used is measured all the same, before the engine reads it, and the receipt names no hash.
func checkBeside(r *Result, what, is, sum, measured string) {
	if strings.HasPrefix(is, "not used") {
		if r.add(sum == "", "receipt: it names no %s, as it says %q", what, is) && measured != "" {
			r.note("info", "the measured %s %s made no part of this answer", what, short(measured))
		}
		return
	}
	if is != "" || sum != "" || measured != "" {
		r.add(sum == measured && (is == "" || sum != ""), "receipt: its %s %s is the measured one %s", what, short(sum), short(measured))
	}
}

// checkFacts compares what the receipt says, from the bytes that were signed, with
// what was measured, with the request, and with the answer that raw may be.
func checkFacts(r *Result, raw, signed, request []byte, ev *attest.Evidence, exp Expect) {
	events := eventDigests(ev)
	var f struct {
		Model struct {
			SHA256 string `json:"sha256"`
			PLE    string `json:"ple_sha256"`
			PLEIs  string `json:"ple"`
			MTP    string `json:"mtp_sha256"`
			MTPIs  string `json:"mtp"`
		} `json:"model"`
		Steering *steer.Said `json:"steering"`
		List     string      `json:"steering_list"`
		Engine   struct {
			Version string `json:"version"`
			Commit  string `json:"commit"`
		} `json:"engine"`
		Input struct {
			SHA256 string `json:"sha256"`
		} `json:"input"`
		Output struct {
			SHA256 string `json:"sha256"`
			Tokens uint64 `json:"tokens"`
			Finish string `json:"finish_reason"`
			Text   string `json:"text_sha256"`
			// of an answer to a request with tools
			Reasoning string `json:"reasoning_sha256"`
			Calls     string `json:"calls_sha256"`
			// of an answer of /v1/decide
			Decisions    int    `json:"decisions"`
			DecisionsSum string `json:"decisions_sha256"`
		} `json:"output"`
		Route string `json:"route"`
	}
	if !r.add(once.Unmarshal(signed, &f) == nil, "receipt: parses") {
		return
	}
	r.add(f.Model.SHA256 != "" && f.Model.SHA256 == events["model"],
		"receipt: its model %s is the measured model %s", short(f.Model.SHA256), short(events["model"]))
	checkBeside(r, "PLE table", f.Model.PLEIs, f.Model.PLE, events["ple"])
	checkBeside(r, "guessing layer", f.Model.MTPIs, f.Model.MTP, events["mtp"])
	checkSteered(r, f.Steering, f.List, events[attest.SteerEvent], ev, exp)
	var m struct {
		Engine struct {
			Version  string `json:"version"`
			Revision string `json:"revision"`
		} `json:"engine"`
	}
	man := exp.Manifest // what the evidence serves is not looked at when one is given
	if man == nil {
		man = ev.Build
	}
	ms := sha256.Sum256(man)
	if hex.EncodeToString(ms[:]) != events["manifest"] || once.Unmarshal(man, &m) != nil || m.Engine.Version == "" || m.Engine.Revision == "" {
		r.note("warn", "receipt: its engine %q, commit %q, NOT compared: no measured manifest that names one", f.Engine.Version, short(f.Engine.Commit))
		if release, own := strings.CutSuffix(f.Engine.Version, OwnMark); own {
			r.note("warn", "receipt: a program in the image that made it is NOT release %s's: whoever built the image put in one of their own", release)
		}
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
	switch f.Route {
	case "":
	case "/v1/decide":
		checkDecisions(r, raw, Decisions{f.Output.Decisions, f.Output.DecisionsSum})
		return
	default:
		r.add(false, "receipt: it is for %q, which this tie doesn't know", f.Route)
		return
	}
	r.note("info", "receipt: %d output tokens, sha256 %s", f.Output.Tokens, f.Output.SHA256)
	said, held, err := readAnswer(raw)
	switch {
	case f.Output.Text == "":
		r.note("warn", "receipt: the words themselves are NOT covered: it has no text_sha256, as those of releases up to v0.8.6 (tie replay compares them)")
	case err != nil:
		r.add(false, "receipt: the answer's text: %v", err)
	case !held:
		r.note("info", "receipt: the answer's text has sha256 %s; there is none here to compare it with", f.Output.Text)
	default:
		h := sha256.Sum256([]byte(said.text))
		r.add(f.Output.Text == hex.EncodeToString(h[:]) && f.Output.Finish == said.finish, "receipt: the answer's text, and why it ends, are the ones it was made for")
		if f.Output.Reasoning != "" || said.reasoning != "" {
			r.add(f.Output.Reasoning == said.reasoning, "receipt: the answer's reasoning is the one it was made for")
		}
		if f.Output.Calls != "" || said.calls != "" {
			r.add(f.Output.Calls == said.calls, "receipt: the answer's calls, their names and arguments, are the ones it was made for")
		}
	}
	if top, err := once.Members(raw); err == nil && top["receipt"] != nil {
		r.note("info", "receipt: what else stands in the answer (its id, model name, role, time and token counts) is NOT covered: the receipt has its own")
	}
}

// answer is what a whole answer says: its text, and the fingerprints of its reasoning and its calls as a receipt has them,
// "" without.
type answer struct{ text, finish, reasoning, calls string }

// readAnswer takes a whole answer apart; held is false for a receipt
// on its own and for a stream's chunk. Whatever else a program could show as
// the answer is an error: no receipt covers it.
func readAnswer(raw []byte) (a answer, held bool, err error) {
	top, err := once.Members(raw)
	if err != nil || top["spec"] != nil {
		return a, false, err
	}
	if err := lacks(top, "decisions", "a chat's answer"); err != nil {
		return a, false, err
	}
	for k := range top { // Go's programs, tie start among them, read "Choices" as choices
		if k != "choices" && strings.EqualFold(k, "choices") {
			return a, false, fmt.Errorf("it is under %q, and not under choices", k)
		}
	}
	var choices []json.RawMessage
	if v := top["choices"]; v != nil && once.Unmarshal(v, &choices) != nil {
		return a, false, errors.New("its choices are no list")
	}
	if len(choices) == 0 {
		return a, false, nil
	}
	if len(choices) > 1 {
		return a, false, fmt.Errorf("there are %d answers, and the receipt is for one", len(choices))
	}
	choice, err := once.Members(choices[0])
	if err != nil {
		return a, false, err
	}
	message, err := once.Members(choice["message"])
	if err != nil {
		return a, false, err
	}
	for k := range choice {
		if k != "index" && k != "message" && k != "finish_reason" && k != "logprobs" {
			return a, false, fmt.Errorf("the answer has %q beside the message, which the receipt does not cover", k)
		}
	}
	for k := range message {
		if k != "role" && k != "content" && k != "reasoning_content" && k != "tool_calls" {
			return a, false, fmt.Errorf("the message has %q, which the receipt does not cover", k)
		}
	}
	if err := once.Unmarshal(message["content"], &a.text); err != nil {
		return a, false, err
	}
	if v := message["reasoning_content"]; v != nil {
		var s string
		if err := once.Unmarshal(v, &s); err != nil {
			return a, false, err
		}
		h := sha256.Sum256([]byte(s))
		a.reasoning = hex.EncodeToString(h[:])
	}
	if v := message["tool_calls"]; v != nil {
		if a.calls, err = callsFingerprint(v); err != nil {
			return a, false, err
		}
	}
	err = once.Unmarshal(choice["finish_reason"], &a.finish)
	return a, true, err
}

// callsFingerprint is the receipt's calls_sha256 of a message's tool_calls: each call's name and arguments, a zero byte
// after each. A call's id is the server's own and in no receipt.
func callsFingerprint(raw []byte) (string, error) {
	var calls []json.RawMessage
	if err := once.Unmarshal(raw, &calls); err != nil {
		return "", err
	}
	h := sha256.New()
	for _, c := range calls {
		call, err := once.Members(c)
		if err != nil {
			return "", err
		}
		for k := range call {
			if k != "id" && k != "type" && k != "function" {
				return "", fmt.Errorf("a call has %q, which the receipt does not cover", k)
			}
		}
		f, err := once.Members(call["function"])
		if err != nil {
			return "", err
		}
		var kind, name, args string
		if once.Unmarshal(call["type"], &kind) != nil || kind != "function" || len(f) != 2 ||
			once.Unmarshal(f["name"], &name) != nil || once.Unmarshal(f["arguments"], &args) != nil {
			return "", errors.New("a call is not a function's name and arguments")
		}
		if strings.Contains(name+args, "\x00") { // it ends each of the two in the fingerprint, and is in no JSON
			return "", errors.New("a call has a zero byte in its name or arguments, which no server's has")
		}
		io.WriteString(h, name+"\x00"+args+"\x00")
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
