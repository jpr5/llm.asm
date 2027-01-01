//go:build !noreceipts && !nodecide

package main

// The receipt of a /v1/decide answer (docs/RECEIPTS.md, "Decisions"): "receipt": true
// in the request, as for chat (receipt.go), with what decides the scores and a
// fingerprint of all that the answer says about the questions.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

type decideReceipt struct {
	Spec  string       `json:"spec"`
	Model receiptModel `json:"model"`
	receiptSteering
	Engine     receiptEngine `json:"engine"`
	Arithmetic string        `json:"arithmetic"`
	Mode       string        `json:"mode"`
	Route      string        `json:"route"`
	Input      receiptDigest `json:"input"`
	Prompt     struct {
		Tokens uint64 `json:"tokens"`
	} `json:"prompt"`
	Settings struct {
		Date    string `json:"prompt_date,omitempty"` // models whose prompt carries the date
		Context uint32 `json:"context"`
		KV      string `json:"kv"`
	} `json:"settings"`
	Output struct {
		Decisions int    `json:"decisions"`
		SHA256    string `json:"decisions_sha256"`
	} `json:"output"`
	Created int64 `json:"created"`

	beside func(filesRead) besideModel
}

// startDecideReceipt prepares a receipt for a request; raw is its body as received, date the prompt's, by what steers it.
func (s *Server) startDecideReceipt(ctx context.Context, admitted func(), raw []byte, date string, by *picked) (*decideReceipt, *apiError) {
	if e := s.receiptMode(); e != nil {
		return nil, e
	}
	f, e := s.receiptReady(ctx, admitted)
	if e != nil {
		return nil, e
	}
	in := sha256.Sum256(raw)
	r := &decideReceipt{Spec: receiptSpec, Model: f.model, receiptSteering: by.said, Engine: f.engine, Arithmetic: arithmeticVersion(), Mode: "exact",
		Route: "/v1/decide", Input: receiptDigest{hex.EncodeToString(in[:])}}
	r.beside = func(read filesRead) besideModel { return s.cfg.beside(read, f.sum) }
	r.Settings.Date, r.Settings.Context, r.Settings.KV = date, s.eng.Info().MaxSeq, f.kv
	return r, nil
}

// finish is the receipt's bytes for these decisions. Their fingerprint is over the answer's own
// "decisions", without the time that each took.
func (r *decideReceipt) finish(att *attDevice, created int64, done *Done, decisions []map[string]any) json.RawMessage {
	list := make([]map[string]any, len(decisions))
	for i, d := range decisions {
		list[i] = map[string]any{}
		for k, v := range d {
			if k != "ms" {
				list[i][k] = v
			}
		}
	}
	b, err := json.Marshal(list)
	if err != nil {
		return json.RawMessage("null")
	}
	h := sha256.Sum256(b)
	r.Model.besideModel = r.beside(done.Read)
	r.Prompt.Tokens, r.Created = uint64(done.NPrompt), created
	r.Output.Decisions, r.Output.SHA256 = len(list), hex.EncodeToString(h[:])
	return receiptBytes(att, r)
}
