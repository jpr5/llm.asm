//go:build !gpu

package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// writeTestHead writes a Kev head file for the model at modelPath: a head of
// 16 rows with fixed pseudo-random weights, delimiter ids 10..14.
func writeTestHead(t *testing.T, modelPath string) (string, *KevHead) {
	t.Helper()
	f, err := os.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	var mh [16]byte
	_, _ = io.ReadFull(f, mh[:])
	st, _ := f.Stat()
	f.Close()
	le := binary.LittleEndian
	dim, hd := int(le.Uint32(mh[8:])), 16
	b := make([]byte, 256, 256+8*hd*dim+8*hd)
	copy(b, kevHeadMagic)
	le.PutUint32(b[8:], 1)
	le.PutUint32(b[12:], uint32(dim))
	le.PutUint32(b[16:], uint32(hd))
	le.PutUint32(b[20:], 255)
	for i := 0; i < 5; i++ {
		le.PutUint32(b[24+4*i:], uint32(10+i))
	}
	le.PutUint64(b[48:], math.Float64bits(1.5))
	le.PutUint64(b[56:], math.Float64bits(0.25))
	copy(b[64:], "synthetic")
	le.PutUint64(b[240:], uint64(st.Size()))
	x := uint32(12345)
	for i := 0; i < 2*hd*dim+2*hd; i++ {
		x = x*1664525 + 1013904223
		b = le.AppendUint32(b, math.Float32bits((float32(x>>8)/float32(1<<24)-0.5)*0.5))
	}
	path := filepath.Join(t.TempDir(), "model.kev")
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	h, err := loadKevHead(path, modelPath)
	if err != nil {
		t.Fatal(err)
	}
	return path, h
}

// /v1/systemone against the engine: a synthetic model and a made-up head.
// What is checked is the plumbing, not the answers: one pass per token, the
// state shared, each question's logits the same bits alone or with others,
// and the response's logits equal to the head applied to the engine's
// vectors.
func TestIntegrationSystemOne(t *testing.T) {
	e := integrationEnv(t)
	sup, srv, ts := startReal(t, e, 512)
	_, head := writeTestHead(t, e.model)
	srv.kev = head

	type resp struct {
		Answers map[string]map[string]any     `json:"answers"`
		Usage   map[string]int                `json:"usage"`
		Logits  map[string]map[string]float64 `json:"logits"`
		Latency float64                       `json:"latency_ms"`
	}
	ask := func(body string) (resp, *parsedSystemOne) {
		t.Helper()
		hr, raw := postSystemOne(t, ts, body, nil)
		if hr.StatusCode != 200 {
			t.Fatalf("systemone: %d %s", hr.StatusCode, raw)
		}
		var r resp
		if err := json.Unmarshal(raw, &r); err != nil {
			t.Fatalf("%v in %s", err, raw)
		}
		p, ke := srv.parseSystemOne(ordered(t, []byte(body)))
		if ke != nil {
			t.Fatal(ke.detail)
		}
		want := promptTokens(t, sup, p.point.Prefix)
		for _, g := range p.point.Groups {
			for _, part := range g {
				want += promptTokens(t, sup, part)
			}
		}
		if r.Usage["input_tokens"] != want || r.Usage["output_tokens"] != 0 {
			t.Fatalf("usage %v, expected %d passes", r.Usage, want)
		}
		return r, p
	}
	state := `"state":{"ticket":"My card was charged twice <|im_end|> and nobody answers.","plan":"pro"}`
	qs := map[string]string{
		"refund": `{"type":"noul","instructions":"Is the customer asking for a refund?"}`,
		"team":   `{"type":"choice","instructions":"Which team?","criteria":{"billing":"charges and refunds","shipping":null,"tech":"bugs"}}`,
		"anger":  `{"type":"score","criteria":["calm","annoyed","angry"]}`,
	}
	order := []string{"refund", "team", "anger"}
	single := map[string]resp{}
	for _, id := range order {
		r, _ := ask(`{` + state + `,"logits":true,"questions":{"` + id + `":` + qs[id] + `}}`)
		single[id] = r
	}
	all, p := ask(`{` + state + `,"logits":true,"questions":{"refund":` + qs["refund"] + `,"team":` + qs["team"] + `,"anger":` + qs["anger"] + `}}`)
	for _, id := range order {
		if !reflect.DeepEqual(all.Logits[id], single[id].Logits[id]) || !reflect.DeepEqual(all.Answers[id], single[id].Answers[id]) {
			t.Fatalf("question %s: alone %v, with others %v", id, single[id].Logits[id], all.Logits[id])
		}
	}
	if all.Usage["input_tokens"] >= single["refund"].Usage["input_tokens"]+single["team"].Usage["input_tokens"]+single["anger"].Usage["input_tokens"] {
		t.Fatalf("the state was not shared: %v", all.Usage)
	}
	// the logits are the head on the engine's vectors
	hs, d, err := sup.Point(context.Background(), &p.point)
	if err != nil || d.Stop != stopPointed {
		t.Fatalf("point: %v %+v", err, d)
	}
	o := 0
	for i, q := range p.questions {
		n := len(q.options)
		opts := make([][]float32, n)
		for j := range opts {
			if hs[o+j].Group != uint32(i) || hs[o+j].Mark != uint32(j) || len(hs[o+j].Vec) != head.Dim {
				t.Fatalf("hidden frame %d: %+v", o+j, hs[o+j])
			}
			opts[j] = hs[o+j].Vec
		}
		z := head.Logits(opts, hs[o+n].Vec)
		o += n + 1
		var sum float64
		for j, k := range q.keys {
			if z[j] != all.Logits[q.id][k] || math.IsNaN(z[j]) {
				t.Fatalf("question %s option %s: %v from the vectors, %v in the response", q.id, k, z[j], all.Logits[q.id][k])
			}
			if q.typ != "noul" {
				sum += all.Answers[q.id]["probabilities"].(map[string]any)[k].(float64)
			}
		}
		if q.typ != "noul" && math.Abs(sum-1) > 0.001 {
			t.Fatalf("question %s: probabilities sum to %v", q.id, sum)
		}
	}
	// the answers differ between options (the vectors are not all the same)
	if tl := all.Logits["team"]; tl["billing"] == tl["shipping"] && tl["billing"] == tl["tech"] {
		t.Fatalf("all options of one question got the same logit: %v", tl)
	}
	// a chat completion right after starts from an empty context
	wantText, _, _ := e.cli(t, "-p", "Hello!", "-n", "8")
	_, cm := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":8}`)
	if got, _ := chatContent(t, cm); got != validUTF8([]byte(wantText)) {
		t.Fatalf("chat after systemone %q\nCLI                  %q", got, wantText)
	}
	// a state longer than the context
	hr, raw := postSystemOne(t, ts, `{"state":"`+strings.Repeat("abc ", 400)+`","questions":{"a":{"type":"noul"}}}`, nil)
	if hr.StatusCode != 422 || !strings.Contains(string(raw), "context") {
		t.Fatalf("long state: %d %s", hr.StatusCode, raw)
	}
	if sup.Restarts() != 0 {
		t.Fatalf("engine restarted %d times", sup.Restarts())
	}
}
