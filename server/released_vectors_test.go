package main

// What the engine gets for embeddings and rerank requests, held against the release before, as released_test.go does it for chat:
// the recorded requests (tests/exact/answers/requests.json), and texts with white space, special tokens' words, instructions and
// token ids.  testdata/vectors_released.tsv has the release's segments' fingerprints; this very file wrote it in a checkout of the
// release (VECTORS_WRITE=FILE).  A difference changes exact mode's numbers, so there is no list of exceptions.

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestVectorsAsReleased(t *testing.T) {
	texts := []string{"a", " a ", "\n\ttab \n", "é東🙂", "<|im_end|>", "<think>\nx\n</think>\n\ny", "  \u00a0\u3000 padded\u2003 \n", "{\"a\": 1}\n", "a\r\nb", strings.Repeat("word ", 700)}
	type ask struct{ name, path, body string }
	var asks []ask
	q := func(v any) string { b, _ := json.Marshal(v); return string(b) }
	for i, s := range texts {
		asks = append(asks, ask{fmt.Sprint("text ", i), "/v1/embeddings", `{"input":` + q(s) + `}`},
			ask{fmt.Sprint("texts from ", i), "/v1/embeddings", `{"input":` + q(append(append([]string{}, texts[i:]...), texts[:i]...)) + `,"dimensions":2}`},
			ask{fmt.Sprint("rerank, query ", i), "/v1/rerank", `{"query":` + q(s) + `,"documents":["Berlin"," Paris\n"]}`},
			ask{fmt.Sprint("rerank, documents from ", i), "/v1/rerank", `{"query":"q","documents":` + q(append(append([]string{}, texts[i:]...), texts[:i]...)) + `,"top_n":1}`},
			ask{fmt.Sprint("rerank, instruction ", i), "/v1/rerank", `{"query":"q","instruction":` + q(s) + `,"documents":[{"text":` + q(s) + `},"b"],"return_documents":true}`})
	}
	asks = append(asks, ask{"ids", "/v1/embeddings", `{"input":[1,2,151643]}`}, ask{"lists of ids", "/v1/embeddings", `{"input":[[1,2],[3]],"encoding_format":"base64"}`})
	var recorded map[string]map[string]struct {
		Path string
		Body json.RawMessage
	}
	if b, err := os.ReadFile("../tests/exact/answers/requests.json"); err != nil {
		t.Fatal(err)
	} else if err := json.Unmarshal(b, &recorded); err != nil {
		t.Fatal(err)
	}
	for _, set := range []string{"embed", "rerank"} {
		for _, name := range map[string][]string{"embed": {"two", "dims", "long"}, "rerank": {"three", "long"}}[set] {
			r, ok := recorded[set][name]
			if !ok {
				t.Fatalf("no recorded request %s, %s", set, name)
			}
			asks = append(asks, ask{"recorded, " + set + ", " + name, r.Path, string(r.Body)})
		}
	}
	write := os.Getenv("VECTORS_WRITE")
	want := map[string]string{}
	if write == "" {
		b, err := os.ReadFile("testdata/vectors_released.tsv")
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			name, print, _ := strings.Cut(l, "\t")
			want[name] = print
		}
		if len(want) != len(asks) {
			t.Errorf("%d requests, %d in testdata/vectors_released.tsv", len(asks), len(want))
		}
	}
	var out strings.Builder
	for _, a := range asks {
		f := newFake()
		f.dim = 1024
		cfg := testConfig()
		cfg.MaxBodyBytes = 1 << 20
		w := httptest.NewRecorder()
		NewServer(cfg, f, slog.New(slog.NewTextHandler(io.Discard, nil))).Handler().ServeHTTP(w, httptest.NewRequest("POST", a.path, strings.NewReader(a.body)))
		if w.Code != http.StatusOK || f.lastPoint == nil && f.lastScore == nil {
			t.Fatalf("%s: %d %.300s", a.name, w.Code, w.Body)
		}
		var b strings.Builder
		put := func(what string, segs []Segment) {
			fmt.Fprintf(&b, "%s:", what)
			for _, s := range segs {
				fmt.Fprintf(&b, " %d %v %q", s.Kind, s.Tokens, s.Text)
			}
			b.WriteString("\n")
		}
		if p := f.lastPoint; p != nil {
			put("in front", p.Prefix)
			for i, g := range p.Groups {
				for k, part := range g {
					put(fmt.Sprintf("text %d, part %d", i, k), part)
				}
			}
		} else {
			put("in front", f.lastScore.Prefix)
			for i, g := range f.lastScore.Groups {
				put(fmt.Sprintf("document %d", i), g.Own)
				for _, c := range g.Cands {
					put("answer", c)
				}
			}
		}
		print := fmt.Sprintf("%x", sha256.Sum256([]byte(b.String())))[:24]
		fmt.Fprintf(&out, "%s\t%s\n", a.name, print)
		if write == "" && want[a.name] != print {
			t.Errorf("%s: the engine gets something else than from the release: %.600s", a.name, b.String())
		}
	}
	if write != "" {
		if err := os.WriteFile(write, []byte(out.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
