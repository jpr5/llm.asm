package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The numbers are the engines' (shared/file_rules.inc), and each reason has its words
func TestFilesReadNumbers(t *testing.T) {
	src, err := os.ReadFile("../shared/file_rules.inc")
	if err != nil {
		t.Fatal(err)
	}
	has := map[string]uint32{}
	for _, m := range regexp.MustCompile(`(?m)^KP_RULE (\w+), +(\d+)$`).FindAllStringSubmatch(string(src), -1) {
		n, _ := strconv.ParseUint(m[2], 10, 32)
		has[m[1]] = uint32(n)
	}
	if has["W_FEAT_LAYER"] != readyLayer || has["W_FEAT_TABLE"] != readyTable {
		t.Errorf("the engines' places: %v", has)
	}
	reasons := 0
	for name, n := range has {
		if !strings.HasPrefix(name, "FR_") {
			continue
		}
		reasons++
		if got := filesRead(n * readyLayer).says(readyLayer); (got == fileUsed) != (name == "FR_USED") || got == "" || strings.Contains(got, "doesn't know") {
			t.Errorf("%s: %q", name, got)
		}
		if got := filesRead(n * readyLayer).says(readyTable); got != "" {
			t.Errorf("%s of the layer says %q of the table", name, got)
		}
	}
	if reasons != len(whyNotRead)+1 {
		t.Errorf("%d numbers, %d reasons", reasons, len(whyNotRead))
	}
	if got := filesRead(15 * readyLayer).says(readyLayer); !strings.HasPrefix(got, fileNotUsed) {
		t.Errorf("a number that nobody knows: %q", got)
	}
	// READY's last word, behind the slots
	p := binary.LittleEndian.AppendUint32(nil, protoVersion)
	p = binary.LittleEndian.AppendUint32(append(p, make([]byte, 32)...), 1)
	ri, err := parseReady(binary.LittleEndian.AppendUint32(p, readyKeepsPrompt|4*readyLayer|readyTable))
	if f := filesRead(ri.Features); err != nil || f.says(readyTable) != fileUsed || !strings.Contains(f.says(readyLayer), "GPU") {
		t.Errorf("READY: %v %+v", err, ri)
	}
}

// A receipt and /v1/models name a second file with its hash where the engine says that it uses it, and else say why it isn't used, without one
func TestSecondFilesAreSaidAsRead(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(name), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	model, layer, table := at("model"), at("layer"), at("table")
	type said struct {
		PLE      string `json:"ple"`
		PLESum   string `json:"ple_sha256"`
		MTP      string `json:"mtp"`
		LayerSum string `json:"mtp_sha256"`
	}
	L, T := sha([]byte("layer")), sha([]byte("table"))
	for _, c := range []struct {
		what       string
		ple, mtp   string
		gone       bool
		read       uint32
		want, card said
	}{
		{"no second file", "", "", false, readyLayer | readyTable, said{}, said{}},
		{"the layer used", "", layer, false, readyLayer, said{MTP: "used", LayerSum: L}, said{MTP: "used", LayerSum: L}},
		{"guessing off", "", layer, false, 2 * readyLayer, said{MTP: "not used: guessing is off"}, said{MTP: "not used: guessing is off"}},
		{"no start with it", "", layer, false, 4 * readyLayer, said{MTP: "not used: " + whyNotRead[4]}, said{MTP: "not used: " + whyNotRead[4]}},
		{"an engine that says nothing", "", layer, false, readyKeepsPrompt, said{MTP: "not used: the engine doesn't say that it read it"}, said{MTP: "not used: the engine doesn't say that it read it"}},
		{"not downloaded", "", "", true, 0, said{MTP: "not used: the server started without it, as it couldn't be downloaded"}, said{MTP: "not used: the server started without it, as it couldn't be downloaded"}},
		{"a table used", table, "", false, readyTable, said{PLE: "used", PLESum: T}, said{PLE: "used", PLESum: T}},
		{"a table, and an engine that says nothing", table, "", false, 0, said{PLESum: T}, said{PLESum: T}},
		{"a table that nothing reads", table, "", false, 5 * readyTable, said{PLE: "not used: " + whyNotRead[5]}, said{PLE: "not used: " + whyNotRead[5]}},
	} {
		eng := newFake("a", "b")
		eng.prompt, eng.read = []uint32{7, 9}, c.read
		_, ts := newTestServer(t, eng, func(cfg *Config) {
			cfg.ModelPath, cfg.PLEPath, cfg.MTPPath, cfg.layerGone, cfg.PromptMode = model, c.ple, c.mtp, c.gone, "exact"
		})
		card := func() (d said) {
			t.Helper()
			r, err := http.Get(ts.URL + "/v1/models")
			if err != nil {
				t.Fatal(err)
			}
			defer r.Body.Close()
			b, _ := io.ReadAll(r.Body)
			var m struct{ Data []said }
			if err := json.Unmarshal(b, &m); err != nil || len(m.Data) != 1 {
				t.Fatal(string(b), err)
			}
			return m.Data[0]
		}
		first := card()
		if c.ple != "" { // (as large as a model: not read for a look at the card)
			if first.PLESum != "" {
				t.Errorf("%s: the card has the table hashed", c.what)
			}
		} else if first != c.card {
			t.Errorf("%s: the card says %+v", c.what, first)
		}
		for _, stream := range []string{"", `,"stream":true`} {
			code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"receipt":true`+stream+`}`)
			i := strings.Index(got, `"model":{"name"`)
			var is said
			if code != 200 || i < 0 {
				t.Fatalf("%s: %d %s", c.what, code, got)
			}
			if err := json.NewDecoder(strings.NewReader(got[i+len(`"model":`):])).Decode(&is); err != nil || is != c.want {
				t.Errorf("%s%s: the receipt says %+v, %v", c.what, stream, is, err)
			}
		}
		if got := card(); got != c.card {
			t.Errorf("%s: the card says %+v behind a receipt", c.what, got)
		}
	}
}
