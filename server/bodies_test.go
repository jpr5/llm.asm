//go:build !gpu

package main

// What a request makes the server hold before it has its turn is bounded, whatever is in it.
//
// The bodies aren't written by hand, because a list of known ones finds only what somebody thought of.  For every
// route there are ordinary requests that together have every field (TestBodiesHaveEveryField holds that to the
// structures the server decodes into).  Every value in them, at every depth, is then replaced by each kind of
// filling up to the size limit: long lists of each kind of element, rows of lists, objects with many members, names
// that repeat, deep nesting, texts of every kind of character, and an element of a list is written again and again
// with each small value in each of its places.  Three numbers have a limit that holds for all of them: what is
// allocated until the request waits or is refused, the processor time until then, and what a request that waits keeps.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

const (
	bodyMost = 1 << 20 // TIE_MAX_BODY_BYTES as it is by itself
	// readingMost: how far the heap may grow while as many bodies as are read at a time are read.
	readingMost = 96 << 20
	// waitingMost: what a request that waits may keep (line.go: about three times the body).
	waitingMost = 4 << 20
	// busyMost: the processor time until it waits or is refused.  The slowest body takes 0.2 s, a square in its bytes would take minutes.
	busyMost = 5 * time.Second
)

type ordinary struct{ name, path, model, body string }

// Zz in a text becomes a number of its own in each copy.
var ordinaries = []ordinary{
	{"chat", "/v1/chat/completions", "", `{"model":"qwen3-0.6b","messages":[{"role":"system","name":"n","content":"s"},{"role":"assistant","content":"a","reasoning_content":"r","tool_calls":[],"tool_call_id":""},` +
		`{"role":"user","content":[{"type":"text","text":"t"}]}],"max_tokens":3,"max_completion_tokens":3,"temperature":0.5,"top_p":0.5,"seed":1,"stream":true,"stream_options":{"include_usage":true},"n":1,` +
		`"stop":["<|im_end|>"],"tools":[],"tool_choice":"none","parallel_tool_calls":true,"functions":[],"function_call":"none","logprobs":true,"top_logprobs":2,"logit_bias":{"1":1},` +
		`"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":{"type":"object","properties":{"a":{"enum":["x",1]}}}}},` +
		`"think":false,"receipt":false,"prompt_cache_key":"k","user":"u","safety_identifier":"s","steering":` + steersNone + `,"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":false}}`},
	{"effort", "/v1/chat/completions", "gptoss", `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","prompt_date":"2026-01-01"}`},
	{"decide", "/v1/decide", "", `{"model":"qwen3-0.6b","input":"i","receipt":false,"steering":` + steersNone + `,"questions":[{"id":"qZz","prompt":"p","type":"choice","options":["aZz","bZz"]}]}`},
	{"decide on messages", "/v1/decide", "", `{"messages":[{"role":"assistant","name":"n","content":"m","reasoning_content":"r","tool_call_id":"c","tool_calls":[{"id":"cZz","type":"function","function":{"name":"f","arguments":"{\"a\":[1]}"}}]},` +
		`{"role":"user","content":"m"}],"questions":[{"type":"bool"}]}`},
	{"decide with a date", "/v1/decide", "gptoss", `{"input":"i","prompt_date":"2026-01-01","questions":[{"type":"bool"}]}`},
	{"embeddings", "/v1/embeddings", "", `{"model":"qwen3-0.6b","input":["a","b"],"encoding_format":"float","dimensions":2,"user":"u","steering":null}`},
	{"embeddings of ids", "/v1/embeddings", "", `{"input":[[1,2],[3]]}`},
	{"rerank", "/v1/rerank", "", `{"model":"qwen3-0.6b","query":"q","documents":["a",{"text":"b"}],"top_n":1,"return_documents":true,"instruction":"i","steering":null}`},
	{"systemone", "/v1/systemone", "kev", `{"model":"kev-latest","logits":true,"state":{"a":[1,{"b":"c"}]},"questions":{"qZz":{"type":"noul","instructions":"i","criteria":{"false":"n","true":["y"]}},` +
		`"rZz":{"type":"choice","instructions":["i"],"criteria":{"aZz":"x","bZz":{"c":1}}},"sZz":{"type":"score","instructions":"i","criteria":["l",{"m":2}]}}}`},
}

// Every model's form of tools has a request of its own.
func init() {
	models := append(slices.Sorted(maps.Keys(toolArchs)), "qwen3", "qwen35", "qwen38", "qwen4", "qwen3next", "qwen3codernext", "gptoss", "muse")
	for _, m := range models {
		ordinaries = append(ordinaries, ordinary{"tools", "/v1/chat/completions", m, toolsBody})
	}
}

const toolsBody = `{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","reasoning_content":"r","content":"c","tool_calls":[{"id":"callidZz0","type":"function","function":{"name":"f","arguments":"{\"a\":[1,{\"b\":\"c\"}]}"}}]},` +
	`{"role":"tool","tool_call_id":"callidZz0","content":"x"},{"role":"assistant","content":"a"},{"role":"user","content":"u"}],"tool_choice":{"type":"function","function":{"name":"fZz"}},"parallel_tool_calls":true,` +
	`"tools":[{"type":"function","function":{"name":"fZz","description":"d","strict":false,"parameters":{"type":"object","description":"d","properties":{"a":{"type":"string","enum":["x","y"],"description":"d"},"b":{"type":"array","items":{"type":["integer","null"]}}},"required":["a"]}}}]}`

// span is where a value stands in a body.
type span struct {
	path     string
	from, to int
	element  bool // of a list, or a member of an object
	member   int  // where a member with its name begins; else from
}

func spansOf(t testing.TB, body string) (out []span) {
	dec := json.NewDecoder(strings.NewReader(body))
	at := func() int { // the next value's first byte
		i := int(dec.InputOffset())
		for strings.IndexByte(" ,:", body[i]) >= 0 {
			i++
		}
		return i
	}
	var value func(path string, element bool, member int)
	value = func(path string, element bool, member int) {
		s := span{path: path, from: at(), element: element, member: member}
		if member < 0 {
			s.member = s.from
		}
		tok, err := dec.Token()
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		switch tok {
		case json.Delim('{'):
			for dec.More() {
				m := at()
				k, _ := dec.Token()
				value(path+"."+k.(string), true, m)
			}
			dec.Token()
		case json.Delim('['):
			for i := 0; dec.More(); i++ {
				value(path+"["+strconv.Itoa(i)+"]", true, -1)
			}
			dec.Token()
		}
		s.to = int(dec.InputOffset())
		out = append(out, s)
	}
	value("", false, -1)
	return out
}

var (
	smallValues = []string{`0`, `""`, `{}`, `[]`, `null`, `true`, `-1.5e-7`, `"\u0000"`, `{"":0}`, `[0]`, `{"a":{"a":""}}`, `[[""]]`, `"a"`}
	// characters that become longer on the way: in a prompt, in JSON again, in a message about what is wrong
	texts = []string{`a`, `\n`, `\"`, `\u0000`, "\x7f", "\u0080", `\ud800`, "\u20ac", `<`, `<|a|>`, ` `, `{`, `0,`}
)

type filling struct {
	name string
	make func(room int) string
}

// again is one after the other up to the room.
func again(one string, room int) string {
	if n := (room + 1) / (len(one) + 1); n > 0 {
		return strings.Repeat(one+",", n-1) + one
	}
	return one
}

func fillings() (out []filling) {
	add := func(name string, f func(room int) string) { out = append(out, filling{name, f}) }
	for _, v := range smallValues {
		for _, most := range []int{1 << 30, 262000, 32000, 16000, 8000, 4090, 2048, 1000, 250, 120, 60} { // (just below each limit that there is)
			add(fmt.Sprintf("list of %s, at most %d", v, most), func(room int) string {
				return "[" + again(v, min(room-2, most*(len(v)+1)-1)) + "]"
			})
		}
		for _, row := range []int{4090, 1000, 60, 2} {
			add(fmt.Sprintf("rows of %d %s", row, v), func(room int) string { return "[" + again("["+again(v, row*(len(v)+1)-1)+"]", room-2) + "]" })
		}
		for _, deep := range []int{4, 30, 55} {
			add(fmt.Sprintf("%d lists around a list of %s", deep, v), func(room int) string {
				return strings.Repeat("[", deep) + again(v, min(room-2*deep, 262000*(len(v)+1))) + strings.Repeat("]", deep)
			})
			add(fmt.Sprintf("%d lists around rows of %s", deep, v), func(room int) string {
				return strings.Repeat("[", deep) + again("["+again(v, 4000*(len(v)+1)-1)+"]", room-2*deep) + strings.Repeat("]", deep)
			})
			add(fmt.Sprintf("%d objects around rows of %s", deep, v), func(room int) string {
				return strings.Repeat(`{"a":`, deep) + "[" + again("["+again(v, 4000*(len(v)+1)-1)+"]", room-6*deep-2) + "]" + strings.Repeat("}", deep)
			})
		}
		for _, most := range []int{1 << 30, 130000, 32000, 16000, 8000, 4090, 250} {
			add(fmt.Sprintf("object of %s, at most %d", v, most), func(room int) string {
				var b strings.Builder
				b.WriteString("{")
				for i := 0; i < most && b.Len()+len(v)+12 < room; i++ {
					fmt.Fprintf(&b, `"%x":%s,`, i, v)
				}
				return strings.TrimSuffix(b.String(), ",") + "}"
			})
		}
		add("one name again and again with "+v, func(room int) string { return "{" + again(`"a":`+v, room-2) + "}" })
	}
	for _, c := range texts {
		add(fmt.Sprintf("text of %q", c), func(room int) string { return `"` + strings.Repeat(c, max(0, room-2)/len(c)) + `"` })
		add(fmt.Sprintf("list of texts of %q", c), func(room int) string {
			return "[" + again(`"`+strings.Repeat(c, 4000/len(c))+`"`, room-2) + "]"
		})
		add(fmt.Sprintf("55 lists around a text of %q", c), func(room int) string {
			return strings.Repeat("[", 55) + `"` + strings.Repeat(c, max(0, room-112)/len(c)) + `"` + strings.Repeat("]", 55)
		})
		add(fmt.Sprintf("a name of %q", c), func(room int) string { return `{"` + strings.Repeat(c, max(0, room-6)/len(c)) + `":0}` })
	}
	add("a long number", func(room int) string { return strings.Repeat("1", room) })
	add("a long fraction", func(room int) string { return "0." + strings.Repeat("1", room-2) })
	return out
}

// bodiesOf calls each with every body made from the ordinary request.
func bodiesOf(t testing.TB, o ordinary, each func(what string, body func() []byte)) {
	spans := spansOf(t, o.body)
	for _, s := range spans {
		room := bodyMost - len(o.body) + s.to - s.from
		put := func(what string, by func() string) {
			each(s.path+": "+what, func() []byte { return []byte(o.body[:s.from] + by() + o.body[s.to:]) })
		}
		for _, f := range fillings() {
			put(f.name, func() string { return f.make(room) })
			if strings.HasSuffix(s.path, ".arguments") || o.name == "tools" && s.path == ".messages[3].content" { // JSON in a text
				text := func(v string) string { // (a quote takes two bytes there)
					b, _ := json.Marshal(v)
					return string(b)
				}
				put("as a text, "+f.name, func() string { return text(f.make(room / 2)) })
				put("as a text, in an object, "+f.name, func() string { return text(`{"a":` + f.make(room/2) + `}`) })
			}
		}
		if !s.element {
			continue
		}
		// the element, or the member, again and again: as it is, and with each small value in each place of it
		copies := func(what, one string) {
			for _, most := range []int{1 << 30, 16000, 4000, 1000, 250, 120, 60} {
				each(fmt.Sprintf("%s, at most %d of %s", s.path, most, what), func() []byte {
					var b strings.Builder
					for i := 0; i < most && b.Len()+len(one)+10 < room; i++ {
						if i > 0 {
							b.WriteByte(',')
						}
						b.WriteString(strings.ReplaceAll(one, "Zz", strconv.Itoa(i)))
					}
					return []byte(o.body[:s.member] + b.String() + o.body[s.to:])
				})
			}
		}
		copies("it", o.body[s.member:s.to])
		for _, d := range spans {
			if d.from < s.from || d.to > s.to {
				continue
			}
			for _, v := range append(smallValues, `[`+again(`0`, 3900)+`]`, `[`+again(`""`, 3900)+`]`, `"`+strings.Repeat(`\u0080`, 650)+`"`) {
				copies(fmt.Sprintf("it with %.20s for %q", v, d.path), o.body[s.member:d.from]+v+o.body[d.to:s.to])
			}
		}
	}
}

// nowhere takes an answer and keeps nothing of it.
type nowhere struct {
	h    http.Header
	code int
}

func (n *nowhere) Header() http.Header { return n.h }
func (n *nowhere) WriteHeader(c int) {
	if n.code == 0 {
		n.code = c
	}
}
func (n *nowhere) Write(b []byte) (int, error) { n.WriteHeader(200); return len(b), nil }

type weighed struct {
	what            string
	code            int // 0: it waited
	reading, waited int64
	together        int64 // 0: not measured, since all that one allocates is little enough
	busy            time.Duration
}

// busy is the processor time that this program has used until now.
func busy() time.Duration {
	var u syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &u)
	return time.Duration(u.Utime.Nano() + u.Stime.Nano())
}

// scale is a server whose engine is busy for ever: a request that is taken waits.
type scale struct {
	s *Server
	h http.Handler
}

func newScale(t testing.TB, model string) *scale {
	s, _ := serverOf(t, model)
	if _, err := s.queue.AcquireFor(context.Background(), "somebody else"); err != nil {
		t.Fatal(err)
	}
	return &scale{s, s.Handler()}
}

// serverOf is a server for the model of an ordinary request.
func serverOf(t testing.TB, model string) (*Server, *fakeEngine) {
	f := newFake("x")
	if a, ok := toolArchs[model]; ok {
		f.arch = &a
	} else if model == "qwen38" {
		ids := qwen35IDs
		ids.SysEffort, ids.KeepThink = true, true
		f.tmpl = &ids
	} else if model == "qwen3codernext" {
		ids := nextIDs
		ids.Coder = 1
		f.tmpl = &ids
	} else if model != "" && model != "kev" {
		f = (&answerCase{Model: model}).engine(t.(*testing.T))
	}
	cfg := testConfig()
	cfg.Workers, cfg.Slots = 1, 4
	cfg.MaxBodyBytes, cfg.MaxMessages, cfg.QueueSize, cfg.RequestTimeout = bodyMost, 256, pendingLimit(cfg), time.Hour
	chooseNone(&cfg) // (steering: requests may choose, and there is only "none")
	s := NewServer(cfg, f, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if model == "kev" {
		raw, err := os.ReadFile("testdata/systemone.json")
		var d kevTestData
		if err == nil {
			err = json.Unmarshal(raw, &d)
		}
		if err != nil {
			t.Fatal(err)
		}
		blob, _ := base64.StdEncoding.DecodeString(d.Head.File)
		path := filepath.Join(t.TempDir(), "m.asmbin.kev")
		if err := os.WriteFile(path, blob, 0o600); err != nil {
			t.Fatal(err)
		}
		if s.kev, err = loadKevHead(path, ""); err != nil {
			t.Fatal(err)
		}
		f.dim = s.kev.Dim
	}
	return s, f
}

func (sc *scale) weigh(path string, body []byte) (w weighed) {
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", path, bytes.NewReader(body))
	req.RemoteAddr = "192.0.2.1:1"
	var m0, m1 runtime.MemStats
	out, done := &nowhere{h: http.Header{}}, make(chan struct{})
	runtime.GC()
	runtime.ReadMemStats(&m0)
	t0 := busy()
	go func() { sc.h.ServeHTTP(out, req); close(done) }()
	for waits := false; !waits; {
		select {
		case <-done:
			w.busy = busy() - t0
			runtime.ReadMemStats(&m1)
			w.code, w.reading = out.code, int64(m1.TotalAlloc-m0.TotalAlloc)
			cancel()
			return w
		case <-time.After(20 * time.Microsecond):
			waits = sc.s.queue.Depth() > 0
		}
	}
	w.busy = busy() - t0
	runtime.ReadMemStats(&m1)
	w.reading = int64(m1.TotalAlloc - m0.TotalAlloc)
	runtime.GC()
	runtime.ReadMemStats(&m1)
	w.waited = int64(m1.HeapAlloc) - int64(m0.HeapAlloc)
	cancel()
	<-done
	return w
}

// together is how far the heap grows when as many clients as are read at a time send the body, twice.
func (sc *scale) together(path string, body []byte) int64 {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	stop, n := make(chan struct{}), sc.s.pending.max
	peak := heapPeak(stop)
	for range 2 {
		ctx, cancel := context.WithCancel(context.Background())
		var over atomic.Int64
		var all sync.WaitGroup
		for i := range n {
			all.Go(func() {
				defer over.Add(1)
				req, _ := http.NewRequestWithContext(ctx, "POST", path, bytes.NewReader(body))
				req.RemoteAddr = fmt.Sprintf("192.0.2.%d:1", i+1)
				sc.h.ServeHTTP(&nowhere{h: http.Header{}}, req)
			})
		}
		for int(over.Load())+sc.s.queue.Depth() < n {
			time.Sleep(50 * time.Microsecond)
		}
		cancel()
		all.Wait()
	}
	close(stop)
	return int64(<-peak) - int64(m.HeapAlloc)
}

func TestBodiesOne(t *testing.T) {
	want := os.Getenv("BODIES_ONE")
	if want == "" {
		t.Skip()
	}
	for _, o := range ordinaries {
		sc := newScale(t, o.model)
		bodiesOf(t, o, func(what string, body func() []byte) {
			if what = strings.TrimSpace(o.name+" "+o.model) + " " + what; strings.HasPrefix(what, want) {
				b := body()
				w := sc.weigh(o.path, b)
				t0 := time.Now()
				g := sc.together(o.path, b)
				t.Logf("%7d KiB read, %6d waiting, %v of a processor, %d; %d at a time: %d MiB, %v: %s", w.reading>>10, w.waited>>10, w.busy.Round(time.Millisecond), w.code, sc.s.pending.max, g>>20, time.Since(t0).Round(time.Millisecond), what)
			}
		})
	}
}

// TestBodiesHaveEveryField: a new field of a request has to be in an ordinary one, or nothing is ever put in it.
func TestBodiesHaveEveryField(t *testing.T) {
	have := map[string]map[string]bool{}
	for _, o := range ordinaries {
		if have[o.path] == nil {
			have[o.path] = map[string]bool{}
		}
		for _, s := range spansOf(t, o.body) {
			have[o.path][strings.NewReplacer("[0]", "[]", "[1]", "[]", "[2]", "[]", "[3]", "[]", "[4]", "[]").Replace(s.path)] = true
		}
	}
	var look func(route, path string, x reflect.Type)
	look = func(route, path string, x reflect.Type) {
		for x.Kind() == reflect.Pointer {
			x = x.Elem()
		}
		switch {
		case x.Kind() == reflect.Slice && x.Elem().Kind() != reflect.Uint8:
			look(route, path+"[]", x.Elem())
		case x.Kind() == reflect.Struct:
			for i := range x.NumField() {
				name, _, _ := strings.Cut(x.Field(i).Tag.Get("json"), ",")
				at := path + "." + name
				if !have[route][at] {
					t.Errorf("%s: no ordinary request has %s", route, at)
				}
				look(route, at, x.Field(i).Type)
			}
		}
	}
	look("/v1/chat/completions", "", reflect.TypeFor[chatRequest]())
	look("/v1/decide", "", reflect.TypeFor[decideRequest]())
	look("/v1/embeddings", "", reflect.TypeFor[embeddingsRequest]())
	look("/v1/rerank", "", reflect.TypeFor[rerankRequest]())
}

func TestBodiesAreBounded(t *testing.T) {
	// By itself one in 1009, and those that once took too much.  BODIES_PART=i/n: one in n, all of them for i from 0 to n-1 (make test-bodies).  BODIES_ONLY=systemone: those of one route or model
	part, parts, sample := 0, 1009, true
	if v := os.Getenv("BODIES_PART"); v != "" {
		if n, _ := fmt.Sscanf(v, "%d/%d", &part, &parts); n != 2 {
			t.Fatal("BODIES_PART=i/n")
		}
		sample = false
	}
	once := map[string]bool{}
	for _, name := range []string{
		`systemone kev .questions.sZz.criteria: 55 lists around a list of 0`,
		`systemone kev .questions.qZz.criteria.true[0]: object of 0, at most 130000`,
		`systemone kev .state.a[1].b: 55 lists around a text of "€"`,
		`systemone kev .state: 55 lists around rows of -1.5e-7`, // (these two only while what is written for the model has a limit)
		`systemone kev .questions.rZz.criteria.aZz: 30 lists around rows of -1.5e-7`,
		`tools chatml .tools[0].function.parameters.properties.a.description: text of "€"`,
		`tools qwen35 .tools[0].function.parameters.required: object of null, at most 32000`,
		`tools gemma4 .tools[0].function.parameters.type: a name of "\x7f"`,
		`rerank .documents: list of texts of "€"`,
		`embeddings .input: list of texts of "€"`,
		`chat .logit_bias: a name of "\x7f"`,
	} {
		once[name] = true
	}
	var all []weighed
	number := 0
	for _, o := range ordinaries {
		if !strings.HasPrefix(strings.TrimSpace(o.name+" "+o.model), os.Getenv("BODIES_ONLY")) {
			continue
		}
		sc := newScale(t, o.model)
		if w := sc.weigh(o.path, []byte(o.body)); w.code != 0 {
			t.Fatalf("%s %s: the ordinary request has %d", o.name, o.model, w.code)
		}
		bodiesOf(t, o, func(what string, body func() []byte) {
			what = strings.TrimSpace(o.name+" "+o.model) + " " + what
			known := sample && once[what]
			delete(once, what)
			if number++; number%parts != part && !known {
				return
			}
			b := body()
			if len(b) > bodyMost {
				return
			}
			w := sc.weigh(o.path, b)
			for i := 0; i < 2 && w.busy > busyMost; i++ {
				w.busy = min(w.busy, sc.weigh(o.path, b).busy)
			}
			w.what = what
			if n := int64(sc.s.pending.max); w.reading*n > readingMost {
				w.together = sc.together(o.path, b)
				for i := 0; i < 4 && w.together > readingMost; i++ { // (what is allocated while the collector marks counts as in use: the more, the busier the machine)
					w.together = min(w.together, sc.together(o.path, b))
				}
				if w.together > readingMost {
					t.Errorf("%s: %d MiB to read %d at a time (%d)", w.what, w.together>>20, n, w.code)
				}
			}
			if w.busy > busyMost {
				t.Errorf("%s: %v of a processor before it waits", w.what, w.busy)
			}
			if w.waited > waitingMost {
				t.Errorf("%s: %d KiB kept while it waits", w.what, w.waited>>10)
			}
			all = append(all, w)
		})
	}
	for _, by := range []func(w weighed) int64{func(w weighed) int64 { return w.reading }, func(w weighed) int64 { return w.together }, func(w weighed) int64 { return w.waited },
		func(w weighed) int64 { return int64(w.busy) }} {
		sort.SliceStable(all, func(i, j int) bool { return by(all[i]) > by(all[j]) })
		for _, w := range all[:min(len(all), 12)] {
			t.Logf("%7d KiB read, %4d MiB together, %6d KiB waiting, %5d ms, %3d: %s", w.reading>>10, w.together>>20, w.waited>>10, w.busy.Milliseconds(), w.code, w.what)
		}
	}
	for name := range once {
		if !strings.HasPrefix(name, os.Getenv("BODIES_ONLY")) {
			continue
		}
		t.Errorf("no body is called %s any more", name)
	}
	t.Logf("%d bodies of %d", len(all), number)
}
