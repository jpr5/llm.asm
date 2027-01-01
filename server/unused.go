package main

// How a request is read: a field is one by its exact spelling, and is there once.  Of two values programs take the first, the last or some of
// both, so what stands in front of TIE may have looked at another one than TIE answers: such a request is refused, by the images without an
// operating system in the same words.  What a client means by itself (a tool's schema, the names of questions) isn't looked into.
//
// The fields of a request that did nothing.  Clients send many that TIE has no use for (user, store, a penalty), and one that is
// misspelled looks the same from here, so none of them is refused: the answer has a header that names them.
//
//   Tie-Unused: presence_penalty, chat_template_kwargs.preserve_thinking, messages[].name
//
// Which fields there are is what the structures say that a request is read into: a field that is added there is known here, and
// in the images without an operating system by shared/request_fields.inc, which the test of this file writes (unused.asm, unused.s).

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"slices"
	"strings"

	"llm-asm/server/internal/once"
)

const (
	unusedHeader = "Tie-Unused"
	unusedBytes  = 64  // of a name, and "..." after a longer one
	unusedMost   = 480 // bytes of all of them
)

// readLater are the fields that a request's structure keeps as they came, and what they are read into then.
var readLater = map[string]any{
	"content":         []contentPart{},
	"response_format": responseFormat{},
	"json_schema":     jsonSchemaFormat{},
	"tools":           []requestTool{},
	"tool_choice":     requestTool{},
	"steering":        steeringChoice{},
}

// responseFormat and jsonSchemaFormat are what a request says of its answer's form (structured.go).
type responseFormat struct {
	Type       string          `json:"type"`
	JSONSchema json.RawMessage `json:"json_schema"`
}

type jsonSchemaFormat struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict *bool           `json:"strict"`
}

// requestTool is what the rules read of a function (tools.rules, readtools and readchoice).
type requestTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
		Strict      bool            `json:"strict"`
	} `json:"function"`
}

// requestShapes are what the requests may have.
var requestShapes = once.Shapes{Later: readLater}

func fieldTreeOf(t reflect.Type) *once.Shape { return requestShapes.Of(t) }

// readOnce is for a body that encoding/json has read into v, with its error if a value was of another kind than its field.  It gives the
// fields without a place, and sees to it that v is what the images read of that body: encoding/json takes a name in any letters, so names
// that it takes for a field, and that aren't one, are blanked in a copy, and that is read.
func readOnce(body []byte, v any, err error) (unused string, _ error) {
	r := readFields(body, v)
	if len(r.other) > 0 {
		body = bytes.Clone(body)
		for _, d := range r.other { // a name of question marks is nobody's
			for i := range d.n {
				body[d.at+i] = '?'
			}
		}
		reflect.ValueOf(v).Elem().SetZero()
		err = json.Unmarshal(body, v)
	}
	if err == nil && r.twice {
		err = errTwice
	}
	return string(r.found), err
}

// errTwice: a field that is TIE's is there twice in one object.
var errTwice = errors.New("a field is there twice in the request body")

// readFields goes over the fields of body, a JSON text that is known to be one.
func readFields(body []byte, v any) fieldReader {
	r := fieldReader{b: body, all: body}
	r.value(fieldTreeOf(reflect.TypeOf(v)), "")
	return r
}

type fieldReader struct {
	b     []byte
	found unusedNames // that v has no place for
	twice bool        // one that it has a place for is there twice
	all   []byte      // the whole text, of which b is the rest
	other []member    // names that encoding/json would take for another one
	own   int         // in what our own reader reads, which takes names as they are (tools.go)
}

// member is where a name stands, and how long it is there.
type member struct{ at, n int }

// unusedNames is the header: each name once, in a header's characters.
type unusedNames string

func (u *unusedNames) add(name string) {
	b := []byte(name[:min(len(name), unusedBytes)])
	for i, c := range b {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || strings.IndexByte("_-.[]", c) >= 0) {
			b[i] = '?'
		}
	}
	if s := string(b); len(name) > unusedBytes {
		name = s + "..."
	} else {
		name = s
	}
	if name == "" {
		name = "?"
	}
	if *u == "" {
		*u = unusedNames(name)
		return
	}
	const dots = ", ..."
	for s := range strings.SplitSeq(string(*u), ", ") {
		if s == name || s == "..." {
			return
		}
	}
	if len(*u)+len(", ")+len(name)+len(dots) > unusedMost {
		*u += dots
		return
	}
	*u += unusedNames(", " + name)
}

func (r *fieldReader) space() byte {
	for len(r.b) > 0 && (r.b[0] == ' ' || r.b[0] == '\n' || r.b[0] == '\t' || r.b[0] == '\r') {
		r.b = r.b[1:]
	}
	if len(r.b) == 0 {
		return 0
	}
	return r.b[0]
}

// text is past a text, and returns what is between its quotes.
func (r *fieldReader) text() []byte {
	r.b = r.b[1:]
	for i := 0; ; i++ {
		n := bytes.IndexAny(r.b[min(i, len(r.b)):], "\"\\")
		if n < 0 {
			t := r.b
			r.b = nil
			return t
		}
		if i += n; r.b[i] == '"' {
			t := r.b[:i]
			r.b = r.b[i+1:]
			return t
		}
		i++ // (what the backslash is for)
	}
}

// skip is past a value.
func (r *fieldReader) skip() {
	for depth := 0; ; {
		switch r.space() {
		case 0:
			return
		case '"':
			r.text()
		case '{', '[':
			depth++
			r.b = r.b[1:]
		case '}', ']':
			depth--
			r.b = r.b[1:]
		case ',', ':':
			r.b = r.b[1:]
		default:
			n := bytes.IndexAny(r.b, ",:]} \t\r\n")
			if n < 0 {
				n = len(r.b)
			}
			r.b = r.b[n:]
		}
		if depth <= 0 {
			return
		}
	}
}

func (r *fieldReader) value(f *once.Shape, at string) {
	c := r.space()
	if f != nil && f.Each != nil && c == '[' {
		r.b = r.b[1:]
		for {
			switch r.space() {
			case 0:
				return
			case ']':
				r.b = r.b[1:]
				return
			case ',':
				r.b = r.b[1:]
				continue
			}
			r.value(f.Each, at+"[]")
		}
	}
	if f == nil || f.Names == nil || c != '{' {
		r.skip()
		return
	}
	if at != "" {
		at += "."
	}
	r.b = r.b[1:]
	var seen []string
	for {
		switch r.space() {
		case ',':
			r.b = r.b[1:]
			continue
		case '}':
			r.b = r.b[1:]
			return
		case '"':
		default: // (no JSON)
			r.b = nil
			return
		}
		m := member{at: len(r.all) - len(r.b) + 1}
		name := string(r.text())
		m.n = len(name)
		if r.space() == ':' {
			r.b = r.b[1:]
		}
		null := r.space() == 'n'
		escaped := strings.Contains(name, `\`)
		if escaped && json.Unmarshal(r.all[m.at-1:min(m.at+m.n+1, len(r.all))], &name) != nil {
			name = ""
		}
		sub, known := f.Names[name]
		if known {
			r.twice = r.twice || slices.Contains(seen, name)
			seen = append(seen, name)
			if name == "tools" || name == "tool_choice" {
				r.own++
				r.value(sub, at+name)
				r.own--
			} else {
				r.value(sub, at+name)
			}
			continue
		}
		if r.own == 0 && f.Other(name) != "" {
			r.other = append(r.other, m)
		}
		if !null && !escaped { // (null is as if it weren't there, and nobody misspells a name in escapes)
			r.found.add(at + name)
		}
		r.skip()
	}
}

// sayUnused names them in the answer's header.
func sayUnused(h http.Header, names string) {
	if names == "" {
		return
	}
	u := unusedNames(h.Get(unusedHeader))
	if u == "" {
		u = unusedNames(names)
	} else {
		u.add(names)
	}
	h.Set(unusedHeader, string(u))
}

// steeringChoice is a request's "steering" when it is more than a name.
type steeringChoice struct {
	Name     *string         `json:"name"`
	Strength json.RawMessage `json:"strength"`
}
