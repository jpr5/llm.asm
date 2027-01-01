package once

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestOnce(t *testing.T) {
	for s, good := range map[string]bool{
		`{}`: true, `7`: true, `"a"`: true, `[]`: true, `[{"a":1},{"a":2}]`: true, `{"a":{"a":{"a":"a"}},"b":["a","a"]}`: true, `{"a":"b","b":"a"}`: true,
		`{"a":1,"a":1}`: false, `{"a":1,"A":2}`: true /* two names, and v has neither */, `{"a":1,"\u0061":2}`: false, `{"k":1,"` + "\u212a" + `":2}`: true,
		`[1,[{"x":{"b":[],"c":{},"b":null}}]]`: false, `{"a":[{}],"b":{"c":1},"a":2}`: false, `{"":1,"":2}`: false,
	} {
		var v any
		if err := Unmarshal([]byte(s), &v); (err == nil) != good {
			t.Errorf("%s: %v", s, err)
		}
		if m, err := Members([]byte(s)); s[0] == '{' && good && s != `{"a":1,"A":2}` && !strings.Contains(s, "\u212a") && (err != nil || len(m) > 2) {
			t.Errorf("%s: %v, %v", s, m, err)
		}
	}
	for _, s := range []string{``, `{`, `{"a"`, `{"a":1`, `{"a":1}}`, `[`, `]`} {
		if Unmarshal([]byte(s), new(json.RawMessage)) == nil {
			t.Errorf("%q is taken", s)
		}
	}
}

// folded and strings.EqualFold agree, letters with three forms among them.
func TestFolded(t *testing.T) {
	for _, p := range [][2]string{{"choices", "Choices"}, {"choices", "choiceſ"}, {"key", "\u212aey"}, {"σ", "ς"}, {"a", "b"}, {"choices", "choice"}, {"", ""}} {
		if (folded(p[0]) == folded(p[1])) != strings.EqualFold(p[0], p[1]) {
			t.Errorf("%q and %q", p[0], p[1])
		}
	}
	for _, raw := range []string{`{"text":1,"Text":2}`, "{\"k\":1,\"\u212a\":2}", `{"a":1,"a":2}`} {
		if _, err := Members([]byte(raw)); err == nil {
			t.Errorf("taken: %s", raw)
		}
	}
}

// A field is one by its exact spelling, however deep it is.
func TestSpelling(t *testing.T) {
	type inner struct {
		Key string `json:"key"`
	}
	type outer struct {
		inner
		Model string            `json:"model"`
		List  []inner           `json:"list"`
		Map   map[string]*inner `json:"map"`
		Raw   json.RawMessage   `json:"raw"`
		Any   any               `json:"any"`
		Not   string            `json:"-"`
		Self  *outer            `json:"self"`
	}
	for s, good := range map[string]bool{
		`{"model":"a","key":"b","list":[{"key":"a"},{}],"map":{"Key":{"key":"a"},"key":null},"raw":{"Model":1,"Key":2},"any":{"Key":1},"not":1,"Not":2,"other":3}`: true,
		`{"Model":"a"}`: false, `{"MODEL":"a","model":"b"}`: false, `{"m\u004Fdel":"a"}`: false, `{"Key":"a"}`: false, `{"list":[{},{"KEY":"a"}]}`: false,
		`{"map":{"x":{"Key":"a"}}}`: false, `{"map":{"x":{"key":"a"}},"\u212aey":"a"}`: false, `{"list":[[],{"key":""}]}`: false, `{"List":[]}`: false,
	} {
		if err := Unmarshal([]byte(s), new(outer)); (err == nil) != good {
			t.Errorf("%s: %v", s, err)
		}
		if err := AnySpelling([]byte(s), new(any)); err != nil {
			t.Errorf("%s: %v", s, err)
		}
	}
}
