//go:build nostructured

package main

import (
	"encoding/json"
	"strings"
	"testing"
)

// A server without the module refuses a request that wants more than text, in one line that says why.
func TestWithoutStructured(t *testing.T) {
	for in, refused := range map[string]bool{
		``: false, `null`: false, `[]`: false, `{"type":"text"}`: false, `{}`: true, `7`: true, `{"type":7}`: true, `{"type":"json_object"}`: true,
		`{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}}`: true,
	} {
		g, e := parseResponseFormat(json.RawMessage(in))
		if g != nil || refused != (e != nil) || e != nil && (e.status != 400 || e.param != "response_format" || !strings.Contains(e.msg, "built without structured output (make STRUCTURED=1)")) {
			t.Errorf("%s: %+v, %+v", in, g, e)
		}
	}
}
