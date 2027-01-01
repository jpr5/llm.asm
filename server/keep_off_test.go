//go:build nokept

package main

import (
	"io"
	"net/http/httptest"
	"strings"
	"testing"
)

// A server without the module keeps nothing, whatever a request says, and doesn't start with a setting that wants it to.
func TestNoKept(t *testing.T) {
	key := strings.Repeat("k", 40)
	s := &Server{cfg: Config{PromptCache: keepDefault}}
	if o, e := s.ownerOf(httptest.NewRequest("POST", "/", nil), &key); o != nil || e != nil {
		t.Errorf("a key has the owner %v, %v", o, e)
	}
	for _, c := range []struct {
		args    string
		refused bool
	}{{"", false}, {"-prompt-cache off", false}, {"-prompt-cache client", true}, {"-prompt-cache key", true}, {"-prompt-cache-shares 3", true}, {"-prompt-cache-memory 64", true}} {
		_, _, err := parseConfig(append(strings.Fields(c.args), "-no-api-key"), io.Discard)
		if (err != nil) != c.refused || err != nil && !strings.Contains(err.Error(), "built without kept prompts (make KEPT=1)") {
			t.Errorf("%q: %v", c.args, err)
		}
	}
}
