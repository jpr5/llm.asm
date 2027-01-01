//go:build !nostructured

package main

import (
	"os"
	"strings"
	"testing"
)

// An engine without the module that writes JSON, behind a server that has it: what needs a grammar is refused with the engine's own line, by one
// request after the other and by several slots, and other requests are answered.
func TestIntegrationEngineWithoutStructured(t *testing.T) {
	if os.Getenv("STRUCTURED_ENGINE") != "plain" {
		t.Skip("STRUCTURED_ENGINE isn't set: make test-structured-refused")
	}
	e := integrationEnv(t)
	for _, slots := range []int{1, 3} {
		_, _, ts := startRealSlots(t, e, slots)
		for range 2 {
			for _, more := range []string{`"response_format":{"type":"json_object"}`, `"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}`,
				`"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`} {
				resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":4,`+more+`}`)
				said, _ := m["error"].(map[string]any)
				if msg, _ := said["message"].(string); resp.StatusCode != 400 || !strings.Contains(msg, "this engine was built without structured output (make STRUCTURED=1)") {
					t.Errorf("%d slots, %s: %d %v", slots, more, resp.StatusCode, m)
				}
			}
			if resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":4}`); resp.StatusCode != 200 {
				t.Errorf("%d slots: %d %v", slots, resp.StatusCode, m)
			}
		}
	}
}
