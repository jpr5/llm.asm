//go:build nofetch

package main

import (
	"bytes"
	"io"
	"log/slog"
	"strings"
	"testing"
)

// The server of an image that carries its model says so when it is told to download one, and
// stops; without that it listens as every other does.
func TestNoFetch(t *testing.T) {
	c, _, err := parseConfig([]string{"-listen", "127.0.0.1:0"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"", "TIE_MODEL_URL", "TIE_PLE_URL", "TIE_MTP_URL"} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("TIE_MODEL_URL", "") // (as the server-fetch image sets TIE_PLE_URL for a model without a table)
			t.Setenv("TIE_PLE_URL", "")
			if name != "" {
				t.Setenv(name, "https://example.com/m?sig=SECRET")
			}
			var log bytes.Buffer
			listen, status := fetchFiles(&c, nil, slog.New(slog.NewTextHandler(&log, nil)))
			if name != "" {
				if listen != nil || status != 2 || !strings.Contains(log.String(), name+" is set") || strings.Contains(log.String(), "SECRET") {
					t.Fatalf("%d %s", status, log.String())
				}
				return
			}
			ln, err := listen()
			if err != nil || status != 0 {
				t.Fatal(status, err)
			}
			ln.Close()
		})
	}
}
