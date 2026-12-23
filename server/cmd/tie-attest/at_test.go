package main

import (
	"testing"
	"time"
)

func TestParseAt(t *testing.T) {
	for s, want := range map[string]time.Time{
		"":                          {},
		"2026-12-22":                time.Date(2026, 12, 22, 0, 0, 0, 0, time.UTC),
		"2026-12-22T21:00:00Z":      time.Date(2026, 12, 22, 21, 0, 0, 0, time.UTC),
		"2026-12-22T13:00:00-08:00": time.Date(2026, 12, 22, 21, 0, 0, 0, time.UTC),
	} {
		if got, err := parseAt(s); err != nil || !got.Equal(want) {
			t.Errorf("%q: %v %v, want %v", s, got, err, want)
		}
	}
	if _, err := parseAt("soon"); err == nil {
		t.Error("soon accepted")
	}
}
