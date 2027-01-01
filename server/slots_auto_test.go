package main

import (
	"io"
	"slices"
	"testing"
)

// TIE_SLOTS=auto (the NVIDIA container's own setting) reaches the GPU engine as it is; for another engine it is the default of four. A
// number is passed on to both, and the server is ready for four either way: the queue follows what the engine reports.
func TestSlotsAuto(t *testing.T) {
	parse := func(engine, slots string) (Config, error) {
		t.Setenv("TIE_SLOTS", slots)
		c, _, err := parseConfig([]string{"-engine", engine, "-model", "m.gguf"}, io.Discard)
		return c, err
	}
	for _, c := range []struct {
		engine, set, argv string
		slots             int
	}{
		{"/tie-gpu", "auto", "auto", 4}, {"/tie-gpu", "8", "8", 8}, {"/tie-gpu", "4", "4", 4}, {"/tie-gpu", "1", "", 1},
		{"/asm-llm", "auto", "4", 4}, {"/asm-llm", "8", "8", 8}, {"/asm-llm", "1", "1", 1}, // (it says only then that it keeps prompts)
	} {
		cfg, err := parse(c.engine, c.set)
		if err != nil {
			t.Fatalf("%s %q: %v", c.engine, c.set, err)
		}
		argv, got := engineArgvThreads(cfg, 1), ""
		if i := slices.Index(argv, "--slots"); i >= 0 {
			got = argv[i+1]
		}
		if got != c.argv || cfg.Slots != c.slots {
			t.Errorf("%s TIE_SLOTS=%q: --slots %q and %d slots, not %q and %d", c.engine, c.set, got, cfg.Slots, c.argv, c.slots)
		}
	}
	for _, s := range []string{"0", "17", "-1", "Auto"} {
		if cfg, err := parse("/tie-gpu", s); err == nil {
			t.Errorf("TIE_SLOTS=%s is taken, as %d", s, cfg.Slots)
		}
	}
}
