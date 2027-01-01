package nvdriver

import (
	"strings"
	"testing"
)

func TestOld(t *testing.T) {
	const none = "names no repaired version"
	for _, c := range []struct{ version, says string }{
		{"595.112.13", ""},
		{"595.112.12", "repaired in 595.112.13"},
		{"595.112.07", "repaired in 595.112.13"},
		{"595.91.99", "repaired in 595.112.13"}, // 91 is less than 112, though not as text
		{"595.113", ""},
		{"595.9", "repaired in 595.112.13"},
		{"580.196.11", ""},
		{"580.95.05", "repaired in 580.196.11"},
		{"610.43.02", "repaired in 610.57.04 (NVIDIA's security bulletin 5861); NVIDIA's security bulletin 5950 names no"},
		{"610.57.04", none},
		{"535.309.01", none},
		{"470.256.02", none},
		{"620.73.04", ""},
		{"625.10", ""}, // newer than the list
		{"", ""}, {"595", ""}, {"unknown", ""}, {"595.112.07\nx", ""}, {"595.1.2.3", ""},
	} {
		got := Old(c.version)
		if (got == "") != (c.says == "") || !strings.Contains(got, c.says) {
			t.Errorf("%q: %q, want %q", c.version, got, c.says)
		}
	}
}

func TestRepaired(t *testing.T) {
	for b, r := range repaired {
		if n, ok := numbers(r.version); !ok || n[0] != b || r.bulletin == 0 {
			t.Errorf("branch %d: %+v", b, r)
		}
	}
}

func TestInProc(t *testing.T) {
	for proc, want := range map[string]string{
		"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.112.07  Release Build  (dvs-builder@U22)  Tue\nGCC version:  gcc version 13.3.0 (Ubuntu)\n": "595.112.07",
		"NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.15  Tue Mar  5 22:23:56 UTC 2024\n":                                                               "550.54.15",
		"NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  610.57.04  Release Build  (buildd@x)\n":                                                        "610.57.04",
		"GCC version:  gcc version 133.3.0 (Ubuntu)\n":                                                                                                            "",
		"": "",
	} {
		if got := inProc(proc); got != want {
			t.Errorf("%q: %q, want %q", proc, got, want)
		}
	}
}
