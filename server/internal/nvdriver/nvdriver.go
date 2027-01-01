// Package nvdriver knows which versions of NVIDIA's Linux driver have published holes. The driver is the host's:
// TIE brings none, so all it can do is say that the one it runs on is old.
package nvdriver

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Old says what is wrong with a driver's version, for a person to read. Empty: nothing that is known, or it is no
// version.
func Old(version string) string {
	have, ok := numbers(version)
	if !ok {
		return ""
	}
	bulletin, newest := 0, 0
	for branch, r := range repaired {
		bulletin, newest = max(bulletin, r.bulletin), max(newest, branch)
	}
	r, ok := repaired[have[0]]
	need, _ := numbers(r.version)
	var says []string
	if ok && less(have, need) {
		says = append(says, fmt.Sprintf("NVIDIA's driver %s has published security holes, repaired in %s (NVIDIA's security bulletin %d)", version, r.version, r.bulletin))
	}
	if ok && r.bulletin < bulletin || !ok && have[0] < newest {
		says = append(says, fmt.Sprintf("NVIDIA's security bulletin %d names no repaired version of the driver's branch %d: take a newer branch", bulletin, have[0]))
	}
	return strings.Join(says, "; ")
}

// numbers takes a version apart: 595.112.07, or 590.12.
func numbers(version string) (n [3]int, ok bool) {
	parts := strings.Split(version, ".")
	if len(parts) != 2 && len(parts) != 3 {
		return n, false
	}
	for i, p := range parts {
		v, err := strconv.ParseUint(p, 10, 16)
		if err != nil {
			return n, false
		}
		n[i] = int(v)
	}
	return n, n[0] >= 100
}

func less(a, b [3]int) bool {
	for i := range a {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return false
}

// Loaded is the version of the driver in this machine's kernel. Empty: none that this process can use.
func Loaded() string {
	if _, err := os.Stat("/dev/nvidiactl"); err != nil {
		return ""
	}
	b, err := os.ReadFile("/proc/driver/nvidia/version")
	if err != nil {
		return ""
	}
	return inProc(string(b))
}

// "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.112.07  Release Build ..."
func inProc(text string) string {
	for line := range strings.Lines(text) {
		if rest, ok := strings.CutPrefix(line, "NVRM version:"); ok {
			for _, f := range strings.Fields(rest) {
				if _, ok := numbers(f); ok {
					return f
				}
			}
		}
	}
	return ""
}
