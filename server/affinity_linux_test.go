package main

import (
	"os"
	"regexp"
	"strconv"
	"testing"
	"unsafe"
)

// The kernel says none when there is room for fewer CPUs than it can have, so the server has as much as the engines.
func TestCPUMaskHasTheEnginesRoom(t *testing.T) {
	b, err := os.ReadFile("../shared/limits.inc")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(?m)^LM_NUM CPUMASK_BYTES, (\d+)$`).FindSubmatch(b)
	if m == nil {
		t.Fatal("shared/limits.inc has no CPUMASK_BYTES")
	}
	if want, _ := strconv.Atoi(string(m[1])); int(unsafe.Sizeof(cpuMask{})) != want {
		t.Errorf("cpuMask has %d bytes, the engines' %d", unsafe.Sizeof(cpuMask{}), want)
	}
}
