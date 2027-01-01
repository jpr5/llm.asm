package verify

// What of the evidence shows the operating system under a container. The server says what it measured, and the hardware
// signs that it said so; but the system under it could show it other files, or hand its answers through a program of its own.
// Each platform's signature covers another part of the boot, and what of it isn't pinned is said in one place, for all of them.

import (
	"fmt"
	"strings"

	"llm-asm/server/internal/attest"
)

// checkSystem says it for a VM with an operating system. register is the value of a PCR that the platform signed, hex; "" for none.
func checkSystem(r *Result, ev *attest.Evidence, exp Expect, register func(int) string) {
	if ev.Platform == nil {
		return // said already: such evidence proves nothing about a machine
	}
	itself := "the VM's operating system is as it says"
	if ev.GPU != nil {
		itself += ", and so is the NVIDIA driver that asked the GPU"
	}
	if ev.Platform.Type == "sev-snp" {
		r.note("warn", "%s: the launch measurement is the firmware's alone, and nothing here shows what that started", itself)
		return
	}
	var open []string
	pinned := "the kernel is pinned"
	if ev.Platform.Type == attest.PlatformTDX {
		if len(exp.TDXMeasurements) == 0 {
			open = append(open, "--tdx-measurement")
		}
		for _, i := range []int{1, 2} { // the boot loader; the kernel, with its command line
			if exp.RTMRs[i] == "" {
				open = append(open, fmt.Sprintf("--rtmr %d=HEX", i))
			}
		}
	} else {
		empty := func(p int) bool { return strings.Trim(register(p), "0") == "" }
		// 4 has what the firmware started, 7 by whose keys. GRUB measures its commands and the files that it reads into 8 and 9, a
		// kernel in one file with its loader what it was given beside itself into 12 and 13: only what is there
		for _, p := range []int{4, 7, 8, 9, 12, 13} {
			if exp.PCRs[p] == "" && (p == 4 || !empty(p)) {
				open = append(open, fmt.Sprintf("--pcr %d=HEX", p))
			}
		}
		if empty(8) {
			pinned = "what the firmware started is pinned, and with it the kernel only if that is the same file"
		}
	}
	switch {
	case len(open) > 0:
		r.note("warn", "%s: not pinned here: %s", itself, strings.Join(open, ", "))
	case ev.GPU != nil:
		r.note("warn", "%s.  NVIDIA's driver is loaded from the VM's disk, which nothing here shows unless the pinned system checks it", pinned)
	default:
		r.note("info", "the VM's operating system: %s.  Its disk isn't shown unless the pinned system checks it", pinned)
	}
}
