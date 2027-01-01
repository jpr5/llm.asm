//go:build hopper

package gpucc

// Hopper's classes (H100, H200), for a test build (scripts/gpu/cc.sh, HOPPER=1).
const (
	ClassCopy    = 0xc8b5
	ClassCompute = 0xcbc0

	ClassDoorbell = 0xc661 // the CPU's, through BAR1, as NVIDIA's memory driver takes it there

	DriverCounts = true // the driver counts what a channel's keys have done, and says when new ones are due (docs/GPU-CC.md)
)
