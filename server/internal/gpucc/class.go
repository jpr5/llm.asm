//go:build !hopper

package gpucc

// Blackwell's classes (GB20x).
const (
	ClassCopy    = 0xcab5
	ClassCompute = 0xcec0

	ClassDoorbell = 0xc461 // the CPU's, through BAR0

	DriverCounts = false // the client counts what its keys have done, and asks for new ones
)
