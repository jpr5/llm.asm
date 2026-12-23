//go:build !linux

package nvgpu

import "errors"

// Open: NVIDIA's driver is asked on Linux only.
func Open() (*GPU, error) { return nil, errors.New("an NVIDIA GPU's report: only on Linux") }
