//go:build !linux && !darwin

package access

import "errors"

// Free: not known here.
func Free(string) (int64, error) { return 0, errors.ErrUnsupported }
