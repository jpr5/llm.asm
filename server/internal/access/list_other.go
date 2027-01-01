//go:build unix && !linux

package access

// listed: other systems' access lists aren't read here.
func listed(string) bool { return false }
