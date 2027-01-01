package access

import (
	"path/filepath"
	"testing"
)

// A file whose access list can't be asked for counts as one that has a list: its access bits alone aren't handed on.
func TestListedUnknown(t *testing.T) {
	if !listed(filepath.Join(t.TempDir(), "none")) {
		t.Error("an error on the way to the list is taken for no list")
	}
}
