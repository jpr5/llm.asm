package steer

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// weightless' own 27 tests of its file reader (tests/steer/theirs.py wrote down each file and what that reader says of it).
// Where the two differ it is because the format allows what that reader has no use for; each case says why.
func TestTheirs(t *testing.T) {
	b, err := os.ReadFile("../../../tests/steer/weightless/container.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Test  string
		File  []byte
		Taken bool
		Says  string
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	differ := map[string]string{
		"test_additive_mode_is_fatal":              "glp.mode is project or add, and a reader fails on one it does not implement: add works here",
		"test_missing_mode_is_fatal":               "reader rule 1: an absent glp.mode is add. Taken with a warning",
		"test_wrong_hook_point_is_fatal":           "reader rule 3: a reader fails at a place it does not apply at. This one is ffn_out_pre_residual, which works here",
		"test_hook_argument_is_enforced":           "the file is a good one; the test asks that reader for it at another place",
		"test_unimplemented_spec_version_is_fatal": "version 4 works here",
	}
	seen := map[string]bool{}
	for _, c := range cases {
		seen[c.Test] = true
		f, err := Parse(c.File)
		_, other := differ[c.Test]
		if (err == nil) != (c.Taken || other) {
			t.Errorf("%s: %v; weightless takes it: %v (%s)", c.Test, err, c.Taken, c.Says)
		}
		if other && c.Taken {
			t.Errorf("%s: weightless takes it now, so it is no difference any more", c.Test)
		}
		if c.Test == "test_missing_mode_is_fatal" && !strings.Contains(strings.Join(f.Warnings, "\n"), "are ADDED") {
			t.Errorf("no word of an absent glp.mode: %q", f.Warnings)
		}
	}
	if len(cases) != 27 || len(seen) != 27 {
		t.Errorf("%d files of %d tests, and there were 27", len(cases), len(seen))
	}
}
