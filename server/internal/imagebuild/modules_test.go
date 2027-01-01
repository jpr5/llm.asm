package imagebuild

import (
	"reflect"
	"testing"
)

// The list and Modules have the same modules.
func TestModules(t *testing.T) {
	if n := reflect.TypeFor[Modules]().NumField(); n != len(all) {
		t.Errorf("Modules has %d fields, and the list %d modules", n, len(all))
	}
	for i, x := range all {
		var m Modules
		if *x.in(&m) = true; !reflect.ValueOf(m).Field(i).Bool() {
			t.Errorf("%s is another field of Modules", x.Name)
		}
	}
}
