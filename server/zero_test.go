// What a setting of 0, or without a value, does.
package main

import (
	"io"
	"os"
	"regexp"
	"strings"
	"testing"
)

// Every setting of the server that is a number or a time, from its own list of options.  0 is refused, or the setting's line says what it
// does; a variable that is there with nothing in it (a secret that didn't arrive, a chart's empty field) is refused
// and never 0, or its line says what it does when it isn't given.
func TestSettingsOfNothing(t *testing.T) {
	var usage strings.Builder
	parseConfig([]string{"-h"}, &usage)
	named := regexp.MustCompile(`(?s)\n  -([a-z0-9-]+)[^\n]*\n\s+([^\n]*?\(env ([A-Z0-9_]+)(?:, default ([^)]*))?\)[^\n]*)`)
	means := regexp.MustCompile(`(?i)\b0\b|\bnone\b`)
	numbers, zeros := 0, 0
	for _, m := range named.FindAllStringSubmatch(usage.String(), -1) {
		name, says, env := m[1], m[2], m[3]
		t.Setenv(env, "zzz") // only a number or a time refuses that because of its form
		_, _, err := parseConfig(nil, io.Discard)
		if err == nil || !strings.Contains(err.Error(), env+`="zzz"`) {
			os.Unsetenv(env)
			continue
		}
		numbers++
		t.Setenv(env, "")
		if _, _, err := parseConfig(nil, io.Discard); err == nil && !strings.Contains(strings.ToLower(says), "not given") {
			t.Errorf("%s with nothing in it is taken", env)
		}
		t.Setenv(env, "0")
		if _, _, err := parseConfig(nil, io.Discard); err == nil {
			if zeros++; !means.MatchString(says) {
				t.Errorf("-%s 0 is taken, and its line doesn't say what that does: %s", name, says)
			}
		}
		os.Unsetenv(env) // (t.Setenv puts back what was there)
	}
	if numbers < 20 || zeros == 0 {
		t.Errorf("only %d settings are numbers or times, %d of them take 0:\n%s", numbers, zeros, usage.String())
	}
}
