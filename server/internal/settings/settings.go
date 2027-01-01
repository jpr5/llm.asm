// Package settings reads TIE's settings from the environment. Their names are in settings.tsv and
// nowhere else: a program that asks for a name that isn't there stops at once.
package settings

import (
	_ "embed"
	"os"
	"slices"
	"strings"
)

//go:embed settings.tsv
var table string

// names: who reads each
var names = func() map[string][]string {
	m := map[string][]string{}
	for l := range strings.Lines(table) {
		if f := strings.Split(strings.TrimSpace(l), "\t"); len(f) == 3 && l[0] != '#' {
			m[f[0]] = strings.Split(f[1], ",")
		}
	}
	return m
}()

// theirs: a name that isn't meant for us although it begins as ours do. Kubernetes tells every container of a service that is
// called tie or tie-something (TIE_PORT, TIE_SERVICE_HOST, TIE_PORT_80_TCP_ADDR), and the tests have some of their own.
func theirs(n string) bool {
	return strings.HasSuffix(n, "_PORT") || strings.Contains(n, "_PORT_") || strings.HasSuffix(n, "_SERVICE_HOST") || strings.HasPrefix(n, "TIE_TEST_")
}

func known(name string) string {
	if names[name] == nil {
		panic("settings.tsv has no " + name)
	}
	return name
}

// Lookup is os.LookupEnv for one of our settings.
func Lookup(name string) (string, bool) { return os.LookupEnv(known(name)) }

// Get is os.Getenv for one of our settings.
func Get(name string) string { return os.Getenv(known(name)) }

// Set sets one for the programs that this one starts.
func Set(name, value string) error { return os.Setenv(known(name), value) }

// Unknown says which names of an environment begin as ours do and are none; "": there are none. Never a value: it can be a key.
func Unknown(environ []string) string {
	var no []string
	for _, e := range environ {
		n, _, _ := strings.Cut(e, "=")
		if strings.HasPrefix(n, "TIE_") && (names[n] == nil || slices.Equal(names[n], []string{"cfg"})) && !theirs(n) {
			no = append(no, shown(n))
		}
	}
	if no == nil {
		return ""
	}
	slices.Sort(no)
	return "nothing of TIE reads " + strings.Join(no, ", ") + ": is it spelled right? The settings are in server/README.md, Configuration"
}

// shown: a name as it can stand in a log. Anything can be a variable's name.
func shown(n string) string {
	n = strings.Map(func(r rune) rune {
		if r == '_' || r >= '0' && r <= '9' || r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' {
			return r
		}
		return '?'
	}, n)
	return n[:min(len(n), 60)]
}

// Scripts is an environment for the checkout's own scripts, which tie build runs: they know its settings without TIE_ in front.
func Scripts(environ []string) []string {
	out := slices.Clone(environ)
	for _, e := range environ {
		if n, v, _ := strings.Cut(e, "="); slices.Contains(names[n], "scripts") {
			out = append(out, strings.TrimPrefix(n, "TIE_")+"="+v)
		}
	}
	return out
}
