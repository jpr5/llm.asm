// Package modules is the list of the modules that a build has or hasn't (modules.tsv; README.md says what a column is).
package modules

import (
	_ "embed"
	"slices"
	"strings"
)

//go:embed modules.tsv
var table string

// Module is a line of it.
type Module struct {
	Name, Variable string
	Published      bool   // the images that TIE publishes have it
	Choice         bool   // tie build has an option for it, so a release has every program with it and without it
	Docs           string // the file
	What           string // "the module that " + What
	parts          []string
}

// All of them, in the list's order.
var All = read(table)

func read(table string) (all []Module) {
	lines := strings.Split(strings.TrimSuffix(table, "\n"), "\n")
	columns := strings.Split(lines[0], "\t")
	for _, l := range lines[1:] {
		f := strings.Split(l, "\t")
		of := func(column string) string { return f[slices.Index(columns, column)] }
		all = append(all, Module{Name: of("name"), Variable: of("variable"), Published: of("published") == "1", Choice: of("option") != "-", Docs: "docs/" + of("docs"), What: of("what"),
			parts: strings.Split(of("parts"), ",")})
	}
	return all
}

// Can: a program of this name can have the module.
func (m Module) Can(part string) bool { return m.parts[0] == "all" || slices.Contains(m.parts, part) }
