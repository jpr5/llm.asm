package imagebuild

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Whether a template that is not known by its hash renders as a known one takes a
// jinja2, and it has to be the one that Hugging Face and scripts/tie use: another
// implementation could render the unknown one differently, and "the same" would then
// mean nothing. So this step, and no other, needs Python.
//
//go:embed known/render.py
var renderPy string

var errNoJinja = &Refused{[]string{"testing a chat template needs jinja2 (pip install jinja2), or name its family with --template-as"}}

var templateSeconds = 30 // of processor time

type rendering struct {
	Cases       int
	Differences []*string // from each known template, nil where every case is the same
}

// renderTemplate compares a template with the known ones. The template is a program out
// of the model file: it runs in jinja2's sandbox, where it reads the test conversations
// and nothing else, with a limit on its time and, on Linux, its memory.
func renderTemplate(tpl []byte, known []knownTemplate) (*rendering, error) {
	python, err := exec.LookPath("python3")
	if err != nil {
		return nil, errNoJinja
	}
	if python, err = filepath.Abs(python); err != nil {
		return nil, err
	}
	q := struct {
		Template []byte   `json:"template"`
		Known    [][]byte `json:"known"`
		Seconds  int      `json:"seconds"`
	}{Template: tpl, Seconds: templateSeconds}
	for _, k := range known {
		q.Known = append(q.Known, k.text)
	}
	in, err := json.Marshal(q)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	c := exec.CommandContext(ctx, python, "-c", renderPy)
	c.Dir = filepath.VolumeName(python) + string(filepath.Separator) // no module of the folder tie runs in
	var out, stderr bytes.Buffer
	c.Stdin, c.Stdout, c.Stderr = bytes.NewReader(in), &out, &stderr
	if err := c.Run(); err != nil {
		var x *exec.ExitError
		switch {
		case ctx.Err() != nil:
			return nil, refuse("the chat template was still rendering after two minutes")
		case errors.As(err, &x) && x.ExitCode() == 3:
			return nil, errNoJinja
		case len(bytes.TrimSpace(stderr.Bytes())) == 0:
			return nil, refuse("the chat template does not come to an end in %d seconds and 1024 MiB of memory", templateSeconds)
		}
		l := strings.Split(strings.TrimSpace(stderr.String()), "\n")
		return nil, refuse("%s", l[len(l)-1])
	}
	r := &rendering{}
	if err := json.Unmarshal(out.Bytes(), r); err != nil || len(r.Differences) != len(known) {
		return nil, refuse("the chat template test gave no result")
	}
	return r, nil
}
