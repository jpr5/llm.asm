//go:build splitting

package main

// tie serve --split: the half of serve.go for a model on several machines.  A module, as in the server and the engines: a tie has it when it
// is built with -tags splitting (make SPLITTING=1).

import (
	"errors"
	"fmt"
	"os"
	"strings"

	"llm-asm/server/internal/splitnet"
)

const splitBuilt = true

// noSplitting is what a program without the module says of itself. In two pieces: this one has it, and must not be taken for one.
var noSplitting = strings.Join([]string{"built without", "splitting"}, " ")

// place is what --split, --at and --key say.
func (o *serveOptions) place() (err error) {
	if o.me, o.n, o.at, err = splitnet.Parse(o.split, o.at); err != nil {
		return fmt.Errorf("--split, --at: %w", err)
	}
	if o.key != "" {
		o.secret, err = splitnet.Secret(o.key)
	}
	return err
}

// code: machine 1 makes the secret and shows it on its terminal, the others ask for it on theirs. It goes nowhere else: not into an
// argument, a log or a file.
func (o *serveOptions) code() error {
	tty, err := os.OpenFile("/dev/tty", os.O_RDWR, 0)
	if err != nil {
		return errors.New("there is no terminal to show or to ask for the code: give every machine the same --key FILE (head -c 32 /dev/urandom > FILE)")
	}
	defer tty.Close()
	if o.me == 0 {
		var code string
		o.secret, code = splitnet.NewCode()
		fmt.Fprintf(tty, "The other machines ask for this code. Whoever has it can join and read along:\n\n  %s\n\n", code)
		return nil
	}
	for range 3 {
		fmt.Fprint(tty, "The code that machine 1 shows: ")
		line, err := readHidden(tty)
		fmt.Fprintln(tty)
		if err != nil {
			return err
		}
		if o.secret = splitnet.ParseCode(line); o.secret != nil {
			return nil
		}
		fmt.Fprintln(tty, "That is no code: it has 52 letters and digits, in groups of 4.")
	}
	return errors.New("no code was given")
}

// missing asks machine 1 what this machine lacks.
func (o *serveOptions) missing() error {
	ctx, cancel := interruptible()
	defer cancel()
	same, err := splitnet.Ask(ctx, splitnet.Config{Me: o.me, N: o.n, At: o.at, Secret: o.secret})
	if err != nil {
		return fmt.Errorf("%s: no such file here, and machine 1 at %s doesn't say which one it has: %w", o.model, o.at, err)
	}
	for _, s := range same {
		if sum, ok := strings.CutPrefix(s, "model (SHA-256): "); ok {
			return fmt.Errorf("%s: no such file here. Every machine needs the whole model file; machine 1's has the SHA-256 %s", o.model, sum)
		}
	}
	return fmt.Errorf("%s: no such file here. Every machine needs the whole model file", o.model)
}
