// Command tie-crc writes and checks model check files (server/internal/modelcrc):
// one CRC32C per block of a model file, read by the server and the bare-metal
// images at load to refuse a damaged file.
//
//	tie-crc write [-block BYTES] [-part BYTES] [-o OUT] MODEL    writes MODEL.crc (or OUT)
//	tie-crc check [-crc FILE] MODEL                checks MODEL against MODEL.crc (or FILE)
//
// -part: a model longer than that is stored on a bare-metal volume in parts of
// that many bytes (aarch64/baremetal/mkimage.sh cuts it so).
//
// Exit status 0 when the file is written or matches, 1 when it does not
// match, 2 on usage errors and unreadable files.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"llm-asm/server/internal/modelcrc"
	"llm-asm/server/internal/stdout"
)

func main() {
	code := run(os.Args[1:], stdout.Std, os.Stderr)
	if err := stdout.Missing(); err != nil && code == 0 {
		fmt.Fprintln(os.Stderr, "tie-crc:", err)
		code = 1
	}
	os.Exit(code)
}

func run(args []string, out, errw io.Writer) int {
	usage := func() int {
		fmt.Fprintln(errw, "usage: tie-crc write [-block BYTES] [-part BYTES] [-o OUT] MODEL\n       tie-crc check [-crc FILE] MODEL")
		return 2
	}
	if len(args) < 1 {
		return usage()
	}
	fs := flag.NewFlagSet("tie-crc "+args[0], flag.ContinueOnError)
	fs.SetOutput(errw)
	switch args[0] {
	case "write":
		block := fs.Int("block", modelcrc.DefaultBlock, "block size in bytes: a power of two, 4096 to 8388608")
		part := fs.Int64("part", 0, "bytes of a part, for a longer model on a bare-metal volume (0: one file)")
		o := fs.String("o", "", "output file (default MODEL.crc)")
		if fs.Parse(args[1:]) != nil || fs.NArg() != 1 {
			return usage()
		}
		model := fs.Arg(0)
		s, err := modelcrc.Build(model, *block)
		if err != nil {
			fmt.Fprintln(errw, "tie-crc:", err)
			return 2
		}
		if *part != 0 {
			if err := s.Split(*part); err != nil {
				fmt.Fprintln(errw, "tie-crc:", err)
				return 2
			}
		}
		if *o == "" {
			*o = model + modelcrc.Suffix
		}
		if err := modelcrc.WriteFile(*o, s); err != nil {
			fmt.Fprintln(errw, "tie-crc:", err)
			return 2
		}
		fmt.Fprintf(out, "%s: %d bytes, %d blocks of %d", *o, s.Size, len(s.CRCs), s.Block)
		if s.Part != 0 {
			fmt.Fprintf(out, ", in %d parts of %d", s.Parts(), s.Part)
		}
		fmt.Fprintln(out)
		return 0
	case "check":
		c := fs.String("crc", "", "check file (default MODEL.crc)")
		if fs.Parse(args[1:]) != nil || fs.NArg() != 1 {
			return usage()
		}
		model := fs.Arg(0)
		if *c == "" {
			*c = model + modelcrc.Suffix
		}
		b, err := os.ReadFile(*c)
		if err != nil {
			fmt.Fprintln(errw, "tie-crc:", err)
			return 2
		}
		s, err := modelcrc.Parse(b)
		if err != nil {
			fmt.Fprintf(errw, "tie-crc: %s: %v\n", *c, err)
			return 1
		}
		if err := modelcrc.Check(model, s); err != nil {
			fmt.Fprintln(errw, "tie-crc:", err)
			var m *modelcrc.MismatchError
			if errors.As(err, &m) {
				return 1
			}
			return 2
		}
		fmt.Fprintf(out, "%s: verified (%d blocks of %d)\n", model, len(s.CRCs), s.Block)
		return 0
	}
	return usage()
}
