package main

// The Intel TDX options: what a quote is held to, and Intel's collateral,
// which says whether the platform is up to date (its TCB status).

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/once"
)

// collateralFile is where verify --save keeps the collateral, beside evidence.json.
const collateralFile = "collateral.json"

type tdxFlags struct {
	mrtds, rtmrs list
	collateral   string
}

func (t *tdxFlags) flags(fs *flag.FlagSet) {
	fs.Var(&t.mrtds, "tdx-measurement", "accepted Intel TDX launch measurement (MRTD), hex (repeatable); without it only the ones TIE has seen pass on Azure, elsewhere a warning")
	fs.Var(&t.rtmrs, "rtmr", "Intel TDX: pinned RTMR value N=HEX (repeatable); on Google Cloud it needs --tdx-measurement too")
	oneVar(fs, &t.collateral, "collateral", "Intel TDX: collateral that verify --fetch-certs --save kept (default: "+collateralFile+" beside saved evidence)")
}

// expect fills in the TDX part of e. dir is where the evidence was saved, or
// empty. Collateral that was asked for and cannot be had is an error, not a
// warning.
func (t *tdxFlags) expect(e *verify.Expect, ev *attest.Evidence, dir string, fetch bool) error {
	e.TDXMeasurements = t.mrtds
	if len(t.rtmrs) > 0 {
		var err error
		if e.RTMRs, err = pins("rtmr", t.rtmrs, 3); err != nil {
			return err
		}
	}
	if t.collateral != "" && fetch {
		return fmt.Errorf("--collateral and --fetch-certs: one of them, the file's collateral or today's")
	}
	if !ev.Platform.HasTDQuote() {
		if t.collateral != "" {
			return fmt.Errorf("--collateral: the evidence is not from an Intel TDX guest")
		}
		return nil
	}
	file := t.collateral
	if file == "" && dir != "" && !fetch {
		if f := filepath.Join(dir, collateralFile); exists(f) {
			file = f
		}
	}
	switch {
	case file != "":
		b, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		e.TDXCollateral = &verify.TDXCollateral{}
		if err := once.Unmarshal(b, e.TDXCollateral); err != nil {
			return fmt.Errorf("%s: %v", file, err)
		}
	case fetch:
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		c, err := verify.FetchTDXCollateral(ctx, ev)
		if err != nil {
			return err
		}
		e.TDXCollateral = c
	}
	return nil
}

func exists(f string) bool { _, err := os.Stat(f); return err == nil }

// saveCollateral keeps c in dir; without one, a file of an earlier run there
// goes, since it would be read as this evidence's.
func saveCollateral(dir string, c *verify.TDXCollateral) error {
	f := filepath.Join(dir, collateralFile)
	if c == nil {
		if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	b, err := json.Marshal(c)
	if err != nil {
		return err
	}
	return os.WriteFile(f, b, 0o644)
}
