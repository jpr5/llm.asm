package main

import (
	"bytes"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"llm-asm/server/internal/stdout"
	"os"
	"strings"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/once"
)

type gpuFile struct {
	attest.GPUReport
	Nonce string `json:"nonce"` // hex, what the GPU was asked with
}

// readGPUFile reads GPU reports: one {"report", "chain", "nonce"}, or the list
// NVIDIA's tools write ([{"evidence", "certificate", "nonce"}], both in
// base64).
func readGPUFile(b []byte) ([]gpuFile, error) {
	if !bytes.HasPrefix(bytes.TrimSpace(b), []byte("[")) {
		var f gpuFile
		err := once.Unmarshal(b, &f)
		return []gpuFile{f}, err
	}
	var list []struct {
		Evidence    []byte `json:"evidence"`
		Certificate string `json:"certificate"`
		Nonce       string `json:"nonce"`
	}
	if err := once.Unmarshal(b, &list); err != nil {
		return nil, err
	}
	var out []gpuFile
	for _, l := range list {
		pem, err := base64.StdEncoding.DecodeString(l.Certificate)
		if err != nil {
			return nil, fmt.Errorf("certificate: %v", err)
		}
		out = append(out, gpuFile{attest.GPUReport{Report: l.Evidence, Chain: string(pem)}, l.Nonce})
	}
	return out, nil
}

func cmdGPU(args []string) (bool, error) {
	fs := flag.NewFlagSet("gpu", flag.ExitOnError)
	file := oneOf(fs, "report", "the GPU's report and certificates (JSON), as TIE or NVIDIA's tools save them")
	nonceHex := oneOf(fs, "nonce", "the nonce you had the GPU asked with, hex; default the file's own, which doesn't show that the report is fresh")
	at := oneOf(fs, "at", atHelp)
	fetch := fs.Bool("fetch-certs", false, "get NVIDIA's reference values and revocation answers from NVIDIA, which then sees the driver, the VBIOS and the certificates' serial numbers")
	save := oneOf(fs, "save", "with --fetch-certs: the file to keep them in, for --nvidia-collateral")
	var collateral string
	nvidiaFlag(fs, &collateral)
	fs.BoolVar(&jsonOut, "json", false, "print the checks as JSON")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	if *file == "" {
		return false, fmt.Errorf("--report is required")
	}
	raw, err := os.ReadFile(*file)
	if err != nil {
		return false, err
	}
	reports, err := readGPUFile(raw)
	if err != nil {
		return false, fmt.Errorf("%s: %v", *file, err)
	}
	if len(reports) == 0 {
		return false, fmt.Errorf("%s has no report", *file)
	}
	now, err := parseAt(*at)
	if err != nil {
		return false, err
	}
	if *save != "" && (!*fetch || len(reports) > 1) {
		return false, fmt.Errorf("--save goes with --fetch-certs and one report")
	}
	all := true
	for i, f := range reports {
		n := *nonceHex
		if n == "" {
			n = f.Nonce
		}
		nonce, err := hex.DecodeString(strings.TrimSpace(n))
		if err != nil || len(nonce) != 32 {
			return false, fmt.Errorf("the nonce must be 32 bytes of hex (--nonce)")
		}
		exp := verify.Expect{Nonce: nonce, Now: now}
		nv, err := nvidia(&f.GPUReport, collateral, "", *fetch, now)
		if err != nil {
			return false, err
		}
		if nv != nil {
			exp.GPUReference = nv
			if *save != "" {
				if err := writeNVIDIA(*save, nv); err != nil {
					return false, err
				}
			}
		}
		title := "GPU measurements, not compared with NVIDIA's published values"
		if nv != nil {
			title = "GPU measurements"
		}
		res, ms := verify.VerifyGPU(&f.GPUReport, exp)
		if *nonceHex == "" {
			res.Checks = append(res.Checks, verify.Check{Status: "warn", What: "the nonce is the file's own: nothing shows when this report was made"})
		}
		show(fmt.Sprintf("GPU report %d of %d in %s", i+1, len(reports), *file), res)
		if jsonOut {
			b, _ := json.Marshal(map[string]any{"section": title, "measurements": ms})
			stdout.Println(string(b))
		} else {
			stdout.Printf("  %s:\n", title)
			for _, m := range ms {
				stdout.Printf("    %2d %s\n", m.Index, m.Value)
			}
		}
		all = all && res.OK()
	}
	if !jsonOut {
		if all {
			stdout.Println("A key NVIDIA certified for a GPU signed this report.  It says nothing about any answer.")
		} else {
			stdout.Println("NOT verified")
		}
	}
	return all, nil
}
