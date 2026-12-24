package main

import (
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
)

// boot is the part of the kernel's command line that is ours. It stands in
// the signed boot file, so it is as trustworthy as this program.
type boot struct {
	verity   verity
	aws      bool // tie.cloud=aws; without it Google, with the GPU in confidential mode
	gpu      bool // false: tie.gpu=none, an image for tests without a card
	selftest bool // tie.selftest=1: try what must fail, and say so
}

// verity: tie.verity=BLOCKS:ROOT:SALT, the read-only system partition.
type verity struct {
	blocks     uint64 // of 4096 bytes; the hash tree follows them
	root, salt string // hex
}

func parseBoot(cmdline string) (boot, error) {
	b := boot{gpu: true}
	for _, w := range strings.Fields(cmdline) {
		k, v, _ := strings.Cut(w, "=")
		switch k {
		case "tie.verity":
			p := strings.Split(v, ":")
			if len(p) != 3 {
				return b, fmt.Errorf("%s: want BLOCKS:ROOT:SALT", w)
			}
			n, err := strconv.ParseUint(p[0], 10, 40)
			if err != nil || n == 0 {
				return b, fmt.Errorf("%s: number of blocks", w)
			}
			if !isHex(p[1], 32) || !isHex(p[2], 32) {
				return b, fmt.Errorf("%s: the root hash and the salt are 32 bytes each", w)
			}
			b.verity = verity{n, p[1], p[2]}
		case "tie.cloud":
			if v != "aws" {
				return b, fmt.Errorf("%s: only aws is known", w)
			}
			b.aws = true
		case "tie.gpu":
			if v != "none" {
				return b, fmt.Errorf("%s: only none is known", w)
			}
			b.gpu = false
		case "tie.selftest":
			b.selftest = v == "1"
		}
	}
	if b.verity.blocks == 0 {
		return b, errors.New("no tie.verity= on the kernel's command line")
	}
	return b, nil
}

// table is the device mapper's line for the partition dev (MAJOR:MINOR). One
// wrong block stops the machine: a program that went on with half its file
// could be steered by whoever picks the block.
func (v verity) table(dev string) string {
	return fmt.Sprintf("1 %s %s 4096 4096 %d %d sha256 %s %s 1 panic_on_corruption", dev, dev, v.blocks, v.blocks, v.root, v.salt)
}

func isHex(s string, n int) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == n
}

// settings are what the machine's owner may choose at start, in the
// instance's user data. They come from outside, so nothing else is taken from
// there: no program, no option, no file name.
type settings struct {
	token                         string
	modelURL, modelSHA, modelSize string
	modelName, ctx, exact         string
	ignored                       []string
}

func parseSettings(data string) (settings, error) {
	var s settings
	for _, line := range strings.Split(data, "\n") {
		line = strings.TrimSpace(line)
		k, v, ok := strings.Cut(line, "=")
		if !ok || strings.HasPrefix(line, "#") {
			continue
		}
		switch k {
		case "TIE_TOKEN":
			if !plain(v, 512) {
				return s, errors.New("TIE_TOKEN: 1 to 512 printable characters, no space")
			}
			s.token = v
		case "TIE_MODEL_URL":
			u, err := url.Parse(v)
			if err != nil || u.Scheme != "https" || u.Host == "" || !plain(v, 2048) {
				return s, errors.New("TIE_MODEL_URL: an https:// address")
			}
			s.modelURL = v
		case "TIE_MODEL_SHA256":
			if !isHex(v, 32) {
				return s, errors.New("TIE_MODEL_SHA256: 64 hex digits")
			}
			s.modelSHA = strings.ToLower(v)
		case "TIE_MODEL_SIZE":
			if n, err := strconv.ParseInt(v, 10, 64); err != nil || n <= 0 {
				return s, errors.New("TIE_MODEL_SIZE: a number of bytes")
			}
			s.modelSize = v
		case "TIE_MODEL_NAME":
			if !plain(v, 128) {
				return s, errors.New("TIE_MODEL_NAME: 1 to 128 printable characters, no space")
			}
			s.modelName = v
		case "TIE_CTX":
			if n, err := strconv.Atoi(v); v != "auto" && (err != nil || n < 1) {
				return s, errors.New("TIE_CTX: a number of tokens, or auto")
			}
			s.ctx = v
		case "TIE_EXACT":
			if v != "0" && v != "1" {
				return s, errors.New("TIE_EXACT: 1 (exact mode, whose answers can have receipts) or 0")
			}
			s.exact = v
		default:
			if plain(k, 64) {
				s.ignored = append(s.ignored, k)
			}
		}
	}
	if s.token == "" {
		return s, errors.New("no TIE_TOKEN: a server that anyone can use is not started")
	}
	if s.modelURL != "" && (s.modelSHA == "" || s.modelSize == "") {
		return s, errors.New("TIE_MODEL_URL needs TIE_MODEL_SHA256 and TIE_MODEL_SIZE")
	}
	return s, nil
}

func plain(s string, max int) bool {
	if s == "" || len(s) > max {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] <= ' ' || s[i] > '~' {
			return false
		}
	}
	return true
}

// serverEnv is all of the server's environment. fixed: what the image's build
// chose (/etc/tie/server.env). model: the model file in the image, or empty.
func serverEnv(b boot, s settings, fixed []string, model string) ([]string, error) {
	env := append([]string{
		"LISTEN=:8443", "ENGINE_PATH=/engine", "TMPDIR=/tmp", "HOME=/tmp",
		"TLS_CERT=/run/tie/tls.crt", "TLS_KEY=/run/tie/tls.key",
	}, fixed...)
	add := func(k, v string) {
		if v != "" {
			env = append(env, k+"="+v)
		}
	}
	add("API_KEY", s.token)
	if b.aws { // as the GPU container is set (scripts/gpu/container.sh); what the build fixed comes first, and counts
		if s.ctx == "" {
			s.ctx = "auto"
		}
		if s.exact == "" { // receipts need it
			s.exact = "1"
		}
		add("ENGINE_DEFAULT_MODE", "fast")
		add("SLOTS", "1")
	}
	add("TIE_EXACT", s.exact)
	add("CTX_LEN", s.ctx)
	add("MODEL_NAME", s.modelName)
	switch {
	case model != "":
		add("MODEL_PATH", model)
	case s.modelURL != "":
		add("MODEL_PATH", "/run/models/model.gguf")
		add("MODEL_URL", s.modelURL)
		add("MODEL_SHA256", s.modelSHA)
		add("MODEL_SIZE", s.modelSize)
	default:
		return nil, errors.New("no model: none in the image, and no TIE_MODEL_URL")
	}
	if b.aws {
		add("TIE_ATTEST", "1")
		add("ATTEST_PLATFORM", "nitrotpm")
	} else if b.gpu {
		add("TIE_ATTEST", "1")
		add("ATTEST_PLATFORM", "google-vtpm")
		add("ATTEST_EVENT_LOG", "/run/tie/boot-log")
	}
	return env, nil
}
