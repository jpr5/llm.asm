//go:build !nosteer

package main

// Steering (docs/STEERING.md): TIE_STEER names a file with directions for some of the model's layers, and the
// engine takes them out of what flows through each of them. The file is read once, here. The bytes that are
// hashed are the bytes that the engine gets, through a pipe, at every start of it: a file that is changed later changes nothing,
// and an engine that can't apply them (a GPU without the kernel, say) doesn't start.
//
// TIE_STEER_DIR has several files, and a request picks one by its name and says how strongly. The engine has all of them from its
// start; a request brings a number and strengths, never a vector.
//
// All of it is off until TIE_STEERING=1. A setting of steering without the switch, or the switch without a file, stops the start: somebody
// expects steered answers then, and wouldn't get them. TIE_STEERING=0 is somebody's word that the model isn't to be steered, by an image's
// own file, say: the server starts, and its receipts say "none".
//
// This file, steer_on.go and steer_cpu.go, steer_gpu.go and steer_attest.go are the module: a server built with -tags nosteer has steer_off.go in their place.

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"

	"llm-asm/server/internal/steer"
)

// steering is what a server steers with: one file for every request, or files that requests choose from.
type steering struct {
	info *steer.Info
	plan []byte

	list   *steer.List
	files  []steer.Loaded
	digest string // the list's
}

// chosen: requests choose.
func (s *steering) chosen() bool { return s != nil && s.list != nil }

// checkSteer reads the steering file; with the switch off it leaves cfg as it is.
func checkSteer(cfg *Config, log *slog.Logger) error {
	if slices.ContainsFunc(strings.Fields(cfg.EngineArgs), func(a string) bool { return a == "--steer" || strings.HasPrefix(a, "--steer=") }) {
		return errors.New("--steer in TIE_ENGINE_ARGS would steer the model without a word in its receipts and evidence: set TIE_STEER (-steer)")
	}
	switch {
	case cfg.Steering == "" && cfg.steerSetting() != "":
		return fmt.Errorf("%s is set, and TIE_STEERING=1 (-steering 1) is missing: with TIE_STEERING=0 the server starts, and nothing is steered", cfg.steerSetting())
	case cfg.Steering == "":
		return nil
	case cfg.Steering == "0":
		if s := cfg.steerSetting(); s != "" {
			cfg.steerOff = true
			log.Warn("TIE_STEERING=0: the model is NOT steered, whatever " + s + " says")
		}
		return nil
	case cfg.Steering != "1":
		return fmt.Errorf("TIE_STEERING=%.40q (-steering) is neither 1, on, nor 0, off", cfg.Steering)
	case cfg.SteerPath != "" && cfg.SteerDir != "":
		return errors.New("TIE_STEER (-steer) steers every request, and with TIE_STEER_DIR (-steer-dir) each request chooses: one of them")
	case cfg.SteerPath == "" && cfg.SteerAlpha != "":
		return errors.New("TIE_STEER_ALPHA (-steer-alpha) is given without TIE_STEER (-steer)")
	case cfg.SteerDir == "" && (cfg.SteerDefault != "" || cfg.SteerMax != ""):
		return errors.New("TIE_STEER_DEFAULT (-steer-default) and TIE_STEER_MAX (-steer-max) go with TIE_STEER_DIR (-steer-dir)")
	case cfg.SteerPath == "" && cfg.SteerDir == "":
		return errors.New("TIE_STEERING=1 (-steering 1) is set, and nothing says with which file: TIE_STEER (-steer) names one, or TIE_STEER_DIR (-steer-dir) a folder of them")
	case cfg.KevHead != "":
		return errors.New("steering and TIE_KEV_HEAD (-kev-head) don't go together: the head was made for the model as it is")
	}
	return loadSteer(cfg, log)
}

// picked is what steers one request. Where no steering file is loaded all of it is empty, and nothing speaks of it.
type picked struct {
	block *SteerBlock
	said  receiptSteering
	list  bool // requests choose here
}

// pickSteering reads a request's "steering": a file's name, "none", or {"name": .., "strength": ..}; without it the server's default.
func (s *Server) pickSteering(raw json.RawMessage) (*picked, *apiError) {
	t := s.cfg.steering
	asked := len(raw) > 0 && string(raw) != "null"
	bad := func(format string, a ...any) (*picked, *apiError) {
		return nil, badRequest("steering", "invalid_value", format, a...)
	}
	switch {
	case t.chosen():
		return t.choose(raw, asked)
	case asked && t != nil:
		return bad("one steering file steers every request to this server, and a request can't change that")
	case asked:
		return bad("this server has no steering files to choose from")
	case t != nil:
		return &picked{said: receiptSteering{Steering: &steer.Said{Info: t.info}}}, nil
	case s.cfg.steerOff:
		return &picked{said: receiptSteering{Steering: &steer.Said{}}}, nil
	default:
		return &picked{}, nil
	}
}

// owner: a prompt that was read with one steering is never continued with another, so whose prompt it is depends on it.
func (p *picked) owner(o *[32]byte) *[32]byte {
	if o == nil || !p.list {
		return o
	}
	h := hmac.New(sha256.New, o[:])
	if i := p.said.Steering.Info; i == nil {
		h.Write([]byte(steer.None))
	} else {
		h.Write(i.Digest())
	}
	var n [32]byte
	h.Sum(n[:0])
	return &n
}

// steerRest is what steers an answer of a route where a request can't choose: the server's default. The field is refused, not ignored.
func (s *Server) steerRest(raw json.RawMessage) (*SteerBlock, *apiError) {
	if len(raw) > 0 && string(raw) != "null" {
		return nil, badRequest("steering", "invalid_value", "steering can be chosen in /v1/chat/completions and /v1/decide alone")
	}
	p, e := s.pickSteering(nil)
	if e != nil {
		return nil, e
	}
	return p.block, nil
}

// steerNeeds are the READY features without which an engine wouldn't do what requests choose.
func (c *Config) steerNeeds() uint32 {
	if c.steering.chosen() {
		return readySteers
	}
	return 0
}

// steerList is what requests choose from, or nil.
func (c *Config) steerList() *steer.List {
	if c.steering == nil {
		return nil
	}
	return c.steering.list
}

// steerPlan is what every start of the engine gets, or nil.
func (c *Config) steerPlan() []byte {
	if c.steering == nil {
		return nil
	}
	return c.steering.plan
}

// steerInfo is what steers every request, or nil.
func (c *Config) steerInfo() *steer.Info {
	if c.steering == nil {
		return nil
	}
	return c.steering.info
}

// receiptSteering is what steered the answer (steer.go). Without any steering file on the server a receipt has none of it.
type receiptSteering struct {
	Steering *steer.Said `json:"steering,omitempty"`
	List     string      `json:"steering_list,omitempty"` // where requests choose: the SHA-256 of all that they choose from (steer.List)
}

// steerCard says in /v1/models what steers the model, or what requests choose from.
func (c *Config) steerCard(card map[string]any) {
	if i := c.steerInfo(); i != nil {
		card["steering"] = i
	} else if l := c.steerList(); l != nil {
		card["steering"] = l
	}
}
