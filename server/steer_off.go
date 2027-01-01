//go:build nosteer

package main

// A server without the module that steers (-tags nosteer; make STEERING=0): what tie build puts into an image that isn't built with
// --steering. A setting of steering stops the start, and a request that asks for it is refused.

import (
	"encoding/json"
	"fmt"
	"log/slog"
)

type steering struct{}

func (*steering) chosen() bool { return false }

type picked struct {
	block *SteerBlock
	said  receiptSteering
}

func (*picked) owner(o *[32]byte) *[32]byte { return o }

// receiptSteering: "none" where files are given and TIE_STEERING=0.
type receiptSteering struct {
	Steering string `json:"steering,omitempty"`
}

func checkSteer(cfg *Config, log *slog.Logger) error {
	given := cfg.steerSetting()
	switch cfg.Steering {
	case "0":
		if cfg.steerOff = given != ""; cfg.steerOff {
			log.Warn("TIE_STEERING=0: the model is NOT steered, whatever " + given + " says")
		}
		return nil
	case "":
		if given == "" {
			return nil
		}
	case "1":
		if given == "" {
			given = "TIE_STEERING=1 (-steering 1)"
		}
	default:
		return fmt.Errorf("TIE_STEERING=%.40q (-steering) is neither 1, on, nor 0, off", cfg.Steering)
	}
	return fmt.Errorf("%s is set, and this server was built without steering: tie build --steering makes an image that has the module", given)
}

func (s *Server) pickSteering(raw json.RawMessage) (*picked, *apiError) {
	p := &picked{}
	if len(raw) > 0 && string(raw) != "null" {
		return nil, badRequest("steering", "invalid_value", "this server has no steering files to choose from")
	}
	if s.cfg.steerOff {
		p.said.Steering = "none"
	}
	return p, nil
}

func (*Server) steerRest(raw json.RawMessage) (*SteerBlock, *apiError) {
	if len(raw) > 0 && string(raw) != "null" {
		return nil, badRequest("steering", "invalid_value", "steering can be chosen in /v1/chat/completions and /v1/decide alone")
	}
	return nil, nil
}

func (*Config) steerNeeds() uint32 { return 0 }

func (*Config) steerPlan() []byte { return nil }

func (*Config) steerCard(map[string]any) {}
