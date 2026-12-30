package main

// Steering (docs/STEERING.md): TIE_STEER names a file with directions for some of the model's layers, and the
// engine takes them out of what flows through each of them. The file is read once, here. The bytes that are
// hashed are the bytes that the engine gets, through a pipe, at every start of it: a file that is changed later changes nothing,
// and an engine that can't apply them doesn't start.

import (
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"

	"llm-asm/server/internal/steer"
)

// steerBuilt: this server's engines can steer. A GPU container's can't (gpu_off.go), and it has no draft models either.
const steerBuilt = draftBuilt

// steerKinds are the models that this server's engine steers.
var steerKinds = steer.CPU

// steering is what a server steers with.
type steering struct {
	info *steer.Info
	plan []byte
}

// checkSteer reads the steering file; without one it leaves cfg as it is.
func checkSteer(cfg *Config, log *slog.Logger) error {
	if slices.ContainsFunc(strings.Fields(cfg.EngineArgs), func(a string) bool { return a == "--steer" || strings.HasPrefix(a, "--steer=") }) {
		return errors.New("--steer in ENGINE_ARGS would steer the model without a word in its receipts and evidence: set TIE_STEER (-steer)")
	}
	if cfg.SteerPath == "" {
		if cfg.SteerAlpha != "" {
			return errors.New("TIE_STEER_ALPHA (-steer-alpha) is given without TIE_STEER (-steer)")
		}
		return nil
	}
	if !steerBuilt {
		return errors.New("TIE_STEER (-steer): the GPU engines have no steering, only the CPU containers do")
	}
	if cfg.DraftModel != "" {
		return errors.New("TIE_STEER (-steer) and DRAFT_MODEL_PATH (-draft-model) don't go together")
	}
	if cfg.KevHead != "" {
		return errors.New("TIE_STEER (-steer) and KEV_HEAD (-kev-head) don't go together: the head was made for the model as it is")
	}
	f, err := steer.Read(cfg.SteerPath)
	if err != nil {
		return err
	}
	residual := 1.0
	if m, err := steer.ReadModel(cfg.ModelPath); errors.Is(err, steer.ErrNoGGUF) {
		log.Warn("steering: the model file doesn't say what kind of model it is, so that isn't compared: the engine compares the width and the layers")
	} else if err != nil {
		return fmt.Errorf("%s: %w", cfg.ModelPath, err)
	} else if err := f.For(m, steerKinds); err != nil {
		return fmt.Errorf("%s: %w", cfg.SteerPath, err)
	} else {
		residual = m.Residual
	}
	alpha, err := f.At(cfg.SteerAlpha)
	if err != nil {
		return fmt.Errorf("%s: %w (TIE_STEER_ALPHA, -steer-alpha)", cfg.SteerPath, err)
	}
	cfg.steering = &steering{info: f.Info(alpha), plan: f.Plan(alpha, residual)}
	for _, w := range f.Warnings {
		log.Warn("steering file: " + w)
	}
	log.Info("the model is STEERED", "file", cfg.SteerPath, "sha256", cfg.steering.info.SHA256, "content_sha256", cfg.steering.info.Content,
		"alpha", string(cfg.steering.info.Alpha), "layers", cfg.steering.info.Layers, "what", f.String())
	return nil
}

// steerPlan is what every start of the engine gets, or nil.
func (c *Config) steerPlan() []byte {
	if c.steering == nil {
		return nil
	}
	return c.steering.plan
}

// steerInfo is what receipts, evidence and /v1/models say, or nil.
func (c *Config) steerInfo() *steer.Info {
	if c.steering == nil {
		return nil
	}
	return c.steering.info
}
