//go:build !nosteer

package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"

	"llm-asm/server/internal/steer"
)

// loadSteer reads the file, or the folder, that the settings name.
func loadSteer(cfg *Config, log *slog.Logger) error {
	var f *steer.File
	var err error
	if cfg.SteerPath != "" {
		if f, err = steer.Read(cfg.SteerPath); err != nil {
			return err
		}
	}
	m, err := steer.ReadModel(cfg.ModelPath)
	if errors.Is(err, steer.ErrNoGGUF) {
		log.Warn("steering: the model file doesn't say what kind of model it is, so that isn't compared: the engine compares the width and the layers")
		m = nil
	} else if err != nil {
		return fmt.Errorf("%s: %w", cfg.ModelPath, err)
	}
	if f == nil {
		return checkSteerDir(cfg, m, log)
	}
	residual := 1.0
	if m != nil {
		if err := f.For(m, steerKinds()); err != nil {
			return fmt.Errorf("%s: %w", cfg.SteerPath, err)
		}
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

// checkSteerDir reads the files that requests choose from.
func checkSteerDir(cfg *Config, m *steer.Model, log *slog.Logger) error {
	c, err := steer.ReadList(cfg.SteerDir, m, steerKinds(), cfg.SteerDefault, cfg.SteerMax)
	if err != nil {
		return fmt.Errorf("TIE_STEER_DIR, TIE_STEER_DEFAULT, TIE_STEER_MAX (-steer-dir, -steer-default, -steer-max): %w", err)
	}
	for _, o := range c.Other {
		log.Warn("TIE_STEER_DIR: not a .gguf file, so not a steering file", "name", o)
	}
	for i, f := range c.Loaded {
		for _, w := range f.File.Warnings {
			log.Warn("steering file: "+w, "name", f.Name)
		}
		i := &c.List.Files[i].Info
		log.Info("steering file for requests to choose", "name", f.Name, "sha256", i.SHA256, "content_sha256", i.Content,
			"alpha", string(i.Alpha), "layers", i.Layers, "what", f.File.String())
	}
	cfg.steering = &steering{list: c.List, files: c.Loaded, plan: steer.Plans(c.Loaded), digest: hex.EncodeToString(c.List.Digest())}
	log.Info("requests may choose their STEERING, and clients see the names", "files", len(c.Loaded), "default", c.List.Default)
	return nil
}

// choose reads a request's choice, or takes the server's default.
func (t *steering) choose(raw json.RawMessage, asked bool) (*picked, *apiError) {
	bad := func(format string, a ...any) (*picked, *apiError) {
		return nil, badRequest("steering", "invalid_value", format, a...)
	}
	name, strength := t.list.Default, json.Number("")
	if asked {
		var o steeringChoice
		if json.Unmarshal(raw, &name) != nil {
			d := json.NewDecoder(bytes.NewReader(raw))
			d.DisallowUnknownFields()
			if err := d.Decode(&o); err != nil || o.Name == nil {
				return bad(`steering must be a name, or {"name": "...", "strength": 0.5}`)
			}
			name = *o.Name
			if len(o.Strength) > 0 && string(o.Strength) != "null" {
				if c := o.Strength[0]; c != '-' && (c < '0' || c > '9') {
					return bad("steering.strength must be a number")
				}
				strength = json.Number(o.Strength)
			}
		}
	}
	p := &picked{list: true, said: receiptSteering{Steering: &steer.Said{}, List: t.digest}}
	if name == steer.None {
		if strength != "" {
			return bad("steering %q has no strength", steer.None)
		}
		return p, nil
	}
	i := slices.IndexFunc(t.files, func(f steer.Loaded) bool { return f.Name == name })
	if i < 0 {
		return bad("no steering file has this name: there are %s, and %s", t.list.Names(), steer.None)
	}
	f := &t.files[i]
	alpha := f.File.Alpha
	if strength != "" {
		a, err := steer.ParseAlpha(string(strength))
		if err != nil || !f.Allows(a) {
			return bad("steering.strength must be between 0 and %s for %s", steer.AlphaText(f.Limit), name)
		}
		alpha = a + 0 // (no -0)
	}
	p.said.Steering.Info = f.File.Info(alpha)
	p.block = &SteerBlock{File: uint32(i + 1), Strengths: f.Strengths(alpha)}
	return p, nil
}
