package main

// A GGUF model in several files (internal/modelparts): TIE_MODEL_PATH names the first, and the engine finds the
// others beside it. The server counts them all where a size matters, checks each against its check file, and
// measures and names the model by one SHA-256 over those of all its files.

import (
	"errors"
	"fmt"
	"slices"

	"llm-asm/server/internal/modelparts"
)

// partsOf: the files that an engine may read for a model of this configuration, "" for one that isn't there
func (c *Config) partsOf(model string) []string {
	if model == c.ModelPath {
		return modelparts.Files(model, c.PLEPath)
	}
	return modelparts.Files(model, "")
}

// allFiles: those that are there, of the model, its table, its guessing layer and the draft model, each once
func (c *Config) allFiles() []string {
	files := modelparts.There(c.partsOf(c.ModelPath))
	if c.PLEPath != "" && !slices.Contains(files, c.PLEPath) {
		files = append(files, c.PLEPath)
	}
	if c.MTPPath != "" {
		files = append(files, c.MTPPath)
	}
	if c.DraftModel != "" {
		files = append(files, modelparts.There(c.partsOf(c.DraftModel))...)
	}
	return files
}

// modelSum is a model's SHA-256 from its files' (sumModels). A model with one file has that file's, or nil if
// it wasn't read: measuring it does that, or says why not.
func (c *Config) modelSum(model string) ([]byte, error) {
	files := c.partsOf(model)
	if len(files) == 1 {
		return c.sums[model], nil
	}
	return modelparts.Sum(files, func(p string) ([]byte, error) {
		if s := c.sums[p]; s != nil {
			return s, nil
		}
		return nil, fmt.Errorf("%s was not measured", p)
	})
}

var errPartsChanged = errors.New("another file of the model is there, or one is gone, since it was measured, so the evidence is not about what the engine has loaded: start the server again")

// partsStay: the models have the files that they had, no more and no fewer (filesStay: and those are the same)
func partsStay(c Config) func() error {
	model, draft := c.partsOf(c.ModelPath), c.partsOf(c.DraftModel)
	return func() error {
		if !slices.Equal(model, c.partsOf(c.ModelPath)) || !slices.Equal(draft, c.partsOf(c.DraftModel)) {
			return errPartsChanged
		}
		return nil
	}
}
