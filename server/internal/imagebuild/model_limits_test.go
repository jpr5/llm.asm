package imagebuild

import (
	"regexp"
	"strconv"
	"testing"
)

// tie check takes a model file up to the numbers that the engines take it to, and no further: each engine says its own.
func TestModelLimits(t *testing.T) {
	for _, x := range []struct {
		file, number string
		here         int
	}{
		{"shared/transformer.asm", `error: model has more than (\d+) layers`, layersMost},
		{"aarch64/transformer.s", `error: model has more than (\d+) layers`, layersMost},
		{"shared/transformer.asm", `error: dim, hidden_dim and n_heads\*head_dim must be at most (\d+)`, rowMost},
		{"aarch64/transformer.s", `error: dim, hidden_dim and n_heads\*head_dim must be at most (\d+)`, rowMost},
		{"shared/gguf.asm", ` has rows of more than (\d+) numbers`, rowMost},
		{"aarch64/gguf.s", ` has rows of more than (\d+) numbers`, rowMost},
		{"shared/model_rules.inc", `(?m)^MR_LIMIT GG_MAX_VOCAB,\s*(\d+)`, vocabMost},
	} {
		all := regexp.MustCompile(x.number).FindAllStringSubmatch(source(t, x.file), -1)
		if len(all) == 0 {
			t.Errorf("%s: no line like %s any more", x.file, x.number)
		}
		for _, m := range all {
			if n, _ := strconv.Atoi(m[1]); n != x.here {
				t.Errorf("%s has %s, tie check %d", x.file, m[0], x.here)
			}
		}
	}
}
