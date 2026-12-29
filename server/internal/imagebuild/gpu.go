package imagebuild

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// The GPU container on NVIDIA's own kernel driver, as tie build --gpu nvidia-linux
// --form container makes it: the server, the GPU program as its engine, the model.

// GPULinux is the one GPU family that this program builds for.
const GPULinux = "nvidia-linux"

// The graph programs of TIE's op runtime: for each GGUF architecture the tensor types the
// program reads, and of each tensor it declares (gpu/bm/runtime/ops/families/*.asm).
// TestGPUPrograms compares them with those files.
//
//go:embed known/gpu.json
var gpuJSON []byte

type gpuEngine struct {
	Arch     string
	Programs string
	Types    []string
	Tensors  [][2]string // the name, with %d for the layer, and the types
}

func gpuEngines() map[string]*gpuEngine {
	var l []*gpuEngine
	if err := json.Unmarshal(gpuJSON, &l); err != nil {
		panic(err)
	}
	m := map[string]*gpuEngine{}
	for _, e := range l {
		m[e.Arch] = e
	}
	return m
}

// gpuHeads: the widths of attention head that the dense families' kernels read.
// Gemma 4's: its global layers' (the sliding-window ones have 256).
var gpuHeads = map[string][]int64{"llama": {64, 128}, "qwen2": {64, 128}, "granite": {64, 128}, "phi3": {128}, "qwen3": {128}, "gemma4": {512}, "muse-glimmer": {128},
	"gpt-oss": {64}}

// gpuRan: a family of which GPUs have run some models only, by their width. The engine starts
// with those alone.
var gpuRan = map[string][]ranModel{"gemma4": {{2816, "26B-A4B"}, {3840, "12B"}, {5376, "31B"}}}

type ranModel struct {
	dim  int64
	name string
}

// shape is what the GPU checks read of a report.
type shape struct {
	arch                                      string
	layers, mtp, heads, kvHeads, headDim, dim int64
	types                                     []string          // of all tensors, sorted
	tensor                                    map[string]string // the type of each
}

func (r *Report) shape(g *GGUF) *shape {
	n := func(k string) int64 { v, _ := r.JSON.Get(k).(int64); return v }
	mtp, _ := g.num(r.Arch + ".nextn_predict_layers")
	s := &shape{r.Arch, r.Layers, mtp, n("heads"), n("kv_heads"), n("head_dim"), n("dim"), r.JSON.Get("tensor_types").(*Object).keys, map[string]string{}}
	for _, t := range g.Tensors {
		s.tensor[t.Name] = t.Type
	}
	return s
}

// orNone is a type as the script names one that isn't there.
func orNone(t string) string {
	if t == "" {
		return "None"
	}
	return t
}

// tensors is the first tensor whose type the GPU engine refuses, as a sentence, or "":
// the types that its program declares, and for the mixtures of experts the narrower ones
// that NVIDIA's kernels have.
func (s *shape) tensors(e *gpuEngine) string {
	for _, d := range e.Tensors {
		types := strings.Fields(d[1])
		one := func(name string) string {
			if t := s.tensor[name]; t != "" && !slices.Contains(types, t) {
				return fmt.Sprintf("tensor %s has type %s, the GPU engine for %s reads %s there", name, t, s.arch, strings.Join(types, ", "))
			}
			return ""
		}
		if !strings.Contains(d[0], "%d") {
			if why := one(d[0]); why != "" {
				return why
			}
			continue
		}
		for l := range s.layers {
			if why := one(fmt.Sprintf(d[0], l)); why != "" {
				return why
			}
		}
	}
	if s.arch == "gemma4" {
		if s.tensor["per_layer_token_embd.weight"] != "" {
			return "this Gemma 4 has per-layer embeddings (E2B, E4B), the GPU engine runs those without (12B, 31B, 26B-A4B)"
		}
		for l := range s.layers {
			if t := s.tensor[fmt.Sprintf("blk.%d.ffn_gate_up_exps.weight", l)]; t != "" && t != "Q4_K" {
				return fmt.Sprintf("layer %d's experts have type %s, GPUs have run Gemma 4's with Q4_K ones only", l, t)
			}
		}
	}
	if s.arch != "qwen3moe" && s.arch != "qwen4exp" {
		return ""
	}
	head := "output.weight"
	if s.tensor[head] == "" {
		head = "token_embd.weight"
	}
	if s.tensor[head] == "Q8_0" {
		return fmt.Sprintf("tensor %s has type Q8_0, the GPU engine for %s reads Q4_K, Q5_K, Q6_K as the output matrix", head, s.arch)
	}
	downs := map[string][]string{"Q4_K": {"Q4_K", "Q5_K", "Q6_K"}, "IQ4_XS": {"Q4_K", "Q5_K"}}
	for l := range s.layers {
		at := func(k string) string { return s.tensor[fmt.Sprintf("blk.%d.ffn_%s.weight", l, k)] }
		gate, up, down := at("gate_exps"), at("up_exps"), at("down_exps")
		if gate != up || !slices.Contains(downs[gate], down) {
			xs := ""
			if s.arch == "qwen4exp" {
				xs = " or both IQ4_XS"
			}
			return fmt.Sprintf("layer %d's experts have types %s, %s, %s (gate, up, down), the GPU engine for %s reads gate and up "+
				"both Q4_K%s, down Q4_K or Q5_K, or Q6_K beside Q4_K", l, orNone(gate), orNone(up), orNone(down), s.arch, xs)
		}
		if gate, up = at("gate_shexp"), at("up_shexp"); gate != "" && (gate != up || gate != "Q8_0" && gate != "Q4_K") {
			return fmt.Sprintf("layer %d's shared expert has types %s, %s (gate, up), the GPU engine for %s reads both Q8_0 or both Q4_K",
				l, gate, orNone(up), s.arch)
		}
	}
	return ""
}

// gpuCheck is what the GPU container's engine reads, before anything is built. It gives
// that engine's description, for the manifest.
func (s *shape) gpuCheck() (string, error) {
	engines := gpuEngines()
	e := engines[s.arch]
	if e == nil {
		var l []string
		for a := range engines {
			l = append(l, a)
		}
		slices.Sort(l)
		return "", refuse("the GPU image runs %s GGUFs only; %s runs on the CPU images (server, raw)", strings.Join(l, ", "), s.arch)
	}
	if ran := gpuRan[s.arch]; ran != nil && !slices.ContainsFunc(ran, func(m ranModel) bool { return m.dim == s.dim }) {
		var l []string
		for _, m := range ran {
			l = append(l, m.name)
		}
		names := l[len(l)-1]
		if n := len(l) - 1; n > 0 {
			names = strings.Join(l[:n], ", ") + " and " + names
		}
		return "", refuse("of %s, GPUs have run %s only, and the engine does not start with this one: the CPU images run it", s.arch, names)
	}
	about := fmt.Sprintf("TIE's op runtime (gpu/bm/runtime/ops/families/%s)", e.Programs)
	q35 := s.arch == "qwen35" || s.arch == "qwen35moe"
	b27 := false // the 27B's shape: not on every card, nor in both modes on each
	if q35 {
		why := ""
		if s.mtp != 0 {
			why = "it has an MTP block"
		} else if s.kvHeads > 0 && s.heads > 0 && bits.OnesCount64(uint64(s.heads/s.kvHeads)) > 1 {
			why = fmt.Sprintf("it has %d query heads to %d KV heads", s.heads, s.kvHeads)
		}
		b27 = why != "" && s.arch == "qwen35" && s.heads == 6*s.kvHeads
		if b27 && s.tensor["blk.0.ssm_alpha.weight"] == "F32" {
			b27, why = false, "a 27B file with F32 ssm_alpha"
		}
		if b27 {
			about += "; this file starts in fast mode on an NVIDIA A10G, L4 or L40S, in exact mode on an L40S only"
		} else if why == "" {
			about += ", or upstream's bare-metal Qwen3.5 engine for a file that program does not serve (gpu/README.md)"
		} else {
			return "", refuse("a Qwen3.5 file of this kind (%s) has not run on a GPU yet, so the engine does not start with it "+
				"(but with TIE_FAST=t, for a test): the CPU images run it", why)
		}
	}
	var bad []string
	for _, t := range s.types {
		if !slices.Contains(e.Types, t) {
			bad = append(bad, t)
		}
	}
	if len(bad) > 0 {
		return "", refuse("the GPU engine for %s does not read tensors of type %s (it reads %s)", s.arch, strings.Join(bad, ", "), strings.Join(e.Types, ", "))
	}
	if b27 || !q35 { // those have the other engine
		if why := s.tensors(e); why != "" {
			return "", refuse("%s: the CPU images run it", why)
		}
	}
	if widths := gpuHeads[s.arch]; widths != nil {
		if !slices.Contains(widths, s.headDim) {
			return "", refuse("the GPU kernels for %s read attention heads of %s values, this model's have %d: "+
				"the CPU images run it", s.arch, strings.ReplaceAll(strings.Trim(fmt.Sprint(widths), "[]"), " ", " or "), s.headDim)
		}
		kv := s.kvHeads
		if kv == 0 {
			kv = s.heads
		}
		if s.headDim == 64 && s.heads > 8*kv {
			return "", refuse("the GPU kernels read up to 8 query heads a KV head, this model has %d to %d: the CPU images run it", s.heads, s.kvHeads)
		}
		step := int64(128)
		if s.arch == "gpt-oss" {
			step = 64
		}
		if s.dim%step != 0 {
			return "", refuse("the GPU kernels read rows of a multiple of %d values, this model's have %d: the CPU images run it", step, s.dim)
		}
	}
	return about, nil
}

func (s *shape) onlyTypes(types ...string) bool {
	return !slices.ContainsFunc(s.types, func(t string) bool { return !slices.Contains(types, t) })
}

// volta is what the container does with this file on a V100, whose kernels are fewer. The
// engine decides when it starts; this says it at the build.
func (s *shape) volta() string {
	switch {
	case s.arch != "qwen3" && s.arch != "llama" || !s.onlyTypes("F32", "Q4_K", "Q6_K") || s.headDim != 128:
		return "does not start (its kernels run Q4_K_M files of Qwen3, and of Llama and Mistral in fast mode)"
	case s.arch == "qwen3":
		return "fast and exact mode"
	}
	return "fast mode only"
}

// blackwell is the same for a Blackwell card.
func (s *shape) blackwell() string {
	switch {
	case s.arch == "gemma4" && s.dim == 2816 && s.onlyTypes("F32", "Q4_K", "Q5_1", "Q8_0"):
		return "fast and exact mode, on an RTX PRO 4500 alone"
	case s.arch == "qwen4exp" && slices.Contains(s.types, "IQ4_XS") && s.onlyTypes("F32", "F16", "BF16", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
		return "fast and exact mode, on an RTX PRO 4500 alone"
	case s.arch == "qwen35moe" && s.onlyTypes("F32", "Q4_K", "Q6_K"):
		return "fast mode, on an RTX PRO 4500 exact mode too"
	case s.arch == "qwen35moe" && s.onlyTypes("F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
		return "fast and exact mode, on an RTX PRO 4500 alone"
	case s.arch == "qwen35" && slices.Contains(s.types, "Q4_K") && s.onlyTypes("F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
		return "fast and exact mode" // Unsloth's Q4_K_M has the recurrent layers' matrices in Q5_K and Q8_0
	case s.arch != "qwen3" && s.arch != "qwen35" || !s.onlyTypes("F32", "Q4_K", "Q6_K"):
		return "not tried (Q4_K_M files of Qwen3 and Qwen3.5 are, the UD-Q4_K_M files of Gemma 4 26B-A4B and Qwen3.6-35B-A3B, and the UD-IQ4_XS file of Qwen4-35B-A3B)"
	}
	return "fast and exact mode"
}

// only names the cards that a model is kept to, or is "".
func (s *shape) only() string {
	if s.arch == "muse-glimmer" {
		return "Muse Glimmer starts on an A10G, an L4 or an L40S, the cards that have run it: any other GPU refuses it"
	}
	return ""
}

// gpuSlots: the requests that a container answers at a time unless SLOTS says otherwise: four where a card has shown that each has the
// bytes in exact mode that it has alone, else one. Qwen3.5's and 3.6's models keep the start of a conversation only with one
// (docs/GPU-OPS.md, "Several requests in one pass"). scripts/gpu/container.sh has the same.
func gpuSlots(s *shape) string {
	if s != nil && (s.arch == "qwen3" || s.arch == "gpt-oss" || s.arch == "gemma4" && s.dim != 5376) {
		return "4"
	}
	return "1"
}

// gpuContainer writes the image's archive and gives its line for the summary.
func (b *Build) gpuContainer(out, weights, sha string, size int64, side *modelcrc.Sidecar, m *Object, engine string, s *shape, parts *Parts, when time.Time) (string, error) {
	const platform = "linux/amd64"
	program, err := parts.find("gpu-"+GPULinux, platform, "")
	if err != nil {
		return "", err
	}
	server, err := parts.gpuServer(platform)
	if err != nil {
		return "", err
	}
	programLayer, _, err := program.fetch(b.Say)
	if err != nil {
		return "", err
	}
	serverLayer, _, err := server.fetch(b.Say)
	if err != nil {
		return "", err
	}
	files := []layerFile{{name: "model.gguf", path: weights, size: size, mode: 0o555}}
	if b.PLE != "" {
		st, err := os.Stat(b.PLE)
		if err != nil {
			return "", err
		}
		pleSHA, err := fileSHA256(b.PLE)
		if err != nil {
			return "", err
		}
		pleSize := st.Size()
		m.Get("model").(*Object).Set("ple", (&Object{}).Set("file", filepath.Base(b.PLE)).Set("sha256", pleSHA).Set("bytes", pleSize))
		files = append(files, layerFile{name: "ple.gguf", path: b.PLE, size: pleSize, mode: 0o555})
	}
	files = append(files, layerFile{name: "model.gguf" + modelcrc.Suffix, b: side.Marshal(), mode: 0o555})

	form := "gpu-container-" + GPULinux
	m.Set("form", form).Set("gpu", (&Object{}).Set("family", GPULinux).Set("program_sha256", program.SHA256).
		Set("firmware", (&Object{}).Set("provided_by", "NVIDIA's kernel driver on the host")).Set("model_engine", engine).
		Set("platform", "TIE linux-nvidia (gpu/bm/linux/family.asm): NVIDIA's kernel driver on the host").
		Set("front_end", "TIE's Go server (server/), without what only the CPU engines have; the GPU program is its engine worker"))
	text, err := b.writeManifest(m, out, form)
	if err != nil {
		return "", err
	}
	p := platformImage{arch: "amd64", layers: []*blob{serverLayer, programLayer}, names: []string{"/server", "/tie-gpu"}}
	for _, f := range files {
		l, err := newLayer("model", []layerFile{f}, when, nil)
		if err != nil {
			return "", err
		}
		p.layers, p.names = append(p.layers, l), append(p.names, "/model/"+f.name)
	}
	lic, err := newLayer("licenses", b.licenses("gpu-container", text), when, nil)
	if err != nil {
		return "", err
	}
	p.layers, p.names = append(p.layers, lic), append(p.names, "/licenses")

	tag := "gpu-" + GPULinux + "-" + b.Name + "-v" + parts.tag()
	c := b.config("server", tag, sha, size, digestOf(text), parts)
	port := env("HTTP_PORT", "8080")
	c["Env"] = append([]string{c["Env"].([]string)[0]}, "LISTEN=:"+port, "ENGINE_PATH=/tie-gpu", "ENGINE_DEFAULT_MODE=fast", "MODEL_PATH=/model/model.gguf",
		"MODEL_NAME="+b.Name, "CTX_LEN=auto", "SLOTS="+gpuSlots(s), "WORKERS=1")
	if b.PLE != "" {
		c["Env"] = append(c["Env"].([]string), "PLE_PATH=/model/ple.gguf")
	}
	c["ExposedPorts"] = map[string]any{port + "/tcp": struct{}{}}
	// this image's labels are its own (scripts/gpu/container.sh), under this project's prefix
	labels := c["Labels"].(map[string]string)
	delete(labels, b.names.labels+".build.attest")
	delete(labels, b.names.labels+".build.run")
	labels["org.opencontainers.image.title"] = "tie-gpu"
	for k, v := range map[string]string{"form": "gpu-container-linux", "gpu-family": GPULinux, "program-sha256": program.SHA256, "model-sha256": sha} {
		labels["io.github.jpr5.tie."+k] = v
	}
	p.config = c
	img, err := newImage([]platformImage{p}, parts.Created)
	if err != nil {
		return "", err
	}
	if !tagName.MatchString(tag) {
		return "", refuse("%s is no tag", tag)
	}
	ref := env("REGISTRY", "localhost") + "/" + env("IMAGE_NAME", b.Name) + ":" + tag
	file := filepath.Join(out, b.Name+"-gpu-"+GPULinux+".oci.tar")
	b.Say("# writing %s", file)
	if err := img.writeArchive(file, ref, tag, parts.Created, when); err != nil {
		return "", err
	}
	b.Say("# on a V100 (NVIDIA's driver 580): %s", s.volta())
	b.Say("# on an RTX PRO 4500 or 6000 Blackwell: %s", s.blackwell())
	if s.only() != "" {
		b.Say("# %s", s.only())
	}
	return fmt.Sprintf("  GPU container (%s): %s (docker load -i; tag %s)", GPULinux, file, ref), nil
}
