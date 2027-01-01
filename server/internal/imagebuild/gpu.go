package imagebuild

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/cards"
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

// cardsOf are the cards that a family of images is for.
var cardsOf = map[string][]cards.Card{
	GPULinux: {cards.L4, cards.A10G, cards.L40S, cards.PRO4500, cards.PRO6000, cards.V100}, gpuARM: {cards.Spark}, gpuAMD: {cards.V710},
	"nvidia-ga10x": {cards.A10G}, "nvidia-ad10x": {cards.L4, cards.L40S}, gpuBlackwell: {cards.PRO4500, cards.PRO6000}, gpuConfidential: {cards.PRO6000},
}

// shape is what the GPU checks read of a report.
type shape struct {
	arch                                      string
	layers, mtp, heads, kvHeads, headDim, dim int64
	types                                     []string          // of all tensors, sorted
	tensor                                    map[string]string // the type of each
	vocab                                     int
	scaled                                    bool // its RoPE
}

func (r *Report) shape(g *GGUF) *shape {
	n := func(k string) int64 { v, _ := r.JSON.Get(k).(int64); return v }
	mtp, _ := g.num(r.Arch + ".nextn_predict_layers")
	vocab, _ := r.JSON.Get("vocab").(int)
	scaling := g.get(r.Arch + ".rope.scaling.type")
	s := &shape{r.Arch, r.Layers, mtp, n("heads"), n("kv_heads"), n("head_dim"), n("dim"), r.JSON.Get("tensor_types").(*Object).keys, map[string]string{},
		vocab, scaling != nil && scaling != "none"}
	for _, t := range g.Tensors {
		s.tensor[t.Name] = t.Type
	}
	return s
}

var firstExperts = regexp.MustCompile(`\.ffn_(gate|up|gate_up)_exps\.`)

// file is the model as the table of cards tells files apart (scripts/gpu/cards.py, facts, does the same).
func (s *shape) file() *cards.File {
	heads := ""
	if s.kvHeads > 0 {
		heads = fmt.Sprint(s.heads / s.kvHeads)
	}
	var experts []string
	for name, t := range s.tensor {
		if firstExperts.MatchString(name) && t != "F32" && !slices.Contains(experts, t) {
			experts = append(experts, t)
		}
	}
	slices.Sort(experts)
	return &cards.File{Family: s.arch, Types: s.types, Facts: map[string]string{
		"width": fmt.Sprint(s.dim), "heads": heads, "headdim": fmt.Sprint(s.headDim), "vocab": fmt.Sprint(s.vocab), "ropescale": map[bool]string{true: "yes", false: "no"}[s.scaled],
		"mtp": fmt.Sprint(s.mtp), "alpha": s.tensor["blk.0.ssm_alpha.weight"], "experts": strings.Join(experts, "+")}}
}

// startsIn refuses a file with which the engine starts on no card that a family of images is for.
func (s *shape) startsIn(family, what string) error {
	f := s.file()
	switch {
	case family == gpuARM && f.HasKernels(what, cards.Spark): // (built also where it doesn't start yet, which spark says)
		return nil
	case f.Any(what, family == gpuConfidential, cardsOf[family]...):
		return nil
	}
	var l []string
	for _, c := range cardsOf[family] {
		l = append(l, c.String())
	}
	return refuse("a file of this kind has not run on a GPU for %s images yet (%s), so the engine does not start with it: %s.  The CPU images run it",
		family, strings.Join(l, ", "), f)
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
			return "this Gemma 4 has per-layer embeddings (E2B, E4B), the GPU engine runs those without"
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

// gpuCheck is what the GPU engine reads, before anything is built: what is cards.Start for a container, cards.Disk for a disk without an
// operating system, for each of these families of images. It gives that engine's description, for the manifest.
func (s *shape) gpuCheck(what string, families ...string) (string, error) {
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
	about := fmt.Sprintf("TIE's op runtime (gpu/bm/runtime/ops/families/%s)", e.Programs)
	// (a Qwen3.5 file that this program doesn't serve has the other engine; one with six query heads a KV head or an MTP block has this one alone)
	upstream := (s.arch == "qwen35" || s.arch == "qwen35moe") && s.mtp == 0 && s.heads != 6*s.kvHeads
	if upstream {
		about += ", or upstream's bare-metal Qwen3.5 engine for a file that program does not serve (gpu/README.md)"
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
	if !upstream {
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
	for _, f := range families {
		if err := s.startsIn(f, what); err != nil {
			return "", err
		}
	}
	return about, nil
}

// says is on which cards of the container for NVIDIA's the engine starts with this file, for the person who builds it.
func (s *shape) says() string {
	return "this file starts " + s.file().Says(cards.Start, cardsOf[GPULinux]...)
}

// spark is what the container for ARM64 does with this file on a DGX Spark.
func (s *shape) spark() string {
	if says := s.file().Says(cards.Start, cards.Spark); says != "" {
		return "this file starts " + says + " (where a kernel is newer than the run that showed it, the engine says so and does not start)"
	}
	return fmt.Sprintf("this file does not start on %s: none has run one of its kind with this engine's programs (the CPU images run it)", cards.Spark)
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
	files := []layerFile{{name: "model.gguf", path: weights, size: size, mode: 0o555, sum: sha}}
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
		files = append(files, layerFile{name: "ple.gguf", path: b.PLE, size: pleSize, mode: 0o555, sum: pleSHA})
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
	port := setting("TIE_HTTP_PORT", "8080")
	c["Env"] = append([]string{c["Env"].([]string)[0]}, "TIE_LISTEN=:"+port, "TIE_ENGINE_PATH=/tie-gpu", "TIE_ENGINE_DEFAULT_MODE=fast", "TIE_MODEL_PATH=/model/model.gguf",
		"TIE_MODEL_NAME="+b.Name, "TIE_CTX_LEN=auto", "TIE_SLOTS=auto", "TIE_WORKERS=1")
	if b.PLE != "" {
		c["Env"] = append(c["Env"].([]string), "TIE_PLE_PATH=/model/ple.gguf")
	}
	c["ExposedPorts"] = map[string]any{port + "/tcp": struct{}{}}
	// this image's labels are its own (scripts/gpu/container.sh), under this project's prefix
	labels := c["Labels"].(map[string]string)
	delete(labels, b.names.labels+".build.attest")
	for _, m := range all {
		delete(labels, b.names.labels+".build."+m.Name)
	}
	delete(labels, b.names.labels+".build.run")
	labels["org.opencontainers.image.title"] = "tie-gpu"
	for k, v := range map[string]string{"form": "gpu-container-linux", "gpu-family": GPULinux, "program-sha256": program.SHA256, "model-sha256": sha,
		"steering": map[bool]string{true: "1", false: "0"}[b.Steering]} {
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
	ref := setting("TIE_REGISTRY", "localhost") + "/" + setting("TIE_IMAGE_NAME", b.Name) + ":" + tag
	file := filepath.Join(out, b.Name+"-gpu-"+GPULinux+".oci.tar")
	b.Say("# writing %s", file)
	if err := img.writeArchive(file, ref, tag, parts.Created, when); err != nil {
		return "", err
	}
	b.Say("# %s", s.says())
	return fmt.Sprintf("  GPU container (%s): %s (docker load -i; tag %s)", GPULinux, file, ref), nil
}
