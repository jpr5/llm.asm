package imagebuild

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The memory a bare-metal machine needs, from the file's header: the loaders' layout
// (shared/gguf.asm, aarch64/gguf.s) in outline.

// rawRow: bytes per weight of the rows the kernels read; a type that is not kept
// becomes Q8_0.
var rawRow = map[string]float64{"Q8_0": 34.0 / 32, "Q4_K": 18.0 / 32, "MXFP4": 17.0 / 32, "NVFP4": 36.0 / 64, "Q6_K": 210.0 / 256}

var rawGroup = map[string]string{"attn_q": "qkv", "attn_k": "qkv", "attn_v": "qkv", "attn_qkv": "qkv", "ffn_gate": "gu", "ffn_up": "gu",
	"ffn_gate_exps": "xgu", "ffn_up_exps": "xgu"}

const rawCtx = 2048 // LLM.CFG's ctx_len= when it has none

var layerTensor = regexp.MustCompile(`^blk\.(0|[1-9]\d*)\.(.+)\.(?:weight|bias)$`)

type layerPart struct {
	name  string
	n     float64
	type_ string
}

type groupRow struct {
	n    float64
	kind string
}

// rawMemory is the bytes in use on a bare-metal machine ("arm64" or "amd64") once it
// serves a GGUF file, in exact mode with 2048 tokens of context: heads and the rest
// are the file's keys, loop those of Inkling 2's (start, end, count: a cache for every
// pass; nil for the others). TestRawMemory holds it against what was measured.
func rawMemory(arch string, heads, kvHeads, headDim, dim int64, loop []int64, tensors []Tensor, machine string) int64 {
	q35 := archBuild[arch] == "qwen35"
	keepsQ6 := !slices.Contains([]string{"phi3", "gemma4", "muse-glimmer", "gpt-oss", "inkling2_loop"}, arch) && !q35 // Q6_K rows beside the Q8_0 ones
	nemotron := strings.HasPrefix(arch, "nemotron_h")
	byLayer, top := map[uint64][]layerPart{}, 0.0
	table := 0.0 // of n-gram rows, whole in memory as the file has it
	for _, t := range tensors {
		if t.Name == tableName && tabled[arch] {
			table += tensorBytes(t)
			continue
		}
		n := 1.0
		for _, d := range t.Dims {
			n *= float64(d)
		}
		m := layerTensor.FindStringSubmatch(t.Name)
		var l uint64
		if m != nil {
			var err error
			if l, err = strconv.ParseUint(m[1], 10, 64); err != nil {
				m = nil
			}
		}
		if m != nil {
			ty := t.Type
			if len(t.Dims) < 2 {
				ty = "F32"
			}
			byLayer[l] = append(byLayer[l], layerPart{m[2], n, ty})
		} else if len(t.Dims) < 2 {
			top += float64(4 * n)
		} else {
			row := "Q8_0"
			if t.Type == "Q4_K" && (arch == "gemma4" || arch == "muse-glimmer") {
				row = "Q4_K"
			}
			top += float64(n * rawRow[row])
			if t.Type == "Q6_K" && keepsQ6 {
				top += float64(n * rawRow["Q6_K"])
			}
		}
	}
	var numbers []uint64
	for l := range byLayer {
		numbers = append(numbers, l)
	}
	slices.Sort(numbers)
	var layers [][]layerPart
	for _, i := range numbers {
		l := byLayer[i]
		// a file block is a mixer or an FFN: an FFN is in the layer of the mixer before it
		if nemotron && len(layers) > 0 && slices.ContainsFunc(l, func(p layerPart) bool { return strings.HasPrefix(p.name, "ffn") }) {
			layers[len(layers)-1] = append(layers[len(layers)-1], l...)
		} else {
			layers = append(layers, l)
		}
	}
	vectors, rows, copies := 0.0, map[string][]groupRow{}, []float64{}
	for _, l := range layers {
		groups := map[string][]layerPart{}
		for _, p := range l {
			if p.type_ == "F32" {
				vectors += float64(4 * p.n)
				continue
			}
			g := rawGroup[p.name]
			if p.name == "attn_gate" && arch == "muse-glimmer" {
				g = "qkv"
			} else if g == "" {
				g = p.name
			}
			groups[g] = append(groups[g], p)
		}
		var cp float64
		for g, ts := range groups {
			one, sum, copied, v6 := ts[0].type_, 0.0, 0.0, false
			for _, t := range ts {
				if t.type_ != ts[0].type_ {
					one = ""
				}
				v6 = v6 || t.name == "attn_v" && t.type_ == "Q6_K"
				sum += t.n
				row, ok := rawRow[t.type_]
				if !ok {
					row = rawRow["Q8_0"]
				}
				copied += float64(t.n * row)
			}
			kind := "Q8_0"
			if one == "Q4_K" || one == "MXFP4" || one == "NVFP4" {
				kind = one
			}
			rows[g] = append(rows[g], groupRow{sum, kind})
			if keepsQ6 && (one == "Q6_K" || v6) {
				cp += copied
			}
		}
		copies = append(copies, cp)
	}
	size, allQ8 := top+vectors, true
	for _, per := range rows {
		for _, r := range per {
			allQ8 = allQ8 && r.kind == "Q8_0"
		}
	}
	if machine == "amd64" && !q35 && arch != "inkling2_loop" { // every layer has the same places: the largest of each, Q4_K if they all are
		for g, per := range rows {
			kind, most := per[0].kind, 0.0
			for _, r := range per {
				if r.kind != kind {
					kind = "Q8_0"
				}
				most = max(most, r.n)
			}
			times := 1.0
			if nemotron {
				kind = "Q8_0"
				if g == "gu" {
					times = 2
				}
			}
			size += float64(most * rawRow[kind] * float64(len(layers)) * times)
		}
		most, some := 0.0, 0.0
		for _, c := range copies {
			most = max(most, c)
			if c != 0 {
				some++
			}
		}
		size += float64(most * some)
	} else {
		for _, per := range rows {
			for _, r := range per {
				size += float64(r.n * rawRow[r.kind])
			}
		}
		for _, c := range copies {
			size += c
		}
	}
	if kvHeads == 0 {
		kvHeads = heads
	}
	if headDim == 0 {
		headDim = floorDiv(dim, max(heads, 1))
	}
	visits := float64(len(layers))
	if loop != nil {
		visits += (float64(loop[1]) - float64(loop[0])) * (float64(loop[2]) - 1)
	}
	if arch == "deepseek41" { // its rows are the file's own, or no wider than Q8_0; one row for keys and values, in 32 bits
		size = 0
		for _, t := range tensors {
			if t.Name != tableName {
				size += max(tensorBytes(t), 0)
			}
		}
	}
	cache := visits * 2 * float64(kvHeads) * float64(headDim) * 4 * rawCtx
	// KV caches: four slots, or on ARM four sequences of a prompt chunk; one where neither is there
	batched := slices.Contains([]string{"qwen3", "llama", "qwen2", "granite", "phi3"}, arch) && allQ8
	slots, fixed := 4.0, 330e6
	if q35 || arch == "gemma4" || arch == "muse-glimmer" || arch == "gpt-oss" || arch == "inkling2_loop" || arch == "deepseek41" || machine == "amd64" && !batched {
		slots = 1
	}
	if machine == "amd64" {
		fixed = 110e6
	}
	// each product rounded on its own: a fused one differs in the last bit
	return whole(float64(size*1.04) + table + float64(cache*slots) + fixed)
}

// tensorBytes: what a tensor takes in the file
func tensorBytes(t Tensor) float64 {
	n := 1.0
	for _, d := range t.Dims {
		n *= float64(d)
	}
	return n * map[string]float64{"F32": 4, "F16": 2, "BF16": 2, "Q8_0": 34. / 32, "E4M3": 33. / 32, "IQ4_NL": 18. / 32, "MXFP4": 17. / 32}[t.Type]
}

// EngineBuild is which of the CPU engine's builds runs the model: "qwen35", or "qwen3" for all others and for what is no GGUF file.
func EngineBuild(path string) string {
	if g, err := ReadGGUF(path); err == nil {
		if arch, _ := g.get("general.architecture").([]byte); archBuild[decode(arch)] != "" {
			return archBuild[decode(arch)]
		}
	}
	return "qwen3"
}

// RawGiB is the memory of a machine for the file's bare-metal image; the firmware keeps
// up to 375 MiB.
func (g *GGUF) RawGiB(machine string) (int64, error) {
	ab, _ := g.get("general.architecture").([]byte)
	arch := decode(ab)
	if archBuild[arch] == "" {
		return 0, refuse("general.architecture is %s", repr(g.get("general.architecture")))
	}
	var n [4]int64
	for i, k := range []string{"attention.head_count", "attention.head_count_kv", "attention.key_length", "embedding_length"} {
		var err error
		if n[i], err = g.num(arch + "." + k); err != nil {
			return 0, err
		}
	}
	var loop []int64
	if arch == "inkling2_loop" {
		for i, k := range []string{"loop.start", "loop.end", "loop.count"} {
			v, err := g.num(arch + "." + k)
			if err != nil {
				return 0, err
			}
			if i == 2 && g.get(arch+"."+k) == nil {
				v = 1
			}
			loop = append(loop, v)
		}
	}
	state, err := g.rawState(arch)
	if err != nil {
		return 0, err
	}
	if m, _ := g.get("tokenizer.ggml.model").([]byte); string(m) == "llama" || string(m) == "gemma4" {
		state += spmScratch
	}
	return (rawMemory(arch, n[0], n[1], n[2], n[3], loop, g.Tensors, machine) + state + 384<<20 + 1<<30 - 1) >> 30, nil
}

// spmScratch is what a SentencePiece vocabulary's tokenizer keeps for one text: 67 bytes for each byte of the largest
// request, which is 1 MiB up to a context of 65,536 tokens (tok_room_at of both CPUs; shared/limits.inc). A longer context
// takes far more for its KV cache, which isn't in this sum either.
const spmScratch = 67 * (1 << 20)

// guessCopies: what guess-ahead takes beside a running state is less than so many more of them (shared/limits.inc DN_ROOM), whatever
// the slots
const guessCopies = 2

// rawState is what the recurrent layers (Mamba-2, DeltaNet) keep between two tokens, a
// float32 for each of the inner size times the state size: the engines take it at the
// start (gh_setup, ctx_alloc_arena), and what guess-ahead keeps for Qwen3.5 and Qwen4 with the first guess.
// 64 MiB of it are in rawMemory's measured rest.
func (g *GGUF) rawState(arch string) (int64, error) {
	layers := 0.0
	for _, t := range g.Tensors {
		if m := layerTensor.FindStringSubmatch(t.Name + ".weight"); m != nil && m[2] == "ssm_a" {
			layers++
		}
	}
	inner, err := g.num(arch + ".ssm.inner_size")
	if err != nil {
		return 0, err
	}
	n, err := g.num(arch + ".ssm.state_size")
	if err != nil {
		return 0, err
	}
	if archBuild[arch] == "qwen35" {
		layers *= 1 + guessCopies
	}
	return whole(max(0, float64(4*layers*float64(inner)*float64(n))-64<<20)), nil
}
