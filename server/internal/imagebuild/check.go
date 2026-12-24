// Package imagebuild checks a model file and builds images of it, as scripts/tie does
// with a checkout, Python and Docker, but from what a release has published.
package imagebuild

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math/big"
	"path/filepath"
	"slices"
	"strings"
)

// Report is what Check found out about a file.
type Report struct {
	File   string
	Arch   string
	Quant  string
	Layers int64
	Notes  []string
	JSON   *Object // the report as scripts/tie prints it (check --json) and BUILD.JSON has it
	// Fixed is the known chat template that has to take the place of the file's own.
	Fixed []byte
}

// CheckOptions: TemplateAs is the family whose template the file gets on the user's
// word; Raw adds what the bare-metal image needs.
type CheckOptions struct {
	TemplateAs string
	Raw        bool
}

// Check holds the engine's load-time rules against a GGUF file, with a line for each
// problem. The engine checks again when it loads the file, and it is the authority:
// these lines are early and plain.
func Check(path string, o CheckOptions) (*Report, *GGUF, error) {
	g, err := ReadGGUF(path)
	if err != nil {
		return nil, nil, err
	}
	r, err := g.check(o)
	return r, g, err
}

func (g *GGUF) check(o CheckOptions) (*Report, error) {
	var problems, notes []string
	problem := func(f string, a ...any) { problems = append(problems, fmt.Sprintf(f, a...)) }
	note := func(f string, a ...any) { notes = append(notes, fmt.Sprintf(f, a...)) }
	archValue := g.get("general.architecture")
	ab, _ := archValue.([]byte)
	arch := decode(ab)
	if archBuild[arch] == "" {
		return nil, refuse("general.architecture is %s: the engines read %s", repr(archValue), archNames())
	}
	r := &Report{File: filepath.Base(g.Path), Arch: arch}
	js := (&Object{}).Set("file", r.File).Set("bytes", g.Size).Set("architecture", arch).
		Set("tensors", len(g.Tensors)).Set("keys", len(g.order))
	r.JSON = js

	p := arch + "."
	need := []string{"block_count", "embedding_length", "attention.head_count"}
	if arch == "qwen35" || arch == "qwen35moe" {
		need = append(need, "full_attention_interval")
	}
	for _, k := range need {
		if !g.has(p + k) {
			problem("no %s%s in the file", p, k)
		}
	}
	var bad error
	num := func(k string) int64 {
		n, err := g.num(p + k)
		if err != nil && bad == nil {
			bad = err
		}
		return n
	}
	dim, nl := num("embedding_length"), num("block_count")
	mtp := num("nextn_predict_layers") // the MTP blocks after the layers: not run
	ff, nh, nkv, hd := num("feed_forward_length"), num("attention.head_count"), num("attention.head_count_kv"), num("attention.key_length")
	if bad != nil {
		return nil, bad
	}
	nl -= mtp
	if hd == 0 && nh != 0 {
		hd = floorDiv(dim, nh)
	}
	r.Layers = nl
	js.Set("layers", nl).Set("dim", dim).Set("hidden", ff).Set("heads", nh).Set("kv_heads", nkv).Set("head_dim", hd)
	if nl > 255 {
		problem("%d layers: at most 255", nl)
	}
	if dim%32 != 0 || ff%32 != 0 {
		problem("dim %d and hidden dim %d must be multiples of 32", dim, ff)
	}
	if hd%32 != 0 {
		problem("head dim %d must be a multiple of 32", hd)
	}
	if nh != 0 && nkv != 0 && nh%nkv != 0 {
		problem("%d query heads is not a multiple of %d KV heads", nh, nkv)
	}
	for _, x := range []struct {
		name string
		v    *big.Int
	}{{"dim", big.NewInt(dim)}, {"hidden dim", big.NewInt(ff)}, {"query width", new(big.Int).Mul(big.NewInt(nh), big.NewInt(hd))}} {
		if x.v.Cmp(big.NewInt(32768)) > 0 {
			problem("%s %d: no matrix row may be longer than 32768 values", x.name, x.v)
		}
	}

	// tensor types
	count := map[string]int{}
	var seen []string
	for _, t := range g.Tensors {
		if count[t.Type]++; count[t.Type] == 1 {
			seen = append(seen, t.Type)
		}
		if len(t.Dims) < 2 {
			if t.Type != "F32" && t.Type != "F16" && t.Type != "BF16" {
				problem("vector %s has type %s (F32 expected)", t.Name, t.Type)
			}
			continue
		}
		if t.Type == "MXFP4" && arch == "gpt-oss" && mxfp4Names.MatchString(t.Name) ||
			t.Type == "NVFP4" && arch == "inkling2_loop" && nvfp4Names.MatchString(t.Name) {
			continue
		}
		if !slices.Contains(matrixTypes, t.Type) {
			problem("tensor %s has type %s, which is not supported (Q8_0, Q4_K, and Q6_K, Q5_K, Q3_K, Q2_K, "+
				"Q4_0, Q5_0, Q5_1, IQ4_NL, IQ4_XS, IQ3_S, F16, BF16, F32, which become Q8_0 at load; MXFP4 for gpt-oss experts and NVFP4 for Inkling 2's only)",
				t.Name, t.Type)
		} else if slices.Contains(kTypes, t.Type) && t.Dims[0]%256 != 0 {
			problem("tensor %s has type %s on rows of %d weights (a multiple of 256 needed)", t.Name, t.Type, t.Dims[0])
		}
	}
	types := &Object{}
	for _, t := range slices.Sorted(slices.Values(seen)) {
		types.Set(t, count[t])
	}
	js.Set("tensor_types", types)
	ft, isNumber := g.get("general.file_type").(int64)
	if r.Quant = fileTypes[ft]; !isNumber || r.Quant == "" {
		most := 0
		r.Quant = "f32"
		for _, t := range seen {
			if t != "F32" && count[t] > most {
				most, r.Quant = count[t], strings.ToLower(t)
			}
		}
	}
	js.Set("quant", r.Quant)

	// tokenizer
	tokens, ttypes, err := g.tokens()
	if err != nil {
		return nil, err
	}
	fam := familyOf(arch)
	if m := g.get("tokenizer.ggml.model"); fam != "" {
		if b, _ := m.([]byte); string(b) != "gpt2" {
			problem("tokenizer.ggml.model is %s: a Qwen file needs gpt2 (byte-level BPE)", repr(m))
		}
	}
	if len(tokens) == 0 {
		problem("no tokenizer.ggml.tokens")
	}
	if len(tokens) >= 1<<20 {
		problem("%d tokens: the tokenizer tables hold fewer than 2^20", len(tokens))
	}
	if emb := g.byName["token_embd.weight"]; emb != nil && len(tokens) > 0 {
		n := uint64(len(tokens))
		if len(emb.Dims) < 2 {
			problem("token_embd.weight is no matrix")
		} else if emb.Dims[1] < n {
			problem("the embedding has %d rows for a vocabulary of %d tokens", emb.Dims[1], n)
		} else if emb.Dims[1] != n {
			note("the embedding has %d rows, the vocabulary %d tokens", emb.Dims[1], n)
		}
	}
	js.Set("vocab", len(tokens))
	known := slices.Clone(qwenAdded)
	for _, s := range qwen3Specials {
		known = append(known, s.text)
		if arch != "qwen3" {
			continue
		}
		var have any
		if s.id < len(tokens) {
			have = decode(tokens[s.id])
		}
		if have != s.text {
			problem("token %d must be %s for the engine's Qwen3 chat template, the file has %s", s.id, repr(s.text), repr(have))
		}
	}
	// added tokens: control and user-defined entries the engine does not use
	added, pad := 0, 0
	list := []any{}
	for i := range min(len(tokens), len(ttypes)) {
		if ttypes[i] == tokUnused || bytes.HasPrefix(tokens[i], []byte("[PAD")) {
			pad++
		}
		kind := map[int64]string{tokControl: "control", tokUser: "user-defined"}[ttypes[i]]
		if kind == "" {
			continue
		}
		added++
		if t := decode(tokens[i]); !slices.Contains(known, t) {
			list = append(list, (&Object{}).Set("id", i).Set("text", t).Set("type", kind))
		}
	}
	js.Set("added_tokens", added).Set("padding_tokens", pad).Set("added_token_list", list[max(0, len(list)-64):])

	// chat template
	tinfo, kind, err := g.checkTemplate(r, o, fam, problem, note)
	if err != nil {
		return nil, err
	}
	js.Set("template", tinfo)
	if o.Raw && len(problems) == 0 {
		name, _ := tinfo.Get("known_as").(string)
		if name == "" {
			name = fam
		}
		note("the bare-metal image renders this file's chat template itself: %s (kind %d, shared/chat_rules.inc)", name, kind)
	}
	if o.Raw && g.Size >= fat32Max {
		note("the file is %d bytes: on the bare-metal disk it goes in %d parts (FAT32 holds no file of 4 GiB)",
			g.Size, (g.Size+partSize-1)/partSize)
	}
	if o.Raw && len(problems) == 0 {
		var gib [2]int64
		for i, m := range []string{"arm64", "amd64"} {
			if gib[i], err = g.RawGiB(m); err != nil {
				return nil, err
			}
		}
		note("as a bare-metal image it needs a machine with about %d GiB of memory on arm64, %d on amd64 (an "+
			"estimate, at %d tokens of context)", gib[0], gib[1], rawCtx)
	}
	l := make([]string, len(notes))
	for i, n := range notes {
		l[i] = printable(n)
	}
	r.Notes = l
	js.Set("notes", notes)
	if len(problems) > 0 {
		for i, x := range problems {
			problems[i] = "  " + printable(x)
		}
		return nil, &Refused{problems}
	}
	return r, nil
}

// tokens is the vocabulary and the kind of each entry.
func (g *GGUF) tokens() ([][]byte, []int64, error) {
	var tokens [][]byte
	var kinds []int64
	switch l := g.get("tokenizer.ggml.tokens").(type) {
	case nil:
	case *list:
		if l.n > 0 && len(l.strs) != l.n {
			return nil, nil, refuse("tokenizer.ggml.tokens is no list of texts")
		}
		tokens = l.strs
	default:
		return nil, nil, refuse("tokenizer.ggml.tokens is no list of texts")
	}
	switch l := g.get("tokenizer.ggml.token_type").(type) {
	case nil:
	case *list:
		for i := range l.n {
			var n int64
			ok := l.raw != nil
			if ok {
				n, ok = l.at(i).(int64)
			}
			if !ok {
				return nil, nil, refuse("tokenizer.ggml.token_type is no list of whole numbers")
			}
			kinds = append(kinds, n)
		}
	default:
		return nil, nil, refuse("tokenizer.ggml.token_type is no list of whole numbers")
	}
	return tokens, kinds, nil
}

func (g *GGUF) checkTemplate(r *Report, o CheckOptions, fam string, problem, note func(string, ...any)) (*Object, int, error) {
	const key = "tokenizer.chat_template"
	t := (&Object{}).Set("bytes", 0).Set("sha256", nil).Set("fnv1a64", nil).Set("action", "kept")
	tpl, isText := g.get(key).([]byte)
	if g.has(key) && !isText {
		return nil, 0, refuse("%s is no text", key)
	}
	sum := sha256.Sum256(tpl)
	sha := hex.EncodeToString(sum[:])
	if len(tpl) > 0 {
		t.Set("bytes", len(tpl)).Set("sha256", sha).Set("fnv1a64", fmt.Sprintf("%016x", fnv1a64(tpl)))
	}
	if fam == "" {
		if !isText {
			problem("no tokenizer.chat_template: the engine refuses a file without one")
			return t, 0, nil
		}
		bos := true
		switch b := g.get("tokenizer.ggml.add_bos_token").(type) {
		case bool:
			bos = b
		case int64:
			bos = b != 0
		}
		kind := templateKind(r.Arch, tpl, bos)
		if kind < 0 {
			problem("the chat template (%d bytes, sha256 %s...) is none the engine knows for %s: it refuses "+
				"the file, with or without an OS (docs/build-your-own.md, Chat templates)", len(tpl), sha[:12], r.Arch)
			return t, 0, nil
		}
		name := templatePrograms[kind]
		if r.Arch == "qwen3next" {
			name = "qwen3-next"
		}
		t.Set("kind", kind).Set("action", "kept (the engine recognises this family's template itself)")
		if name != "" {
			t.Set("known_as", name)
		} else if o.Raw {
			problem("chat template kind %d has no program in the bare-metal images (shared/chat_rules.inc): "+
				"they would refuse every chat request", kind)
		}
		return t, kind, nil
	}

	defer func() { t.Set("kind", 0) }()
	if !isText {
		problem("no tokenizer.chat_template: the engine refuses a Qwen file without one")
		return t, 0, nil
	}
	known, h := knownTemplates(fam), fnv1a64(tpl)
	if slices.Contains(engineTemplates[fam], h) {
		name := "(listed by hash)"
		if i := slices.IndexFunc(known, func(k knownTemplate) bool { return k.hash == h }); i >= 0 {
			name = known[i].file
		}
		t.Set("known_as", name)
		return t, 0, nil
	}
	want := map[string]string{"qwen3": "qwen3_chat_template.jinja", "qwen35": "qwen35_chat_template.jinja"}[o.TemplateAs]
	d, err := renderTemplate(tpl, known)
	if err == errNoJinja && o.TemplateAs != "" {
		// the user vouches for the format: the comparison would only have been recorded
		d = &rendering{Differences: make([]*string, len(known))}
		not := "not compared (no jinja2)"
		for i := range known {
			d.Differences[i] = &not
		}
	} else if err != nil {
		return nil, 0, err
	}
	if i := slices.Index(d.Differences, nil); i >= 0 {
		t.Set("action", "replaced-equivalent").Set("known_as", known[i].file).Set("renderings", d.Cases)
		r.Fixed = known[i].text
		note("chat template (%d bytes) is not a known one, but renders as %s in all %d test cases: "+
			"it will be replaced by that text", len(tpl), known[i].file, d.Cases)
		return t, 0, nil
	}
	if o.TemplateAs != "" {
		if o.TemplateAs != fam {
			problem("--template-as %s does not fit a %s file (family %s)", o.TemplateAs, r.Arch, fam)
			return t, 0, nil
		}
		i := slices.IndexFunc(known, func(k knownTemplate) bool { return k.file == want })
		t.Set("action", "replaced-approved").Set("known_as", want).Set("renderings", d.Cases).Set("first_difference", *d.Differences[i])
		r.Fixed = known[i].text
		note("chat template replaced by %s on your word (--template-as %s); first difference: %s", want, o.TemplateAs, *d.Differences[i])
		return t, 0, nil
	}
	order := make([]int, len(known))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if known[a].hash < known[b].hash {
			return -1
		}
		return 1
	})
	closest := *d.Differences[order[0]]
	for _, i := range order {
		if s := *d.Differences[i]; len([]rune(s)) < len([]rune(closest)) {
			closest = s
		}
	}
	problem("the chat template (%d bytes, sha256 %s...) is none the engine knows, and it renders differently "+
		"from each known %s template (closest: %s). The engine does not run templates: it renders its "+
		"own built-in %s template. If your model was trained on that format, pass --template-as %s; "+
		"if not, it needs a template the engine has (docs/build-your-own.md, Chat templates)",
		len(tpl), sha[:12], fam, closest, fam, fam)
	return t, 0, nil
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

// Summary is what `tie check` prints of a file that passed.
func (r *Report) Summary(path string) []string {
	t, types := r.JSON.Get("template").(*Object), r.JSON.Get("tensor_types").(*Object)
	name, _ := t.Get("known_as").(string)
	if name == "" {
		name = t.Get("action").(string)
	}
	var tl []string
	for _, k := range types.keys {
		tl = append(tl, fmt.Sprintf("%s %d", k, types.at[k]))
	}
	l := []string{fmt.Sprintf("%s: %s, %d layers, dim %d, %d tokens (%d control or user-defined), %s; template %s",
		path, r.Arch, r.Layers, r.JSON.Get("dim"), r.JSON.Get("vocab"), r.JSON.Get("added_tokens"), strings.Join(tl, ", "), name)}
	for _, a := range r.JSON.Get("added_token_list").([]any) {
		a := a.(*Object)
		l = append(l, fmt.Sprintf("  added token %d %s (%s): the model may write it; text in a prompt is not split into it",
			a.Get("id"), repr(a.Get("text")), a.Get("type")))
	}
	for _, n := range r.Notes {
		l = append(l, "note: "+n)
	}
	for i := range l {
		l[i] = printable(l[i])
	}
	return l
}

// ReportJSON is what `tie check --json` prints.
func (r *Report) ReportJSON() string { return dumpJSON(r.JSON, jsonStyle{terminal: true}) }
