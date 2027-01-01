// Package imagebuild checks a model file and builds images of it, from what a
// release has published (Build), or in a checkout what a release publishes (Row).
package imagebuild

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math/big"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"llm-asm/server/internal/chatform"
	"llm-asm/server/internal/rules"
)

// Report is what Check found out about a file.
type Report struct {
	File   string
	Arch   string
	Quant  string
	Layers int64
	Notes  []string
	JSON   *Object // the report as tie prints it (check --json) and BUILD.JSON has it
	// Fixed is the file's chat template with a line before it that says its form, where the engine needs that.
	Fixed []byte
}

// CheckOptions: TemplateAs is the form of prompt that the model was made for, on the user's word (package chatform);
// Raw adds what the bare-metal image needs.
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
	var no []string
	if w := g.what(); w != "" {
		no = append(no, w)
	}
	if archBuild[arch] == "" {
		no = append(no, printable(fmt.Sprintf("general.architecture is %s: the engines read %s", repr(archValue), archNames())))
	}
	if no != nil {
		return nil, &Refused{no}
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
	if nl > layersMost {
		problem("%d layers: at most %d", nl, layersMost)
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
		if x.v.Cmp(big.NewInt(rowMost)) > 0 {
			problem("%s %d: no matrix row may be longer than %d values", x.name, x.v, rowMost)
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
		if t.Name == tableName && tabled[arch] {
			if !slices.Contains(tableTypes, t.Type) {
				problem("the table of n-gram rows has type %s, which is not supported (%s)", t.Type, strings.Join(tableTypes, ", "))
			}
			continue
		}
		if !slices.Contains(matrixTypes, t.Type) {
			problem("tensor %s has type %s, which is not supported (Q8_0, Q4_K, and Q6_K, Q5_K, Q3_K, Q2_K, "+
				"Q4_0, Q4_1, Q5_0, Q5_1, the IQ types, MXFP4, NVFP4, Q1_0, Q2_0, F16, BF16, F32, which become Q8_0 at load)",
				t.Name, t.Type)
		} else if n := blockWeights(t.Type); t.Dims[0]%n != 0 {
			problem("tensor %s has type %s on rows of %d weights (a multiple of %d needed)", t.Name, t.Type, t.Dims[0], n)
		}
	}
	if g.byName[tableName] == nil && arch == "deepseek41" {
		problem("the table of n-gram rows (%s) isn't in this file: join the model's files (llama.cpp's llama-gguf-split --merge)", tableName)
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
	if len(tokens) >= vocabMost {
		problem("%d tokens: the tokenizer tables hold fewer than %d", len(tokens), vocabMost)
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
		note("the bare-metal image writes this file's prompts itself: %s (kind %d, shared/chat_rules.inc)", name, kind)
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

// checkTemplate runs the file's chat template on some conversations and says which of TIE's prompts it writes (package
// chatform).  The engines don't run it, they know a family's by its hash or by words in it: where that gives another form, or
// none, the file gets the form's number in a line before its template (chatform.Mark), and the images' engines go by that.
func (g *GGUF) checkTemplate(r *Report, o CheckOptions, fam string, problem, note func(string, ...any)) (*Object, int, error) {
	const key = "tokenizer.chat_template"
	t := (&Object{}).Set("bytes", 0).Set("sha256", nil).Set("fnv1a64", nil).Set("action", "kept").Set("kind", 0)
	tpl, isText := g.get(key).([]byte)
	if g.has(key) && !isText {
		return nil, 0, refuse("%s is no text", key)
	}
	sum := sha256.Sum256(tpl)
	sha := hex.EncodeToString(sum[:])
	if len(tpl) > 0 {
		t.Set("bytes", len(tpl)).Set("sha256", sha).Set("fnv1a64", fmt.Sprintf("%016x", fnv1a64(tpl)))
	}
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

	engine := templateForm(r.Arch, fam, tpl, bos) // what the engine takes it for: 0 nothing, -1 a known one of Qwen's
	set := func(f *chatform.Form) int {
		kind := f.Number
		if kind >= 32 { // (Qwen's own have no kind)
			kind = 0
		}
		t.Set("kind", kind).Set("form", f.Number).Set("known_as", f.Name)
		if o.Raw && templatePrograms[kind] == "" {
			problem("chat template kind %d has no program in the bare-metal images (shared/chat_rules.inc): "+
				"they would refuse every chat request", kind)
		}
		return kind
	}
	give := func(f *chatform.Form, action string) int {
		r.Fixed = []byte(chatform.Mark(string(tpl), f.Number))
		t.Set("action", action)
		return set(f)
	}
	forms := chatform.For(r.Arch)
	form := func(is func(chatform.Form) bool) *chatform.Form {
		if i := slices.IndexFunc(forms, is); i >= 0 {
			return &forms[i]
		}
		return nil
	}
	if chatform.Marked(string(tpl)) > 0 && o.TemplateAs == "" {
		f := form(func(f chatform.Form) bool { return f.Number == engine })
		if f == nil {
			problem("the line before the chat template says form %d, which a %s file can't have", engine, r.Arch)
			return t, 0, nil
		}
		t.Set("action", "kept, with its form")
		return t, set(f), nil
	}

	m, err := chatform.Find(r.Arch, string(tpl), rules.Tools.Template.Text(string(tpl)))
	why := ""
	switch {
	case err != nil:
		why = "it can't be compared: " + err.Error()
	case m.Difference != "":
		why = m.Difference
	}
	t.Set("first_difference", nil)
	if why != "" {
		t.Set("first_difference", why)
	}
	if o.TemplateAs != "" {
		f := form(func(f chatform.Form) bool { return formNamed(f, o.TemplateAs) })
		if f == nil {
			problem("--template-as %s does not fit a %s file (for it there are %s)", o.TemplateAs, r.Arch, formNames(forms))
			return t, 0, nil
		}
		if why == "" && m.Form.Number != f.Number {
			why = "the file's template writes " + m.Form.Name + "'s prompts"
			t.Set("first_difference", why)
		}
		if why != "" {
			note("chat template taken for %s's on your word (--template-as %s); %s", f.Name, o.TemplateAs, why)
			return t, give(f, "form given, approved"), nil
		}
	}
	if why != "" && engine == 0 {
		problem("the chat template (%d bytes, sha256 %s...) writes none of the prompts that TIE has for %s files; %s. "+
			"The engine does not run templates, it writes the prompt itself. If your model was trained on one of its forms, name that: "+
			"--template-as NAME (%s); if not, TIE needs to learn the form (docs/build-your-own.md, Chat templates)", len(tpl), sha[:12], r.Arch, why, formNames(forms))
		return t, 0, nil
	}
	if why != "" { // a known family: its fine-tunes often only word the system message anew
		note("the chat template writes another prompt than TIE will: %s", why)
		f := form(func(f chatform.Form) bool { return f.Number == engine })
		if engine < 0 {
			f = form(func(f chatform.Form) bool { return f.Number >= 32 })
		}
		if f == nil {
			problem("template kind %d has no form for a %s file", engine, r.Arch)
			return t, 0, nil
		}
		return t, set(f), nil
	}
	if m.But != "" {
		note("the chat template writes the same prompts as %s but for one thing: %s; TIE writes it as the maker does", m.Form.Name, m.But)
	}
	if m.Tools != "" {
		note("the chat template writes requests with functions otherwise than TIE: %s", m.Tools)
	}
	if m.Think != "" {
		note("the chat template writes requests with thinking on otherwise than TIE: %s", m.Think)
	}
	if engine == m.Form.Number || engine < 0 {
		return t, set(m.Form), nil
	}
	note("the engine doesn't know this chat template (%d bytes) by its text, but it writes the same prompts as %s: the file gets a line that says so", len(tpl), m.Form.Name)
	return t, give(m.Form, "form given, the same prompts"), nil
}

// formNamed: --template-as names the form, by its name or number, or as this option was once spelled.
func formNamed(f chatform.Form, as string) bool {
	return strings.EqualFold(f.Name, as) || strconv.Itoa(f.Number) == as || as == "qwen35" && f.Name == "Qwen3.5"
}

// CheckFormName: is there a form of this name?
func CheckFormName(as string) error {
	if as == "" || slices.ContainsFunc(chatform.Forms(), func(f chatform.Form) bool { return formNamed(f, as) }) {
		return nil
	}
	return fmt.Errorf("--template-as %q is none of %s", as, formNames(chatform.Forms()))
}

func formNames(l []chatform.Form) string {
	var names []string
	for _, f := range l {
		names = append(names, repr(f.Name))
	}
	return strings.Join(names, ", ")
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
