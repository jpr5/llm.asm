package main

// tie verify --url URL, --image IMAGE and --model FILE: a server, an image or a model
// file against its build manifest, without attestation.

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"llm-asm/server/internal/stdout"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/imagebuild"
	"llm-asm/server/internal/onefile"
)

type plainVerify struct {
	url, image, platform string
	rerun, plain         bool
}

func (p *plainVerify) flags(fs *flag.FlagSet) {
	oneVar(fs, &p.url, "url", "a running server: its build manifest, and in exact mode (TIE_EXACT=1) the reference answer")
	oneVar(fs, &p.image, "image", "a container image, with Docker or Podman: the engine and the model in it against its manifest")
	oneVar(fs, &p.platform, "platform", "with --image: linux/amd64 or linux/arm64")
	fs.BoolVar(&p.rerun, "rerun", false, "with --image: run the reference again with the image's engine and model. Exit status 3 when it has none to run")
}

// wanted: nothing here has to do with attestation.
func (p *plainVerify) wanted(given map[string]bool) bool {
	return given["url"] || given["image"] || given["model"] && !given["attest"] && !given["receipt"] && !given["evidence"]
}

type verifyUse struct {
	what, arg string
	options   []string
}

// verifyUses is what each option belongs to. One given for something else would not be
// checked, so it is refused. The order is that of the options.
var verifyUses = []verifyUse{
	{"attest", " URL", strings.Fields("manifest steer steer-sha256 steer-alpha insecure-tls plain-http tls-key snp-measurement tdx-measurement rtmr fetch-certs nvidia-collateral attest-platform pcr pcr-base engine-sha256 server-sha256 model-sha256 ple ple-sha256 mtp mtp-sha256 draft-sha256 kev-sha256 efi image-digest config expect machine-id machine-secret allow-no-platform need-gpu save json collateral")},
	{"receipt", " FILE", strings.Fields("manifest steer steer-sha256 steer-alpha tls-key snp-measurement tdx-measurement rtmr fetch-certs nvidia-collateral attest-platform pcr pcr-base engine-sha256 server-sha256 model-sha256 ple ple-sha256 mtp mtp-sha256 draft-sha256 kev-sha256 efi image-digest config expect machine-id machine-secret allow-no-platform need-gpu evidence request at json collateral")},
	{"url", "", []string{"manifest", "steer", "steer-sha256", "steer-alpha", "plain-http"}},
	{"image", "", []string{"manifest", "platform", "rerun"}},
	{"model", "", []string{"manifest"}},
}

var verifyOrder = strings.Fields("url image platform rerun model manifest steer steer-sha256 steer-alpha attest insecure-tls plain-http tls-key snp-measurement tdx-measurement rtmr fetch-certs machine-id machine-secret nvidia-collateral attest-platform pcr pcr-base engine-sha256 server-sha256 efi image-digest config expect model-sha256 ple ple-sha256 mtp mtp-sha256 draft-sha256 kev-sha256 allow-no-platform need-gpu save receipt evidence request at json collateral")

func verifyOptions(given map[string]bool) error {
	var what []string
	for _, u := range verifyUses {
		if given[u.what] && !(u.what == "model" && (given["attest"] || given["receipt"])) {
			what = append(what, u.what)
		}
	}
	if given["attest"] && given["receipt"] {
		what = slices.DeleteFunc(what, func(w string) bool { return w == "receipt" })
	}
	for _, k := range []string{"attest", "receipt"} {
		if slices.Contains(what, k) && len(what) > 1 {
			var others []string
			for _, w := range what {
				if w != k {
					others = append(others, "--"+w)
				}
			}
			return fmt.Errorf("give --%s alone: it does not check %s", k, strings.Join(others, " or "))
		}
	}
	for _, k := range verifyOrder {
		if !given[k] || slices.ContainsFunc(verifyUses, func(u verifyUse) bool { return u.what == k }) {
			continue
		}
		var needs []string
		used := false
		for _, u := range verifyUses {
			if slices.Contains(u.options, k) {
				needs = append(needs, "--"+u.what+u.arg)
				used = used || given[u.what]
			}
		}
		if !used {
			return fmt.Errorf("--%s needs %s: nothing here checks it", k, strings.Join(needs, " or "))
		}
	}
	return nil
}

// orNone: an object, or an empty one for anything else.
func orNone(v any) *object {
	if o, ok := v.(*object); ok {
		return o
	}
	return &object{at: map[string]any{}}
}

func readManifest(file string) (*object, error) {
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	const most = 16 << 20 // it can be out of anybody's image
	if st, err := f.Stat(); err == nil && st.Size() > most {
		return nil, fmt.Errorf("%s is no build manifest: %d bytes", file, st.Size())
	}
	b, err := onefile.All(f, most)
	if err != nil {
		return nil, fmt.Errorf("%s is no build manifest: %w", file, err)
	}
	v, err := readJSON(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %v", file, err)
	}
	o, ok := v.(*object)
	if !ok {
		return nil, fmt.Errorf("%s is no build manifest", file)
	}
	return o, nil
}

func cut(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n])
	}
	return s
}

func (p *plainVerify) run(c *common, token string) (bool, error) {
	var man *object
	var err error
	if c.manifest != "" {
		if man, err = readManifest(c.manifest); err != nil {
			return false, err
		}
	}
	ok, notRun := true, false
	result := func(good bool, f string, a ...any) {
		word := "ok  "
		if !good {
			word, ok = "FAIL", false
		}
		stdout.Println(word, printable(fmt.Sprintf(f, a...)))
	}
	note := func(f string, a ...any) { stdout.Println(printable(fmt.Sprintf(f, a...))) }
	if p.url != "" {
		if man, err = p.server(c, man, token, result, note); err != nil {
			return false, err
		}
	}
	if p.image != "" {
		if man, notRun, err = p.inImage(c, man, result, note); err != nil {
			return false, err
		}
	}
	if man != nil && (p.url != "" || p.image != "") {
		own := map[string]string{}
		for _, k := range orNone(field(man, "engine.own")).keys {
			own[k] = plain(orNone(field(man, "engine.own")).get(k))
		}
		version, _ := field(man, "engine.version").(string)
		for _, l := range verify.OwnPrograms(version, own) {
			note("note: %s", l)
		}
	}
	if c.modelFile != "" {
		if man == nil {
			return false, errors.New("--model needs --manifest")
		}
		sum, err := fileSHA256(c.modelFile)
		if err != nil {
			return false, err
		}
		result(equal(sum, field(man, "model.sha256")), "%s: sha256 equals the manifest's", c.modelFile)
	}
	if ok && notRun {
		os.Exit(3)
	}
	return ok, nil
}

func (p *plainVerify) server(c *common, man *object, token string, result func(bool, string, ...any), note func(string, ...any)) (*object, error) {
	url := strings.TrimRight(p.url, "/")
	cl := &client{plain: p.plain, http: &http.Client{Timeout: 10 * time.Minute, CheckRedirect: func(r *http.Request, _ []*http.Request) error {
		return fmt.Errorf("the server redirects to %s: give --url the server itself", r.URL.Redacted())
	}}}
	ask := func(method, path string, body []byte) (*object, error) {
		b, err := cl.request(method, url+path, token, body)
		if err != nil {
			return nil, err
		}
		v, err := readJSON(b)
		o, ok := v.(*object)
		if err != nil || !ok {
			return nil, fmt.Errorf("%s%s: the answer is no JSON object", url, path)
		}
		return o, nil
	}
	served, err := ask("GET", "/v1/build", nil)
	if err != nil {
		return nil, err
	}
	result(equal(served.get("schema"), imagebuild.Schema), "GET /v1/build: schema %s", plain(served.get("schema")))
	if man != nil {
		result(equal(served, man), "the served manifest equals %s", c.manifest)
	} else {
		note("note: the manifest is the server's own, and so is the reference answer in it (--manifest)")
		man = served
	}
	chat, ok := field(man, "reference.chat").(*object)
	if !ok {
		return man, nil
	}
	want, ok := chat.get("text").(string)
	if !ok {
		return nil, errors.New("the manifest's reference has no text")
	}
	body := &object{at: map[string]any{}}
	body.set("messages", chat.get("messages"))
	body.set("max_tokens", chat.get("max_tokens"))
	says := func(more string) (string, error) {
		answer, err := ask("POST", "/v1/chat/completions", []byte(strings.TrimSuffix(dump(body, ", ", ": "), "}")+more+`, "temperature": 0}`))
		if err != nil {
			return "", err
		}
		if l, _ := answer.get("choices").([]any); len(l) > 0 {
			if got, ok := field(l[0], "message.content").(string); ok {
				return got, nil
			}
		}
		return "", errors.New("the server's answer has no text")
	}
	got, err := says("")
	if err != nil {
		return nil, err
	}
	var exp verify.Expect
	if err := c.steer.expect(&exp); err != nil {
		return nil, err
	}
	if got != want || len(exp.Steer) > 0 { // the reference is the model's alone: is this one steered (docs/STEERING.md)?
		var steering *object
		if models, err := ask("GET", "/v1/models", nil); err == nil {
			if l, _ := models.get("data").([]any); len(l) > 0 {
				steering, _ = field(l[0], "steering").(*object)
			}
		}
		files := []any{steering}
		choice := false
		if steering == nil {
			files = nil
		} else if l, ok := steering.get("files").([]any); ok {
			files, choice = l, true
		}
		for _, f := range exp.Steer {
			result(slices.ContainsFunc(files, func(o any) bool {
				return equal(field(o, "sha256"), strings.ToLower(f.SHA256)) && (choice || f.Alpha == "" || plain(field(o, "alpha")) == f.Alpha)
			}), "the server names the steering file that you expect: sha256 %s%s", f.SHA256, strings.TrimSuffix(", strength "+f.Alpha, ", strength "))
		}
		if choice && got != want {
			note("note: requests to this server choose their steering, and get %s without it: asked again without steering", plain(steering.get("default")))
			if got, err = says(`, "steering": "none"`); err != nil {
				return nil, err
			}
		} else if steering != nil && !choice {
			sum := plain(steering.get("sha256"))
			if len(exp.Steer) == 0 {
				result(false, "the model is STEERED, and you haven't said that you expect that: a file changes its answers. If it is yours, or you have it and trust it, add --steer FILE; if you only know its SHA-256, --steer-sha256 %s", sum)
			}
			note("note: the reference is the model's alone, so the answer was NOT compared")
			return man, nil
		}
	}
	result(got == want, "chat answer equals the reference (exact mode): %s", imagebuild.Repr(cut(got, 80)))
	if got != want {
		note("     reference: %s", imagebuild.Repr(cut(want, 80)))
		note("     a server not in exact mode answers otherwise: start it with TIE_EXACT=1")
	}
	return man, nil
}

// container runs docker or podman and gives what it prints.
func container(tool string, args ...string) (string, error) {
	c := exec.Command(tool, args...)
	var stdout, stderr bytes.Buffer
	c.Stdout, c.Stderr = &stdout, &stderr
	err := c.Run()
	if x := new(exec.ExitError); errors.As(err, &x) {
		s := []rune(strings.TrimSpace(stderr.String()))
		return "", fmt.Errorf("%s %s failed (exit %d): %s", strings.TrimSuffix(filepath.Base(tool), ".exe"), args[0], x.ExitCode(), string(s[max(0, len(s)-600):]))
	}
	return stdout.String(), err
}

func (p *plainVerify) inImage(c *common, man *object, result func(bool, string, ...any), note func(string, ...any)) (*object, bool, error) {
	tool, err := exec.LookPath("docker")
	if err != nil {
		if tool, err = exec.LookPath("podman"); err != nil {
			return nil, false, errors.New("--image needs Docker or Podman, which has the image")
		}
	}
	tmp, err := os.MkdirTemp("", "tie-verify-")
	if err != nil {
		return nil, false, err
	}
	defer os.RemoveAll(tmp)
	if tmp, err = filepath.EvalSymlinks(tmp); err != nil {
		return nil, false, err
	}
	args := []string{"create"}
	if p.platform != "" {
		args = append(args, "--platform", p.platform)
	}
	id, err := container(tool, append(args, p.image)...)
	if err != nil {
		return nil, false, err
	}
	id = strings.TrimSpace(id)
	defer container(tool, "rm", id)
	at := func(name string) string { return filepath.Join(tmp, name) }
	// fetch copies a file out of the image. A link is not followed: it would lead to a file of this computer
	fetch := func(from, to string) error {
		if _, err := container(tool, "cp", id+":"+from, at(to)); err != nil {
			return err
		}
		if st, err := os.Lstat(at(to)); err != nil || !st.Mode().IsRegular() {
			os.RemoveAll(at(to))
			return fmt.Errorf("%s in %s is no file", from, p.image)
		}
		return nil
	}
	var inside *object
	if fetch("/licenses/BUILD.JSON", "BUILD.JSON") == nil {
		if inside, err = readManifest(at("BUILD.JSON")); err != nil {
			return nil, false, fmt.Errorf("/licenses/BUILD.JSON in %s can't be read as a build manifest", p.image)
		}
	} else if man == nil {
		return nil, false, fmt.Errorf("%s has no /licenses/BUILD.JSON: give --manifest", p.image)
	} else {
		note("note: %s has no build manifest; checking it against %s", p.image, c.manifest)
	}
	own := inside
	if own == nil {
		own = man
	}
	if err := fetch("/asm-llm", "asm-llm"); err != nil {
		return nil, false, err
	}
	u, _ := field(own, "model.url").(string)
	hasModel := u == ""
	if hasModel {
		if err := fetch("/model/model.asmbin", "model"); err != nil {
			return nil, false, err
		}
		sum, err := fileSHA256(at("model"))
		if err != nil {
			return nil, false, err
		}
		want := field(own, "model.sha256")
		result(equal(sum, want), "model file in the image: sha256 %s", plain(want))
	}
	if inside != nil {
		out, err := container(tool, "image", "inspect", p.image, "--format", "{{json .Config.Labels}}")
		if err != nil {
			return nil, false, err
		}
		v, _ := readJSON([]byte(out))
		var got any
		for _, k := range orNone(v).keys {
			if strings.HasSuffix(k, ".build.manifest.sha256") {
				got = orNone(v).get(k)
				break
			}
		}
		want, err := fileSHA256(at("BUILD.JSON"))
		if err != nil {
			return nil, false, err
		}
		result(equal(got, want), "label build.manifest.sha256 equals the sha256 of /licenses/BUILD.JSON")
		if man != nil {
			result(equal(inside, man), "/licenses/BUILD.JSON equals %s", c.manifest)
		} else {
			man = inside
		}
	}
	ref := orNone(man.get("reference"))
	refPlatform, _ := ref.get("platform").(string)
	engine, err := fileSHA256(at("asm-llm"))
	if err != nil {
		return nil, false, err
	}
	another := false
	if refPlatform != "" && (p.platform == "" || p.platform == refPlatform) {
		another = !equal(engine, ref.get("engine_sha256"))
		result(!another, "engine binary is the one the reference was recorded with")
	} else {
		on := refPlatform
		if on == "" {
			on = "no platform"
		}
		note("note: the engine binary was not compared: the manifest's is for %s", on)
	}
	if !hasModel {
		note("note: the image has no model file in it, so none was compared")
	}
	if !p.rerun {
		return man, false, nil
	}
	raw, ok := ref.get("raw").(*object)
	if ok {
		wrote, _ := raw.get("tokens").([]any)
		if result(len(wrote) > 0, "the manifest's reference has tokens to compare with (%d)", len(wrote)); len(wrote) == 0 {
			return man, false, nil
		}
	}
	switch {
	case ok && !hasModel:
		note("NOT RUN: --rerun: the image has no model file in it")
		return man, true, nil
	case !ok:
		note("NOT RUN: --rerun: the manifest has no reference to compare with")
		return man, true, nil
	case another:
		note("NOT RUN: --rerun: the engine is another one than the manifest's")
		return man, true, nil
	}
	on := p.platform
	if on == "" {
		on = refPlatform
	}
	_, arch, ok := strings.Cut(on, "/")
	if !ok || arch != "amd64" && arch != "arm64" {
		return nil, false, fmt.Errorf("--rerun on %q: linux/amd64 or linux/arm64", on)
	}
	if err := os.Chmod(at("asm-llm"), 0o755); err != nil {
		return nil, false, err
	}
	// the engine is whatever the image has: it runs in a container only
	text, err := imagebuild.InContainer(tool).Again(arch, tmp, engine, at("model"), ref.get("chat") != nil)
	if err != nil {
		return nil, false, err
	}
	again, err := readJSON([]byte(text))
	if err != nil {
		return nil, false, err
	}
	for _, k := range []string{"tokens", "logits_md5", "stdout_sha256"} {
		result(equal(field(again, "raw."+k), raw.get(k)), "re-run on linux/%s: raw %s identical", arch, k)
	}
	if ref.get("chat") != nil {
		result(equal(field(again, "chat.text"), field(ref, "chat.text")), "re-run on linux/%s: chat text identical", arch)
	}
	return man, false, nil
}
