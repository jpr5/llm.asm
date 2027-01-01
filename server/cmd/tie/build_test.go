package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func hexSum(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }

// fakeRegistry holds blobs and manifests, and wants a token for them.
type fakeRegistry struct {
	module bool // parts lists every program a second time, with the module that steers
	splits bool // and the CPU containers' once more, with the one that splits a model
	*httptest.Server
	mu     sync.Mutex
	blobs  map[string][]byte
	tags   map[string][]byte
	pulls  int
	logins []string
	fail   int // so many requests get a 503 first
}

func newFakeRegistry(t *testing.T) *fakeRegistry {
	s := &fakeRegistry{blobs: map[string][]byte{}, tags: map[string][]byte{}}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		body, _ := io.ReadAll(r.Body)
		if r.URL.Path == "/token" {
			s.logins = append(s.logins, r.Header.Get("Authorization")+" "+r.URL.Query().Get("scope"))
			access := "pull"
			if r.Header.Get("Authorization") == "Basic "+base64.StdEncoding.EncodeToString([]byte("me:secret")) {
				access = "push"
			}
			fmt.Fprintf(w, `{"token":%q}`, access)
			return
		}
		auth := r.Header.Get("Authorization")
		if auth != "Bearer push" && (auth != "Bearer pull" || r.Method != "GET" && r.Method != "HEAD") {
			w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer realm="%s/token",service="fake"`, s.URL))
			w.WriteHeader(401)
			return
		}
		if s.fail > 0 {
			s.fail--
			w.WriteHeader(503)
			return
		}
		at := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
		switch {
		case r.Method == "POST":
			w.Header().Set("Location", r.URL.Path+"one?state=a%2Fb")
			w.WriteHeader(202)
		case r.Method == "PUT" && strings.Contains(r.URL.Path, "/uploads/"):
			d := r.URL.Query().Get("digest")
			if r.URL.Query().Get("state") != "a/b" || d != "sha256:"+hexSum(body) {
				w.WriteHeader(400)
				return
			}
			s.blobs[d] = body
			w.WriteHeader(201)
		case r.Method == "PUT":
			s.tags[at], s.tags["sha256:"+hexSum(body)] = body, body
			w.WriteHeader(201)
		default:
			m := s.tags
			if strings.Contains(r.URL.Path, "/blobs/") {
				m = s.blobs
			}
			b, ok := m[at]
			if !ok {
				w.WriteHeader(404)
			} else if r.Method == "GET" {
				s.pulls++
				w.Write(b)
			}
		}
	}))
	t.Cleanup(s.Close)
	return s
}

// set and get are for what the requests change too.
func (s *fakeRegistry) set(f func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f()
}

func (s *fakeRegistry) pulled() (n int, logins []string) {
	s.set(func() { n, logins = s.pulls, slices.Clone(s.logins) })
	return
}

func (s *fakeRegistry) host() string { return strings.TrimPrefix(s.URL, "http://") }

// addLayer puts a layer with files into the registry, as buildx makes them.
func (s *fakeRegistry) addLayer(files ...string) map[string]any {
	var flat, packed bytes.Buffer
	w := tar.NewWriter(&flat)
	for i := 0; i < len(files); i += 2 {
		w.WriteHeader(&tar.Header{Name: files[i], Typeflag: tar.TypeReg, Mode: 0o755, Size: int64(len(files[i+1]))})
		io.WriteString(w, files[i+1])
	}
	w.Close()
	z := gzip.NewWriter(&packed)
	z.Write(flat.Bytes())
	z.Close()
	d := "sha256:" + hexSum(packed.Bytes())
	s.set(func() { s.blobs[d] = packed.Bytes() })
	return map[string]any{"repository": s.host() + "/o/tie", "layer": d, "diff_id": "sha256:" + hexSum(flat.Bytes()), "size": packed.Len(), "sha256": hexSum([]byte(files[1]))}
}

// fakeEngine answers like an engine, and says what it was given.
const fakeEngine = `#!/bin/sh
case " $* " in *" hostile "*) ;; esac
[ -z "$HOME$TIE_API_KEY" ] || { echo "the user's environment" >&2; exit 9; }
grep -q refuse-me "$2" && { printf 'bad file \033[2J\n' >&2; exit 2; }
for a; do case $a in */raw.logits) printf logits > "$a" ;; esac; done
echo "PROMPT_TOKENS:1,2" >&2
echo "GEN_TOKENS:3,4,5" >&2
echo "Hello '$5'"
`

func (s *fakeRegistry) parts(t *testing.T, dir string, change func([]map[string]any)) string {
	t.Helper()
	var l []map[string]any
	add := func(name, platform, arch string, layer map[string]any) {
		m := map[string]any{"name": name, "platform": platform, "arch": arch}
		for k, v := range layer {
			m[k] = v
		}
		l = append(l, m)
	}
	for _, p := range []string{"linux/amd64", "linux/arm64"} {
		for _, a := range []string{"qwen3", "qwen35"} {
			add("engine", p, a, s.addLayer("asm-llm", fakeEngine+"# "+p+a))
		}
		add("server", p, "", s.addLayer("server", "server "+p))
	}
	if change != nil {
		change(l)
	}
	if s.module {
		for _, x := range l {
			y := maps.Clone(x)
			switch x["name"] {
			case "engine":
				maps.Copy(y, s.addLayer("asm-llm", fmt.Sprint(fakeEngine, "# steers ", x["platform"], x["arch"])))
			case "server":
				maps.Copy(y, s.addLayer("server", fmt.Sprint("steering server ", x["platform"])))
			}
			y["steering"] = true
			l = append(l, y)
		}
	}
	if s.splits {
		for _, x := range l {
			if name := x["name"].(string); name == "engine" || name == "server" {
				y := maps.Clone(x)
				program := map[string]string{"engine": "asm-llm", "server": "server"}[name]
				maps.Copy(y, s.addLayer(program, fmt.Sprint(fakeEngine, "# splits ", name, x["platform"], x["arch"], x["steering"])))
				y["splitting"] = true
				l = append(l, y)
			}
		}
	}
	b, _ := json.Marshal(map[string]any{"version": "9.8.7", "revision": strings.Repeat("ab", 20), "created": "2026-12-23T09:34:45-08:00", "parts": l})
	return write(t, dir, "parts.json", string(b))
}

type builder struct {
	t     *testing.T
	dir   string
	parts string
	env   []string
}

func (b *builder) run(args ...string) (int, string) {
	b.t.Helper()
	c := exec.Command(os.Args[0], append([]string{"build", "--parts", b.parts, "--base", "Qwen/Qwen3-0.6B@c1899de", "--license", filepath.Join(b.dir, "LICENSE"),
		"--name", "my-model", "--out", filepath.Join(b.dir, "out")}, args...)...)
	// no docker on this PATH: the engine runs as it is, or not at all
	c.Env = append([]string{"TIE_TEST_MAIN=1", "TIE_CACHE=" + filepath.Join(b.dir, "cache"), "HOME=" + b.dir, "TIE_API_KEY=x", "PATH=" + filepath.Join(b.dir, "bin")}, b.env...)
	out, _ := c.CombinedOutput()
	return c.ProcessState.ExitCode(), string(out)
}

func newBuilder(t *testing.T, s *fakeRegistry) *builder {
	dir := t.TempDir()
	os.Mkdir(filepath.Join(dir, "bin"), 0o755)
	write(t, dir, "LICENSE", "the weights' licence\n")
	return &builder{t: t, dir: dir, parts: s.parts(t, dir, nil)}
}

// archive reads an OCI archive: the index's digest and, for a platform, its files and
// its configuration.
func archive(t *testing.T, path, arch string) (string, map[string]string, map[string]any) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	blobs := map[string][]byte{}
	for r := tar.NewReader(f); ; {
		h, err := r.Next()
		if err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(r)
		if n, ok := strings.CutPrefix(h.Name, "blobs/sha256/"); ok && n != "" && n != hexSum(b) {
			t.Errorf("blob %s has other bytes", n)
		}
		blobs["sha256:"+filepath.Base(h.Name)] = b
	}
	return readImage(t, func(d string) []byte {
		if d == "" {
			var x struct{ Manifests []struct{ Digest string } }
			json.Unmarshal(blobs["sha256:index.json"], &x)
			d = x.Manifests[0].Digest
		}
		return blobs[d]
	}, arch)
}

func readImage(t *testing.T, blob func(string) []byte, arch string) (string, map[string]string, map[string]any) {
	t.Helper()
	var index struct {
		Manifests []struct {
			Digest   string
			Platform map[string]string
		}
	}
	top := blob("")
	json.Unmarshal(top, &index)
	for _, m := range index.Manifests {
		if m.Platform["architecture"] != arch {
			continue
		}
		var man struct {
			Config struct{ Digest string }
			Layers []struct{ Digest, MediaType string }
		}
		json.Unmarshal(blob(m.Digest), &man)
		var c struct {
			Config map[string]any
			RootFS struct {
				DiffIDs []string `json:"diff_ids"`
			}
		}
		json.Unmarshal(blob(man.Config.Digest), &c)
		files := map[string]string{}
		for i, l := range man.Layers {
			b := blob(l.Digest)
			if strings.HasSuffix(l.MediaType, "+gzip") {
				z, err := gzip.NewReader(bytes.NewReader(b))
				if err != nil {
					t.Fatal(err)
				}
				b, _ = io.ReadAll(z)
			}
			if c.RootFS.DiffIDs[i] != "sha256:"+hexSum(b) {
				t.Errorf("layer %d is not its diff_id", i)
			}
			for r := tar.NewReader(bytes.NewReader(b)); ; {
				h, err := r.Next()
				if err != nil {
					break
				}
				f, _ := io.ReadAll(r)
				if h.Typeflag == tar.TypeReg {
					files[h.Name] = string(f)
				}
			}
		}
		return "sha256:" + hexSum(top), files, c.Config
	}
	t.Fatalf("no image for %s", arch)
	return "", nil, nil
}

func TestBuildWithoutDocker(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "Given Name.gguf", string(qwen3Model(t).bytes()))
	write(t, b.dir, "NOTICE", "ours")
	args := []string{model, "--eval", "--notice", filepath.Join(b.dir, "NOTICE"), "--llama-cpp", "b12855"}
	if runtime.GOOS != "linux" {
		if code, out := b.run(args...); code != 2 || !strings.Contains(out, "--skip-reference") {
			t.Fatalf("no Linux to run the engine: exit %d\n%s", code, out)
		}
		args = append(args, "--skip-reference")
	}
	s.set(func() { s.fail = 2 })
	code, out := b.run(args...)
	if code != 0 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	raw, _ := os.ReadFile(model)
	for _, want := range []string{"# checking " + model, "# engine and server of release 9.8.7", "built my-model: model sha256 " + hexSum(raw),
		"my-model-server.oci.tar (docker load -i; tag localhost/local/my-model:server-my-model-v9.8.7)", "tag localhost/local/my-model:eval-my-model-v9.8.7)"} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	o := filepath.Join(b.dir, "out")
	manifest, _ := os.ReadFile(filepath.Join(o, "BUILD-server.json"))
	var m struct {
		Reference struct {
			Raw  map[string]any
			Chat map[string]any
		}
		Model, Input map[string]any
	}
	if err := json.Unmarshal(manifest, &m); err != nil {
		t.Fatal(err)
	}
	if m.Input["file"] != "Given Name.gguf" || m.Model["file"] != "my-model.gguf" || m.Model["upstream_revision"] != "c1899de" {
		t.Errorf("BUILD.JSON: %s", manifest)
	}
	if runtime.GOOS == "linux" && (fmt.Sprint(m.Reference.Raw["tokens"], m.Reference.Raw["prompt_tokens"]) != "[3 4 5] [1 2]" ||
		m.Reference.Raw["text"] != "Hello 'Explain why the sky is blue, briefly.'\n" || m.Reference.Chat["text"] == nil) {
		t.Errorf("the reference: %v", m.Reference)
	}
	for _, arch := range []string{"amd64", "arm64"} {
		_, files, c := archive(t, filepath.Join(o, "my-model-server.oci.tar"), arch)
		names := slices.Sorted(func(yield func(string) bool) {
			for n := range files {
				if !yield(n) {
					return
				}
			}
		})
		if want := "asm-llm licenses/APACHE-2.0.TXT licenses/BUILD.JSON licenses/GO-LICENSE.TXT licenses/MIT-LLMASM.TXT licenses/MODEL-NOTICE.TXT licenses/NOTICE.TXT " +
			"licenses/WEIGHTS-LICENSE.TXT model/model.asmbin model/model.asmbin.crc server"; strings.Join(names, " ") != want {
			t.Errorf("%s: %v", arch, names)
		}
		if files["model/model.asmbin"] != string(raw) || files["licenses/BUILD.JSON"] != string(manifest) || files["server"] != "server linux/"+arch ||
			!strings.HasSuffix(files["asm-llm"], "linux/"+arch+"qwen3") || files["licenses/MODEL-NOTICE.TXT"] != "ours" {
			t.Errorf("%s: a file is another", arch)
		}
		l := c["Labels"].(map[string]any)
		if l["io.github.jpr5.tie.build.manifest.sha256"] != hexSum(manifest) || l["io.github.jpr5.tie.model.sha256"] != hexSum(raw) || l["io.github.jpr5.tie.build.attest"] != "1" {
			t.Errorf("%s: labels %v", arch, l)
		}
		_, files, c = archive(t, filepath.Join(o, "my-model-eval.oci.tar"), arch)
		if _, there := files["server"]; there || len(files) != 8 || fmt.Sprint(c["Cmd"]) != "[--chat]" {
			t.Errorf("%s, eval: %d files, %v", arch, len(files), c)
		}
	}

	// again, from the cache alone, and over what is there: the same bytes. A name in the
	// output folder that leads elsewhere is replaced, not followed
	pulls, _ := s.pulled()
	first, _ := os.ReadFile(filepath.Join(o, "my-model-server.oci.tar"))
	outside := write(t, b.dir, "outside", "untouched")
	for _, n := range []string{"my-model.gguf", "BUILD-server.json", "my-model-server.oci.tar"} {
		os.Remove(filepath.Join(o, n))
		if err := os.Symlink(outside, filepath.Join(o, n)); err != nil {
			t.Fatal(err)
		}
	}
	if code, out := b.run(args...); code != 0 {
		t.Fatalf("again: exit %d\n%s", code, out)
	}
	if second, _ := os.ReadFile(filepath.Join(o, "my-model-server.oci.tar")); !bytes.Equal(first, second) {
		t.Error("the same input gave another image")
	}
	if n, _ := s.pulled(); n != pulls {
		t.Error("fetched again what is in the cache")
	}
	if x, _ := os.ReadFile(outside); string(x) != "untouched" {
		t.Errorf("wrote outside the output folder: %q", x)
	}
	if x, _ := os.ReadFile(model); !bytes.Equal(x, raw) {
		t.Error("the model file given is not as it was")
	}

	// what the engine says of a file it refuses, without its control characters
	if runtime.GOOS == "linux" {
		bad := write(t, b.dir, "bad.gguf", string(raw)+"refuse-me")
		if code, out := b.run(bad); code != 2 || !strings.Contains(out, "tie: the engine refused the model (exit 2):\nbad file \\x1b[2J\n") {
			t.Errorf("a file the engine refuses: exit %d\n%q", code, out)
		}
	}
	// without an operating system, where the release has published boot files
	if code, out := b.run(model, "--skip-reference", "--raw", "amd64"); code != 2 || !strings.Contains(out, "release 9.8.7 has no published boot file for qwen3 for linux/amd64") {
		t.Errorf("--raw: exit %d\n%s", code, out)
	}
	b.parts = s.parts(t, b.dir, func(l []map[string]any) {
		boot := s.addLayer("BOOTX64.EFI", bootFile("MZ boot"))
		boot["name"], boot["platform"], boot["arch"] = "boot", "linux/amd64", "qwen3"
		for k := range l[0] {
			delete(l[0], k)
		}
		for k, v := range s.addLayer("asm-llm", fakeEngine+"# linux/amd64qwen3") {
			l[1][k] = v // in place of the Qwen3.5 build, which this test doesn't need
		}
		l[1]["arch"] = "qwen3"
		for k, v := range boot {
			l[0][k] = v
		}
	})
	code, out = b.run(model, "--skip-reference", "--raw", "amd64")
	disk := filepath.Join(o, "tie-my-model-v9.8.7-amd64.img")
	img, err := os.ReadFile(disk)
	if code != 0 || err != nil || !strings.Contains(out, "  raw image (amd64): "+disk+"\n") {
		t.Errorf("--raw: exit %d, %v\n%s", code, err, out)
	}
	for _, want := range []string{"EFI PART", "MZ boot", "model_sha256=" + hexSum(raw) + "\n", "engine_args=--exact\n", "engine_version=9.8.7\n", string(raw)} {
		if !bytes.Contains(img, []byte(want)) {
			t.Errorf("--raw: no %.40q on the disk", want)
		}
	}
	about, _ := os.ReadFile(disk + ".json")
	if sum, _ := os.ReadFile(disk + ".sha256"); string(sum) != hexSum(img)+"  "+filepath.Base(disk)+"\n" || !json.Valid(about) || !bytes.Contains(about, []byte(hexSum(img))) {
		t.Errorf("--raw: %s\n%s", sum, about)
	}
	var expect struct{ Config, Manifest string }
	proof, _ := os.ReadFile(disk + ".expect.json")
	if manifest, _ := os.ReadFile(filepath.Join(o, "BUILD-raw-amd64.json")); json.Unmarshal(proof, &expect) != nil || expect.Manifest != string(manifest) || !strings.Contains(expect.Config, "engine_args=--exact\n") {
		t.Errorf("--raw: what it has to prove: %s", proof)
	}
	if code, out := b.run(model, "--skip-reference", "--raw", "amd64"); code != 0 {
		t.Errorf("--raw again: exit %d\n%s", code, out)
	}
	if again, _ := os.ReadFile(disk); !bytes.Equal(img, again) {
		t.Error("--raw: the same input gave another disk")
	}
	// an AMI of it: only with a bucket, and with something to make it of
	for want, a := range map[string][]string{"--ami needs TIE_BUCKET": {"--raw", "amd64"}, "give --raw or --gpu FAMILY too": {}, "--ami is for the disks arm64, amd64": {"--raw", "amd64-attest"}} {
		if code, out := b.run(append([]string{model, "--skip-reference", "--ami"}, a...)...); code != 2 || !strings.Contains(out, want) {
			t.Errorf("--ami %q: exit %d, want %q\n%s", a, code, want, out)
		}
	}
	write(t, filepath.Join(b.dir, "bin"), "aws", "#!/bin/sh\necho \"$*\" >> \"$AWS_CALLS\"\ncase \"$*\" in *State*) echo available ;; *Images*) read sum name < \"$DISK.sha256\"; printf 'eu-west-1 ami-7 sha256 %s\\n' \"$sum\" > \"$DISK.ami\"; printf 'ami-7\\traw image sha256 %s\\n' \"$sum\" ;; esac\n")
	os.Chmod(filepath.Join(b.dir, "bin", "aws"), 0o755)
	env := b.env
	b.env = append(slices.Clone(env), "TIE_BUCKET=mine", "AWS_REGION=eu-west-1", "AWS_CALLS="+filepath.Join(b.dir, "calls"), "DISK="+disk)
	if code, out := b.run(model, "--skip-reference", "--raw", "amd64", "--ami"); code != 0 || !strings.Contains(out, "  AMI (amd64): ami-7 in eu-west-1, private\n") {
		t.Errorf("--ami: exit %d\n%s", code, out)
	}
	b.env = env
	// every server attests, and --attest from before changes nothing
	b.parts = s.parts(t, b.dir, nil)
	if code, out := b.run(model, "--skip-reference", "--attest"); code != 0 {
		t.Errorf("--attest: exit %d\n%s", code, out)
	}
	_, files, c := archive(t, filepath.Join(o, "my-model-server.oci.tar"), "amd64")
	if c["Labels"].(map[string]any)["io.github.jpr5.tie.build.attest"] != "1" || !strings.Contains(files["licenses/BUILD.JSON"], `"attest": true`) || !strings.Contains(files["licenses/NOTICE.TXT"], "go-sev-guest") {
		t.Error("not said that the server attests: the label, the manifest or the notice")
	}
}

// The GPU container, whose files scripts/dist/test_tie_build.py compares with the script's.
// steeringFile takes one direction out behind layer 1 of a model as wide as this.
func steeringFile(arch string, width int, alpha float32) string {
	one := make([]byte, 4*width) // 1, 0, 0, ...
	binary.LittleEndian.PutUint32(one, math.Float32bits(1))
	return string((&ggufFile{tail: one}).set("general.architecture", 8, "controlvector").set("controlvector.model_hint", 8, arch).
		set("glp.spec_version", 4, uint32(1)).set("glp.mode", 8, "project").set("glp.alpha_default", 6, alpha).
		set("glp.hook_point", 8, "residual_stream_post_layer").tensor("direction.1", 0, uint64(width)).bytes())
}

// The module that steers comes with --steering, or with a steering file, and without them the programs have none of it.
func TestBuildSteering(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "m.gguf", string(qwen3Model(t).bytes()))
	args := []string{model, "--skip-reference", "--platforms", "linux/arm64"}
	if code, out := b.run(append(args, "--steering")...); code == 0 || !strings.Contains(out, "no published engine for linux/arm64 with steering: take a later one, or build without --steering") {
		t.Errorf("a release without the module: exit %d\n%s", code, out)
	}
	s.module = true
	for _, c := range []struct {
		more                  []string
		engine, server, label string
	}{{nil, fakeEngine + "# linux/arm64qwen3", "server linux/arm64", "0"}, {[]string{"--steering"}, fakeEngine + "# steers linux/arm64qwen3", "steering server linux/arm64", "1"}} {
		b.parts = s.parts(t, b.dir, nil)
		if code, out := b.run(append(args, c.more...)...); code != 0 {
			t.Fatalf("%q: exit %d\n%s", c.more, code, out)
		}
		_, files, config := archive(t, filepath.Join(b.dir, "out", "my-model-server.oci.tar"), "arm64")
		if files["asm-llm"] != c.engine || files["server"] != c.server {
			t.Errorf("%q: not the programs that were asked for: %.60q %.60q", c.more, files["asm-llm"], files["server"])
		}
		for k, v := range config["Labels"].(map[string]any) {
			if strings.HasSuffix(k, ".build.steering") && v != c.label {
				t.Errorf("%q: %s is %v", c.more, k, v)
			}
		}
		if env := fmt.Sprint(config["Env"]); strings.Contains(env, "TIE_STEER") {
			t.Errorf("%q: steering is switched on in the image: %s", c.more, env)
		}
	}
	// only with the module, as no release is
	var l map[string]any
	x, _ := os.ReadFile(b.parts)
	json.Unmarshal(x, &l)
	l["parts"] = slices.DeleteFunc(l["parts"].([]any), func(p any) bool { return p.(map[string]any)["steering"] != true })
	x, _ = json.Marshal(l)
	b.parts = write(t, b.dir, "only.json", string(x))
	if code, out := b.run(args...); code == 0 || !strings.Contains(out, "without steering: add --steering") {
		t.Errorf("only with the module: exit %d\n%s", code, out)
	}
}

// The module that splits a model comes with --splitting, into the CPU containers' programs, and with nothing else.
func TestBuildSplitting(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "m.gguf", string(qwen3Model(t).bytes()))
	args := []string{model, "--skip-reference", "--platforms", "linux/arm64"}
	if code, out := b.run(append(args, "--splitting")...); code == 0 || !strings.Contains(out, "no published engine for linux/arm64 with splitting: take a later one, or build without --splitting.  Looked for: engine (qwen3), linux/arm64, without steering and with splitting; the release's list has it without steering and without splitting\n") {
		t.Errorf("a release without the module: exit %d\n%s", code, out)
	}
	s.module, s.splits = true, true
	b.parts = s.parts(t, b.dir, nil)
	for _, c := range []struct {
		more           []string
		engine, server string
		steers, splits string
	}{
		{nil, "# linux/arm64qwen3", "server linux/arm64", "0", "0"},
		{[]string{"--steering"}, "# steers linux/arm64qwen3", "steering server linux/arm64", "1", "0"},
		{[]string{"--splitting"}, "# splits enginelinux/arm64qwen3<nil>", "# splits serverlinux/arm64<nil>", "0", "1"},
		{[]string{"--splitting", "--steering"}, "# splits enginelinux/arm64qwen3true", "# splits serverlinux/arm64true", "1", "1"},
	} {
		if code, out := b.run(append(args, c.more...)...); code != 0 {
			t.Fatalf("%q: exit %d\n%s", c.more, code, out)
		}
		_, files, config := archive(t, filepath.Join(b.dir, "out", "my-model-server.oci.tar"), "arm64")
		if !strings.HasSuffix(files["asm-llm"], c.engine) || !strings.HasSuffix(files["server"], c.server) {
			t.Errorf("%q: not the programs that were asked for: %q %q", c.more, files["asm-llm"], files["server"])
		}
		seen := 0
		for k, v := range config["Labels"].(map[string]any) {
			if want, ok := map[string]string{"steering": c.steers, "splitting": c.splits}[k[strings.LastIndex(k, ".")+1:]]; ok {
				if seen++; v != want {
					t.Errorf("%q: %s is %v", c.more, k, v)
				}
			}
		}
		if seen != 2 {
			t.Errorf("%q: %d labels of modules, want 2", c.more, seen)
		}
		if env := fmt.Sprint(config["Env"]); strings.Contains(env, "TIE_SPLIT") {
			t.Errorf("%q: splitting is set in the image: %s", c.more, env)
		}
		if has := strings.Contains(files["licenses/BUILD.JSON"], `"splitting":true`) || strings.Contains(files["licenses/BUILD.JSON"], `"splitting": true`); has != (c.splits == "1") {
			t.Errorf("%q: the manifest says splitting: %v", c.more, has)
		}
	}
	without := write(t, b.dir, "asm-llm", string(elfHead(183))+"error: --split: this engine was built without splitting (tie build --splitting, make SPLITTING=1)\n")
	for want, more := range map[string][]string{
		"asm-llm was built without splitting: compile it with make SPLITTING=1": {"--engine", without},
		"run a model on one machine":  {"--raw", "arm64"},
		"run a model on one machine ": {"--eval"},
		"it takes no model file":      {"--row", "x"},
		"tie serve MODEL --split 1/4 --at ADDRESS.  What tie build takes is --splitting": {"--split", "1/4"},
		"What tie build takes is --splitting, without a number":                          {"-split=1/4"},
	} {
		if code, out := b.run(append(append(args, "--splitting"), more...)...); code == 0 || !strings.Contains(out, strings.TrimSpace(want)) {
			t.Errorf("--splitting with %q: exit %d\n%s", more, code, out)
		}
	}
}

// Steering files in an image: the server finds them, and the manifest names them.
func TestBuildSteered(t *testing.T) {
	s := newFakeRegistry(t)
	s.module = true
	b := newBuilder(t, s)
	model := write(t, b.dir, "m.gguf", string(qwen3Model(t).bytes()))
	mine, strong := steeringFile("qwen3", 256, 0.5), steeringFile("qwen3", 256, 2)
	file := write(t, b.dir, "mine.gguf", mine)
	dir := filepath.Join(b.dir, "several")
	os.Mkdir(dir, 0o755)
	write(t, dir, "a.gguf", mine)
	write(t, dir, "B-2.gguf", strong)
	write(t, dir, "notes.txt", "x")
	for _, c := range []struct {
		args  []string
		env   []string
		files map[string]string
		says  string // of BUILD.JSON's steering
	}{
		{[]string{"--steer", file}, []string{"TIE_STEERING=1", "TIE_STEER=/steer/steer.gguf"}, map[string]string{"steer/steer.gguf": mine}, `{"alpha":0.5,"content_sha256":"%c","layers":"1","sha256":"` + hexSum([]byte(mine)) + `"}`},
		{[]string{"--steer", file, "--steer-alpha", "0.25"}, []string{"TIE_STEERING=1", "TIE_STEER=/steer/steer.gguf", "TIE_STEER_ALPHA=0.25"}, map[string]string{"steer/steer.gguf": mine},
			`{"alpha":0.25,"content_sha256":"%c","layers":"1","sha256":"` + hexSum([]byte(mine)) + `"}`},
		{[]string{"--steer-dir", dir, "--steer-default", "a", "--steer-max", "3"}, []string{"TIE_STEERING=1", "TIE_STEER_DIR=/steer", "TIE_STEER_MAX=3", "TIE_STEER_DEFAULT=a"},
			map[string]string{"steer/a.gguf": mine, "steer/B-2.gguf": strong},
			`{"default":"a","files":[{"alpha":2,"content_sha256":"%c","layers":"1","name":"B-2","sha256":"` + hexSum([]byte(strong)) + `"},` +
				`{"alpha":0.5,"content_sha256":"%c","layers":"1","name":"a","sha256":"` + hexSum([]byte(mine)) + `"}],"max_strength":3}`},
		{nil, nil, map[string]string{}, "null"},
	} {
		code, out := b.run(append([]string{model, "--skip-reference"}, c.args...)...)
		if code != 0 {
			t.Fatalf("%q: exit %d\n%s", c.args, code, out)
		}
		_, files, config := archive(t, filepath.Join(b.dir, "out", "my-model-server.oci.tar"), "arm64")
		for n := range files {
			if strings.HasPrefix(n, "steer/") != (c.files[n] != "") || c.files[n] != "" && files[n] != c.files[n] {
				t.Errorf("%q: %s in the image is another", c.args, n)
			}
		}
		for n := range c.files {
			if files[n] == "" {
				t.Errorf("%q: no %s in the image", c.args, n)
			}
		}
		var env []string
		for _, e := range config["Env"].([]any) {
			if strings.HasPrefix(e.(string), "TIE_STEER") {
				env = append(env, e.(string))
			}
		}
		if !slices.Equal(env, c.env) {
			t.Errorf("%q: %q, want %q", c.args, env, c.env)
		}
		var m map[string]any
		json.Unmarshal([]byte(files["licenses/BUILD.JSON"]), &m)
		got, _ := json.Marshal(m["steering"])
		content := hexSum([]byte(mine)[len(mine)-4*256:])
		if want := strings.ReplaceAll(c.says, "%c", content); string(got) != want {
			t.Errorf("%q: BUILD.JSON has %s, want %s", c.args, got, want)
		}
		// what tie start then expects of a server with this image
		expect, err := steeringOf([]byte(files["licenses/BUILD.JSON"]))
		a, z := hexSum([]byte(mine)), hexSum([]byte(strong))
		want := map[int][]string{0: nil, 2: {"--steer-sha256", a, "--steer-alpha", "0.5"}, 4: {"--steer-sha256", a, "--steer-alpha", "0.25"}, 6: {"--steer-sha256", z, "--steer-sha256", a}}[len(c.args)]
		if err != nil || !slices.Equal(expect, want) {
			t.Errorf("%q: tie start expects %q, %v", c.args, expect, err)
		}
	}
	// a disk without an operating system: one file beside the model, and LLM.CFG has its fingerprint
	b.parts = s.parts(t, b.dir, func(l []map[string]any) {
		for i, machine := range map[int]string{1: "amd64", 4: "arm64"} { // in place of the Qwen3.5 builds
			for k := range l[i] {
				delete(l[i], k)
			}
			for k, v := range s.addLayer(map[string]string{"amd64": "BOOTX64.EFI", "arm64": "BOOTAA64.EFI"}[machine], bootFile("MZ "+machine)) {
				l[i][k] = v
			}
			l[i]["name"], l[i]["platform"], l[i]["arch"] = "boot", "linux/"+machine, "qwen3"
		}
	})
	for _, c := range []struct{ args, texts []string }{
		{[]string{"--steer", file, "--steer-alpha", "0.25"}, []string{`"alpha":0.25,"layers":"1"}`, "TIESTPAK"}},
		{[]string{"--steer-dir", dir, "--steer-default", "a"}, []string{`"default":"a"`, "TIESTPAK"}},
	} {
		if code, out := b.run(append([]string{model, "--skip-reference", "--raw", "arm64,amd64"}, c.args...)...); code != 0 {
			t.Fatalf("%q --raw: exit %d\n%s", c.args, code, out)
		}
		for _, machine := range []string{"arm64", "amd64"} {
			img, err := os.ReadFile(filepath.Join(b.dir, "out", "tie-my-model-v9.8.7-"+machine+".img"))
			if err != nil {
				t.Fatal(err)
			}
			_, line, _ := bytes.Cut(img, []byte("\nsteering=1\nsteer=STEER.BIN\nsteer_sha256="))
			at := bytes.Index(img, []byte("TIESTPAK\x01\x00"))
			if at < 0 || len(line) < 65 || line[64] != '\n' {
				t.Errorf("%q %s: no STEER.BIN, or not named in LLM.CFG", c.args, machine)
				continue
			}
			pack := img[at:]
			le := binary.LittleEndian
			pack = pack[:le.Uint64(pack[24:])+le.Uint64(pack[32:])+1]
			if got := hexSum(pack); got != string(line[:64]) {
				t.Errorf("%q %s: LLM.CFG has %.64s for STEER.BIN %s", c.args, machine, line, got)
			}
			for _, w := range c.texts {
				if !bytes.Contains(pack, []byte(w)) {
					t.Errorf("%q %s: no %q in STEER.BIN", c.args, machine, w)
				}
			}
		}
	}
	other, wide, bad := write(t, b.dir, "other.gguf", steeringFile("gpt-oss", 256, 1)), write(t, b.dir, "wide.gguf", steeringFile("qwen3", 288, 1)), write(t, b.dir, "bad.gguf", mine[:len(mine)-1])
	for want, args := range map[string][]string{
		"the file is for \"gpt-oss\" models": {"--steer", other}, "models of width 288": {"--steer", wide}, "bad.gguf": {"--steer", bad}, "x.gguf is not a file": {"--steer", b.dir + "/x.gguf"},
		"--steer steers every request": {"--steer", file, "--steer-dir", dir}, "--steer-alpha is": {"--steer-alpha", "1"}, "go with --steer-dir": {"--steer", file, "--steer-max", "1"},
		"no file has this name": {"--steer-dir", dir, "--steer-default", "c"}, "requests may ask for 1 at most": {"--steer-dir", dir, "--steer-max", "1"}, "has no NAME.gguf": {"--steer-dir", filepath.Join(b.dir, "bin")},
		"run the model without it": {"--steer", file, "--eval"}, "has no place for it": {"--steer", file, "--form", "gpu", "--gpu", "nvidia-gb20x-cc"}, "takes no model file": {"--row", "x", "--steer", file},
	} {
		if args[0] == "--row" {
			if code, out := runTie2(append([]string{"build"}, args...)...); code != 2 || !strings.Contains(out, want) {
				t.Errorf("%q: exit %d, want %q\n%s", args, code, want, out)
			}
		} else if code, out := b.run(append([]string{model, "--skip-reference"}, args...)...); code != 2 || !strings.Contains(out, want) {
			t.Errorf("%q: exit %d, want %q\n%s", args, code, want, out)
		}
	}
}

func TestBuildGPU(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	small := smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1})
	model := write(t, b.dir, "model.gguf", string(small.set("llama.attention.key_length", 4, uint32(128)).bytes()))
	args := []string{model, "--gpu", "nvidia-linux", "--form", "container", "--platforms", "", "--skip-reference"}
	if code, out := b.run(args...); code != 2 || !strings.Contains(out, "no published GPU program for nvidia-linux for linux/amd64") {
		t.Errorf("no program: exit %d\n%s", code, out)
	}
	b.parts = s.parts(t, b.dir, func(l []map[string]any) {
		delete(l[4], "arch")
		for k, v := range s.addLayer("tie-gpu", "gpu program") { // in place of the Qwen3.5 build for ARM64
			l[4][k] = v
		}
		l[4]["name"], l[4]["platform"] = "gpu-nvidia-linux", "linux/amd64"
	})
	code, out := b.run(args...)
	tag := "localhost/my-model:gpu-nvidia-linux-my-model-v9.8.7"
	for _, want := range []string{"# this file starts in fast mode on an L4, ", "tag " + tag + ")", "BUILD-gpu-container-nvidia-linux.json\n"} {
		if code != 0 || !strings.Contains(out, want) {
			t.Fatalf("exit %d, no %q\n%s", code, want, out)
		}
	}
	_, files, c := archive(t, filepath.Join(b.dir, "out", "my-model-gpu-nvidia-linux.oci.tar"), "amd64")
	raw, _ := os.ReadFile(model)
	if files["tie-gpu"] != "gpu program" || files["server"] != "server linux/amd64" || files["model/model.gguf"] != string(raw) || files["model/model.gguf.crc"] == "" ||
		!strings.HasPrefix(files["licenses/NOTICE.TXT"], "tie: gpu-container image") {
		t.Error("a file is another")
	}
	if e := fmt.Sprint(c["Env"]); !strings.Contains(e, "TIE_ENGINE_PATH=/tie-gpu TIE_ENGINE_DEFAULT_MODE=fast TIE_MODEL_PATH=/model/model.gguf") {
		t.Errorf("%s", c)
	}
	for _, c := range []struct {
		file *ggufFile
		args []string
		want string
	}{
		{small.set("llama.attention.key_length", 4, uint32(96)), nil, "read attention heads of 64 or 128 values"},
		{small.set("llama.attention.key_length", 4, uint32(128)).tensor("blk.0.ffn_up.weight", 13, 256, 256), nil, "does not read tensors of type Q5_K"},
		{smallModel("gemma4", "<|turn><turn|>", []string{"a", "b"}, []int32{1, 1}).set("gemma4.attention.key_length", 4, uint32(512)), nil, "so the engine does not start with it: gemma4 (width=256, "},
		{small.set("llama.attention.key_length", 4, uint32(128)), []string{"--ple", model}, "--ple is a Qwen4 model's second file"},
	} {
		f := write(t, b.dir, "bad.gguf", string(c.file.bytes()))
		if code, out := b.run(append(append([]string{f}, args[1:]...), c.args...)...); code != 2 || !strings.Contains(out, c.want) {
			t.Errorf("exit %d, want %q\n%s", code, c.want, out)
		}
	}
}

func TestBuildPush(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "model.gguf", string(smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1}).bytes()))
	to := s.host() + "/me/mymodel"
	if code, out := b.run(model, "--skip-reference", "--push", to); code != 2 || !strings.Contains(out, "401") {
		t.Errorf("no login: exit %d\n%s", code, out)
	}
	os.Mkdir(filepath.Join(b.dir, ".docker"), 0o755)
	write(t, filepath.Join(b.dir, ".docker"), "config.json", fmt.Sprintf(`{"auths":{%q:{"auth":%q}}}`, s.host(), base64.StdEncoding.EncodeToString([]byte("me:secret"))))
	s.set(func() { s.logins = nil })
	code, out := b.run(model, "--skip-reference", "--push", to)
	if code != 0 || !strings.Contains(out, "  server image: pushed as "+to+":server-my-model-v9.8.7\n") {
		t.Fatalf("exit %d\n%s", code, out)
	}
	_, logins := s.pulled()
	if strings.Contains(out, "secret") || !slices.ContainsFunc(logins, func(l string) bool { return strings.HasSuffix(l, " repository:me/mymodel:pull,push") }) {
		t.Errorf("logins %q\n%s", logins, out)
	}
	top, files, _ := readImage(t, func(d string) (b []byte) {
		if d == "" {
			d = "server-my-model-v9.8.7"
		}
		s.set(func() {
			if b = s.blobs[d]; b == nil {
				b = s.tags[d]
			}
		})
		return
	}, "arm64")
	if raw, _ := os.ReadFile(model); files["model/model.asmbin"] != string(raw) || files["server"] != "server linux/arm64" {
		t.Error("another image in the registry")
	}
	if !strings.Contains(out, to+"@"+top+" pushed as") {
		t.Errorf("no digest %s in\n%s", top, out)
	}
	if _, err := os.Stat(filepath.Join(b.dir, "out", "my-model-server.oci.tar")); err == nil {
		t.Error("--push also wrote a file")
	}
	// the same again is fine; another image under the same tag is not
	if code, out := b.run(model, "--skip-reference", "--push", to); code != 0 {
		t.Errorf("again: exit %d\n%s", code, out)
	}
	if code, out := b.run(model, "--skip-reference", "--push", to, "--llama-cpp", "x"); code != 2 || !strings.Contains(out, "a version tag is not moved") {
		t.Errorf("another image: exit %d\n%s", code, out)
	}
	b.env = []string{"TIE_FORCE_TAG=1"}
	if code, out := b.run(model, "--skip-reference", "--push", to, "--llama-cpp", "x"); code != 0 {
		t.Errorf("TIE_FORCE_TAG: exit %d\n%s", code, out)
	}
	// the first image is still in the registry, but the tag names the other one now: it isn't moved back
	b.env = nil
	if code, out := b.run(model, "--skip-reference", "--push", to); code != 2 || !strings.Contains(out, "a version tag is not moved") {
		t.Errorf("an image that the registry has, under another one's tag: exit %d\n%s", code, out)
	}
	// a registry that isn't on this machine is spoken to over https only
	if code, out := b.run(model, "--skip-reference", "--push", "registry.invalid/me/mymodel"); code != 2 || !strings.Contains(out, "https://registry.invalid/") {
		t.Errorf("elsewhere: exit %d\n%s", code, out)
	}
}

// The registry can't hand out another engine or server than the release's.
func TestBuildPartsHeldToTheirDigests(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "model.gguf", string(smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1}).bytes()))
	refused := func(what, want string, change func([]map[string]any)) {
		t.Helper()
		b.parts = s.parts(t, b.dir, change)
		os.RemoveAll(filepath.Join(b.dir, "cache"))
		if code, out := b.run(model, "--skip-reference"); code != 2 || !strings.Contains(out, want) {
			t.Errorf("%s: exit %d, want %q\n%s", what, code, want, out)
		}
	}
	other := s.addLayer("asm-llm", "another engine")
	two := s.addLayer("asm-llm", "an engine", "etc/passwd", "x")
	refused("another program", "is not the program that the release lists", func(l []map[string]any) {
		l[3]["layer"], l[3]["diff_id"], l[3]["size"] = other["layer"], other["diff_id"], other["size"]
	})
	refused("another layer", "not the layer that the release lists", func(l []map[string]any) {
		l[3]["layer"], l[3]["size"] = other["layer"], other["size"]
	})
	refused("more than the program", "more than /asm-llm in it", func(l []map[string]any) {
		for k, v := range two {
			l[3][k] = v
		}
	})
	refused("no digest", "has no digest", func(l []map[string]any) { l[0]["sha256"] = "" })
	refused("a repository that is none", "is no repository", func(l []map[string]any) {
		for _, p := range l {
			p["repository"] = "ghcr.io/../x"
		}
	})
	refused("other bytes from the registry", "the registry gave other bytes", func(l []map[string]any) {
		s.set(func() { s.blobs[l[3]["layer"].(string)] = []byte("other") })
	})
	// what is in the cache is held to it too
	b.parts = s.parts(t, b.dir, nil)
	if code, out := b.run(model, "--skip-reference"); code != 0 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	kept, _ := os.ReadDir(filepath.Join(b.dir, "cache"))
	for _, f := range kept {
		os.WriteFile(filepath.Join(b.dir, "cache", f.Name()), []byte("planted"), 0o644)
	}
	if code, out := b.run(model, "--skip-reference"); code != 0 || !strings.Contains(out, "# fetching the engine") {
		t.Errorf("a planted cache: exit %d\n%s", code, out)
	}
}

// bootFile is the smallest that is a boot file: a header without a section.
func bootFile(what string) string {
	b := make([]byte, 0x400)
	copy(b, "MZ")
	put := binary.LittleEndian
	put.PutUint32(b[0x3c:], 0x40)
	copy(b[0x40:], "PE\x00\x00")
	put.PutUint16(b[0x44:], 0x8664)
	put.PutUint16(b[0x54:], 240)   // the optional header
	put.PutUint16(b[0x58:], 0x20b) // PE32+
	put.PutUint32(b[0x58+60:], 0x400)
	put.PutUint32(b[0x58+108:], 16)
	copy(b[0x200:], what)
	return string(b)
}

// The disks for GPUs, from the boot files and NVIDIA's firmware that a release has published.
func TestBuildGPUDisks(t *testing.T) {
	s := newFakeRegistry(t)
	s.module = true
	b := newBuilder(t, s)
	m := qwen3Model(t).set("qwen3.attention.key_length", 4, uint32(128))
	model, table := write(t, b.dir, "model.gguf", string(m.bytes())), write(t, b.dir, "table.gguf", "a table")
	args := []string{model, "--skip-reference", "--form", "gpu", "--gpu", "nvidia-ga10x,nvidia-ad10x"}
	if code, out := b.run(args...); code != 2 || !strings.Contains(out, "release 9.8.7 has no published boot file for a disk with nvidia-ga10x") {
		t.Errorf("no boot file: exit %d\n%s", code, out)
	}
	list, err := os.ReadFile(b.parts)
	if err != nil {
		t.Fatal(err)
	}
	publish := func(gsp string, more ...string) {
		var p map[string]any
		json.Unmarshal(list, &p)
		add := func(name string, l map[string]any) {
			l["name"], l["platform"] = name, "linux/amd64"
			with := maps.Clone(l)
			with["steering"] = true
			p["parts"] = append(p["parts"].([]any), l, with)
		}
		add("boot-gpu-nvidia-ga10x", s.addLayer("BOOTX64.EFI", bootFile("for GA10x")))
		add("boot-gpu-nvidia-ad10x", s.addLayer("BOOTX64.EFI", bootFile("for AD10x, tie:tls")))
		fw := s.addLayer(append([]string{"GSP.DAT", gsp, "NVIDIA/LICENSE.txt", "NVIDIA's licence", "NVIDIA/README.txt", "what it is"}, more...)...)
		fw["version"], fw["sha256"] = "610.43", hexSum([]byte("the firmware"))
		add("firmware-nvidia", fw)
		x, _ := json.Marshal(p)
		b.parts = write(t, b.dir, "parts.json", string(x))
	}
	publish("the firmware")
	code, out := b.run(args...)
	if code != 0 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	raw, _ := os.ReadFile(model)
	o := filepath.Join(b.dir, "out")
	if l, _ := filepath.Glob(o + "/*.oci.tar"); len(l) != 0 {
		t.Errorf("--form gpu made %q", l)
	}
	var images [][]byte
	for f, boot := range map[string]string{"nvidia-ga10x": bootFile("for GA10x"), "nvidia-ad10x": bootFile("for AD10x, tie:tls")} {
		disk := filepath.Join(o, "tie-my-model-v9.8.7-amd64-"+f+".img")
		img, err := os.ReadFile(disk)
		if err != nil || !strings.Contains(out, "  GPU image ("+f+"): "+disk+"\n") {
			t.Fatalf("%v\n%s", err, out)
		}
		images = append(images, img)
		manifest, _ := os.ReadFile(filepath.Join(o, "BUILD-gpu-"+f+".json"))
		// the boot file says whether it has HTTPS, and the port and the notice follow it
		https := strings.Contains(boot, "tie:tls")
		port := map[bool]string{true: "8443", false: "8080"}[https]
		if bytes.Contains(img, []byte("rustls-webpki")) != https {
			t.Errorf("%s: HTTPS %v, and the notice says otherwise", f, https)
		}
		for _, want := range []string{boot, string(manifest), "the firmware", "NVIDIA's licence", "mode=server\nmodel_path=MODEL.GGUF\nport=" + port + "\nmodel_name=my-model\nmodel_sha256=" + hexSum(raw) + "\n", string(raw)} {
			if want == "" || !bytes.Contains(img, []byte(want)) {
				t.Errorf("%s: no %.40q on the disk", f, want)
			}
		}
		var about, build struct {
			SHA256 string
			GPU    struct {
				Family   string
				EFI      string `json:"efi_sha256"`
				Firmware struct{ SHA256, Source string }
			}
			Manifest string `json:"build_manifest_sha256"`
		}
		var expect struct{ Config, Manifest string }
		for name, into := range map[string]any{disk + ".json": &about, filepath.Join(o, "BUILD-gpu-"+f+".json"): &build, disk + ".expect.json": &expect} {
			x, _ := os.ReadFile(name)
			if err := json.Unmarshal(x, into); err != nil {
				t.Errorf("%s: %v", name, err)
			}
		}
		if about.SHA256 != hexSum(img) || about.Manifest != hexSum(manifest) || about.GPU.Family != f || about.GPU.EFI != hexSum([]byte(boot)) || build.GPU.EFI != about.GPU.EFI ||
			build.GPU.Firmware.SHA256 != hexSum([]byte("the firmware")) || about.GPU.Firmware.Source != "NVIDIA driver 610.43 gsp_ga10x.bin" {
			t.Errorf("%s: %+v, %+v", f, about, build)
		}
		if expect.Manifest != string(manifest) || !strings.HasPrefix(expect.Config, "mode=server\nmodel_path=MODEL.GGUF\n") {
			t.Errorf("%s: what it has to prove: %+v", f, expect)
		}
	}
	// a boot file of one's own has its mark, and the other card's is the release's
	mine := write(t, b.dir, "BOOTX64.EFI", bootFile("mine"))
	if code, out := b.run(model, "--skip-reference", "--form", "gpu", "--gpu", "nvidia-ga10x", "--engine", mine); code != 0 {
		t.Errorf("a boot file of one's own: exit %d\n%s", code, out)
	} else if img, err := os.ReadFile(filepath.Join(o, "tie-my-model-v9.8.7-own-amd64-nvidia-ga10x.img")); err != nil || !bytes.Contains(img, []byte("engine_version=9.8.7+own\n")) || !bytes.Contains(img, []byte("mine")) {
		t.Errorf("a boot file of one's own: %v\n%s", err, out)
	}
	// the model is in the same place on both
	if x, y := bytes.Index(images[0], raw), bytes.Index(images[1], raw); x < 0 || x != y {
		t.Errorf("the model is at %d and at %d", x, y)
	}
	for want, a := range map[string][]string{
		"--gpu takes nvidia-ga10x, nvidia-ad10x, nvidia-gb20x": {"--gpu", "amd-v710"},
		"--gpu names one twice":                                {"--gpu", "nvidia-ga10x,nvidia-ga10x"},
		"--form gpu needs --gpu FAMILY":                        {"--form", "gpu"},
		"--ple is a Qwen4 model's second file":                 {"--gpu", "nvidia-ga10x", "--ple", table},
	} {
		if code, out := b.run(append([]string{model, "--skip-reference"}, a...)...); code != 2 || !strings.Contains(out, want) {
			t.Errorf("%q: exit %d, want %q\n%s", a, code, want, out)
		}
	}
	// steered: the file's name and fingerprint are in LLM.CFG, and so in what the image has to prove
	file := write(t, b.dir, "steer.gguf", steeringFile("qwen3", 256, 0.5))
	if code, out := b.run(append(args, "--steer", file)...); code != 0 {
		t.Errorf("steered: exit %d\n%s", code, out)
	} else {
		disk := filepath.Join(o, "tie-my-model-v9.8.7-amd64-nvidia-ad10x.img")
		img, _ := os.ReadFile(disk)
		x, _ := os.ReadFile(disk + ".expect.json")
		var expect struct{ Config, Manifest string }
		json.Unmarshal(x, &expect)
		_, sum, _ := strings.Cut(expect.Config, "\nsteer=STEER.BIN\nsteer_sha256=")
		at := bytes.Index(img, []byte("TIESTPAK\x01\x00"))
		if at < 0 || !bytes.Contains(img, []byte(expect.Config)) || !strings.Contains(expect.Manifest, `"steering"`) {
			t.Fatalf("no steering on the disk: %d, %q", at, expect.Config)
		}
		le := binary.LittleEndian
		if pack := img[at:]; hexSum(pack[:le.Uint64(pack[24:])+le.Uint64(pack[32:])+1])+"\n" != sum {
			t.Errorf("LLM.CFG has another fingerprint than STEER.BIN: %q", sum)
		}
	}
	for what, change := range map[string]func(){"another firmware": func() { publish("another") }, "a file more": func() { publish("the firmware", "more", "x") }} {
		change()
		if code, out := b.run(args...); code == 0 || !strings.Contains(out, "not the firmware that the release lists") {
			t.Errorf("%s: exit %d\n%s", what, code, out)
		}
	}
}

// elfHead is the head of a Linux program: 62 for x86-64, 183 for ARM64.
func elfHead(machine byte) []byte {
	b := make([]byte, 64)
	copy(b, "\x7fELF\x02\x01\x01")
	for at, v := range map[int]byte{16: 2, 18: machine, 20: 1, 52: 64, 54: 56, 58: 64} {
		b[at] = v
	}
	return b
}

// Programs that the user compiled take the place of the release's, for their machine alone.
func TestBuildOwnPrograms(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "model.gguf", string(qwen3Model(t).bytes()))
	head := elfHead(62)
	engine, server := write(t, b.dir, "asm-llm", string(head)+"mine"), write(t, b.dir, "my-server", string(head)+"my server")
	without := write(t, b.dir, "tie-gpu", string(head)+"error: --steer: this engine was built without steering\n")
	if code, out := b.run(model, "--skip-reference", "--steering", "--engine", without); code != 2 || !strings.Contains(out, "tie-gpu was built without steering: compile it with make STEERING=1") {
		t.Errorf("--steering and a program without the module: exit %d\n%s", code, out)
	}
	o := filepath.Join(b.dir, "out")
	code, out := b.run(model, "--skip-reference", "--engine", engine)
	if code != 0 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	_, files, _ := archive(t, filepath.Join(o, "my-model-server.oci.tar"), "amd64")
	if files["asm-llm"] != string(head)+"mine" || files["server"] != "server linux/amd64" || !strings.Contains(files["licenses/BUILD.JSON"], `"engine linux/amd64": "`+hexSum([]byte(files["asm-llm"]))+`"`) ||
		!strings.Contains(files["licenses/BUILD.JSON"], `"platforms": [
   "linux/amd64"
  ]`) {
		t.Errorf("another engine: %.300s\n%s", files["asm-llm"], files["licenses/BUILD.JSON"])
	}
	// it doesn't pass for the release's: the version has a mark, which a receipt gets from BUILD.JSON or LLM.CFG
	if !strings.Contains(files["licenses/BUILD.JSON"], `"version": "9.8.7+own"`) || !strings.Contains(out, ":server-my-model-v9.8.7-own)") ||
		!strings.Contains(out, "# not the release's, but yours: engine linux/amd64 (sha256 "+hexSum([]byte(files["asm-llm"]))+")\n") {
		t.Errorf("an engine of one's own under the release's version:\n%s\n%s", out, files["licenses/BUILD.JSON"])
	}
	list, _ := os.ReadFile(b.parts)
	var p map[string]any
	json.Unmarshal(list, &p)
	l := s.addLayer("BOOTX64.EFI", bootFile("the release's"))
	l["name"], l["platform"], l["arch"] = "boot", "linux/amd64", "qwen3"
	p["parts"] = append(p["parts"].([]any), l)
	list, _ = json.Marshal(p)
	b.parts = write(t, b.dir, "parts.json", string(list))
	boot := write(t, b.dir, "BOOTX64.EFI", bootFile("mine"))
	const plain, marked = "engine_version=9.8.7\n", "engine_version=9.8.7+own\nengine_commit=abab"
	for _, c := range []struct {
		args            []string
		disk, cfg, boot string
		server          string // the version in the container's BUILD.JSON
	}{
		{[]string{"--raw", "amd64", "--engine", boot, "--platforms", "linux/amd64"}, "tie-my-model-v9.8.7-own-amd64.img", marked, "mine", `"version": "9.8.7"`},
		{[]string{"--raw", "amd64", "--server", server, "--platforms", "linux/amd64"}, "tie-my-model-v9.8.7-amd64.img", plain, "the release's", `"version": "9.8.7+own"`},
	} {
		os.RemoveAll(o)
		code, out := b.run(append([]string{model, "--skip-reference"}, c.args...)...)
		img, err := os.ReadFile(filepath.Join(o, c.disk))
		if code != 0 || err != nil || !bytes.Contains(img, []byte(c.cfg)) || !bytes.Contains(img, []byte(c.boot)) {
			t.Errorf("%q: exit %d, %v\n%s", c.args, code, err, out)
			continue
		}
		expect, _ := os.ReadFile(filepath.Join(o, c.disk+".expect.json"))
		about, _ := os.ReadFile(filepath.Join(o, c.disk+".json"))
		manifest, _ := os.ReadFile(filepath.Join(o, "BUILD-raw-amd64.json"))
		mine := c.cfg == marked
		for what, text := range map[string][]byte{"expect": expect, "about": about, "manifest": manifest} {
			if bytes.Contains(text, []byte("9.8.7+own")) != mine {
				t.Errorf("%q: %s: %s", c.args, what, text)
			}
		}
		if bytes.Contains(manifest, []byte(`"own"`)) != mine {
			t.Errorf("%q: %s", c.args, manifest)
		}
		if text, _ := os.ReadFile(filepath.Join(o, "BUILD-server.json")); !bytes.Contains(text, []byte(c.server)) || bytes.Contains(text, []byte(`"own"`)) == mine {
			t.Errorf("%q: the container: %s", c.args, text)
		}
	}
	// this tie knows no release: the version is the checkout's, which this test is in
	args := []string{"build", model, "--name", "my-model", "--base", "o/r", "--license", filepath.Join(b.dir, "LICENSE"), "--out", o, "--skip-reference", "--engine", engine}
	run := func(more ...string) (int, string) {
		c := exec.Command(os.Args[0], append(slices.Clone(args), more...)...)
		c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_VERSION=7.7.7")
		out, _ := c.CombinedOutput()
		return c.ProcessState.ExitCode(), string(out)
	}
	if code, out := run(); code != 2 || !strings.Contains(out, "release 7.7.7 has no published server for linux/amd64.  Compile it in a checkout, and give it with --server") {
		t.Errorf("no server: exit %d\n%s", code, out)
	}
	if code, out := run("--server", server); code != 0 || !strings.Contains(out, "server-my-model-v7.7.7") {
		t.Errorf("both: exit %d\n%s", code, out)
	}
	if code, out := b.run(model, "--skip-reference", "--engine", model); code != 2 || !strings.Contains(out, "is no engine that TIE's make writes") {
		t.Errorf("a model as the engine: exit %d\n%s", code, out)
	}
}

// The disk for confidential VMs has the boot file for them, and disks alone need no container image.
func TestBuildAttestedDisk(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "model.gguf", string(qwen3Model(t).bytes()))
	if code, out := b.run(model, "--skip-reference", "--form", "raw", "--attest"); code != 2 || !strings.Contains(out, "no published boot file with attestation for qwen3 for linux/amd64") {
		t.Errorf("no boot file: exit %d\n%s", code, out)
	}
	list, _ := os.ReadFile(b.parts)
	var p map[string]any
	json.Unmarshal(list, &p)
	for name, what := range map[string]string{"boot": "the plain one", "boot-attest": "the one that attests"} {
		l := s.addLayer("BOOTX64.EFI", bootFile(what))
		l["name"], l["platform"], l["arch"] = name, "linux/amd64", "qwen3"
		p["parts"] = append(p["parts"].([]any), l)
	}
	list, _ = json.Marshal(p)
	b.parts = write(t, b.dir, "parts.json", string(list))
	o := filepath.Join(b.dir, "out")
	for _, args := range [][]string{{"--form", "raw", "--attest"}, {"--form", "raw", "--raw", "amd64,amd64-attest"}} {
		os.RemoveAll(o)
		code, out := b.run(append([]string{model, "--skip-reference"}, args...)...)
		disk := filepath.Join(o, "tie-my-model-v9.8.7-amd64-attest.img")
		img, err := os.ReadFile(disk)
		manifest, _ := os.ReadFile(filepath.Join(o, "BUILD-raw-amd64-attest.json"))
		if code != 0 || err != nil || !bytes.Contains(img, []byte("the one that attests")) || bytes.Contains(img, []byte("the plain one")) || !bytes.Contains(img, manifest) ||
			!bytes.Contains(manifest, []byte(`"attest": true`)) || !strings.Contains(out, "  raw image (amd64-attest): "+disk+"\n") {
			t.Errorf("%q: exit %d, %v\n%s", args, code, err, out)
		}
		if l, _ := filepath.Glob(o + "/*.oci.tar"); len(l) != 0 {
			t.Errorf("%q made %q", args, l)
		}
		plain, err := os.ReadFile(filepath.Join(o, "BUILD-raw-amd64.json"))
		if both := len(args) == 4; both != (err == nil) || bytes.Contains(plain, []byte(`"attest": `)) {
			t.Errorf("%q: the plain disk: %v\n%s", args, err, plain)
		}
	}
	for want, a := range map[string][]string{"give one of the two": {"--form", "raw", "--attest", "--raw", "amd64"}, "--raw takes arm64, amd64 and amd64-attest": {"--raw", "arm64-attest"},
		"--raw amd64-attest needs linux/amd64": {"--raw", "amd64-attest", "--platforms", "linux/arm64"}, "--platforms is empty": {"--platforms", ""}} {
		if code, out := b.run(append([]string{model, "--skip-reference"}, a...)...); code != 2 || !strings.Contains(out, want) {
			t.Errorf("%q: exit %d, want %q\n%s", a, code, want, out)
		}
	}
}

// runTie2 runs tie without a model file in the environment.
func runTie2(args ...string) (int, string) {
	c := exec.Command(os.Args[0], args...)
	c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_WEIGHTS=", "TIE_RAW_ARCH=")
	out, _ := c.CombinedOutput()
	return c.ProcessState.ExitCode(), string(out)
}

// What is wrong with the options is said in words, with exit status 2.
func TestBuildRefusals(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	model := write(t, b.dir, "model.gguf", string(smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1}).bytes()))
	bad := write(t, b.dir, "bad.gguf", string(smallModel("llama", "nobody's", []string{"a", "b"}, []int32{1, 1}).bytes()))
	license, zeros := filepath.Join(b.dir, "LICENSE"), strings.Repeat("0", 64)
	base := []string{"--name", "m", "--base", "o/r", "--license", license}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{model, "--base", "o/r", "--license", license}, "--name must be lower-case letters"},
		{[]string{model, "--name", "../m", "--base", "o/r", "--license", license}, "--name must be lower-case letters"},
		{[]string{model, "--name", "M", "--base", "o/r", "--license", license}, "--name must be lower-case letters"},
		{[]string{model, "--name", "m", "--base", "o/r"}, "--license FILE: the licence text"},
		{[]string{model, "--name", "m", "--base", "o/r", "--license", b.dir + "/none"}, "--license FILE: the licence text"},
		{[]string{model, "--name", "m", "--license", license}, "--base REPO[@COMMIT]"},
		{append([]string{b.dir + "/none"}, base...), "none is not a file"},
		{append([]string{"https://127.0.0.1:1/x.gguf"}, base...), "a model given by URL needs --sha256"},
		{append([]string{model, "--sha256", zeros}, base...), "--sha256 says 0000"},
		{append([]string{bad}, base...), "none of the prompts that TIE has for llama files"},
		{append([]string{model, "--platforms", "linux/s390x"}, base...), "--platforms: linux/arm64 and/or linux/amd64"},
		{append([]string{model, "--push", "ghcr.io/me"}, base...), "--push REGISTRY/OWNER/NAME"},
	} {
		code, out := runTie(t, append([]string{"build", "--out", filepath.Join(b.dir, "out"), "--parts", b.parts}, c.args...)...)
		if code != 2 || !strings.Contains(out, c.want) {
			t.Errorf("%q: exit %d, want 2 and %q\n%s", c.args, code, c.want, out)
		}
	}
	// refused before it reaches a label, a notice or a command
	for _, args := range [][]string{{"--base", "o/r\nLABEL x"}, {"--base", "o/r@$(x)"}, {"--base", "o/r&x"}, {"--platforms", "linux/arm64,linux/arm64"}, {"--platforms", ""},
		{"--push", "ghcr.io/me/../x"}, {"--push", "ghcr.io@evil.example/me/x"}, {"--sha256", "0"}, {"--raw", "s390x"}, {"--raw", "arm64", "--platforms", "linux/amd64"}, {"--raw", "arm64,arm64"}, {"--gpu", "nvidia-linux"}, {"--gpu", "nvidia-gb20x", "--form", "container"}, {"--form", "container"}, {"--row", "x"}, {"--dry-run"}, {"--push"}, {"--form", "eval"}, {"--form", "raw", "--raw", "s390x"}, {"--template-as", "llama"}} {
		c := exec.Command(os.Args[0], append([]string{"build", model, "--parts", b.parts, "--name", "m", "--license", license, "--out", b.dir + "/out", "--skip-reference"}, func() []string {
			if args[0] == "--base" {
				return args
			}
			return append(args, "--base", "o/r")
		}()...)...)
		c.Env = append(os.Environ(), "TIE_TEST_MAIN=1")
		if out, _ := c.CombinedOutput(); c.ProcessState.ExitCode() != 2 || strings.Contains(string(out), "# checking") {
			t.Errorf("%q: exit %d\n%s", args, c.ProcessState.ExitCode(), out)
		}
	}
	// a row takes nothing that says what else to build, and is one of the table
	for want, a := range map[string][]string{"takes no model file": {"--row", "x", model}, "no row 'x' in": {"--row", "x", "--push", "--dry-run"}, "--gpu takes nvidia-ga10x, nvidia-ad10x, nvidia-gb20x, nvidia-gb20x-cc with": {"--row",
		"qwen3-4b-q4_k_m", "--form", "gpu", "--gpu", "amd-v710"}, "set TIE_WEIGHTS to the model file": {"--row", "qwen3-4b-q4_k_m", "--dry-run"}, "a name for --push": {"--row", "x", "--push", "ghcr.io/a/b"}} {
		if code, out := runTie2(append([]string{"build"}, a...)...); code != 2 || !strings.Contains(out, want) {
			t.Errorf("%q: exit %d, want %q\n%s", a, code, want, out)
		}
	}
	// built from source, tie knows no engine
	c := exec.Command(os.Args[0], append([]string{"build", model, "--out", b.dir + "/out"}, base...)...)
	c.Env = append(os.Environ(), "TIE_TEST_MAIN=1")
	if out, _ := c.CombinedOutput(); c.ProcessState.ExitCode() != 2 || !strings.Contains(string(out), "knows no published engine") {
		t.Errorf("no parts: exit %d\n%s", c.ProcessState.ExitCode(), out)
	}
}

// A model by its address: the bytes have to be the ones named, or nothing is built.
func TestBuildFromURL(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	raw := smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1}).bytes()
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", strconv.Itoa(len(raw)))
		w.Write(raw)
	}))
	defer web.Close()
	if code, out := b.run(web.URL+"/a/model.gguf", "--skip-reference", "--sha256", hexSum(raw)); code != 0 || !strings.Contains(out, "# downloading "+web.URL) {
		t.Errorf("exit %d\n%s", code, out)
	}
	os.RemoveAll(filepath.Join(b.dir, "out"))
	code, out := b.run(web.URL+"/a/model.gguf", "--skip-reference", "--sha256", hexSum([]byte("x")))
	if left, _ := os.ReadDir(filepath.Join(b.dir, "out")); code != 2 || !strings.Contains(out, ", expected ") || len(left) != 0 {
		t.Errorf("other bytes: exit %d, left %v\n%s", code, left, out)
	}
}
