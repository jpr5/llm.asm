package imagebuild

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/cards"
)

// A checkout whose scripts write down how they were called, and a docker whose engine answers.
func fakeCheckout(t *testing.T) (calls func() string, run func(change func(*Row)) error) {
	t.Helper()
	for _, x := range []string{"sh", "git"} {
		if _, err := exec.LookPath(x); err != nil {
			t.Skip("no " + x)
		}
	}
	dir := t.TempDir()
	co, log := filepath.Join(dir, "co"), filepath.Join(dir, "calls")
	put := func(name, text string, mode os.FileMode) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, []byte(text), mode); err != nil {
			t.Fatal(err)
		}
	}
	const note = "#!/bin/sh\necho \"$(basename \"$0\") $*|$WEIGHTS|$ATTEST|$RAW_ARCH|$TIE_MODEL_URL|$TIE_PLE_URL|$PLE|$VERSION|$TIE_MTP_URL\" >> \"$CALLS\"\n[ -z \"$LABELS_FILE\" ] || cat \"$LABELS_FILE\" >> \"$CALLS\"\n"
	for _, s := range []string{"dist/build-push.sh", "dist/raw-image.sh", "dist/licenses.sh", "gpu/image.sh"} {
		put(filepath.Join(co, "scripts", s), note, 0o755)
	}
	put(co+"/scripts/gpu/container.sh", note+"[ -z \"$ATTESTED\" ] || echo '{\"containerimage.digest\":\"sha256:ab\"}' > \"$ATTESTED\"\n", 0o755)
	put(co+"/scripts/gpu/bm.sh", note+"d=$(dirname \"$0\")/../../build/gpu/bm/$1; mkdir -p \"$d\"; echo efi > \"$d/BOOTX64.EFI\"\n", 0o755)
	put(co+"/scripts/gpu/vfio.sh", note+"d=$(dirname \"$0\")/../../build/gpu/vfio/$1; mkdir -p \"$d\"; echo prog > \"$d/tie-gpu\"\n", 0o755)
	put(co+"/gpu/firmware.pins", "version 1.2\nfile firmware/gsp_ga10x.bin 7 aa\n", 0o644)
	put(co+"/"+releasedAt, "row\tmodel\tquant\tkind\tarch\tupstream\trevision\textra_upstream\tplatforms\tforms\tship\n"+
		"ours-q8_0\tours\tq8_0\texport\tqwen3\to/ours\tc1\t-\tlinux/amd64\tserver,eval,raw\tyes\n"+
		"far-q4\tfar\tq4_k_m\tfetch\tqwen3\to/far\tunpinned\to/far-GGUF\tlinux/amd64\tserver,gpu-nvidia-ga10x\tyes\n", 0o644)
	put(co+"/scripts/dist/pins/far-q4.tsv", "# x\no/far-GGUF\tc2\tdir/far.gguf\t"+strings.Repeat("ab", 32)+"\t1000\no/far-PLE\tc3\tple.gguf\t"+strings.Repeat("cd", 32)+"\t2000\tple\n"+
		"o/far-MTP\tc4\tmtp-far.gguf\t"+strings.Repeat("ef", 32)+"\t300\tmtp-cpu\n", 0o644)
	put(dir+"/bin/docker", `#!/bin/sh
case "$1" in
version) echo amd64 ;;
buildx) for a; do case $a in type=local,dest=*) mkdir -p "${a#type=local,dest=}"; echo engine > "${a#type=local,dest=}/asm-llm" ;; esac; done ;;
run) for a; do case $a in *:/o/raw.logits) o=${a%/raw.logits:/o/raw.logits} ;; esac; done
  case "$*" in *--print-tokens*) echo "GEN_TOKENS:1,2 PROMPT_TOKENS:3" >&2; echo logits > "$o/raw.logits" ;; *) echo Hello ;; esac ;;
esac
`, 0o755)
	git := exec.Command("sh", "-c", "git init -q && git add -A && git -c user.email=a@b -c user.name=a -c commit.gpgsign=false commit -qm x")
	git.Dir = co
	if out, err := git.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for k, v := range map[string]string{"PATH": dir + "/bin:" + os.Getenv("PATH"), "CALLS": log, "TIE_WEIGHTS": "", "TIE_PLE_PATH": "", "TIE_VERSION": "1.2.3", "TIE_RAW_ARCH": "", "LABELS_FILE": "",
		"TIE_DRY_RUN": "", "TIE_LOCAL_REGISTRY": "", "TIE_MODEL_URL": "", "TIE_PLE_URL": "", "ATTEST": "", "GITHUB_ENV": ""} {
		t.Setenv(k, v)
	}
	t.Chdir(filepath.Join(co, "scripts")) // any folder of the checkout
	return func() string { b, _ := os.ReadFile(log); return string(b) }, func(change func(*Row)) error {
		os.Remove(log)
		r := &Row{Name: "ours-q8_0", Form: "server", Say: func(string, ...any) {}}
		change(r)
		return r.Run()
	}
}

func rowManifest(t *testing.T, name string) (m map[string]any) {
	t.Helper()
	b, err := os.ReadFile("../build/dist/" + name)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestRow(t *testing.T) {
	calls, run := fakeCheckout(t)
	weights := filepath.Join(t.TempDir(), "ours.asmbin")
	os.WriteFile(weights, []byte("ASML\x03\x00\x00\x00rest"), 0o644)

	if err := run(func(*Row) {}); err == nil || !strings.Contains(err.Error(), "set TIE_WEIGHTS to the model file of row ours-q8_0") {
		t.Error(err)
	}
	t.Setenv("TIE_WEIGHTS", weights)
	if err := run(func(r *Row) { r.Attest, r.Push = true, true }); err != nil {
		t.Fatal(err)
	}
	if want := "build-push.sh --push ours-q8_0 server|" + weights + "|1|||||1.2.3|\n"; calls() != want {
		t.Errorf("%q, want %q", calls(), want)
	}
	m := rowManifest(t, "ours-q8_0/BUILD-server.json")
	if got := fmt.Sprint(m["form"], m["attest"], m["name"], m["check"], m["reference"].(map[string]any)["raw"].(map[string]any)["tokens"], m["model"].(map[string]any)["format"]); got != "servertrueoursmap[format:asmbin version:3] [1 2]asmbin" {
		t.Error(got)
	}
	if err := run(func(r *Row) { r.Form, r.Attest, r.SkipReference = "raw", true, true }); err != nil || !strings.HasPrefix(calls(), "raw-image.sh ours-q8_0|"+weights+"|1|amd64|") {
		t.Errorf("%v %q", err, calls())
	}
	if m := rowManifest(t, "ours-q8_0/BUILD-raw-amd64-attest.json"); m["form"] != "raw" || m["attest"] != true {
		t.Error(m)
	}
	t.Setenv("TIE_WEIGHTS", "")
	if err := run(func(r *Row) { r.Name = "far-q4" }); err != nil {
		t.Fatal(err)
	}
	model := rowManifest(t, "far-q4/BUILD-server.json")["model"].(map[string]any)
	if model["url"] != "https://huggingface.co/o/far-GGUF/resolve/c2/dir/far.gguf" || model["ple"].(map[string]any)["bytes"] != 2000.0 || model["file"] != "far.gguf" || model["upstream_revision"] != "" {
		t.Error(model)
	}

	for want, change := range map[string]func(*Row){
		`no row 'none' in scripts/dist/models.tsv`: func(r *Row) { r.Name = "none" },
		`no row 'row' in`:                          func(r *Row) { r.Name = "row" },
		"--form is server, eval":                   func(r *Row) { r.Form = "disk" },
		"--attest is for a server image":           func(r *Row) { r.Form, r.Attest = "eval", true },
		"--form gpu needs --gpu":                   func(r *Row) { r.Form = "gpu" },
		"--gpu goes with --form gpu":               func(r *Row) { r.GPU = []string{"nvidia-ga10x"} },
		"--push is for":                            func(r *Row) { r.Form, r.Push = "raw", true },
		"--gpu takes nvidia-ga10x, nvidia-ad10x, nvidia-gb20x, nvidia-gb20x-cc with --form gpu": func(r *Row) { r.Form, r.GPU = "gpu", []string{GPULinux} },
		"row far-q4 has no form gpu-nvidia-ad10x in scripts/dist/models.tsv":                    func(r *Row) { r.Name, r.Form, r.GPU = "far-q4", "gpu", []string{"nvidia-ad10x"} },
		"set TIE_WEIGHTS to the model file of row far-q4: this image carries it (FETC":          func(r *Row) { r.Name, r.Form, r.GPU = "far-q4", "gpu", []string{"nvidia-ga10x"} },
	} {
		if err := run(change); err == nil || !strings.Contains(err.Error(), want) || calls() != "" {
			t.Errorf("%v, want %q; calls %q", err, want, calls())
		}
	}
	t.Chdir(t.TempDir())
	if err := run(func(*Row) {}); err == nil || !strings.Contains(err.Error(), "run it in a checkout") {
		t.Error(err)
	}
}

// A container of a row that the image downloads: the check reads the file's first bytes alone.
func TestRowGPUContainer(t *testing.T) {
	calls, run := fakeCheckout(t)
	file := make([]byte, 0, 1000)
	asked := ""
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked += r.URL.Path + " " + r.Header.Get("Range") + "\n"
		w.WriteHeader(206)
		w.Write(file)
	}))
	defer s.Close()
	t.Setenv("HF_ENDPOINT", s.URL)
	t.Setenv("TIE_LOCAL_REGISTRY", "127.0.0.1:5000")
	t.Setenv("TIE_OWNER", "me")
	container := func(r *Row) { r.Name, r.Form, r.GPU = "far-q4", "container", []string{GPULinux} }
	if err := run(container); err == nil || calls() != "" { // no model file
		t.Errorf("%v %q", err, calls())
	}
	if want := "/o/far-GGUF/resolve/c2/dir/far.gguf bytes=0-999\n"; asked != want {
		t.Errorf("asked for %q", asked)
	}
	t.Setenv("TIE_LOCAL_REGISTRY", "ghcr.io")
	if err := run(func(r *Row) { container(r); r.DryRun = true }); err != nil { // nothing is built
		t.Error(err)
	}
	r := &Row{Name: "far-q4", Form: "container", GPU: []string{GPULinux}, Say: func(string, ...any) {}, root: "..", work: t.TempDir(), version: "1.2.3", commit: "c", env: map[string]string{}}
	if err := r.read(); err != nil {
		t.Fatal(err)
	}
	m := (&Object{}).Set("model", (&Object{}).Set("url", r.pin.url()).Set("bytes", r.pin.bytes))
	if err := r.gpuContainer(GPULinux, m, "e", nil); err == nil || !strings.Contains(err.Error(), "not ghcr.io") {
		t.Error(err)
	}
	t.Setenv("TIE_LOCAL_REGISTRY", "127.0.0.1:5000")
	if err := r.gpuContainer(GPULinux, m, "e", nil); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"container.sh nvidia-linux 127.0.0.1:5000/me/tie:gpu-far-q4-v1.2.3|", "|" + r.pin.url() + "|" + r.plePin.url() + "|",
		"io.github.jpr5.tie.model.ple.bytes=2000\n", "org.opencontainers.image.licenses=MIT AND Apache-2.0 AND BSD-3-Clause\n", "io.github.jpr5.tie.model.upstream.extra=o/far-GGUF@c2\n"} {
		if !strings.Contains(calls(), want) {
			t.Errorf("no %q in\n%s", want, calls())
		}
	}
	if strings.Contains(calls(), "model.mtp") { // mtp-cpu: not for a GPU container
		t.Errorf("a guessing layer for the CPU engines alone:\n%s", calls())
	}
	r.mtpGPU = true
	if err := r.gpuContainer(GPULinux, m, "e", nil); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"io.github.jpr5.tie.model.mtp.sha256=" + r.mtpPin.sha256 + "\n", "io.github.jpr5.tie.model.mtp.url=" + r.mtpPin.url() + "\n", "|" + r.mtpPin.url() + "\n"} {
		if !strings.Contains(calls(), want) {
			t.Errorf("no %q in\n%s", want, calls())
		}
	}
	if b, _ := os.ReadFile(filepath.Join(r.work, "gpu.digest")); string(b) != "sha256:ab\n" {
		t.Errorf("the digest: %q", b)
	}
}

// The containers for the cards that no release publishes a program for: a model of one's own, in a checkout.
func TestContainersFromCheckout(t *testing.T) {
	calls, _ := fakeCheckout(t)
	license := filepath.Join(t.TempDir(), "LICENSE")
	os.WriteFile(license, []byte("mine"), 0o644)
	b := &Build{Name: "m", License: license, base: "o/r", report: &Report{Arch: "qwen3", Quant: "q4_k_m"}, Say: func(string, ...any) {},
		names: names{project: "tie", owner: "local", registry: "localhost", image: "m", source: engineSource, labels: "io.github.jpr5.tie"}}
	out := t.TempDir()
	m := (&Object{}).Set("model", (&Object{}).Set("sha256", "aa").Set("bytes", int64(5)).Set("format", "gguf"))
	made, err := b.fromCheckout([]string{gpuAMD, "nvidia-ga10x"}, out, "/w/m.gguf", m, "e", nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"  GPU container (amd-v710): localhost/m:gpu-amd-v710-m-v1.2.3", "  GPU container (nvidia-ga10x): localhost/m:gpu-nvidia-ga10x-m-v1.2.3"}; fmt.Sprint(made) != fmt.Sprint(want) {
		t.Errorf("%q", made)
	}
	for _, want := range []string{"vfio.sh amd-v710|", "container.sh nvidia-ga10x localhost/m:gpu-nvidia-ga10x-m-v1.2.3|/w/m.gguf|", "licenses=MIT AND LicenseRef-Weights AND BSD-3-Clause AND LicenseRef-LICENSE.amdgpu\n"} {
		if !strings.Contains(calls(), want) {
			t.Errorf("no %q in\n%s", want, calls())
		}
	}
	if b, _ := os.ReadFile(filepath.Join(out, "models.tsv")); !strings.HasSuffix(string(b), "\nm\tm\tq4_k_m\tuser\tqwen3\to/r\tunpinned\t-\tlinux/amd64\traw,gpu-amd-v710,gpu-nvidia-ga10x\tyes\n") {
		t.Errorf("the scripts' table: %q", b)
	}
	// a DGX Spark's, whose engine has programs for fewer families, and says which of them a Spark has run
	said := ""
	b.Say = func(f string, a ...any) { said += fmt.Sprintf(f, a...) + "\n" }
	made, err = b.fromCheckout([]string{gpuARM}, out, "/w/m.gguf", m, "e", &shape{arch: "qwen3", types: []string{"Q4_K"}})
	if err != nil || fmt.Sprint(made) != "[  GPU container (nvidia-linux-arm64): localhost/m:gpu-nvidia-linux-arm64-m-v1.2.3]" || !strings.Contains(said, "on a DGX Spark") {
		t.Errorf("%q, %v, %q", made, err, said)
	}
	if l := calls(); !strings.Contains(l, "vfio.sh nvidia-linux-arm64|") || !strings.Contains(l, "container.sh nvidia-linux-arm64 localhost/m:gpu-nvidia-linux-arm64-m-v1.2.3|") {
		t.Errorf("%q", l)
	}
	if b, _ := os.ReadFile(filepath.Join(out, "models.tsv")); !strings.Contains(string(b), "\tlinux/amd64,linux/arm64\traw,gpu-nvidia-linux-arm64\t") {
		t.Errorf("the scripts' table: %q", b)
	}
	for arch, want := range map[string]string{"qwen3": "", "nemotron_h": "", "llama": "on a GPU for nvidia-linux-arm64 images yet (a DGX Spark)"} {
		if err := (&shape{arch: arch, types: []string{"Q4_K"}}).startsIn(gpuARM, cards.Start); want == "" && err != nil || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%s: %v", arch, err)
		}
	}
	for heads, want := range map[int64]string{8: "", 12: "", 6: "on a GPU for amd-v710 images yet (a Radeon PRO V710)"} { // (its own column of the table)
		s := &shape{arch: "qwen35", mtp: 1, heads: heads, kvHeads: 2, dim: 4096, vocab: 248320, types: []string{"Q4_K", "Q6_K"}}
		if err := s.startsIn(gpuAMD, cards.Start); want == "" && err != nil || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%d query heads: %v", heads, err)
		}
	}
	t.Chdir(t.TempDir())
	if _, err := b.fromCheckout([]string{gpuAMD}, out, "/w/m.gguf", m, "e", nil); err == nil || !strings.Contains(err.Error(), "Run this in a checkout") {
		t.Error(err)
	}
}

// Nemotron 3.5 Lightning as a disk and as a container.
func TestRowOnGPU(t *testing.T) {
	light := func() *shape { return &shape{arch: "nemotron_h_moe", types: []string{"F32", "Q4_0"}} }
	disk := &Row{Form: "gpu", GPU: []string{"nvidia-ga10x", "nvidia-ad10x"}}
	for _, c := range []struct {
		row  *Row
		size int64
		more string
		want string
	}{{disk, 1, "", ""}, {&Row{Form: "container", GPU: []string{GPULinux}}, gpuDiskMax + 1, "", ""}, {disk, gpuDiskMax + 1, "", "at most"}, {disk, 1, "Q5_K", "types Q4_0 Q5_K"}} {
		s := light()
		if c.more != "" {
			s.types = append(s.types, c.more)
		}
		engine, err := c.row.gpuCheck(s, c.size)
		if c.want == "" && (err != nil || !strings.Contains(engine, "nemotronmoe.asm")) || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s, %d bytes, %q: %q, %v", c.row.Form, c.size, c.more, engine, err)
		}
	}
}
