package main

// tie chip: the engine's cpu line (docs/USAGE.md "The cpu line"), and with --bench the
// timings of every kernel the CPU runs, as the body of a GitHub issue.
// (aarch64/tests/cpu_line_test.py bench).

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/imagebuild"
)

// cpuLineRE is the one grammar of the line (CPU_LINE_RE in aarch64/tests/cpu_line_test.py).
var cpuLineRE = regexp.MustCompile(`^cpu: (?P<arch>arm64|x86-64) · (?P<chip>[A-Za-z0-9 ]+) ` +
	`\((?P<id>0x[0-9a-f]{2}/0x[0-9a-f]{3}|fam [0-9]+ model [0-9]+)\) · ` +
	`(?P<features>[a-z0-9]+(?: [a-z0-9]+)*) · ` +
	`(?P<kw>kernels?) (?P<kernels>[a-z0-9-]+(?: \+ [a-z0-9-]+)?) ` +
	`\((?P<why>table|features|forced|build|fallback: [A-Za-z0-9 ]+)\)$`)

var (
	armQ8Kernels = []string{"r1legacy", "r1none", "r2pf512", "il16sdot", "il8mmla", "il4sdot"}
	armQ4Kernels = []string{"q4r1", "q4il"}
	x86Kernels   = []string{"avx2", "vnni"}
	prefillRE    = regexp.MustCompile(`\[asm-llm\] prefill: ([0-9]+) tok in [0-9.]+ ms \(([0-9.]+) tok/s\)`)
	decodeRE     = regexp.MustCompile(`\[asm-llm\] decode : ([0-9]+) tok in [0-9.]+ ms \(([0-9.]+) tok/s, threads=([0-9]+)(?:, kernel=([a-z0-9-]+))?(?:, q4=([a-z0-9]+))?`)
)

// the model of the site's Qwen3 section
const (
	chipModelURL = "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/" +
		"d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf"
	chipModelSHA  = "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"
	chipModelSize = 1107409472
)

// chipPrompt is about 600 tokens of plain English for the prompt-reading timings.
func chipPrompt() string {
	var l []string
	for i := 1; i < 8; i++ {
		l = append(l, fmt.Sprintf("Part %d. A lighthouse keeper on a small northern island writes down the weather every morning: the "+
			"direction of the wind, the height of the waves, the colour of the sky over the mainland and the "+
			"number of fishing boats that leave the harbour before sunrise. Over many years these notes become "+
			"a record that scientists use to study how storms move along the coast, how the sea warms in late "+
			"summer and why some winters bring more fog than others.", i))
	}
	return strings.Join(l, " ") + " Summarise what the keeper's notes show, in three sentences."
}

type cpuLine struct {
	arch, chip, id, why string
	kernels             []string
}

func parseCPULine(line string) *cpuLine {
	m := cpuLineRE.FindStringSubmatch(strings.TrimRight(line, "\n"))
	if m == nil {
		return nil
	}
	g := func(n string) string { return m[cpuLineRE.SubexpIndex(n)] }
	c := &cpuLine{g("arch"), g("chip"), g("id"), g("why"), strings.Split(g("kernels"), " + ")}
	if (c.arch == "arm64") != strings.HasPrefix(c.id, "0x") || (g("kw") == "kernels") != (len(c.kernels) == 2) {
		return nil
	}
	return c
}

// chipEngine is the engine binary, run here (Linux) or in a container (any computer).
type chipEngine struct {
	path    string
	wrap    []string           // TIE_ENGINE_RUN: e.g. qemu-aarch64 -cpu max (tests)
	runner  *imagebuild.Runner // nil: here
	release *imagebuild.Parts  // the release it came from, if tie fetched it
}

func (e *chipEngine) command(model string, args ...string) (int, []byte, string, error) {
	var a []string
	if e.runner == nil {
		a = append(slices.Clone(e.wrap), e.path)
		if model != "" {
			a = append(a, "-m", model)
		}
	} else {
		_, c := e.runner.Container(e.runner.Arch())
		a = append(append([]string{e.runner.Tool()}, c...), "-v", filepath.Dir(e.path)+":/e:ro")
		if model != "" {
			m, err := filepath.Abs(model)
			if err != nil {
				return 0, nil, "", err
			}
			a = append(a, "-v", filepath.Dir(m)+":/m:ro", e.runner.Image(), "/e/asm-llm", "-m", "/m/"+filepath.Base(m))
		} else {
			a = append(a, e.runner.Image(), "/e/asm-llm")
		}
	}
	return output(append(a, args...))
}

func output(a []string) (int, []byte, string, error) {
	c := exec.Command(a[0], a[1:]...)
	var stdout, stderr bytes.Buffer
	c.Stdout, c.Stderr = &stdout, &stderr
	if err := c.Run(); err != nil && !errors.As(err, new(*exec.ExitError)) {
		return 0, nil, "", err
	}
	return c.ProcessState.ExitCode(), stdout.Bytes(), stderr.String(), nil
}

// there is a command's output where the engine runs.
func (e *chipEngine) there(cmd ...string) string {
	if e.runner != nil {
		cmd = append([]string{e.runner.Tool(), "run", "--rm", "--platform", "linux/" + e.runner.Arch(), e.runner.Image()}, cmd...)
	}
	_, out, _, _ := output(cmd)
	return string(out)
}

func executable(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.Mode().IsRegular() && (st.Mode()&0o111 != 0 || runtime.GOOS == "windows")
}

func chipLog(f string, a ...any) { fmt.Fprintf(os.Stderr, "tie: "+f+"\n", a...) }

// ownBuild is the folder build/ of the checkout that this tie was made in, where the other
// programs of the same make are; "" for a tie from anywhere else. The folder that tie is
// run in says nothing: its files can be anybody's.
func ownBuild() string {
	exe, err := os.Executable()
	if err == nil {
		exe, err = filepath.EvalSymlinks(exe)
	}
	if dir := filepath.Dir(exe); err == nil && strings.HasPrefix(filepath.Base(dir), "build") { // (make BUILD=build-sse2)
		return dir
	}
	return ""
}

// findEngine: --engine, TIE_ENGINE, the release image's /asm-llm, the engine made in the same
// checkout as this tie, asm-llm on PATH, else the engine that this release published.
func findEngine(given, partsFile, work string) (*chipEngine, error) {
	for _, p := range []string{given, os.Getenv("TIE_ENGINE")} {
		if p != "" {
			if !executable(p) {
				return nil, fmt.Errorf("%s: not an executable engine", p)
			}
			if !strings.ContainsRune(p, filepath.Separator) {
				p = "." + string(filepath.Separator) + p
			}
			return &chipEngine{path: p, wrap: strings.Fields(os.Getenv("TIE_ENGINE_RUN"))}, nil
		}
	}
	if runtime.GOOS == "linux" {
		candidates := []string{"/asm-llm"}
		if dir := ownBuild(); dir != "" {
			candidates = append(candidates, filepath.Join(dir, map[string]string{"arm64": "a64/asm-llm", "amd64": "asm-llm"}[runtime.GOARCH]))
		}
		if p, err := exec.LookPath("asm-llm"); err == nil { // an error: none, or one that is in PATH as the folder tie is run in
			candidates = append(candidates, p)
		}
		for _, p := range candidates {
			if executable(p) {
				return &chipEngine{path: p}, nil
			}
		}
	}
	parts, err := imagebuild.ReleaseParts(partsFile)
	if err != nil {
		return nil, fmt.Errorf("no engine here: give --engine PATH.  (%v)", err)
	}
	e, machine := &chipEngine{release: parts}, runtime.GOARCH
	if runtime.GOOS != "linux" {
		if e.runner, err = imagebuild.NewRunner(); err != nil {
			return nil, errors.New("the engine is a Linux binary: on this computer tie chip runs it with Docker or Podman, and neither is running")
		}
		machine = e.runner.Arch()
	}
	e.path, err = parts.PutEngine(work, machine, "qwen3", func(f string, a ...any) { chipLog(strings.TrimPrefix(f, "# "), a...) })
	return e, err
}

func chipModel(path string) (string, error) {
	if path != "" {
		if st, err := os.Stat(path); err != nil || !st.Mode().IsRegular() {
			return "", fmt.Errorf("%s: no such file", path)
		}
		return path, nil
	}
	cache, err := imagebuild.CacheDir()
	if err != nil {
		return "", err
	}
	dest := filepath.Join(cache, filepath.Base(chipModelURL))
	if st, err := os.Stat(dest); err == nil && st.Mode().IsRegular() && st.Size() == chipModelSize {
		if sum, err := fileSHA256(dest); err == nil && sum == chipModelSHA {
			return dest, nil
		}
	}
	chipLog("no -m given: downloading Qwen3-1.7B Q4_K_M (%.1f GB) from\n  %s\n  to %s", chipModelSize/1e9, chipModelURL, dest)
	if err := imagebuild.Download(chipModelURL, chipModelSHA, dest); err != nil {
		return "", fmt.Errorf("download failed (%v); give a model with -m", err)
	}
	return dest, nil
}

type chipRun struct {
	refused         string
	promptTokens    int
	prefill, decode float64
	kernels         []string
	checksum        string
}

func lastLine(s string, rc int) string {
	if s = strings.TrimSpace(s); s == "" {
		return fmt.Sprintf("exit %d", rc)
	}
	return s[strings.LastIndex(s, "\n")+1:]
}

// time1 is one timed run in exact mode.
func (e *chipEngine) time1(model string, threads, tokens int, force []string) (chipRun, error) {
	rc, so, se, err := e.command(model, append([]string{"--raw", "-p", chipPrompt(), "-n", strconv.Itoa(tokens), "--exact", "-t", strconv.Itoa(threads)}, force...)...)
	if err != nil {
		return chipRun{}, err
	}
	if rc != 0 {
		return chipRun{refused: lastLine(se, rc)}, nil
	}
	for _, l := range strings.Split(se, "\n") {
		if strings.HasPrefix(l, "cpu: ") {
			if c := parseCPULine(l); c != nil && strings.HasPrefix(c.why, "fallback") && len(force) > 0 {
				return chipRun{refused: "the CPU cannot run it (" + c.why + ")"}, nil
			}
			break
		}
	}
	p, d := prefillRE.FindStringSubmatch(se), decodeRE.FindStringSubmatch(se)
	if p == nil || d == nil {
		return chipRun{refused: "no statistics line"}, nil
	}
	sum := sha256.Sum256(so)
	r := chipRun{checksum: hex.EncodeToString(sum[:])[:12]}
	r.promptTokens, _ = strconv.Atoi(p[1])
	r.prefill, _ = strconv.ParseFloat(p[2], 64)
	r.decode, _ = strconv.ParseFloat(d[2], 64)
	for _, k := range d[4:6] {
		if k != "" {
			r.kernels = append(r.kernels, k)
		}
	}
	return r, nil
}

func chipCombos(arch string, q4 bool) [][]string {
	var l [][]string
	if arch == "x86-64" {
		for _, k := range x86Kernels {
			l = append(l, []string{"--kernel", k})
		}
		return l
	}
	for _, k := range armQ8Kernels {
		if !q4 {
			l = append(l, []string{"--kernel", k})
			continue
		}
		for _, q := range armQ4Kernels {
			l = append(l, []string{"--kernel", k, "--q4-kernel", q})
		}
	}
	return l
}

type chipSetting struct {
	force   []string
	kernels []string
	why     string // the CPU refuses it
}

// settings are the engine's pick and the forced combinations at a thread count, from
// --cpu-info (no model): what to time, and what the CPU refuses. A forced combination
// that gives the pick's kernels is the pick again, so it is left out.
func (e *chipEngine) settings(arch string, threads int, q4 bool) (run, refused []chipSetting, err error) {
	info := func(force []string) ([]string, string, error) {
		rc, so, se, err := e.command("", append([]string{"--cpu-info", "-t", strconv.Itoa(threads)}, force...)...)
		if err != nil {
			return nil, "", err
		}
		var c *cpuLine
		if rc == 0 {
			c = parseCPULine(strings.TrimSpace(string(so)))
		}
		if c == nil {
			return nil, lastLine(se, rc), nil
		}
		if len(force) > 0 && strings.HasPrefix(c.why, "fallback") {
			return nil, "the CPU cannot run it (" + c.why + ")", nil
		}
		return c.kernels, "", nil
	}
	pick, why, err := info(nil)
	if err == nil && pick == nil {
		err = fmt.Errorf("the engine gave no cpu line at %d threads: %s", threads, why)
	}
	if err != nil {
		return nil, nil, err
	}
	run = []chipSetting{{kernels: pick}}
	for _, force := range chipCombos(arch, q4) {
		k, why, err := info(force)
		if err != nil {
			return nil, nil, err
		}
		if k == nil {
			refused = append(refused, chipSetting{force: force, why: why})
		} else if !slices.Equal(k, pick) {
			run = append(run, chipSetting{force: force, kernels: k})
		}
	}
	return run, refused, nil
}

func median(xs []float64) float64 {
	s := slices.Sorted(slices.Values(xs))
	if n := len(s); n%2 == 1 {
		return s[n/2]
	} else {
		return (s[n/2-1] + s[n/2]) / 2
	}
}

func fmtForce(force []string) string {
	if len(force) == 0 {
		return "(engine's pick)"
	}
	return strings.Join(force, " ")
}

func chipMinutes(s float64) string {
	if s >= 90 {
		return fmt.Sprintf("%.0f min", s/60)
	}
	return fmt.Sprintf("%.0f s", s)
}

func (e *chipEngine) cpuinfo() []string {
	keep := []string{"vendor_id", "cpu family", "model", "model name", "stepping", "flags", "CPU implementer",
		"CPU architecture", "CPU variant", "CPU part", "CPU revision", "Features"}
	space := regexp.MustCompile(`\s+:`)
	var out []string
	for _, l := range strings.Split(e.there("cat", "/proc/cpuinfo"), "\n") {
		if strings.TrimSpace(l) == "" {
			if len(out) > 0 {
				break
			}
			continue
		}
		k, _, _ := strings.Cut(l, ":")
		if slices.Contains(keep, strings.TrimSpace(k)) {
			if at := space.FindStringIndex(l); at != nil {
				l = l[:at[0]] + ":" + l[at[1]:]
			}
			out = append(out, l)
		}
	}
	return out
}

// version says which engine it was: the release's, or of a tie built from source its commit.
func (e *chipEngine) version() (string, error) {
	sum, err := fileSHA256(e.path)
	if err != nil {
		return "", err
	}
	v, c := os.Getenv("VERSION"), commit
	if e.release != nil {
		v, c = e.release.Version, e.release.Revision
	} else if b, ok := debug.ReadBuildInfo(); ok && c == "" {
		dirty := ""
		for _, s := range b.Settings {
			switch {
			case s.Key == "vcs.revision" && len(s.Value) >= 12:
				c = s.Value[:12]
			case s.Key == "vcs.modified" && s.Value == "true":
				dirty = "-dirty"
			}
		}
		if c != "" {
			c += dirty
		}
	}
	var l []string
	if v != "" {
		l = append(l, "version "+v)
	}
	if c != "" {
		l = append(l, "commit "+c)
	}
	return strings.Join(append(l, "engine sha256 "+sum[:16]), ", "), nil
}

type chipBench struct {
	model                string
	threads              []int
	tokens, rounds, cpus int
}

func (a *chipBench) run(e *chipEngine, line string) error {
	model, err := chipModel(a.model)
	if err != nil {
		return err
	}
	info := parseCPULine(line)
	ncpu := a.cpus
	if ncpu == 0 {
		if ncpu, _ = strconv.Atoi(strings.TrimSpace(e.there("nproc"))); ncpu == 0 {
			ncpu = runtime.NumCPU()
		}
	}
	threads := a.threads
	if threads == nil {
		threads = slices.Compact([]int{min(4, ncpu), ncpu})
	}
	rounds := max(1, a.rounds)
	// one run on the pick: whether the model has Q4 tensors (the Q4 kernel then matters),
	// how long a run takes, and the prompt's length
	t0 := time.Now()
	first, err := e.time1(model, threads[0], a.tokens, nil)
	if err != nil {
		return err
	}
	secs := time.Since(t0).Seconds()
	if first.refused != "" {
		return fmt.Errorf("the engine failed on %s at %d threads: %s", model, threads[0], first.refused)
	}
	plan, refused, n := map[int][]chipSetting{}, map[int][]chipSetting{}, 0
	for _, t := range threads {
		if plan[t], refused[t], err = e.settings(info.arch, t, len(first.kernels) > 1); err != nil {
			return err
		}
		n += len(plan[t]) * rounds
	}
	chipLog("%d runs (%d settings x %d rounds), about %s at %.1f s a run (the first one; forced kernels can be slower)",
		n, n/rounds, rounds, chipMinutes(float64(n)*secs), secs)
	type at struct{ threads, setting int }
	runs, sums, done, start := map[at][]chipRun{}, map[string]bool{}, 0, time.Now()
	for _, t := range threads {
		for rnd := range rounds { // rounds interleaved: drift hits every setting alike
			for i, s := range plan[t] {
				left := ""
				if done > 0 {
					left = ", " + chipMinutes(time.Since(start).Seconds()/float64(done)*float64(n-done)) + " left"
				}
				done++
				chipLog("[%d/%d%s] %d threads, round %d: %s", done, n, left, t, rnd+1, fmtForce(s.force))
				r, err := e.time1(model, t, a.tokens, s.force)
				if err != nil {
					return err
				}
				if r.refused != "" {
					return fmt.Errorf("%s at %d threads failed: %s", fmtForce(s.force), t, r.refused)
				}
				runs[at{t, i}] = append(runs[at{t, i}], r)
				sums[r.checksum] = true
			}
		}
	}
	version, err := e.version()
	if err != nil {
		return err
	}
	st, err := os.Stat(model)
	if err != nil {
		return err
	}
	var out []string
	w := func(f string, a ...any) { out = append(out, printable(fmt.Sprintf(f, a...))) }
	lines := func(l ...string) {
		for _, s := range l {
			w("%s", s)
		}
	}
	w("Title: kernel timings: %s (%s), %s", info.chip, info.id, info.arch)
	lines("", "### Chip", "", "```", line, "```", "", "### /proc/cpuinfo (first CPU)", "", "```")
	if c := e.cpuinfo(); len(c) > 0 {
		out = append(out, c...)
	} else {
		w("(not readable)")
	}
	var tl []string
	for _, t := range threads {
		tl = append(tl, strconv.Itoa(t))
	}
	lines("```", "", "### Run", "", "- engine: "+version)
	w("- model: %s (%d bytes)", filepath.Base(model), st.Size())
	w("- prompt: %d tokens, %d generated, exact mode, `--raw`", first.promptTokens, a.tokens)
	w("- threads: %s (CPUs: %d)", strings.Join(tl, ", "), ncpu)
	w("- %d rounds, settings interleaved; tok/s are medians, with the lowest and highest round", rounds)
	lines("", "### Timings", "", "| threads | run | kernels | prefill tok/s | decode tok/s | checksum |", "|---:|---|---|---:|---:|---|")
	type stat struct{ prefill, decode []float64 }
	stats := map[at]stat{}
	for _, t := range threads {
		for i, s := range plan[t] {
			var x stat
			var cs []string
			for _, r := range runs[at{t, i}] {
				x.prefill, x.decode = append(x.prefill, r.prefill), append(x.decode, r.decode)
				cs = append(cs, "`"+r.checksum+"`")
			}
			stats[at{t, i}] = x
			slices.Sort(cs)
			name := "**engine's pick**"
			if s.force != nil {
				name = "`" + fmtForce(s.force) + "`"
			}
			w("| %d | %s | %s | %.2f (%.2f-%.2f) | %.2f (%.2f-%.2f) | %s |", t, name, strings.Join(s.kernels, " + "),
				median(x.prefill), slices.Min(x.prefill), slices.Max(x.prefill), median(x.decode), slices.Min(x.decode), slices.Max(x.decode),
				strings.Join(slices.Compact(cs), " "))
		}
		for _, s := range refused[t] {
			w("| %d | `%s` | refused | | | %s |", t, fmtForce(s.force), strings.ReplaceAll(s.why, "|", "/"))
		}
	}
	equalSums := "yes"
	if len(sums) != 1 {
		equalSums = "no (exact mode must give the same bytes: a bug)"
	}
	lines("", "Forced combinations that give the engine's own kernels are not run again.", "", "All checksums equal: "+equalSums, "", "### Recommendation", "")
	recs := 0
	for _, t := range threads {
		pick := stats[at{t, 0}]
		best, bestP, bestD := -1, 0.0, 0.0
		for i := 1; i < len(plan[t]); i++ {
			x := stats[at{t, i}]
			gp, gd := median(x.prefill)/median(pick.prefill)-1, median(x.decode)/median(pick.decode)-1
			if better(gp, gd, x.prefill, pick.prefill, x.decode, pick.decode) || better(gd, gp, x.decode, pick.decode, x.prefill, pick.prefill) {
				if best < 0 || gp+gd > bestP+bestD {
					best, bestP, bestD = i, gp, gd
				}
			}
		}
		if best >= 0 {
			recs++
			many := "s"
			if t == 1 {
				many = ""
			}
			w("At %d thread%s `%s` (%s) beats the engine's pick (%s): prefill %+.0f%%, decode %+.0f%% (medians of %d rounds).", t, many,
				fmtForce(plan[t][best].force), strings.Join(plan[t][best].kernels, " + "), strings.Join(plan[t][0].kernels, " + "), bestP*100, bestD*100, rounds)
		}
	}
	if recs == 0 {
		w("None: no forced combination beats the engine's pick by 5%% or more (in every round, or by more than " +
			"the rounds' spread) without losing over 2%% elsewhere.")
	}
	fmt.Println(strings.Join(out, "\n"))
	return nil
}

// better: x is faster than the pick's px by 5% and y no slower than py by over 2%, in
// every round (paired by round) or by a margin over the run-to-run spread.
func better(gx, gy float64, x, px, y, py []float64) bool {
	if gx < 0.05 || gy < -0.02 {
		return false
	}
	spread := func(l []float64) float64 { return (slices.Max(l) - slices.Min(l)) / median(l) }
	every := len(x) > 1
	for k := range x {
		every = every && x[k] > px[k] && y[k] >= 0.98*py[k]
	}
	return every || gx > spread(x)+spread(px) && !math.IsInf(gx, 0)
}

func cmdChip(args []string) (bool, error) {
	fs := flag.NewFlagSet("chip", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie chip [--bench [-m MODEL] [-t T ...] [-n TOKENS] [-r ROUNDS]] [--engine ASM-LLM]\n"+
			"What the engine makes of this machine's CPU, in a line (docs/USAGE.md). --bench times the engine's pick and every\n"+
			"kernel that the CPU runs, in exact mode, and prints the body of a GitHub issue.")
		fs.PrintDefaults()
	}
	a := &chipBench{}
	bench := fs.Bool("bench", false, "time the kernels")
	for _, n := range []string{"m", "model"} {
		fs.StringVar(&a.model, n, "", "GGUF or .asmbin (default: Qwen3-1.7B Q4_K_M, downloaded once)")
	}
	for _, n := range []string{"n", "tokens"} {
		fs.IntVar(&a.tokens, n, 64, "tokens generated in a run")
	}
	for _, n := range []string{"r", "rounds"} {
		fs.IntVar(&a.rounds, n, 3, "runs of each setting, interleaved")
	}
	var t string
	for _, n := range []string{"t", "threads"} {
		fs.StringVar(&t, n, "", "thread counts, one or more (default: 4, or fewer if the CPU has fewer, and all)")
	}
	engine := oneOf(fs, "engine", "the asm-llm binary (default: TIE_ENGINE, /asm-llm, the one made beside a tie in build/, asm-llm on PATH, the release's)")
	parts := oneOf(fs, "parts", "take the release's engine from this list (scripts/dist/parts.py)")
	fs.IntVar(&a.cpus, "cpus", 0, "")
	// -t takes every number that follows it
	var plain []string
	for i := 0; i < len(args); i++ {
		plain = append(plain, args[i])
		if n := strings.TrimLeft(args[i], "-"); (n == "t" || n == "threads") && n != args[i] {
			var l []string
			for i+1 < len(args) {
				if _, err := strconv.Atoi(args[i+1]); err != nil {
					break
				}
				i++
				l = append(l, args[i])
			}
			plain = append(plain, strings.Join(l, ","))
		}
	}
	if err := parse(fs, plain); err != nil {
		return false, err
	}
	if t != "" {
		for _, s := range strings.Split(t, ",") {
			n, err := strconv.Atoi(s)
			if err != nil || n < 1 {
				return false, fmt.Errorf("-t %s: want numbers of threads", t)
			}
			a.threads = append(a.threads, n)
		}
	}
	work, err := os.MkdirTemp("", "tie-chip-")
	if err != nil {
		return false, err
	}
	defer os.RemoveAll(work)
	if work, err = filepath.EvalSymlinks(work); err != nil {
		return false, err
	}
	e, err := findEngine(*engine, *parts, work)
	if err != nil {
		return false, err
	}
	info := []string{"--cpu-info"}
	if a.threads != nil {
		info = append(info, "-t", strconv.Itoa(a.threads[0]))
	}
	rc, so, se, err := e.command("", info...)
	if err != nil {
		return false, err
	}
	line := strings.TrimSpace(string(so))
	if rc != 0 || parseCPULine(line) == nil {
		if se = strings.TrimSpace(se); se == "" {
			se = line
		}
		r := []rune(se)
		return false, fmt.Errorf("the engine gave no cpu line (exit %d): %s", rc, string(r[max(0, len(r)-400):]))
	}
	if !*bench {
		fmt.Println(line)
		return true, nil
	}
	err = a.run(e, line)
	return err == nil, err
}
