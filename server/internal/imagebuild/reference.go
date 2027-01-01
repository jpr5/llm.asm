package imagebuild

import (
	"bytes"
	"context"
	"crypto/md5"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/onefile"
)

// The reference answer: the model run once in exact mode by the engine that goes into
// the image, the same two questions for every model.
const (
	refRawPrompt  = "Explain why the sky is blue, briefly."
	refChatPrompt = "Say hello."
	refTokens     = 32
)

// Runner runs an engine. The engine is a Linux program: a container gives it a Linux
// kernel on any computer, and keeps what a model file could make of it in there. On
// Linux it can also run as it is.
type Runner struct {
	tool string // docker or podman, with its path; "": this Linux machine
	arch string // what it runs without emulation: arm64 or amd64
}

// ErrNoRunner: nothing here runs the engine.
var ErrNoRunner = errors.New("the reference answer needs the engine to run once, and it is a Linux program: " +
	"start Docker or Podman, or build without that answer (--skip-reference)")

// Tool is docker or podman, with its path; "" where the engine runs as it is.
func (r *Runner) Tool() string { return r.tool }

// Arch is what runs here without emulation: arm64 or amd64.
func (r *Runner) Arch() string { return r.arch }

// Image is the plain Linux image that the engine runs in.
func (r *Runner) Image() string {
	return setting("TIE_RUN_IMAGE", "docker.io/library/debian:bookworm-slim")
}

var archNamesOf = map[string]string{"aarch64": "arm64", "x86_64": "amd64", "arm64": "arm64", "amd64": "amd64"}

// NewRunner finds Docker, else Podman, else takes this machine if it is Linux.
func NewRunner() (*Runner, error) {
	for _, t := range [][]string{{"docker", "version", "--format", "{{.Server.Arch}}"}, {"podman", "info", "--format", "{{.Host.Arch}}"}} {
		path, err := exec.LookPath(t[0])
		if err != nil {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		out, err := exec.CommandContext(ctx, path, t[1:]...).Output()
		cancel()
		if a := archNamesOf[strings.TrimSpace(string(out))]; err == nil && a != "" {
			return &Runner{tool: path, arch: a}, nil
		}
	}
	if a := archNamesOf[runtime.GOARCH]; runtime.GOOS == "linux" && a != "" {
		return &Runner{arch: a}, nil
	}
	return nil, ErrNoRunner
}

// outputMost is far more than an engine writes for a few words. The engine, or the model
// file it reads, can be a stranger's: without a limit it could fill this machine's memory.
const outputMost = 16 << 20

// scoresMost is the same for the file with its scores: some ten times what the widest vocabulary has.
const scoresMost = 256 << 20

// limited keeps what a program writes, and stops the program when that is too much.
type limited struct {
	b    bytes.Buffer // not embedded: its ReadFrom would go round Write
	stop func()
	over bool
}

func (l *limited) Write(p []byte) (int, error) {
	if l.b.Len()+len(p) > outputMost {
		l.over = true
		l.stop()
		return 0, io.ErrShortWrite
	}
	return l.b.Write(p)
}

// Container begins the command line of a container that runs an engine, without a network, without
// rights and with nothing on a disk that it could fill, and gives the name to stop it by.
func (r *Runner) Container(arch string) (name string, args []string) {
	var b [8]byte
	rand.Read(b[:])
	name = "tie-" + hex.EncodeToString(b[:])
	args = []string{"run", "--rm", "--name", name, "--platform", "linux/" + arch, "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
		"--read-only", "--ulimit", fmt.Sprintf("fsize=%d:%d", scoresMost, scoresMost)}
	if strings.HasPrefix(filepath.Base(r.tool), "podman") {
		args = append(args, "--security-opt", "label=disable") // its root is this user
	} else if runtime.GOOS != "windows" {
		args = append(args, "-u", fmt.Sprintf("%d:%d", os.Getuid(), os.Getgid()))
	}
	return name, args
}

// run gives the exit status and what the engine wrote. dir holds the engine as
// asm-llm; out is where "/o/" in an argument leads. In a container that is one file, made here:
// the engine can write into it, up to scoresMost, and into nothing else of this computer.
func (r *Runner) run(arch, dir, model, out string, args []string) (int, []byte, string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
	defer cancel()
	name := ""
	var c *exec.Cmd
	if r.tool == "" {
		if arch != r.arch {
			return 0, nil, "", fmt.Errorf("this machine doesn't run the linux/%s engine, and Docker or Podman aren't here (--skip-reference builds without the answer)", arch)
		}
		a := []string{"-m", model}
		for _, x := range args {
			if s, ok := strings.CutPrefix(x, "/o/"); ok {
				x = filepath.Join(out, s)
			}
			a = append(a, x)
		}
		c = exec.CommandContext(ctx, filepath.Join(dir, "asm-llm"), a...)
		c.Env, c.Dir = []string{}, out // nothing of this user's for a program that reads a stranger's file
	} else {
		var a []string
		name, a = r.Container(arch)
		mounts := [][2]string{{dir, "/e:ro"}, {filepath.Dir(model), "/m:ro"}}
		for _, x := range args {
			if s, ok := strings.CutPrefix(x, "/o/"); ok {
				file := filepath.Join(out, s)
				if err := os.WriteFile(file, nil, 0o600); err != nil {
					return 0, nil, "", err
				}
				if err := os.Chmod(file, 0o666); err != nil { // the container's user can be another one; the folder above is this user's
					return 0, nil, "", err
				}
				mounts = append(mounts, [2]string{file, x})
			}
		}
		for _, m := range mounts {
			if strings.ContainsAny(m[0], ":,") {
				return 0, nil, "", fmt.Errorf("%s: a container can't be given a folder with a colon or a comma in its name", m[0])
			}
			a = append(a, "-v", m[0]+":"+m[1])
		}
		c = exec.CommandContext(ctx, r.tool, append(append(a, r.Image(), "/e/asm-llm", "-m", "/m/"+filepath.Base(model)), args...)...)
	}
	stdout, stderr := limited{stop: cancel}, limited{stop: cancel}
	c.Stdout, c.Stderr = &stdout, &stderr
	c.WaitDelay = 10 * time.Second
	err := c.Run()
	if ctx.Err() != nil {
		if name != "" { // what was stopped is docker's client: the container runs on without it
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			exec.CommandContext(ctx, r.tool, "rm", "-f", name).Run()
		}
		if stdout.over || stderr.over {
			return 0, nil, "", refuse("the engine wrote more than %d MiB, and was stopped", outputMost>>20)
		}
		return 0, nil, "", errors.New("the engine was still at it after an hour")
	}
	if err != nil && !errors.As(err, new(*exec.ExitError)) {
		return 0, nil, "", err
	}
	return c.ProcessState.ExitCode(), stdout.b.Bytes(), decode(stderr.b.Bytes()), nil
}

// lines is the end of what a program wrote, with nothing in it for the terminal to obey.
func (r *Refused) add(text string, most int) *Refused {
	if x := []rune(strings.TrimSpace(text)); len(x) > most {
		text = string(x[len(x)-most:])
	}
	for _, l := range strings.Split(strings.TrimSpace(text), "\n") {
		r.lines = append(r.lines, printable(l))
	}
	return r
}

var (
	genTokens    = regexp.MustCompile(`GEN_TOKENS:([0-9,]*)`)
	promptTokens = regexp.MustCompile(`PROMPT_TOKENS:([0-9,]*)`)
)

// tokenList: nil when there is no such list, or none that is numbers from its beginning to its end.
func tokenList(m []string) (l []any) {
	if m == nil {
		return nil
	}
	for _, s := range strings.Split(m[1], ",") {
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return nil
		}
		l = append(l, n)
	}
	return l
}

// reference makes the two runs: raw text (the generated tokens, the logits' md5) and a
// chat turn, whose text a server in exact mode must give for the same message.
func (r *Runner) reference(arch, dir, engineSHA, model string, withChat bool) (*Object, error) {
	out, err := os.MkdirTemp(dir, "ref-")
	if err != nil {
		return nil, err
	}
	raw := []string{"--raw", "-p", refRawPrompt, "-n", strconv.Itoa(refTokens), "--exact", "--print-tokens"}
	rc, so, se, err := r.run(arch, dir, model, out, append(raw[:len(raw):len(raw)], "--dump-logits", "/o/raw.logits"))
	if err != nil {
		return nil, err
	}
	if rc != 0 {
		return nil, (&Refused{[]string{fmt.Sprintf("the engine refused the model (exit %d):", rc)}}).add(se, 1200)
	}
	// a link that the engine left there would lead to a file of this computer
	logits := filepath.Join(out, "raw.logits")
	f, st, err := onefile.OpenNoLink(logits)
	if err != nil {
		return nil, refuse("the engine wrote no logits")
	}
	defer f.Close()
	if st.Size() == 0 {
		return nil, refuse("the engine wrote no logits")
	}
	if st.Size() > scoresMost {
		return nil, refuse("the engine wrote more than %d MiB of logits", scoresMost>>20)
	}
	h := md5.New()
	if _, err := io.Copy(h, io.LimitReader(f, st.Size())); err != nil {
		return nil, err
	}
	// without tokens nothing says that the model was computed at all, and the next run without any would be equal
	read, wrote := tokenList(promptTokens.FindStringSubmatch(se)), tokenList(genTokens.FindStringSubmatch(se))
	if len(read) == 0 || len(wrote) == 0 || len(wrote) > refTokens {
		return nil, refuse("the engine doesn't say which tokens it read and wrote (%d and %d): there is nothing to compare a run with", len(read), len(wrote))
	}
	sum := sha256.Sum256(so)
	ref := (&Object{}).Set("mode", "exact").Set("platform", "linux/"+arch).Set("engine_sha256", engineSHA).
		Set("raw", (&Object{}).Set("argv", raw).Set("prompt", refRawPrompt).
			Set("prompt_tokens", read).Set("tokens", wrote).
			Set("text", decode(so)).Set("stdout_sha256", hex.EncodeToString(sum[:])).Set("logits_md5", hex.EncodeToString(h.Sum(nil))))
	if !withChat {
		return ref, nil
	}
	chat := []string{"-p", refChatPrompt, "-n", strconv.Itoa(refTokens), "--exact"}
	if rc, so, se, err = r.run(arch, dir, model, out, chat); err != nil {
		return nil, err
	}
	if rc != 0 {
		return nil, (&Refused{[]string{fmt.Sprintf("the engine failed on the chat reference (exit %d):", rc)}}).add(se, 800)
	}
	return ref.Set("chat", (&Object{}).Set("argv", chat).
		Set("messages", []any{(&Object{}).Set("role", "user").Set("content", refChatPrompt)}).
		// the command line ends its answer with a newline, the API does not
		Set("max_tokens", refTokens).Set("text", strings.TrimSuffix(decode(so), "\n"))), nil
}

// InContainer is a Runner that uses this docker or podman, and nothing else.
func InContainer(tool string) *Runner { return &Runner{tool: tool} }

// Again makes the reference's runs with an engine and a model out of an image, for a
// comparison: the reference as JSON.
func (r *Runner) Again(arch, dir, engineSHA, model string, withChat bool) (string, error) {
	o, err := r.reference(arch, dir, engineSHA, model, withChat)
	if err != nil {
		return "", err
	}
	return dumpJSON(o, jsonStyle{}), nil
}

// loadCheck: the engine's own load checks on a platform, one token.
func (r *Runner) loadCheck(arch, dir, model string) error {
	out, err := os.MkdirTemp(dir, "load-")
	if err != nil {
		return err
	}
	rc, _, se, err := r.run(arch, dir, model, out, []string{"--raw", "-p", "Hi", "-n", "1", "--exact"})
	if err == nil && rc != 0 {
		return (&Refused{[]string{fmt.Sprintf("the linux/%s engine refused the model (exit %d):", arch, rc)}}).add(se, 1200)
	}
	return err
}
