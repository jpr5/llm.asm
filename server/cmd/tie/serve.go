package main

// tie serve MODEL.gguf [--split 1/4 --at ADDRESS]: the server on this machine, or one machine's part of a model that several
// run together (docs/MODELS.md, "One model on several machines"; serve_split.go, in a tie that was built with that module).  It gives the server the settings that it has anyway
// (server/README.md) and says in plain lines what the server logs: who may join and what is compared is internal/splitnet's
// business alone.

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"

	"llm-asm/server/internal/imagebuild"
	"llm-asm/server/internal/lines"
	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/settings"
)

// mostMachines: as many run a model together at most (splitnet.MaxMachines).
const mostMachines = 8

type serveOptions struct {
	model, split, at, key, listen, engine, server, ple, mtp string
	verbose                                                 bool

	me, n    int
	layerEnv []string // the server's settings for the guessing layer (serve_mtp.go)
	secret   []byte
}

func cmdServe(args []string) (bool, error) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie serve MODEL.gguf [--listen ADDRESS]\n"+
			"       tie serve MODEL.gguf --split 1/2 --at ADDRESS     and --split 2/2 on the second machine, with the same ADDRESS\n"+
			"Serves a model on this machine, or on 2 to 8 machines together, each with its part of the weights (docs/MODELS.md).\n"+
			"On several run: "+imagebuild.SplitModels+".\n"+
			"Machine 1 shows a code that the others ask for. The settings of the server's environment hold here too (server/README.md).")
		fs.PrintDefaults()
	}
	var o serveOptions
	oneVar(fs, &o.split, "split", "which machine this is, and of how many: 1/4, 2/4, 3/4 and 4/4 for four. Machine 1 answers the requests")
	oneVar(fs, &o.at, "at", "with --split: machine 1's address, the same on every machine, with a port if it isn't 7070")
	oneVar(fs, &o.key, "key", "with --split: a file with the secret, the same on every machine; then no code is shown or asked for (head -c 32 /dev/urandom > FILE)")
	oneVar(fs, &o.listen, "listen", "where the server answers requests (default 127.0.0.1:8080: this machine alone)")
	oneVar(fs, &o.engine, "engine", "the asm-llm to run (default: the one beside this tie, or made with it)")
	oneVar(fs, &o.server, "server", "the server to run (default: the one beside this tie, or made with it)")
	oneVar(fs, &o.ple, "ple", "the table of n-gram rows of a Qwen4 or DeepSeek V4.1 model, where it is a file of its own")
	oneVar(fs, &o.mtp, "mtp", "the model's guessing layer from a file of its own (mtp-*.gguf), which makes a model of Gemma 4, Nemotron 3.5 or Qwen3.5, 3.6 or 3.8 write faster: the file; get, to download the one that goes with the model; off. Not given: the one beside the model, if there is one")
	fs.BoolVar(&o.verbose, "verbose", false, "show the server's whole log")
	l := files(fs, args)
	if len(l) != 1 {
		return false, errors.New("serve needs one file: MODEL.gguf")
	}
	o.model = l[0]
	return o.run()
}

func (o *serveOptions) check() error {
	if o.split == "" {
		if o.at != "" || o.key != "" {
			return errors.New("--at and --key are for a model on several machines: which one is this? --split 1/2, 2/2")
		}
		return nil
	}
	if !splitBuilt {
		return errors.New("--split: this tie was " + noSplitting + ", the module that runs one model on several machines: the release has a download with it for Linux (tie-splitting), or make SPLITTING=1")
	}
	if o.at == "" {
		return errors.New("--split needs --at: machine 1's address, the same on every machine")
	}
	return o.place()
}

func (o *serveOptions) run() (bool, error) {
	if err := o.check(); err != nil {
		return false, err
	}
	if runtime.GOOS != "linux" {
		return false, errors.New("the engine is a Linux program: tie serve runs on Linux")
	}
	if err := o.programs(); err != nil {
		return false, err
	}
	there := exists(o.model)
	if !there && o.me == 0 {
		return false, fmt.Errorf("%s: no such file", o.model)
	}
	if there {
		if err := o.fits(); err != nil {
			return false, err
		}
	}
	if o.n > 0 && o.secret == nil {
		if err := o.code(); err != nil {
			return false, err
		}
	}
	if !there {
		return false, o.missing()
	}
	if err := o.layer(); err != nil {
		return false, err
	}
	return o.serve()
}

// programs finds the engine and the server: given, beside this tie, or where make put them with it. Never by the folder that tie is run
// in: its files can be anybody's.
func (o *serveOptions) programs() error {
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		if exe, err = filepath.EvalSymlinks(exe); err == nil {
			dirs = append(dirs, filepath.Dir(exe))
		}
	}
	find := func(what, given, env string, names ...string) (string, error) {
		if p := cmp.Or(given, settings.Get(env)); p != "" {
			if !executable(p) {
				return "", fmt.Errorf("--%s: %s is no program", what, p)
			}
			return filepath.Abs(p)
		}
		for _, d := range dirs {
			for _, n := range names {
				if p := filepath.Join(d, n); executable(p) {
					return p, nil
				}
			}
		}
		return "", fmt.Errorf("no %s beside this tie (%s): give --%s PATH", what, names[len(names)-1], what)
	}
	var err error
	names := []string{"asm-llm"}
	if runtime.GOARCH == "arm64" {
		names = []string{"a64/dual/asm-llm", "a64/asm-llm", "asm-llm"}
	} else if imagebuild.EngineBuild(o.model) == "qwen35" { // x86-64 has two programs
		names = []string{"asm-llm-qwen35"}
	}
	if o.engine, err = find("engine", o.engine, "TIE_ENGINE_PATH", names...); err != nil {
		return err
	}
	if o.server, err = find("server", o.server, "TIE_SERVER", "server/server", "server"); err != nil {
		return err
	}
	if o.n == 0 {
		return nil
	}
	for _, p := range []string{o.engine, o.server} {
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if bytes.Contains(b, []byte(noSplitting)) {
			return fmt.Errorf("%s was %s, the module that runs one model on several machines: take the programs that came with this tie (or make SPLITTING=1)", p, noSplitting)
		}
	}
	return nil
}

// fits says so when the file alone, or this machine's part of it, is more than there is. What the engine needs beside it, it knows best and
// says itself. And when the model is one that can't be split, before the machines meet.
func (o *serveOptions) fits() error {
	splits := imagebuild.Splits(o.model)
	if o.n > 0 && !splits {
		return fmt.Errorf("%s: %s. On several machines run %s", o.model, oneMachine, imagebuild.SplitModels)
	}
	var all int64
	for _, f := range modelparts.There(modelparts.Files(o.model, "")) {
		st, err := os.Stat(f)
		if err != nil {
			return err
		}
		all += st.Size()
	}
	free := memoryFree()
	if n := int64(max(o.n, 1)); free > 0 && all/n > free {
		more := fmt.Sprintf("more than %d machines like this one", mostMachines)
		if k := (all + free - 1) / free; k <= mostMachines {
			more = fmt.Sprintf("at least %d machines like this one (--split 1/%d .. %d/%d)", max(k, 2), max(k, 2), max(k, 2), max(k, 2))
		}
		if !splits {
			more = "a machine with more, and " + oneMachine
		}
		return fmt.Errorf("%s has %s, and this machine has %s of memory free: it takes %s", o.model, giga(all/n)+map[bool]string{true: " for each machine"}[n > 1], giga(free), more)
	}
	return nil
}

const oneMachine = "a model of this kind runs on one machine only"

func giga(n int64) string { return fmt.Sprintf("%.1f GB", float64(n)/1e9) }

// memoryFree is what the kernel says is there for a new program, at most what the container may have; 0: nothing says.
func memoryFree() int64 {
	var free int64
	b, _ := os.ReadFile("/proc/meminfo")
	for l := range strings.Lines(string(b)) {
		if f := strings.Fields(l); len(f) > 1 && f[0] == "MemAvailable:" {
			k, _ := strconv.ParseInt(f[1], 10, 64)
			free = k << 10
		}
	}
	if b, err := os.ReadFile("/sys/fs/cgroup/memory.max"); err == nil {
		if k, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64); err == nil && k < free {
			free = k
		}
	}
	return free
}

// serve runs the server until it ends or somebody ends this.
func (o *serveOptions) serve() (bool, error) {
	c := exec.Command(o.server)
	mine := []string{"TIE_MODEL_PATH", "TIE_ENGINE_PATH", "TIE_LISTEN", "TIE_LOG_FORMAT", "TIE_SPLIT", "TIE_SPLIT_AT", "TIE_SPLIT_SECRET_FILE"}
	if len(o.layerEnv) > 0 || o.mtp == "off" {
		mine = append(mine, "TIE_MTP_PATH", "TIE_MTP_URL", "TIE_MTP_SHA256", "TIE_MTP_SIZE")
	}
	c.Env = slices.DeleteFunc(os.Environ(), func(e string) bool { k, _, _ := strings.Cut(e, "="); return slices.Contains(mine, k) })
	listen := cmp.Or(o.listen, "127.0.0.1:8080")
	c.Env = append(c.Env, "TIE_MODEL_PATH="+o.model, "TIE_ENGINE_PATH="+o.engine, "TIE_LISTEN="+listen, "TIE_LOG_FORMAT=json")
	if o.ple != "" {
		c.Env = append(c.Env, "TIE_PLE_PATH="+o.ple)
	}
	c.Env = append(c.Env, o.layerEnv...)
	if alone(listen) && settings.Get("TIE_API_KEY")+settings.Get("TIE_API_KEY_FILE")+settings.Get("TIE_TLS_CLIENT_CA") == "" {
		c.Env = append(c.Env, "TIE_NO_API_KEY=1") // only this machine reaches it
	}
	if o.n > 0 {
		r, w, err := os.Pipe()
		if err != nil {
			return false, err
		}
		defer r.Close()
		c.ExtraFiles = []*os.File{r}
		c.Env = append(c.Env, fmt.Sprintf("TIE_SPLIT=%d/%d", o.me+1, o.n), "TIE_SPLIT_AT="+o.at, "TIE_SPLIT_SECRET_FILE=/dev/fd/3")
		_, err = w.Write(o.secret) // (a pipe holds more)
		w.Close()
		clear(o.secret)
		if err != nil {
			return false, err
		}
	}
	log, err := c.StderrPipe()
	if err != nil {
		return false, err
	}
	c.Stdout = os.Stdout
	runtime.LockOSThread() // (the server ends with the thread that started it)
	defer runtime.UnlockOSThread()
	c.SysProcAttr = childOf()
	if o.n > 0 {
		say("machine %d of %d, %s", o.me+1, o.n, o.model)
	}
	if err := c.Start(); err != nil {
		return false, err
	}
	told := make(chan os.Signal, 2)
	signal.Notify(told, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(told)
	stopped := false
	done := make(chan struct{})
	go func() {
		for {
			select {
			case <-told:
				stopped = true
				c.Process.Signal(syscall.SIGTERM)
			case <-done:
				return
			}
		}
	}()
	o.follow(log, listen)
	err = c.Wait()
	close(done)
	if stopped {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("the server has ended: %w", err)
	}
	return true, nil
}

// alone: nobody but this machine reaches that address.
func alone(listen string) bool {
	host, _, err := net.SplitHostPort(listen)
	ip := net.ParseIP(host)
	return err == nil && (host == "localhost" || ip != nil && ip.IsLoopback())
}

// follow says what the server logs, as far as it is for people.
func (o *serveOptions) follow(log io.Reader, listen string) {
	lines.Each(log, func(line string) {
		var m map[string]any
		if o.verbose || json.Unmarshal([]byte(line), &m) != nil {
			say("%s", printable(line)) // (what stops a start comes before the log)
		} else if s := o.plain(m, listen); s != "" {
			say("%s", printable(s))
		}
	})
}

// asked is the context that the server asks the engine for: TIE_CTX_LEN; 0: the longest that there is room for.
func asked() int {
	n, _ := strconv.Atoi(cmp.Or(settings.Get("TIE_CTX_LEN"), "8192"))
	return n
}

func (o *serveOptions) plain(m map[string]any, listen string) string {
	f := func(k string) string {
		if m[k] == nil {
			return ""
		}
		return fmt.Sprint(m[k])
	}
	and := func(s, before string) string {
		if s == "" {
			return ""
		}
		return before + s
	}
	msg, why := f("msg"), cmp.Or(f("why"), f("err"), f("error"), f("reason"))
	switch msg {
	case "split: waiting for the other machines", "split: a machine is there":
		s := "waiting for machine " + f("missing")
		if q := f("machine"); q != "" {
			s = "machine " + q + " is there, from " + f("address") + cmp.Or(and(f("missing"), "; "+"waiting for machine "), ": all are there, loading the model")
		}
		return s
	case "split: a machine has left again":
		return "machine " + f("machine") + " has left again" + and(why, ": ") + "; waiting for machine " + f("missing")
	case "split: waiting for machine 1":
		return "waiting for machine 1 at " + f("at") + and(why, ": ")
	case "split: machine 1 is there; waiting until all are":
		return "machine 1 is there; waiting until all are"
	case "split: the group has ended":
		return why + "; starting over"
	case "engine ready":
		if o.me > 0 {
			return "ready: machine 1 answers the requests"
		}
		s := "ready: http://" + strings.Replace(listen, "0.0.0.0", "127.0.0.1", 1) + "/v1/chat/completions"
		if n, err := strconv.Atoi(f("ctx")); err == nil && n < asked() {
			s += fmt.Sprintf(" (a context of %d tokens)", n) // (the memory has room for no more, or the model)
		}
		return s
	case "engine exited", "restarting engine": // the lines around it say what happened, and that it starts over
		return ""
	case "engine stderr":
		if l := f("line"); strings.HasPrefix(l, "error: ") {
			return l
		}
		return ""
	}
	if l := f("level"); l == "ERROR" || l == "WARN" {
		return strings.TrimPrefix(msg, "split: ") + and(why, ": ")
	}
	return ""
}
