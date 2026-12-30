#!/usr/bin/env python3
"""versus.py -- TIE, llama.cpp and vLLM one after the other on a DGX Spark, with
one of ask.py's files, as its owner has them installed.

llama.cpp and vLLM may round as they like, so TIE's fast mode, which may too, is what
stands beside them.  TIE's exact mode, whose answers are the same bytes on every
machine, stands beside TIE's fast mode: that is what exactness costs.  (Job 6 had only
exact mode to set beside the others; that was no fair comparison.)

    python3 gpu/spark/versus.py FILE.gguf [--how N] [--next | --long | --write]
        [--llama-bench PATH]
        [--vllm-image IMAGE | --vllm 'COMMAND'] [--vllm-model FOLDER] [--vllm-memory 0.25]

One request at a time: a prompt of 512 and one of 4,096 tokens (1,792 with Qwen4, whose
context is 2,048 tokens here), then 128 tokens written after each.  One run to warm up, then the median of five.  Each engine
has the GPU to itself, and this refuses to start one while something else
computes there.

TIE         a file of ask.py's, fast mode, then exact mode, where one of ask.py's
            questions comes first and has to get its recorded answer.  --how: how it
            asks for memory (pace.py; 35, the engine's own way, without it).  --next:
            both once more as they were before December 28, 2026, whose exact answers after
            both prompts have to be the same, and fast mode with Q6_K matrices of 1,024 rows in 16 bits.
            With gpt-oss-20b: fast mode once more as it was, without its own programs for a prompt's experts.
            --long, with a mixture: both modes once more, with all that is under test for its
            prompts (ask.py, parts); exact mode has to write the same.  --write, with one of Qwen's
            mixtures: fast mode with a written token's newer programs, without and with two branches of a
            layer side by side, and exact mode with both, which has to write the same
llama.cpp   the same file, llama-bench: every layer on the GPU, with flash attention and
            without, pieces of 512 and of 2,048 tokens.  The fastest of the four counts for
            each number, and which one that was stands below the table
vLLM        with Qwen3-4B only: a checkpoint of its own, because its GGUF support is experimental and
            slow by its own word: Qwen/Qwen3-4B-AWQ, 4 bits like the file, whose
            size and SHA-256 are checked.  Prefix caching is off, or a prompt that
            is read again costs nothing.  Also 16 requests at once, which is what
            vLLM is made for and TIE can't do here yet.
            IMAGE: a docker image that is here already.  Its container has no
            network, sees this script, the prompts and the model, all read-only,
            and is removed at the end.
            COMMAND: what starts vLLM's Python without docker

Everything it needs is checked first; if something is missing, nothing is
started.  Each engine has a time limit, and vLLM's holds inside the container
too, so that it ends even when this program is gone.  What is left out is said.
It downloads and installs nothing, needs no root, and tells vLLM to send no usage
statistics.  The summary has versions and speeds, no names and no paths.

Exit status: 0 measured, 1 not, 2 this can't run here.
"""
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import ask
import job
import look
from look import note, say

SIZES, WRITE, ROUNDS, CONTEXT = (512, 4096), 128, 6, 4608       # (the first round warms up)
LIMITS = {"TIE": 240, "llama.cpp": 420, "vLLM": 900}             # seconds; llama-bench runs twice
AWQ = {"file": "model.safetensors", "bytes": 2666027672, "sha256": "a7043493ebd993f5fea18794ad7b5b3e064a52023f392a7fcce7ce0984c341f0"}
CACHE = 11 << 30                                # bytes for vLLM's keys and values: 16 requests of CONTEXT tokens and a little
QUIET = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}


def prompts(questions):
    """The long question's ids, over and over: the same prompts for every engine that takes ids"""
    ids = next(q["ids"] for q in questions if q["name"] == "long")
    return {n: (ids * (n // len(ids) + 1))[:n] for n in SIZES}


def alone():
    """Does nothing compute on the GPU?  (An engine that has just ended may take a moment to go)"""
    for _ in range(10):
        n = look.apart("nvml").get("programs", [0])[0]
        if not n:
            return True
        time.sleep(1)
    say("  %d program(s) still compute on the GPU: not started" % n)
    return False


def end(p):
    """Stops what this job started, and what that started: asked first, then not asked"""
    for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
            p.wait(wait)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def outside(cmd, limit):
    """Runs a program of the owner's -> its standard output, or None with the reason said; the rest goes to the log.
    `timeout` is for the case that this program is killed and can't stop it"""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            p = subprocess.Popen(["timeout", "-k", "10", str(limit + 30)] + cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            say("  it can't be started: %s" % e.strerror)
            return None
        try:
            status = p.wait(limit)
        except subprocess.TimeoutExpired:
            status = "no end within %d seconds" % limit
        finally:
            if p.poll() is None:
                end(p)
        out.seek(0), err.seek(0)
        text, more = out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")
    for l in more.splitlines()[-40:]:
        note("  " + l[:300])
    if status:
        say("  it ended badly: %s" % (status if isinstance(status, str) else "status %d" % status))
        return None
    return text


def tie(engine, path, folder, texts, how, long, fast=False):
    """-> {("read" or "write", n): tokens/s}, what it is"""
    p = os.path.join(folder, "prompts")
    with open(p, "w") as f:
        f.write(" ".join(map(str, [len(long["want"])] + long["ids"])) + "\n")       # a recorded answer first: is this the right engine?
        for n in SIZES:
            f.write((" ".join(map(str, [WRITE + 1] + texts[n])) + "\n") * ROUNDS)
    lines = []
    status = job.attempt([engine, path, p, str(CONTEXT), str(LIMITS["TIE"] - 10), "-", "-", str(how | 16 * fast), *ask.rest(path)], LIMITS["TIE"], lines)
    os.remove(p)
    if status:
        return None
    text = "\n".join(lines)
    first = re.search(r"^answer 1: \d+ steps in \d+ us, tokens(.*)\n# lnp(.*)", text, re.M)
    if not first or not fast and [int(x) for x in first.group(1).split()] != long["want"] or not fast and ask.sums(first.group(2), long["n"]) != long["lnp"]:
        say("  OTHER TOKENS or probabilities than the recorded ones")
        return None
    read = [int(x) for x in re.findall(r"^prompt \d+: \d+ tokens in (\d+) us", text, re.M)][1:]
    wrote = [int(x) for x in re.findall(r"^answer \d+: %d steps in (\d+) us" % WRITE, text, re.M)]
    if len(read) != ROUNDS * len(SIZES) or len(wrote) != len(read):
        say("  it answered %d of %d prompts" % (len(wrote), ROUNDS * len(SIZES)))
        return None
    answers = re.findall(r"^answer \d+: .*, tokens(.*)\n# lnp(.*)", text, re.M)[1:]
    if any(len(set(answers[i * ROUNDS:(i + 1) * ROUNDS])) != 1 for i in range(len(SIZES))):
        say("  the same prompt got different answers")
        if not fast:
            return None
    elif not fast:
        say("  the recorded question got the recorded answer, and every round wrote the same tokens with the same probabilities")
    out = {}
    for i, n in enumerate(SIZES):
        part = slice(i * ROUNDS + 1, (i + 1) * ROUNDS)
        out["read", n] = n * 1e6 / statistics.median(read[part])
        out["write", n] = WRITE * 1e6 / statistics.median(wrote[part])
    version = re.search(r"tie-exact/([\d.]+)", text)
    return out, ("tie-exact/%s" % (version.group(1) if version else "?") if not fast else "it may round") + ", memory as --how %d" % how, answers


def llama(bench, path, *place):
    """llama-bench, twice: prompts, then writing after as many tokens as the prompts have.  place: where it puts what"""
    every = [bench, "-m", path, "-ngl", "99", "-fa", "0,1", "-r", str(ROUNDS - 1), "-o", "json", *place]
    out, best, what = {}, {}, ""
    for more in (["-p", ",".join(map(str, SIZES)), "-n", "0", "-ub", "512,2048"],
                 ["-p", "0", "-n", str(WRITE), "-d", ",".join(map(str, SIZES)), "-ub", "512,2048"]):
        note("  llama-bench " + " ".join(every[3:] + more))
        text = outside(every + more, LIMITS["llama.cpp"])
        if text is None:
            return None
        try:
            rows = json.loads(text[text.index("["):])
        except ValueError:
            say("  llama-bench gave no table")
            return None
        for r in rows:
            speed = statistics.median(r["samples_ts"]) if r.get("samples_ts") else r["avg_ts"]
            key = ("read", r["n_prompt"]) if r["n_prompt"] else ("write", r.get("n_depth", 0))
            how = "-fa %d -ub %s" % (int(r.get("flash_attn", 1)), r.get("n_ubatch"))
            note("  %s %d, %s: %.1f tokens/s" % (*key, how, speed))
            if key[1] in SIZES and speed > out.get(key, 0):
                out[key], best[key] = speed, how
            what = "b%s (%s), %s" % (r.get("build_number"), str(r.get("build_commit"))[:12], r.get("backends", "?"))
    return out, what + ", -ngl 99" + "".join(" " + x for x in place) + ", the fastest of -fa 0 and 1 with -ub 512 and 2048", "; ".join("%s %d: %s" % (*k, best[k]) for k in sorted(best))


def docker(*words):
    """A question to docker -> (did it say yes, its answer)"""
    try:
        p = subprocess.run(["docker"] + list(words), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    text = p.stdout.decode("utf-8", "replace").strip()
    if p.returncode:
        note("  docker %s: %s" % (words[0], text[-300:]))
    return p.returncode == 0, text


def container(image, name, model, given, limit):
    """The command that runs versus_vllm.py in the image.  `timeout` is the container's main program: when it ends, all
    in there ends, whatever has become of `docker run`"""
    cmd = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none", "--gpus", "all", "--init",
           "--security-opt", "no-new-privileges", "--shm-size", "4g", "--memory", "48g", "--memory-swap", "48g", "--ulimit", "memlock=-1"]
    for src, dst in ((model, "/versus/model"), (os.path.join(job.HERE, "versus_vllm.py"), "/versus/versus_vllm.py"), (given, "/versus/given.json")):
        cmd += ["--mount", "type=bind,src=%s,dst=%s,readonly" % (os.path.abspath(src), dst)]
    for k, v in QUIET.items():
        cmd += ["--env", "%s=%s" % (k, v)]
    return cmd + ["--entrypoint", "timeout", image, "-k", "10", str(limit), "python3", "/versus/versus_vllm.py", "/versus/model", "/versus/given.json"]


def gone(name):
    """Removes the container if it is still there, and says whether it is gone"""
    docker("rm", "-f", name)
    ok, left = docker("ps", "-a", "-q", "--filter", "name=^/?%s$" % name)
    if not ok or left:
        say("  THE CONTAINER IS STILL THERE: docker rm -f " + name)
        return False
    say("  its container is gone")
    return True


def vllm(a, folder, texts):
    given, name = os.path.join(folder, "versus.json"), "tie-versus-%d" % os.getpid()
    with open(given, "w") as f:
        json.dump({"prompts": {str(n): texts[n] for n in SIZES}, "write": WRITE, "rounds": ROUNDS, "context": CONTEXT, "memory": a.vllm_memory,
                   "cache": CACHE}, f)
    clean = True
    try:
        if a.vllm_image:
            text = outside(container(a.vllm_image, name, a.vllm_model, given, LIMITS["vLLM"] - 60), LIMITS["vLLM"])
        else:
            text = outside(shlex.split(a.vllm) + [os.path.join(job.HERE, "versus_vllm.py"), a.vllm_model, given], LIMITS["vLLM"])
    finally:
        if a.vllm_image:
            clean = gone(name)
        os.remove(given)
    if not clean:
        return None
    if text is None:
        return None
    line = next((l for l in reversed(text.splitlines()) if l.startswith('{"versus"')), None)
    if not line:
        say("  it gave no numbers")
        return None
    r = json.loads(line)["versus"]
    out = {}
    for n in SIZES:
        one, all_ = r["one"][str(n)], r["all"][str(n)]          # until the first token; until the last
        out["read", n] = n / statistics.median(one)
        out["write", n] = WRITE / (statistics.median(all_) - statistics.median(one))
    out["many", 512] = r["many"]
    return out, "vLLM %s, PyTorch %s, %s weights" % (r["vllm"], r["torch"], r["weights"])


def options(ap):
    ap.add_argument("--how", type=int, default=ask.EXACT, choices=[n for n in range(48) if not n & 16], help="how TIE asks for memory (pace.py)")
    ap.add_argument("--next", action="store_true", help="TIE once more as it was, and with small Q6_K matrices in 16 bits")
    ap.add_argument("--long", action="store_true", help="both modes once more, with all that is under test for a mixture's prompts")
    ap.add_argument("--write", action="store_true", help="both modes once more, with what is under test for a written token of Qwen's mixtures")
    ap.add_argument("--llama-bench", help="the owner's llama-bench")
    one = ap.add_mutually_exclusive_group()
    one.add_argument("--vllm-image", help="a docker image with vLLM that is here already, best with its sha256")
    one.add_argument("--vllm", help="without docker: the command that starts vLLM's Python")
    ap.add_argument("--vllm-model", help="the folder of Qwen/Qwen3-4B-AWQ")
    ap.add_argument("--vllm-memory", type=float, default=0.25, help="the share of the memory that vLLM may take")


def ready(a):
    """Is all there that the other two need? (nothing is started)"""
    good = True
    if a.llama_bench and not (os.path.isfile(a.llama_bench) and os.access(a.llama_bench, os.X_OK)):
        say("llama-bench", "is not where the command says")
        good = False
    if not (a.vllm_image or a.vllm):
        return good
    if a.vllm_image:
        ok, said = shutil.which("docker") and docker("image", "inspect", "--format", "{{.Architecture}}", a.vllm_image) or (False, "")
        say("vLLM's image", "it is here, for %s" % said if ok else "docker has no such image, or can't be used without root; nothing is pulled")
        good = good and ok
    path = os.path.join(a.vllm_model or "", AWQ["file"])
    try:
        ok = os.path.getsize(path) == AWQ["bytes"] and ask.checksum(path) == AWQ["sha256"]
        say("vLLM's model", "the right one, {:,} bytes".format(AWQ["bytes"]) if ok else "not the one this job is for")
    except OSError as e:
        ok = say("vLLM's model", "can't be read: %s" % e.strerror)
    return bool(good and ok)


def play(folder, path, a):
    global SIZES
    model, questions = ask.model_of(path)
    free = ask.available()
    need = max(ask.needed(model), 128 * a.vllm_memory + 16 if a.vllm or a.vllm_image else 0)
    say("memory", "%.0f GiB available; this wants %.0f free" % (free, need))
    if free < need:
        return 3
    if not ask.right_file(path, model):
        return 6
    if not ask.read_questions(path, questions):
        return 8
    large = ask.mixture(model)
    SIZES = (512, 1792) if "ple" in model else (512, 4096)
    oss = ask.oss(model)
    if a.next and large and not oss:
        say("--next", "that is for the two Qwen 4B files and gpt-oss-20b")
        return 8
    if a.long and not ask.experts(model):
        say("--long", "that is for a mixture of experts")
        return 8
    if a.write and not ask.converts(model):
        say("--write", "that is for Qwen's mixtures")
        return 8
    if (a.vllm or a.vllm_image) and not model["file"].startswith("Qwen3-4B"):
        say("vLLM", "its checkpoint is Qwen3-4B's, the file is another model's")
        return 8
    if not ready(a):
        return 8
    engine = ask.build(folder)
    if not engine:
        return 1
    texts, table, long = prompts(questions), [], next(q for q in questions if q["name"] == "long")
    parts = [("TIE fast", "fast mode, the same file" if large else "fast mode, 4 bits", lambda: tie(engine, path, folder, texts, a.how, long, True)),
             ("TIE exact", "exact mode, the same file", lambda: tie(engine, path, folder, texts, a.how, long)),
             *([("TIE fast, was", "fast mode as it was", lambda: tie(engine, path, folder, texts, a.how | 512, long, True))] if a.next and oss else []),
             *([("TIE fast, all", "fast mode with all that is under test for its prompts", lambda: tie(engine, path, folder, texts, ask.together(model, True), long, True)),
                *([("TIE exact, all", "exact mode with what it takes of that", lambda: tie(engine, path, folder, texts, ask.together(model, False), long))]
                  if ask.together(model, False) != ask.EXACT else [])] if a.long else []),
             *([("TIE fast, one", "fast mode, a written token's newer programs", lambda: tie(engine, path, folder, texts, ask.FAST | ask.ONE, long, True)),
                ("TIE fast, two", "fast mode, these and two branches side by side", lambda: tie(engine, path, folder, texts, ask.FAST | ask.ONE | ask.LANES, long, True)),
                ("TIE exact, two", "exact mode, the same", lambda: tie(engine, path, folder, texts, ask.EXACT | ask.ONE | ask.LANES, long))] if a.write else []),
             *([("TIE fast, was", "fast mode as it was", lambda: tie(engine, path, folder, texts, a.how | 512, long, True)),
                ("TIE fast, few", "fast mode with a prompt's Q6_K matrices of 1,024 rows in 16 bits", lambda: tie(engine, path, folder, texts, a.how | 1024, long, True)),
                ("TIE exact, was", "exact mode as it was", lambda: tie(engine, path, folder, texts, a.how | 512, long))] if a.next and not large else []),
             ("llama.cpp", "the same file", a.llama_bench and (lambda: llama(a.llama_bench, path) or
                                                                  # (Qwen4's table in the CPU's part: how it ran on other cards)
                                                                  ("ple" in model and alone() and llama(a.llama_bench, path, "-ot", "per_layer_token_embd=CPU")))),
             ("vLLM", "its own checkpoint", (a.vllm or a.vllm_image) and (lambda: vllm(a, folder, texts)))]
    exact, settings = [], ""
    for name, words, part in parts:
        say("")
        if not part:
            say(name + ": left out, no command for it was given")
            continue
        say("%s, %s:" % (name, words))
        got = part() if alone() else None
        if not got and name.startswith("TIE"):
            return 1
        if got and name.startswith("TIE exact"):
            exact.append(got[2])
            if exact[0] != got[2]:
                say("  OTHER TOKENS or probabilities than the engine as it is")
                return 1
            if (a.next or a.long or a.write) and len(exact) > 1:
                say("  after both prompts it wrote the same tokens with the same probabilities as the engine as it is")
        if got:
            say("  " + got[1])
            table.append((name + (" " + got[1].split()[0] if name == "llama.cpp" else ""), got[0]))
            if name == "llama.cpp":
                settings = got[2]
    say("")
    say("tokens/s, one request, the median of %d" % (ROUNDS - 1))
    more = "{:,}".format(SIZES[1])
    say("%-17s%12s%12s%16s%16s" % ("", "read 512", "read " + more, "write at 512", "write at " + more))
    for name, got in table:
        say("%-17s" % name + "".join("%*s" % (w, "%.*f" % (k[0] == "write", got[k]) if k in got else "-") for w, k in (
            (12, ("read", 512)), (12, ("read", SIZES[1])), (16, ("write", 512)), (16, ("write", SIZES[1])))))
    if settings:
        say("llama.cpp's fastest: " + settings)
    many = next((got["many", 512] for _, got in table if ("many", 512) in got), None)
    if many:
        say("vLLM, 16 requests at once, 512 tokens read each: %.0f tokens/s written in all; TIE and llama-bench: not measured" % many)
    a_, b_ = (dict(table)[n] for n in ("TIE fast", "TIE exact"))
    say("Compare TIE fast with the other engines: all of these may round.  TIE exact writes the same bytes on every machine;")
    say("that costs, against TIE fast: " + ", ".join("%.0f%% of the speed %s" % (100 * (1 - b_[k] / a_[k]), w) for k, w in (
        (("read", 512), "reading 512"), (("read", SIZES[1]), more), (("write", 512), "writing at 512"), (("write", SIZES[1]), "at " + more))) + ".")
    say("(Job 6 set exact mode beside engines that may round.  That was no fair comparison.)")
    return 0 if len(table) == sum(bool(p[2]) for p in parts) else 7


JOB = ("TIE on a DGX Spark: beside llama.cpp and vLLM", "versus",
       "Measures TIE's fast and exact mode, llama.cpp and vLLM with one of ask.py's models on a DGX Spark, one after the other.", play,
       {0: "MEASURED", 1: "NOT MEASURED: TIE's part did not end well", 3: "NOT RUN: too little free memory", 6: "NOT RUN: another file",
        8: "NOT RUN: something is missing, and nothing was started", 7: "MEASURED, but not all of them"},
       ask.FILES, options)

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
