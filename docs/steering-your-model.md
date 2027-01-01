# Steering your model: a guide

Steering changes how a model answers, without training it and without touching its weights.  You give the server a small file.  It has a direction for some of the model's layers, and while the model computes, TIE takes that direction out of what flows through them, or adds it.

An example that we made: a file that takes "French" out of Qwen3.  Ask that model for a French sentence, and it answers in English.  Other harmless uses: a more formal tone, prose in place of lists.

This page is for people who run TIE.  Every setting, format and limit: [STEERING.md](STEERING.md).

In short, three things have to come together:

1. **An image with the steering module.**  Every image that we publish has it.  In one from `tie build` it is there if you built it with `--steering`, or with `--steer FILE`.
2. **The switch:** `TIE_STEERING=1`.
3. **The file:** `TIE_STEER=FILE`, or `TIE_STEER_DIR=FOLDER` for several.

If one of the three is missing, the server doesn't start, and the last line of its log names it.  `TIE_STEERING=0` is the way to run without steering on purpose.

## 1. Look at the file

```bash
tie steer no-french.gguf --model qwen3-1.7b-q8_0.gguf
```

It says what the file does, at which layers and how strongly, and whether it fits your model.  A file belongs to one model: its width, its layers and its kind have to be right, and even then it only makes sense for the model that it was made from.

The first line is the file's SHA-256.  Write it down.  It is the file's name everywhere in TIE, and it is how others can tell which file you use.

Get files only from people you trust.  The file can't run anything on your machine, but it changes what your model says, and TIE can't tell you whether it does what its maker claims.  Ask your own questions with it and without it before you use it.

## 2. Load it

**One file for everybody:**

```bash
docker run -p 8080:8080 -v "$PWD/no-french.gguf:/steer.gguf:ro" -e TIE_STEERING=1 -e TIE_STEER=/steer.gguf IMAGE
```

Every answer is steered, and no request can change that.  `TIE_STEERING=1` is the switch: without it the server doesn't start with a steering file, and says so.

**Several files, and each request chooses:**

```bash
docker run -p 8080:8080 -v "$PWD/steer:/steer:ro" -e TIE_STEERING=1 -e TIE_STEER_DIR=/steer IMAGE
```

The folder has one `NAME.gguf` for each choice, 16 at most.  Three settings go with it:

- `TIE_STEER_DEFAULT=NAME`: what a request gets that doesn't choose.  Without it: the model as it is.
- `TIE_STEER_MAX=A`: how strong a request may make it.  Without it: as strong as the file says.
- Clients see the names, so don't put anything secret into one.

**In an image of your own,** so that nobody has to mount a file:

```bash
tie build model.gguf --name my-model ... --steer no-french.gguf      # or --steer-dir steer/; --steering: the module without a file
```

This works for the containers for CPUs and for the disks without an operating system (`--raw`, and `--gpu` for NVIDIA GPUs).

The server reads the files once, when it starts.  If one is damaged or doesn't fit the model, the server doesn't start, and the last line of its log says why.  It never runs without the steering that you asked for.

## 3. Choose in a request

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Say good morning in French."}],
  "steering": {"name": "no-french", "strength": 0.8}
}'
```

- `"steering": "no-french"` takes the file as strongly as it says.
- `"steering": "none"` is the model as it is.
- A strength of 0 changes nothing.  1 takes the direction out completely.  More goes past that, and too much makes the model talk nonsense.
- `GET /v1/models` lists the names, with each file's hash and strength.

A name that isn't there, or a strength over the limit, is an error with status 400, and the message says what is allowed.  A client can't send a file of its own.

## 4. What a receipt proves

With `"receipt": true` the answer comes with a [receipt](RECEIPTS.md).  For a steered answer it names the file by its SHA-256, the strength and the layers.  Anyone who has the model and the file can compute the answer again:

```bash
tie replay answer.json request.json --engine build/asm-llm --model model.gguf --steer no-french.gguf
```

`MATCH` means: this model with this file, at this strength, gives exactly this answer.  With another file, or with none, it says `NO MATCH: steering`.  Receipts need exact mode: `TIE_EXACT=1` for the container.

On a server that can [prove what it runs](ATTESTATION.md), the hardware signs which files are loaded.  `tie verify` fails on such a server until you say that you expect them:

```bash
tie verify --attest https://my-server:8443 --steer no-french.gguf      # or --steer-sha256 HASH
```

So nobody can steer a model and pass it off as the plain one to somebody who checks.

## 5. What it doesn't do

- **It is not a safety filter.**  It pushes the model in a direction.  It doesn't forbid anything, and a prompt can still get around it.  Don't rely on it to keep something in or out of the answers.
- **It isn't exact about meaning.**  A direction for "French" also touches what is close to French.  Answers to other questions can change too, and can get worse.
- **A receipt doesn't say that the answer is true,** that the file does what its name says, or who made it.
- **It doesn't look at the prompt.**  The owner or the request decides, never the text.
- **It doesn't work everywhere yet.**  [Models](STEERING.md#models) and [limits](STEERING.md#limits) say where.  Where it doesn't work, the server refuses the setting.

A server without a steering file gives the answers that it always gave.

## Make a file of your own

`scripts/steer_french.py` makes the French example from a Qwen3 model: it compares what the model computes for 16 French sentences and for the same ones in English.  `scripts/steer_demo.sh` makes the file, starts a server with it, asks for an answer and checks it.  For other directions, [weightless](https://github.com/msuiche/weightless) has an exporter for the same file format.
