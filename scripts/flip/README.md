# The same question, another computer, another decision

A language model decides 1,101 invented cases: loans, emergency-room notes and notes from aircraft maintenance.  Same model file, same request, temperature 0.  This folder has the cases, the decisions we recorded on four kinds of chip, and a script that asks your server and counts what's different.

**Don't let a small model decide about loans, patients or aircraft.**  The cases are here because the answer is one word, so a difference is easy to see.

## What we recorded

Qwen's own file [Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-4B-GGUF) (sha256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`), December 28, 2026, on an Intel Xeon 8488C, an AMD EPYC 9R14, an AWS Graviton4 and an NVIDIA L4:

| Cases | | Not the same decision on all four: llama.cpp v1.2.0 | TIE v0.9.0, exact mode |
|---|---|---|---|
| `loan` | 1,000, none left out | 45 | 0 |
| `er` | 64, picked as close calls | 35 | 0 |
| `plane` | 37, picked because two chips disagreed | 37 | 0 |

**Only the first line is a rate.**  The other two sets were searched for, as the next section says.

## How the cases were made

- **They're close calls on purpose.**  [make_cases.py](make_cases.py) draws every number at random from around the usual limits: credit scores from 600 to 720, debt payments of 28 to 50% of the income, wear at 88 to 105% of the limit.  A clear case gets the same decision everywhere.
- **`loan`:** the first 1,000 that the script makes, all of them.  The question was written before the search and not changed.
- **`er`:** with this question the model keeps nearly everybody, so differences are rare: 5 of 700 notes between the three CPUs.  We looked through about 4,900 notes for those where the two answers were almost equally likely, left most coughs out, and kept 64.
- **`plane`:** of 528 notes, the 37 where the AMD and the NVIDIA machine disagreed.  In a first version the measurements were further from the limits and the answer was always SAFE TO FLY.
- Nobody in them is real, and no name, sex, age, origin or religion is in them.

## Why it happens

The model gives each possible next word a score, and at temperature 0 the highest one wins.  Computers round those scores a little differently: other chips use other instructions and add the same numbers in another order.  When two words are almost level, the rounding decides.

**That's not a fault in llama.cpp.**  Its CPU and GPU code is written for speed on each chip, and it doesn't promise the same answer on different hardware.  Its [server's documentation](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/tools/server/README.md) also says that a kept prompt (`cache_prompt`, on by default) can change results.  Most engines work this way, and so does TIE in its fast mode.  TIE's [exact mode](../../docs/EXACT.md) fixes every rounding step instead, and gives up some speed for that.

**Other people's requests can do it too.**  A server computes requests that come at the same time together, and that also changes the order of the sums.  On the NVIDIA L4, llama.cpp decided `er-11045` as TREAT NOW 20 times out of 20 alone, and as SEND HOME 37 times out of 40 while three other clients asked; on the Graviton4 it was 20 of 20 and 38 of 40.  Most close calls don't change: of eleven that we tried this way on the L4, two did.  TIE in exact mode gave one and the same text for each of the eleven, 60 times out of 60.  With this file TIE answers one request at a time and lets the others wait.  So we also tried a file where it computes four together, Qwen3-4B Q8_0 on a Graviton4: eight cases, 20 times alone and 40 times with three other clients.  TIE v0.9.1 gave the same text and the same log-probabilities 60 times out of 60 for each.  llama.cpp changed its decision in three of the eight; one loan was APPROVED 20 times out of 20 alone and DENIED 34 times out of 40 with the others.

**Exact mode's answer isn't a better one.**  It's the same model, and it can be wrong.  It's just wrong in the same way everywhere, so it can be checked again later.

## Try it

You need Docker, Python 3 and about 10 GB of disk.  Get the model:

```bash
mkdir -p models && curl -fL -o models/Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
```

Start llama.cpp's server, and ask one case, then all of them, from a second window:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" ghcr.io/ggml-org/llama.cpp:server-v1.2.0 \
  -m /models/Qwen3-4B-Q4_K_M.gguf --host 0.0.0.0 --port 8080
```

```bash
python3 flip.py --show plane-7124
python3 flip.py --out llama.jsonl
```

Stop it, and do the same with TIE in exact mode:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" -e NO_API_KEY=1 -e TIE_EXACT=1 \
  -e MODEL_PATH=/models/Qwen3-4B-Q4_K_M.gguf ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v0.9.0
```

```bash
python3 flip.py --out tie.jsonl --against llama.jsonl
```

On an NVIDIA GPU, with `--gpus all`: `ghcr.io/ggml-org/llama.cpp:server-cuda-v1.2.0` with `-ngl 99` at the end, and `ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-v0.9.0`.

`python3 flip.py --load er-11045` asks one case alone and then with three other clients.

The script prints, for each set, how many of your decisions differ from each recorded column.  `--set loan --limit 100` is a shorter run.  With `--out` on two machines and `--against`, you compare the two without us.

**What to expect:** 0 differences from the TIE column with TIE in exact mode, on any chip it runs on.  With llama.cpp, few or none from the column of a chip like yours, and some from the others.  Another version, another build or another CPU generation can give other decisions than ours.

## What the script sends

Temperature 0, seed 42, the model's thinking off, and `cache_prompt` off, so that no answer depends on the question before it (`--load` leaves it on).  Everything else is the server's default.  With `cache_prompt` on, as it is by default, a close call can also change on one and the same machine when it's asked twice.
