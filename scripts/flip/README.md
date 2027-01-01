# The same question, another computer, another decision

A language model decides made-up borderline cases: contracts, loans, emergency-room notes and aircraft maintenance notes.  Same model, same request, temperature 0, on four kinds of chip: Intel Xeon 8488C, AMD EPYC 9R14, AWS Graviton4 (ARM) and NVIDIA L4.

**Not the same decision on all four:**

| Borderline cases | vLLM v0.36.0 | llama.cpp v1.2.0 | TIE, exact mode |
|---|---|---|---|
| 1,000 contracts | 133 | 294 | **0** |
| 1,000 loans | 21 | 45 | **0** |

The four cases in the film on [trustedinference.ai](https://trustedinference.ai), as Intel, AMD, ARM and NVIDIA decided them:

| Case | vLLM | llama.cpp | TIE, all four |
|---|---|---|---|
| `plane-7468` | fly, fly, ground, fly | fly, fly, ground, ground | ground it |
| `er-11852` | treat, treat, home, treat | treat, home, home, treat | send home |
| `legal-30462` | legal, sign, legal, sign | legal, sign, legal, sign | sign |
| `loan-40808` | deny, approve, approve, deny | deny, deny, deny, approve | deny |

Every case, with every decision we recorded in December 2026, is in [cases.jsonl](cases.jsonl).

## Why it happens

At temperature 0 the most likely word wins.  Chips round and add the same numbers a little differently, and when two words are almost level, that decides.  TIE's [exact mode](../../docs/EXACT.md) fixes every rounding step, so the answer is the same bytes on each.

## Try it

You need Docker, Python 3 and the model:

```bash
mkdir -p models && curl -fL -o models/Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
```

Start one of the three servers below, then ask it from a second window:

```bash
python3 flip.py --show legal-30462      # one case, the whole answer, and what we recorded
python3 flip.py --out mine.jsonl        # all of them, compared with each recorded column
```

Do the same on another machine, and `--against mine.jsonl` compares the two.  `--set legal --limit 100` is a shorter run.

**TIE:**

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" -e TIE_NO_API_KEY=1 -e TIE_EXACT=1 \
  -e TIE_MODEL_PATH=/models/Qwen3-4B-Q4_K_M.gguf ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v0.9.4
```

On an NVIDIA GPU: `--gpus all`, and `ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-v0.9.4`.

**llama.cpp:**

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" ghcr.io/ggml-org/llama.cpp:server-v1.2.0 \
  -m /models/Qwen3-4B-Q4_K_M.gguf --host 0.0.0.0 --port 8080
```

On an NVIDIA GPU: `--gpus all`, `ghcr.io/ggml-org/llama.cpp:server-cuda-v1.2.0`, and `-ngl 99` at the end.

**vLLM** gets the same weights from the same file, unpacked by [plain.py](plain.py) (16 GB):

```bash
mkdir -p plain/Qwen3-4B-plain
for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do
  curl -fL -o plain/Qwen3-4B-plain/$f https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/$f
done
docker run --rm --entrypoint python3 -v "$PWD:/w" vllm/vllm-openai-cpu:v0.36.0 \
  -I /w/plain.py /w/models/Qwen3-4B-Q4_K_M.gguf /w/plain/Qwen3-4B-plain
docker run --rm --security-opt seccomp=unconfined --cap-add SYS_NICE --shm-size=4g -e VLLM_CPU_KVCACHE_SPACE=8 \
  -p 127.0.0.1:8080:8000 -v "$PWD/plain:/m:ro" vllm/vllm-openai-cpu:v0.36.0 \
  /m/Qwen3-4B-plain --max-model-len 4096 --no-enable-prefix-caching
```

On an NVIDIA GPU, the last command is:

```bash
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8080:8000 -v "$PWD/plain:/m:ro" vllm/vllm-openai:v0.36.0 \
  /m/Qwen3-4B-plain --max-model-len 4096 --no-enable-prefix-caching
```

## Settings

Temperature 0, seed 42, thinking off, `cache_prompt` off, one request at a time.  vLLM runs at the precision that it picks by itself, bfloat16.  A decision is read from the first 4 tokens.  [make_cases.py](make_cases.py) is where the cases come from.
