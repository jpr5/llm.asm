# The GPU of a DGX Spark

A DGX Spark (GB10) has an ARM64 CPU and a Blackwell GPU that share one memory.
The kernels are the ones the RTX 50 series runs (`sm_120`); the side that
starts them is new: ARM64 on Linux, straight to NVIDIA's kernel driver, without
CUDA.  The first six steps ran on one Spark on December 23 and 24, 2026 (driver
580.196.07): every number and every token right.  Step 4 ran with Qwen3-4B and
with Qwen3.5-4B, steps 5 and 6 with Qwen3-4B only.

Each step is a program for the owner of a Spark: no root, nothing installed,
no setting changed, a summary without private data, the log in
`~/tie-spark/logs`.

| | Command | What it does |
|---|---|---|
| 1 | `python3 gpu/spark/look.py` | says what the machine has; only reads |
| 2 | `python3 gpu/spark/hello.py` | runs one kernel and checks 256 numbers, 100 times |
| 3 | `python3 gpu/spark/steps.py` | plays the GPU's part of a small Qwen3 and a small Qwen3.5 in exact mode, launch by launch, and checks every byte |
| 4 | `python3 gpu/spark/ask.py FILE` | asks Qwen3-4B or Qwen3.5-4B four questions, twice, and checks every token against the recorded answers.  With `--fast`: how far fast mode's scores are from exact mode's |
| 4b | `python3 gpu/spark/kept.py FILE` | one of `ask.py`'s files, in exact mode: the long question cold, and again behind another one that begins like it, from what the engine kept.  Every token and probability has to be the same |
| 5 | `python3 gpu/spark/pace.py FILE` | Qwen3-4B or Qwen3.5-4B, seven times: how fast with four ways of giving the GPU memory, and what each kernel takes.  With `--kernels`, six times: exact mode as it was before December 28, 2026, against the engine as it is; with `--fast`: exact mode against fast mode; with `--tiles`: fast mode as it was against the kernels and tiles that the x86-64 engine takes on Blackwell; with `--next`: fast mode as it was against its newer kernels, with gpt-oss-20b its own programs for a prompt's experts among them; with `--long`, for a mixture: fast mode as it is, with each part alone that is under test for its prompts, and with all of them; with `--own`: both, and with none of their memory [the GPU's own](#memory); with `--ahead`, for Nemotron 3.5 Lightning alone: both, and with its experts' rows fetched ahead |
| 6 | `python3 gpu/spark/versus.py FILE ...` | TIE's fast mode and exact mode, llama.cpp and vLLM (with Qwen3-4B) one after the other, as the owner has them installed |
| 7 | `python3 gpu/spark/gemm.py` | a prompt's matrix products one by one, without a model file: the older programs beside those on 8-bit tensor cores, most of which the engine takes now.  A Spark ran it on December 28, 2026, every result right |
| 8 | `python3 gpu/spark/guess.py FILE` | Qwen3.6-35B-A3B, Ornith 1.5 9B or Qwen4-35B-A3B with the model's own guessing layer, six times: exact and fast mode, each without guesses, with one and with up to three a pass.  Every answer has to be the same bytes; tokens/s with and without |

When step 6 ran on December 24, it had only TIE's exact mode to set beside llama.cpp
and vLLM.  Those two may round as they like and exact mode may not, so that was no fair
comparison.  A fair one sets TIE's fast mode beside them, and exact mode beside TIE's
own fast mode, which says what exactness costs.  Step 6 does it so since later that day, and ran
that way with Qwen3-4B and Qwen3.5-4B on December 28, 2026
([speeds](../../docs/BENCHMARKS.md#nvidia-blackwell-gpus-december-28-2026)).

| File | |
|---|---|
| `nvrm.s` | the client: opens the GPU, gives memory, submits, waits, writes launch descriptors |
| `start.s` | how every program begins: free memory, time limit, the GPU; and how it says what stopped it |
| `hello.s`, `steps.s`, `gemm.s` | the programs of steps 2, 3 and 7 |
| `job.py` | what their scripts share |
| `tapes/` | step 3's launches: arguments, kernels, input, and the sum of the right bytes after each; written by `tape.py` |
| `sm120.s` | kernels as bytes and the descriptor's fields, written by `gen_sm120.py` from the NASM sources (a Spark has no NASM) |
| `sys.s`, `say.s`, `spark.inc` | system calls, printing, macros |
| `tests/` | a model of the driver and the GPU that the programs run against |

A program that asks for more than there is can stop
the whole machine, so each one refuses under 8 GiB free.

A launch is over when the number that it writes at its end is there.  The queue's
read pointer is no use for that: on the Spark it was still 0 after 101
submissions had ended.  A run that fails is never repeated by the program.

A script that is ended from outside, by `timeout` or Ctrl-C, stops what it
started first, writes its summary and its log, and ends with status 1.  What
would run on by itself (nvidia-smi, llama-bench, vLLM's container) has a time
limit of its own as well, for the case that the script is killed.

A tape comes from the x86-64 engine: its Blackwell build says what it would
start for the small model, and the repository's SASS emulator computes the
bytes, with the prompt's scores compared with the CPU engine's.

A tape holds the kernels' bytes.  When a kernel changes, `make test-spark-steps`
stops and names it; `python3 gpu/spark/tape.py qwen3` (or `qwen35`, or
`qwen3-new`: with the kernels under test) makes the
tape again (x86-64 Linux with NASM, half an hour or more).  The new bytes are
proven on a Spark when step 3 has run there once more:
`python3 gpu/arm64/gen.py --check` says which are not.

## Memory

All memory is the computer's own, cached by the CPU and coherent with the GPU,
at one address for both.  The driver gives it in pages of 64 KiB at most, and
keeps it out of the GPU's L2 cache, unless it is asked.  `g_mem_how` asks for
pages of 2 MiB (`HOW_HUGE`) and for memory in that cache (`HOW_L2`).  The engine
asks for both: step 5 showed that reading a prompt is several times as fast then.
Step 3 plays its tapes both ways, and on a Spark both gave the right bytes.

Memory in that cache comes in two kinds.  In one the CPU's accesses look into the
cache, so it is for both.  In the other they don't: it is the GPU's own (`HOW_OWN`),
and the GPU reads it faster.  The engine has the weights, the attention cache and
everything else there that the CPU leaves alone once the GPU works.

What could go wrong with a cache is that one side reads old bytes.

- **It has to be a chip where the CPU looks into the GPU's L2 cache.**  The driver
  knows (`COHERENCE_INFO` 1; a Spark says so, a card in a PCIe slot doesn't).  On
  another chip it would take the request without a word and not do it.  So the
  client asks the driver first, and without a clear yes it leaves the cache out.
- **What the CPU wrote is there for the GPU:** a barrier stands before the doorbell,
  and every graph drops the caches above L2 before its first launch.
- **What the GPU wrote is there for the CPU:** a graph's last launch ends with a
  barrier for system memory, and only then writes the number that the CPU waits for.
- That number, the queue and the driver's error word are never in the L2 cache.
- **The GPU's own memory is handed over once, and never back.**  The CPU writes the
  weights and tables there.  At the next doorbell the client takes the CPU's rights to
  that memory away (`own_given` in `nvrm.s`), and only then the GPU starts.  An access
  by the CPU after that ends the program instead of giving it old bytes.  What the CPU
  reads or writes between two graphs is memory for both: ids, the token, the scores,
  descriptors, and recurrent states, which start from zero for each prompt.
- **No old lines from before:** NVIDIA's driver drops such memory from the L2 cache
  when a program gives it back, before the system can use the pages again.
- **Step 3 is the test:** after every launch the CPU compares what the GPU wrote,
  and writes the input again for the next round.

A buffer of more than 2 GiB is several of the driver's, at addresses without a gap, so
the kernels see one.  On December 28 a Spark stopped with Xid 31 in the first buffer of
more than 4 GiB, 64 KiB before the first 4 GiB end.  That is where NVIDIA's driver
begins a new part of a mapping (`nvrm.s`, "Large buffers").  `python3 gpu/spark/big.py`
tests it without a model: two buffers of 5 and 13 GiB, asked for as the engine asks for
a model's weights, and the GPU reads all of both.  No Spark has run it yet.

When there are no pages of 2 MiB for a whole piece, the client asks for smaller pieces, down to 64 MiB.  So a computer whose free memory is in small
parts gives a buffer the large pages that it has, and only the rest gets small ones.  The log says so.  After 64 refusals the
client asks for small pages alone.  No Spark has run this yet: it was tested on a model of the driver (`big_test.py`).

The engine that reads a model on this client is [gpu/arm64](../arm64/README.md).

`make test-spark-look test-spark-hello test-spark-steps test-spark-ask
test-spark-pace test-spark-versus test-spark-gemm test-spark-big` runs the tests
without a Spark.  They check every request to the driver byte for byte, the
launch descriptor against the x86-64 engine's and every launch against its
tape.  A doorbell that rings while the CPU still has memory of the GPU's own is a
failure.  Whether the real GPU takes them, only a Spark says.
