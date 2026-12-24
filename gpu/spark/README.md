# The GPU of a DGX Spark

A DGX Spark (GB10) has an ARM64 CPU and a Blackwell GPU that share one memory.
The kernels are the ones the RTX 50 series runs (`sm_120`); the side that
starts them is new: ARM64 on Linux, straight to NVIDIA's kernel driver, without
CUDA.  Steps 1 to 5 ran on one Spark on December 23 and 24, 2026 (driver
580.196.07): every number and every token right (steps 4 and 5 with Qwen3-4B;
Qwen3.5-4B has not run there).  Step 6 has not run on one yet.

Each step is a program for the owner of a Spark: no root, nothing installed,
no setting changed, a summary without private data, the log in
`~/tie-spark/logs`.

| | Command | What it does |
|---|---|---|
| 1 | `python3 gpu/spark/look.py` | says what the machine has; only reads |
| 2 | `python3 gpu/spark/hello.py` | runs one kernel and checks 256 numbers, 100 times |
| 3 | `python3 gpu/spark/steps.py` | plays the GPU's part of a small Qwen3 and a small Qwen3.5 in exact mode, launch by launch, and checks every byte |
| 4 | `python3 gpu/spark/ask.py FILE` | asks Qwen3-4B or Qwen3.5-4B four questions, twice, and checks every token against the recorded answers |
| 5 | `python3 gpu/spark/pace.py FILE` | Qwen3-4B, seven times: how fast with four ways of giving the GPU memory, and what each kernel takes |
| 6 | `python3 gpu/spark/versus.py FILE ...` | TIE's exact mode, llama.cpp and vLLM one after the other, as the owner has them installed |

| File | |
|---|---|
| `nvrm.s` | the client: opens the GPU, gives memory, submits, waits, writes launch descriptors |
| `start.s` | how every program begins: free memory, time limit, the GPU; and how it says what stopped it |
| `hello.s`, `steps.s` | the programs of steps 2 and 3 |
| `job.py` | what their scripts share |
| `tapes/` | step 3's launches: arguments, kernels, input, and the sum of the right bytes after each; written by `tape.py` |
| `sm120.s` | kernels as bytes and the descriptor's fields, written by `gen.py` from the NASM sources (a Spark has no NASM) |
| `sys.s`, `say.s`, `spark.inc` | system calls, printing, macros |
| `tests/` | a model of the driver and the GPU that the programs run against |

All memory is the computer's own, cached by the CPU and coherent with the GPU,
at one address for both.  A program that asks for more than there is can stop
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
stops and names it; `python3 gpu/spark/tape.py qwen3` or `... qwen35` makes the
tape again (x86-64 Linux with NASM, half an hour or more).  The new bytes are
proven on a Spark when step 3 has run there once more:
`python3 gpu/arm64/gen.py --check` says which are not.

The driver gives system memory in pages of 64 KiB at most, and keeps it out of the
GPU's L2 cache, unless it is asked.  `g_mem_how` asks for pages of 2 MiB
(`HOW_HUGE`), and for memory that the GPU's L2 cache holds and the CPU's accesses
still find there (`HOW_L2`; this chip is one of three that can).  It is 0 until
step 5 has said what they bring.

The engine that reads a model on this client is [gpu/arm64](../arm64/README.md).

`make test-spark-look test-spark-hello test-spark-steps test-spark-ask
test-spark-pace test-spark-versus` runs the tests
without a Spark.  They check every request to the driver byte for byte, the
launch descriptor against the x86-64 engine's and every launch against its
tape; whether the real GPU takes them, only a Spark says.
