# The GPU of a DGX Spark

A DGX Spark (GB10) has an ARM64 CPU and a Blackwell GPU that share one memory.
The kernels are the ones the RTX 50 series runs (`sm_120`); the side that
starts them is new: ARM64 on Linux, straight to NVIDIA's kernel driver, without
CUDA.  Steps 1 and 2 ran on one Spark on December 23, 2026 (driver 580.196.07):
every number right.  Step 3 has not run on one yet.

Each step is a program for the owner of a Spark: no root, nothing installed,
no setting changed, a summary without private data, the log in
`~/tie-spark/logs`.

| | Command | What it does |
|---|---|---|
| 1 | `python3 gpu/spark/look.py` | says what the machine has; only reads |
| 2 | `python3 gpu/spark/hello.py` | runs one kernel and checks 256 numbers, 100 times |
| 3 | `python3 gpu/spark/steps.py` | plays the GPU's part of a small Qwen3 and a small Qwen3.5 in exact mode, launch by launch, and checks every byte |
| 4 | `python3 gpu/spark/ask.py FILE` | asks Qwen3-4B four questions, twice, and checks every token against the recorded answers |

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

A tape comes from the x86-64 engine: its Blackwell build says what it would
start for the small model, and the repository's SASS emulator computes the
bytes, with the prompt's scores compared with the CPU engine's.

The engine that reads a model on this client is [gpu/arm64](../arm64/README.md).

`make test-spark-look test-spark-hello test-spark-steps` runs the tests
without a Spark.  They check every request to the driver byte for byte, the
launch descriptor against the x86-64 engine's and every launch against its
tape; whether the real GPU takes them, only a Spark says.
