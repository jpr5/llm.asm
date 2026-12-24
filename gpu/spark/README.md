# The GPU of a DGX Spark

A DGX Spark (GB10) has an ARM64 CPU and a Blackwell GPU that share one memory.
The kernels are the ones the RTX 50 series runs (`sm_120`); the side that
starts them is new: ARM64 on Linux, straight to NVIDIA's kernel driver, without
CUDA.  Nothing here has run on a Spark yet.

Each step is a program for the owner of a Spark: no root, nothing installed,
no setting changed, a summary without private data, the log in
`~/tie-spark/logs`.

| | Command | What it does |
|---|---|---|
| 1 | `python3 gpu/spark/look.py` | says what the machine has; only reads |
| 2 | `python3 gpu/spark/hello.py` | runs one kernel and checks 256 numbers, 100 times |

| File | |
|---|---|
| `nvrm.s` | the client: opens the GPU, gives memory, submits, waits, writes launch descriptors |
| `hello.s` | the program of step 2 |
| `sm120.s` | kernels as bytes and the descriptor's fields, written by `gen.py` from the NASM sources (a Spark has no NASM) |
| `sys.s`, `say.s`, `spark.inc` | system calls, printing, macros |
| `tests/` | a model of the driver and the GPU that the programs run against |

All memory is the computer's own, cached by the CPU and coherent with the GPU,
at one address for both.  A program that asks for more than there is can stop
the whole machine, so each one refuses under 8 GiB free.

`make test-spark-look test-spark-hello` runs the tests without a Spark.  They
check every request to the driver byte for byte and the launch descriptor
against the x86-64 engine's; whether the real GPU takes them, only a Spark says.
