# What a CI run leaves out

A job of the workflows GPU, Bare metal, Models, Worker and Exact contract runs only if something that it reads has changed since it was last green.  At night, and with the dispatch input `full`, every job runs and nothing kept is used.  A release uses none of this.

## Records of what a job read

`.github/actions/test` runs a job's make targets under `reads.py`, which follows every process with `trace.c`: a small program that asks the kernel to stop only the calls that name a file.  If that fails, the job runs without it and leaves no record.  A green job leaves a record: the files of the repository that it opened with their hashes, the folders that it listed, the names that it looked for and didn't find, and what `make -n` says it runs.  `needed.py` leaves a job out only if a record has all of that as it is in this checkout.

A job always runs when there is no record of it, when its record can't be read, when its arguments or the kind of machine differ, and when it is one of those that leave no record: a job that failed, that read git's history, or that started with something already built.

The records are the artifact `needed-v2-<workflow>` of the newest runs of that very workflow in this repository.  A run on main believes only records of main's own runs (a push, the schedule, or started by hand); a run on a branch believes those and the ones of its own branch.  Records from a fork, from another workflow, from another branch, or from a run that was stopped are not looked at.  To see what a checkout would run:

    GITHUB_REPOSITORY=jpr5/llm.asm python3 scripts/ci/needed/needed.py fetch build/needed needed-v2-gpu
    python3 scripts/ci/needed/needed.py plan build/needed/records.json -v

A job shows as run there on another kind of machine than CI's.

## The emulator's memo

A change to one kernel is read by every job that builds the pack, but most of their launches are of other kernels.  `scripts/gpu/xemu/memo.py` keeps what a run on the emulator came to, under a key of all that went into it.

- `replay.py`: the code of the kernels that a prompt launches, the launches in their order, the data they read, and the emulator's own source.  The engine that makes the launches, and the CPU engine that the logits are compared with, still run.
- `audit_exact.py`: the code of the kernels that a group of cases ran, the test and the files it opened, the emulator's source and its settings.  The check of the whole image without running it is always made.

The memo travels in the same artifact.  An entry that no run has used for two weeks goes.

## nasm's outputs

`scripts/ci/cache/nasm` gives an earlier output for the same bytes of every file that nasm would read.  The first job of the GPU workflow assembles the kernels, and the others take them from there.  At night nasm itself assembles all of them as well, and other bytes are an error.

## The sources of the images' HTTPS

The jobs that build it (`tls: true`) keep what `make tls-sources` fetches in a cache of GitHub's.  It isn't in `build/`, so they still leave records, and every file is checked by its sha256 when it's taken from there.  At night, and in a release, all of it is fetched.

## When a job is added

Use `.github/actions/test` with a name of its own under `job`, make the job wait for `records`, and add it to the list that `record` waits for.  A job whose result depends on something outside the repository, such as a download without a checksum, needs `record: false`.

The tests are `test_needed.sh`, `scripts/ci/cache/test_nasm_cache.sh` and `make test-gpu-memo`.
