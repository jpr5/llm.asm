# What was green with the same input isn't run again

For a machine on which the same tests are run over and over, by whomever: `python3 scripts/ci/steps/steps.py install DIR` puts a `make` into DIR.  With DIR first on the PATH, a line of a recipe that was green isn't run again while everything that it took is the same: the built programs (not their sources), the test's own code, its data and models, its options and environment, the emulator, and the kind of processor.  Its words are said again and its files put back.  In a doubt it runs.

- `STEPS=off make ..` runs everything and writes nothing down: for times, and for a search with random input.
- `STEPS=why make ..` says why a line runs again.
- `STEPS=check make ..` runs everything and writes down what would have been left out.
- `steps.py stat` says what was left out, what ran, and which long lines can't be kept and why.
- `steps.py give` and `take` bring the records to another machine with the same processor.

`scripts/ci/needed` decides about whole jobs by the sources that they read; this decides about each line by what it really opened, so a comment more in the engine's source runs nothing again.  GitHub's workflows don't use it, and a release runs everything.  The test is `test_steps.sh`.
