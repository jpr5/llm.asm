# The modules that a build has or hasn't

`modules.tsv` is their one list: a line for each, tabs between the columns.  What is made with a module and without it goes by it, and
`make ci-tree-modules` holds to it what can't read it (the Dockerfile's `ARG` lines, the table of `tie build`'s options in the docs).

| column | |
|---|---|
| `name` | in `parts.json`, in an image's labels (`build.NAME`) and in its `BUILD.JSON`; a program without the module contains "built without NAME" |
| `variable` | of make, of the Dockerfile, of the scripts and in the assembly: 1 with the module, 0 without it |
| `published` | what it is in the images that TIE publishes, and what make takes by itself |
| `tag` | Go's build tag for a server that is the other way round; with a `+` in front, the one of a server that has the module; `-`: no Go program has the module |
| `folder` | in `build/`, for what is the other way round |
| `parts` | the programs that can have it: `all`, or some of `engine`, `server`, `boot`, `gpu`, `tie` |
| `option` | of `tie build`, which puts it in; `-`: none.  A release has every program in each combination of the modules with an option, so there are few; the others are a choice of whoever compiles the programs (`make VARIABLE=0`, the Dockerfile's `MODULES`) |
| `switch` | the setting that turns it on or off in a server that has it; `-`: none |
| `test` | the make target that shows that a program without the module has nothing of it and the same answers |
| `docs` | where it is described, under `docs/` |
| `what` | what it does: "the module that ..." |

A new module is a line here and one in `files.tsv`, its own files, its default in `shared/modules.inc`, its line in
`docs/build-your-own.md` and its test.  One with an option also has its `ARG` in the Dockerfile and a field in `imagebuild.Modules`.

## What belongs to what

`files.tsv` says it of every source file of the engines, the images, the server and `tie`:

| column | |
|---|---|
| `name` | the feature; a module's is the one in `modules.tsv` |
| `kind` | `module`; `part`: the model file, the card or the cloud decides whether it is there; `core`: nothing works without it; `open`: it could be a module and isn't yet |
| `files` | a name without a folder counts in every folder |
| `entries` | the names of a module that other files may use, beside those that its stand-in has |
| `why` | |

- **A file that is in no line is an error,** and so is one in two: a new feature is a module, in files of its own.
- **The rest calls a module by its entry points alone.**  The best ones are in its stand-in as well (`NAMEnone.inc`, `NAME_off.go`), which is
  there in a build without the module and does nothing or says so: then the caller needs no `%if`.  `python3 tests/modules_files.py --names NAME`
  prints which names are used outside, and where.
- **`make ci-tree-modules` holds both.**
