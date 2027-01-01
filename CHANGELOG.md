# Changelog

What changed for people running TIE, newest first.  Downloads and image ids for each version: [releases](https://github.com/jpr5/llm.asm/releases).

## v0.9.4 (December 31, 2026)

**Before you upgrade**
- **Guess-ahead is on by default:** on CPUs, and with Qwen3-4B and 8B on some NVIDIA cards ([which](docs/USAGE.md#guess-ahead)).  Answers stay the same byte for byte on CPUs and in exact mode; fast mode on NVIDIA can choose other words.  Tokens that were guessed right arrive together, so the times of a stream show how much of an answer repeats its prompt, never the words ([docs](docs/SECURITY.md)).  To switch it off:
  - containers: `ENGINE_ARGS="--guess off"`
  - images without an operating system, for CPUs: `engine=--guess off` in `LLM.CFG`
- Nemotron 3.5 Lightning no longer starts on a Blackwell card in confidential mode.  The other models start as before.
- **Guess-ahead is on by default:** on CPUs, and with Qwen3-4B, Qwen3-8B and Gemma 4 on some NVIDIA cards ([which](docs/USAGE.md#guess-ahead)).  Answers stay the same byte for byte on CPUs and in exact mode; fast mode on NVIDIA can choose other words.  Tokens that were guessed right arrive together, so the times of a stream show how much of an answer repeats its prompt, never the words ([docs](docs/SECURITY.md)).  To switch it off:
  - containers: `TIE_ENGINE_ARGS="--guess off"`
  - images without an operating system, for CPUs: `engine_args=--guess off` in `LLM.CFG`
- Nemotron 3.5 Lightning no longer starts on a Blackwell card in confidential mode.  The other models start as before.
- **`google-vtpm`: update the server and `tie` together.**  This `tie` refuses the evidence of a server up to v0.9.3, saved evidence too, and an older `tie` refuses this server's.  Evidence without a GPU is as it was.
- `TIE_MAX_BODY_BYTES` and `TIE_MAX_MESSAGES` have no fixed default any more: the largest request goes by the context, and messages aren't counted.  With a context of up to 65,536 tokens the largest body is 1 MiB, as before.  Values you have set stay in force.
- `tie stop` leaves a machine on AWS alone that `tie start` of v0.9.3 or before made on another computer, and prints the command that deletes it.
- All settings begin with `TIE_` now, for the server and its containers, the Helm chart's `env`, `tie`, `tie build` and the images' user data: `TIE_MODEL_PATH`, `TIE_SLOTS`, `TIE_NO_API_KEY`.  The token is `TIE_API_KEY` everywhere, and `LLM.CFG` has the same names in small letters, without `TIE_`: `api_key`, `ctx_len`, `model_path` ([docs](server/README.md#configuration)).
- A model file with a weight that is an infinity or a NaN doesn't start any more, on any engine ([docs](docs/EXACT.md)); before, it could give ordinary answers.  The line names the tensor.  The file is damaged: download it again.

**Security**
- **AMD Radeon PRO V710: every row of a prompt is looked at before the last layer,** as on NVIDIA's cards: a row that isn't finite ends the request with `output_not_finite`, not with a wrong answer ([docs](docs/GPU-OPS.md)).
- **A model file that is cut short, or that has a tensor twice, is refused by every engine**, also when it's a tensor that the engine doesn't read; `tie check` and `tie build` say so before a server starts.
- **Containers and images read a request in the same way, however it is written.** The images took numbers such as `01`, didn't look at fields
  that they have no use for, and read a number with many zeros behind the point as 0.  Now they refuse what isn't JSON, as the server does.
- **`tie start` reads an image's `LLM.CFG` as the image does:** a comment, or a line that a later one replaces, no longer counts.
- **`TIE_TRUSTED_PROXIES` takes an IPv4 address in its IPv6 notation too** (`::ffff:10.0.0.1`).  Before, such an entry matched nobody.
- **`tie stop` deletes a thing for its marks alone no longer.** Somebody who may tag but not delete in your Azure subscription or AWS account
  could have put a server's marks onto something else, and your `tie stop` would have deleted it: a machine, a resource group, a disk or a
  security group.  Now it goes by the name or the id that the cloud gave when `start` made it, and names what it leaves alone ([docs](docs/START.md)).
- Images without an operating system: a device's registers, a TPM's buffers and the firmware's runtime code are used only where they can be: not in memory that is the image's, and not past the last address, where a sum comes back to a low one. What a virtio network card says of itself is read once.
- **Azure confidential VMs: a TPM that answers with an error gives no evidence,** in the server and in the images without an operating system, where evidence of an ordinary machine could be made before. Only "there is no such index" means that the machine has no report of the hardware's.
- **A release publishes only cloud images that it made itself.** Run again after a failure, the scripts for AWS, Azure and Google Cloud go by the ids that the cloud gave, not by an image's name and description ([docs](docs/DISTRIBUTION.md#running-a-failed-release-job-again)).
- One request with a function whose schema has errors inside each other could keep an engine busy for more than eight seconds, and everybody who waited for it.  Now the slowest schema takes about 10 ms.
- The import image's program that uploads to AWS (coldsnap) was built with a TLS library that has published holes, the worst rated moderate.  It has the repaired one now, and each of its crates is looked up every night.
- `tools/tokhost.py` keeps 4,096 logs and 4 GiB at most.  Before, whoever reached its port could fill the disk.
- Images without an operating system use no network card (Amazon ENA, Google gVNIC, virtio) whose registers or queues it names outside of its own memory.  On Google's confidential VMs the check of a gVNIC doorbell had no size to compare with.
- **A device can't write into memory that has other work by then.**  Before a restart every device is cut off from memory, not only the GPU, and a disk that gave no answer in time is cut off at once.
- x86-64 images without an operating system refuse a device whose registers are said to be past 128 TiB.  Such an address could make them write outside of their page tables.
- **An image without an operating system doesn't start with an `LLM.CFG` that it can't read whole.**  A file that couldn't be read was taken for none, and everything past 4,095 bytes was left out, both without a word: with the line `api_key=` gone, a server away from a cloud was open to everyone.  A check file (`MODEL.CRC`) or build manifest that can't be opened isn't taken for a missing one either.
- Images without an operating system: the `id` of an answer and the seed of a request that names none are drawn from the CPU's random numbers.  They came from a simple generator whose state an `id` gives away, so a client could tell the ids and seeds of others' answers.
- x86-64 images without an operating system don't use a timer (HPET) that the firmware's table puts where memory is.
- A request whose body isn't UTF-8 is refused with a 400 that says so, by the server and by the images without an operating system.  The server put U+FFFD in place of such bytes without a word, and the images gave them to the model.
- **An image without an operating system gives one client no more than its share of the buffers for large requests.**  With a context of more than 65,536 tokens there are eight for requests over about 1 MB.  A client with a token could hold all of them with requests that never came to their end, and everybody else's large requests got a 503.
- **`tie stop` and `tie verify` know a server's machine by its id, or by what a cloud never changes once it's made,** also when the server was started on another computer or by hand: AWS's number of the launch, a security group's description, the network that something on Google Cloud is in. Another machine under the server's name gets neither its token nor a question ([docs](docs/START.md#what-start-does)).
- **`tie build --ami` takes up only the AMI that it made itself,** not one that another user of the account has registered under its name.
- **An image holds the model that was measured.** If the model file is another one by the time it goes onto a disk or into a container, `tie build` stops.
- A model file whose check file is gone is compared with its SHA-256 again before it gets a new one.
- **On a Mac's GPU, a pass that macOS couldn't start could be answered with what the request before had left**.  The engine ends now, and is started again ([docs](docs/SECURITY.md)).
- **On AMD's V710, a model file made for it could make the engine write outside its memory on the card**: a file with Qwen3-4B's or 8B's width and layers, but many more attention heads.  Such a file is refused now, attention's working memory is checked for every shape, and the memory that belongs to the host can't be given out ([docs](docs/SECURITY.md)).
- On AMD's V710, each part of the card's firmware files has to lie inside its file and inside the room for it, before anything goes to the card.  The image's build checks these files' checksums, so only a changed image could have others.
- **NVIDIA and AMD engines: what one text sets in the op runtime lies in one record, which every new text clears**, in an empty cache and behind a kept prompt.  A test fills it with a pattern in between.
- An engine that ends because its processor computes wrongly is started again with `TIE_PROVE=1`: it reads the known prompt before it says that it is ready, and the server gives up with the engine's line if the answer is still wrong. Before this the engines could do so, and nobody asked them to.
- **What the last prompt left for the next one is now for the same client alone.**  In the containers for NVIDIA and AMD GPUs everybody with the token shared it, and could find out by guessing how somebody else's last prompt began, system prompt included.  Now the
  address counts, or the client certificate, and so do `user` and `safety_identifier` in the request.  In the images without an operating system too.  Answers are the same; a prompt is read whole where another address
  had it read before.  `TIE_PROMPT_CACHE=token` is how it was, for instructions that are no secret; one conversation on several machines needs a `prompt_cache_key` of 32 characters or more
  ([docs](server/README.md#the-next-message-of-a-chat)).
- **Whoever sits in a range that `TIE_TRUSTED_PROXIES` names can't pass for another client to get at its kept prompts**, past the load balancer or through it, and two machines of one IPv6 network are two clients there.
- **Nobody in a range that `TIE_TRUSTED_PROXIES` names can take another client's turns in the queue any more, or crowd the others out with clients that he makes up.**  The addresses that connect take turns first, then the clients of each;
  the same holds for the places where requests are read, for the memory for answers and for the answers that need no engine ([docs](server/README.md#clients-take-turns)).  Where the load balancer's addresses are named one by one, or there is none, nothing changes.
- The log says which client a request behind a load balancer is from (`client=`), with each address on the way that only a range vouches for.
- A `$ref` whose name has `~0`, `~1`, `%` or a JSON escape in it could lead to another definition than the one it names, and an answer or a strict function call then followed that one.  Now it's read as the standards say, a malformed one is refused, and so are two definitions with one name.
- The GPU container and `tie verify` say when the machine's NVIDIA driver has published security holes, and which version repairs them.  NVIDIA's bulletin of December 7, 2026 is about one that any program can use that reaches the card, as those in a GPU container do: 580.196.11, 595.112.13 and 620.73.04 have the repair.
- The Helm chart's test ran curl 8.11.1, for which 68 holes have been published since.  Now it's 8.24.0, which has none.
- Everything of others that TIE ships, builds with or pins, firmware, images, tools and actions, is one list now, and each part of it is looked up for published holes every night.
- The import image (`tie-import`) looks at who signed the image's name, too, from v0.9.4 on.  Another image of the same release, put in the place of the one you asked for, passed the check and became your AMI.
- `scripts/export_weights.py`, `scripts/gguf_to_asmbin.py`, `scripts/export_gguf_qwen3.py` and `scripts/merge_safetensors.py` end with one line and no file on a model that somebody made to break them.  A GGUF file with more than 524,288 merges kept the converter busy for ever, small ones could take all memory, and a norm, a gate, a RoPE base or a Kev head that isn't finite was written into the `.asmbin`.
- A request that has one of TIE's fields twice in the same object is refused (400, `invalid_json`), by the server and by the images without
  an operating system.  Until now the last value counted in most places, `null` was read in two ways, and a list of messages could keep parts
  of the first one.  Fields that TIE has no use for, and a client's own objects such as a tool's schema, are left alone.
- `tie` refuses evidence, receipts, NVIDIA's and Intel's files and registries' answers in which a name is there twice, or a field's name
  is in other letters.
- **The images for NVIDIA cards without an operating system check what the card's firmware answers before they use it.**  An answer decides where
  the driver's page tables are written and what of the machine's memory the card may reach: sizes, addresses, the queue's index and a reply's length
  are held against what was set aside.  A card, or a hypervisor in its place, that answers wrongly ends the start now, and so does one whose registers
  have no size.
- **The images for NVIDIA cards without an operating system have NVIDIA's firmware 610.57.04** instead of 610.43.02.  NVIDIA's bulletin of September
  30, 2026 names holes in the firmware of all 610 releases before it.
- **The driver for a container without NVIDIA's** (built from source only) gives the card no memory that it can't reach, and takes no address of the
  process's own for the card's registers.
- **The image for an NVIDIA card in confidential mode without an operating system** (you build it yourself; in no release) refuses an answer of the card that
  says it is longer than what came, and its list of copies can't grow over its end any more, which many small copies at odd addresses could cause.
- A GGUF file with 1,048,576 tokens or more is refused on ARM64 with a line, as on x86-64, and so is one whose tokens have more than
  4 GB of text together: ARM64 placed them by the low 32 bits of their count.
- **A GGUF file made to do harm could take over the x86-64 CPU engine while it was loading**, and make both CPU engines write outside of their buffers.  Such files are refused now, by the tensor's name, and what the loader jumps to lies out of the buffers' reach.
- **On `google-vtpm` a GPU's report could be another machine's.**  Up to v0.9.3 nothing that the VM's TPM signed named the report beside it.  So somebody with a genuine GPU of his own could put its report into the evidence, and `tie verify` said verified.  The TPM signs which report it was now ([how](docs/ATTESTATION.md#which-gpu)).
- **A Nemotron-H file with experts whose list of widths is shorter than its layers for drafts is refused.** The x86-64 engine died
  while it loaded one.
- **A number for the form of the prompt that TIE has no form for is refused,** from a file's own line or `--chat-form`. The CPU
  engines died of two of them.
- **No-OS images: a firmware that says it gave more bytes of a file than it was asked for gives nothing** (x86-64, ARM64, and the images for NVIDIA GPUs with NVIDIA's firmware file).  The count of what was left went below zero there.  `make test-firmware-x86` and `-a64` have it, and NVIDIA's firmware file cut off at every byte and changed at every number.
- GPU engines: a result whose numbers are all the same is no answer, as on the CPUs, whether the GPU or the host chooses the token, and after a result that is no number the engine reads a prompt that is known to be sound. If the GPU gives no numbers for that one either, the container's engine ends and a new one has to prove itself, and a machine without an operating system restarts.
- **`tie verify` takes a TPM's quote only when the TPM made it itself.** Whoever decides what a VM boots could have had other values signed
  as what had booted, on Azure and with Google Cloud's virtual TPM.  Check your servers again with this version
  ([docs](docs/ATTESTATION.md#verifying)).
- **On Intel TDX `--machine-id` no longer passes for a container.** The machine's name in the evidence is the word of whoever runs the host, and
  another host could give yours.  Use `--machine-secret`; the no-OS image takes `--machine-id` as before
  ([docs](docs/ATTESTATION.md#whose-machine-it-is)).
- **`tie start` and `tie verify NAME` take a server's key from the check itself.** Two checks of one server in the same second shared a folder, and
  one could send the token to a server that had failed the other.
- **On AWS `tie start` keeps the id of the machine that it made.** With `--no-proof` it found the machine again by its marks, which another user of
  the account can give a machine of his own, and could send it the token and your question.  A server that an earlier version started has no
  id: `tie verify NAME --instance i-…` ([docs](docs/START.md#with-an-nvidia-gpu-without-a-proof)).
- **`tie start` takes only an image that nobody can swap.** The machine has its access token before it proves what it runs, so an image that had only
  the right name could read it.  On AWS a copy in your account counts when AWS says that it was made of ours.  An image of your own needs its
  digest, or on AWS its id, `ami-…`; on Google Cloud and Azure one without an operating system doesn't go with `--token-of`
  ([docs](docs/START.md#an-image-of-your-own)).
- **`tie verify` and `tie replay` send no token over plain HTTP to another machine,** unless you add `--plain-http`.  `replay` and `verify --url` did it
  without a word.
- **`tie verify` refuses an option that would do nothing.** `--rerun` and `--platform` beside `--attest` or `--receipt` were dropped without a word, and
  the answer was still `verified`.  A register that doesn't exist (`--pcr`, `--rtmr`) is refused too: on AWS a wrong number could be compared with
  another register and pass.
- `tie verify --fetch-certs` asks only Google's certificate service for Google's certificates.  Evidence could name another address.
- A damaged boot file (`--efi`) and a file of NVIDIA's reference values made to be large no longer end `tie`, or take gigabytes of memory.
- `tie build` and `tie verify --rerun` take no reference run in which the engine names no tokens: two such runs were equal without a model having run.
- The server tells its engine exact mode in words (`--exact`).  With `TIE_EXACT=1` and an engine that you built for fast mode alone, the engine ran
  fast and receipts said exact; now such an engine doesn't start.
- `logit_bias` takes a token's id in one spelling (`"3"`, not `"03"`): one token in two spellings was added to in any order, so an exact answer could differ.
- Answers with tools: white space that the model writes for long no longer costs more with each token.
- `TIE_ENGINE_ARGS` can't name the model or a Qwen4 model's table any more (`-m`, `--ple`): the engine read that file, while the check file, receipts and proofs named
  `TIE_MODEL_PATH`'s.  Use `TIE_MODEL_PATH` and `TIE_PLE_PATH`.
- `tie verify` says for every platform what of the VM's operating system isn't pinned.  On Azure and with SEV-SNP it said nothing about it, and on AWS a pinned PCR 4
  counted as the whole system, although GRUB's kernel is in PCR 9.
- On AMD SEV-SNP the firmware's levels at the VM's start count as well.  A host could start a VM on old firmware, bring it up to date and show the new levels.
- Images without an operating system: one client that doesn't read a large answer (`/v1/attestation`) no longer holds everybody else up, for up to 10 seconds each time.
- The same images take nothing from the firmware or the host at its word that they did before: a memory map with ranges that can't be, a card's address
  that no memory can have, a clock before 1970 or after 9891.  A confidential VM doesn't start with such a memory map.
- The same images' receipts name the mode and the cache's format that the engine runs with, not the ones that its options seem to name.  The name of a mode in another option's
  place (`engine=--fast -p --exact`) stops the start of a GGUF model.
- AMD's levels in `tie verify` are those of December 30, 2026: AMD-SB-3054, 3058, 3064 and 7073 are new, and AMD-SB-3034 isn't judged any more, since AMD took its levels out.
- **A model file's name can't change the GPU container that is made from it.**  `scripts/gpu/container.sh` put the file's name into the Dockerfile as it was, so a file with a crafted name could set other settings of the container, or what runs in it.  It now refuses a name with anything but letters, digits and `: / . _ % + -`, and asks for `TIE_MODEL_NAME`.  The ready-made containers have fixed names, and `tie build` makes its GPU container without a Dockerfile.
- **What `tie build` downloads is what runs in the signed image.**  The release's list of engines and servers took a program from any layer of an image, also from one that a later layer covers.  It now reads the layers as Docker does, and before an image is signed the release compares the programs in the list with those that run in the image.
- **A model file that a script writes over an old one keeps the old one's readers.**  The export and conversion scripts gave the new file the ordinary mode, so a model that only its owner could read became readable by others on that computer.  They now keep its owner, group, mode and (on Linux) access list; where they can't, the file is its owner's alone.  The same holds for what `tie check --write` and the check files' writer put over an old file.
- **A signed disk image is the one of its name.**  From this release on the signature also covers each image's `.sha256`, which has its name in it, and `verify.sh --raw` holds the version in the name against the release that signed it.  Before, a genuine image of another model or an older release could be passed off under a new name.
- **The AWS script that makes an image writes to the volume that it made and to no other disk.**  With a helper machine of your own (`HELPER_ID`) that had another disk, that one could be overwritten.
- GPU engines: two numbers in a model file (Gemma 4, gpt-oss, Muse Glimmer) that nothing had looked at no longer make a launch read or write outside its buffers.
- **`tie verify` could take several GiB of memory on your computer** when the server that it checks sent evidence made for that.  Evidence can have 16 MiB and 65,536 values now; more is refused before it's read.
- **On a Mac's GPU, a model file without one of its norms could be taken, and gave nonsense** (gpt-oss, Qwen3.5 and Qwen4 files).  The start of the file was read in the missing tensor's place; nothing outside the file was.  Such a file is refused now, with the tensor's name ([docs](docs/SECURITY.md)).
- **A GPU whose work did not end in time gets no more of it.**  When the engine had waited 30 s for a pass, or when the second half of a
  pass could not be made while the first was on the card already, that request ended with an error, and a no-OS GPU image and
  the container took the next request while the old work could still write into the card's memory.  Now every request under way ends with
  an error and the engine gives the card nothing more.  The container starts a new engine, with memory of its own; a no-OS image restarts
  through its [watchdog](docs/BAREMETAL.md#watchdog), and with `watchdog=0` it stays up and refuses every request.
- **`tie verify` always says when a proof doesn't cover the GPU.**  With `--engine-sha256` it left that warning out for a GPU container (v0.9.3), so "verified" could be read as if the GPU were covered.  Nothing passed that shouldn't have ([docs](docs/ATTESTATION.md#intel-tdx)).
- **With HTTPS on, somebody without the token could make the server in a container take several GiB of memory**.  An HTTP/2 connection can have many requests open, and a client that takes none of the answers left all of them with the server; the container could be stopped for it.
  - This is for containers that serve HTTPS themselves (`TIE_TLS_CERT`, `TIE_TLS_KEY`).
  - Now 16 connections at a time speak HTTP/2, with up to 64 requests each.  The next ones agree on HTTP/1.1 in the handshake, by themselves.
  - 512 connections can be in the middle of a handshake or of a request's head.  With one more, the one that began first is closed.
  - A request's head can have 16 KiB, as in the no-OS images; it was 64.  More is a 431, which a proxy in front of the server can run into if it adds very large cookies.
- The messages' contents have a limit of JSON values of their own, beside the one for functions.  A request with everything at its limit takes the server less memory than before, and so does a long text; reading a request with functions takes about half ([limits](docs/TOOLS.md#limits)).
- **On a Mac's GPU in fast mode, an earlier request could make a later one fail, and two shapes of model files made the engine read or write outside its buffers**.  It took a damaged file, or one whose sizes are unusual: matrices or experts with rows that aren't a multiple of 64 values long, or a gpt-oss file with many experts and few heads.
  Matrices with such rows are refused in fast mode, and `--exact` takes them; the others run ([docs](docs/SECURITY.md)).
- **One request to a Kev container's `/v1/systemone` could make the server allocate more than a GiB**.  It took the token, where there is one, and lists inside each other; a container with little memory to spare could be stopped for it.  The text that such a request becomes has its limit while it's written now, and not when it's done.
- The prompt of a request with functions is refused where it gets longer than an engine takes, and not when all of it is written.  A message about something wrong in a request quotes at most 256 bytes of it.
- **The NVIDIA container of a model has the code for that model, and no other model's.**  It still runs on every card that it ran on.  The build works it out, and there is nothing to set.  Answers are the same.  A container that you build from your own model with a released `tie` has the code for every model, as before ([docs](docs/GPU-OPS.md#an-image-for-one-model)).
- **A no-OS image for an NVIDIA GPU has the code for its own model and card, and no other model's.**  The build works that out from the model file, and there is nothing to set.  Kernels, graph programs, tokenizers and a second engine that the model can't use aren't in the image any more, so nobody can get at them.  Answers are the same ([docs](docs/GPU-OPS.md#an-image-for-one-model)).
- **The no-OS CPU images leave out what their model doesn't use:** the code of other model families, tensor types and tokenizers.  The answers are the same.  There is nothing to set, and it's still one image for AWS, Azure and Google Cloud ([docs](docs/BAREMETAL.md#an-image-for-one-model-without-the-other-models-code)).
  - An image is built like this only if its very model file has run in one with the same answers as from the whole image.  Images for confidential VMs, and those from `tie build`, still run any model.
- **`tie verify` could take several GiB of memory on your computer** when the server that it checks sent evidence made for that.  Evidence can have 16 MiB and 65,536 values now; more is refused before it's read.
- **On a Mac's GPU, a model file without one of its norms could be taken, and gave nonsense** (releases up to v0.9.3; gpt-oss, Qwen3.5 and Qwen4 files).  The start of the file was read in the missing tensor's place; nothing outside the file was.  Such a file is refused now, with the tensor's name ([docs](docs/SECURITY.md)).
- **A GPU whose work did not end in time gets no more of it.**  When the engine had waited 30 s for a pass, or when the second half of a
  pass could not be made while the first was on the card already, that request ended with an error, and a no-OS GPU image and
  the container took the next request while the old work could still write into the card's memory.  Now every request under way ends with
  an error and the engine gives the card nothing more.  The container starts a new engine, with memory of its own; a no-OS image restarts
  through its [watchdog](docs/BAREMETAL.md#watchdog), and with `watchdog=0` it stays up and refuses every request.
- **`tie verify` always says when a proof doesn't cover the GPU.**  With `--engine-sha256` it left that warning out for a GPU container (v0.9.3), so "verified" could be read as if the GPU were covered.  Nothing passed that shouldn't have ([docs](docs/ATTESTATION.md#intel-tdx)).
- **With HTTPS on, somebody without the token could make the server in a container take several GiB of memory** (v0.5.0 to v0.9.3).  An HTTP/2 connection can have many requests open, and a client that takes none of the answers left all of them with the server; the container could be stopped for it.
  - Affected: containers that serve HTTPS themselves (`TLS_CERT`, `TLS_KEY`).  Without HTTPS there's no HTTP/2, and the no-OS images don't have it.
  - Now 16 connections at a time speak HTTP/2, with up to 64 requests each.  The next ones agree on HTTP/1.1 in the handshake, by themselves.
  - 512 connections can be in the middle of a handshake or of a request's head.  With one more, the one that began first is closed.
  - A request's head can have 16 KiB, as in the no-OS images; it was 64.  More is a 431, which a proxy in front of the server can run into if it adds very large cookies.
- The 32,768 JSON values of v0.9.3 hold for the contents of the messages, too, which have a count of their own.  A request with everything at its limit takes the server less memory than before, and so does a long text ([limits](docs/TOOLS.md#limits)).
- **On a Mac's GPU in fast mode, an earlier request could make a later one fail, and two shapes of model files made the engine read or write outside its buffers** (releases up to v0.9.3).  It took a damaged file, or one whose sizes are unusual: matrices or experts with rows that aren't a multiple of 64 values long, or a gpt-oss file with many experts and few heads.
  We know of no released model like that; the ones in [MODELS.md](docs/MODELS.md) aren't, and their answers stay the same.  Matrices with such rows are refused in fast mode, and `--exact` takes them; the others run ([docs](docs/SECURITY.md)).
- **One request to a Kev container's `/v1/systemone` could make the server allocate more than a GiB** (v0.5.0 to v0.9.3).  It took the token, where there is one, and lists inside each other; a container with little memory to spare could be stopped for it.  The text that such a request becomes has its limit while it's written now, and not when it's done.  Other models' containers don't have that route.
- A request whose text isn't UTF-8 can become up to three times as long when the server replaces what isn't.  `MAX_BODY_BYTES` counts what it becomes now: more is a 400.  Reading a request with functions takes about half the memory that it did.
- The prompt of a request with functions is refused where it gets longer than an engine takes, and not when all of it is written.  A message about something wrong in a request quotes at most 256 bytes of it.
- **The NVIDIA container of a model has the code for that model, and no other model's.**  It still runs on every card that it ran on.  The build works it out, and there is nothing to set.  Answers are the same.  A container that you build from your own model with a released `tie` has the code for every model, as before ([docs](docs/GPU-OPS.md#an-image-for-one-model)).
- **A no-OS image for an NVIDIA GPU has the code for its own model and card, and no other model's.**  The build works that out from the model file, and there is nothing to set.  Kernels, graph programs, tokenizers and a second engine that the model can't use aren't in the image any more, so nobody can get at them.  Answers are the same ([docs](docs/GPU-OPS.md#an-image-for-one-model)).
- **The no-OS CPU images leave out what their model doesn't use:** the code of other model families, tensor types and tokenizers.  The answers are the same.  There is nothing to set, and it's still one image for AWS, Azure and Google Cloud ([docs](docs/BAREMETAL.md#an-image-for-one-model-without-the-other-models-code)).
  - An image is built like this only if its very model file has run in one with the same answers as from the whole image.  Images for confidential VMs, and those from `tie build`, still run any model.

**New**
- **In the CPU containers, too, a chat's next message is read from where the last one ended,** with any OpenAI client and without a setting.  So is the next question about the same long document.  The answers are the same, byte for byte, and receipts replay.  The prompt stays in the memory that its slot may use anyway, until the next request takes the slot.  Whoever has the token can find out by guessing how somebody else's last prompt begins: `PROMPT_CACHE=key` or `off` ends that ([docs](server/README.md#the-next-message-of-a-chat)).
- **Qwen4 on NVIDIA cards can guess three tokens a pass with its own layer, not only one** (`TIE_DRAFT=1`, off by default).  The engine measures which pays on the card and in the text, and guesses nothing where neither does.  The answers stay the same. ([docs](docs/QWEN4.md#drafting)).
- **On Macs, too, a chat's next message is read from where the last one ended,** with Qwen3 and gpt-oss.  In exact mode it goes on from a multiple of 128 tokens, in fast mode of 512, so a short chat is read whole there.  The answers are the same.  Whoever has the token can find out by guessing how somebody else's last prompt begins: `PROMPT_CACHE=key` or `off` ends that ([docs](server/README.md#the-next-message-of-a-chat)).
- **Qwen3.5, 3.6, 3.8, Qwen4, Granite 4.0-H, Nemotron and Inkling 2 no longer read a whole chat again with every message on CPUs, nor do Qwen3.5, 3.6 and Qwen4 on Macs.**  The engine keeps up to four copies of the model's running state while it reads a prompt, and the next one goes on from the last copy before the place where the two part: a chat's next message, another question about the same document, another chat with the same instructions.  The answers are the same, byte for byte.  A copy takes 19 to 81 MiB with the models that we measured, and `CTX_LEN=auto` leaves room for them.  `PROMPT_CACHE=key` and `off` work as with the other models ([docs](server/README.md#the-next-message-of-a-chat)).
- **The no-OS images keep prompts, too:** a chat's next message is read from where the last one ended, with the same answers.  The images for NVIDIA GPUs have one slot, so it works there for one chat at a time.  `cached_tokens` says how much was there.  Whoever has the token can find out by guessing how somebody else's last prompt begins: `prompt_cache=key` or `off` in `LLM.CFG`, or `TIE_PROMPT_CACHE=key` or `off` in the cloud's user data, ends that.  The user data can only make it stricter than `LLM.CFG`, and `GET /v1/models` says which one holds ([docs](docs/BAREMETAL.md#kept-prompts)).
- **On a Mac's GPU, Llama 3, Mistral v0.3, SmolLM2, Qwen2.5 and Phi-4-mini run,** in fast and exact mode, and Q5_K_M files of Qwen3 ([docs](docs/METAL.md#llama-qwen25-and-phi)).
- **On a Mac's GPU, Qwen3's mixture of experts runs** (Qwen3-30B-A3B), in fast and exact mode ([docs](docs/METAL.md#qwen35-moe-the-qwen35moe-program)).
- **The no-OS images take `logit_bias`, `logprobs` and `top_logprobs`,** the same as the containers.  Before, they ignored a `logit_bias` without a word.  An answer with so many that it doesn't fit the image's 4 MiB ends with an error that says so ([docs](docs/BAREMETAL.md#requests-at-once)).
- **`stop` works.**  Give up to four texts, and the answer ends in front of the first one that the model writes, streamed or not ([docs](server/README.md#stop-texts)).  Every server and every no-OS image takes it; before, they refused such a request.  A receipt says which text ended the answer.
- **The no-OS images answer `/v1/decide`,** with the same choices, probabilities and error messages as the containers ([docs](docs/BAREMETAL.md#decisions)).
- **`/v1/decide` gives receipts,** in the containers and the no-OS images.  Ask with `"receipt": true`.  It covers the request and every number of the answer but the times, a server that attests signs it, and `tie replay` and `tie verify --receipt` check it ([docs](docs/RECEIPTS.md#decisions)).
- `asm-llm -p` says on stderr when your prompt is longer than the context, and how many tokens it left out.
- **Tools work with every model that chats.**  New are Qwen2.5, Qwen3-Next, Qwen3-Coder-Next, Ornith 1.5, Gemma 4 E2B and E4B, Granite 3.1 and 4, Nemotron 3 Nano, Mistral, Llama 3, Phi-4-mini, Inkling 2, SmolLM2 and DeepSeek-R1's distilled models.  A request with `tools` was a 400 there ([docs](docs/TOOLS.md)).
- For Llama 3.0, SmolLM2, DeepSeek-R1's distilled models and ChatML files of other makers, the way to write a call is ours: their makers gave them none.  The arguments fit your schema all the same, but these models choose functions less well.  `GET /v1/models` says which kind a model is, in `tool_format`.
- **On a Mac's GPU, `tools`, `response_format`, `logprobs` and `logit_bias` work.**  They were a 400 there.  In exact mode the answers are the CPU's.
- **The no-OS images take `tools`,** on ARM64, x86-64 and NVIDIA GPUs, with every model that chats.  They give the containers' answers, whole and streamed, and receipts for them.  Before, such a request was a 400 ([docs](docs/TOOLS.md)).
- `GET /v1/models` of the no-OS images says in `tool_format` whose form of calls a model has.
- **In the CPU containers, too, a chat's next message is read from where the last one ended,** with any OpenAI client and without a setting.  So is the next question about the same long document.  The answers are the same, byte for byte, and receipts replay.  The last prompt stays in the memory that its slot may use anyway, and up to 15 more in what is free beside the context, so several chats in turns go on too (`TIE_PROMPT_CACHE_MEMORY`, `TIE_PROMPT_CACHE_SHARES`).
  What is kept is for the same client alone, and `TIE_PROMPT_CACHE=key` or `off` keeps less ([docs](server/README.md#the-next-message-of-a-chat)).
- **Qwen4 on NVIDIA cards can guess three tokens a pass with its own layer, not only one** (`TIE_DRAFT=1`, off by default).  The engine measures which pays on the card and in the text, and guesses nothing where neither does.  The answers stay the same. ([docs](docs/QWEN4.md#drafting)).
- **On Macs, too, a chat's next message is read from where the last one ended,** to a multiple of 128 tokens, with Qwen3, Llama, Gemma 4, gpt-oss and the others without a running state.  The answers are the same, and the settings are the containers' ([docs](server/README.md#the-next-message-of-a-chat)).
- **Qwen3.5, 3.6, 3.8, Qwen4, Granite 4.0-H, Nemotron and Inkling 2 no longer read a whole chat again with every message on CPUs, nor do Qwen3.5, 3.6 and Qwen4 on Macs.**  The engine keeps up to four copies of the model's running state while it reads a prompt, and the next one goes on from the last copy before the place where the two part: a chat's next message, another question about the same document, another chat with the same instructions.  The answers are the same, byte for byte.  A copy takes 19 to 81 MiB with the models that we measured, and `TIE_CTX_LEN=auto` leaves room for them.  `TIE_PROMPT_CACHE=key` and `off` work as with the other models ([docs](server/README.md#the-next-message-of-a-chat)).
- **The no-OS images keep prompts, too:** a chat's next message is read from where the last one ended, with the same answers.  The images for NVIDIA GPUs have one slot, so it works there for one chat at a time.  `cached_tokens` says how much was there.  `prompt_cache=key` or `off` in `LLM.CFG`, or `TIE_PROMPT_CACHE=key` or `off` in the cloud's user data, keeps less.  The user data can only make it stricter than `LLM.CFG`, and `GET /v1/models` says which one holds ([docs](docs/BAREMETAL.md#kept-prompts)).
- **On a Mac's GPU, Llama 3, Mistral v0.3, SmolLM2, Qwen2.5 and Phi-4-mini run,** in fast and exact mode, and Q5_K_M files of Qwen3 ([docs](docs/METAL.md#llama-qwen25-and-phi)).
- **On a Mac's GPU, Qwen3's mixture of experts runs** (Qwen3-30B-A3B), in fast and exact mode ([docs](docs/METAL.md#qwen35-moe-the-qwen35moe-program)).
- **The no-OS images take `logit_bias`, `logprobs` and `top_logprobs`,** the same as the containers.  Before, they ignored a `logit_bias` without a word.  An answer with so many that it doesn't fit the image's 4 MiB ends with an error that says so ([docs](docs/BAREMETAL.md#requests-at-once)).
- **`stop` works.**  Give up to four texts, and the answer ends in front of the first one that the model writes, streamed or not ([docs](server/README.md#stop-texts)).  Every server and every no-OS image takes it; before, they refused such a request.  A receipt says which text ended the answer.
- **The no-OS images answer `/v1/decide`,** with the same choices, probabilities and error messages as the containers ([docs](docs/BAREMETAL.md#decisions)).
- **`/v1/decide` gives receipts,** in the containers and the no-OS images.  Ask with `"receipt": true`.  It covers the request and every number of the answer but the times, a server that attests signs it, and `tie replay` and `tie verify --receipt` check it ([docs](docs/RECEIPTS.md#decisions)).
- `asm-llm -p` says on stderr when your prompt is longer than the context, and how many tokens it left out.
- **Tools work with every model that chats.**  New are Qwen2.5, Qwen3-Next, Qwen3-Coder-Next, Ornith 1.5, Gemma 4 E2B and E4B, Granite 3.1 and 4, Nemotron 3 Nano, Mistral, Llama 3, Phi-4-mini, Inkling 2, SmolLM2 and DeepSeek-R1's distilled models.  A request with `tools` was a 400 there ([docs](docs/TOOLS.md)).
- For Llama 3.0, SmolLM2, DeepSeek-R1's distilled models and ChatML files of other makers, the way to write a call is ours: their makers gave them none.  The arguments fit your schema all the same, but these models choose functions less well.  `GET /v1/models` says which kind a model is, in `tool_format`.
- **On a Mac's GPU, `tools`, `response_format`, `logprobs` and `logit_bias` work.**  They were a 400 there.  In exact mode the answers are the CPU's.
- **The no-OS images take `tools`,** on ARM64, x86-64 and NVIDIA GPUs, with every model that chats.  They give the containers' answers, whole and streamed, and receipts for them.  Before, such a request was a 400 ([docs](docs/TOOLS.md)).
- `GET /v1/models` of the no-OS images says in `tool_format` whose form of calls a model has.
- **AMD's Radeon PRO V710 runs Qwen3.5-4B, Ornith 1.5 9B and Qwen3.6-35B-A3B,** in fast mode and in exact mode with the CPU engines' tokens.  With the model's own guesses Qwen3.6-35B-A3B wrote up to 33% more tokens a second there, and Ornith up to 23% ([docs](docs/GPU-AMD.md#qwen35-on-the-v710)).
- **Other sizes of Qwen3 and of Qwen3.5, 3.6 and 3.8 without experts start on the V710, too.**  Before, only files that had run there did.  A test looks at every memory access for files of many shapes; no card has run them yet.
- **TIE beside llama.cpp at its best, on your machine:** `scripts/bench/best.py` builds llama.cpp in every way that may be its fastest there, tries threads, flash attention and batch sizes for each model, then measures both in turns and prints the aggregate over 13 models that people use.  `--real` adds TIE's writing on real requests with guess-ahead on, as a user gets it ([docs](docs/REPRODUCE.md#against-llamacpp-at-its-best)).
- **Gemma 4 12B runs on NVIDIA's RTX PRO 4500 Blackwell,** in both modes, exact mode with the CPU engines' answers ([docs](docs/GPU-OPS.md#the-12b-on-an-rtx-pro-4500)).
- **Gemma 4 31B and Qwen3.8-27B run on NVIDIA's RTX PRO 4500 Blackwell,** in fast mode (Q4_K_M).  Exact mode needs more memory than that card has ([docs](docs/GPU-OPS.md#the-12b-on-an-rtx-pro-4500)).
- **Blackwell, exact mode:** Phi-4-mini starts on an RTX PRO 4500.
- NVIDIA's cards use the guessing layer (MTP block) that files of Qwen3.5, 3.6 and 3.8 can have, and an RTX PRO 4500 Blackwell Qwen4's too, with `TIE_DRAFT=1`: two tokens in a pass where that gives more tokens for the time.  The answers are the same as without ([docs](docs/QWEN4.md#drafting)).
- Files of Qwen3.5's family with such a layer, Ornith 1.5 9B and Unsloth's MTP files of Qwen3.6-35B-A3B among them, start in fast mode on an L40S and an RTX PRO 4500, and in exact mode on the RTX PRO 4500.
- An RTX PRO 4500 runs Llama 3.2 1B and 3B, SmolLM2-1.7B, Qwen2.5-0.5B and 3B, Granite 3.1 2B, Granite 4.1 3B and Granite 4.2 3B in fast and exact
  mode.  In exact mode they give the recorded answers.
- **DeepSeek V4.1 (GGUF `deepseek41`) runs in both CPU engines, in exact mode, text only.** The real model (Unsloth's Q8_0 files, 514 GB) gave the same bytes on Graviton4 and Xeon 6. It needs 298 GB of memory. Its table of n-gram rows comes from a file of its own, `--ple FILE`. Prompts are read in chunks of up to 128 tokens. Chat prompts and [tools](docs/TOOLS.md) follow the release's own format, with `reasoning_effort`.
- **`--ple` tables may hold 8-bit floats** (GGUF type 43), for DeepSeek V4.1 and Qwen4 ([docs](docs/MODELS.md#deepseek-v41-gguf)).
- **One model on 2 to 8 machines: `tie serve MODEL --split 1/4 --at ADDRESS`,** the same command on every machine, only the number differs.  Machine 1 shows a code that the others ask for, and answers the requests.  The bytes are those of one machine; prompts are kept and several requests run at once as there.  Everything between the machines is encrypted (TLS 1.3), and if one goes, all start over by themselves.
  - For dense models of the Qwen3 and Llama kind, gpt-oss and DeepSeek V4.1, on CPUs of one kind.  Each machine needs the whole model file ([docs](docs/MODELS.md#one-model-on-several-machines)).
  - Splitting is a module.  The release has downloads of their own with it (`tie-splitting-linux-amd64.tar.gz`, `tie-splitting-linux-arm64.tar.gz`); nothing else that we publish has it.  `tie build --splitting` puts it in, or `make SPLITTING=1`.  It does nothing until `--split` or `TIE_SPLIT` asks for it, and `TIE_SPLITTING=0` switches it off.
- **Qwen3.8-Flash-Next's GGUF files run on both CPUs,** in exact and in fast mode: Qwen4's network with ten experts of 640 for a token.  Its files name no list of layers and store the matrices that Qwen4-35B-A3B's have joined each by itself; the engines read both forms, and the same numbers give the same answers in either.  Experts of any width that is a multiple of 32 run too ([models](../docs/MODELS.md#qwen4-35b-a3b-qwen4exp-gguf-arm-and-x86-engines)).
- **NVIDIA GPUs read GGUF files whose matrices are in types that no kernel reads** (Q4_1, Q5_1, Q2_K, Q3_K, IQ1 to IQ4, F16, BF16 and mixtures of them).  Such a matrix becomes one of a type that its place takes while it is uploaded: Q8_0, by the rule that the CPU engines have, so exact mode's answers are theirs; fast mode keeps Q3_K and IQ3_S as Q6_K, every weight the same.  Under test until a card has run them: `TIE_EXACT=t` or `TIE_FAST=t` starts such a file.
- **Qwen3.5 files with every matrix in Q8_0, the embedding too,** have kernels on NVIDIA's cards, Blackwell's and a DGX Spark's, in both modes, under test the same way.
- **More of the files that people download start on the CPU engines, on x86-64 and ARM64.**  Q4_1 matrices (most "Q4_0" files of Qwen3, Qwen3.5, Qwen3.6 and Qwen3.8 have some), MXFP4 and NVFP4 in any model, Q1_0 and Q2_0, and the IQ types of 1 to 3 bits.  They become Q8_0 rows when the file is loaded, as Q5_K does, so a 2-bit file takes about four times its size in memory ([docs](docs/MODELS.md)).
- **Qwen4 files that have the n-gram table in them** start without `--ple`, and the table may be of any type that the engine reads.
- **Gemma 4 guesses ahead with Google's MTP files on CPUs.**  Each size has a small model of its own for that, `mtp-gemma-4-*.gguf`, as ggml-org and Unsloth publish them.  The engine takes it with `--mtp FILE`, the server with `TIE_MTP_PATH`, and `tie serve` takes the one beside the model by itself or downloads it with `--mtp get`.  On an EPYC 9R45 the 12B file writes stories 1.5 times and new code 2.1 times as fast, on a Graviton4 26B-A4B new code 1.4 times ([speeds](docs/BENCHMARKS.md#by-task-with-guess-ahead-december-29-2026)).  The answers are the same, byte for byte ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- Guess-ahead works with Gemma 4 E2B and E4B on ARM64, too.
- **One proof for a confidential VM and its NVIDIA GPU:** on Intel TDX, AMD SEV-SNP and Azure's confidential VMs the server adds the report of a GPU in confidential mode by itself, and the CPU maker's signature names it.  `tie verify` checks both, and `--need-gpu` fails without the GPU's ([docs](docs/ATTESTATION.md#intel-tdx)).  Tested with made-up signers, not yet on a card.
- **Llama 3.1 8B answers up to four people at once on an A10G,** by default, and other Llama models and cards do with `TIE_SLOTS=4` ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).  It guesses ahead there: rewriting a text and several tool calls are written about twice as fast ([docs](docs/USAGE.md#guess-ahead)).
- Receipts and `/v1/models` say whether the engine really uses the model's second file, a [guessing layer](docs/USAGE.md#the-models-own-guessing-layer) or a PLE table: `used` with its SHA-256, or `not used` and why, for instance when guessing is off or the layer couldn't be downloaded.  `tie verify` and `tie replay` read receipts with and without this ([docs](docs/RECEIPTS.md)).
- On a Mac's GPU, files with IQ1, IQ2, IQ3_XXS, Q1_0 and Q2_0 matrices run, as Unsloth's smallest ones ([docs](docs/METAL.md#more-weight-types)).
- **On a Mac's GPU, files of Qwen3.5, 3.6 and 3.8 with the model's own guessing layer (MTP block) guess up to three tokens ahead,** in fast and exact mode, where that gives more tokens for the time: Qwen3.8-27B writes 1.1 to 1.8 times as fast, by the text ([figures](docs/METAL.md#guesses-with-the-models-own-layer-dec-31)).  The answers are the same, byte for byte.  `--guess-layer off` leaves it out ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- On a Mac's GPU, too, the guessing layer of a Qwen3.5, 3.6 or 3.8 model can come from a file of its own (`--mtp FILE`, `tie serve`) ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- **Nemotron on a Mac's GPU:** Nemotron 3 Nano 4B and 30B-A3B and Nemotron 3.5 Lightning 30B-A3B start with `tie-serve` and `tie-metal`, in fast and exact mode ([docs](docs/METAL.md#nemotron)).
- **On a Mac's GPU, a model in several files runs as it was downloaded** (`NAME-00001-of-00009.gguf` ...), without a copy in memory ([docs](docs/MODELS.md#models-in-several-files)).
- **On a Mac's GPU, a client with a key of 32 characters or more goes on from the end of its last message,** any token, as on the CPUs; before, from a multiple of 128 tokens.
- **On a Mac's GPU, Gemma 4 runs** (12B, 31B, E2B, E4B and 26B-A4B), in fast and exact mode ([docs](docs/METAL.md#gemma-4-the-gemma4-program)).
- **On a Mac's GPU, Muse Glimmer and Granite run,** in fast and exact mode ([docs](docs/METAL.md#muse-glimmer-and-granite)).
- **On a Mac's GPU, files with Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ3_S, IQ4_NL, IQ4_XS, F16 and BF16 matrices run,** for every model family there: Google's and ggml-org's Q4_0 files of
  Gemma 4 and Unsloth's UD files among them ([docs](docs/METAL.md#more-weight-types)).
- **A GGUF model in several files is read as it was downloaded**, by both CPU engines, of every family: name the first file. The server checks each file against its check file. Attestation and receipts name one SHA-256 over all of them, which `tie` computes too. A Qwen4 file joined from them needs no `--ple` either ([docs](docs/MODELS.md#models-in-several-files)).
- **`TIE_MODEL_URL` downloads a model in several files:** give it, `TIE_MODEL_SHA256` and `TIE_MODEL_SIZE` one value for each ([docs](server/README.md#model-file-downloaded-at-start)).
- The CPU engines use the guessing layer (MTP block) that files of Qwen3.5, 3.6 and 3.8 can have: up to three guessed tokens in a pass, where that gives more tokens for the time.  The answers are the same, byte for byte.  `--guess-layer off` leaves it out ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- The guessing layer of a Qwen3.5, 3.6 or 3.8 model can come from a file of its own, `mtp-*.gguf`, as ggml-org and Unsloth publish them: `--mtp FILE`, the server's `TIE_MTP_PATH` (and `TIE_MTP_URL`, `TIE_MTP_SHA256`, `TIE_MTP_SIZE` to download it), and `tie serve`, which takes the one beside the model by itself and downloads the right one with `--mtp get`.  The answers are the same, byte for byte.  A file that is damaged or isn't this model's is refused; receipts and attestation name it ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- Nemotron 3.5 Lightning's guessing layer can come from its own file (ggml-org's `mtp-*.gguf`), too: `--mtp FILE`, `TIE_MTP_PATH`, and `tie serve --mtp get` ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- Qwen4-35B-A3B on CPUs, x86-64 and ARM64: the model's own guessing layer (MTP block) and guesses copied from the text, up to 15 guessed tokens in a pass, where that gives more tokens for the time.  The answers are the same, byte for byte.  On by default; `--guess-layer off` and `--guess off` end it ([docs](docs/QWEN4.md#on-the-cpu-engines)).
- Guess-ahead runs with models that have Mamba-2 layers on x86-64, too: Nemotron 3 and 3.5, Granite 4.0-H.  The answers are the same, byte for byte ([docs](docs/USAGE.md#guess-ahead)).
- The CPU engines use the guessing layer (MTP block) in files of Nemotron 3.5 Lightning 30B-A3B that have one, as bartowski's do ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- **NVIDIA GPUs have kernels, in exact and in fast mode, for files that started on no card:** Phi-4-mini in Q8_0 on every card, and on Blackwell cards Nemotron 3 Nano 30B-A3B,
  Granite 4.0-H micro, Gemma 4 E2B and E4B, and Gemma 4 12B in Q8_0 in fast mode.  Until a card has run them, `TIE_EXACT=t` or `TIE_FAST=t` starts them.
- `tie build` makes images without an operating system for an RTX PRO 4500 from the files of gpt-oss-20b, Qwen4-35B-A3B, Nemotron 3.5 Lightning,
  Nemotron 3 Nano 4B and Gemma 4 12B, too, and for the older NVIDIA cards from any file of Nemotron 3.5 Lightning's kind.
- NVIDIA's A10G, L4 and L40S guess ahead for several requests at once: from each one's own text, and with `TIE_DRAFT=1` from the guessing layer (MTP block) of Qwen3.5's and 3.6's files.  A wrong guess sets back its own request alone, and in exact mode no answer changes ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- With the guessing layer a chat's next message goes on from a copy of the model's state, as it does without.
- **Mixtures of experts in more files on NVIDIA GPUs:** Qwen4-35B-A3B and Qwen3.6-35B-A3B in 4, 5 and 6 bits whose layers mix Q4_K, Q5_K, Q6_K and Q8_0, as Unsloth's UD-Q4_K_M of Qwen4 and UD-Q5_K_M and UD-Q6_K of Qwen3.6 do, run in fast and exact mode ([docs](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)).
- **`tie build` finds the programs for each choice of modules in the release:** with steering or without it, with splitting or without it. The release builds each set once, and stops if one is missing.
- **The NVIDIA container answers four people at once on an RTX PRO 4500 by itself,** with Qwen3-4B, Qwen3.5-4B and 9B, Qwen3.6-35B-A3B, Qwen3.8-27B, gpt-oss-20b and Gemma 4 26B-A4B.  For four people Qwen3-4B writes 535 tokens a second in all, for one 212; Qwen3.5-9B 284 and 111.  With other Qwen3, gpt-oss and Gemma 4 models, and on other Blackwell cards, it does so
  when you ask for it with `TIE_SLOTS=4` or another number up to 16 ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **Qwen3.5-9B reads a prompt on an RTX PRO 4500 1.7 times as fast in fast mode** (Q4_K_M, 512 tokens): with the kernels that Qwen3.5-4B has there ([docs](docs/GPU-OPS.md#prompts-in-8-bits-on-blackwell)).  Fast mode's answers can differ from earlier ones.
- **The engine for the DGX Spark can guess with the model's own guessing layer** (MTP block) that files of Qwen3.5, 3.6, 3.8 and 4 can have: up to three guesses in a pass, in fast and exact mode, where that gives more tokens for the time.  The answers are the same, byte for byte.  `--guess-layer auto` asks for it: no Spark has run it yet, and the engine for the Spark isn't released yet ([docs](gpu/arm64/README.md#guesses-with-the-models-own-layer)).
- **TIE's server for a DGX Spark's GPU.**  `tie build --gpu nvidia-linux-arm64 --form container` makes it from a checkout: a container for ARM64 machines with an NVIDIA GPU, with the API of the other containers.  It serves Qwen3, Qwen3.5, Qwen3.6-35B-A3B, Qwen4-35B-A3B, gpt-oss and Gemma 4 26B-A4B, one request at a time.  A mode that no Spark has run with today's kernels starts only when it's asked for by name, with `TIE_EXACT=t` or `TIE_FAST=t` in the environment: both of Gemma 4's and of Qwen4's, and fast mode of Qwen3.5 and gpt-oss.  It is tried against a model of NVIDIA's driver and an emulator; no Spark has run it behind the server yet, so no release has an image of it.
- **Qwen's mixtures of experts and Gemma 4 run on several machines too** (`--split`): Qwen3-30B-A3B, Qwen3-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Gemma 4 26B-A4B and 31B. Each machine loads its own rows of every expert, and the bytes are those of one machine.
- **`tie serve --split` says at once when a model can't be split,** before the machines meet, and which ones can. A server that was given such a model ends with that line.
- **A mixture of experts on machines of which only some have AVX-512** is refused at the start, with a line that says so.
- **`tie serve MODEL.gguf` serves a model on this machine,** with the engine and the server beside `tie`.
- **Steering: `TIE_STEERING=1` with `TIE_STEER=FILE` changes how a model answers without changing its weights,** with a file in the GLP format, versions 1 to 4, in the containers for CPUs and NVIDIA GPUs and in the images without an operating system.  On CPUs every family but Inkling 2 works, DeepSeek V4.1 with files for its fold ([docs](docs/STEERING.md)).  It is off until `TIE_STEERING=1`, and without it every answer keeps its bytes.
  - Steering is a module.  The images that we publish have it, and `tie build` puts it in with `--steering`, or with a file.  Without it an image has no code for steering.
  - **On NVIDIA GPUs** ([docs](docs/STEERING.md#on-a-gpu)): on the L4, A10G and L40S: Qwen3, Qwen3.5, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B, gpt-oss, Gemma 4 (the 12B and 26B-A4B; the 31B on the L40S), Granite 3, Llama, Nemotron 3 Nano 4B, Nemotron 3.5 Lightning, Qwen2.5 and Phi-4-mini.  On the RTX PRO 4500: Qwen3, Qwen3.5, Qwen3.6, Qwen4, gpt-oss, Gemma 4 26B-A4B, both Nemotrons, in fast mode Llama, Qwen2.5 and Phi-4-mini, and in exact mode Gemma 4 12B.  With another model or GPU the server doesn't start.  In exact mode the answers have the CPU engines' bytes.
  - Writing with one direction in every layer of Qwen3-4B is 2 to 4% slower, and with three in every layer of the larger models 1 to 7%.  Without a file nothing changes.
  - The start log, `/v1/models`, receipts and attestation evidence name the file by its SHA-256, with the strength and the layers.
  - `tie verify` fails a steered model unless `--steer FILE` or `--steer-sha256` says that you expect it.  `tie replay --steer FILE` computes a steered answer again, and refuses another file.
  - `TIE_STEER_DIR=FOLDER` loads up to 16 files, and a request to `/v1/chat/completions` or `/v1/decide` picks one: `"steering": {"name": "no-french", "strength": 0.8}`.  `TIE_STEER_DEFAULT` and `TIE_STEER_MAX` say what a request gets that doesn't choose, and how much one may ask for.  Clients see the names.
  - `tie build --steer FILE` or `--steer-dir FOLDER` puts the files into the server's image, and with `--raw` or `--gpu` onto the disks without an operating system, which steer the same way ([docs](docs/BAREMETAL.md#steering)).
  - A short guide for people who run TIE: [Steering your model](docs/steering-your-model.md).
  - A server that can't apply its files doesn't start, and neither does one with a file and without `TIE_STEERING=1`.  With `TIE_STEERING=0` it starts unsteered, and receipts say so.
- The server and `tie` say at their start when a name that begins with `TIE_` is none of theirs, so that a misspelled setting doesn't pass in silence.  Its value isn't shown.
- An image without an operating system doesn't start with a key in `LLM.CFG` that it doesn't know, a misspelled `api_key` for example.  The console names the key, never its value.
- **Granite 3.0 starts,** and calls functions in its maker's form ([docs](docs/TOOLS.md#granite-30-often-a-text-instead-of-a-call)).  Its GGUF files were refused before, because their chat template isn't the one of 3.1.
- **GGUF files start whatever uploader made them.**  The server runs a file's own chat template and looks for the form of prompt that gives the same text ([docs](docs/USAGE.md#chat-templates)).  Before, files of Qwen3 and Qwen3.5 to Qwen4 had to have a template that TIE knew byte for byte.  `TIE_CHAT_FORM` names the form where the template can't tell it.  `tie check` and `tie build` do the same, and no longer need Python's jinja2.
- **Qwen3-4B-Instruct-2507, Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B and Phi-4 start,** and call functions as their makers' templates have it.  Qwen3-Coder sometimes leaves out the `<tool_call>` before a call; a line that begins with `<function=` counts as a call all the same.
- **Gemma 4 thinks,** with `"think": true` or `--think`, with functions too.  Before, that was refused.
- **An answer says which fields of a request did nothing,** in the header `Tie-Unused` ([docs](server/README.md)).  They were ignored without a word before.  The images without an operating system do the same.
- **`chat_template_kwargs.preserve_thinking` works with Qwen3.6:** earlier answers keep their thoughts, as its makers' template has it.  The default stays the makers' too: they lose them.

**Changed**
- `/v1/decide` no longer ignores `receipt` and `prompt_date`: with `"receipt": true` a server in a fast mode answers with a 400.
- `/v1/decide` refuses an option or a question's id with U+FFFD in it, which is what a JSON reader makes of broken text.  Three of its error messages no longer repeat what the request said.
- `/v1/decide` no longer ignores `receipt` and `prompt_date`: with `"receipt": true` a server in a fast mode answers with a 400.
- `/v1/decide` refuses an option or a question's id with U+FFFD in it, which is what a JSON reader makes of broken text.  Three of its error messages no longer repeat what the request said.
- **Qwen4-35B-A3B reads prompts of more than 2,050 tokens in chunks on ARM64, too.**  From there on its indexer leaves tokens out, and the engine read one token at a time.  Exact mode's answers have the same bytes.
- An RTX PRO 4500 and an RTX PRO 6000 read long prompts of Llama, SmolLM2, Qwen2.5, Granite and Phi files faster in fast mode, and an RTX PRO 6000 those of Qwen3 and
  Qwen3.5 files too: Qwen3-4B reads 4,096 tokens there 36% faster than before.
- **`tie build` says on which cards a model starts, in fast and in exact mode, before it builds a GPU image.**  It goes by [the list that the engines have](server/internal/cards/cards.tsv), so it refuses exactly the files that no card starts.
- `tie build --gpu` takes files of NVIDIA's Nemotron 3 Nano 4B and Nemotron 3.5 Lightning, too.
- Google Cloud with a GPU in confidential mode: when Google's certificate doesn't come after a restart, the server's message says what to do ([when that happens](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- **The project's own copyright line names Trusted Inference LLC,** in `LICENSE` and in the notices of every image.  The upstream project's line stays beside it, and the license is still MIT ([docs](docs/DISTRIBUTION.md)).
- **The images without an operating system take models of up to 255 parts,** about 1 TB, instead of 99.
- **Files whose weights become 8-bit rows while they are read start faster on both CPUs:** the conversions of 4-, 5- and 6-bit types (Q4_K, Q5_K, Q6_K, IQ1 to IQ4, Q5_0, NVFP4) take eight or sixteen weights at a time, with the same bytes.  Qwen4-35B-A3B in UD-IQ4_XS starts in 21 seconds, not 64, on an AMD server, and in 24, not 60, on a Graviton4.
- **Fast mode reads a prompt more exactly.**  A few large values in a matrix's input no longer cost the values beside them their precision: with Qwen3.5-4B the scores after a prompt are 3 (Q4_K_M) and 4.6 times (Q3_K_M) nearer to those of the model without any rounding than before, about as near as exact mode's.  Fast mode's scores change with this.  Intel CPUs with AMX read prompts in a way of their own, so their scores are now a little different from other CPUs' ([docs](docs/USAGE.md#exact-and-fast-mode)).
- **`tie check`, `tie build` and the server look at a model file's header as the engines do**, with the same rules and the same words, and before they read anything out of it.  A file that an engine would refuse for its header is refused by `tie check` with the engine's own line.  `tie check --ple FILE` looks at a Qwen4 or DeepSeek V4.1 model's second file, too, and `tie build` does so before it builds.
- GPU engines on x86-64 (NVIDIA, AMD, the images): a model's tensors come from the one look at its file that every engine has in front (`shared/model_gate.asm`); the op runtime no longer takes the file's header apart by itself.
- **What one request sets in a GPU engine is cleared at one place, whatever its end was:** answered, refused, cancelled, broken off or failed.  Its tokens, its text, its scores and how its tokens are chosen go with it, in the containers and in the images for a GPU, with one request at a time and with several (`gpu/bm/reader_rules.inc` has the list).  `make test-gpu-frames-fuzz` fills them with a pattern there, so a later request that read one would be seen.
- Guess-ahead on x86-64 works with the GGUF files of Qwen3.5-4B and 9B too.
- **A request can be as large as its context has room for.**  Up to a context of 65,536 tokens it's 1 MiB, as before; above that 16 bytes for each token, up to 16 MiB, in the containers, on every CPU and GPU, and in the images without an operating
  system.  `TIE_MAX_BODY_BYTES`, and `--max-request` of the engine, give a smaller context more.  An image takes eight requests above 1 MiB at a time and answers 503 to the ninth ([limits](server/README.md#limits)).
- On a Mac's GPU, long prompts are read faster in fast mode: 8,192 tokens by 10% with Gemma 4 E4B, 7% with 26B-A4B and 4% with Qwen3-4B, 2,048 tokens by 2 to 5% (medians of five runs in turns, on a Mac
  that did other work, too).
- On a Mac's GPU a model with a guessing layer guesses a tool call's names and signs from its first token on, as on the CPUs ([docs](docs/USAGE.md#guess-ahead)).
- What a request sets in the Mac's GPU engine lies in one record, the CPU engines' own, and every end of a request clears it.
- The NVIDIA container uses a model's guessing layer (MTP block; Qwen3.5, 3.6, 3.8 and Qwen4 files that have one) by itself, in each text for as long as it pays: up to 50% more tokens a second where the next words are easy to guess (code, JSON, edits), the same answers always.  `TIE_DRAFT=0` leaves it out ([docs](docs/QWEN4.md#drafting)).
- Unsloth's Qwen3.6-35B-A3B with its guessing layer starts on an A10G in fast mode.
- Guess-ahead with Qwen3.5 to 3.8 on CPUs: after a wrong guess the tokens that were right no longer run a second time, where a pass had up to three guesses.
- ARM64 with i8mm: Q4_K matrices take less time for 2 to 6 tokens at a time (guesses, or a few requests), with the same bytes.
- The server image of Qwen3.6-35B-A3B downloads the model's guessing layer too (2.0 GB, pinned by its SHA-256), 24.1 GB in all at the first start.  It writes code, JSON and tool calls faster, and the same answers.  Where the layer can't be downloaded or has no room, the server starts without it and says so ([docs](docs/DISTRIBUTION.md#fetch-rows)).
- Qwen4 on x86-64 CPUs reads a prompt in less time: the heads of its DeltaNet layers run side by side, with the same bytes.
- **On a Mac the context that nobody asks for fits beside the model:** `TIE_CTX_LEN=auto` took up to 65,536 tokens whatever memory the Mac has, some 20 GB with a large model.  Now it takes as many of them as fit beside the model in what Metal says the GPU can have, and at least 8,192.  Where there is room for all of them nothing changes.  A context that you ask for and that can't fit is refused with both figures ([docs](docs/METAL.md)).
- Which models have run on which NVIDIA card stands in one table, which the engine and `tie build` both ask.  `tie build` says for each file what a
  Blackwell card does with it: fast and exact mode, one of the two, or why it does not start.
- **Every engine looks at all of a model file's header before it uses anything of it**: the CPU engines, the images without an operating system, and the engines for NVIDIA, AMD and Apple GPUs, by the same rules and in the same words.  Each key and each tensor counts, also those that no engine reads: a name that is there twice, a type that isn't known, rows that aren't whole blocks, data outside the file or over another tensor's.  The same goes for each file of a model in several files, and for Qwen4's table.  The line names the key or tensor (`error: model file, tensor blk.3.ffn_up.weight: its data lies outside the file`).
- gpt-oss-20b reads short prompts faster on an RTX PRO 4500.
- **x86-64 and ARM64 take the same model files.**  Four limits stood in one of the two engines only, so a file could run on one and be refused on the other.  Both now refuse, with the same line: a mixture of experts that is wider than 8,192, an Inkling file whose table of relative positions has more than 2,097,152 values, a Mamba-2 layer whose channels aren't a multiple of 32, and a Qwen3.5 or Qwen3-Next file without a single layer of full attention.  No published model that we know of is among them.
- **Qwen3.5-4B, Qwen3.5-9B and Qwen3.6-35B-A3B answer up to four people at once in the NVIDIA container,** on an L4, an A10G or an L40S, and Qwen3.8-27B on an L40S, as Qwen3 and Gemma 4 do.  Before, it was one after the other, whatever `TIE_SLOTS` said.  In exact mode every
  answer is the one that a request has alone, and a chat's next message goes on from where the last one ended, as before.  Each person's context is shorter than one person's alone would be; the log says at the start how long both are, and `TIE_SLOTS=1` gives all of it to one.  With other files of Qwen3.5, 3.6 and 3.8 it's one request at a time, and the log
  says so ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **At its start the NVIDIA engine makes sure that it has what every mix of requests needs.**  What it can't do together, it does one after the other, and the log says so ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **Several requests at a time in the NVIDIA container get 4,096 tokens each at least, no longer 8,192,** whether `TIE_SLOTS=N` asks for them or the engine chooses.  So `TIE_SLOTS=4` gets four where there were fewer, each with a shorter context, and Qwen3.6-35B-A3B on a card
  of 24 GB answers four people at once with 4,608 tokens each.  With `TIE_SLOTS=4`, long prompts are read in smaller parts if need be.  `TIE_CTX_LEN=N` still wins: then there are as many requests as fit with N tokens each.  The log says at the start how many there are, how long each one's context is, and what `TIE_SLOTS=1` would give to one
  ([docs](docs/GPU-OPS.md#the-context-by-itself)).
- **The next message of a chat with Qwen3.5, 3.6 or 3.8 is read from where the last one ended also on a full card.**  What that needs is in the computer's memory then, 126 MB for each request of Qwen3.6-35B-A3B
  ([docs](docs/GPU-OPS.md#a-prompt-that-begins-like-the-last-one)).
- **A field's name counts only as it is written in the docs.** The containers took `Temperature` or `MAX_TOKENS` for the field, the images
  without an operating system didn't.  Now neither does, and the header `Tie-Unused` names such a field
  ([docs](server/README.md)).
- **AMD Radeon PRO V710: an engine that starts asks the machine's host for the card every 2 seconds,** not every 15 ([docs](docs/GPU-AMD.md)).

**Faster**
- **Qwen3-4B and Qwen3.5-4B in fast mode on an RTX PRO 4500** (Q4_K_M): Qwen3-4B writes 15% more tokens a second and Qwen3.5-4B 4%, and both read prompts of 4,096 and 8,000 tokens 4 to 9% faster.  Fast mode's answers can
  differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#one-token-on-blackwell)).
- **Nemotron 3.5 Lightning reads long prompts 19% faster and writes 3% faster in fast mode on an RTX PRO 4500** (Q4_0).  The same goes for its answers ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Nemotron 3 Nano 4B starts on an RTX PRO 4500 without a switch**, in fast and in exact mode (Q4_K_M) ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Qwen4-35B-A3B reads a prompt of 1,920 tokens 42% faster in exact mode on an RTX PRO 4500**, and one of 512 24%; gpt-oss-20b 1 to 2%.  The answers are the same ([docs](docs/GPU-OPS.md#exact-prompts-of-experts-on-blackwell)).
- **On a DGX Spark mixtures of experts read prompts faster:** Gemma 4 26B-A4B, Qwen3.6-35B-A3B, Qwen3.5-35B-A3B, Qwen4-35B-A3B and gpt-oss-20b, by longer pieces and by programs of their own.  Exact mode's answers stay the same ([docs](gpu/arm64/README.md)).
- **Qwen3.5-4B, 9B and 27B read prompts many times faster on x86-64 CPUs.**  Prompts of these files went one token at a time.  On a 48-core Intel machine, Qwen3.5-4B now reads about 1,200 tokens a second instead of 50.
- **Large CPU machines with two memory nodes write up to 1.8 times as fast on x86-64,** because the model now lies on both nodes.  In a container with Docker's default rights both engines now spread it too, on ARM64 up to 1.7 times as fast as before.  `--cap-add SYS_NICE` gives the rest ([docs](docs/USAGE.md#numa)).
- **Intel machines with 48 cores read prompts up to a quarter faster,** and with more than 64 CPUs on fewer cores there is one thread per core.  TIE's fast mode is ahead of llama.cpp v1.2.0 in every case that we measured on the Intel machine with 48 cores and the AMD one with 64 ([numbers](docs/BENCHMARKS.md#48-and-64-cores-december-29-2026)).
- **Graviton4 and Graviton5 with 64 cores write 3 to 7% faster** ([numbers](docs/BENCHMARKS.md#48-and-64-cores-december-29-2026)).
- **Guess-ahead on CPUs, on by default.**  The engine guesses the next tokens by copying from the prompt and the answer so far, and checks up to 15 of them in one pass.  Rewriting a file and calling tools get faster by it, a new text doesn't ([by task, and against llama.cpp](docs/BENCHMARKS.md#by-task-with-guess-ahead-december-29-2026)).  The answer stays the same byte for byte, in exact and in fast mode, also with drawn tokens, a schema or `logprobs`, and with several requests at a time.  The engine measures whether guessing pays, for each request, and stops when it doesn't.  No second model is needed ([docs](docs/USAGE.md#guess-ahead)).
- **Guess-ahead on NVIDIA GPUs, on by default where a card has shown that no kind of text gets slower:** Qwen3-4B and 8B in exact mode on an L4, and Qwen3-4B in fast mode on an L40S, all as Q4_K_M files.  It runs with two or more slots, while one request writes.  Elsewhere `ENGINE_ARGS="--guess auto"` asks for it, with Qwen3, gpt-oss and Gemma 4 on an A10G, an L4 or an L40S.  In exact mode the answers stay the same byte for byte.  In fast mode an answer can be another one than without it; the same request alone gets the same answer every time ([docs](docs/USAGE.md#guess-ahead)).
- **Fast mode reads prompts of more than 512 tokens faster on NVIDIA's L4, A10G and L40S** with dense models: Llama, Mistral, Granite 4.1, Phi-4-mini, Qwen2.5, Qwen3 and the 27B files of Qwen3.5, 3.6 and 3.8, on the A10G and the L40S also Qwen3.5-4B,
  and on all three with Gemma 4 12B and 26B-A4B, on the L40S with the 31B.  How much of a prompt it takes at once follows from the model's width and the card, so a new dense model of these architectures has it from its first day.
  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same.  The context that the engine takes by itself is a few percent shorter with some files.  `CTX_LEN` sets it, and a long one goes before
  the speed ([docs](docs/GPU-OPS.md#l4-chunks)).
- **Fast mode writes faster on the same three cards** with the Q4_K_M files of Qwen2.5-7B, Phi-4-mini and Gemma 4 12B, on the L4 and the L40S also of Qwen3-4B, and on the L40S of Llama 3.2 1B and SmolLM2 1.7B.  Its answers don't change with that ([docs](docs/GPU-OPS.md#l4-c4)).
  Qwen2.5-3B writes faster on all three too; its answers in fast mode can differ from earlier ones.
- **On a Mac's GPU, Qwen3.5 reads prompts 1.5 to 2.5 times as fast** in fast mode ([docs](docs/METAL.md#a-prompt-in-fast-mode-dec-29)).
- **On a Mac's GPU, mixtures of experts write up to 1.6 times and read about 1.2 times as fast** in fast mode, measured with Qwen3.5-35B-A3B ([docs](docs/METAL.md#faster-experts-dec-29)).
- **Gemma 4 writes faster behind long prompts in fast mode** on NVIDIA's A10G, L4 and L40S, from 1,024 tokens on: 26B-A4B on an L40S writes 134 tokens/s after a prompt of 32,000 tokens, 92 before.  Fast mode's answers can differ from
  earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#long-writing)).
- **Qwen3-4B and Qwen3.5-4B in fast mode on an RTX PRO 4500** (Q4_K_M): Qwen3-4B writes 15% more tokens a second and Qwen3.5-4B 4%, and both read prompts of 4,096 and 8,000 tokens 4 to 9% faster.  Fast mode's answers can
  differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#one-token-on-blackwell)).
- **Nemotron 3.5 Lightning reads long prompts 19% faster and writes 3% faster in fast mode on an RTX PRO 4500** (Q4_0).  The same goes for its answers ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Nemotron 3 Nano 4B starts on an RTX PRO 4500 without a switch**, in fast and in exact mode (Q4_K_M) ([docs](docs/GPU-OPS.md#nemotron-prompts-on-blackwell)).
- **Qwen4-35B-A3B reads a prompt of 1,920 tokens 42% faster in exact mode on an RTX PRO 4500**, and one of 512 24%; gpt-oss-20b 1 to 2%.  The answers are the same ([docs](docs/GPU-OPS.md#exact-prompts-of-experts-on-blackwell)).
- **On a DGX Spark mixtures of experts read prompts faster** (Gemma 4 26B-A4B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen4-35B-A3B and gpt-oss-20b), **and Qwen3.6 and Qwen4 write 4 to 9% faster.**  Exact mode's answers stay the same.  You build the engine for the Spark yourself; it isn't released yet ([docs](gpu/arm64/README.md)).
- **Qwen3.5-4B, 9B and 27B read prompts many times faster on x86-64 CPUs.**  Prompts of these files went one token at a time.  On a 48-core Intel machine, Qwen3.5-4B now reads about 1,200 tokens a second instead of 50.  With AVX-512 long prompts are fast too: 8,192 tokens at 490 tokens a second with the 4B and 307 with the 9B, on 16 cores of an EPYC 9R45 (Q4_K_M, fast mode).
- **Large CPU machines with two memory nodes write up to 1.8 times as fast on x86-64,** because the model now lies on both nodes.  In a container with Docker's default rights both engines now spread it too, on ARM64 up to 1.7 times as fast as before.  `--cap-add SYS_NICE` gives the rest ([docs](docs/USAGE.md#numa)).
- **Intel machines with 48 cores read prompts up to a quarter faster,** and with more than 64 CPUs on fewer cores there is one thread per core.  TIE's fast mode is ahead of llama.cpp v1.2.0 in every case that we measured on the Intel machine with 48 cores and the AMD one with 64 ([numbers](docs/BENCHMARKS.md#48-and-64-cores-december-29-2026)).
- **Graviton4 and Graviton5 with 64 cores write 3 to 7% faster** ([numbers](docs/BENCHMARKS.md#48-and-64-cores-december-29-2026)).
- **Guess-ahead on CPUs, on by default.**  The engine guesses the next tokens by copying from the prompt and the answer so far, and checks up to 15 of them in one pass.  Rewriting a file and calling tools get faster by it, a new text doesn't ([by task, and against llama.cpp](docs/BENCHMARKS.md#by-task-with-guess-ahead-december-29-2026)).  The answer stays the same byte for byte, in exact and in fast mode, also with drawn tokens, a schema or `logprobs`, and with several requests at a time.  The engine measures whether guessing pays, for each request, and stops when it doesn't.  No second model is needed.  Qwen3, Llama, gpt-oss, Gemma 4, Qwen3.5, 3.6 and 3.8, Qwen's mixtures and others have it; Qwen4, Nemotron, Granite 4.0-H and Inkling 2 don't ([docs](docs/USAGE.md#guess-ahead)).
- **Guess-ahead on NVIDIA's L4, A10G and L40S, on by default where a card has shown that no kind of text gets more than 0.5% slower:** Qwen3-4B, Qwen3-8B and Gemma 4 12B in both modes on all three, and Gemma 4 26B-A4B in fast mode on the L40S, all as Q4_K_M files.  It runs with two or more slots, while one request writes, and starts only once guesses would have saved three passes in a text.  Elsewhere `TIE_ENGINE_ARGS="--guess auto"` asks for it, with Qwen3, gpt-oss and Gemma 4.
  In exact mode the answers stay the same byte for byte.  In fast mode an answer can be another one than without it; the same request alone gets the same answer every time ([docs](docs/USAGE.md#guess-ahead)).
- **Fast mode reads prompts of more than 512 tokens faster on NVIDIA's L4, A10G and L40S** with dense models: Llama, Mistral, Granite 4.1, Phi-4-mini, Qwen2.5, Qwen3 and the 27B files of Qwen3.5, 3.6 and 3.8, on the A10G and the L40S also Qwen3.5-4B,
  and on all three with Gemma 4 12B and 26B-A4B, on the L40S with the 31B.  How much of a prompt it takes at once follows from the model's width and the card, so a new dense model of these architectures has it from its first day.
  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same.  The context that the engine takes by itself is a few percent shorter with some files.  `TIE_CTX_LEN` sets it, and a long one goes before
  the speed ([docs](docs/GPU-OPS.md#l4-chunks)).
- **Fast mode writes faster on the same three cards** with the Q4_K_M files of Qwen2.5-7B, Phi-4-mini and Gemma 4 12B, on the L4 and the L40S also of Qwen3-4B, and on the L40S of Llama 3.2 1B and SmolLM2 1.7B.  Its answers don't change with that ([docs](docs/GPU-OPS.md#l4-c4)).
  Qwen2.5-3B writes faster on all three too; its answers in fast mode can differ from earlier ones.
- **On a Mac's GPU, Qwen3.5 reads prompts 1.5 to 2.5 times as fast and writes about a fifth faster** in fast mode ([docs](docs/METAL.md#a-prompt-in-fast-mode-dec-29)).
- **On a Mac's GPU, mixtures of experts write up to 1.6 times and read about 1.2 times as fast** in fast mode, measured with Qwen3.5-35B-A3B.  Long prompts gain more: they are read in chunks of up to 2,048 tokens, before 512, which takes 0.1 to 1.3 GB more memory ([docs](docs/METAL.md#faster-experts-dec-29)).
- **Gemma 4 writes faster behind long prompts in fast mode** on NVIDIA's A10G, L4 and L40S, from 1,024 tokens on: 26B-A4B on an L40S writes 134 tokens/s after a prompt of 32,000 tokens, 92 before.  Fast mode's answers can differ from
  earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#long-writing)).
- **A start from a disk on a CPU:** a model's file is asked for ahead of where the engine reads, so the disk works while weights are converted.  Qwen3-14B in Q4_K_M from a network disk is ready in 9 seconds, not 40, on an AMD server, and in 9, not 30, on a Graviton4; Qwen4-35B-A3B from a local disk in 31, not 39.
- **The first prompts of Qwen4 and DeepSeek V4.1 on a CPU,** when there is no room for their table of n-gram rows in memory: a prompt's rows are read side by side, and those of its next piece while the engine computes.  Qwen4-35B-A3B reads 237 tokens a second then, not 184, on an Intel server, nearly as many as with the table in memory ([docs](docs/QWEN4.md)).
- **A DGX Spark's start from a disk:** each tensor is asked for as a whole.
- **ARM servers write for several people at once up to 1.85 times as fast with 5-bit files** in fast mode (Graviton4, 16 threads, files with a Q5_K_M file's types, tokens per second, all requests together: Qwen3-4B 145 instead of 78 for four at once and 95 instead of 69 for two; Qwen3.5-4B 133 instead of 110 and 85 instead of 78).
- **ARM servers start an answer sooner in exact mode, and with 8-bit files**: the last token of a prompt is read together with the others, not in a pass of its own.  The same answers.
- **Graviton5 writes 7 to 17% faster with most 4-bit files** (Q4_K_M on 16 cores, tokens per second: Qwen3-4B 56 instead of 51, Phi-4-mini 66 instead of 57, Qwen3.5-9B 28.5 instead of 25, Qwen3.5-4B 50 instead of 44, Llama-3.1-8B 32 instead of 29.5): in fast mode ARM servers read the 5- and 6-bit matrices of such a file as the file has them while writing.  That takes 10 to 30% of the file's size more memory; where there isn't enough, the engine writes as before.
- **ARM servers write 1 to 7% faster in fast mode** (Graviton5, 16 cores, after a prompt of 512 tokens, tokens per second: Qwen3.5-9B Q4_K_M 29.8 instead of 28.8, Gemma 4 12B Q4_K_M 18.7 instead of 18.0, gpt-oss-20b 59.1 instead of 58.2; Graviton4, 32 cores, Qwen3-4B Q4_K_M 112 instead of 108): threads wait less for each other at the end of each matrix product, and an engine that writes for one request reads Qwen3.5's 6-bit feed-forward matrices as the file has them.
- **Four more models read prompts faster in fast mode on an RTX PRO 4500** (Q4_K_M): Phi-4-mini 7 times as fast, Llama 3.1 8B, Qwen2.5-7B and Qwen3-8B 24 to 44%.  Fast mode's answers can differ from
  earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#one-token-on-blackwell)).
- **On an RTX PRO 4500, dense models write faster after a long prompt in fast mode.**  After 8,192 tokens: Gemma 4 12B 13%, the 31B 7%, Qwen3.8-27B 6%.  Llama, Qwen2.5 and Qwen3 files take the same path.  Fast mode's
  answers can differ from earlier ones there ([docs](docs/GPU-OPS.md#the-12b-on-an-rtx-pro-4500)).
- **gpt-oss-20b reads long prompts 17 to 23% faster in fast mode on an L4, an A10G or an L40S:** 8,192 tokens at 4,171, 6,071 and 15,629 tokens a second.  Beside llama.cpp v1.2.0 at its best that's as fast on an L4, 1% faster on an A10G and 6% on an L40S; before it was 13 to 16% slower.
  Short prompts, writing and exact mode are as before ([docs](docs/GPU-OPS.md#how-a-prompt-is-cut-up)).
- **Nemotron 3.5 Lightning writes faster after long prompts in fast mode:** after 8,192 tokens 77.5 tokens a second on an L4, 135 on an A10G and 191 on an L40S, 10, 20 and 20% more than before and as fast as llama.cpp v1.2.0 at its best
  ([docs](docs/GPU-OPS.md#one-token-after-a-long-prompt-on-sm86-fast-mode)).
- **Qwen4's first prompts on NVIDIA GPUs:** its second file, 11.5 GB of rows that every token needs, is read into memory before the engine says that it's ready, where the computer has room for it.  Where it hasn't, the rows of a chunk are read side by side, and the next chunk's while the GPU works ([docs](docs/GPU-OPS.md#the-tables-rows-on-a-host-with-little-memory)).
- **ARM servers read long prompts faster, above all with Gemma 4 and gpt-oss.** On a Graviton4 with 16 cores, a prompt of 2,048 tokens:
  Gemma 4 26B-A4B 26% faster, gpt-oss-20b 20%, Qwen3-4B 7%, all Q4_K_M or MXFP4, with the same answers
  ([how](aarch64/DESIGN.md#prompt-chunk-attention-in-groups-of-tokens)).
- **Several people at a time with 4-bit files on a CPU, and with mixtures of experts, Qwen3.5 and 3.6, Gemma 4, gpt-oss, Muse Glimmer, Granite 4.0-H and Nemotron.**  The engine answers up to `TIE_SLOTS` of them side by side and
  reads each weight matrix once for all of them.  Before, only 8-bit Qwen3 files had that and all others waited in line.  Qwen4 and Inkling 2 still do ([docs](server/README.md#slots)).
- **Guesses and short prompts cost less on x86-64 servers:** in fast mode the kernels for 4-bit rows (and for compact rows) did the work of 16 tokens for a pass of 2 to 8, and on Intel CPUs with AMX so did the one for 8-bit rows.  Now a pass of 2 takes about 40% of that, and on Intel CPUs with AMX 8-bit rows are read 1.4 to 1.9 times as fast with up to 4 tokens.  Exact mode's answers are the same, bit for bit.
- **CPUs read prompts of Q4_K files faster in fast mode**: Graviton4 7 to 15% (Qwen3-4B and Qwen3.5-4B Q4_K_M), Intel CPUs with AMX 2 to 6% (Qwen3-4B).
- **Short tool calls are written faster:** the engine can guess a call's names and signs from its first token on, on CPUs and on the NVIDIA cards where [guess-ahead](docs/USAGE.md#guess-ahead) is on.
  The answers are the same, byte for byte, on CPUs and in exact mode.  The times of a stream then show that an answer is a call ([docs](docs/SECURITY.md)); `--guess off` ends that.
- **Wrong guesses cost less on Qwen3.5 to 3.8 and Qwen4.**  The CPU engines no longer copy these models' running state behind each guess and back after a wrong one: the state stays as it is behind the last token that is certain, and what the right guesses change is applied in the next pass.  Longer chains of guesses never make a pass run again now ([docs](docs/USAGE.md#guess-ahead)).
- **Guess-ahead helps several requests at once on CPUs, for Qwen3.5, 3.6 and 3.8, too:** each request that writes gets guesses from its own text and from the model's own guessing layer, where
  its file has one.  Until now these models guessed for one request at a time.  The answers are the same, byte for byte, and
  a request's guesses never touch another's ([docs](docs/USAGE.md#guess-ahead)).
- **CPUs: a model's own guessing layer stops where it isn't sure.**  It says how sure it is of each guess, each text shows how often that is right, and a pass checks as many of its guesses as pay.  The answers are the same, byte for byte ([docs](docs/USAGE.md#the-models-own-guessing-layer)).
- **On NVIDIA and AMD GPUs in fast mode a chat's next message is read from where the two prompts part,** to a multiple of 128 tokens, however short the chat is.  Before, only whole chunks of up to 2,048 tokens counted, so a chat or
  a tool call shorter than that was read whole each time ([docs](server/README.md#the-next-message-of-a-chat)).  In exact mode it was so already.
- **With a `prompt_cache_key` a chat's second message is read from where the first one ended,** and so is every one after it, however short they are.  Send the same key with each message of a chat and another key for each chat.  Before, a chat gained from about its fourth message on, and without a key it still does.  It works on CPUs (with Inkling 2 only in exact mode), and on NVIDIA and AMD GPUs in exact mode.
  In the CPU containers another question about the same document gains too, if the document is a message of its own.  The answers are the same, byte for byte ([docs](server/README.md#the-next-message-of-a-chat)).
- **With a `prompt_cache_key`, NVIDIA and AMD GPUs in exact mode go on from the end of an earlier message, too,** as CPUs do: another question about the same document reads the document only once, if that is a message of its own.
  Which part of a kept prompt may be used is one rule for all engines now ([docs](server/README.md#the-next-message-of-a-chat)).
- **A chat of more than 65,536 tokens on an NVIDIA GPU is kept whole between its messages.** Until now the next message read everything behind the first 65,536 tokens again. The answers are the same.
- On a Mac's GPU, writing is 5 to 9% faster in fast mode: fewer launches wait for the one before them (gpt-oss-20b, Qwen3.5-35B-A3B, Gemma 4 E4B and Qwen3-4B, one run each).
- **On a Mac's GPU, prompts of 512 tokens are read 8 to 13% faster in fast mode** (Qwen3-4B, Qwen3.5-35B-A3B, Gemma 4 E4B, gpt-oss-20b), with the same bits, and Qwen3-4B writes 6% faster behind
  a prompt of 8,000 tokens ([docs](docs/METAL.md#dec-30-32-weights-at-a-time-k-and-v-read-once)).
- **Wrong guesses cost less on Nemotron and Granite 4.0-H, too.**  The CPU engines no longer copy these models' running state behind each guess, and a pass never runs again, however many guesses it had.  With several slots, guess-ahead takes less memory: room for less than two more states, where it was up to twelve ([docs](docs/USAGE.md#guess-ahead)).
- x86-64 with AVX-512 VNNI: a pass of two to eight tokens (guesses, or a few requests at a time) through 8-bit matrices no longer takes as long as one of sixteen.
- **Qwen3.5-9B for several people on an A10G and an L4:** 132 tokens a second for two people on an A10G, 168 for eight on an L4 ([docs](docs/GPU-OPS.md)).
- **Fast mode reads the matrices of Qwen3.5's and 3.8's files once for all people who write at the same time.**  For eight people Qwen3.5-4B writes 272 tokens a second in all on an L4, 428 on an A10G and 740 on an L40S; for one 75, 133 and 196
  ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **The NVIDIA container answers two to four people at once faster on an L4:** with two, Qwen3-4B writes 5% more tokens a second in all and gpt-oss-20b 6%; with four 2 to 4%.  Answers in exact mode stay the same
  ([docs](docs/GPU-OPS.md#where-a-passs-time-goes)).
- **Qwen3.6-35B-A3B and Qwen4-35B-A3B read prompts faster on a DGX Spark,** in fast mode by 6 and 4% at 512 tokens and by 11 and 3% at 1,700.  In fast mode Qwen3.6 also keeps 816 MiB of rows that it would otherwise make anew for each prompt, where the memory is free; that alone was 4% at 512.  Exact mode's answers stay the same.  The engine for the Spark isn't released yet ([docs](gpu/arm64/README.md)).
- **A model on several machines writes a quarter to half faster,** as its engine leaves one CPU to the server that connects the machines, from 4 CPUs on.  `TIE_THREADS` still sets the number ([docs](docs/MODELS.md#one-model-on-several-machines)).
- **Long prompts for Qwen4 on x86-64.**  From position 2,050 on the engine read them one token at a time.  It reads them in chunks now, as before that position: 8,192 tokens at 311 tokens/s instead of 36 on 16 cores of an EPYC 9R45 ([how](docs/QWEN4.md#how-the-x86-engine-runs-it)).
- **Prompts for Gemma 4 on x86-64** with AVX-512: its heads of 256 and 512 had no fast attention for a prompt's tokens together, and now they do.
- **Qwen3.5, Qwen3.6 and Qwen3.8 in 4 to 6 bits on AMD CPUs.**  In fast mode their Q4_K, Q5_K, Q6_K, IQ4_XS and IQ4_NL matrices stay in the bits that the file has, where most became 8-bit rows before.  Qwen3.8-27B (UD-Q4_K_M) writes 6.5 tokens/s instead of 4.1 and reads 120 instead of 75, on 16 cores of an EPYC 9R45 ([how](docs/MODELS.md#compact-rows)).
- **Prompts on x86-64, every model, in the server.**  A prompt goes through the engine in pieces of 128 tokens; behind each one the engine computed the next token's probabilities, which nobody reads before the last piece, and ran the last layer to its end.  With Qwen3.5 to Qwen4 it also read each piece's last token by itself.  The answers are the same, but in `--fast-native` with Qwen3.5 to Qwen4, whose last token now has the same arithmetic as the others.

**Fixed**
- **Qwen2.5 no longer stops an NVIDIA Blackwell card.**  In fast mode an RTX PRO 4500 stopped at the first token that it wrote, and the engine said that the GPU gave no answer.  Every model with biases on q, k and v
  and heads of 128 values took that path there.  The A10G, the L4 and the L40S weren't affected.
- On a Mac's GPU, Qwen3.6's files start in fast mode, and models with a feed-forward of more than 16,384 values (Qwen3-14B and 32B, Qwen3.5-27B, Qwen3.6-27B, Qwen3.8-27B) in exact mode.  They were refused.
- A damaged model file with an infinity or a NaN in front of a sigmoid gate ends every answer with an error, as other damage does.  Before, it could answer, and differently on x86-64 and ARM64 (Muse Glimmer, Inkling 2, Qwen3.5 to 3.8, Qwen4).
- On a Mac's GPU, a file whose sizes no kernel takes is refused when the engine starts.  Before, some were refused only at the first request, and the engine ended with it.
- On a Mac's GPU, files whose template keeps the thoughts of earlier answers (Qwen3.8, Ornith 1.5) are asked in that template.  They were asked in Qwen3.5's.
- The no-OS image for x86-64 named a level of effort in the receipts of Ornith 1.5, which has none, so `tie replay` refused them.
- The no-OS image for ARM64 wrote nonsense with Nemotron 3.5 Lightning's Q4_0 file, on every CPU with i8mm (Graviton3 and later, Axion).  It read the file's experts in one order and calculated with them in another.  From v0.8.7 on; the containers and the images for x86-64 were right.
- On Google Cloud (`google-vtpm`), hard stops lock the TPM too.  Google's key is made so that this can't be avoided; the server ends the lock when it starts ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- **The `docker run` for Google Cloud's machines with an NVIDIA GPU (`ATTEST_PLATFORM=google-vtpm`) works.**  The one in the docs didn't start with current Docker, because it put the boot log in a place that a container doesn't have ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- `TIE_ATTEST=1` on a machine with AMD SEV-SNP or Intel TDX says which device the container wasn't given.  It named the TPM.
- The NVIDIA container says so when a GPU is in confidential mode, which it can't use.  Before, it gave only a number.
- **Nemotron 3 Nano 4B in fast mode on NVIDIA GPUs: the engine could end in the middle of an answer** (since v0.9.0).  The container then starts it again, but that answer was lost.  Exact mode wasn't affected.
- **On a GPU, a Qwen4 file without one of its n-gram or indexer tensors is refused at the start,** as on a CPU.  Without `ple_key` the engine
  left the whole n-gram part out and answered with other words; without one of the four `indexer` tensors it started with a short context.
- **Qwen2.5 no longer stops an NVIDIA Blackwell card.**  In fast mode an RTX PRO 4500 stopped at the first token that it wrote, and the engine said that the GPU gave no answer.  Every model with biases on q, k and v
  and heads of 128 values took that path there.  The A10G, the L4 and the L40S weren't affected.
- On a Mac's GPU, Qwen3.6's files start in fast mode, and models with a feed-forward of more than 16,384 values (Qwen3-14B and 32B, Qwen3.5-27B, Qwen3.6-27B, Qwen3.8-27B) in exact mode.  They were refused.
- On a Mac's GPU, a file whose sizes no kernel takes is refused when the engine starts.  Before, some were refused only at the first request, and the engine ended with it.
- On a Mac's GPU, files whose template keeps the thoughts of earlier answers (Qwen3.8, Ornith 1.5) are asked in that template.  They were asked in Qwen3.5's.
- The no-OS image for x86-64 named a level of effort in the receipts of Ornith 1.5, which has none, so `tie replay` refused them.
- The no-OS image for ARM64 wrote nonsense with Nemotron 3.5 Lightning's Q4_0 file, on every CPU with i8mm (Graviton3 and later, Axion).  It read the file's experts in one order and calculated with them in another.  From v0.8.7 on; the containers and the images for x86-64 were right.
- On Google Cloud (`google-vtpm`), hard stops lock the TPM too.  Google's key is made so that this can't be avoided; the server ends the lock when it starts ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- **The `docker run` for Google Cloud's machines with an NVIDIA GPU (`TIE_ATTEST_PLATFORM=google-vtpm`) works.**  The one in the docs didn't start with current Docker, because it put the boot log in a place that a container doesn't have ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- `TIE_ATTEST=1` on a machine with AMD SEV-SNP or Intel TDX says which device the container wasn't given.  It named the TPM.
- The NVIDIA container says so when a GPU is in confidential mode, which it can't use.  Before, it gave only a number.
- **Nemotron 3 Nano 4B in fast mode on NVIDIA GPUs: the engine could end in the middle of an answer**.  Now it doesn't.
- **On a GPU, a Qwen4 file without one of its n-gram or indexer tensors is refused at the start,** as on a CPU.  Without `ple_key` the engine
  left the whole n-gram part out and answered with other words; without one of the four `indexer` tensors it started with a short context.
- **A GPU container says when a setting does nothing:** guess-ahead (`--guess`), `TIE_DRAFT`, `TIE_KEEP_MB` and a table of n-gram rows (`TIE_PLE_PATH`) where the GPU's engine or the model has no use for them.  They were taken without a word.
- **AMD Radeon PRO V710: an engine that starts empties the part of the card's memory that its queues answer in,** so nothing that an engine before it left there counts as an answer.
- While its engine loads, the server's `/v1/models` leaves out `context_length`, `max_model_len` and `tool_format`, which only the engine knows.  Before, it said 0 tokens.
- **Several CPU engines on one x86-64 machine no longer sit on the same CPUs.**  An engine with fewer threads than the machine has CPUs, also one in a container with `--cpus`, bound each thread to
  one CPU, and every engine chose the same ones: the others stayed idle.  Now the threads go where there is room.  Qwen3-4B (Q4_K_M), tokens a second of all engines together, on a c8i.24xlarge (Intel, 48 cores)
  and an m7a.4xlarge (AMD, 16 cores):
  | | before | now |
  |---|---|---|
  | Intel, two engines with 24 threads each | 40 | 95 |
  | Intel, four with 12 | 34 | 92 |
  | Intel, two with 48 | 58 | 93 |
  | AMD, four with 2, beside 8 programs that compute all the time | 15 | 27 |
  Two containers with `--cpus=4` on that AMD machine: 19 before, 27 now.  One engine alone on an idle machine writes up to 1% slower.  On ARM64 the engine bound nothing.
- **`TIE_WORKERS=N` in a container with `--cpus` binds its engines to no CPUs any more**, on both processors: every such container of the machine chose the first ones.
- **Blackwell:** a Gemma 4 mixture whose number of experts is no multiple of 16 started, and each prompt of more than eight tokens ended in an error.
- **Blackwell, fast mode:** Gemma 4 26B-A4B with Q4_K matrices (a Q4_K_M file) started, and each prompt of two tokens or more ended in an error.
- **Blackwell and Hopper, exact mode:** the same with Qwen4 files that have Q4_K matrices of other than 64 k rows.
- NVIDIA and AMD containers start in exact mode when the engine has no fast mode for the model on that GPU and nobody asked for a mode, and say so.  Before, they ended, for example with Unsloth's Qwen4-35B-A3B Q4_K_M.  If neither mode starts, both reasons are in the log.
- **On a GeForce RTX 4080 SUPER, an RTX 3080 Ti or an RTX 5070 the NVIDIA engine no longer says that a model was tested on that card, and no longer takes the settings of an A10G or a DGX Spark.**  It knew a card by its number of shader
  units, which these share with those.  Now it's the chip, the shader units and, where two cards share both, the memory ([docs](docs/GPU-OPS.md#which-card-this-is)).
- **Qwen4-35B-A3B no longer waits for the disk at every token of a prompt in the NVIDIA container.**  Where the computer has too little memory for the model's second file, an L40S read a first prompt of 2,048 tokens at 254 tokens a second; now it's 4,927.  Exact mode's bytes stay the same
  ([docs](docs/GPU-OPS.md#the-tables-rows-on-a-host-with-little-memory)).
- **The image for an NVIDIA GPU in confidential mode could stop while it loaded its model** (in no release yet).  The card's security engine sometimes stopped while the card raised its clocks.  The engine has them raised before the card's first work now, and keeps them there ([what we saw](docs/GPU-CC.md#a-hang-at-the-first-load)).
- **NVIDIA: a copy that the GPU never finishes ends the engine after 30 seconds, and the server starts it again.** Before, the engine waited for ever, and with it every request.
- An image built for one model says, as the full one does, that fast mode is switched off for a model that no card has run, instead of that the GPU lacks a kernel.
- A request for its prompt alone (max_tokens 0) on a GPU is answered with an error when the prompt could not be read, with one request at a time as with several.
- Qwen4 with drafting on: a decode graph that could not be recorded on the way is not run half made.
- An image that downloads its model refuses to start if another file in its settings (the PLE table, a draft model, a TLS key) has a name that the download writes, such as `TIE_MODEL_PATH.part`: it would have been overwritten.  A part that is also another file (a hard link) is refused, too.
- `/metrics` no longer says `verified` for a model without a check file when the draft model is the same file.
- NVIDIA, fast mode: the sum over a mixture's experts always ends with the last one.  No kernel reads a register or a flag before it is there, and a check of every kernel for NVIDIA cards holds that ([docs](docs/GPU-OPS.md#reads-that-come-too-early)).
- `/v1/embeddings` refuses `null` in a list of token ids or texts.  The server took it for the token 0, or for a text without a word; a no-OS image
  refused it before.
- NVIDIA RTX PRO 4500: several requests at a time with a dense Qwen3.5, 3.8 or Ornith file in fast mode read each matrix once for all of them again; an 8-bit tile for a prompt's 128 tokens had taken their place.
- **Scores that are all the same number are an error, not token 0** (both CPU engines and the Mac's): that is what a pass leaves that computed nothing or lost its numbers on the way.  The request ends with "the model's output is not finite", as it does for an infinity or a NaN.
- An adapter, a draft model, the image part of a model, one of several files, or an architecture that TIE doesn't run is called that by the GPU engines, the Mac's engine and `tie check` too, in the CPU engines' words.  Before, they said that a tensor or a key was missing, or that no program was there for it.
- A Qwen4 file that lacks one of its keys is told which one.  Before, the engines said that its hyper-connection, indexer or PLE keys weren't there, even if they were.
- Qwen4 files whose `ple_conv1d`, router or shared expert's gate is BF16 were refused: more than half of the Qwen4 files on Hugging Face that we looked at.  So were tensors whose shape ends in dimensions of 1.
- Qwen3.5 to 3.8 files of newer converters, with `attn_qkv_gate` and `ssm_beta_alpha`, start; so do Nemotron 3.5 files with a layer for drafts (bartowski's), Unsloth's Phi-4-mini, and Inkling 2 files whose control matrices aren't F32.
- A refused GGUF file is refused for what it is: an adapter, a draft model, the image part of a model, one of several files, an architecture that TIE doesn't run.  Before, such files were said to lack some tensor or key.
- CPU engines: a step of speculative decoding behind another request was answered from the sequence before that request; it is refused, as the protocol says.
- `tie start google` with an image without an operating system: the machine's disk has 10 GB, or the image's size if that is more.  Google made no `g4-standard-48` from an image smaller than 4 GB.
- Google Cloud with a GPU in confidential mode: a machine whose virtual TPM has Google's certificate only some time after its start gives evidence as soon as it's there.  An image without an operating system says "ask again" until then, the server waits up to a minute at its start, and `tie verify` asks again for half a minute.
- A Gemma 4 file with an LM head of its own (`output.weight`) is refused by every engine, with the same line.  Before, x86-64, NVIDIA and the Mac left the head out without a word and ARM64 used it, so the engines gave different answers.  The published models have none.
- A refused GGUF file with more than 8 MB of metadata says why (x86-64).
- Qwen4 files whose indexer has a row for 255 tokens or more are refused; they ran as if it were 255.
- **The x86-64 engine ended when guesses of Qwen4 crossed position `top_k` + 3** (2,051 with Qwen4-35B-A3B): tokens before it read every cell, those behind it what the indexer picks, and one pass can't do both.  A pass with guesses ends in front of that position now.
- **The test engine for a GPU in confidential mode (`scripts/gpu/cc.sh`, in no release) could stop while it loaded a model.**  Two of its channels shared the places for their answers, and one overwrote the other's after some hundred MB.
- On an H100 or H200 the NVIDIA container said that no card had run TIE's kernels for it.  One has, on December 29.  They are still under test, and it says that now.
- x86-64: a Qwen3.5, 3.6 or 3.8 file with a guessing layer (MTP block) writes as fast as one without it where nothing is guessed, with many requests at a time for example.  Its weights moved the model's own to places that cost an AMD EPYC (Zen 5) 1.6%.
- ARM64 engine: a step of speculative decoding that brings drafts for Gemma 4, gpt-oss or Muse Glimmer ended the engine. TIE's server sends none for these models. A token is read at a time now, as on x86-64.
- **An answer can be as long as the context.**  `max_tokens` could be 8,192 at most, in the containers, on Macs and in the images without an operating system, whatever the context; more was a 400.
- **A conversation can have as many messages as fit.**  The server and the images refused more than 256, and the engine more than 4,096 pieces of a prompt.
- Functions and their calls may have as many JSON values as the context has tokens, and so may the messages' contents; the limit was 32,768 whatever the context, and it still is with a smaller one.
- A JSON schema, or a function's parameters, may have 131,072 bytes instead of 16,384.
- **Embeddings and reranking don't refuse a list because its texts are longer than the context together.**  They're read in more than one go then, in the containers and in the images; only a text that's too long by itself is refused.
- A graphics card's own reader of prompts cut a text of more than 65,536 bytes without a word; it refuses it now.
- `--chat` takes a line as long as a request; it refused one of more than 65,535 bytes.
- Gemma 4 and gpt-oss files wider than 8,192 gave other answers in exact mode on CPUs with AVX-512 VNNI than elsewhere.  No published model is that wide.
- A Gemma 4 file with per-layer embeddings and experts together is refused with a line: the engines ran it wrongly.
- Inkling 2 files with heads wider than the model gave wrong answers on CPUs: a part of each head's values became 0.  No published model is like that.
- A model file is the same model for every engine: a key that is almost `general.alignment` changes nothing any more, and a Qwen4 table that is there twice is refused.
- ARM64: a table whose rows are larger than 8 MiB is refused, where loading never ended.
- **Phi-4-mini takes texts of more than 4,096 tokens** on CPUs, NVIDIA's cards from the 30 series on and a Mac's GPU, without any setting: its context was cut to 4,096, whatever you asked for.  A longer text uses the model's factors for long texts, as Microsoft's own code does; texts of up to 4,096 tokens have the same answers as before, whatever the context.  When a chat grows past 4,096 tokens, it is read once more from its beginning.
- **A long message is refused only when it has more tokens than the context.**  With Gemma 4 and Mistral v0.3, on every CPU and GPU and in the images without an operating system, one message of more than 32,768 bytes was refused as too long
  (`context_length_exceeded`), whatever the context.  With the other models that happened to a single word of more than 131,072 letters.  Now there is room for all that a request can hold.
- **ARM64 CPUs, Phi-4-mini with several requests at a time: a text that grows past 4,096 tokens keeps its right answer.**  Its text was read again in buffers that two rows shared, so the tokens after that were wrong, and others each time.
- On a Mac's GPU, a file with IQ3_XXS or Q2_0 matrices started and gave wrong answers or none.
- On a Mac's GPU, fast mode reads a mixture whose experts have gate and up matrices of two types.  Such a file ended with an error.
- On a Mac's GPU, a server with `TIE_DRAFT_MODEL_PATH` stops at its start and says that the GPU engine takes no draft model.  It started and answered every request with a 500.
- On a Mac's GPU, a context longer than 65,536 tokens runs when it is asked for (`TIE_CTX_LEN=131072`, `-c`), up to the model's own; it was cut to 65,536 without a word ([docs](docs/METAL.md#what-is-left)).
- **On a Mac's GPU, a prompt with a result in it that isn't finite ends in an error, in every row of it.** Before, only the logits were looked at, so a number that went wrong in another row
  of the prompt could change the answer without a word, and logits that were all the same number gave token 0.  Nothing of such a request is kept, and the engine then reads a prompt that is
  known to be sound: if that goes wrong too, it is started again ([docs](docs/METAL.md#results-that-are-not-finite)).
- On a Mac's GPU, a model file with a tensor that begins at no multiple of 16 bytes is refused, as on NVIDIA's and AMD's.
- **The memory that a model is said to need counts each request that runs at once with its running state and its scores.** A server with `TIE_SLOTS` 4 and Qwen3.5, Qwen3.6, Granite 4.0-H or Nemotron started where the memory wasn't enough, and was ended later. On ARM64 `--slots` above 16 counted for more than the 16 that run.
- **Images without an operating system: the model that runs is the one that was compared with its check file, byte for byte.**  A place that is read twice is compared twice now; a disk that gave something else the second time could change the model unnoticed.  The GPU images on AWS keep the checks of a Qwen4 model and its table apart ([docs](docs/BAREMETAL.md#the-model-check)).
- **Qwen4's table of n-gram rows** is read from the disk row by row, whatever the disk's read-ahead: a large one made writing several times slower.
- What a model is said to need, and the context that `-c auto` takes, count the copies of a running state that guess-ahead keeps and what a guessing layer has beside its weights (Qwen3.5 to 3.8 on CPUs).
- **GPU engines: a model file whose longer prompts had no kernel started, and then ended each of them with an error.**  Each size of a prompt's chunk at which the kernels change is looked at before the engine is ready now.  Prompts are read in chunks that have their kernels, and a file for which there are none is refused at the start ([docs](docs/GPU-OPS.md)).
- **Qwen4 on NVIDIA's cards, exact mode, past 2,048 tokens: a kernel read up to 63 cells behind the keys of the attention's index** where the context isn't a multiple of 256.  What it read there was never used.
- **An image without an operating system starts in whatever context you ask for, if its memory allows it at all:** with `ctx=N` and memory that was just enough for the engine, the start could end behind it with `no memory for the HTTP server`, although it would have worked with a little less for the engine.  Now the server's memory is set aside before the engine takes its own, on x86-64 and ARM64, and where there really is too little the console says how much is needed and how much is there.
- **A mixture with unusual widths starts on an NVIDIA or AMD GPU, with a context that fits:** the engine kept a round number of megabytes free for the Qwen3 MoE, Qwen3.5 and Qwen4 families, whatever the file's widths, so a file with much wider experts could run out of GPU memory at the end of its start.  Now it reckons that room from the file, on Blackwell also what its 8-bit rows take.
- **`-c N` with less memory than N tokens take is lowered to what fits, for Gemma 4 too, and with a prompt's scratch counted:** on x86-64 and ARM64 Gemma 4 took any N as it was, and the other models counted the KV cache alone, so the kernel could end the engine in the middle of a long request.  A model that runs one request at a time is counted with one cache, not with one for each slot, and gets more tokens where memory is short.
- **Mac: exact mode reads the experts of a Gemma 4 mixture that has them in Q4_K as the CPU engines do.** It had made 8-bit rows of the second matrices, so its answers were others. No published file has them so.
- **DGX Spark: exact mode reads q and k as 8-bit rows where a Gemma 4 layer has them in two types**, as the other engines do. No published file has them so.
- **Nemotron 3.5 Lightning and Nemotron-H files with a layer for drafts on GPUs**: that layer was run as one more of the model's own (NVIDIA, DGX Spark, Mac). It is left out now, as on the CPUs.
- ARM64 images without an operating system say so when the firmware gives no ACPI tables, and give the machine back to it.  They were silent for ever.
- Images without an operating system find a firmware table that has an empty one of the same name in front of it.
- x86-64 images without an operating system find a network card or a GPU in any PCI segment, not only in the first one, as ARM64 images did.
- **Fast mode on an NVIDIA A10G, L4, L40S or RTX PRO 4500 could answer from a prompt that it had not read right**: a row of the prompt that came out infinite or as no number was taken for a row of zeros, and the answer went on from there.  Such a request now ends with `output_not_finite`, and nothing of it is kept for the next prompt.  Both modes.
- **Qwen3.5 on a Blackwell card in confidential mode, in an image without an operating system:** each token's position reaches the card.  From the
  third token on the image had computed with an earlier position, and its answers were other words, in exact mode too.  No release has
  this image yet; one that you made with `tie build` for Qwen3.5 was affected, one for Qwen3-4B wasn't.
- `tie build` gives up a download that brings nothing for two minutes, and refuses a model file whose server doesn't say how large it is, or
  for which there is no room.
- The server's own download (`TIE_MODEL_URL`) needs `TIE_MODEL_SIZE` when the file's host doesn't say how large the file is, and looks for room before
  it writes when only the host has said so.
- **On a machine that can have more than 1,024 CPUs the x86-64 engine uses all that it may.**  Linux doesn't answer a question for a thread's CPUs that has room for fewer than it can have.  The engine took that for one CPU and ran one thread, and the server's `TIE_WORKERS` bound its engines to none.  Both have room for 8,192 now, as the ARM64 engine had.
- GPU engines: whatever a card wrote is read behind the word that says it's done, in one place for every card. On the Radeon PRO V710, whose results lie in memory that the CPU may read ahead of its turn, the look at a prompt's rows didn't wait for that.
- **An error of a download shows no signature.** When storage behind Hugging Face, a registry or `TIE_MODEL_URL` can't be reached, the error of the server, of `tie build --row` and of `tie` names the address without its login and its query.
- **A model file's name can't run a command through `make`.** `make` refuses a name with `$`, quotes, `;` or another such character in the variables that name models, files and images.
- **The ARMv8.0 kernels assemble with clang 18 too**, the one of Ubuntu 24.04.
- GPU engines: a Qwen3.5 or Qwen3.6 file that upstream's own model engine serves (one whose shape no graph program takes) starts again: that engine wrote three functions more into a table than its host had room for.
- The CPU engines and the Mac's: a request without a seed draws from the engine's own seed (`--seed`, else 42), and no longer from where the request before it had stopped. TIE's server sends a seed with every request.
- **GPU engines: a kernel gets only the sizes that it was made for.**  Some conditions in the kernel tables of the NVIDIA engines let more through: rows of a width that isn't a multiple of 256, heads of another width than 128, a gpt-oss file without its router's bias.  Such a file is refused at the start now, or takes another kernel ([docs](docs/GPU-OPS.md)).
- **ARM64: Q6_K embeddings in the image without an operating system** were read from a wrong table entry with some kernel choices, and the start ended with "the model's output is not finite".
- The two CPU engines lower a context to the same length where memory is short: x86-64 left a few kilobytes of a prompt's working memory out of the sum.  `--help` is the same text on both again, and says what `--fast` reads on ARM64.
- **GPU: an answer that the card never wrote ends its request with an error** (NVIDIA, AMD and the DGX Spark). Before, the token of the step before could stand in for it, and a look at a prompt's rows that didn't run read as a good one.
- **Several NVIDIA containers on a machine with several GPUs no longer all take the first one.**  With `--gpus all` each takes the GPU with the most memory free that no other engine of TIE's has, and says which.  With one GPU nothing changes.  AMD's container goes on to the next GPU when another program has the first; before, it didn't start.
- **An engine says when `--ple` (`TIE_PLE_PATH`) does nothing:** beside a model without a table of n-gram rows the file was taken without a word.
- x86-64 engine with several slots: a POINT request with tokens behind its last mark, or a last group without a mark, is refused, as it is with one slot and on ARM64. TIE's server sends none.
- The documents say what the programs do: SmolLM2 and Granite 3.x run on x86-64 too, the released bare-metal images have HTTPS, and a Mac's GPU answers with a JSON Schema.
- **DGX Spark: a prompt is read in pieces that the GPU has kernels for,** and a model file for which there are none is refused at its start, as on the other NVIDIA cards ([docs](docs/GPU-OPS.md)).
- **Qwen3.5 and 3.8 files in Q4_K_S on NVIDIA GPUs (L4, A10G, L40S)**: in fast mode, prompts of some lengths (from 129 tokens on, by model and card) read the first layers' Q5_K matrices as Q4_K, which made the answers worse.  Exact mode and other files weren't affected.
- Fast mode on a Blackwell card other than an RTX PRO 4500: a mixture's experts with Q5_K down matrices, as in Qwen3.6-35B-A3B's UD-Q4_K_M file, went to a kernel for Q8_0 rows.  No such card started such a file by itself.
- NVIDIA GPUs: Qwen4 files whose delta rule has a number of value heads that is no power of two (10, 12) are read right, in exact and in fast mode.
- **A wait ends when it says so.** `tie build --ami` and `tie verify` counted their pauses, and not the time that AWS, a registry or a server took to answer: an hour could become several. They go by the clock now.
- NVIDIA GPUs, fast mode: the products of a written token with Q4_K and Q5_K matrices took the sum of an activation block from before its rounding, so they were off by several times what the rounding takes. Qwen3-8B in Q4_K_M writes 1.8 times nearer to the unrounded model, at the same speed. Prompts and exact mode never had it.
- `tie replay --engine` takes another port when the one that it chose is taken by the time its server starts, as it can be with two replays at once.  Before, it ended with "try again".
- **A model file that has a tensor twice is refused by the GPU engines, too** (NVIDIA, AMD, Mac, and the images without an operating system).  They read one of the two and said nothing; the CPU engines and `tie check` refused such a file already.
- **On a Mac's GPU, exact mode takes numbers below 2^-126 in a model file as they are.**  The GPU itself takes them for 0, and only results that small were looked at, so a mixture of experts whose router has such weights or biases could give another answer than the CPUs ([docs](docs/METAL.md#subnormals)).
- On a Mac's GPU, a Qwen4 model whose table of n-gram rows is in both of its files is refused: the CPU engines would have read the other one.
- The ARM64 image without an operating system takes `prompt_date`, and the reasoning effort that its prompt has anyway, as the x86-64 one does, so `tie replay` works on it for gpt-oss and Muse Glimmer.  It answered a request with `prompt_date` for today without a word.
- Images without an operating system: a serial port that takes no more characters no longer stops the machine (ARM64), or holds it up for each one (x86-64); `port=` in `LLM.CFG` has to be 1 to 65535, where 65616 meant 80 without a word; a very large `stop_ms=` isn't a short one.
- x86-64 images without an operating system: a core that needs longer than 200 ms to start no longer brings the machine down; no start signal goes to an APIC id that the mode can't name (it reached the boot core); a memory map with a range past the last address can't make the image write outside of its page tables.
- ARM64 images without an operating system could read a network card's or Azure's network packet a moment before the CPU saw it whole.
- An image without an operating system closed the connection without an answer when a model wrote more than 512 KiB of text.  Now the client gets the same error.
- x86-64 images without an operating system start under firmware that leaves the processor in 5-level paging.  Only the image for confidential VMs did; the others stopped without a word.
- An image without an operating system that finds a second part of its model but can't open it no longer takes it for a model of one part.
- ARM64 images without an operating system: a restart that somebody asks for (the power button's twin, `POST /v1/internal/reboot`, Azure) cuts every device off from memory first, as the watchdog's restart did already.
- On Azure every image without an operating system goes on hearing stop requests when the host takes the channel for them back and offers it again.  Only the image for confidential VMs did, and after about 25 times it had no room left for another.
- An ARM64 image without an operating system says so and doesn't start when the firmware hasn't set the rate of the processor's clock: no time limit would ever have ended.
- **An image without an operating system whose engine has ended starts again.**  It stayed up, said `ready` and answered every request with an error for ever.  Now `/readyz` answers 503 and the machine restarts, at most three times in a row.
- The no-OS GPU images: after the third restart in a row for a lost GPU the console says once that there will be no further one, not ten times a second.
- **After a result that isn't finite the CPU engines look whether they still compute.**  Such a request ends with an error, as before.  Then the engine reads a known prompt, once a minute at most; if that has no finite result either, its memory is damaged, and it ends in place of answering on.  It is started again, reads the known prompt before anything else, and stays off with a line in the log if that is wrong, too.  An image without an operating system restarts the machine for it.
- An image without an operating system no longer cuts off a client that reads its answer as fast as it comes, because the steps of other requests take long.  The time of the steps counted as the client's, against the 10 seconds that it may leave its answer lying, the 30 for its request and the 10 after the end.  When such a time is over, the console now says which.
- **An engine of an image without an operating system that ends on another thread than its first ends in good order.**  With a damaged table of n-gram rows (DeepSeek V4.1) the server went on on the core of whichever thread had seen it, or on several at once.  Now the machine restarts as after every other end, and the console has the reason as a whole line.
- An image without an operating system gives a client on a slow line its whole answer.  It cut one off that had left data lying for 10 seconds in all, so a long answer on a line of 100 kB a second never arrived.  A client that takes 16 KiB a second now keeps its connection while there is room for others, as with the server.
- A function without `strict` whose schema has errors many levels inside each other was refused.  Now it's offered, and its notes say what was left out, as for one error.
- `tie start aws` beside a running server of the same name no longer lists that server's disk as one without a machine.
- The programs that convert a model read its files from one opening each, so header, weights and tokenizer are always of the same file.
- **The log line of `/v1/embeddings`, `/v1/rerank` and `/v1/systemone` says why a request was refused, how long it waited and how long its prompt was**, as that of a chat does.  They had only the status.
- **`asmllm_requests_total` counts every answer that is an error:** wrong tokens and methods, unknown paths, missing certificates and failures that no route expected were left out.
- An error about a prompt names the field that the request had: `input` in `/v1/decide`, where it said `messages`.  In a stream an error has `param`, too.  The images without an operating system say the same.
- A stream whose receipt can't be made says so; the receipt was just missing.
- When the server fails in the middle of an answer, the connection is cut.  The answer ended like a whole one.
- `/v1/systemone` answers 422 to a request that is too long for the engine, where it said 500 engine_error.
- `POST /v1/models` and the like are answered 405 with `Allow`, not 404.  `/v1/embeddings` refuses `dimensions` that the model has not before the engine works, once an answer has shown how many it has.
- What an engine writes to its log is read to its end, a line of more than 64 KiB too, which is cut in the server's log.  After such a line the reason of a refusal was lost, and the engine's next line failed.
- A model in several files that is refused gets the reason that the joined file would get, such as a tensor that is missing.  Before, the engines said of a Qwen4 or DeepSeek V4.1 model whose table is one of the files that they had been given only one of them.
- `tie build` names a checkout's files as changed where git can't say whether they are, and says it when a registry's login is there and can't be read, instead of asking without one.
- `tie start` lets nobody in when the answer to "what is this computer's address" breaks off in the middle.
- `--dump-logits` ends with an error if its file can't be written; it went on without a word.
- Images without an operating system: a model, a part of one, a PLE table or a check file that is on the disk and can't be read is named so, not as missing; and a file's length is never taken from a firmware call that failed.
- They say on the console when PCI devices or a card's interrupts are left out for want of memory.
- A GPU given to a container through VFIO is looked for only among devices whose vendor could be read.
- NVIDIA: where a model has no kernels for as many requests at a time as `TIE_SLOTS` asks for, those that are left get the whole context.  It stayed as short as if all of them ran.
- **The DGX Spark's test jobs could say RIGHT, or start, when they knew nothing:** without its recorded files a job counted as passed, and when NVIDIA's library gave no answer the GPU counted as free.  Both are said now, and nothing starts.
- The ARM64 engine for NVIDIA GPUs counts all the memory that a context takes before it says how long the context is.  It left out the rotary tables, the buffers for a piece of a prompt and the experts' scratch, and took them from the 8 GiB that a DGX Spark needs for itself.
- The ARM64 engine for NVIDIA GPUs gives the CPU engines' bytes in exact mode for a Gemma 4 file whose embedding is in Q4_K, as Gemma 4 12B's.  It read a token's row through 8 bits, where every other engine takes the file's own values.
- **A model over several machines (`--split`), on x86-64 with several requests at once:** a machine that was given another prompt is found out before an answer goes out, as with one request.
- **A model over several machines:** when one of them gets no more memory while it runs, all end at once with a line, and the server starts them again.  Before, they waited for each other until `--split-wait` (two minutes).
- When TIE refuses a model file on a GPU that has not run its kind, the message no longer names a switch that a container does not take.
- **tieops, the test program**: a prompt or token whose pass could not run ends it with exit status 1 and a line, where it went on and wrote logits that nothing had computed.
- **A long text that isn't UTF-8 no longer ends the engine** with SentencePiece vocabularies (Gemma 4, Mistral), on both processors: it is refused as too long.  TIE's servers never hand such a text on;
  a program that talks to the engine by itself could.
- **A call after a sentence is a call.**  Phi-4, Llama 3.0 to 3.3, Granite 3.0 and 3.1, SmolLM2 and the R1 distills begin a call with ordinary text, and TIE saw it only at the very start of an answer.  When the model wrote a sentence first, the call came back as text.  Now every line may begin one ([docs](docs/TOOLS.md)).
- **Earlier answers' `reasoning_content` reaches models that keep it** (Qwen3.8, Ornith, Qwen4) in requests without functions too.
- **The API names the model that runs.**  Without `TIE_MODEL_NAME`, a file of Qwen3, Qwen3.5 to 3.8, Qwen3-Next or Nemotron was called `qwen3-0.6b` in answers and in `/v1/models`, whatever its size.  Now it has its file's name.  Requests that say `qwen3-0.6b` still work.
- **A chat template in a model file can hold up a start for a second or two at most,** on any machine.  Its work is counted now, all runs together and large texts by their size.  Before, a file made for it could keep `tie check`, `tie build` or the server busy for hours, and a slow machine could turn a good file away.
- **AMD Radeon PRO V710: an engine that starts waits up to 10 minutes for the machine's host to hand the card over,** and says so in the log each minute.  After an engine that was ended by force the host can take minutes, and the engine used to give up before ([docs](docs/GPU-AMD.md)).
- **NVIDIA and AMD GPUs: a damaged or hostile Qwen3.5, 3.6, 3.8 or Qwen4 file can't hold the engine's start up for minutes any more.**  The tables of its vocabulary could be made to take longer with every token.  Such a file is refused, as it already was on CPUs.
- **A Gemma 4 or Muse Glimmer file whose sliding window has no tokens doesn't start on a GPU**: the engine says that it doesn't take the file, as it does for gpt-oss.
- ARM64: `--embed FILE` writes its file again.  Since v0.8.7 it ended with "cannot open the --embed output file", whatever the file was.
- An output that is cut short is an error.  When the disk is full or a file can't be opened, `asm-llm` (its text, `--dump-logits`, `--dump-all-logits`, `--embed`), the GPU engines' command lines, `tie`, `tie-crc` and `loadgen` say so and end with 1.  They said nothing and ended with 0.
- `--no-batch` did nothing in the x86-64 engine for Qwen3.5, Qwen3.6 and Qwen4: their prompts went in chunks all the same.

**If you build it yourself**
- `make test-metal-shapes`, on any Mac: model files of every width, and each launch of the Mac's GPU engine stays inside its buffers.  `make test-metal-shapes-gpu` and `make test-metal-after` run them on the GPU, the second with requests one after the other and patterns in the memory that the earlier ones left.
- `make test-bodies` puts 1.6 million bodies, made from every field of every route of the server, through it and looks at the memory that each takes.  It runs every night, and one body in a thousand with every `go test`.
- `make test-metal-fuzz`, on any Mac: model files and requests with each of their numbers changed in turn, and files without each of their tensors.  `make test-metal-planted` puts faults into the engine that its tests have to find, and `make test-metal-validate` runs the small models with Metal's own checks.
- `make test-metal-shapes`, on any Mac: model files of every width, and each launch of the Mac's GPU engine stays inside its buffers.  `make test-metal-shapes-gpu` and `make test-metal-after` run them on the GPU, the second with requests one after the other and patterns in the memory that the earlier ones left.
- `make test-bodies` puts 1.6 million bodies, made from every field of every route of the server, through it and looks at the memory that each takes.  It runs every night, and one body in a thousand with every `go test`.
- `make test-metal-fuzz`, on any Mac: model files and requests with each of their numbers changed in turn, and files without each of their tensors.  `make test-metal-planted` puts faults into the engine that its tests have to find, and `make test-metal-validate` runs the small models with Metal's own checks.
- `scripts/bench/best.py run --before FILE` measures a new TIE against the llama.cpp numbers of an earlier run on the same kind of machine, after two models have shown that they still hold ([docs](docs/REPRODUCE.md#against-llamacpp-at-its-best)).
- `scripts/bench/reproduce.sh` compares with llama.cpp v1.2.0 (it was b12855), builds it in every way that may be its fastest on the CPU, runs each with flash attention off and on, and compares with the fastest.  Before, it had one build, which on ARM servers can read several times slower than the best one.  It needs `python3` now.
- **CI: a change runs fewer jobs, and the longest ones run in parts.** The chat tests of the images without an operating system, the race detector and the ARM64 suites are divided, and a job no longer counts files that it copies or looks at without using them.
- **`make test-container` builds the containers whole and asks the server one question.** It runs in CI when a file that a container copies has changed, and in `make test-builds` on machines with docker.
- **The documents are held against the program:** `scripts/ci/docs.py` runs in CI and names a link, file, make target, setting, command of `tie` or image that a document names and that isn't there, and a route, command or shipped model that no document has.
- Several test tools were made safe for shared computers and unusual files: test programs refuse a case that is larger than their room for it, a disk's file name can't set other options of QEMU, tie build's test registry gives out only what is in it, and the DGX Spark comparison removes only its own container.
- The test image without a model (`engine=echo`) gives the same receipt for the same request, with the prompt's length in it.
- **`scripts/hf/publish.sh VERSION` writes the Hugging Face pages of a release and sends them,** private first: for each model that has a recorded exact answer the start command,
  the file with its SHA-256, a question with its answer and that answer's fingerprint, licence and credits; the organization's page, four collections, and the questions with
  their exact answers.  Without `--go` it only says what it would send.  `scripts/hf/try_page.py` does what a page says and compares.
- `HOPPER=1 sh scripts/gpu/cc.sh` builds that engine for an NVIDIA H100, for a test.  Qwen3-4B, Qwen3.5-4B and Qwen3-Embedding-0.6B gave the CPU engine's answers on one in exact mode ([what ran](docs/GPU-CC.md#hopper-h100-and-h200)).  It changes its keys when NVIDIA's driver says so, which no card has shown yet.
- ARM64: `TFB_PF` has to be a multiple of 16, and changing it builds what depends on it again.
- **Decisions can be left out of a build.**  `make DECIDE=0` compiles the server and the disks without `/v1/decide` and `/v1/systemone`; a request for them is refused with a line that says so ([docs](docs/build-your-own.md#programs-without-a-part)).
- **Downloads and `tie start` can be left out of a build:** `make DOWNLOADS=0` compiles a server that fetches no model, `make CLOUD_START=0` a `tie` that starts nothing in the cloud ([docs](docs/build-your-own.md#programs-without-a-part)).
- **Embeddings and reranking can be left out of a build.**  `make EMBEDDINGS=0` compiles the server and the disks without `/v1/embeddings` and `/v1/rerank`; a request for them is refused with a line that says so ([docs](docs/build-your-own.md#programs-without-a-part)).
- **Answers in JSON are a module of a build:** `make STRUCTURED=0` makes the engines, the images and the server without it
  ([docs](docs/build-your-own.md#building)).
- **Kept prompts are a module of a build:** `make KEPT=0` makes the engines, the images and the server without it
  ([docs](docs/build-your-own.md#building)).
- **A CPU engine that only writes text:** `make SCORING=0` leaves out the code that scores given texts and makes vectors; `/v1/decide`, `/v1/embeddings` and `/v1/rerank` are then refused with a line that says so ([docs](docs/build-your-own.md#programs-without-a-part)).
- `scripts/econ/run.sh`, `scripts/flip/flip.py` and `tests/exact/answers.py run` don't send a server's token over plain HTTP any more, but to this computer (`run.sh --plain-http` does), and the last two take it from the environment alone (`TIE_API_KEY`, `TIE_API_KEY`), where no other user of the computer reads it.
- `scripts/metal/package.sh` deletes no folder that it hasn't made.
- `scripts/verify_export_qwen35.py` passed an exported file whose scales weren't numbers.  Now that's a failure.
- `scripts/gpu/v710-check.sh` makes the machine's ssh key itself and talks to no other machine.
- `scripts/verify_ref.py` says whether the engine and the reference agree, and its exit status does too.  `scripts/verify_real_model.sh` fails when one side stops before the other, `scripts/verify_qwen35_real.sh` names the checks that it left out instead of ALL PASS, and `scripts/verify_os.py` no longer takes the numbers of a statistics line or a screen without a picture for an answer.
- `gpu/spark/gemm.py` builds again, and says so when the program wrote no results instead of calling every result right.
- The no-OS images name the field that is wrong in a message of a request (`messages[0].content`), as the server does.  They said that the body was no JSON.
- The help of the server's `-queue` and `-retry-after` says what 0 does.
- A `pattern` with a class such as `[^\W_]` or `[\s\S]` takes the characters outside of ASCII that it says.  The first let a letter such as é through, the second kept it out.
- `scripts/verify_ref.py --compare-asm` failed on Qwen3-4B although the engine was right: it rounds a matrix's input to 8 bits now, as the engine does.
- The ARM64 engine for NVIDIA GPUs writes no token out of scores that are all the same number.  It took the first one of the vocabulary.
- `tieops MODEL bench` ends with an error at a result that isn't finite.  It went on without computing and gave a speed far above the card's.
- A release stops unless every job of every workflow has run on its commit and is green: on GitHub, or on machines of your own with the status `own-run` on record for the commit.  The list of jobs comes out of the workflow files: `scripts/dist/own-run.py` ([docs](docs/DISTRIBUTION.md#before-the-tag)).
- `make test-amd-left` and `make test-gpu-hostile-files HOSTILE_PART=amd`: what every launch on AMD's V710 reads and writes, what a prompt leaves for the next one, and hostile model files, on an emulator.
- `make test-carry` overwrites what a CPU engine keeps between two steps, and finds memory in which one request could leave something for another. `make test-fence` runs the engines with a fence behind each of their buffers. Both run every night on x86-64 and ARM64.
- **Each security test is shown to be able to fail:** `make test-security-prove` plants a small mistake for every line of the
  security list and expects its test to see it, a seventh of them each night and all of them ahead of a release
  ([docs](docs/TESTING.md#security-tests)). A test target that no workflow runs is refused unless the reason is written down.

## v0.9.3 (December 29, 2026)

**Before you upgrade**
- **Answers can be longer.**  A request without `max_tokens` gets up to 4,096 tokens; it was 512.  `DEFAULT_MAX_TOKENS=512`, or `max_tokens=512` in `LLM.CFG`, brings the old length back.
- **The CPU containers and no-OS CPU images use more memory with long prompts.**  Their context is as long as the memory allows now, up to the model's own; it was 8,192 tokens, or 2,048 without an operating system.  Memory is still taken
  only as prompts and answers fill it, except without an operating system, and everything stays inside a container's limit.  If other programs share the machine, give the container a limit (`--memory`), or set `CTX_LEN=8192` (`ctx=2048`) for the old size.  In a container whose limit is tight for its model, or if you had set `CTX_LEN=auto`, the context can be somewhat shorter than before: more is left free.
- **A busy container lets more requests wait, and for longer, where it answered with an error before.**  32 wait in line, not 4, for 5 minutes at most, and an answer can then take 30 minutes.  Before, waiting and working together had 5.
  - Behind a load balancer that goes to the next instance after a 503, set `QUEUE_SIZE=4`.
  - If your clients or a proxy give up after some minutes, set `REQUEST_TIMEOUT` below that, for example `5m`.  It counts waiting and working together then, as before.
  - A stream that waits begins after 10 seconds, with lines that start with a colon.  An error after that comes inside the stream, not as a status.  OpenAI's libraries for Python and Node handle that; a client that you wrote yourself has to pass over those lines ([docs](server/README.md#concurrency-timeouts-cancellation)).
  - `Retry-After` can be up to 60 seconds; it was always 1.
- **A CPU container with less memory than its model needs ends at its start, with a line that says how much is missing.**  Before, the system stopped it while the model was loading, again and again.  Give it more (`--memory`), or start it in any case with `ENGINE_ARGS=--no-mem-check` ([docs](server/README.md#too-little-memory)).
- **A server image proves by itself what it runs, where its machine can** (below).  If your container already has `--device /dev/tpmrm0` or `/dev/sev-guest`, it now measures its files at the start, which takes longer with a large model, and with a TPM it writes into PCR 15.  `TIE_ATTEST=0` switches it off.
  Where there is no proof `/v1/attestation` still answers 404, with the code `no_proof` in place of `not_found`.
- **Three settings that did nothing useful before now stop a container at its start, with a line that says why:** `MODEL_URL` in an image that carries its model, and `KEV_HEAD` or `DRAFT_MODEL_PATH` in a GPU container.  With a draft model a GPU container started, and then refused most requests ([docs](server/README.md#what-an-images-server-leaves-out)).
- **NVIDIA's Blackwell cards other than the RTX PRO 4500 refuse Qwen4-35B-A3B now,** because it hasn't run on one.  Fast mode started there before.  `TIE_FAST=t` starts it for a test ([docs](docs/GPU-OPS.md#qwen4-on-blackwell)).
- **The NVIDIA container answers up to four requests at a time on an A10G, L4 or L40S, with Qwen3-4B and 8B, gpt-oss-20b, Gemma 4 12B and 26B-A4B; it was one.**  They share the card's memory, so each can be shorter than before, and in fast mode an answer can differ when others are computed with it.  `SLOTS=1` brings back one request with the whole context.
- **The NVIDIA and AMD containers keep the start of each prompt for the next request with the same token,** not only with a `prompt_cache_key`.  With a key the AMD container did so in v0.9.1 already, though its docs spoke of NVIDIA alone.  Whoever has the token can find out by guessing how somebody else's last prompt begins.  If your users mustn't, set `PROMPT_CACHE=key`, or `off` ([docs](server/README.md#the-next-message-of-a-chat)).
- **The released no-OS images have no prompt at the serial console any more.**  Without a network they say why there and end as `onexit` says; before, they waited at the prompt.  `mode=console` stops with a line, and nothing that is typed there does anything: on x86, Ctrl-D stopped a running server before.  An image that you build yourself still has the prompt ([docs](docs/BAREMETAL.md#without-a-network)).
- **A `tie` that you installed needs `--server FILE` for `tie replay --engine`,** also when you run it in a checkout.  The one that `make` writes to `build/tie` finds its server by itself, as before.
- If you build containers with our `Dockerfile` yourself: the server has the code for proofs in it by itself now (`ATTEST=0` leaves it out), and `CTX_LEN` is empty by itself, for as long a context as the memory allows.

**Security**
- **On ARM machines, a Granite 4.0-H container mixed up requests that ran at the same time.**  They shared one part of the model's memory of a conversation, so what one user asked about could show up in another user's answer, and most of these answers were wrong.  It needed nothing special: by default up to four requests run at a time.
  - Affected: `server-granite-4.0-h-micro-q8_0` on ARM64, v0.7.1 to v0.9.1, in fast mode and in exact mode.
  - Also the ARM64 CPU engine with a Granite 4.0-H or Nemotron 3 file of your own in any format but Q4_K_M and Q4_K_S (v0.7.0 to v0.9.1), in a container, a no-OS image or started by hand.
  - Not affected: x86-64, our Nemotron 3 Nano container (its file is Q4_K_M), all other models, and servers with `SLOTS=1`.
  - Now such a model answers one request at a time, as it always did on x86-64, and the others wait in line.  Until you upgrade, set `SLOTS=1`.
- **Attestation is on by default, in one image for each model.**  At its start the server finds out whether AMD, Intel, Azure, AWS or Google Cloud signs for its machine.  If so it gives the proof that `tie verify` checks.  If not it starts as before, and says in its log and at `/v1/attestation` why there is none, and what would give one.  On a laptop nothing changes ([docs](docs/ATTESTATION.md)):
  - `TIE_ATTEST=1` still means a proof or no server.
  - `tie verify` says `NOT verified` to a server without a proof, with the server's reason.
  - The containers still serve plain HTTP by default.  A proof doesn't show then that your connection ends in the machine that it's about.  The proof says so, and so does `tie verify` ([what that leaves open](docs/ATTESTATION.md#without-https)).
  - The images whose names end in `-attest` are the ordinary ones now, under the same names.
  - A model that is hashed for the proof isn't read a second time for the model check.
- **The server in a container has no code any more for what that container can never do.**  The build leaves it out by itself, and there is nothing to set ([docs](server/README.md#what-an-images-server-leaves-out)):
  - Images that carry their model can't download one.  They had the code for it, but no certificates to do it with.
  - GPU containers have none for Kev models and draft models, which only the CPU images run.
  - ARM64 images have only AWS's NitroTPM in them, the one proof there is on ARM, and nothing for AMD, Intel, Azure and Google.
- **The NVIDIA containers don't have the kernels for the H100 and H200 any more.**  No card has run them yet.  The container refuses such a GPU, as before, and `TIE_HOPPER=t` doesn't start it now.  If you have such a card and want to try it, build the test yourself ([docs](docs/GPU-OPS.md#trying-it-on-a-card)).
- **A request's functions and the arguments of its calls may have 32,768 JSON values together.**  Without that limit, somebody with the token could make the server in a container take several hundred MiB with a few requests, and a container with little memory to spare could be stopped for it (v0.9.0 and v0.9.1).  More is a 400 now ([docs](docs/TOOLS.md#limits)).
- **A request that was nothing but a long list of numbers, where messages belong, could make the server in a container take several hundred MiB** (releases up to v0.9.1).  It took the token, and a few such requests at a time; a container with little memory to spare could be stopped for it.  Such a list is refused now before anything is made of it.
- **With Qwen3.5, 3.6 or 3.8 on an A10G, L4 or L40S, requests that ran together could get into each other's answers** (v0.9.0 and v0.9.1).  It took exact mode, `SLOTS` set to 2 or more by hand, and a context of about 4,000 tokens or more for each, which is what they get by themselves.  The answers
  came out wrong, often as garbage, and one could depend on what somebody else had asked.  If you run it that way, upgrade, or set `SLOTS=1` until you do.  The NVIDIA container answers one request at a time with these models now, in fast mode too, whatever `SLOTS` says.  Without `SLOTS` it did so already, and wasn't affected
  ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- A release checks each CPU image, as it already did each GPU container: a file, setting or Go module in it that isn't on the list stops the release.
- `tie chip` no longer takes a command to run the engine with from `TIE_ENGINE_RUN`.  It was there for our tests.
- **`tie replay` could say MATCH, "and the same text", for an answer that somebody had changed** (releases up to v0.9.1).  If you got an answer and its receipt from somebody else and `tie replay` with the whole answer was your check, check it again with this release.  Receipts themselves weren't affected.
- `tie verify --receipt` refuses an answer with anything beside its message that the receipt doesn't cover, and calls that could be read as others (releases up to v0.9.1).
- **On Google Cloud's confidential GPU machine, `tie verify` takes the word that memory encryption is on from the firmware alone.**  Somebody with full rights on a machine could have written that word themselves, on a machine without encryption (releases up to v0.9.1).  The same goes for the line on Secure Boot.  Proofs of genuine machines pass as before.
- A boot log of Google's made for it could make `tie verify` crash (releases up to v0.9.1).
- **`tie verify --image --rerun` gives the engine out of the image one file to write into, of 256 MiB at most.**  An image from somebody you shouldn't trust could fill your disk, or keep `tie` busy long after its time was up (releases up to v0.9.1).  `tie build` runs its engine the same way.  An engine that isn't the manifest's isn't run any more: the check has failed then, and says so.
- **`tie chip` and `tie replay --engine` run nothing out of the folder that they are started in.**  Both took an engine or a server from `build/` there, whoever had put it there (releases up to v0.9.1).  They look beside `tie` itself now, if `make` wrote it.  Name another one with `--engine` or `--server`.  `tie chip --bench` checks its model file each time, and not only when it downloads it.
- For those who build from the source: the tools that ask a server with its token (`tests/exact/answers.py`, and the ones that time or stop the cloud test machines) follow no redirect any more.  The token could have gone to another address, or over plain HTTP (releases up to v0.9.1).
- `tie verify` says of the attestation key's description that nobody signed it.  It stood there like something proven; whose key it is was and is checked by itself.
- **No-OS images use a console or power button address from `LLM.CFG` only where the machine has no memory.**  With another one, whoever can write the boot disk could have the console's text written over the model after it was measured, or, on ARM, a word of memory shown in the log.  `tie verify --config` shows such a disk; without `--config` it only warns that the settings weren't compared.  Affected: no-OS images up to v0.9.1, x86 and ARM ([docs](docs/BAREMETAL.md#llmcfg)).
- **In the no-OS images for GPUs, the error message about one request's JSON schema could go to somebody else** (v0.8.8 to v0.9.1).  Two schemas had to be refused at the same moment, while both requests waited for the GPU.  The first client then read
  why the second one's schema was refused, up to 238 characters, which can name a field of it.  Prompts and answers weren't affected, and neither were containers and the CPU images.
- **An embeddings answer of almost 4 MiB could run into another request's answer** in a no-OS image whose model name (`name=`) is hundreds of characters long.  Such a request gets a 413 now.  Images with their usual names aren't affected (up to v0.9.1).
- The no-OS images stand firmware that hangs, refuses or answers late when the watchdog restarts the machine: a second restart doesn't get in the way of the first, a machine that works again isn't restarted, and on x86-64 the firmware's code can run only during that call (up to v0.9.1).
- The no-OS images don't read past the end of ACPI tables that are too short, and on ARM don't write past the end of an SMMU's table (up to v0.9.1).
- The no-OS images look at a SYN cookie only while they are sending some, and a made-up one is 16 times harder to hit upon.  Somebody could get a connection under an address that isn't his; that opened nothing by itself (up to v0.9.1).
- The no-OS images clear the metadata service's answer from memory also when it had no token in it or couldn't be used, as the documentation said (up to v0.9.1).
- If you build the image for confidential VMs yourself: on Intel TDX a halt no longer shows the host registers, and on TDX and AMD SEV-SNP the image doesn't start when the memory map reaches the addresses where it keeps shared memory.  The image for a GPU in confidential mode takes a build manifest of 1 MiB at most, as the others do; a longer one could overwrite memory.  No release has these images.
- If you build the network test image (`make nettest`): it no longer writes below a small screen, over other memory.
- **`buildusb-writeusb.sh` writes to a stick only when it knows that nothing on it is mounted** (Linux), and that it's still the stick that you agreed to.  When the system didn't say what was mounted, it wrote all the same (releases up to v0.9.1).
- For those who run the cloud test scripts under `scripts/baremetal/`, `scripts/quality/` or `scripts/load/` (releases up to v0.9.1):
  - A model file's name is only a name to them.  Characters in it could be run as commands.
  - The token of a test machine goes to that machine alone: over HTTPS only to the key that its console names, through a tunnel only if the script opened it, and never on a command line.
  - The Google Cloud scripts neither use nor delete anything that their run didn't make, build only with the model file that you chose, and take only the hardware tables that they ask for from a machine's console.
  - The clean-up forgets nothing that the cloud doesn't say is gone, and the next step doesn't start before it is.
  - The quality comparison and the load tests work only in a folder that nobody else can write to, and the comparison runs only the llama.cpp that it built from the pinned commit, or the one that you name.
- **Qwen4's second file, the one with its table, is checked more strictly on ARM machines with an NVIDIA GPU and on Macs.**  A damaged or hostile one could make the engine read other memory of its own process, or crash.  Only the table is taken from that file.  Qwen4 is experimental on a DGX Spark and starts there only when you ask for it.
- **A Qwen4 file made for it could overwrite the x86 CPU engine's memory.**  Such a file is refused now.  Files from Unsloth aren't affected.
- A GGUF file that has a key twice is refused.  Two parts of TIE could read it as two different models, and an engine on an NVIDIA or AMD GPU could crash at a request.
- The CPU engines take the memory that a model needs beside its context (Mamba-2, Qwen3.5 and Qwen4 layers) before they say that they are ready, or they stop with a line.  Before, a server could say it was ready and then crash or hang at the first request.  `tie raw-memory` counts that memory.
- A model file whose vocabulary is made to be slow to search is refused.  It could hold up a server for seconds with one request.
- **A damaged Gemma 4, Muse or Inkling 2 file ends in an error where the engine used to give an answer.**  The last step before the choice of a token made an ordinary number out of a result that is none, so the check for such results didn't see it.  Answers of intact files are the same, byte for byte.
- **The engine in the NVIDIA and AMD containers refuses a model file whose numbers describe another model than it computes** (Gemma 4, Muse, gpt-oss, Inkling 2, Nemotron 3, Qwen3.5 and Qwen3.6 with experts), as the CPU engines do.  It answered as if the file had the usual numbers.  No released file that we know is affected.
- The CPU engines refuse a file with more than 255 key/value heads in a layer; they took another number out of it.  On x86-64, text for a Muse model is cut into tokens by the file's own rules alone, as on ARM64; the released file gives the same tokens as before.
- On a DGX Spark, a Qwen4 file whose numbers leave no room for a prompt is refused at the start; the released files leave room for 2,048 positions.
- Two refusals of the CPU engines say the real reason: a Qwen3.5-type model without a full attention layer doesn't run on x86-64, and a table can be too large for the ARM64 engine to convert.
- `scripts/gguf_to_asmbin.py` refuses a file whose tensors lie outside it, or that has a key or a tensor twice.  It wrote a model with other weights before.
- **A private image without an operating system always has the token you gave it.**  With a model file whose name has a backslash in it, `scripts/gpu/image.sh` could make an image that asked for no token, or another than yours, and showed yours as the model's name (`BAKE_TOKEN=yes`, releases up to v0.9.1).  Such names are refused now, and so is a token file whose first line is empty.  If you made an image from a file with a name like that, make it again with a new token.  `tie build` makes no such images, and neither do our releases.
- **`set-config.sh` takes a token out of the whole image.**  Before, an old token was gone from `LLM.CFG` but could still be read from the free space of the disk, and with a `LLM.CFG` whose lines end in a carriage return alone the token was shown on the screen and could stay (releases up to v0.9.1).  If you gave away an image after changing or removing its token this way, use a new token.  The scripts refuse to publish an image with anything in its free space.
- `tie verify --receipt` says what of an answer its receipt doesn't cover: the id, the model name, the role, the time and the token counts beside it.  The receipt has its own model, time and counts.
- For those who build from the source: your Hugging Face token (`HF_TOKEN`) and the token of a server under test are on no command line any more, where other users of the machine could have read them (`fetch-weights.sh`, `ci_fetch_model.sh`, `smoke.sh` and the scripts that start a test machine).
- `publish-azure.sh` stops when Azure doesn't answer whether a version is there already.  It took that for a no.
- `publish-azure.sh VISIBILITY=private` refuses a gallery that is shared, and doesn't take a missing answer for a private one.  It shares no private gallery that already has images in it.
- The release goes by the ids of the AMIs that it made and tried, not by their names; takes a tag for free only when the registry says so of that very tag; and moves the tags that follow the newest release once that is out, one release at a time.
- `tie build` and `tie verify --image` follow a registry to no address of your own computer or of its link, also when a name leads there (releases up to v0.9.1).  A registry that you run on your own computer works as before.
- For those who build from the source: `make tls-sources` uses of a cache (`TLS_CACHE`) only the crates that `Cargo.lock` names, and a build stops if they would be built with other features than the recorded ones.
- **On a Mac's GPU, a model file made for it could make the engine write or read past its buffers.**  What it read could be left from an earlier request.  Now such a file is refused, and a very long token is sent whole.  This concerns you only if you serve model files from people you don't trust ([docs](docs/SECURITY.md)).
- **If you build the GPU engine with `make gpu`:** a Qwen4 model that is too narrow for its second file (`--ple-gguf`) is refused.  Its rows were copied past their place on the card.  None of our images runs Qwen4 with this engine.
- **A made-up or damaged file of a Qwen3-MoE, Qwen3.5, Qwen3.6 or Qwen4 model can't make the NVIDIA engine read or write outside its buffers any more, and an answer can't contain what an earlier request left on the GPU.**  A file whose sizes contradict each other is refused, and of Qwen4's second file only the table is read.  No released model is such a file, and their answers stay the same.  It concerns you if you serve model files from people you don't trust ([docs](docs/SECURITY.md)).
- A GPU in confidential mode, which is in no release yet, starts its work only when the data for it has arrived, by an order on the card itself ([docs](docs/GPU-CC.md#starting-work)).

**New**
- **See for yourself that the same question can get another decision on another computer.**  [scripts/flip](scripts/flip/README.md) has 2,101 invented close calls, what llama.cpp and TIE in exact mode decided on an Intel, an AMD, an ARM and an NVIDIA machine, and a script that asks your own server and counts the differences.
- **The no-OS images say on the console when the server resets a connection, and why:** a timeout, a full table, an unknown connection, or HTTPS code without memory.  The line has the client's port and no address, and there are at most 16 after a start.  `/v1/internal/boot` counts the connections that the HTTPS code had to end ([docs](docs/BAREMETAL.md#adding-a-network-card-or-cloud)).
- **The context is as long as the memory allows, without a setting,** in the CPU containers and the no-OS CPU images, as on GPUs.  All requests that run at once can fill theirs at the same time ([docs](server/README.md#slots)).  Gemma 4's memory is counted too, and models that run one request at a time get the memory of the unused slots.
- **An answer whose request names no length ends with what it has when `REQUEST_TIMEOUT` is over,** with `finish_reason` `length`.  Before, it was thrown away with a 504.  A request that names a length still gets the 504.
- **More requests wait in line in place of an error:** 32 in the containers (they were 4), 8 in one with less than 2 GiB of memory, and 24 in the no-OS images (they were 16).  Behind a load balancer with several instances a short line is better: `QUEUE_SIZE=4` ([docs](server/README.md#queue-size-behind-a-load-balancer-or-on-its-own)).
- **A stream that waits in line shows a sign of life:** its head after 10 seconds, then a comment every 15, so that proxies and clients don't give up.  A refusal after that comes as an error event ([docs](server/README.md#concurrency-timeouts-cancellation)).
- **Waiting in line and working are counted apart:** 5 minutes at most in line (`QUEUE_TIMEOUT`, new), then 30 for the answer (`REQUEST_TIMEOUT`).  Until now both together had 5.  If you have set `REQUEST_TIMEOUT`, it goes on counting both.  When one client's answers take all slots, the longest makes room for the next client after 5 minutes ([docs](server/README.md#clients-take-turns)).
- **`Retry-After` is the wait that there would be,** up to 60 seconds; it was always 1.  A request that couldn't have its turn in time gets the 503 at once (`wait_too_long`), and no longer a timeout after minutes ([docs](server/README.md#concurrency-timeouts-cancellation)).
- **On NVIDIA and AMD GPUs, a chat's next message is read from where the last one ended, with any OpenAI client.**  Until now a request had to carry a `prompt_cache_key`.  The answers are the same, byte for byte ([docs](server/README.md#the-next-message-of-a-chat)).
- **A no-OS image whose address comes late goes on asking for five minutes** before it gives up.
- **A CPU container with too little memory for its model says so and ends,** with what the model needs and what there is.  What the model needs is all of it: its weights as the engine keeps them, and what a start and the shortest context take beside them.  Until now the kernel killed the engine while it was loading, again and again.  `ENGINE_ARGS=--no-mem-check` starts it in any case ([docs](server/README.md#too-little-memory)).
- A server without a token says at its start that requests from one address count as one client: they share kept prompts and turns.  Behind a load balancer set `TRUSTED_PROXIES`.
- **The NVIDIA container answers up to four requests at a time,** without a setting, on an A10G, L4 or L40S: Qwen3-4B and 8B, gpt-oss-20b, Gemma 4 12B and 26B-A4B.  The other models take one at a time, and so do Blackwell cards and the V100 with every
  model.  The log says at the start how many it is, and why.  The memory for contexts is shared out, so each request can be shorter than before; `SLOTS=1` gives all of it to one again, and `SLOTS=8` takes more requests.  Exact mode's answers are the same alone and beside others.  In fast mode an answer can differ when others are computed with it
  ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **Qwen4-35B-A3B in exact mode on an RTX PRO 4500** (AWS G7), from Unsloth's UD-IQ4_XS file, and in both modes with a context of up to 32,768 tokens ([docs](docs/GPU-OPS.md#qwen4-on-blackwell)).
- The NVIDIA container has run gpt-oss-20b, Qwen3.6-35B-A3B and Qwen3.5-35B-A3B on an RTX PRO 4500, with tools and in exact mode.  Until now only the engine by itself had ([docs](docs/GPU-OPS.md#the-container-on-an-rtx-pro-4500)).
- If you build a no-OS image yourself, you can leave the network, the server and the proofs out of it and use it at the serial console: `make baremetal-min-a64` or `baremetal-min-x86`.  It has run under QEMU only ([docs](docs/BAREMETAL.md#without-a-network)).

**Faster**
- **Qwen4-35B-A3B reads prompts faster in fast mode on an RTX PRO 4500,** and writes a little faster.  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#qwen4-on-blackwell)).
- **Exact mode reads prompts faster on an NVIDIA RTX PRO 4500 Blackwell** with Gemma 4 26B-A4B (UD-Q4_K_M), Qwen3.5-35B-A3B (Q4_K_M) and Qwen3.6-35B-A3B (UD-Q4_K_M).  The answers are the same, byte for byte.  With
  Qwen's two the engine uses free memory of the card, about 7 GiB, for converted weights.  If something else needs it, limit it with `TIE_KEEP_MB`; 0 leaves it all free
  ([docs](docs/GPU-OPS.md#exact-prompts-of-experts-on-blackwell)).
- **Exact mode writes faster on an NVIDIA RTX PRO 4500 Blackwell** with the same three and with Qwen4-35B-A3B (UD-IQ4_XS).  The answers are the same, byte for byte.  Gemma 4 26B-A4B writes faster in fast mode
  too ([docs](docs/GPU-OPS.md#exact-writing-of-experts-on-blackwell)).
- **NVIDIA container with `SLOTS` above 1: a new prompt is read in large parts while others write,** and they write in between.  Until now it was read 64 tokens at a time beside them.  Exact mode's answers stay the same ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- NVIDIA container with `SLOTS` above 1: where the context would be under 8,192 tokens for each request, there are fewer slots, and the engine says how many.  Until now it went down to 2,048 tokens.  A smaller `CTX_LEN` keeps the slots ([docs](docs/GPU-OPS.md#the-context-by-itself)).

**Fixed**
- **On AWS, a machine without an operating system that was stopped hard several times could no longer prove itself until its TPM's lock ran out.**  A power cut, a stop without a shutdown or a restart from AWS's console counted as a wrong
  password, and after three the TPM refused.  They don't count any more, and a machine that is locked today proves itself again as soon as it starts the new image.  The model answered all along; only `tie verify` failed.
  The server in a container used the TPM in the same way, and doesn't any more.  Images without an operating system now also tell the TPM before they switch off or restart by themselves ([docs](docs/ATTESTATION.md#aws-graviton-nitrotpm)).
- `tie build --form container --gpu nvidia-ga10x` and `nvidia-ad10x`, the containers without NVIDIA's driver, stopped with an error of the linker (v0.8.7 to v0.9.1).  They build again.  No card has run them since.
- `tie-metal --ids` refuses token ids that the model doesn't have, and more of them than the context has room for; `-n` no longer takes a number so large that the sum wraps.  The GPU read, and with such an `-n` wrote, past the model's own data.
- The images without an operating system take a `seed` of 19 digits whole.  They cut off its last digit before, so an answer could differ from the container's.  A whole number that doesn't fit in 64 bits is refused, as the container does.
- The NVIDIA and AMD engines leave out the soft cap on the logits for a Gemma 4 or Muse Glimmer file that has none.  Before, they applied one of 0.
- The ARM64 CPU engine and the ARM64 images without an operating system leave out a second copy of the matrix kernels, which nothing used, and the memory that it reserved.
- The NVIDIA container and image say that they can't run Qwen3-Next, and stop.  Before, they gave another engine's error, and the container's server tried again and again.
- **NVIDIA container with `SLOTS` above 1, fast mode: the engine could stop** ("no answer from the GPU in 30 s", Xid 13 in the host's log), and everybody's answers ended with an error.  It took a prompt that had one token left to read, while others
  were being answered.  Exact mode wasn't seen to, and one slot, which is the default up to v0.9.1, can't.
- **NVIDIA container with `SLOTS` above 1, fast mode: an answer could repeat a word.**  It happened when a request with a prompt of 32 tokens or fewer came while others were being answered: each of the others got its last token twice.  Exact mode and a container with one slot, which is the default up to v0.9.1, weren't affected.
- `scripts/bench/reproduce.sh` looks for the tools it needs before it downloads the models, not after ([docs](docs/REPRODUCE.md)).
- The `tie` program's notices name the chat templates in it, and Google's and NVIDIA's certificates.
- The server's notices name the makers of the words that it uses to tell a model about tools.

## v0.9.1 (December 28, 2026)

**Before you upgrade**
- **`tie verify` of this release refuses some proofs of older servers.**  A container of v0.9.0 or older on an Azure confidential VM fails, because nothing in its proof says what the TPM's register held before the server started; so does one on AWS Graviton or on Google's confidential GPU machine after a restart of the container.  Start the server from an image of this release, or give the value with `--pcr-base` if you know it from the machine itself.  Proofs from containers on AWS and Google Cloud with SEV-SNP or TDX, and from the images without an operating system, pass as before; a few need the key of the connection, a draft model's digest or the engine's ([which, and why](docs/ATTESTATION.md#names-and-the-value-before-them)).  An older `tie` refuses the proofs of new servers and says that it needs an update.
- **`tie verify --insecure-tls` no longer sends the token to a server that hasn't passed.**  If the server gives no evidence without the token, name its key with `--tls-key`, or turn on `ATTEST_OPEN=1` there and say which machine it is.

**Security**
- `tie verify` fails when a server measured a build manifest and the proof doesn't have it, and when nothing says which model is the right one.  Before, the checks against the manifest were left out with a warning.  This concerns everybody who checks a proof without `--manifest` or `--model-sha256`.
- A server's proof now covers the names of its measurements, the value they start from, and the machine's architecture.  `tie verify` doesn't take them from whoever hands the proof over any more.
- `tie verify --attest --insecure-tls` could give the server's token to whoever answered, before the check.  It concerns servers that give no evidence without the token.
- `tie build --push` gives the login of a registry to that registry alone.  A registry whose logins go to another host can be named in `TIE_REGISTRY_LOGIN_AT`.
- `tie build` works from its own copy of the model file, so the file in the image is the one that `--sha256` names, also if somebody else can write to the folder it came from.  It needs room for the model once more.
- `tie build` with a model's URL doesn't tell the address to the server that a redirect leads to.
- `tie replay --engine` talks only to the server that it started.  Another program on the same computer could take its port, read the prompt and give a false result.
- A server that attests looks, each time an engine has loaded the model, whether the files are still the ones it measured, and doesn't use the engine if not.  It stops at the start if a Kev head changed in between.
- **The container's server bounds the memory that answers take.**  A chat with log-probabilities, embeddings and the other answers reserve it before they keep anything, until the client has read them.  Before, a model made to write very long tokens, or several clients that read large embeddings slowly, could use up the server's memory (releases up to v0.9.0).  `ANSWER_MEMORY` sets it; the default is 256 MiB, or an eighth of the container's memory if that is less.  An answer that needs too much is refused with `answer_too_large`, and with the memory used up a request gets a 503 with `Retry-After`.  Behind a load balancer, set `TRUSTED_PROXIES` ([docs](server/README.md)).
- **Clients that don't read their answers can't keep others out of the container's server.**  They could hold its connections, over HTTP/2 without end, and one that read `/metrics` slowly could hold up everybody's requests (releases up to v0.9.0).
- An engine that is started again after a failure is no longer taken out of service by a request that belonged to the one before it (container, releases up to v0.9.0).
- `loadgen`, the load test tool in the source, follows no redirect any more: the token and the prompts could have gone to another address or over plain HTTP.
- The no-OS images' limit of 16 connections for one client address now counts connections that are closing too. One address could hold all 32 before, and keep new clients out. The last four free connections are kept for addresses that have none, so a health check gets through. Affected: no-OS images, x86 and ARM, whose port strangers can reach directly.
- The no-OS images check the length of a receipt's name in a request for evidence before they store it, the length of the DHCP message type before they read it, and the end of a chat request that stops at `response_format`. Affected: no-OS images, x86 and ARM (the receipt's name: x86 only). A DHCP answer without a message type could be taken for an offer; no effect on answers or evidence is known from the other two.
- **A model file made for it could make a CPU or GPU engine continue a structured answer with a token that the schema doesn't allow,** and could make the CPU engines write past a buffer.  That needs `response_format` or `tools`, and a model file from somebody you shouldn't trust.  Now such a request ends with an error.  This affects v0.9.0 and earlier.
- **A model file made for it could stop the CPU images without an operating system from answering:** one token with a very long text, and no request got an answer any more until a restart.  Now that request ends with an error, and the image goes on serving.  Containers aren't affected.  This affects v0.9.0 and earlier.
- **GPU containers refuse an embedding model whose vectors have more than 16,380 values.**  Such a file could overwrite the engine's own memory.  No released Qwen3-Embedding model is that wide, so this concerns you only if you serve model files from people you don't trust ([docs](docs/SECURITY.md)).
- **An `.asmbin` file with a flag that has no meaning is refused, on x86-64 and ARM64 alike.**  Some of them were read differently by the two, so exact mode's answers could differ for the same file.  No exporter of ours writes such files.
- **If you build the GPU engine with `make gpu`:** a damaged second file of a Qwen4 model (`--ple-gguf`) is refused.  It could crash the engine.
- **`tie start` cleans up only after itself.**  Each start has a number that its machines, networks and groups carry.  Two starts of one name, on two computers or at the same moment, could delete each other's (v0.9.0), and on Google Cloud a disk that happened to have the server's name could be deleted with a start that failed.  Such a disk stays now, and `tie` says how to delete it.
- **A release signs only what its own run built.**  A run that was started again took up an image that was already under the version tag when the image's own labels said that it was from this run; whoever can write to the registry could have written those (releases up to v0.9.0; we know of no misuse).  It goes by the digest that the run itself wrote down, or by a signature.  The images built into `tie` have to say, under their signature, that they are the ones of that model.
- **AMIs and Google Cloud images are made only of the disk that was uploaded.**  The disk passes through a bucket; it has a name there that no other run has, and its checksum is compared before and after the import.  This is so for the release and for `tie build --ami` (v0.9.0).
- `tie build --push` moved a version tag back when the registry still had the image that is pushed (v0.9.0).  It looks at what the tag names now.
- The quick starts check the signature of what they download, not only the checksum beside it.  The examples keep containers on `127.0.0.1` unless they have a certificate, and make the file with the token readable for you alone.
- `scripts/dist/verify.sh` took a file name that starts with `-` for an option, and could end without having checked anything (releases up to v0.9.0).
- For those who build from the source: `docker/export_weights.sh` with `HF_DOWNLOAD=1` fetches only plain `.safetensors` names (a dishonest mirror could have files written elsewhere in the build), the Kev exporter bounds what a small checkpoint can make of itself, and the cloud test rigs under `scripts/baremetal/` delete only what their own run made.
- For those who build from the source: `scripts/export_weights.py` refuses a checkpoint whose tensors share bytes or don't have the bytes of their shape, a safetensors header or index over 32 MiB, and sizes that only `config.json` claims.  Such a file could take all of the machine's memory or disk (releases up to v0.9.0).
- `scripts/tie_fidelity.py` worked in a folder under the temporary directory that every user of the machine could write to, with the engine that it runs in it, and showed its container everything beside the model file.  The folder is its user's alone now and is deleted at the end; the container gets the two files it reads (v0.9.0).
- A golden pack for the native ARM tests (`make test-a64-native`, `rock-4d/test.sh`) is read as data: only plain files are unpacked, no name in it reaches a shell, and the end-to-end cases that run are this tree's own (releases up to v0.9.0).
- `scripts/gpu/image_kit.py pack` ends with an error when an image's layer ends early; it ran on for ever (v0.9.0).
- The GPU container examples in `gpu/README.md` answer on this machine only.
- The bare-metal Qwen3.5 kernel (`make os-qwen35`, `buildusb-writeusb.sh --qwen35`) checks a model file's shape, tables and tensors before it uses them, as the Linux engine and the cloud images do. A damaged or hostile file could make it read and write other memory, or stop. The cloud images and containers weren't affected.
- `tools/tokhost.py`, the receiver for the bare-metal OS's token log, doesn't follow links in its folder, creates files for their owner only, and refuses a folder that every user can write to. Every way to write 0.0.0.0 needs `--allow`. This matters on machines with several users, or if you listened on all interfaces.
- The Mini-GPT trainer refuses a checkpoint whose shape is out of range, and writes control codes in generated text as text. This matters if you load checkpoints from others.

**New**
- **A GPU server whose card NVIDIA itself vouches for:** `tie start google --gpu g4-standard-48` starts TIE on a confidential VM of Google's with an RTX PRO 6000 in confidential mode, checks Google's and NVIDIA's signatures, and only then sends the token.  It shows the price first, and takes `--off-after`, `--spot` and `--wait`.  You still trust Google: AMD signs nothing there, and Google's host could read the CPU's registers.  No release has the image yet, so for now it takes one that you build.  With HTTPS it has run on a simulated card only ([docs](docs/CONFIDENTIAL-GPU.md)).
- **HTTPS in the image for a GPU in confidential mode,** as in the other images without an operating system.  Its proof names the key ([docs](docs/ATTESTATION.md#the-no-os-image-with-a-gpu-in-confidential-mode)).
- `tie start google --wait` asks again when Google has no such machine free.
- **Images without an operating system for NVIDIA's Blackwell cards on AWS:** Qwen3-4B on the G7 (RTX PRO 4500) and G7e (RTX PRO 6000), Qwen3.5-4B on the G7e, and Gemma 4 26B-A4B on the G7.  For example `tie start aws --gpu g7.2xlarge --model qwen3-4b`.  The machine proves what it runs, and which answers are its own, as on the other cards ([docs](docs/ATTESTED-GPU.md)).
- `tie build --gpu nvidia-gb20x` takes Gemma 4 26B-A4B's UD-Q4_K_M file from Unsloth too, for an RTX PRO 4500, and `--ami` makes an AMI of a Blackwell disk ([docs](docs/build-your-own.md)).
- **NVIDIA's H100 and H200, for a test only.**  The NVIDIA container has kernels for them now, made from the ones for Blackwell cards.  No card has run them yet, so the container still refuses such a GPU.  `TIE_HOPPER=t` starts it all the same, with dense Qwen3 and Qwen3.5 models.  If you have an H100 or H200, one file tries everything on it and needs no root ([docs](docs/GPU-OPS.md#trying-it-on-a-card)).

**Faster**
- **Qwen3-4B and Qwen3.5-4B read prompts faster in fast mode on NVIDIA's RTX PRO 4500 and RTX PRO 6000** (AWS G7 and G7e).  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#prompts-in-8-bits-on-blackwell)).
- **gpt-oss-20b starts on an RTX PRO 4500,** in fast mode and exact mode, and fast mode reads its prompts faster there.  The GPU engine ran it on that card by itself, not yet in the container.  Other Blackwell cards still refuse it ([docs](docs/GPU-OPS.md#gpt-oss-prompts-on-blackwell)).
- **Gemma 4 26B-A4B reads prompts faster in fast mode on an RTX PRO 4500.**  Fast mode's answers can differ from earlier ones there.  Exact mode's stay the same ([docs](docs/GPU-OPS.md#experts-in-4-bits-on-blackwell)).
- **Qwen3.5-35B-A3B reads prompts faster in fast mode on an RTX PRO 4500,** and starts in exact mode there.  Fast mode's answers can differ from earlier ones.  **Qwen3.6-35B-A3B** (Unsloth's UD-Q4_K_M) starts on that card, in both modes.  The GPU engine ran both by itself, not yet in the container ([docs](docs/GPU-OPS.md#experts-in-4-bits-on-blackwell)).
- The engine for a DGX Spark, which isn't released yet, reads prompts of the dense Qwen3 and Qwen3.5 models faster in fast mode, and long ones in exact mode, and gpt-oss-20b's faster in fast mode ([docs](gpu/arm64/README.md)).
- The same engine gets more of a model into large pages when a DGX Spark's free memory is in small parts.  No Spark has run that yet ([docs](gpu/spark/README.md#memory)).

**Fixed**
- Over HTTP/2 a stream of the container's server broke off when the model took longer than `WRITE_TIMEOUT` (30 seconds) for its first or its next token.  A long answer on a slow line was cut off too, when not all of it went through in that time.
- The notice on the images without an operating system for NVIDIA GPUs names the files from NVIDIA's open kernel modules that start the card, and their licence.

**If you build it yourself**
- `tie build --row ROW --form gpu --gpu nvidia-gb20x-cc` builds the image for a GPU in confidential mode, with NVIDIA's firmware 595.112.07.  The release workflow makes it for the rows in `DIST_GPU_CC_ROWS`, which is empty by default ([docs](docs/DISTRIBUTION.md#the-image-for-a-gpu-in-confidential-mode)).
- The experiments from llm.asm that TIE never used (phases 04, 05 and 06) are no longer in this repository.

## v0.9.0 (December 27, 2026)

**Before you upgrade**
- **The images without an operating system speak HTTPS on port 8443 now, and no longer HTTP on 8080.**  Open port 8443 in your firewall, and change your clients' and load balancers' addresses to `https://HOST:8443`.  The key is new at every start, and no authority signs it, so clients have to be told which one is right ([how](docs/build-your-own.md#https-in-a-disk-without-an-operating-system)).  They need TLS 1.3 with ChaCha20-Poly1305, so one that takes only FIPS 140 ciphers can't connect.  `tie start` does all of that by itself.  The containers stay as they are.

**New**
- **HTTPS in the images without an operating system,** for NVIDIA GPUs, for x86-64 and ARM64 CPUs on AWS, Azure and Google Cloud, and for confidential VMs.  Nobody on the way can read the chats or the token any more.  The machine makes the key itself, and its proof names it, so `tie start` and `tie verify` know that they talk to the machine that they checked.  `--plain-http` isn't needed any more.  No one outside TIE has reviewed this code yet ([docs](docs/SECURITY.md#https-in-the-image)).
- **Images without an operating system for Qwen4-35B-A3B and Muse Glimmer 1.5 30B,** for NVIDIA's A10G, L4 and L40S on AWS, for example `tie start aws --gpu g5.xlarge --model muse-glimmer-1.5-30b`.  The machine proves what it runs, and which answers are its own.  Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies to Muse Glimmer ([docs](docs/ATTESTED-GPU.md)).
- **Tools for agents, with Qwen3, Qwen3.5, 3.6 and 3.8, Qwen4 and gpt-oss.**  `/v1/chat/completions` takes OpenAI's `tools`, `tool_choice` and `parallel_tool_calls`, on CPUs and in the NVIDIA container.  Every finished call names one of your functions, and its arguments parse and fit that function's schema.  With `strict`, a schema that TIE can't enforce in full is refused; without, a header names the parts that aren't held.  Receipts cover the calls.  Other models still refuse `tools` ([docs](docs/TOOLS.md)).
- **Tools with Muse Glimmer 1.5 too,** on CPUs and in the NVIDIA container.  Its calls hold to your functions' schemas in the same way.  A function can't be named `self`, `commentary` or `user` there ([docs](docs/TOOLS.md#qwen35-to-qwen4-nemotron-35-lightning-and-muse-glimmer-give-every-parameter-a-type)).
- **Tools with Gemma 4 26B-A4B and 31B and with Nemotron 3.5 Lightning too,** on CPUs and in the NVIDIA container.  Their calls hold to your functions' schemas in the same way.  With Gemma 4 a parameter's name can't contain `:`, `,`, braces or brackets, and a text that the model wrote beside a call needs care when you send the results back ([docs](docs/TOOLS.md#gemma-4-names-and-a-text-beside-a-call)).
- **The CPU containers' default context is 8,192 tokens now, not 2,048.**  Where the free memory holds less, the engine takes less by itself, as before, and says so.  A slot's cache grows with its request, so memory grows only with longer prompts and answers.  `CTX_LEN=2048` brings the old limit back ([docs](docs/USAGE.md#context-length)).
- **`tie start aws` goes to the region that your `aws` command is set to,** if that has what the server needs, and shows that region's price.  If not, it says which region it takes and why.  With `--yes` it doesn't leave your part of the world by itself ([docs](docs/START.md#where-it-runs-on-aws)).
- **A server that you keep:** `tie start --token-of NAME` gives a new server the access token of one that you have, so that you can replace it with a newer release.  The docs say how to turn a server off and on, and how to give it an address that stays ([docs](docs/START.md#a-server-that-you-keep)).
- `tie start aws --gpu --copy-image` copies a GPU image without an operating system into your own account, in a region where TIE has none, and says first what the copy costs a month.  Our images can be copied from v0.8.9 on ([docs](docs/START.md#an-image-in-another-region)).
- **Qwen4-35B-A3B takes up to 32,768 tokens on NVIDIA's L40S too,** in fast mode and exact mode, and the engine takes that many by itself.  Until now it was 2,048 ([docs](docs/QWEN4.md#on-an-nvidia-gpu)).
- **Gemma 4 12B and 26B-A4B can answer several requests side by side in fast mode too,** in the NVIDIA container, when you ask for it with `SLOTS`, for example `SLOTS=8`.  Until now they did so in exact mode alone.  Without `SLOTS` the container still answers one request after the other ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).

**Faster**
- **Qwen3 writes much faster on NVIDIA's A10G, L4 and L40S when several requests run side by side,** in fast mode and in exact mode (`SLOTS` above 1).  Exact mode's answers stay the same ([docs](docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)).
- **The next message of a chat is answered sooner on NVIDIA GPUs.**  Send the same `prompt_cache_key` with every message of a chat, and the container reads only what is new.  The answers stay the same, byte for byte.  Use a random key for each chat or user, never one for a whole application.  Without a key, or with another one, nothing is kept or shared.  ([docs](server/README.md#the-next-message-of-a-chat)).
- **gpt-oss-20b in exact mode on NVIDIA GPUs** reads and writes much faster in the context that the engine takes by itself.  That context is 49,152 tokens now, not 65,536.  `CTX_LEN` can still ask for more, at the lower speed ([docs](docs/GPU-OPS.md#gpt-oss-20b-in-long-contexts)).
- With the GPU containers and no-OS GPU images, choosing a token with a temperature, a schema, `logprobs` or `logit_bias` takes the CPU less time.  The answers stay the same.

**Fixed**
- **The NVIDIA engine could stop in the middle of an answer** ("no answer from the GPU in 30 s", Xid 31 in the host's log).  It was seen on L4s with several requests side by side (`SLOTS`).  A kernel could read a request's position from a wrong address when the GPU's memory unit was busy, and then the answer could also have been wrong without a stop.  Other kernels for these cards, and those for Volta cards, had the same gap.  It's closed there too, though it was never seen in them.
- **On an NVIDIA GPU, a Qwen3.5, 3.6, 3.8 or Qwen4 file could get a longer context than its own.**  The engine gave these models up to 65,536 tokens, even if the file says fewer (`context_length`).  Now it goes down to the file's number, as on a CPU, and says so when `CTX_LEN` asks for more.  Files that say 65,536 or more, such as those with 262,144, aren't affected.  Exact mode's receipts from before have the larger number in `settings.context`.  They replay on a CPU as long as the prompt and the answer fit the file's own context.  A longer one doesn't; replay it on an NVIDIA GPU with the release that made it ([docs](docs/RECEIPTS.md#the-context-length)).
- **On an NVIDIA GPU, `CTX_LEN` can ask for a longer context than the engine takes by itself.**  A larger number had no effect in the container.  Now the engine makes that context if it fits into the card's free memory with the slots, with shorter prompt chunks if it has to.  If not, it takes the longest that does and says so at the start.  A smaller number takes less of the card's memory now ([docs](docs/GPU-OPS.md#the-context-by-itself)).
- **The ARM64 images without an operating system didn't work on AWS's Graviton4 (c8g).**  They started, but found no network card there, so nobody could reach them.
- **The no-OS images for NVIDIA GPUs ignored `ctx=` in `LLM.CFG`.**  Now it asks for a context of that many tokens, as `CTX_LEN` does in the container: as many as fit, never more than the model's own, and the console says so when there are fewer.  The images that we build have no `ctx=`, and nothing changes for them ([docs](docs/build-your-own.md#another-context-length-for-a-gpu-disk)).
- **A server started by hand with `-exact` in front of the GPU engine ran in fast mode and gave receipts as if it were exact.**  `TIE_EXACT=1` worked, and so did the containers, which name the mode to the engine.  `-exact` does the same as `TIE_EXACT=1` now.
- **The no-OS images don't start with a number in `LLM.CFG` that isn't one.**  `threads=8k` counted as 8 until now, and a word as 0.  That goes for `ctx`, `threads`, `slots`, `max_tokens`, `queue`, `port` and `stop_ms`, and the console names the line ([docs](docs/BAREMETAL.md#llmcfg)).  The files that our tools write have only plain numbers there.
- `tie replay` says so when an answer differs only because the server's context was full before the answer's end.  It used to say just "NO MATCH".
- `tie verify` over plain HTTP now fails when the server's proof names a key of its HTTPS.  Before, somebody in between could pass such a proof on, and only a warning said that the connection wasn't encrypted.

**If you build it yourself**
- A build with HTTPS no longer stops when a download server is down for a moment.  It asks a second address and tries again for ten minutes.
- The images without an operating system get HTTPS by default.  `NOOS_HTTPS=0` builds one without, and its name ends in `-http` ([docs](docs/build-your-own.md#https-in-a-disk-without-an-operating-system)).

## v0.8.9 (December 26, 2026)

There's no release v0.8.8.  It stopped halfway, because signing the largest images took more memory than the build machine had.  The images that were out already are deleted.  Use v0.9.0.

**Before you upgrade**
- **`scripts/tie` is gone: use the program [`tie`](docs/START.md#get-tie).**  It has the same commands: `build`, `check`, `verify`, `replay`, `chip` and `raw-memory`.  `tie build` compiles nothing.  It takes the engine and the server of its release, or [files that you compiled](docs/build-your-own.md#an-engine-that-you-changed), and writes everything into `build/tie/NAME/`.
- **While the model loads, chats and all other requests to the model get a 503 with `Retry-After`.**  Some used to wait.  Programs that try again after a 503 need no change; others can ask `/readyz` first ([docs](server/README.md#concurrency-timeouts-cancellation)).
- **Some JSON Schemas are refused now, with a 400 that says why** ([docs](docs/STRUCTURED.md#the-schema-subset)):
  - those that no answer can fit, such as `date` with `maxLength` 9, or an object that always needs another one like itself;
  - those with a property named twice, or with texts that aren't valid UTF-8;
  - a few that the server can't check in full: beside `minimum` and the like, an `enum` number with an exponent or more than 6 decimals; beside `pattern` or `format`, an `enum` text with an escape such as `\"`; and some complicated patterns with a `minLength` above 255.

  With some other schemas the answers can differ from earlier releases (see Fixed).

**New**
- **Larger models on a GPU server that proves what it runs:** gpt-oss-20b and Gemma 4 26B-A4B on AWS's A10G, L4 and L40S machines, and Qwen3.8-27B on the L40S, for example `tie start aws --gpu g6.xlarge --plain-http --model gpt-oss-20b`.  There's no operating system on it and nobody can log in.  AWS vouches for the image, the model and each answer ([docs](docs/ATTESTED-GPU.md)).
- **Answers that follow a JSON Schema, on NVIDIA GPUs too.**  The GPU containers take `response_format`, `logprobs` and `logit_bias`, and the GPU images without an operating system take `response_format`.  It works as on a CPU, and in exact mode the answers and receipts are the same ([docs](docs/STRUCTURED.md#on-a-gpu)).
- **`tie start aws --no-proof` starts a larger model on an NVIDIA GPU, with HTTPS,** such as gpt-oss-20b, Gemma 4 26B-A4B, Nemotron 3.5 Lightning, Qwen4-35B-A3B or Qwen3.8-27B.  It picks a card that suits the model and says what an hour costs before it creates anything.  Such a machine proves nothing about what it runs ([docs](docs/START.md#with-an-nvidia-gpu-without-a-proof)).
- **Ready-made GPU containers for Muse Glimmer 1.5 30B and Gemma 4 31B.**  Muse Glimmer runs on the A10G, L4 and L40S, Gemma 4 31B on the L40S.  Each downloads its model at the first start, 15.7 GB and 18.3 GB, and checks it ([docs](gpu/README.md#images-that-download-their-model)).
- **Qwen4-35B-A3B takes up to 32,768 tokens on NVIDIA's A10G and L4,** in fast mode and exact mode.  By itself the container takes 16,384 in fast mode, and 8,192 in exact mode on the L4.  Set `CTX_LEN` for more.  On the L40S it's 2,048 ([docs](docs/QWEN4.md#on-an-nvidia-gpu)).
- **Gemma 4 26B-A4B and Nemotron 3.5 Lightning run on NVIDIA's RTX PRO 4500 Blackwell,** with the same containers, in fast and exact mode.  On an RTX PRO 6000 they don't start, because they haven't run there ([docs](docs/GPU-OPS.md#mixtures-on-blackwell)).
- **`tie start --off-after 2h` starts a machine that ends by itself,** on all three clouds, also when your computer is off ([docs](docs/START.md#a-machine-that-ends-by-itself)).
- **`tie start` in a company's AWS account:** `--subnet ID` takes a subnet of yours, and there's a list of the rights that it needs ([docs](docs/START.md#in-a-companys-aws-account)).
- **You can check a machine without an operating system before it gets your token.**  With `TIE_ATTEST_OPEN=1` in its user data it shows its proof to anyone who asks, a few times a minute.  Everything else still needs the token.  `tie start` turns it on ([docs](docs/ATTESTATION.md#evidence-without-a-token)).
- **`tie build` makes images without an operating system on your own computer, from your own model:** for NVIDIA GPUs (`--gpu`), for confidential VMs (`--raw amd64-attest`), and as a private AMI in your AWS account (`--ami`).  Until now the GPU ones took a checkout and a compiler.  Beside each image is a file for `tie verify --expect`, with what it has to prove ([docs](docs/build-your-own.md#building)).

**Faster**
- **Mixtures of experts on CPUs** read prompts much faster, in fast mode and in exact mode: Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Gemma 4 26B-A4B, gpt-oss-20b and Nemotron 3 Nano 30B-A3B.  That's on AWS Graviton, and on Intel and AMD CPUs with AVX-512 VNNI ([speeds](docs/BENCHMARKS.md#mixtures-of-experts-on-cpus)).  Exact mode's answers are the same.  In fast mode an answer can differ in places from an earlier release's.
- **Qwen4-35B-A3B on a CPU** writes faster in conversations longer than about 2,050 tokens.  It reads its second file into memory when it starts, if there's room, so the first prompts don't wait for the disk ([docs](docs/QWEN4.md)).
- Qwen3.5, Qwen3.6, Qwen3-Next and Qwen4 write faster on ARM CPUs.
- **Exact mode on NVIDIA GPUs** reads prompts faster:
  - Gemma 4 and Qwen3.5 on the A10G, L4 and L40S ([docs](docs/GPU-OPS.md#exact-attention-for-long-prompts));
  - Qwen3.6-35B-A3B, Qwen3.8-27B and Qwen4-35B-A3B on the L40S;
  - Qwen3, with long prompts, on the A10G and the RTX PRO 4500 Blackwell.
- **Fast mode on NVIDIA GPUs** reads prompts faster ([speeds](docs/GPU-OPS.md#a-chunks-attention-after-a-long-prompt-on-sm86-fast-mode)):
  - on the L4: Llama 3.1 8B, Qwen3-8B, Qwen3.5-4B and Muse Glimmer, long prompts most;
  - on the A10G: the Q4_K_M files of Qwen2.5, Granite and Phi;
  - on the L40S: Muse Glimmer;
  - on all three: Qwen3.5, 3.6, 3.8 and Qwen4, at most prompt lengths.
- Nemotron 3.5 Lightning and Qwen3-30B-A3B write faster on the L4 ([docs](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)).
- gpt-oss-20b writes much faster on a Mac's GPU ([docs](docs/METAL.md#gpt-oss-the-gptoss-program)).
- Answers that follow a JSON Schema are written faster once a text in them has a character such as "é" or "–", if the temperature is above 0 or you ask for `logprobs`.

**Fixed**
- **A receipt from the first moments after a start could belong to a wrong prompt.**  If you asked for one while the server was still loading its model, the prompt could be written as for Qwen3, whichever model it was, and the answer could be nonsense.  Do you keep such receipts?  Replay them: a wrong one doesn't match ([docs](server/README.md#concurrency-timeouts-cancellation)).
- **An answer with a JSON Schema could end with `finish_reason` `stop` and broken JSON,** if a text in the schema has a `pattern` or `format` together with `maxLength` or `minLength`: the text could fill up without matching its pattern.  Every character now leaves room to finish.  With such schemas the answers can differ from those of earlier releases, sampled ones most often.  All others stay the same ([docs](docs/STRUCTURED.md#the-schema-subset)).
- **The same could happen with a recursive JSON Schema,** when an answer reached the limit of 64 levels inside each other: the JSON stopped in the middle.  Now nothing is begun that can't be finished in the levels left.  Only answers that come near the limit can change ([docs](docs/STRUCTURED.md#the-schema-subset)).
- **Parts of a JSON Schema were taken and then ignored.**  They hold now ([docs](docs/STRUCTURED.md#the-schema-subset)):
  - `enum` and `const` beside other keywords.  `{"type": "string", "enum": ["a", null]}` could give `null`; now it gives `"a"`.
  - `additionalProperties` with a schema, for an object with free keys: each value now fits it.
  - Limits without a `type`, such as `{"minimum": 5}`.
  - `maxLength` and `minLength` count an emoji as one character, however it is written.  Half a character, such as `\ud83d` alone, can't come any more; some JSON readers refuse it.
- A JSON Schema with a long `enum`, or with `minItems` above `maxItems` inside each other many times over, took the server longer to read than it should.
- An answer that ran into the server's time limit in the very moment it ended could come back as a whole one with its last words missing.  It is the 504 of every other timeout now.
- **Exact mode on a GPU gave other answers than on a CPU for a few unusual files:** Qwen3.5, Qwen4 and Qwen mixtures of experts whose output matrix (`output.weight`) is in Q4_K.  On a Mac's GPU they're right now.  On NVIDIA exact mode refuses such a file and says why.  None of the files in [MODELS.md](docs/MODELS.md) is one.
- **On a Mac's GPU:**
  - exact mode refused every prompt of a Qwen3.5 or Qwen3.6 mixture whose `ssm_alpha` and `ssm_beta` are in F32;
  - a Qwen4 file whose n-grams have 4 tokens gave wrong answers.  Qwen4-35B-A3B's have 3, so it isn't affected;
  - the GPU ran at full clock while the system mapped a large model file for it.
- **`tie start` and `tie verify`** say sooner what's wrong.  `start` looks at your AWS account's limit before anything else, and prints what to ask for and where.  `verify NAME` says when your own address has changed, and on AWS how to let the new one in.  And `start` can use the name of an earlier `--dry-run`.

**If you build it yourself**
- `tie build --engine FILE` and `--server FILE` take the place of `--from-source`: they build an image with an engine or a server that you compiled.  Its version ends in `+own`, in its receipts too, and `tie verify` says which program isn't the release's ([docs](docs/build-your-own.md#an-engine-that-you-changed)).
- In a checkout, `tie build --row ROW --form server|eval|raw|gpu|container` builds what a release publishes, and `tie build` also makes the containers for AMD's Radeon PRO V710 and for NVIDIA GPUs without NVIDIA's driver ([docs](docs/build-your-own.md#how-our-releases-use-it)).
- A GPU image without an operating system is the same, byte for byte, each time it's built from the same files.
- Building the GPU engine takes much less memory.

## v0.8.7 (December 25, 2026)

**Before you upgrade**
- **The server needs a token now, or it doesn't start.**  If you run the container without one, make a token with `export API_KEY=$(openssl rand -hex 32)`, add `-e API_KEY` to `docker run`, and send it with each request as `Authorization: Bearer $API_KEY`.  Or add `-e NO_API_KEY=1` to stay without.  Nothing changes if you already set `API_KEY`, `API_KEY_FILE` or `TLS_CLIENT_CA`, for the Helm chart, or for `tie-serve` on a Mac at its own address, `127.0.0.1` ([docs](server/README.md#bearer-token)).
- **An empty or unclear setting stops the server.**  It says which one.  That goes for `API_KEY`, `API_KEY_FILE`, `TLS_CERT`, `TLS_KEY` and `TLS_CLIENT_CA` given with nothing in them, and for a switch that is neither yes nor no, such as `TIE_EXACT=y`, which used to mean no.  `1`, `true`, `yes` and `on` are yes; `0`, `false`, `no` and `off` are no.
- **Keep the release that made your receipts.**  The arithmetic of exact mode has a new version, `tie-exact/0.2`, so a receipt from an earlier release doesn't match on this one.  Replay it on the release that made it ([docs](docs/EXACT.md#version)).
- **Nemotron 3 and Granite 4.2 now think before they answer,** as their own templates have it.  Their replies start with the reasoning, then `</think>` and the answer.  Give `max_tokens` room for it, or send `"think": false` (`--no-think` on the command line) to get direct answers as before ([docs](server/README.md#thinking)).
- **A switch that a model can't follow is an error, a 400.**  That's `"think": true` for a model that can't think, `"think": false` for a DeepSeek-R1 distill, and a `reasoning_effort` level for a model that has no such levels (`"none"` means thinking off).  The server used to ignore them.
- **Check signatures with cosign 3.1.3 or newer,** or with 2.6.5 or newer of the 2.x line.  Images, downloads and the Helm chart are now signed with cosign 3, in its new format, and an older cosign may not find or read that.  Signatures of earlier releases stay as they are, and the same commands check them ([docs](docs/DISTRIBUTION.md#what-a-user-runs-to-verify)).
- **If you work from a checkout, run `make tie`.**  The program that checks attestations is now called `tie`, not `tie-attest`, and `scripts/tie verify` won't use the old one.  Its `verify --url` is now `verify --attest`, and its `receipt` is `verify --receipt FILE --evidence DIR`.  `make image-server-multi` and `make image-eval-multi` push only with `PUSH=1`, and `scripts/tie build --row` only with `--push`.  Without it, `scripts/tie` writes the image to a file, and `make` asks which you want.

**Security: check these**
- **Does your container ask for the token?**  In releases up to v0.8.6, a container started with `API_KEY` set to nothing served everyone, without a warning.  That happens when a secret is missing or a variable isn't set in the shell or the compose file.  `API_KEY_FILE=` and `TLS_CLIENT_CA=` with nothing after them did the same: no token, and no client certificate.  To check, ask without a token: `curl -i http://HOST:8080/v1/models` has to answer 401.  If it answers 200, give the container its token and start it again.  The Helm chart makes a token unless you turned that off, and the no-OS images on a cloud refuse requests without one, so neither is affected.
- **Can others reach your server or your `tie`?  Move to this release.**  Releases up to v0.8.6 were built with Go 1.24.7, which has had holes published since, and gets no fixes any more.  Some are in the parts that read requests and TLS connections.  This release is built with Go 1.26.12, where they're closed.  The engines aren't written in Go and don't change.  On a Mac, `tie` needs macOS 12 or newer now.
- **Did you use `scripts/tie verify --url` or `scripts/tie replay --url` on a server that you don't run?  Take a new token.**  Up to v0.8.6, a server that answered with a redirect was followed, and your token went along to wherever it led.  Now a redirect is an error, and so is an answer that doesn't end.
- **Do others send requests to a model on your CPUs?  Move to this release.**  In releases up to v0.8.6, one request could stop the answers for everybody: a `json_schema` with an `anyOf` or `oneOf` where one of the choices is a definition that only refers to itself.  The container went on once the client had hung up, or after `REQUEST_TIMEOUT`, by starting the engine again.  A no-OS image needed a restart.  Now such a schema gets a 400, and so does any other that would keep the engine too long.  It needs the token, unless your server runs without one.  Servers on GPUs, the Mac download among them, don't take a schema and don't have this problem ([docs](docs/SECURITY.md#audit-record)).
- **Do others send requests to your no-OS image?  Move it to this release.**  In v0.7.2 to v0.8.6, a malformed request to `/v1/rerank` could overwrite the memory of the image and crash it.  So could a valid one with `"return_documents": true` and about 1 MB of text full of `<`, `>` or `&`.  Whoever sends it needs the token, unless your image runs without one.  This is about the CPU images with a Qwen3 model, on ARM64 and x86-64.  The containers, the Mac download and the GPU images don't have this problem ([docs](docs/SECURITY.md#audit-record)).
- **Do you run model files from people you don't know?  Move to this release.**  In earlier releases, a GGUF file made for it, with sizes that contradict each other, could overwrite the memory of the GPU containers, the no-OS GPU images and the Mac's GPU engine, and crash them or worse.  They refuse such a file now, with a line that says why.  Files that load today still load.  On ARM64 CPUs there were two mistakes of this kind: a file with rows wider than any real model of ours has, from v0.5.8 on in exact mode, or a mixture of experts that wide, from v0.6.0 on, could overwrite the engine's memory, and crash or hang it or worse.  On x86-64 CPUs a Gemma 4 file made for it could crash or hang the engine, and a Qwen3.5 file in TIE's own `.asmbin` format could fill the machine's memory.  All of it is fixed; GGUF files don't have the last problem ([docs](docs/SECURITY.md#audit-record)).
- **Did you build an image from an address with a login or a signature in it?  Look into `BUILD.JSON`.**  `scripts/tie build` wrote the whole address into that file, which is in the image and which the server gives out at `/v1/build`.  Renew the login if the image is public.  Now the address goes in without it.
- **Did several containers start at once on the volume that a model was downloaded into?  Have the file checked again.**  This is about images that download their model, v0.6.0 to v0.8.6.  Two that went on with the same download wrote into each other's file, and the first one done could say that it had checked the file, and then load a damaged one.  Delete the small file `MODEL.gguf.sha256` beside the model and start this release: it reads the whole model again and refuses a damaged one.  Now one container downloads and the others wait, and what's checked is the file on the disk ([docs](docs/SECURITY.md#audit-record)).
- **Is your server behind a load balancer?  Set `TRUSTED_PROXIES`.**  Clients take turns now: one that fills the queue no longer keeps the others out.  When it's full, a client that has fewer requests in work gets the place of the one with the most, and that one gets a 429 with `Retry-After` for its newest request.  Clients are told apart by their address or client certificate, so behind a load balancer they all look like one, and the queue works as before, until you name its addresses there ([docs](server/README.md#clients-take-turns)).  The no-OS images keep a plain queue, in which one address can't take all places.
- **Did you build the no-OS image for confidential VMs on Azure?  Build it again.**  Azure's host could have made it change its own memory, by the number it gave a VMBus channel or by offering a PCI network card.  We don't publish that image.

**Security: also better**
- One client can no longer keep the others from the server in five ways: by opening connections and leaving them (`MAX_CONNECTIONS`, 2048, is new), by sending a request's body very slowly, by asking for evidence again and again, by asking for the first receipt while the model file is still being read for it, or with long lists for `/v1/embeddings` and `/v1/rerank` ([docs](docs/SECURITY.md#audit-record)).
- One very long word can't hold up the server any more.  In releases up to v0.8.6, a request with a word of 130,000 letters kept the engine busy for more than ten seconds before it was refused, and nobody else got an answer in that time.  This is about models with a byte-level tokenizer, such as Qwen, Llama 3, gpt-oss and Granite, in all containers, images and downloads, for CPUs and GPUs.  The tokens are the same as before.
- A no-OS image restarts by itself when its engine hangs.  Before, it stood still, health checks included, until somebody restarted it.  Now it restarts after two minutes without a step of the engine; a long prompt or a slow machine doesn't count as that.  The console and `/v1/internal/boot` say that it happened and when.  After three restarts in a row it stays down.  Set `watchdog=` in `LLM.CFG`, or `TIE_WATCHDOG=` in the cloud's user data, to another number of seconds, or to `0` to turn it off.  This is in the CPU images for ARM64 and x86-64 and in the GPU images, and needs a machine with two cores or more.  It has run on two CPU instances on AWS; on other clouds, and with a real GPU, it's untested ([docs](docs/BAREMETAL.md#watchdog)).
- `tie replay` and `scripts/tie replay` refuse an answer that programs can read in two ways, with a name given twice or its text under `Choices`.  Before, they compared only the tokens there and said MATCH ([docs](docs/RECEIPTS.md#replaying)).
- `tie replay` and `tie verify` don't hang any more on a file or an answer made for that, with a number of a million digits or a hundred thousand names.
- A download isn't written through links in its volume any more.  Whoever could write to the volume could have the server overwrite another of its files that way, or wait for good at its start.
- A signed `MODEL_URL` keeps its signature.  It isn't written to the log any more, and the server that the address leads on to isn't told it.
- `scripts/tie check` and `scripts/tie build` run a file's chat template in a process with a limit on time and memory, and refuse a jinja2 whose sandbox has a known hole.  Text out of a model file can't move the cursor of your terminal.
- `docker/import`, the image that makes an AMI in your own AWS account, takes Debian's security updates when it's built.
- `scripts/tie verify --image --rerun` doesn't follow a link that the engine in the image leaves in place of its scores.  It led to a file on your computer.

**New models and new places to run them**

| Model | On CPUs, ARM64 and x86-64 | On NVIDIA's A10G, L4 and L40S, in the container | From this file |
|---|---|---|---|
| Muse Glimmer 1.5 30B, text ([docs](docs/MODELS.md#muse-glimmer-gguf)) | new: fast and exact, about 16 GB of memory | new: fast and exact ([docs](docs/GPU-OPS.md#muse-glimmer)) | Meta's Q4_K |
| Qwen3.8-27B ([docs](docs/MODELS.md#what-has-been-run)) | new: 26 GiB of memory | new: fast, and exact on the L40S; exact mode needs 35 GB, more than the A10G and L4 have ([docs](docs/GPU-OPS.md#qwen38-27b)) | CPUs: Unsloth's UD-Q4_K_M.  GPUs: LM Studio's Q4_K_M |
| Nemotron 3.5 Lightning 30B-A3B ([docs](docs/MODELS.md#nemotron-3-nano-mamba-2-hybrid-gguf)) | new: fast and exact, about 19 GB of memory, without tools | new: fast and exact, also on a 24 GB card ([docs](docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)) | ggml-org's Q4_0, 18.9 GB |
| Ornith-1.5-9B ([docs](docs/MODELS.md#what-has-been-run)) | new: 6.5 GiB of memory | no | its Q4_K_M |
| Inkling 2 Mini, text ([docs](docs/MODELS.md#inkling-2-gguf)) | new: fast and exact, about 17 GB of memory | no | Unsloth's UD-Q4_K_M |
| Gemma 4 12B, 26B-A4B and 31B | as before | new: fast and exact, the 31B on the L40S only ([docs](docs/GPU-OPS.md#gemma-4-12b-31b-26b-a4b)) | 26B-A4B: Unsloth's UD-Q4_K_M, which fits a 24 GB card with a context of 32,768 tokens |
| gpt-oss-20b | as before | new: fast and exact ([docs](docs/GPU-OPS.md#gpt-oss-on-sm86)) | ggml-org's MXFP4 |
| Qwen3.6-35B-A3B | as before | new: fast and exact ([speeds](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)) | Unsloth's UD-Q4_K_M |
| Nemotron 3 Nano 4B | as before | new: fast and exact ([docs](docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)) | NVIDIA's Q4_K_M |
| Qwen4-35B-A3B | as before | new: exact, with a context of 2,048 tokens ([docs](docs/QWEN4.md#on-an-nvidia-gpu)) | Unsloth's UD-IQ4_XS |

- **Ready-made GPU containers** for the A10G, L4 and L40S have gpt-oss-20b, Gemma 4 26B-A4B, Qwen3.8-27B, Qwen4-35B-A3B and Nemotron 3.5 Lightning.  Each downloads its model at the first start, 12 to 32 GB, checks it against the SHA-256 in the image, and keeps it in the volume that you give it (`-v tie-models:/models`).  A download that was cut off goes on where it stopped.  All five ran on these three cards ([which image](gpu/README.md#images-that-download-their-model)).
- For the other models of this table, `scripts/tie build MODEL.gguf --form container --gpu nvidia-linux` makes the container.  For Nemotron 3 Nano 4B, use `scripts/gpu/container.sh`.  In exact mode, each gives the CPU engine's answers.
- **On other NVIDIA cards** Muse Glimmer and gpt-oss are refused, because they haven't run there.  Nemotron 3 Nano 4B and Nemotron 3.5 Lightning have no exact mode there, and other files of Lightning don't start on a GPU yet.  Qwen4 runs in fast mode.
- `reasoning_effort` sets how long Muse Glimmer thinks.  Qwen3.8 takes it with `--think` or `"think": true`: `xhigh` (its default), `medium` or `low`.
- Lightning in fast mode was faster than llama.cpp, reading and writing, on every CPU we tried, from AWS Graviton, Intel and AMD ([speeds](docs/BENCHMARKS.md#nemotron-35-lightning-30b-a3b-q4_0)).  So it is on the A10G and L40S.  On the L4 it reads faster than llama.cpp and writes as fast ([speeds](docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)).
- You download Inkling's file yourself.  There's no ready-made image with it, and Thinking Machines' use policy applies to the weights.
- Ornith-1.5-35B-A3B and the 9B and 27B files of Qwen3.5 and Qwen3.6 load on CPUs too, but no real one was tried there.  NVIDIA GPUs don't start with Ornith's files.  The CPU engines also read Q4_0 matrices in GGUF files, for every model family.
- **gpt-oss-20b runs on a Mac's GPU,** in fast mode and exact mode: `tie-serve gpt-oss-20b-MXFP4.gguf`, with ggml-org's file.  You download the file yourself.  Its speed isn't where we want it yet: on a busy Mac, TIE read prompts a little faster than llama.cpp, but wrote more slowly ([docs](docs/METAL.md#gpt-oss-the-gptoss-program)).
- **NVIDIA's Blackwell cards** run the GPU container, with Q4_K_M files of Qwen3, Qwen3.5 and Qwen3.5-35B-A3B.  It's the same image as for the other NVIDIA cards, and it picks the kernels by the card.  Exact mode works there for Qwen3 and Qwen3.5.  It was checked on an RTX PRO 6000, and with Qwen3-4B on an RTX PRO 4500 ([speeds](docs/GPU-OPS.md#the-sm120-build-blackwell)).  With any other model, `TIE_EXACT=1` stops the container, and it says why.  The container itself ran on an RTX PRO 4500 with Qwen3-4B, in fast mode.  gpt-oss-20b, Qwen3.6-35B-A3B, Gemma 4 26B-A4B, Nemotron 3 Nano 4B and Nemotron 3.5 Lightning don't start on these cards yet.  Give the card to one container ([docs](gpu/README.md#the-gpu-container)).
- **AMD's Radeon PRO V710 on Azure** (Standard_NV24ads_V710_v5) has a container too, with Qwen3-4B or Qwen3-8B, in fast and exact mode.  It ran on such a machine.  In exact mode it gave the CPU's answers there, and receipts replayed both ways.  Qwen3-4B's image comes with the release, signed.  Qwen3-8B's you build yourself ([docs](docs/GPU-AMD.md#the-container)).
- **Without an operating system,** `scripts/tie build --gpu` makes images of Muse Glimmer 1.5 30B, gpt-oss-20b, Qwen3.8-27B (for the L40S) and Qwen4-35B-A3B (with `--ple`), with the container's prompts and replies ([docs](gpu/README.md#what-the-images-serve)).  The model file can be larger than the machine's memory when the image starts from an NVMe disk, as on AWS.  The image checks every piece it reads a second time against the first reading, and stops if one has changed.

**Faster**
- **Exact mode on NVIDIA's A10G, L4 and L40S** reads prompts and writes faster, with the same answers.  Prompts of a few hundred tokens gain with every Q4_K_M and Q8_0 file, Qwen3.5's most ([speeds](docs/GPU-OPS.md#exact-prompt-matrices-through-shared-memory)).  Long prompts gain more, and writing after them: SmolLM2-1.7B, Qwen2.5-0.5B and Phi-4-mini most of all, and Llama-3.2-1B, Qwen3-4B and models of their shapes ([speeds](docs/GPU-OPS.md#exact-attention-for-long-prompts)).  So do Qwen3-30B-A3B and Qwen3.5-35B-A3B on the L40S ([speeds](docs/GPU-OPS.md#mixture-of-experts-ops-14-16)).
- **Fast mode on these cards reads prompts faster:**
  - on the L40S with every model, most of all prompts of a few hundred tokens, and on the A10G with every model a little ([docs](docs/GPU-OPS.md#the-state-block-in-the-cards-memory));
  - on the A10G also with the Q4_K_M files of Qwen3, Llama and Mistral, and on the L4 with those of 7B and 8B models ([speeds](docs/GPU-OPS.md#l4-prompts));
  - on all three with Qwen3-30B-A3B, and on the L4 and L40S with Qwen3.5-35B-A3B ([speeds](docs/GPU-OPS.md#mixture-of-experts-ops-14-16));
  - long prompts on all three, on the A10G most ([speeds](docs/GPU-OPS.md#a-chunks-attention-after-a-long-prompt-on-sm86-fast-mode)), and most of all with Qwen4-35B-A3B.
- **It writes faster there too,** after a prompt of more than a few hundred tokens, and the longer the prompt, the more it gains: Llama, Mistral, Qwen2.5, Qwen3, Phi and Granite models, Qwen3-30B-A3B, and Qwen3.5 and 3.6 ([speeds](docs/GPU-OPS.md#one-token-after-a-long-prompt-on-sm86-fast-mode)).
- On the A10G and L4, Qwen3.5-35B-A3B reads long prompts faster in both modes, if the card has room for it beside the context.  A context that the container finds by itself may be up to an eighth smaller for it.
- Qwen4-35B-A3B can write faster on these cards with `TIE_DRAFT=1` in the GPU container: it guesses the token after the next one with an extra layer in its file, and computes two tokens in one pass.  It's off otherwise, and the answers are the same with it.  It gains most on code and arithmetic, and little on a story, which an A10G writes more slowly with it in fast mode ([docs](docs/QWEN4.md#drafting)).
- On Azure's Cobalt 100 (Neoverse N2: the Dpsv6, Dplsv6 and Epsv6 sizes), prompts are read faster and answers written faster, most of all prompts of 4-bit files in exact mode.  The engine didn't know the chip and took the kernels it keeps for unknown ones.  The answers are the same.  Exact mode takes somewhat more memory for a Q4_K_M file.  It was measured with up to 4 threads on GitHub's runners, not on Azure's own sizes ([speeds](docs/BENCHMARKS.md#neoverse-n2-azure-cobalt-100-december-24-2026)).
- The no-OS GPU image reads the model faster on AWS: with its own disk driver, many requests at a time, up to what the disk and the machine give.  It then measures it itself, with the same values as before, so `tie verify` and your expected values work as they did ([which disk to order](gpu/README.md#the-bare-metal-gpu-image-bm_gpu), [what is measured when](docs/ATTESTATION.md#on-awss-gpu-instances)).

**Easier to start, and to build your own**
- **`tie start`** creates a TIE server on a confidential VM in your own Azure, Google Cloud or AWS account, checks its proof, asks it a question and checks the signed answer.  `tie list` shows what is there, and `tie stop` deletes it and looks again.  `--dry-run` only shows the commands.  With `--no-os` (Azure, Google Cloud) or `--gpu g6.xlarge` (AWS) it starts the image without an operating system.  When AWS has no room for the machine, `--wait` asks again until it has.  It starts this release's own images of Qwen3-4B, and with `--gpu` of Qwen3.5-4B too.  With `--no-os` it needs an image of your own.  Before this release it ran, with images built for the test, on Azure, with the container and with `--no-os`, on Google Cloud with the container, and on AWS with the container and with `--gpu` on g5.xlarge, g6.xlarge and g6e.xlarge ([docs](docs/START.md), [the GPU server step by step](docs/ATTESTED-GPU.md)).
- **`tie build`** makes a container image of a model of your own without a checkout, a compiler or Python.  It puts your GGUF file beside the engine and the server that the release published, and the files, settings and labels are those of `scripts/tie build`.  For the reference answer it needs Linux, Docker or Podman.  `--gpu nvidia-linux --form container` makes the container for NVIDIA GPUs, which hasn't run on a card yet.  The other GPU images, AMIs and a changed engine still need `scripts/tie build` ([docs](docs/build-your-own.md#tie-and-scriptstie)).
- **The rest of `scripts/tie` is in `tie` too, without Python:** `tie replay`, `tie check`, `tie raw-memory`, `tie chip`, and `tie verify` with `--url`, `--image` or `--model`, with the same options, output and exit status.  `scripts/tie check`, `raw-memory` and `verify` now run the compiled `tie` when it is there ([docs](docs/RECEIPTS.md#replaying)).
- The GPU containers have an SBOM, provenance and a signed attestation of the model inside, as the CPU images do.  They're also at `public.ecr.aws/jpr5/tie`, under the same tags ([which image for which card](gpu/README.md#the-gpu-container)).
- **An upgrade of a container downloads only what changed,** as long as the model is the same.  The model is a layer of its own, and from this release on that layer stays the same.  The upgrade to this release still downloads it once more.
- The Helm chart takes a `strategy` for updates, and has example values for the V710 and for the GPU containers that download their model, which haven't run on a cluster yet.
- An image that downloads its model says when the disk is too small for it, and how much is missing, before it downloads anything.  And it no longer follows an address that leads on to plain HTTP.  It answers `/healthz` without a break until the server runs, also while it checks the file after the download.  Before, it was silent while it read the file again, and with a large model on a slow disk Kubernetes could take that for a hang.
- The no-OS GPU image switches its machine off by itself with `TIE_OFF_AFTER=MINUTES` in the user data, so that a test machine doesn't run on ([docs](docs/BAREMETAL.md#settings-from-the-user-data)).

**Proof of what runs, and of an answer**
- **On AWS, the no-OS images can prove what they run,** with NitroTPM: the GPU image on an A10G, an L4 and an L40S, and the CPU image on Intel, AMD and Graviton instances.  AWS signs which image, model and settings the instance started, for a GPU also which firmware, and that an answer came from it.  Know the limits: AWS vouches for this, not a chip maker.  Nobody vouches for the GPU itself.  The CPU instance isn't a confidential VM, and AWS can read its memory.  And the image has no TLS, so others on the way can read the chat, though they can't change it unnoticed.  `tie verify` needs `--attest-platform nitrotpm`.  `--expect` takes one file with everything the image has to prove, and the build writes it beside the image ([GPU](docs/ATTESTATION.md#on-awss-gpu-instances), [CPU](docs/ATTESTATION.md#on-awss-cpu-instances)).
  - Receipts need exact mode: `TIE_EXACT=1` on the GPU image.  The x86-64 CPU images have it, and the ARM64 images start in fast mode.
  - The CPU image's AMI has to be registered with a TPM.  Ours are from this release on, and an older AMI can't get one.  An AMI with a TPM starts only on instance types that AWS gives one.  While a GGUF model loads, the image needs room for the file and the engine's copy; without it, it starts as before and gives no evidence.
- **The no-OS image attests on Intel TDX:** on Google Cloud, run on a c3-standard-4, and on Azure, run on DC2es_v6 and DC4es_v6 ([docs](docs/BAREMETAL-X86.md#intel-tdx-on-azure)).  It's the image you build for confidential VMs.  `tie verify` checks the cloud's firmware, the boot file, the settings and the model, and it now takes `--efi`, `--image-digest` and `--config` itself ([docs](docs/BAREMETAL-X86.md#intel-tdx-on-google-cloud)).
- That image can prove that an answer is its own.  `tie verify --attest URL --receipt ANSWER --request REQUEST` asks the hardware to sign for that receipt, and fails if anybody changed the request or the answer on the way.  It keeps nothing secret, because the image has no TLS.  It ran on Azure, on an AMD machine; on Intel TDX so far only under QEMU ([docs](docs/RECEIPTS.md#receipts-of-the-no-os-image)).  Its evidence for a nonce alone doesn't show that your chats are answered by the machine that attests.  For that, check a receipt, or run the server in a container with TLS ([docs](docs/ATTESTATION.md#the-bare-metal-image)).
- It measures a GGUF model too.  It used to measure `.asmbin` files only, so with a GGUF file `tie verify` failed.  Build the image again for this ([docs](docs/ATTESTATION.md#the-bare-metal-image)).
- It answers requests for evidence in the order they came.  On Azure a new report takes up to about two seconds, so requests that come faster wait for each other.  Chats go on meanwhile.
- It runs with plain AMD SEV on Google Cloud, with its memory encrypted.  It ran on an n2d-standard-2 with a small test model.  It proves nothing there yet: `/v1/attestation` has no answer on such a machine.  With SEV-ES, or SEV-SNP without a paravisor, it says so and stops ([docs](docs/BAREMETAL-X86.md#amd-sev-on-google-cloud)).
- **Google Cloud's g4-standard-48,** a Confidential VM with an NVIDIA RTX PRO 6000: Google vouches for the VM and NVIDIA for the GPU.  TIE still computes the answers there on the CPU.  The server needs `ATTEST_PLATFORM=google-vtpm`, and `tie verify` takes this evidence only with `--attest-platform google-vtpm`.  The evidence names your Google Cloud project and the VM in clear text ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
- **`tie verify` is stricter.**  For AMD's chips it goes by AMD's security bulletins: it fails when the host could have forged the report, and otherwise a warning names the fixes that are missing.  Azure's chips in westus lack the four newest.  With `--fetch-certs` it also checks AMD's revocation list ([docs](docs/ATTESTATION.md#amds-firmware-levels)).  For the no-OS image it now fails, where it used to warn, when more than one program booted and you don't give it the image to compare with, and on Azure when the drivers loaded before the image (PCR 2) aren't ones you pinned or ones TIE has seen there ([docs](docs/ATTESTATION.md#the-boot-drivers-on-azure)).
- For an NVIDIA GPU's report, `tie verify --fetch-certs` gets NVIDIA's reference values and checks the GPU's firmware against them, and asks NVIDIA whether a certificate was revoked.  You can keep NVIDIA's answers and check later without a network ([docs](docs/ATTESTATION.md#nvidia-gpu-reports)).
- `tie verify --attest` and `--receipt` take the model file you expect: `--model FILE`, or `--model-sha256`.  For Qwen4's second file, the PLE table, it's `--ple` or `--ple-sha256`.  `tie replay --url` takes `--model` and `--ple` too, and compares your files with the receipt ([docs](docs/RECEIPTS.md#replaying)).
- **Receipts on a Mac's GPU:** `"receipt": true` works with `tie-serve` in exact mode (`TIE_EXACT=1`), for every model that runs there.  They're the CPU's receipts byte for byte, so `tie replay` checks a Mac's answer on a CPU, and the other way round ([docs](docs/RECEIPTS.md)).
- A receipt has the fingerprint of the answer's text, `output.text_sha256`.  `tie verify --receipt` compares it when you give it the whole answer, so a changed word shows without a replay.  Earlier receipts still verify, and the check then says that they don't cover the words ([docs](docs/RECEIPTS.md#the-text)).
- The no-OS images for x86-64 take `prompt_date`, so `tie replay` works on them with gpt-oss and Muse Glimmer ([docs](docs/RECEIPTS.md#receipts-of-the-no-os-image)).

**Exact mode**
- It treats a number inside the model that is too small to matter as 0, by one rule on every chip ([docs](docs/EXACT.md#too-small)).  Ordinary answers stay as they were: all 175 reference answers, from 36 model files, came out the same as with 0.1.  Apple GPUs now give the CPU's bytes for extremely small numbers too, and read prompts slightly more slowly in exchange.
- `/v1/decide`, `/v1/rerank` and `/v1/embeddings` can give slightly different numbers for a file with Q6_K tensors, such as a Q4_K_M file.  They now read the same form of the weights for every token.

**Fixed: ask again if this was you**
- **Qwen3.5-27B, Qwen3.6-27B and other files of that size on an NVIDIA GPU, in fast mode, v0.8.0 to v0.8.6.**  The answers were wrong, without a warning.  Don't use what it wrote.  Unsloth's Q4_K_M file of Qwen3.5-27B is one, LM Studio's of Qwen3.6-27B another.  It was so on every card, the A10G, L4 and L40S.  The kernels are corrected, and were checked with Qwen3.8-27B on all three and with those two files on the L4.  Exact mode always refused such a file.  Smaller Qwen3.5 files and Qwen3.5-35B-A3B aren't affected, and neither are CPUs and Apple GPUs.
- **A Qwen3 file with YaRN scaling on an NVIDIA GPU, up to v0.8.6,** such as Unsloth's Qwen3-8B-128K.  It ran without that scaling, in fast and exact mode.  Its answers were wrong, and its receipts don't replay on a CPU.  Files without YaRN aren't affected, and CPUs always applied it.
- **An empty, shortened or wrong answer with status 200 from an NVIDIA GPU, v0.8.0 to v0.8.6.**  You could get one when the engine had no kernel for a step, or when the GPU stopped answering.  Now the request ends with an error: status 500, code `engine_error`.  A stream ends with the same error, and there's no receipt.  Since v0.8.4 the container's engine restarts in that second case, but the no-OS image doesn't.  The console or the container's log had a line about it, `ops: no kernel for an op` or `ops: GPU timeout`.
- **Exact mode on an NVIDIA GPU with a file that mixes weight types inside a layer in an unusual way:** `attn_q`, `attn_k` and `attn_v` of different types, or `ffn_gate` and `ffn_up`.  It didn't give the CPU's answers.  The usual Q4_K_M, Q6_K and Q8_0 files were right, and so was fast mode.

**Fixed**
- When the model's output contains a NaN or an infinity, the request ends with an error: status 500, code `output_not_finite`.  A stream ends with the same error.  Before, you got an answer made from it.  A damaged model file is the likely reason.  On NVIDIA and AMD GPUs, fast mode looks for one when it loads the file.
- Fast mode with a Q4_K file on NVIDIA's A10G, L4 and L40S no longer reads a place in the GPU's shared memory that nothing has written, which could happen when a short prompt met a small matrix.  A test found it.  We know of no wrong answer from it.
- gpt-oss with a `response_format` gives the JSON in `content`.  `content` came back empty.
- In a conversation with Nemotron 3 or Granite 4.2, spaces and newlines in front of an earlier reply stay in the prompt, as their templates have it.
- On a Mac, `tie-serve` starts a Qwen4 model with its second file, the PLE table.  In v0.8.6 it stopped with "needs its PLE table", unless you set `PLE_PATH=TABLE.gguf` yourself ([docs](docs/METAL.md#running-qwen4)).
- `tie verify` says so when a server measures something that this version of `tie` doesn't know, and asks you to update it.  It still doesn't pass.  And it compares a Qwen4 model's PLE table with the build manifest's.  Before, it only compared the receipt's table with the measured one.
- `scripts/tie replay --engine` no longer hangs with a model that takes long to load.  `tie replay` never did.
- `scripts/tie check --template-as` works without jinja2, as its message says.  The template is replaced, and the comparison is left out.
- `scripts/tie build` labels the image of a model of your own with your licence (`LicenseRef-Weights`).  It said Apache-2.0, whatever the model's licence was.
- `scripts/tie build` makes a disk image from a model file that is a link, such as one in Hugging Face's download folder.  It stopped with `mkimage: cutting ... failed`, or for want of space.
- The GPU containers carry the license of the Go code in their server, in `/licenses`.  It was missing from v0.8.4 to v0.8.6.

## v0.8.6 (December 23, 2026)

**A bug-fix release.  Upgrade and ask again if you use `/v1/decide` on an ARM CPU with a Q8_0 file of Granite 4.0-H or Nemotron 3.**

**Fixed**
- On ARM CPUs, `/v1/decide` gave wrong probabilities for Q8_0 files of Granite 4.0-H and Nemotron 3, from v0.7.0 to v0.8.5: for every question after the first in a request, and for the options after one of several tokens.  A server started with `SLOTS=1` was right.  If you saved decisions from them, ask again.
- A sampled answer can no longer contain a token that you banned or that the format you asked for (`response_format`) rules out.  With `top_p` at 1 it could, very rarely.
- An extremely small `temperature` gives the same answer as 0.  It gave wrong text.
- A Qwen3.5 answer can't turn into nonsense any more when a number inside the model gets extremely small, on CPUs and in exact mode on NVIDIA and Apple GPUs.  The fault was found in the code, and hasn't been seen with a real model.
- The last three fixes, for sampled answers, small temperatures and Qwen3.5, change exact mode too, but only answers that were wrong.  Its arithmetic is still `tie-exact/0.1`, and every other answer is the same as before.  To check a receipt from an earlier release, replay it on that release.  On this one, `tie replay` says when a corrected fault can be why the answers differ ([what was corrected](docs/EXACT.md#corrections-to-01)).
- A damaged model file in TIE's own format (`.asmbin`), whose layers don't start where they should, is refused.  It used to load and give wrong answers.
- On NVIDIA GPUs, `max_tokens` may be larger than the context, as on the CPU, and the answer ends when the context is full.  Such a request got a 400.
- The tool that measures a model's quality, `scripts/eval_quant.py`, no longer mixes up two models with the same file name, and skips a text too short to score.  It and `scripts/make_imatrix.py`, which prepares a model for 4-bit weights, stop instead of writing a file from bad numbers or from no text.

## v0.8.5 (December 23, 2026)

**Upgrade `tie verify` and `tie-attest` first, then check your servers again.**  Up to v0.8.4 it could pass without holding a server to everything you asked for, above all with the no-OS image on Azure.  After you check out v0.8.5, run `make tie-attest` again: `tie verify` won't use one from another release.  It's the tool that changed: your servers and images stay as they are, and evidence you saved can be checked again.

**Changed**
- `tie verify` now fails where it used to pass ([docs](docs/ATTESTATION.md#verifying)):
  - the no-OS image on Azure, unless the image you gave is all that booted;
  - an engine that isn't the manifest's, on every platform;
  - a confidential VM set up so that it can be migrated;
  - an Azure server whose hardware report wasn't made for this check;
  - Intel's collateral past the date Intel gave it.  For evidence saved longer ago, add `--at` with the day you saved it, or `--fetch-certs`.
- `tie verify` stops with status 2 instead of leaving an option out: an empty value (often a shell variable that isn't set), one given twice, a stray word, options that don't go together (`--attest` or `--receipt` with `--url`, `--image` or `--model`), or nothing to check.  Also when `--save` can't write, and when the server redirects.
- `tie verify --image --rerun` exits with status 3 when there's nothing to run again.  It used to exit with 0.
- `tie verify` warns when it compared something with nothing: the server binary, the engine, the manifest, `LLM.CFG`, or, on AWS, the boot drivers.
- `tie replay` compares the whole answer, not just its text.
- `scripts/tie replay` exits with status 2 when it can't read the receipt, the request or the server's answer.  It used to exit with 1, which means "no match".  It also refuses `--engine` together with `--url`.
- `scripts/dist/verify.sh --raw` fails when the signature file isn't beside the download.  It used to pass on the checksum alone, which doesn't show who made the file ([docs](docs/DISTRIBUTION.md#what-a-user-runs-to-verify)).
- The no-OS x86-64 image keeps one copy of the model in memory.  Qwen3-4B runs in 4.2 GiB, and Qwen3-8B in 7.8 GiB, so a 16 GiB machine is enough for it ([sizes](docs/DISTRIBUTION.md#instance-sizes)).
- On AWS's confidential VMs, `tie verify` doesn't warn any more about a launch measurement that TIE has seen there: the line says where and when.  Any other value is still a warning ([docs](docs/ATTESTATION.md#awss-launch-measurements)).
- On Azure, `tie verify` now fails when the launch measurement isn't one you gave or one TIE has seen there.  It used to pass with a warning, though without that check nothing shows that Azure's own vTPM made the evidence.  The line gives the value and the option to pin it ([docs](docs/ATTESTATION.md#azures-launch-measurements)).
- On Google Cloud's Intel TDX, `tie verify` now fails when you give `--rtmr` without `--tdx-measurement`.  On their own, RTMR values can be put there by anyone's firmware.  The line gives the value to add ([docs](docs/ATTESTATION.md#what-an-unknown-launch-measurement-leaves-open)).

**Added**
- Exact mode for Qwen3-30B-A3B and Qwen3.5-35B-A3B on NVIDIA's A10G, L4 and L40S, with the CPU's bytes.  Other GPUs refuse it ([docs](gpu/README.md#what-the-images-serve)).
- `tie verify --server-sha256` and `--engine-sha256` hold a server to the programs you built.
- Receipts on NVIDIA GPUs, in the container and with no operating system.  They're the CPU's receipts byte for byte, so one made on either replays on the other.  The no-OS image has to be a new one ([docs](docs/RECEIPTS.md)).
- Exact mode on the L4 and L40S for every other model file that has it on the A10G, checked against the reference answers ([what was checked](gpu/README.md#what-the-images-serve)).
- The GPU container runs on a Tesla V100 with NVIDIA's 580 driver: Qwen3 Q4_K_M in fast and exact mode, Llama 3 in fast mode.  It picks the card's kernels itself, and `tie build` says whether your file runs there ([docs](gpu/README.md)).
- Attestation and signed receipts on Azure's Intel TDX machines, run on DC2es_v6 and DC4es_v6.  You need a new server image and the new `tie verify` ([docs](docs/ATTESTATION.md#azure)).
- Qwen4-35B-A3B on NVIDIA GPUs with 24 GB, in the container and in fast mode, from Unsloth's UD-IQ4_XS file ([docs](docs/QWEN4.md#on-an-nvidia-gpu)).
- A download for Macs with Apple silicon, on the Mac's own GPU: no Xcode, macOS 26 or newer.  We've run it on an M5; tell us how it does on older chips ([docs](docs/METAL.md#the-download)).
- The no-OS x86-64 image runs on Google Cloud's C3, C4, N4 and C4D, beside N2 ([docs](docs/BAREMETAL-X86.md)).
- Small models on NVIDIA GPUs, in fast and exact mode: Llama-3.2-1B, Granite 3.1-2B, 4.1-3B and 4.2-3B, SmolLM2-1.7B, and Qwen2.5-0.5B from its Q8_0 file ([what was checked](gpu/README.md#what-the-images-serve)).

**Fixed**
- **Rebuild your own no-OS CPU image if it isn't Qwen3 or Qwen3.5.**  An image made with `tie build --raw` from another model family wrote chat prompts in Qwen3's format: it refused every chat, or (Gemma 4, gpt-oss, Phi-4-mini, DeepSeek-R1 distills) answered from a wrong prompt.  Each family now gets its own format, and `tie build --raw` refuses a file whose format it doesn't know.  The images we publish were never affected.
- `tie build --raw` works from an x86-64 or ARM64 Linux host with nothing but Docker and the disk tools installed, and says how much memory the model needs, worked out from its file.
- The GPU engine reads a model file larger than the machine's memory.  It said "cannot read the model file", on a g5.xlarge with either mixture of experts.
- On Azure, a second check within about two seconds of the first could get the earlier report, which `tie verify` refuses.  The server now waits for a fresh one.
- The GPU engine refuses a model file that was cut short, instead of reading past its end.
- On NVIDIA GPUs an answer ends when the context is full, as on the CPU.  A request whose prompt and `max_tokens` together were longer than the context got a 400.
- `tie build` and `tie check` take files with IQ4_XS tensors, and `tie build --gpu` refuses a file the GPU engine doesn't read before building anything, naming the tensor.
- When the GPU is out of memory, the engine says so and how much was missing.  It could say "no kernel for an op".
- When a model doesn't fit in memory, the no-OS x86-64 image says how much it needs and how much there is.
- On Google's C3 the no-OS image's clock ran too fast, so timeouts came early.
- When the no-OS x86-64 image can't start on Google Cloud, it stays up for a minute so you can read why in the serial log.
- `/v1/decide` gave wrong probabilities for every question after the first, and for the options after one of several tokens.  This was Granite 4.0-H and Nemotron 3 on x86 from v0.7.0, and Qwen4 on every CPU and Qwen3.5 and Qwen4 on Apple GPUs from v0.8.0.  If you saved decisions from them, ask again.
- Qwen4 on ARM with a draft model could write other text than without one.
- On Apple GPUs, exact mode could differ from the CPU in the last bits of a Qwen3.5 answer ([docs](docs/METAL.md#subnormals)), and Qwen3 files with YaRN scaling were read without it.

## v0.8.4 (December 23, 2026)

**Upgrade `tie verify` first.**  From v0.6.2 to v0.8.3 it could pass without checking some of the values you gave it: `--pcr`, and on AWS and Google Cloud `--efi`, `--image-digest` and `--config`.  Now those are checked, or the command fails and says why.

**Added**
- Receipts: add `"receipt": true` to an exact-mode request, run it again later with `tie replay`, and get the same bytes.  On a machine that attests, the server signs them, and `tie verify --receipt` checks one offline ([docs](docs/RECEIPTS.md)).
- Attestation on Intel TDX (Google Cloud) and AWS Graviton, beside AMD SEV-SNP ([docs](docs/ATTESTATION.md)).
- NVIDIA GPUs in an ordinary container: `docker run --gpus all`, or Kubernetes.
- Llama 3.x, Qwen2.5, Mistral v0.3, Phi-4-mini, Granite 4.1, Qwen3-Embedding and Qwen3-Reranker on NVIDIA GPUs, in fast and exact mode.  Qwen3-30B-A3B and Qwen3.5-35B-A3B in fast mode ([what was checked](gpu/README.md#what-the-images-serve)).
- Models over 4 GB with no operating system, on CPUs and NVIDIA GPUs.
- Reference answers for all 22 model families, to check your own server against ([docs](docs/EXACT.md#reference-answers)).
- Exact mode's arithmetic has a version, `tie-exact/0.1`, in receipts and `/metrics`.

**Fixed**
- Granite 4.0-H 4-bit files gave wrong exact-mode answers on ARM, from v0.8.0.  If you saved answers from them, record them again.
- The x86 engine hung on Intel TDX machines, from v0.5.5.
- A model the GPU engine can't run stops the container and says why.

## v0.8.3 (December 22, 2026)

**Added**
- Exact mode on NVIDIA GPUs: Qwen3-4B and Qwen3.5-4B give the CPU's bytes on the A10G, L4 and L40S.  Set `TIE_EXACT=1`.
- Qwen4-35B-A3B on ARM and x86 CPUs, from source.

**Fixed**
- On an L4 or L40S, prompts one token longer than a multiple of 512 got a wrong first word.
- Qwen3.5 stopped after 1,024 tokens under Linux with NVIDIA's driver.

## v0.8.2 (December 21, 2026)

**Added**
- NVIDIA GPUs: Qwen3-4B and Qwen3.5-4B boot on the A10G, L4 and L40S with no operating system and no CUDA, on AWS and Google Cloud.
- Qwen3-30B-A3B on ARM and x86 CPUs, from source.
- Tuned kernels for the CPU cores in NVIDIA's GB10.

**Changed**
- The container mirror on AWS moved to `public.ecr.aws/jpr5/tie`.

**Fixed**
- 8-bit models on x86 CPUs that have AVX but not AVX2.

## v0.7.2 (December 12, 2026)

**Added**
- Images with no operating system for Qwen3-4B, Qwen3.5-4B, Qwen3-Embedding and Qwen3-Reranker, on AWS, Azure and Google Cloud.
- A damaged model file stops the start.

## v0.7.1 (December 10, 2026)

**Added**
- Containers for Granite 4.0-H micro, Granite 4.1 3B, Granite 4.2 3B, Nemotron 3 Nano 4B, Gemma 4 E2B and E4B, and gpt-oss-20b.
- Public images on Azure and Google Cloud.

## v0.7.0 (December 9, 2026)

**Added**
- Attestation on AMD SEV-SNP: `tie build --attest`, on Azure, AWS and Google Cloud.
- Context up to 128K tokens.
- Gemma 4 E2B, E4B and 26B-A4B, gpt-oss-20b, Qwen3-Next, Granite 4, and Nemotron 3 Nano 4B and 30B-A3B.
- `tie chip`, which shows what TIE detects about your CPU and what it picks.

## v0.6.2 (December 8, 2026)

**Added**
- Gemma 4 12B container.

**Fixed**
- Two ways a request could take the server down.

## v0.6.1 (December 8, 2026)

**Added**
- `tie build`: your own fine-tuned model in the same images TIE ships.
- Helm chart, structured output from a JSON schema, and speculative decoding with a draft model.
- x86 images with no operating system on Azure and Google Cloud.

## v0.6.0 (December 7, 2026)

**Added**
- Qwen3.6-35B-A3B on ARM and x86.
- Many requests at once in the image with no operating system.
- A container for every model family.

## v0.5.8 (December 6, 2026)

**Changed**
- The image with no operating system is hardened: memory is never both writable and executable, with guard pages, SYN cookies and unpredictable TCP sequence numbers.

## v0.5.7 (December 5, 2026)

**Changed**
- Prompts read faster on Intel CPUs with AMX, and in exact mode on ARM.

## v0.5.6 (December 4, 2026)

**Changed**
- Exact mode has new arithmetic, so its output differs from v0.5.5 in the last digits.
- ARM and x86 have the same modes: `--exact`, `--fast` and `--fast-prompt`.

## v0.5.5 (December 3, 2026)

**Added**
- `/v1/embeddings` and `/v1/rerank`.
- SmolLM2, Granite 3.x and Phi-4-mini.  Larger Qwen3, Qwen2.5 and Llama files.
- The x86 image with no operating system, on AWS.

## v0.5.4 (December 3, 2026)

**Added**
- Mistral 7B v0.3 on ARM.

**Fixed**
- Prompts longer than 8,192 bytes were cut.

## v0.5.3 (December 3, 2026)

**Added**
- Containers, AMIs and raw images for Qwen3-0.6B, Qwen3-1.7B and Kev-4B.
