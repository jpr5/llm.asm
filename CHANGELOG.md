# Changelog

What changed for people running TIE, newest first.  Downloads and image ids for each version: [releases](https://github.com/jpr5/llm.asm/releases).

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
