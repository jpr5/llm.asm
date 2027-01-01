# Security

What the appliance defends against, what it does not, and how to deploy it
so that the second list does not matter. The image has been externally
audited for security hardening by an independent security firm; the
findings and fixes are listed below. It keeps being audited as it
changes; what the audit has covered so far is in the
[Audit record](#audit-record). It doesn't cover [the HTTPS in the image](#https-in-the-image). Every place where something from outside
comes in, with the test that attacks it, is in [ATTACK-SURFACE.md](ATTACK-SURFACE.md).

This page is about the bare-metal image and the container on CPUs. What a
GPU adds is in [GPU images](#gpu-images).

## Threat model

Assumed of an attacker:

- a place inside the private network: arbitrary bytes to the HTTP port, with
  or without the bearer token, and arbitrary frames to the network card of
  the bare-metal image (malformed Ethernet, ARP, IPv4, TCP; fragments,
  options, floods, odd sequence numbers, resets);
- control of prompts: lengths, encodings, token ids near the limits, large
  `max_tokens`, many requests at once, clients that read or write slowly.

On a confidential VM (Intel TDX, AMD SEV-SNP) the cloud's host is an
attacker too: what it supplies there, the network card's queues, VMBus
messages, ACPI tables, the time and the metadata service's answers, must not
change the image's memory. It can always stop the machine, and it sees
what isn't encrypted. Tests: `make test-hyperv-cvm-x86`, `test-hyperv-tdx-x86`,
`test-gvnic-x86`, `test-nic-attack-x86`.

Trusted everywhere else: the cloud host and hypervisor (and so the values the
network card's device side supplies), the cloud's instance metadata service (the
image takes its token from the user data it serves), and the boot volume with
`LLM.CFG`.

A model file is an attacker's input too, because people run files that strangers
publish. Whatever a GGUF or `.asmbin` file says about itself, an engine
refuses it with an error line or runs it. It must not read or write outside its
memory, hang, or let the file's text control a terminal. What the model then
answers is up to whoever made the file: nothing here tells a good model from a
bad one.

Attestation (container, by itself where the machine can prove something: an AMD SEV-SNP confidential VM,
verified on Azure, AWS and Google Cloud, or an Intel TDX one, verified on
Azure and Google Cloud) takes the
host out of one question: which engine and model are
running. (A build of the x86-64 bare-metal image attests on Azure
confidential VMs too, [ATTESTATION.md](ATTESTATION.md); the published
images do not have it.) A client checks evidence rooted in AMD's or Intel's signature chain (on
Azure a vTPM quote, elsewhere the SNP report or the TD quote itself) over the measured
engine, server, build manifest, model and TLS key, so
an HTTPS connection whose key matches ends in that server; the guest OS
stays trusted ([ATTESTATION.md](ATTESTATION.md#what-it-proves)). On AWS
Graviton AWS itself signs the evidence, so the host stays trusted there
([NitroTPM](ATTESTATION.md#aws-graviton-nitrotpm)), and with the no-OS image on
any EC2 instance ([CPU](ATTESTATION.md#on-awss-cpu-instances),
[GPU](ATTESTATION.md#on-awss-gpu-instances)). On Google Cloud's machines
with an NVIDIA GPU in confidential mode Google signs
([google-vtpm](ATTESTATION.md#google-cloud-with-an-nvidia-gpu)); the verifier accepts
either only when asked to.

## The two servers are not equally protected

| | bare-metal image | container (`server/` + engine) |
|---|---|---|
| transport | HTTPS, TLS 1.3 ([below](#https-in-the-image)) | TLS 1.2+ (`-tls-cert`, `-tls-key`), optional client certificates |
| authentication | bearer token (`TIE_API_KEY` in the instance's user data, or `api_key=`) | bearer token (`TIE_API_KEY`), client certificates, or both |
| isolation | one address space, one privilege level; no page both writable and executable, a guard page below every stack | Go front end and engine are separate processes; the kernel's protections apply |
| a memory-safety bug in the request path means | the machine: model, token, every request | the front end is Go; the engine process sees frames the front end built |
| requests at once | up to `slots=` (default 4) where the engine has slots, otherwise one; `queue_size=` (default 24) waiting, then 503; 32 connections, 16 per client address (the TCP per-peer cap) | up to `TIE_SLOTS` per engine where it has slots, otherwise one; `TIE_QUEUE_SIZE` waiting, then 503 |

## What is defended

Bare-metal image (`aarch64/baremetal/platform/`):

- Frames: lengths of the Ethernet, ARP, IPv4, ICMP, UDP and TCP headers
  are checked against the frame before use; fragments and frames with a
  bad IP or TCP checksum are dropped; TCP data is copied only in sequence
  and only into the room left in the connection's 256 kB buffer; a reset
  is accepted only at the expected sequence number; TCP and ICMP echo are
  answered only when addressed to the image.
- HTTP: 16 kB of headers (431), a body that fits the buffer (413), no
  chunked bodies (400), methods of capital letters and paths of printable
  ASCII only (400), so nothing a client sends reaches the console
  unfiltered. The console never shows request content.
- JSON: parsed in place without recursion; strings never grow when
  unescaped; numbers and `max_tokens` are bounded, and a table of more than 256
  messages takes the place of the body's text that it was read from;
  the answer buffer is sized for the largest escaped completion.
- Token: compared without stopping at the first difference. `api_key=` with
  an empty value refuses every `/v1/` request. On a cloud the token comes
  from `TIE_API_KEY` in the instance's user data first, then from `api_key=`;
  with neither (no user data, no `TIE_API_KEY` in it, no answer from the
  metadata service) every `/v1/` request is refused, and so is an empty or
  malformed `TIE_API_KEY`: a token that failed to arrive never opens the
  API. Only `metadata=off` in `LLM.CFG`, or an instance without a cloud
  network card, serves `/v1/` without a token when none is set. The token
  is never printed, and the buffer the user data arrived in is cleared,
  also when there was no token in it or the lookup failed.
  `/healthz` and `/readyz` are open by design. The power routes
  (`POST /v1/internal/poweroff`, `/reboot`) answer 403 unless there is a
  token, and then need it.
- Metadata answers: read into a bounded buffer (an answer that does not
  fit fails the lookup), status line, header and chunk sizes checked
  against what arrived; only segments from the service's address to the
  client's port reach the client.
- SYN floods: when no connection record can be had, a SYN is answered with
  a SYN cookie (SipHash-2-4 under the boot secret, a 69 s time slot, the
  peer's MSS) and no record; a record is taken only when the ACK brings a
  valid cookie back, and only while cookies are being sent. A cookie has 28 bits
  that a sender who doesn't see our answers has to guess; one who does hold the
  table full and guesses long enough can still get a record for an address that
  isn't his. 32 records (was 8). One client address holds at most
  16 of them (the TCP per-peer cap): handshakes, open connections and closed
  ones the client hasn't finished all count. Its next SYN is dropped until
  one ends, so one host cannot take every record. The last four free records
  go only to addresses that hold none, so a few busy addresses leave room for
  a new one, such as a health check.
  `TIE_TCP_PEER_CONNS=N` in the user data (or `tcp_peer_conns=N`) sizes
  the cap, 1 to 32; `TIE_ALLOW_UNPROTECTED_TCP=1` (or
  `allow_unprotected_tcp=1`) turns it off, with a console warning,
  `/readyz` saying `ready; tcp per-peer cap off` and
  `X-TIE-TCP-Peer-Cap: off`. Behind a load balancer that reaches the image
  from one address, raise or turn off the cap
  ([BAREMETAL.md](BAREMETAL.md#settings-from-the-user-data)).
- Slow clients: 30 s for a request to arrive, 10 s of a full send buffer
  per connection, 10 s for a closed connection to drain
  ([BAREMETAL.md](BAREMETAL.md#not-tested-and-limits)). Answers are written
  into a buffer of their own request (4 MiB) and go to TCP as the client
  takes them: the image never waits for one client, so a slow or stalled
  reader holds up nobody else, and a client that lets its buffer fill is
  reset.
- Many requests: up to `slots=` run together in the engine's slots (one
  batched step for all of them), later ones wait in arrival order, at most
  `queue_size=` of them; the next is answered 503 (`queue_full`, `Retry-After`),
  as by `server/`. `/healthz`, `/readyz` and every other route are answered
  between two engine steps (one token of the running requests, or one
  prompt chunk), never after a whole generation
  ([BAREMETAL.md](BAREMETAL.md#requests-at-once)).
- Numbers on the wire: TCP initial sequence numbers are a 4 us clock plus
  SipHash-2-4 of both addresses and ports under a boot secret (RFC 6528), so
  one connection tells nothing about another peer's; the DHCP transaction id
  and the metadata client's port and sequence number are drawn from the same
  secret. The secret comes from the CPU (`RNDR` on ARM where present,
  `RDSEED` / `RDRAND` on x86), otherwise from timer jitter and boot data,
  and the bearer token is hashed into it once known
  ([BAREMETAL.md](BAREMETAL.md#adding-a-network-card-or-cloud)).
- DHCP and ARP: a DHCP answer needs our transaction id, our address in
  `chaddr` and a server identifier, and an ACK or NAK must come from the
  server whose OFFER was taken. The image keeps no ARP cache; the metadata
  client's next hop is taken only from a reply to its outstanding request,
  from the address asked about and naming us as target, and is not
  replaced once resolved ([BAREMETAL.md](BAREMETAL.md#adding-a-network-card-or-cloud)).
- Memory: no page is both writable and executable. Code is read/execute,
  constants read-only, data, heap, stacks, model buffers and DMA rings
  read/write and never executable, device memory never executable (ARM:
  PXN / UXN / XN and AP bits, and `SCTLR.WXN`; x86: NX with `EFER.NXE`, and
  `CR0.WP`). Every stack has an unmapped page below it, and a fault is
  reported from a separate exception stack, so a stack overflow stops the
  machine instead of writing over other memory
  ([BAREMETAL.md](BAREMETAL.md#memory-protection)). Where that cannot be
  set up (no memory for the page tables; x86 without NX) the image refuses
  to serve. `TIE_ALLOW_UNPROTECTED_MEMORY=1` in the user data (or
  `allow_unprotected_memory=1` in `LLM.CFG`) overrides it: the console prints a
  warning and `/readyz` answers `ready; no memory protection: ...`.
- Receipts ([RECEIPTS.md](RECEIPTS.md)): only a request that asks for one
  gets one, and it holds fingerprints and settings, never text. The image
  works out SHA-256 for them itself (`platform/sha256.s`, `sha256.asm`);
  no key or token goes into that code.
- Tests: `make test-baremetal-sec-a64` (malformed frames and requests, the
  slow-client cases, a seeded fuzz pass), `make test-baremetal-tcp-a64`,
  `make test-baremetal-md-a64` (the token from stand-in metadata
  services), `make test-baremetal-wx-a64` / `-x86` (faults made on
  purpose: writes to code, execution of data, stack overflow; refusal
  without page tables or NX, and the override) and
  `make test-baremetal-net-a64` / `-x86` (SipHash vectors, ISNs, a SYN
  flood, spoofed DHCP and ARP answers).

Container (`server/`):

- Limits: 10 s for request headers, 60 s for the request, and a body that
  must keep coming (10 s, then 64 kB a second); 64 kB of
  headers, a body in proportion to the context (1 MiB to 16 MiB, or `TIE_MAX_BODY_BYTES`), `TIE_QUEUE_SIZE`
  waiting requests (503 beyond), `TIE_QUEUE_TIMEOUT` in line and `TIE_REQUEST_TIMEOUT` at work per request,
  `TIE_WRITE_TIMEOUT` for each piece of an answer, and for a whole answer that and
  its time at 16 kB a second, over HTTP/1.1 and HTTP/2. No lock is held while
  a client reads. Tests: `TestAnswerHasToKeepGoing`,
  `TestHTTP2StalledConnectionEnds`, `TestMetricsSlowReaderHoldsNobody`.
- Connections: `TIE_MAX_CONNECTIONS` (2048) open at once. One more takes the
  place of the one that has waited longest without a request in work, so a client that
  opens connections and leaves them takes neither the memory nor the last
  place. When there is none, one goes whose client has taken nothing of its
  answer for 2 s. Tests: `TestConnectionFlood`, `TestStalledOutputsMakeRoom`.
- Slow work for one client: evidence is made one at a time and four more
  requests may wait; the first receipt, which reads the whole model file, is waited
  for by four requests that hold no admission place. More get 503.
- Memory of answers: what an answer keeps is reserved in one budget
  (`TIE_ANSWER_MEMORY`, 256 MB or an eighth of the container's memory) before it is
  kept, and held until the client has it, though the engine is free long
  before. One answer has a limit, so a model that writes tokens without
  measure ends its own answer and not the server, and so does one client. The frames of
  an engine that wait for their request have a limit too (32 MB). Tests:
  `TestChatAnswerHasALimit`, `TestEmbeddingsKeepTheirMemory`.
- An engine that has gone changes nothing for the one that was started after
  it: a request that finds out late can't take the new one out of service, and
  the steps of one answer stay with the engine that began it. Test:
  `TestSupervisorLateFailureLeavesNewWorker`.
- Clients take turns: when the queue or the places for bodies are full, a
  client that has fewer requests in work than another gets one of that
  one's, which is answered 429. A client is a client certificate or an address, and
  behind a load balancer what `TIE_TRUSTED_PROXIES` makes of its `X-Forwarded-For`
  ([server/README.md](../server/README.md#clients-take-turns)). It doesn't hold
  against somebody with many addresses. While all that runs is one client's, its
  longest request makes room for another client after 5 minutes. Behind a load balancer without
  `TIE_TRUSTED_PROXIES` all are one client, and its answers may take `TIE_REQUEST_TIMEOUT` each. Tests: `TestOneClientCantKeepOthersOut`,
  `TestOneClientMakesRoom`.
- What one client's prompt leaves for the next (`TIE_PROMPT_CACHE`, on by default in the CPU containers, those for NVIDIA
  and AMD GPUs and the program for Macs; `prompt_cache=` in the no-OS images): how long an answer takes, or a count in it, could tell how somebody else's prompt
  begins. So a prompt's start is used again only for the same owner: the token, the client certificate or the address that the request
  comes from, its `prompt_cache_key`, and the names in `user` and `safety_identifier`, hashed under a key that the server draws when it starts. **From another address
  nobody can try out what somebody has asked, his system prompt included**, whatever he knows of it and whatever he writes into his request. An IPv6 address counts whole. Behind a load balancer it is
  the one that this adds to `X-Forwarded-For`; where `TIE_TRUSTED_PROXIES` names a range, the addresses on the way that lie in it count too, so that whoever sits in the range can't pass for
  another client, past the load balancer or through it ([server/README.md](../server/README.md#clients-take-turns)).
  With a key of 32 characters or more the address and the names don't count: nobody guesses it.
  **Those behind one address are one owner** unless their requests have keys or name users: they can find out how each other's last prompt begins by guessing it. A kept start ends at a multiple of
  128 tokens; that keeps short prompts out, but whoever knows all but a few words of a longer one can test those, about once for each request of the other one's.
  `TIE_PROMPT_CACHE=token` leaves the address and the names out, so that is so for everybody with the token; `key` keeps nothing without a key, and `off` nothing at all
  ([server/README.md](../server/README.md#the-next-message-of-a-chat)).
  For another owner the engine does what it does after a start, and the answer counts
  no cached tokens; a container's CPU engine gives the memory of the last owner's prompt back first. What shows still: one's own prompt was dropped,
  so somebody asked something in between, which the queue shows too. And `/metrics`
  adds up all requests' tokens and prompt times, so whoever may read it before and after somebody's
  request sees that it was read quickly; with `TIE_NO_API_KEY=1` and no client
  certificates that is everybody. Whoever knows a key of 32 characters or more, or a shorter one
  and has the same address, can ask how that chat begins, and also whether its whole last prompt is the one that he
  thinks, however short: only an owner that is a key goes on from fewer than 128 tokens, and only with a prompt that has all of the last one in it. Tests: `TestOwnerOf`, `TestOwnerIsOneClient`, `TestPromptCacheKey`, `make test-input-attack-x86`, `make test-input-attack-a64`, `gpu/vfio/cache_default_test.py`,
  `gpu/vfio/state_test.py`.
- Guess-ahead ([USAGE.md](USAGE.md#guess-ahead)), on by default on CPUs: tokens that the engine guessed right from the request's
  own text leave together, up to 16 at once. **So whoever watches an encrypted stream, without the key, can tell from the times and sizes of its
  packets how much of an answer repeats its prompt or itself, and roughly where:** that an answer is mostly a copy of what was
  sent, with a change in the middle, say. They can't read the words, of the answer or of the prompt. With `tools` in the request the names in a call are guessed right most often: the times show then that an answer is a call, and may tell which of the functions it is to somebody who knows them. A request's guesses come from its own
  text only, so nothing that another one says gets into an answer or its guesses. Requests that run at the same time (`TIE_SLOTS`, `slots=`) share each pass,
  though, and one with guesses in it takes longer: who has a request running can tell from its own times that others run, and roughly how much
  those repeat. An answer that isn't streamed shows its length and the time it took, and the time is shorter
  when much of it repeats. TIE doesn't even out the times of a stream. If that matters to you, switch it off: `TIE_ENGINE_ARGS="--guess off"` for a container,
  `engine_args=--guess off` in `LLM.CFG` for an image without an operating system. Then every token leaves when it is computed, one at a time.
  On NVIDIA GPUs it is on for some models and cards ([which](USAGE.md#guess-ahead)), and the same setting ends it; on a Mac's GPU it is on for files with the model's own guessing layer, with the same switch; TIE on AMD GPUs doesn't have it. A draft model (`TIE_DRAFT_MODEL_PATH`, off by default) and, on NVIDIA GPUs and AMD's V710, a model's own guessing layer (on by default, [where](QWEN4.md#drafting); `TIE_DRAFT=0` ends it) show in the
  same way how well an answer could be foreseen.
- Admission before decoding: bodies are read and parsed only by
  `TIE_MAX_PENDING` requests at once (503 beyond, body unread), and a body's
  nesting, number of objects, values and array elements are checked
  before anything is built from it, so many connections with small bodies
  that would decode into large structures cannot exhaust memory. The Go
  heap gets a soft limit from the container's memory limit unless
  `GOMEMLIMIT` is set. Test: `TestPreAdmissionMemoryBounded`.
- Settings: `TIE_API_KEY`, `TIE_API_KEY_FILE`, `TIE_TLS_CERT`, `TIE_TLS_KEY` or
  `TIE_TLS_CLIENT_CA` given but empty (a secret that did not arrive) stops the start; it
  never means "without". With no token and no client CA at all the server
  does not start either, on any address, unless `TIE_NO_API_KEY=1` says that
  this is meant. Test: `TestEmptyProtectionRefused`.
- Token compared as SHA-256 digests in constant time, never logged; with
  `TIE_API_KEY` set everything but `GET /healthz` and `GET /readyz` needs it,
  `/metrics` included. Logs carry method, path, status, sizes and token
  counts, never prompt or completion text.
- The engine validates every request frame again (lengths, counts, token
  ids below the vocabulary size, sampling ranges) and answers a bad one
  with an error ([DESIGN.md](../aarch64/DESIGN.md), "Worker mode").
- A plain `go build` of the server is standard library only (CI checks `go version -m` and the
  symbol table). The images' server links the attestation code too, and the modules that it needs,
  each on a list that a release holds the image to. What an image can never use isn't in its server
  ([server/README.md](../server/README.md#what-an-images-server-leaves-out)).
  That code runs at the start, and later only for `GET /v1/attestation`, behind the token: nobody without it reaches
  more of the server than before. Where the machine can prove nothing, that route only gives the reason.
- Attestation (by itself where the machine can prove something; `TIE_ATTEST=1` requires it, `0` switches it off): the engine, the server,
  the build manifest, the model and, with TLS, the certificate's public key
  are hashed once, before the engine starts (on Azure, extended into a
  vTPM PCR); `GET /v1/attestation` (behind the token) gives, on Azure, a
  quote over the client's nonce and the SEV-SNP report or Intel TDX quote that
  names the vTPM's key, and on AWS and Google Cloud an SEV-SNP report, or on
  Google Cloud's Intel TDX a TD quote, whose REPORT_DATA holds the nonce and the measurements; on
  AWS Graviton, a NitroTPM document signed by AWS. A
  client over HTTPS checks that the measured key is the one its connection
  was made with, so the channel ends in the attested server; a reloaded
  certificate must keep that key. The server also makes a key in memory at
  each start, measures it, and signs [replay receipts](RECEIPTS.md#signed-receipts)
  with it (Go's `crypto/ed25519`). No cryptography in TIE: the vTPM, AMD's secure processor,
  Intel's quoting enclave or AWS signs, go-tpm
  and go-sev-guest marshal, the verifier uses Go's standard library,
  go-sev-guest and go-tdx-guest, with the embedded roots of AMD, Intel and AWS ([ATTESTATION.md](ATTESTATION.md)). Tests:
  `make test-attest` (TPM simulator, go-sev-guest's test signer, evidence recorded on each platform).
- Tests: `make test-server`, the fuzz targets of `server/fuzz_test.go`,
  the frame fuzz pass of `make test-worker-a64` / `test-worker-x86`.

Model files: header fields, section offsets, sizes, the tokenizer's
offset table and the token ids inside its byte and merge tables are checked
against the file and the vocabulary before anything is read through them,
in `.asmbin` and GGUF files alike; a file that fails is refused with one
line and exit status 2 (`scripts/test_model_check.py`,
`make test-gguf-a64`). A flag that has no meaning in an `.asmbin` file is refused
too, in the header and at a layer's end, so that both CPU engines read the same
model out of the same bytes. The GPU engines, tie-metal and the ARM64 engine for
NVIDIA's driver work out every tensor's size from the file's keys, and refuse a
file whose tensors have another one, or whose keys are past what the kernels and
tables have room for ([GPU-OPS.md](GPU-OPS.md#graph-programs)). An embedding
model's vectors have to fit a result of the engine: 16,380 values at most.
A CPU engine refuses the request, a GPU engine the start, before it touches the
GPU. The tests
change small files of every family in several places at once and run them with
an unmapped page behind every block of memory: `make test-hostile-files` and
`make test-gpu-hostile-files` on every change, `make fuzz-files` every night
with another seed. The file's contents are compared with a check file
that ships beside it (one CRC32C per 64 KiB) before the model is served,
in the container and in the bare-metal image, and a file that does not
match stops the start ([server/README.md](../server/README.md#model-check-at-start),
[BAREMETAL.md](BAREMETAL.md#the-model-check)).

Chat templates: no request ever meets the one in the model's file. TIE writes every prompt
itself. The server runs the file's template once, at its start and before it listens, on ten
fixed conversations, to find out which of TIE's prompts the model was made for; so do
`tie check` and `tie build`. The interpreter is TIE's own (`server/internal/jinja`): it has no
way to a file, a process, the environment or the network, a limit on steps, text and time, and
ends with "unknown" at whatever it doesn't have. A template can choose among TIE's forms, no
more. The engines and the images without an operating system have no interpreter
([build-your-own.md](build-your-own.md#chat-templates)).

## What is not defended

- **An image without HTTPS:** those up to v0.8.9, and one built with
  `TIE_NOOS_HTTPS=0`. Put a load balancer or a proxy that terminates TLS in front
  of the instance. Between that and the instance the token and every prompt and
  completion cross the network in clear text; anyone who can read that traffic
  has the token.
- **Little isolation in the image.** One address space and one privilege
  level: no address-space randomisation, no separation between the network
  code and the engine, and the page tables are writable memory, so a bug
  that can write anywhere can undo the memory protection. No stack canaries
  (see [BAREMETAL.md](BAREMETAL.md#memory-protection)).
- **Connection exhaustion in the image.** 32 connection records, at most
  16 per client address, the last four only for addresses that hold none.
  A flood of SYNs holds none of them (SYN cookies), but six or more
  addresses that complete the handshake and open again every 30 s keep
  other clients out for as long as they do. Up to two connections may wait on
  `/v1/internal/power/event` indefinitely.
- **No quota for a client.** Both servers run at most `slots=` / `TIE_SLOTS`
  requests at once and queue a few more, then answer 503. The image takes them
  oldest first, and nothing stops one client from taking all of them. In the container
  clients take turns, but nothing counts what one uses over an hour or a day, everybody has the
  same token, and somebody with many addresses is many clients. What a shared server needs for
  that is [in front of it](#a-server-that-many-share). Where the engine has no
  slots (Qwen3.5, 4-bit weights, ARM without i8mm, the x86 AVX1 build, and
  every GPU image) the image runs one request at a time and a long one delays those behind it
  (not the health routes).
- **The volume of a downloaded model.** A container that downloads its model checks
  it once and notes that beside it, so that later starts don't read it all for
  that again. Whoever can write to the volume can put another model and another note
  there. Give the volume to TIE's servers alone. A receipt has the SHA-256 of the
  file that is there, so another model shows in it. A server that attests doesn't go by that note: it hashes the
  whole of each file at every start ([what is measured](ATTESTATION.md#what-is-measured-of-a-models-volume)).
- **The layer-2 segment.** An attacker on the same segment, which a cloud
  VPC does not give to other tenants, can still answer DHCP and ARP first
  when it sees the image's requests, and can forge the metadata service's
  answer to the image's connection; the checks above only stop answers
  that do not fit the image's own requests. On a CPU without a random
  number instruction (Graviton2) the network secret is only as
  unpredictable as the timer's jitter, unless a bearer token is set.
- **User data is not a secret store.** Anyone allowed to read the
  instance's attributes (AWS `ec2:DescribeInstanceAttribute`, Azure read
  access to the VM, Google `compute.instances.get`) can read `TIE_API_KEY`,
  and so can any code that reaches the metadata service from inside the
  instance (only the image runs there). Limit those permissions as for the
  token itself.
- **Prompt content.** Text in a message is tokenized as text: the
  tokenizer does not look for the template's special tokens in it, so a
  user message does not forge a system turn at the token level. What the model does with instructions
  inside the text is not something either server controls.
- **What a model says.** A file made to harm can't take over the engine (above),
  but its weights can be trained to answer anything. The model check finds accidental
  damage. A CRC is not a signature: whoever can change the file can change
  its check file too. Against that stand the sha256 and the signature of
  the release, to be checked when the file is copied; `GET /v1/build` and
  `/licenses/BUILD.JSON` record the sha256 and an exact-mode reference
  answer (`tie verify`). A file without a check file is served
  and reported as unverified, and `TIE_VERIFY=0` (container) or
  `verify=0` (`LLM.CFG`) turns the check off. A container
  that attests hashes the file at start and
  proves the digest to clients ([ATTESTATION.md](ATTESTATION.md)).
- **A receipt is signed only by a server that attests.** Anyone can write
  an unsigned one: it shows that an answer follows from its input, not who
  produced the answer or when. A signed one, checked against saved
  evidence, shows which measured server made it, still not when, and as
  far as nobody had root in that VM: the key is in the server's memory
  ([RECEIPTS.md](RECEIPTS.md#signed-receipts)). A receipt's
  fingerprints do not contain the prompt, but a short or predictable
  request can be guessed by hashing guesses, so keep receipts as you
  would keep a log of who asked what.
- **Attestation's limits.** It proves what the server measured, so it is
  as good as the guest OS (root on the VM can measure the right files and
  run something else) and as current as the pinned launch measurement of
  Azure's paravisor. On Azure the verifier refuses a launch measurement that is
  neither pinned nor one TIE has seen there; on AWS and Google Cloud it warns about an
  unpinned one, and on Intel TDX there it refuses RTMRs pinned without it ([what that leaves open](ATTESTATION.md#what-an-unknown-launch-measurement-leaves-open)). It says nothing about the host's view of prompts on
  the wire ([ATTESTATION.md](ATTESTATION.md#limits-and-unknowns)).
- **`/metrics`, `/v1/internal/boot`, `/v1/internal/power`** show counters,
  timings, memory sizes and a device address. Without a token they are
  open to the network.

- **Who else is steered, on a GPU.** Where requests may choose a [steering file](STEERING.md), those of one pass share its time, and
  a layer that a file steers costs a little of it. A client who measures his own stream closely may guess that
  somebody else is steered just then: not with which file, not whose request it is, and nothing of its text.

**The parts of `00-engine` that TIE doesn't use.**  That folder is llm.asm's GPU engine, unchanged.  TIE takes its GPU
kernels and drivers.  Its HTTP server (`runtime/http-server`), its own bare-metal network code (`baremetal/net`) and the
scripts that make its boot media are in no image, container or package of TIE's, and they aren't hardened: don't put them
on a network.  The same goes for its desktop with apps in Tiny-C (`baremetal/os`), whose apps aren't confined, and for its
command-line engines, for NVIDIA (`make gpu`) and for AMD (`make amdvf-engine`): they trust the model file.

## GPU images

The GPU images put another engine behind the same front ends: the
bare-metal image's own HTTP and TCP code, or the container's Go server.
What this page says of those holds for them. A GPU adds:

- **NVIDIA's firmware is trusted.** The card runs NVIDIA's GSP firmware,
  signed by NVIDIA and closed. For the forms that drive the card
  themselves (the bare-metal image and the VFIO container) it is downloaded from NVIDIA, checked
  against pinned sizes and sha256 sums when the image is built, and
  checked again (length and CRC32) before it is loaded
  ([gpu/README.md](../gpu/README.md#nvidias-firmware)). Nobody outside
  NVIDIA can audit it.
  What it answers is checked before the image's driver uses it: lengths,
  sizes and addresses against what was set aside. A firmware or a card that
  answers wrongly ends the start. One that means harm isn't held by that: it
  reaches the memory by itself (next point).
- **The card can reach the machine's memory.** A GPU reads and writes
  memory by itself, and on cloud machines without an IOMMU nothing
  confines it. In the bare-metal image that is no new boundary: there is
  one address space already. The container on NVIDIA's own driver leaves
  the card to that driver, as any GPU container does: it runs as an
  ordinary user with no capability, and the host's driver is part of what
  you trust ([gpu/README.md](../gpu/README.md#the-gpu-container)). The VFIO
  container drives the card itself: on a host without an IOMMU
  the worker refuses to start unless `TIE_GPU_FULL_HOST_ACCESS=1` is set,
  and a container given that is as trusted as root on the host. Use it
  only on a VM dedicated to TIE
  ([gpu/README.md](../gpu/README.md#the-gpu-container-without-nvidias-driver-platform-linux-vfio)).
- **A model over 4,000 MiB** is stored in parts on the bare-metal disk, and
  the model check covers all of them. In the images up to v0.8.3 it covers
  the first part only.
- **Attestation** covers one GPU form, the no-OS GPU image on AWS, with
  NitroTPM: AWS vouches for the image, and nobody for the card
  ([ATTESTATION.md](ATTESTATION.md#on-awss-gpu-instances)). The GPU
  container has none, so its [receipts](RECEIPTS.md) are unsigned.

## HTTPS in the image

The images without an operating system have HTTPS of their own, from v0.9.0 on: those for x86-64 and ARM64 CPUs, for confidential VMs and for NVIDIA GPUs on AWS.

**Nobody outside has reviewed this code yet.**  The protocol is [rustls](https://github.com/rustls/rustls) and the crypto is [HACL\*](https://github.com/hacl-star/hacl-star), but what connects them to the image is ours: 1,400 lines of Rust, and about 100 of assembly for each kind of CPU.  [What it's made of](../shared/tls/README.md), and [what a reviewer should look at](../shared/tls/REVIEW.md).

- **It keeps out others on the way.**  They can't read or change the token, the chats or the answers.
- **You have to know whose key it is.**  The image makes a new one at each start, and no authority signs it.  `tie start` and `tie verify` compare it with the one in the evidence, which AWS, AMD or Intel signs.  An ordinary image on Azure or Google Cloud has no evidence.  It prints its key's SHA-256 on the console, which only your cloud account can read.  A client that checks neither can't tell your server from somebody in between.
- **The key is in the same memory as the engine,** and so are those of open connections.  A bug that reads anywhere can read them, and outside a confidential VM so can the cloud.  They are written nowhere.  A connection's keys and its request are cleared when it ends, and the stack and the vector registers after each call.
- **Random numbers come from [HMAC_DRBG](https://csrc.nist.gov/pubs/sp/800/90/a/r1/final),** which gets new ones from the CPU each time.  Some ARM servers have no instruction for them, such as AWS's Graviton2.  There the machine's firmware gives a seed at each start, and everything comes from that.  An image that finds neither doesn't start, and the console says why.
- **A client that takes only FIPS 140 ciphers can't connect.**  The image has one cipher, ChaCha20-Poly1305 with TLS 1.3, and FIPS 140 doesn't allow it.  That goes for a load balancer too that is set to FIPS towards its servers.
- **A load balancer in front** has to speak HTTPS to port 8443.  If it doesn't check the key, it notices nobody who puts himself between it and the image.  `TIE_NOOS_HTTPS=0` [builds an image without HTTPS](build-your-own.md#https-in-a-disk-without-an-operating-system).

## Deploying it

1. **Private network only.** No public address. A security group (AWS,
   Azure NSG, Google firewall rule) that admits the port (8443 for an image
   with HTTPS, else 8080) from the
   load balancer's addresses and nothing else. This is what answers the
   connection-exhaustion and layer-2 items above.
2. **A load balancer that speaks HTTP in front** (ALB, Application
   Gateway, Google's application load balancer): it terminates TLS for
   clients, forwards only complete requests, and so absorbs slow and
   half-open connections. Health check: `GET /readyz`.
3. **Set the token**: for the image, `TIE_API_KEY=<token>` in the
   instance's user data at launch ([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)),
   or `api_key=` in `LLM.CFG` of a private copy; `TIE_API_KEY_FILE` for the
   container. 32 random bytes or more, e.g. `openssl rand -hex 32`. With
   an image without HTTPS, treat the path between load balancer and instance as the
   only place the token may travel. An image instance on a cloud started
   without a token refuses every `/v1/` request, but for the evidence if you
   [opened it](ATTESTATION.md#evidence-without-a-token).
4. **Container: use TLS to the server itself** when the network between
   load balancer and container is shared (`-tls-cert`, `-tls-key`,
   optionally `-tls-client-ca`): [server/README.md](../server/README.md#tls).
5. **Rotating the token.** Image: launch a new instance with the new
   `TIE_API_KEY` in its user data (or a new volume with a new `api_key=`) and
   replace the old one behind the load balancer once the new one is
   healthy; the user data is read once, at boot, so changing it on a
   running instance takes effect at its next restart. Container: the file is read once at start; replace the
   secret and restart, one replica at a time. Rotate after anyone with
   network visibility leaves, and on a schedule.
6. **Model files.** Take them from a source you trust, keep a sha256
   with the deployment and compare it after copying.
7. **Watch** `tcp_table_full`, `tcp_given_up` and `tcp_evicted` in the
   `nic` object of `/v1/internal/boot` and the `http: 503` lines on the
   console (image), and `asmllm_requests_total{code="503"}` (container):
   they rise when something is filling the connection table or the queue.

### A server that many share

Neither server knows accounts, quotas or prices: there is one token, and whoever has it
may ask for as much as the machine can do. When people or programs that don't trust each other, or
don't know of each other, share a server, put a gateway in front of it that does this, and let
nothing else reach the port:

- **It knows who asks.** Each user has a credential of their own there, which can be
  taken away. Only the gateway has the server's token.
- **It limits each user:** requests at once, requests and tokens (`usage` in the answer) in a time, and the
  largest `max_tokens`. Keep all users together below what the server takes at once (`TIE_SLOTS` and
  `TIE_QUEUE_SIZE`, or `slots=` and `queue_size=`), so that they wait at the gateway, where you can say who
  goes first.
- **It reads whole requests and keeps answers for slow clients,** with time limits of its own, and it
  limits connections by address. The image needs this most: it has 32 connections.
- **It passes on only the routes that users need,** as a rule `/v1/chat/completions`, `/v1/embeddings` and
  `/v1/models`. `/metrics` adds up everybody's requests, and `/v1/internal/` is the image's own.
- **It gives the container the client's address** in `X-Forwarded-For`, with the gateway in
  `TIE_TRUSTED_PROXIES`, and each user's own `prompt_cache_key`, or none.

Then measure with your own model and load what the server holds, before users do. A gateway doesn't
separate the users inside the server: all prompts go through one process, in the image through one address space, so
a memory-safety bug there would show one user's text to another. Where that can't be accepted,
give each group its own server.

## Reporting a problem

Report anything exploitable privately, not in a public issue: use the
repository's "Report a vulnerability" form (GitHub, Security tab). Say
which server (image or container), the commit, and how to reproduce it; a
request, a packet capture or a model file that shows it is the most useful
thing to attach.

## Audit record

The external audit covered the bare-metal image's network path, read line
by line, the Go server, and the loaders, by reading and by fuzzing. Not in
its scope so far: the GPU engines (NVIDIA, AMD, Apple) and replay
receipts.

| finding | where | status |
|---|---|---|
| `api_key=` with an empty value served everyone, announced "bearer token required" and let anyone power the machine off | `platform/http.s` | fixed |
| request method and path were printed on the console unfiltered (forged log lines, terminal escapes) | `platform/http.s` | fixed |
| a request sent a byte at a time kept its connection for ever; eight of them were all the image has | `platform/http.s` | fixed (30 s in all) |
| a client taking its answer a byte at a time stopped the server for everyone | `platform/tcp.s` | fixed (10 s per connection); since then answers are buffered per request and nobody waits for a slow reader |
| one request at a time: a long generation held every other client and the health routes | `platform/http.s`, `api.s` | fixed (engine slots, a queue with 503, health between engine steps) |
| a closed connection whose peer kept acknowledging a byte at a time kept its record | `platform/tcp.s` | fixed (10 s) |
| the MSS option of a SYN was read up to two bytes past a truncated header | `platform/tcp.s` | fixed |
| TCP resets and ICMP echo replies were sent for frames addressed to the broadcast address | `platform/net.s` | fixed |
| a client that stopped reading held the Go server's engine for as long as it kept the connection | `server/api.go` | fixed (`TIE_WRITE_TIMEOUT`) |
| connection table exhaustion by a SYN flood, no SYN cookies | `platform/tcp.s` | fixed (SYN cookies, 32 records) |
| connection table exhaustion by completed connections from one host | `platform/tcp.s`, `tcp.asm` | fixed (TCP per-peer cap, 16 per address in any state, `TIE_TCP_PEER_CONNS`) |
| connection table exhaustion by completed connections from several hosts | `platform/tcp.s` | open: deployment (above) |
| no TLS | image | fixed, [HTTPS](#https-in-the-image) |
| one address space | image | open: by design |
| memory readable, writable and executable everywhere; no guard pages | `platform/mmu.s`, `mmu.asm` | fixed (W^X, guard pages) |
| initial sequence numbers from a counter and the clock | `platform/tcp.s` | fixed (SipHash-2-4, RFC 6528) |
| DHCP answers taken by transaction id alone; any ARP reply for the next hop | `platform/net.s`, `metadata.s` | fixed (`chaddr`, server identifier, outstanding request) |
| a layer-2 neighbour answering first | image | open: layer-2 attacker only |
| a model file damaged inside its tokenizer tables loaded, then crashed the engine or hung it at the first prompt | `shared/transformer.asm`, `aarch64/loader.s` | fixed |

An independent audit of the whole project is in progress: the servers, the engines, `tie`, attestation, the way a release
is made, and the tools in the source.  v0.9.1 fixes the faults that its interim report of December 28, 2026 showed in
v0.9.0 and earlier, or this page names them as limits.  v0.9.3 does the same for what was found after that, in v0.9.1
and earlier.  The [changelog](../CHANGELOG.md) says what each one was and whom
it concerns.  The report covers a part of the source so far, and more may follow.

Each fault of the servers, the engines, the images, `tie` and the release that was found has a line in
[tests/security/cases.txt](../tests/security/cases.txt), and the line's test fails when the fault comes back.  That is shown and not
assumed: a mistake is planted for each line, a seventh of them every night, and its test has to see it
([how](TESTING.md#security-tests)).  What was found once was also looked for everywhere as a kind of mistake (a number in a file that
is believed, a token that goes to somebody else, something deleted by its name, and ten more): rules in `tests/security/source.py`
hold the source to that on every push.

What no test of ours sees: NVIDIA's and AMD's kernels run without a card there, against an emulator or a model of the driver, and a real
card only before a release; the images run on real confidential machines by hand; and what `00-engine/` has that we don't use (upstream's
firmware, media tools and other engines) keeps the faults that were found in it: nothing that we release builds or starts it.

Our own second review, begun on December 23, 2026, looks for the same kinds
of holes in everything that came in after the audit, and in the places the audit
didn't cover:

| finding | where | status |
|---|---|---|
| `TIE_API_KEY=` with an empty value (a secret that did not arrive) served everyone; an empty `TIE_TLS_CLIENT_CA` asked nobody for a certificate (releases up to v0.8.6) | `server/main.go` | fixed (the server does not start) |
| a server given no token at all served everyone who reached the port, by default (releases up to v0.8.6) | `server/auth.go` | fixed (it starts only with a token, a client CA or `TIE_NO_API_KEY=1`) |
| `TIE_EXACT=y`, `TIE_ATTEST=enabled` and the like meant no, without a word | `server/promptmode.go` | fixed (neither yes nor no stops the start) |
| any number of connections, each with its memory, for a client that opens them and sends nothing | `server/connlimit.go` | fixed (`TIE_MAX_CONNECTIONS`, the longest waiting one goes) |
| the first request for a receipt reads the whole model file; requests that waited for that held the admission places of everyone, with no time limit | `server/receipt.go` | fixed |
| one client could queue any number of requests for evidence, up to seconds each on Azure, and they were worked off after it had gone | `server/attest.go`, `auth.go` | fixed (one at a time, four wait) |
| bodies sent a byte at a time held all admission places for 60 s | `server/admit.go` | fixed (10 s, then 64 kB a second); a client with the token can still take every place, as every slot |
| `/v1/embeddings` and `/v1/rerank` encoded a request's whole frame again for each input before it had a place in the queue (0.4 s for 1 MB) | `server/embeddings.go`, `rerank.go` | fixed |
| with `TIE_ATTEST_OPEN=1`, a request for evidence with a bad nonce, which is refused at once, counted against the limit for requests without a token, so anybody could use that up for the others (not in a release).  Test: `TestAttestOpen` | `server/auth.go` | fixed (only a request that gets evidence counts) |
| a signed `TIE_MODEL_URL` was logged with its signature | `server/fetch.go` | fixed |
| `/v1/rerank` of the images: a document that isn't valid JSON inside (`{"text":"a"x,"b","b",...}`) was counted as one and read as many, up to 270,000 where 2,048 have room, over other connections' memory and beyond (v0.7.2 to v0.8.6; needs the token where one is set). Test: `make test-vec-attack-x86`, `-a64` | `platform/vec.asm`, `vec.s` | fixed (such a body is refused, and the list has a limit of its own) |
| the same route with `"return_documents": true`: 1 MB of `<` becomes 6 MB in the answer, written into 4 MB (the same versions). Test: the same | `platform/vec.asm`, `vec.s` | fixed (413 `answer_too_large`) |
| a Hyper-V host that gave a channel a number past the interrupt page had the image set a bit in its own memory, up to 512 MB on. On an Azure confidential VM the host must not be able to change that memory (an image you build; none is published) | `platform/vmbus.asm`, `vmbus.s` | fixed (such a channel is not used) |
| the image for confidential VMs, on Azure, also looked for PCI network cards, and their drivers write to the addresses that the card names, which there would be the host's word | `platform/nic.asm` | fixed (it asks for Azure's own card only) |
| the same image, on Azure, took the addresses of a clock, the serial port and PCI's configuration from ACPI tables, and writes there. Whether the host can change those tables on Azure we don't know. Test: `make test-nic-attack-x86` | `platform/acpi.asm` | fixed (not used on any confidential VM; Google Cloud's TDX already had this) |
| the same image let the user data, the host's word there, turn its memory protection off. Test: the same | `platform/metadata.asm` | fixed (only `LLM.CFG` can, and it's measured) |
| `tie replay` said MATCH for an answer whose text it hadn't compared: under `Choices`, or given twice, with another text in the one that some programs show | `server/cmd/tie/replay.go`, `scripts/tie` | fixed (such a file is refused, and an answer without a text gets a note) |
| `scripts/tie replay` and `verify --url` printed a server's or a file's text as it came, so it could rewrite the lines above it on a terminal | `scripts/tie` | fixed (as in `tie`) |
| three release jobs that sign what they build took Go's build cache from other workflow runs, whose actions are named by tag, not by hash | `.github/workflows/release.yml` | fixed (no cache there, and no checkout but the site's keeps its token) |
| an ENA card that made a completion queue longer than asked for, or a virtio card that counted more sent frames than there are buffers, had the driver read or write past its memory | `platform/ena.*`, `virtio_net.*` | fixed; these hosts are trusted |
| a GGUF file whose tensors have other sizes than its keys say: the kernels would have read and written past the buffers on the card, whose memory is the machine's own in the no-OS images. Test: `make test-gpu-hostile-files` | `gpu/bm/runtime/ops/prog.asm`, `opg.inc` | fixed (every tensor's size is worked out from the keys and compared) |
| a tensor row longer than 16 MiB was copied past the end of the buffer it goes through on its way to the card, in the host's memory (GPU containers and no-OS GPU images). Test: the same, `a row of 2^25 floats` | `gpu/bm/runtime/ops/prog.asm` | fixed |
| a Q4_0 or MXFP4 matrix (Nemotron MoE, gpt-oss) whose rows are an odd number of 32 weights had the loader copy past its buffer in the host's memory until the engine crashed (not in a release). Test: the same, `embedding_length = 32` | `gpu/bm/kernels/sm86/ops_pack.asm` | fixed (such a file is refused) |
| a large `rope.dimension_count` had the GPU engines write their rotation tables past the end, from one number in the file. Test: the same | `gpu/bm/runtime/ops/prog.asm`, `gpu/metal/prog.s` | fixed (no more than the tables hold) |
| tensors without dimensions, an alignment of another type, more layers than the tables hold, a context of 0, and heads of Qwen4's second file that lie outside it or have no rows. Test: the same | `gpu/bm/runtime/ops/prog.asm`, `families/*.asm` | fixed |
| the model's name from the file went to the console, the log and the API with its control characters (GPU engines). Test: the same, `a name of control characters` | `gpu/bm/runtime/ops/prog.asm` | fixed |
| a file with a damaged header, refused by TIE's own GPU engine, was given to upstream's Qwen3.5 one, which checks less. Test: the same | `gpu/bm/engine.asm` | fixed |
| tie-metal and the ARM64 engine for NVIDIA's driver read a GGUF file's lengths, counts and offsets without comparing them with its end. Test: `make test-gpu-hostile-nv`, and `scripts/gpu/test_hostile_files.py --metal` on a Mac | `gpu/metal/gguf.s`, `prog.s` | fixed |
| the same two printed the name of an architecture they don't have as it stands in the file, with the bytes after it. Test: the same, `the architecture` | `gpu/metal/gguf.s`, `prog.s`, `gpu/arm64/prog_nv.inc` | fixed |
| a Gemma 4 file whose experts are more than about four times as wide as the model had the x86-64 CPU engine write past a buffer, and crash or hang. ARM64's buffer was right. Test: `make test-hostile-files` | `shared/gemma.inc` | fixed |
| `scripts/tie check` and `build` ran a file's chat template with no limit on time or memory, and in whatever jinja2 was installed, also one whose sandbox has a known way out. The compiled `tie build` had a time limit only. Test: `make test-tie`, `TestHostileTemplates` | `scripts/tie`, `server/internal/imagebuild` | fixed (a process of its own, with limits; from v0.9.4 on an interpreter of TIE's own in jinja2's place) |
| `scripts/tie check` ended in a Python error for keys of another type, arrays inside arrays or an alignment of 0, and printed names out of the file as they came. Test: the same | `scripts/tie` | fixed |
| a `response_format` schema whose `anyOf` or `oneOf` has a branch that is a definition referring only to itself sent the schema compiler into an endless loop, and nobody got an answer. The Go server ended it when the client hung up or at `TIE_REQUEST_TIMEOUT`, by starting the engine again; a no-OS image stood still until it was restarted (releases up to v0.8.6, on CPUs). Test: `make fuzz-jgram-x86`, `fuzz-jgram-a64` | `shared/jgram.asm`, `aarch64/jgram.s` | fixed (refused, with a 400; the compiler now counts its steps too, so that a mistake like this one ends in a 400. Test: `make test-jgram-x86`, `test-jgram-a64`) |
| the byte-level tokenizers looked through a whole word again for each merge, so that a word of 130,000 letters kept the engine, and everybody who waited for it, busy for more than ten seconds (releases up to v0.8.6). Test: `make test-long-prompt-x86`, `test-long-prompt-a64` | `shared/tokenizer.asm`, `aarch64/tokenizer.s` | fixed (a tree of the merges left: the time grows with the length alone, and the tokens are the same) |
| a Qwen3.5 `.asmbin` file without linear attention, whose header gives such layers a size of up to four billion all the same, had the x86-64 engine fill up to tens of GB of memory, until the system ended it or something else on the machine (releases up to v0.8.6).  GGUF files don't have this problem, nor does ARM64.  Found by the first long night run.  Test: `make test-hostile-files` | `shared/transformer.asm` | fixed (without such a layer its sizes count for nothing) |
| the ARM64 CPU engine printed a tensor's unknown type number with one wrong character, which could be a control character. Test: `make test-hostile-files` | `aarch64/gguf.s` | fixed |
| `tie build` and `scripts/tie build` wrote the command with the model's address into `BUILD.JSON`, with the login or the signature that an address can have.  The file is in the image, and the server gives it out (`scripts/tie`: releases up to v0.8.6).  Test: `TestBuildKeepsTheAddressSecret` | `server/internal/imagebuild/build.go`, `scripts/tie` | fixed (the address goes in without them) |
| the engine in an image that `verify --image --rerun` tries out could leave a link where its scores belong, and the program read the file it led to on your computer, for a checksum, or without end (`scripts/tie`: releases up to v0.8.6).  Test: `TestHostileEngine` | `server/internal/imagebuild/reference.go`, `scripts/tie` | fixed (a link is refused) |
| the same engine could write without end into the memory of `tie`, and its container ran on when `tie` gave up (not in a release).  Test: the same | `server/internal/imagebuild/reference.go` | fixed (16 MiB, and the container is stopped) |
| `tie build --push`: a registry could lead the login or the model on to plain HTTP, or to a server on your own computer (not in a release).  Test: `TestRegistryLeadsNowhereElse` | `server/internal/imagebuild/registry.go` | fixed |
| `tie build` rendered an unknown chat template with any `jinja2`; before 3.1.6 a template could leave its sandbox (not in a release).  Test: `TestHostileTemplates` | `server/internal/imagebuild` | fixed (such a `jinja2` is refused; from v0.9.4 on there is none) |
| the release's program `tie` took the digests that `tie start` and `tie build` rely on from the registry by tag, and was signed with them: whoever can write to the registry could have moved a tag in between (not in a release).  Test: `make test-dist` | `.github/workflows/release.yml` | fixed (only from images that the release signed) |
| the jobs that push and sign ran whatever `crane` was newest on GitHub, unchecked, and built the images on base images named by tag (releases up to v0.8.6; we know of no misuse) | `.github/workflows/release.yml`, `Dockerfile` | fixed (one version, held against Go's checksum database; base images by digest); BuildKit itself is still taken by tag |
| the server, `tie` and the GPU containers' front end were built with Go 1.24.7 (releases up to v0.8.6), for which holes in `net/http`, `crypto/tls` and `crypto/x509` have been published since, and which gets no fixes any more.  Nothing looked for that.  Test: `scripts/ci/known-holes.sh` | `server/go.mod`, `Dockerfile` | fixed (Go 1.26.12; every change is held against Go's list of holes, and each night main and the newest release) |
| the import image was built on a Debian image and packages of the day its digest was written down | `docker/import/Dockerfile` | fixed (it takes Debian's updates when it's built) |
| the import image has coldsnap 0.12.0, the newest, whose TLS library (rustls 0.23.43) and a few other crates had published holes, the worst of them rated moderate (releases up to v0.9.3).  It runs on the customer's machine, when `tie-import` uploads the image to their AWS account, and talks to AWS only; nothing of it is in what we build or serve.  Test: `scripts/ci/known-holes-tls.py`, which asks about each of its crates now | `docker/import/coldsnap.lock` | fixed (our own list of its crates, with the repaired ones) |
| a `$ref` in a schema was compared with the definitions' names as it was written: `#/$defs/a~1b` led to a definition `a~1b` and not to `a/b`, and a structured answer or a strict function call then followed another schema than the one asked for (releases up to v0.9.3, all engines).  It takes a schema with both names.  Test: `make test-jgram-x86`, `make test-jgram-a64` | `shared/jgram.asm`, `aarch64/jgram.s` | fixed (each spelling of a name is that name; a malformed reference and a definition that comes twice are refused) |
| the Helm chart's test pod, which sends the server's token to the server, was curl 8.11.1 (releases up to v0.9.3), for which 68 holes have been published since.  It runs for `helm test` only and talks to your own server.  Test: `scripts/ci/known-holes-others.py` | `deploy/helm/tie/values.yaml` | fixed (8.24.0) |
| the system image for a GPU in confidential mode on Google Cloud, which `scripts/gpu/cc-image.sh` makes, had NVIDIA's driver 595.112.07, for which a hole has been published on December 7, 2026: a program in the machine that can reach the card can write to memory that it may only read (not in a release).  Only TIE runs in that image.  Test: `scripts/ci/known-holes-others.py` | `scripts/gpu/cc-image.lock` | fixed (595.112.13) |
| `scripts/tie verify --url` and `replay --url` followed a server's redirect and took the token along, to any address and also over plain HTTP, and read an answer without end into memory (releases up to v0.8.6).  Test: `TestVerifyFollowsNoRedirect`, `TestReplayHTTPS` | `scripts/tie` | fixed (a redirect is an error, an answer has 64 MiB) |
| `tie replay` compared two numbers of a million digits, and `tie verify --receipt` a receipt with 100,000 names, in a time that grew with the square of them (not in a release).  Test: `TestReplayLongNumber`, `TestReceiptManyNames` | `server/cmd/tie/jsonvalue.go`, `server/internal/attest/verify/receipt.go` | fixed |
| `tie build --push`: the check that no registry leads to a server on your own computer didn't know `[::1]` without a port, `LOCALHOST.`, `x.localhost` and `0.0.0.0` (not in a release).  Test: `TestRegistryLeadsNowhereElse` | `server/internal/imagebuild/registry.go` | fixed |
| an NVFP4 tensor (Inkling 2) near the end of its file: the check that a file is whole didn't know this type's size, so the loader read the host's memory past the file and crashed (GPU containers and no-OS GPU images, not in a release).  Test: `make test-gpu-hostile-files`, which now attacks Inkling too, and moves a tensor of each type past the end | `shared/model_gate.asm` | fixed |
| an Inkling 2 file whose tokenizer has fewer tokens than the model was taken by the GPU engine; every other family's is refused.  Test: the same, `fewer tokens than the embedding has rows` | `gpu/bm/runtime/ops/families/inkling.asm` | fixed (refused, as on CPUs) |
| several containers that start on one volume and go on with one download wrote into the same file, and each checked what it had been sent, not what was on the disk: the first one done said "downloaded and checked", and its engine loaded a damaged file (releases since v0.6.0).  Test: `TestFetchTwoStartsOnOneVolume`, `TestFetchChecksTheDisk` | `server/fetch.go` | fixed (one downloads, the others wait, and the disk is what's checked) |
| links in that volume: the download, its marker and its check file were written through them, over whatever file the server may write; a pipe in their place held the start for good (the same releases).  Whoever can write to the volume is trusted, but not with other files.  Test: `TestFetchWritesThroughNoLink`, `TestFetchNoFiles` | `server/fetch.go`, `server/internal/modelcrc` | fixed |
| an address with a signature (`TIE_MODEL_URL`) was told whole, signature included, to the host that its server leads on to, in `Referer` (the same releases).  A login in it wasn't, and the server's own token never is.  Test: `TestFetchTellsTheHostNothing` | `server/fetch.go` | fixed |
| a file whose rows are wider than 8,192 values, with a Q6_K embedding, had the ARM64 CPU engine write past a buffer in exact mode, up to 26 KB from the file over the engine's own state (v0.5.8 to v0.8.6).  A second buffer beside it was too short above 19,968 values.  Found by a long night run.  Test: `make test-hostile-files` | `aarch64/transformer.s`, `aarch64/q6k.inc` | fixed (room for the widest rows that the loaders take) |
| the same for a mixture of experts (`qwen3moe`, `qwen35moe`) wider than 8,192 values: the ARM64 CPU engine's loader didn't hold the model's width against the buffers for the experts (v0.6.0 to v0.8.6).  Test: `make test-hostile-files` | `aarch64/gguf.s` | fixed (such a file is refused) |
| an Inkling 2 file whose rows are close to 32,768 values wide had the ARM64 CPU engine write past the end of a worker thread's stack, with 2 threads or more (not in a release).  Test: `make test-hostile-files` | `aarch64/nv.inc` | fixed (fewer rows at a time when they are that wide) |
| a Qwen3.5 mixture with so few layers that none keeps a cache, and too large for the larger prompt chunks, ended the GPU containers' engine at the start with a division by zero (not in a release).  Found by the same run.  Test: `make test-gpu-hostile-files` | `gpu/bm/runtime/ops/prog.asm` | fixed |
| a model file whose sampling limit leaves out the end of text and every token that a grammar allows had both CPU engines, and the GPU engine, which has the same code, go on with a token the grammar refuses; the CPU engines then kept its text in a buffer made for 255 bytes, whatever its length, and wrote past it (`response_format` and `tools`, releases up to v0.9.0; the model file has to be made for it, and we know of none). Test: `worker_test.py --group vocab` with a Qwen3.5 file, `make test-jgram-x86`, `test-jgram-a64` | `shared/pick.inc`, `shared/jgram.asm`, `aarch64/main.s`, `aarch64/jgram.s` | fixed (the request ends with an error, and the grammar refuses a longer token where it keeps the text) |
| a model file in which two numbers were each allowed, but not together, had the x86-64 CPU engine write past the buffer for a row while it was loading, over addresses that it then called; whoever made the file could have run code in the engine.  Both CPU engines wrote past buffers for other such files, a Qwen4 file with very wide streams or experts wider than 30,816 values for example (releases up to v0.9.3; the file has to be made for it, and we know of none).  Test: `make test-widths`, `make fuzz-rooms`, `tests/security/rules/sizes.py`, `jumps.py` | `shared/gguf.asm`, `aarch64/gguf.s`, `loader.s` | fixed (no row is longer than its buffers, also where its length is a product; what the engines call lies in front of every buffer) |
| a Gemma 4 file with per-layer embeddings and experts together had the x86-64 CPU engine read past the model's memory, and one request's prompt could change the answer of the next (releases up to v0.9.3; no known model has both).  Test: `make test-widths` | `shared/gguf.asm`, `aarch64/gguf.s` | fixed (such a file is refused) |
| a chat message at the very end of an engine's room for a prompt was written a few tokens past it, for Qwen4 and Qwen3.8 with thinking (releases up to v0.9.3; our server doesn't send one there).  Test: `make test-widths` | `shared/tokenizer.asm`, `aarch64/tokenizer.s` | fixed |
| a model file with a key that is almost `general.alignment`, or a Qwen4 table that is there twice, was read as one model by the CPU engines and as another one by the GPU engines (releases up to v0.9.3).  Test: `tests/readers/same_test.py` | `shared/model_gate.asm`, `runtime/ops/prog.asm`, `shared/qwen4.inc`, `aarch64/qwen4.inc` | fixed |
| a token whose text is longer than what the no-OS images' CPU engines hand on at once left the request, and every later one, without an answer, while the health routes went on answering (releases up to v0.9.0; the model file has to be made for it, and we know of none). Containers aren't affected. Test: `make test-baremetal-vocab-x86`, `test-baremetal-vocab-a64` | `x86/baremetal/engine/asmllm.asm`, `aarch64/baremetal/engine/asmllm.s` | fixed (more than 64 KiB for one token ends the request with a 500, and the image serves on) |
| the release took up an image under its version tag by labels that the image has of itself, and signed it (releases up to v0.9.0; we know of no misuse).  Test: `make test-dist` | `scripts/dist/build-push.sh`, `.github/workflows/release.yml`, `gpu-container.yml` | fixed |
| a disk on its way into an AMI or a Google Cloud image had a name in the bucket that could be guessed, and was not looked at again (releases up to v0.9.0).  Test: `make test-dist`, `TestMachineImage` | `scripts/dist/publish-aws.sh`, `publish-gcp.sh`, `server/internal/imagebuild/ami.go` | fixed |
| a console or power button address in `LLM.CFG` (`uart=`, `power=`) that lies in memory: what the console printed was written there, over the model for example, after it was measured, and a word of memory could get into the log. It takes somebody who can write the boot disk; `tie verify --config` fails then (releases up to v0.9.1).  Test: `make test-firmware-x86`, `test-firmware-a64` | `platform/console.*`, `power.s`, `acpi.*` | fixed (only addresses where the firmware has no memory) |
| an embeddings answer close to 4 MiB, from an image whose model name (`model_name=`) is hundreds of characters long, ran past its buffer into another request's answer (releases up to v0.9.1).  Test: `make test-vec-attack-x86`, `-a64` | `platform/vec.asm`, `vec.s` | fixed (413 `answer_too_large`) |
| the image for a GPU in confidential mode took a build manifest of any size and wrote it into an answer of 4 MiB (not in a release).  Test: `make test-firmware-x86` | `platform/google.asm` | fixed (1 MiB at most, as in the other images) |
| on Intel TDX, a halt showed the host three registers of the code that it interrupted (an image you build; none is published).  Test: `make test-baremetal-tdx-x86` | `platform/tdx.asm` | fixed |
| on Intel TDX and AMD SEV-SNP, a memory map that goes past 32 TiB had the image use one address for its own memory and for memory that the host sees (an image you build; none is published).  Test: the same | `platform/mmu.asm`, `tdx.asm` | fixed (it doesn't start) |
| ACPI tables that end early were read past their end: the list of cores, the power-off package, the power button and, on ARM, the SMMU's table, where a stream past its end could be written to.  Test: `make test-firmware-x86`, `test-firmware-a64` | `platform/acpi.*`, `smp.*`, `kernel.asm`, `power.s`, `smmu.s` | fixed |
| the no-OS images compared each block of the model with its check file once, and took what the disk gave for a second reading of it as it came; a disk that gave other bytes then changed the model, and it was still called verified (releases up to v0.9.3; images with a proof of what runs weren't affected, for they read the model into memory first).  Test: `make test-model-check-x86`, `-a64` | `platform/verify.*`, `efi.*` | fixed (nothing gets to the engine that wasn't compared in the same reading) |
| the GPU images on AWS with a Qwen4 model and its table: the two files' checks shared their memory, so with a damaged check file the start, which had failed already, went on reading into memory that it had given back, and one file's verdict could stand for the other's (releases up to v0.9.3).  Test: `make test-model-check-x86` | `platform/late.asm`, `verify.asm` | fixed (each file has its own, and nothing is read after a start that has failed) |
| the watchdog, when the firmware hung and the engine worked again meanwhile, could start a second restart on the stack of the first; on x86-64 the firmware's code, whose pages can be written, stayed executable after a call that failed (releases up to v0.9.1).  Test: the same | `platform/watchdog.*`, `mmu.asm` | fixed |
| a token with a text of more than 64 KiB was copied past the end of a buffer in tie-metal, over memory of the engine's own (releases up to v0.9.1; the model file has to be made for it, and we know of none). Test: `make test-metal-hostile` | `gpu/metal/worker.s` | fixed (such a text goes out from where it lies, as on CPUs) |
| a function's schema without `strict` that has errors inside each other took twice as long with each level: one request could keep the engine, and everybody who waited for it, busy for more than eight seconds (`tools`, releases up to v0.9.3). A schema with 64 long names that begin alike took longer than it should, too. Test: `make test-jgram-x86`, `test-jgram-a64`, `errors inside each other` | `shared/jgram.asm`, `aarch64/jgram.s` | fixed (what is compiled a second time has a limit; the slowest takes 10 ms) |
| `tools/tokhost.py`, which keeps the logs that a board or a USB stick sends, took as many of them as anybody who reaches its port sent, 64 MiB each, until the disk was full (releases up to v0.9.3).  It listens on this machine alone unless it's told otherwise. Test: `scripts/test_tokhost.py` | `tools/tokhost.py` | fixed (4,096 logs and 4 GiB, unfinished ones too) |
| in fast mode on a Mac's GPU, a prompt's matrix products read past the end of rows that aren't a multiple of 64 values long, into other weights and into what lay behind the prompt's own rows (releases up to v0.9.3; no released model that we know has such rows). Test: `make test-metal-shapes` | `gpu/metal/pack.s` | fixed (such a file is refused in fast mode; exact mode takes it) |
| in fast mode on a Mac's GPU, the router of a gpt-oss file with many experts and few heads wrote its numbers past the end of a buffer, over the engine's own (v0.8.8 to v0.9.3; the file has to be made for it: gpt-oss-20b is far inside). Test: the same | `gpu/metal/prog.s` | fixed (the buffer has room for every expert) |
| in fast mode on a Mac's GPU, the products of a prompt's experts read past the last row where rows aren't a multiple of 64 values long. What lay there was multiplied by 0, but an earlier request's bytes there could be no number, and then the request ended with an error (releases up to v0.9.3; no released model that we know has such rows). Test: `make test-metal-after` | `gpu/metal/kernels.metal` | fixed (the engine writes zeros there) |
| in fast mode on a Mac's GPU, a damaged model file could leave numbers that are none behind an answer that had ended well, and the next request then ended with an error (releases up to v0.9.3). Test: `make test-metal-after` | `gpu/metal/worker.s` | fixed (the caches are cleared) |
| on a Mac's GPU, a model file without one of its norms, or without Qwen4's convolution, was taken where the graph program calls that tensor optional: the file's first bytes were read in its place, and the answers were nonsense without a word (releases up to v0.9.3; gpt-oss, Qwen3.5 and Qwen4 files; nothing outside the file was read). Test: `make test-metal-fuzz` | `gpu/metal/prog.s` | fixed (such a file is refused, with the tensor's name) |
| on a Mac's GPU, a pass for which macOS gave no command buffer or no encoder counted as done, though nothing had run: the answer went on with the token or the scores that the request before had left (releases up to v0.9.3; it takes a GPU or a driver that fails, and we know of no way to bring that about from outside). Test: `make test-metal-after`, `lost` | `gpu/metal/mtl.s`, `prog.s`, `worker.s` | fixed (the engine ends; and the places of a pass's token and scores are emptied before it) |
| on AMD's V710, a model file with Qwen3-4B's or 8B's layers and width and with other numbers beside them passed as one of those models: with 256 heads and a long context, attention wrote past its working memory on the card, and the engine could ask for all of the card, up to the 64 KiB that belong to the host (the container's engine, releases up to v0.9.3; it takes the model file). Test: `make test-amd-left` | `gfx11/ops_pack.asm`, `gpu/vfio/amd/gpu_amdvf.asm` | fixed (a shape whose sums don't fit takes the form that needs none; a test runs files of many shapes and looks at every launch's accesses; the last 512 MiB are never given out) |
| on AMD's V710, the driver went by the numbers in the card's firmware files, in the table that the host gives and in the host's word on the card's memory: a damaged file could copy the engine's own memory to the card (the image has the pinned files, by their checksums; it takes a changed image, or the host). Test: `make test-amd-host` | `gpu/amd/psp.inc`, `core.inc` | fixed (each part lies inside its file and its room before anything goes to the card) |
| a GGUF file with two lists of tokens: tie-metal's graph went by one and its tokenizer by the other, so that scores of a request could be read past the end of the logits, from memory that the GPU shares, with other requests' state in it (releases up to v0.9.1; the model file has to be made for it, and we know of none). Test: the same, and `scripts/gpu/test_hostile_files.py`, `a key twice` | `gpu/metal/gguf.s`, `worker.s` | fixed (tie-metal and the ARM64 engine for NVIDIA's driver refuse a file with a key twice, and tie-metal's worker one whose tokens aren't the rows of its embedding) |
| `tie start` and `tie stop` went by the server's name alone (v0.9.0).  Test: `go test ./cmd/tie` | `server/internal/start` | fixed (a number for each start) |
| `tie replay` could take an answer with changed or added fields for the same one, and `tie verify --receipt` one with a text beside its message, or with calls that its fingerprint could stand for too (releases up to v0.9.1).  Test: `TestReplayChangedAnswer`, `TestReceiptAnswerReadOneWay` | `server/cmd/tie/replay.go`, `server/internal/attest/verify/receipt.go` | fixed (the answers are compared as they are, member by member) |
| `tie verify` could end with a panic over a boot log of Google's whose lengths wrap around (releases up to v0.9.1).  Test: `TestGoogleLogLengths` | `server/internal/attest/google.go` | fixed |
| `tie verify` read what Google's firmware says on memory encryption and Secure Boot from the whole boot log, also from what was measured after the firmware had handed over (releases up to v0.9.1).  Test: `TestGoogleFirmwarePart` | `server/internal/attest/google.go`, `eventlog.go` | fixed (only the firmware's own part counts) |
| the engine in an image that `tie verify --image --rerun` tries out had a folder of this computer to write into, without a limit, and `tie` read all of what it left there (releases up to v0.9.1).  Test: `TestHostileEngine` | `server/internal/imagebuild/reference.go` | fixed (one file, 256 MiB at most; the container's own disk is read-only) |
| `tie chip` ran `build/asm-llm`, `tie replay --engine` `build/server/server`, and `tie build` with programs of one's own a script, out of the folder that `tie` was started in (releases up to v0.9.1).  Test: `TestNothingRunsFromHere`, `TestFirmwareReadme` | `server/cmd/tie/chip.go`, `replay.go`, `server/internal/imagebuild/own.go` | fixed (what `make` wrote beside this `tie`, or what is named) |
| the Python tools that ask a server with its token followed a redirect and took the token along, to any address and over plain HTTP (releases up to v0.9.1).  Test: `make test-eval` (`scripts/test_token_redirect.py`) | `tests/exact/answers.py`, `scripts/baremetal/coldstart.py`, `azure/stoptest.py`, `gcp/9-soak.sh`, `gpu/vfio/choice_test.py`, `scripts/ci/known-holes-tls.py` | fixed |
| JSON inside the text of a call's `arguments` was not counted by the limits on a request's shape, and functions could have more values than is good for the server's memory: with the token, a few requests of 1 MiB took several hundred MiB before they had their turn (v0.9.0 and v0.9.1).  Test: `TestPreAdmissionMemoryBounded`, `TestToolsManyValues` | `server/tools.go`, `rulevm.go` | fixed (32,768 values in a request's functions and arguments together) |
| a list of numbers could be as long as the body, and one of empty texts 4,096 long in each of many places, also where the server makes a message, a part of one, a call, a stop text or a question of every element: with the token, a few requests of half a MiB took up to 600 MiB before they had their turn (releases up to v0.9.1).  Test: `TestPreAdmissionMemoryBounded`, `TestCheckShape` | `server/admit.go` | fixed (down to the lists of parts, calls and options, an element counts against the limit of 16,384 objects and arrays; an object there has 4,096 members at most) |
| with HTTPS on, an HTTP/2 connection could have 100 requests open, and the server kept each one with its head until its client had the answer: a client that takes none, on many connections and without a token, could take several GiB (v0.5.0 to v0.9.3).  Test: `TestHeadsAreBounded`, which sends every form of a head, a handshake and an unfinished body on as many connections as asked | `server/connlimit.go`, `main.go` | fixed (16 connections speak HTTP/2 at a time, 512 may be in the middle of a head) |
| on `/v1/systemone`, which only containers with a Kev model answer, lists inside each other were written out with their indentation, copied at each depth, and only then compared with the limit: one request of 1 MiB allocated up to 1.6 GiB before it had its turn, and five at a time took 700 MiB (v0.5.0 to v0.9.3).  Test: `TestBodiesAreBounded`, `make test-bodies`, which make bodies from every field of every route | `server/systemone.go`, `admit.go` | fixed (the text has its limit while it's written) |
| a damaged model file with a weight that isn't a finite number could give ordinary answers, and not the same ones on x86-64 and ARM64: such a value got lost in front of a gate, in a choice of experts, or where a row is rounded to 8 bits (releases up to v0.9.3).  Test: `make test-weights`, `make test-exact-finite`, `make test-gpu-gate-weights` | `shared/math.asm`, `moe.inc`, `aarch64/math.s`, `moe.inc`, `gpu/bm/runtime/ops/finite.inc` | fixed: no engine starts with such a file |
| with Qwen4's own layer guessing ahead on NVIDIA (`TIE_DRAFT=1`), how often the guesses for one request had been right was kept for the next one, and had a say in how many tokens its passes took: no text and no answer, but the times of a request could depend on the one before it (found before a release had it).  Test: `make test-gpu-state` holds each launch of a request against a new engine's, with a fixed number of tokens a pass; that the record begins anew is in the code and has no test of its own | `gpu/bm/runtime/ops/draft.inc`, `prefix.inc` | fixed |
| on ARM64, requests that ran at the same time on a model with Mamba-2 layers (Granite 4.0-H, Nemotron 3; any format but Q4_K_M and Q4_K_S) shared the one running state of those layers: what one request was about could show up in another one's answer, and most of these answers were wrong.  The container `server-granite-4.0-h-micro-q8_0` did so by default (v0.7.1 to v0.9.1; the engine since v0.7.0).  x86-64 has always run one at a time.  Test: `make test-slots-a64`, `test-slots-x86`, the group `unsupported`, and `make test-together` | `aarch64/main.s` | fixed (one request at a time) |
| several requests in one pass on an A10G, L4 or L40S (`TIE_SLOTS` of 2 or more): each had a sixteenth of a scratch buffer for its attention, and in exact mode Qwen3.5, 3.6 and 3.8 needed more from a context of about 4,000 tokens on.  One request's part ran into the next one's, and that of the last of sixteen past the end of the buffer; the answers were wrong and could depend on each other.  A Gemma 4 file without a single sliding layer could do the same with a long context; it has to be made for it, and we know of none (v0.9.0 and v0.9.1).  Test: `make test-gpu-slots` | `gpu/bm/runtime/ops/slots.inc` | fixed (a request's part is the scratch divided by the requests that there can be, and requests take turns at an attention that needs more; with a running state several requests only with a file and a card that ran them so, whatever `TIE_SLOTS` says) |
| in the GPU images without an operating system, why a schema was refused lay in one place for all requests, and the answer was written a round later: of two that were refused as they started, the first client read the words about the second one's schema, up to 238 bytes, which can name a field of it (v0.8.8 to v0.9.1; found by reading, not seen on a machine).  Test: `make test-answer-x86`, `-a64` | `platform/api.asm`, `api.s` | fixed (why a request was refused is copied into its own record at once) |

Looked at in the same review, and attacked by the same tests, without a hole found: the GGUF loader of both CPU engines
for every family but Gemma 4 above, Inkling 2's and Qwen4's among them, with its tokenizers, merges and list of templates
(`make fuzz-files`), the `.asmbin` loader of both but for the sizes above, versions 1 to 4 (`make fuzz-files`, `scripts/test_model_check.py`), and the
server's reading of a GGUF file's architecture (`FuzzGGUFArch`).
