# Our own work on a GPU in confidential mode

A design, and a proof of it, run on a card on December 23, 2026: encrypted copies in and
out, a kernel of ours with the right result, new keys while it works, and a fixed
schedule that takes about 0.02 ms a token. TIE's server ran on it the same day, in [our own system image](#the-image-for-it) too. On December 25, 2026, our image without an operating system ran there too, with a driver of our own and NVIDIA's firmware 595.112.07: the recorded answers came out right, and [the evidence passes every check](#what-was-shown-and-where).  **Nothing of this is released.** The hang that we had at the start
of some sessions is gone since we changed one thing ([below](#the-proof)). How somebody else would check it: [step by step](#checking-the-evidence-step-by-step).

In confidential mode an NVIDIA GPU's memory is closed to the CPU, and the GPU
reads its work only from that memory. So `tieops`, which writes queues and
launch descriptors through a window into GPU memory, stops there
(docs/GPU-OPS.md, "Confidential mode"). This page says how to start work
anyway, with no NVIDIA library.

**Where it comes from.** NVIDIA's open kernel modules (MIT), 620.85.02, commit
f6913565, compared with 595.91.07: `kernel-open/nvidia-uvm` (`uvm_channel.c`,
`uvm_hopper_sec2.c`, `uvm_hopper_ce.c`, `uvm_conf_computing.c`) and
`src/nvidia` (`ccsl.c`, `kernel_channel.c`, the `conf_compute` and `spdm`
folders). Nothing was observed from CUDA. The text and the code are ours, written after reading
that source. Method numbers and structure layouts are NVIDIA's facts, and the MIT
notice goes with whatever ships that code (`licenses/notices/nvidia-open.txt`).

## The two memories and the three channels

| memory | who can read it | what is in it |
|---|---|---|
| shared: system memory the VM opens to devices | the host, the GPU | ciphertext, tags, signatures, "done" counters |
| protected: the GPU's memory | the GPU only | weights, KV cache, programs, launch descriptors, the queues of the copy and compute channels |

A channel is a queue of pushbuffers for one engine. Which memory its queue lies
in is fixed by the hardware:

| channel | its queue | what crosses with it |
|---|---|---|
| security engine (class CBA2) | shared, and every operation signed | decrypts shared to protected, up to 2 MiB at a time, 16-byte steps; writes a 32-bit counter |
| copy engine (class CAB5, opened with keys) | protected | decrypts in, encrypts out, 32-byte steps |
| compute (class CEC0) | protected | nothing: it has no keys and cannot touch shared memory |

**May an ordinary process open them? Yes, by the source.** The class CBA2 is
marked for callers without privileges, and so is the control that returns a
channel's keys (GET_KMB, C56F010B). The driver keeps a key pair for user
processes' security-engine channels apart from the kernel's, and its memory
manager has a path for registering such a channel. What it needs first is the
GPU's ready state (`nvidia-smi conf-compute -srs 1`, root, once per boot).

## Starting work

At the start the security engine is the only way in. For each submission to
another channel the CPU encrypts three things into shared memory: the
pushbuffer, the 16 bytes around its queue entry, and the 16 bytes around the
queue's end pointer. One security-engine pushbuffer decrypts them in that order
into protected memory and raises a counter in shared memory; the CPU sees it and
rings the other channel's doorbell.

The doorbell has to wait until the pushbuffer is in place. A semaphore in the queue before it
does not help: the card reads an entry's pushbuffer ahead, as soon as it sees the queue's new end, and
then has read what was there before. Our engine's first launch on a card never ran for this reason; NVIDIA's
own code sets a flag (SYNC_WAIT) on entries that must not be read ahead.

The counters that say "done" are in shared memory, where the host can write them too, and it decides when a doorbell arrives.
So they only tell the CPU when to go on.  What must not happen before a copy waits for it on the card:
the security engine writes a launch's queue entry, but the queue's end is moved by the copy channel that brings the launch's data,
after its copies, as in [a turn](#what-crosses-for-one-token).  A doorbell before that finds nothing to run.  Bytes that come out
wait for a count in protected memory, which the same channel writes after each of its messages.  And before one of the 16 places
for a channel's pushbuffers is written again, an answer that only the card can have sealed has to say that it is free.
This order has run on the model of a card, not on a card yet.

Answers come back through the copy engine. It waits for the compute channel's
semaphore in protected memory, encrypts the bytes into shared memory with a tag,
then copies a counter the CPU left in shared memory to where the CPU watches.

## Encryption, IVs, keys

- **Data**: AES-256-GCM, a key for each direction, 16-byte tags. The 96-bit IV is
  a 32-bit message count, then a 64-bit channel count, XORed with a mask from the
  driver (zero for a Blackwell copy channel). Both ends count, starting with 1;
  the IV is not sent. So a message changed, repeated, dropped or out of order
  fails, and the channel ends. On the card we ran, the GPU then had to be reset.
- **Signatures** on the security engine: HMAC-SHA-256 over the operation's
  (method, value) pairs as little-endian words, then a 256-bit nonce whose low
  192 bits count.
- **IV rotation**: at half of a channel's 2^32 messages, wait until it is idle and
  ask the driver for the next channel count (C56F010C). At 500 tokens a second
  that is every 50 days.
- **Key rotation** on Blackwell is **the client's job**. The driver neither watches
  the counts nor gives notice there: its timer and its trigger exist for Hopper
  only (read in 595.91.07). So for each channel:
  1. The client counts blocks and messages for itself. For a copy channel the driver looks at
     no count. GET_KMB takes a buffer for them all the same, and on Blackwell the
     driver never gives it back: it stays mapped in the kernel after the channel is gone,
     two failed assertions a session in the log. So we hand one over for the security engine's
     channel only, where the driver reads it at the close.
  2. New keys are due after 24.3 billion blocks of
     16 bytes plus messages, about 389 GB, at the default setting (attacker's
     advantage 2^-60). `Keys.Due` says so from the lower mark the driver gives on,
     23.3 billion.
  3. With both copy channels idle, one control asks for new keys (2080111C, open to an
     ordinary user), and GET_KMB returns them. The IVs start again from zero. The old
     keys open nothing any more.

  Forced on the card: 50 key changes for both channels and 100 new IVs in one run, with right
  answers after each and an old key that opens nothing. The security engine's count buffer must be
  ordinary memory: the driver refuses one allocated as a notifier. On Hopper (H100) the driver does
  watch, and says when ([New keys on Hopper](#new-keys-on-hopper)).
- **The security engine's key** is one for all user processes on the card, and NVIDIA's own
  memory manager leaves it unrotated. After the start we send nothing through that
  engine, so it stays far below the limit. Changing it works on the card
  (`-security-key`), but every other user process there would have to take the new one.
- **We write no cryptography.** Go's crypto/aes, crypto/cipher, crypto/hmac and
  crypto/sha256 do it, in the server.

## Go and the assembly worker

**In confidential mode the Go server owns the card.** It makes the ioctls, holds the channels and their keys,
encrypts and decrypts, and rings. The reason: it has to hold the keys anyway, as the cryptography is
Go's, and its code for this has run on a real card. The worker keeps what it is good at: the model's graph, the launch descriptors,
the tokenizer. **This is for confidential mode only.** Everywhere else the assembly worker
drives the card itself, as before.

The worker reaches a card through four calls (allocate, copy, submit, wait; `bm_env`). In confidential mode they
go to the server, through one block of the VM's own (encrypted) memory that both map, passed as a file
descriptor at the start. Memory that the worker writes itself, launch slots and the state
block, is ordinary memory of its own at the same addresses. A fifth call says which bytes of it are to be sent.
The worker never sees a key, and nothing is read twice from shared memory.

Traced on the Blackwell engine with a file of Qwen3-4B's shape: of 31 allocations the CPU touches four. A token is 383
launches, written once at the start, and 32 bytes of state; a chunk of 512 prompt tokens is 348 launches (696 KB); loading is 533
copies (2.9 GB).

**One process per card, a hard limit.** On the ordinary path two processes at once on one Blackwell hung now and then, and some
gave wrong answers. With the doorbell rung through BAR0 some work was left waiting; through BAR1 none was in 202 runs
([GPU-OPS.md](GPU-OPS.md#the-sm120-build-blackwell)). There the queues and their end pointers reach the GPU through BAR1.
In confidential mode they do not: the GPU's own engines write them into its memory, and the security engine's are in the
VM's memory. Two processes have not been tried in this mode. The server takes the
card for itself and refuses to start, with a clear line, when another process has it: it asks NVIDIA's driver who has work
on the card, and takes a lock on the device file.

**State, December 23, 2026: gives the right answers on real cards, with two models ([below](#the-engine-on-a-card)), and under the server (the section after that). There is no image to download.**
The engine's end is `gpu/bm/cc/client.asm`, the server's `server/internal/gpucc/worker` (the calls) and `card`
(the card); `gpucc-engine` runs the engine on a card for tests. `make test-gpu-cc` holds it against today's engine: a recorder writes down
every launch and every byte that today's engine puts where the GPU reads it, and before every launch the
model card's protected memory has to be the same, byte for byte. It is, for four small models' worth of prompts in several chunks,
tokens by the short way, prompts between them, and more tokens than the queues are long. Other tests: a message
changed by the host ends the session, copies of any address and length, new keys on the way, a launch that has to
wait for its data. Everywhere else the engine's launches are what they were before this change (recorded and compared, exact
mode too, on Blackwell's and on the older cards' kernels).

A token costs two calls between the engine and the server: 1.8 us in all with a free CPU for each, and 5 to 45 us on a
machine whose two CPUs other programs kept busy. When one side has gone to sleep, after 20 ms without a call, waking it
takes about 70 us, and up to 200 on that busy machine.

### The engine on a card

On December 23, 2026, on a Google Cloud G4 (g4-standard-48: 48 CPUs, RTX PRO 6000 Blackwell, driver 595.112.07) in confidential
mode, with Unsloth's Qwen3-4B Q4_K_M, as an ordinary user, alone on the card. "Exact" is a
build with the pack's exact rows switched on; the ordinary Blackwell build refused exact mode then ([GPU-OPS.md](GPU-OPS.md#the-sm120-build-blackwell)).

**Exact mode, against the CPU engine's exact mode on the same machine.** First tie-exact/0.1 (two machines, one after the other):

| prompt | runs | 80 greedy tokens | scores after the prompt |
|---|---|---|---|
| a question, 25 tokens | 9, in 6 processes | the same each time | the same bytes |
| a licence text to summarise, 1,302 tokens | 5, in 4 processes | the same each time | the same bytes |
| made-up tokens, 1 and 513 | 1 each | not run | the same bytes |

Then tie-exact/0.2 ([EXACT.md](EXACT.md#version)), on a third machine that evening:

| model | prompts | runs | 80 greedy tokens | scores after the prompt |
|---|---|---|---|---|
| Qwen3-4B | 25 and 1,302 tokens | 2 each | the same, and 0.1's | the same bytes |
| Qwen3.5-4B (Unsloth's Q4_K_M) | 25 and 1,303 tokens | 2 each | the same | the same bytes |

**New keys while it works.** Qwen3-4B wrote 2,500 tokens in exact mode, on past its end token, with new keys forced after every 64 KiB: seven
times. The first 2,024 are those of the CPU engine, run on another machine; more it could not write at a time. If the changes came
evenly, five of the seven lie within them.

**Fast mode, against the CPU engine's exact scores:** correlation 0.9989 (25 tokens), 0.9997 (513), 0.9994 (1,302) and 0.9995 (1). For the 25 tokens the top
two change places, 33.03 and 32.35 in exact mode, 31.93 and 32.18 in fast, so fast mode's answer starts with another word. It
was not compared with fast mode on a card outside confidential mode.

**Speed**, a prompt of 512 tokens and 128 decoded, median of three:

| | prompt tok/s | decode tok/s |
|---|---|---|
| fast | 22,500 | 330 |
| exact | 8,200 | 196 |

**Loading** takes 2.0 s, after 0.4 s to open the card; a run of 80 tokens ends 3.2 to 3.4 s after it began. The first try took 33 s in fast mode and 41 s in exact, for two reasons:

| | | before | after |
|---|---|---|---|
| Every allocation was also mapped in an address space that no channel uses, in 4 KiB pages, as the engine's own driver does. In this mode NVIDIA's driver has the GSP write each page table | 31 allocations | 21 to 29 s | 2.5 ms |
| The CPU did not cache the memory that both sides see | 2.8 GB encrypted and copied in | 11 to 12 s | 1.4 s |

Cached is safe there by the driver's own rules: it maps system memory for the GPU as coherent, so that the GPU looks into the CPU's caches,
whichever way the CPU maps it.

On an earlier machine that day the first launch never ran, because the card had read its pushbuffer ahead ([above](#starting-work)). The
handover between engine and server, measured there: 1.14 us for a token's two calls, and 99% within 0.7 us between submit and wait.

Qwen3.5-4B in fast mode: 12,300 and 191 tok/s, correlation with the CPU engine's exact scores 0.9997 (25 tokens) and 0.9994 (1,303), the same top token. Not run in this mode: other models, and runs of hours.

### The server on this engine

`scripts/gpu/cc.sh` builds `build/gpu/cc/tie-gpu-cc`, the server's engine for such a card (`TIE_ENGINE_PATH`): one static program, the Go
program that owns the card (`server/cmd/tie-gpu-cc`, `card.Host`) with the GPU container's worker inside, built with Blackwell's kernels
(`scripts/gpu/vfio.sh nvidia-cc`). It is one file so that the digest of the engine that the server measures covers both. Exact mode
starts for the files it starts for on any Blackwell card ([GPU-OPS.md](GPU-OPS.md#the-sm120-build-blackwell)).

It runs as two processes and the worker. The outer one is what the server sees. It only watches the inner one, which has the
card, because NVIDIA's driver can hold a process for good when the card has stopped.

At each start, before it sends anything of the model to the card, it asks the card for its signed report on a new random number, checks it up to
NVIDIA's root, and checks that confidential mode is on for production and developer mode is off.

**There is no CPU engine behind it.** What happens instead of an answer:

| what goes wrong | the request | the server |
|---|---|---|
| no card, not NVIDIA's, not in confidential mode, or another process has it | there is none yet | does not start, and says why (status 78, as for a model that the engine cannot run) |
| a launch does not end within 30 s, a message was changed, or new keys are refused | ends with an error, not as if finished | starts the engine once more; the card then does not work, so the server stops and says that the machine has to be restarted |
| a call to the driver does not come back | the same, after 50 s | the same |
| the worker itself fails | ends with an error | starts it again, as for every engine |

`make test-gpu-cc` tries each of these but the first line's real cards on the model of the card, and holds the worker's launches against those of the test
program above, byte for byte. With a temperature above 0 the engine draws the token on the CPU, as on every GPU, from scores that it
fetches out of protected memory. That costs more here than elsewhere (below).

**On a card** (G4, December 23, 2026, Qwen3-4B, exact mode, Ubuntu's stock image): ready 2.5 s after its start. 400 tokens took 1.95 s, and 2.96 s with a
temperature of 0.7, so a drawn token costs about 2.5 ms more. A second program was refused with a line that says why. With the worker
killed, the request ended with an error, and the server was ready again within 6 s. The driver logged no error. A message
changed by the host, a launch that does not end and a refused key change have been tried under the server on the model of the card only.

The evidence for a client (`google-vtpm`) has the GPU's report whichever engine runs. What says that the GPU computed the answers is the
measured engine: compare its digest with `tie-gpu-cc`'s (`--engine-sha256`).

## What crosses for one token

Today the host writes a small state block (token, position), a semaphore value, a
pushbuffer, a queue entry and a pointer, and reads the next token, which the GPU
has chosen. In protected memory all but the token can stay still, on three channels
whose queues hold the same entry in every place:

1. **In: one message**, the state block (token, position; 96 bytes). The CPU encrypts it and rings
   the *message channel*. Its fixed pushbuffer decrypts it into the state block, moves
   the ends of the other two queues on by one, and rings their doorbells.
2. The *compute channel* runs the launch and raises a semaphore in protected memory.
3. **Out: one message**, the state block again, now with the next token. The *answer channel*, a
   second copy channel in the same group, waits for that semaphore, clears it,
   encrypts the answer, moves the end of the message channel's queue on, and says
   "done".

It never runs early: the message channel's queue always ends one entry ahead, but
nobody has rung for that entry, and only the CPU does, after the message is there. The
GPU rings through a mapping of the doorbell page (class C661). If a driver does not
give that mapping, the CPU rings all three.

That is NVIDIA's own fast path (its WLC and LCIC channel pair) with the token in
place of a pushbuffer: one encryption, one decryption, no signature, no use of the
security engine, 0.2 us of a CPU's time (`gpucc.Turn`). Measured on the card, a whole turn
with a small kernel in it takes **0.02 ms**; the simple way, every submission through the
security engine, takes 1 to 1.2 ms ([below](#what-a-session-costs)). A model that makes 200
tokens a second would lose nearly a fifth of them the simple way, and less than one in a hundred
with the fixed schedule. A prompt's launches are recorded per chunk today and would
cross as one batch of up to 2 MiB.

## Who is at the other end

- The driver makes the channel keys in a session (SPDM) with the GPU. The GPU signs
  the session's key exchange; the driver checks that signature with the certificate
  chain the GPU gave, but leaves the chain itself unchecked, to the verifier.
- The report `tie gpu` checks is asked for inside that session, and the chain
  that comes with it is the session's. So a chain up to NVIDIA's root and a
  good report say that the keys are shared with that GPU, not with a machine in
  between. This is read from the source, not tried with a false GPU. It holds only if
  the driver in the VM is the real one: see the next section.
- The binding stays as it is, but that the VM's TPM signs which report it was, since v0.9.4 (docs/ATTESTATION.md): the GPU signs
  SHA-256("TIE GPU nonce v1\0", SHA-256(nonce), the VM's measurements replayed),
  among them the TLS key, the receipt key and the model's hash. A receipt
  signed by that key then says: this server, in this VM, sent this model to a GPU of
  NVIDIA's in confidential mode.
- The server must refuse to load a model until the GPU's own report has passed, with
  confidential mode on, developer mode off and NVIDIA's reference values met. The
  last is not in `tie` yet.
- Not covered: the host can always stop the machine, and sees sizes and times.

## What the VM's evidence must add

The driver, not the server, checks the GPU's signature and holds the session's keys. A
changed driver could talk to a false GPU and hand over a true report. So the VM's
evidence has to show which kernel ran and which modules of NVIDIA's were in it.
**No platform of ours shows the modules today.**

These have to be measured before they run. In TPM terms (PCRs), and Intel's (RTMRs):

| | what | started by GRUB | one signed file (UKI) | Intel TDX |
|---|---|---|---|---|
| 1 | boot loader; Secure Boot on, its keys, the owner's added keys | PCR 4, 7, 14 | PCR 4, 7, 14 | RTMR0, RTMR1 |
| 2 | the kernel | PCR 9 | PCR 4 | RTMR2; UKI: RTMR1 |
| 3 | its command line | PCR 8 | in the file: PCR 4; added to it: PCR 12 | RTMR2; UKI: RTMR1 |
| 4 | the initrd | PCR 9 | PCR 4 | RTMR2; UKI: RTMR1 |
| 5 | `nvidia.ko`, `nvidia-uvm.ko`, and any other module loaded, such as the kernel's ECDH and ECDSA modules that the driver uses | see below | see below | see below |
| 6 | the files that set the driver's options (`/etc/modprobe.d`), NVIDIA's root programs (`nvidia-persistenced`, `nvidia-modprobe`), whatever starts the server | see below | see below | see below |

Rows 5 and 6 lie on the disk, which nothing measures by itself. Two ways:

- **A sealed disk (our choice).** The system disk is read-only under dm-verity, and its root
  hash stands on the command line. Row 3 then covers rows 5 and 6 with one value, and
  the build that makes the image can print it, as `BUILD.JSON` does for the bare-metal
  images today.
- **A log of each file (IMA).** With `ima_policy=tcb` on the command line, the kernel measures each
  module, program and file that root reads into PCR 10. Any Ubuntu image can do it.
  But the order changes from boot to boot, so the evidence has to carry the log, and
  the verifier needs a list of good hashes. The kernel puts it into a TPM only; we know
  of no way into an RTMR but to write one from user space (kernel 6.16 or later).

Either way, three more things:

- `module.sig_enforce=1` and `lockdown=integrity` on the command line, and
  `kernel.modules_disabled=1` once the driver is loaded: otherwise root can add a module
  after the evidence was made. A signature alone is not enough. It says that Canonical
  built the module, not which version, and an old one with a known hole is signed too.
- No root shell in the VM. Root can read the server's memory without touching the driver.
- The driver's version, from the evidence, held against NVIDIA's security bulletins.

The GPU's own firmware (`gsp_*.bin`) needs none of this: the GPU checks its signature, and its
report covers it.

What each platform shows today:

| platform | a GPU that can do it | its evidence now | kernel, command line, initrd | NVIDIA's modules | to add |
|---|---|---|---|---|---|
| `tdx` (Google) | H100, a3-highgpu-1g | MRTD, RTMR0-3 | **yes**, RTMR2 (`--rtmr 2=HEX`) for kernel and command line. The initrd too by GRUB's rules, still to be checked in the event log | no | the sealed disk. The evidence keeps its form |
| `azure-sev-snp` | H100, NCC40ads_H100_v5 | PCRs 0-7 and 15 | kernel and initrd only if the image starts them as one signed file, which [Canonical says](https://discourse.ubuntu.com/t/ubuntu-22-04-kernel-update-impact-on-azure-cvms/48245) of its images for these VMs and we have not checked; an added command line no | no | PCRs 8-14 in the quote (`QuotedPCRs`) and in the verifier, and the sealed disk |
| `azure-tdx` | none we know of | the same | the same | no | the same |
| `sev-snp` (AWS, Google) | none | the firmware's launch measurement | no | no | there is no register to put it in |
| `google-vtpm`: Google G4 (AMD SEV without SNP) | RTX PRO 6000, g4-standard-48 | PCRs 0-9 and 11-15, the boot log, the GPU's report | Google's virtual TPM has them (PCRs 4, 8, 9), signed by Google, not by AMD | no | the sealed disk |
| `nitrotpm` (AWS Graviton, a Linux image) | none | PCRs, 4, 7 and 12 to pin | only as one signed file | no | |
| our bare-metal image | RTX PRO 6000, g4-standard-48 ([not released](#without-nvidias-driver)) | the whole image in PCR 4, the GPU's session in PCR 15, the GPU's report | yes, there is no Linux | does not apply | |

**We build for the G4 first**, with the weaker claim, as for AWS Graviton: Google vouches for
the VM. The full chain, with Intel or AMD vouching, would need Google's
a3-highgpu-1g or Azure's NCC40ads_H100_v5. Both have an H100.  A test build has run on Google's, in no image of ours.
[What is missing](#hopper-h100-and-h200), and what such a VM costs.

The columns for PCRs and RTMRs follow [GRUB's manual](https://www.gnu.org/software/grub/manual/html_node/Measured-Boot.html),
the [Linux TPM registry](https://uapi-group.org/specifications/specs/uapi.7) and
[Google's list](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/measurement-register-contents),
and for `tdx` our own reading of an event log ([ATTESTATION.md](ATTESTATION.md)). That a UKI
lands in RTMR1 is UEFI's rule for PCR 4, not something we have seen.

## The platform for Google's G4

Built, and run on a G4 on December 23, 2026: the evidence and a signed receipt verified on another machine. The name says who vouches: `google-vtpm`. How to use it,
and what it gives away about you, is in [ATTESTATION.md](ATTESTATION.md#google-cloud-with-an-nvidia-gpu).

**The claim: Google says that this VM booted this, and NVIDIA says that this GPU is genuine.**
The VM's memory is encrypted with AMD SEV, but AMD signs nothing, so that too is Google's word.
It catches a wrong or changed model, engine, server or driver, and anything between client
and server. It does not protect against Google. Same rank as `nitrotpm`.

```
Google's EK/AK root ─► intermediate ─► certificate of the VM's attestation key
                                          │ signs (ECDSA P-256)
                                          ▼
TPM quote  (the nonce and the GPU's report; PCRs 0-9, 11-15)
   ├─ PCR 0: the firmware, and Google's word that memory encryption is on
   ├─ PCR 4, 7: our one signed file (kernel, command line with the disk's root hash, initrd), Secure Boot's keys
   └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                          │ replayed, hashed with the nonce
                                          ▼
GPU report  (signed by the GPU, certified by NVIDIA)
```

- **Server.** The quote and the events in PCR 15 are the Azure path's code. New is where the key
  comes from: Google keeps its certificate in the TPM at 0x01c10002 and the key's template at
  0x01c10003 ([Google's list](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/vtpm-nv-storage)).
  Both were there on our G4.
- **Verifier.** Google's root built in, the chain, the quote, the replay, the GPU's report over the
  same nonce. It refuses unless asked for by name (`--attest-platform google-vtpm`), and then
  opens with a warning that says whose word it is. A GPU report that is missing or bad fails.
- **Pins.** `--pcr` for 4 and 7 with [our image](#the-image-for-it); 8, 9 and 14 too on one that GRUB
  starts. Without them the driver is not covered, and the output has to say so.
- **Google's root.** `EK/AK CA Root`, valid to 2122, SHA-256
  `594759594b9b61524f6c8ef668f7177f7b9066bc0674f2f49fe9e052be78beb2`. Google's documentation names
  the places in the TPM but, as far as we found, no fingerprint. Google publishes the certificate itself in its
  open source [go-tpm-tools](https://github.com/google/go-tpm-tools/tree/main/server/ca-certs) and at
  the address its intermediates name. Both copies are the same (December 23, 2026).
  The intermediates change: the one that signed our VM's certificate is from May 2026 and not in that repository.
  So the server fetches it from the address in the certificate and sends it along.
- **SEV.** The certificate says nothing about it. By Google's source it names the zone, the project's
  number and name, the VM's number and name, a security version and whether it is production. Which
  technology is on stands in the boot log, in an event of PCR 0 (`GCE NonHostInfo`: 0 none, 1 SEV, 2
  SEV-ES, 3 TDX, 4 SEV-SNP). So the evidence carries the boot log, the verifier replays it to the
  quoted PCR 0, and fails if the log is missing or says "none".  Only an entry from before the firmware's
  separator counts, since root can extend PCR 0 after the start.
- **Privacy.** The certificate names the Google Cloud project and the VM in clear text. Google's
  signature covers it, so it cannot be cut out. Whoever gets the evidence can read it.

What our G4 showed, with Ubuntu's stock image and driver package:

| | on December 23, 2026 | must be |
|---|---|---|
| PCRs 4, 7, 8, 9, 10, 14 | filled | |
| PCRs 11, 12, 15 | zero | 15 is TIE's |
| Secure Boot | off: a Google VM has it only if asked for | on (`--shielded-secure-boot`) |
| lockdown | none | integrity |
| unsigned modules | allowed | refused |
| `nvidia.ko` | signed by Canonical | the same, and under the disk's root hash |
| initrd | the kernel is started without one first | a measured one, to open the sealed disk |

### The image for it

`scripts/gpu/cc-image.sh` builds it, on Linux or in a container (Docker), like our other images: a disk that
starts one signed file and nothing else, and on which only TIE runs. **Built, and started on two G4s with our GPU engine
on December 23, 2026. Not released.**

```
firmware, Secure Boot with our keys only
  └─ one signed file: Ubuntu's kernel, its command line, an initrd with one program (tie-boot) and dm-verity
       └─ the system partition, read-only, every block checked against the root hash in that command line
            └─ tie-boot, the only program with root's rights: network, settings, GPU, no more kernel modules
                 └─ the server and its engine, as user 65532, HTTPS on port 8443
```

There is no shell, no service manager, no login, no SSH, no Google agent and no account on the disk. Its programs are
`tie-boot` (Go, `server/cmd/tie-boot`), the server, the engine, and NVIDIA's `nvidia-persistenced` and
`nvidia-smi`. Any step that fails turns the machine off, with a line on the serial console that says why. So does the end of the
server.

| the image needs | how it has it |
|---|---|
| keys of our own | a platform key, a key exchange key and a signing key (`cc-image.sh keys`), given to Google with the image. The firmware then starts what we signed, not every system that Microsoft's key covers |
| the signing key away from the build machine | three steps, `build`, `sign`, `pack`. Only `sign` needs the key, and any machine with `sbsign` can do it. `pack` checks that what comes back is the file that was built |
| one signed file | made with `ukify`. No shim, no GRUB, so no keys that an owner could add |
| a fixed command line | the disk's root hash, `module.sig_enforce=1`, `lockdown=integrity`. A line from the boot entry is ignored. Words from the machine's SMBIOS are not: systemd's stub adds them, even under Secure Boot. So the line ends with `--`: the kernel hands what follows to the first program and takes no option from it, neither another first program nor another disk to start from. `tie-boot` then compares the line with the one that was built, looks that PCR 12 and 13 are zero, both before it reads the disk, and stops otherwise |
| a read-only system disk | squashfs under dm-verity. One wrong block stops the machine. What changes is in memory |
| NVIDIA's modules, signed | from Ubuntu's package, signed by Canonical, which Ubuntu's kernel trusts. `cc-image.lock` pins eleven packages by SHA-256, and the kernel and module versions belong together.  Since December 30, 2026 the driver is 595.112.13; the starts on a card below were with 595.112.07 |
| module loading closed | `kernel.modules_disabled=1` once the network, NVIDIA's two modules and the signature code that they need are in |
| settings as data | `TIE_API_KEY`, `TIE_MODEL_URL` with `_SHA256` and `_SIZE`, `TIE_MODEL_NAME`, `TIE_CTX_LEN` and `TIE_ATTEST_OPEN` from the instance's user data. Any other line is left alone. Without a token nothing starts |
| the driver's start | NVIDIA's daemon, then a report of the card for a fresh number, checked up to NVIDIA's root, and only then the ready state |
| a TLS key nobody else has | made in memory at every start. Its digest is in the evidence |
| the expected values | PCR 4, 7, 12 and 13, in SHA-256 and SHA-384, beside the image (`NAME.img.json`). Not in `BUILD.JSON`: that file is on the disk that they cover |

**For Google** (tried on December 23, 2026):

```bash
gcloud compute images create NAME --source-uri gs://BUCKET/tie-g4.tar.gz \
  --guest-os-features UEFI_COMPATIBLE,GVNIC,SEV_CAPABLE \
  --platform-key-file PK.der --key-exchange-key-file KEK.der \
  --signature-database-file db.der --forbidden-database-file PK.der
gcloud compute instances create ... --machine-type g4-standard-48 --confidential-compute-type SEV \
  --shielded-secure-boot --shielded-vtpm --metadata-from-file user-data=FILE
```

The keys go in as certificates. Google's page allows raw lists too, but every VM that got one of ours (`.bin`), in place of the
certificates or as the forbidden list alone, wrote nothing to the console, Ubuntu's own image included; Google ended two of them with a host error. The
forbidden list needs an entry: without one it is Google's list, which changes, and PCR 7 with it. Ours has the platform key's
certificate, which signs no boot file.
Pin 4 and 7: without them `tie verify` fails on this image. It also fails unless PCR 12 and 13 are zero, asked or not: nothing was added beside the file.

**Tested** with `make test-gpu-cc-image` (`scripts/gpu/test_cc_image.py`; also in the bare-metal workflow; the way through Docker has not been tried), under QEMU with
OVMF, Secure Boot, a software TPM, and a stand-in for Google's metadata service:

- The image starts, and an answer comes over HTTPS with the token; without it, or with another, 401.
- Not started by the firmware: the boot file without a signature, with another key's, and with one digit of the command line
  changed.
- Refused by the kernel: a module without a signature, signed by a stranger, or changed; NVIDIA's own module
  with its signature cut off. With it the kernel takes the module, which then finds no card. After the door is closed, a good
  module too.
- One changed byte on the system partition, in a file, in its first block and in the hash tree: the machine stops
  before a server starts.
- Nobody answers `root` or commands typed on the serial console. One port is open, and three programs run, of which
  only `tie-boot` is root's. No shell, login, SSH, agent, account or setuid file is on the disk.
- PCR 4, 7, 12 and 13 are what the build said, with the key lists as Google makes them. Two builds from the same files and keys give the same system partition and the same
  PCR 4; the disk files differ, by the time in the signature.
- The real image stops, says why and opens no port: without a card, without user data, without a token, with Secure Boot off, and
  with words added to the command line through SMBIOS. Words that name another disk with a system of its own start nothing from it.

**On Google without a card** (n2d-standard-2 Confidential VMs with AMD SEV, December 23, 2026): Google took the image and our keys. The test
image passed its 14 checks from inside, PCR 4, 7, 12 and 13 were what the build said, the network card (gVNIC) came up, and an answer
came over HTTPS through Google's IAP tunnel; without the token, 401. The real image stopped with "no NVIDIA card". With one digit of the
signed file changed Google's firmware refused it: "Security Violation".

**On a G4**, twice the same evening, built with `ENGINE=build/gpu/cc/tie-gpu-cc`: once as it is (fast mode), once with `SERVER_ENV="TIE_EXACT=1"`. The
card signed for a fresh number and was made ready, the image fetched Qwen3-4B, checked its SHA-256, and answered. From the VM's start until the server was ready it took
about 80 and 45 seconds, most of it the model's download. A Mac checked the evidence with everything pinned, and a signed receipt
([below](#checking-the-evidence-step-by-step)). Fast mode wrote 400 tokens in 1.9 s, exact mode in 2.5 s, both through Google's IAP tunnel.

**Not tested:** hours of work, another driver or kernel, the image's end when the card fails, a model of another family in it.

**Before it is published:** the notices of all it links and ships (`scripts/dist/licenses.sh` does not know this form;
the packages' own copyright files are on the disk), the offer of the kernel's source that the GPL asks for, NVIDIA's terms for its two
programs, two libraries and the firmware, a place for the signing key, and a decision on how fast a new Ubuntu kernel becomes a new image.

### Why this image has a Linux kernel, and our others do not

**Because NVIDIA's driver is the only thing that can open a card in confidential mode, and it runs on an operating
system.** Starting such a card is not only setting registers. The driver holds a key exchange with the
card's own processor: certificates, ECDH and ECDSA on P-384, then AES-GCM for every message between them, and from
that session the keys of every channel. Everything on this page begins after that, with keys that the driver hands us.

Our no-OS images carry their own GPU driver (`gpu/bm`). It has no such key exchange. The rest of
what Linux does here we have or nearly have: starting in an encrypted VM, a network card, a TPM.

What it would take to do without:

1. **The start of a Blackwell card.** Our driver starts two older generations (A10G; L4, L40S). Blackwell starts in another
   way. We need this for a no-OS image on that card in any case, confidential or not.
2. **The key exchange and the encrypted messages to the card's processor.** NVIDIA's source is open (MIT), so what
   has to be said is known.
3. **The cryptography under it**: P-384, SHA-384, HKDF, AES-GCM, X.509, without Go or an operating system. We
   write none ourselves. So this means linking a library that others have written and checked into an image that so far has only
   our code. That is the real decision; without it the first two do not help.
4. **NVIDIA's changes.** The exchange belongs to the driver and its firmware, and changes with them. NVIDIA keeps its
   Linux driver in step; ours we would have to.

What the kernel costs until then: a kernel of 17 MB (packed), seven modules (NVIDIA's two are 23 MB), 73 MB of
NVIDIA's firmware, two small NVIDIA programs with two libraries, and glibc for those. All of that is code that we did not write
and that is as trusted as TIE. The evidence covers it (PCR 4), and little of it can be reached from outside: one port, one
unprivileged server, no more modules. A hole in Ubuntu's kernel is still a hole in this image, and closing it means a
new image with new values.

**Recommendation:** keep Linux for the confidential GPU image, and look again when item 1 is done for its own
reasons. Then item 3 is the question.

## Checking the evidence, step by step

**Not released.** There is no image to download and no service that makes this claim. This is the check that a buyer's
security person would do, with what each step proves, what it does not, and how much of it has run.

**It has run as a whole**, on December 23, 2026: our image on two G4s, one after the other, checked from a Mac with every value below pinned, the second in exact mode
with a signed receipt. The keys that signed the image were made for tests, and nobody outside has done the check.

### What you need first

None of it may come from the server that you check:

- **`tie`**, built from source that you have read (`make tie`).
- **PCR 4 and 7** of the image, from the file beside it (`tie-g4.img.json`). You can build the image yourself instead. PCR 4 is the
  boot file's hash without its signature, so you need no key of ours; PCR 7 comes from our three certificates. Two builds of ours gave the
  same PCR 4. Nobody else has built it yet.
- **The digests of the engine and the server**, from the image's `BUILD.JSON`.
- **The model file's SHA-256**, from whoever published the model. The image has no model in it and its `BUILD.JSON` names none.
- **The names of the Google Cloud project and the VM** that you expect to talk to.

### The check

```bash
tie verify --attest https://HOST:8443 --insecure-tls --attest-platform google-vtpm \
  --pcr 4=HEX --pcr 7=HEX \
  --manifest BUILD.JSON --engine-sha256 HEX --server-sha256 HEX --model-sha256 HEX --fetch-certs --save DIR
```

The token comes from `TIE_API_KEY`. **This image gives no evidence without it, and `tie` doesn't send it to a server that hasn't been checked.** So give the server's key
as well, `--tls-key HEX` (it is on the serial console), or put `TIE_ATTEST_OPEN=1` into the user data and name the machine (`--machine-id`). The command ends with 0 only if no line says `FAIL`. Read the `warn` lines too: they are what the check leaves open.

| step | what it proves | what it does not |
|---|---|---|
| 1. The certificate leads to Google's root, and its key signed the quote | A virtual TPM of a Compute Engine VM answered. The line `VM:` names the project and the VM: **compare them with yours** | That nobody at Google made it up. No CPU vendor signs |
| 2. The quote covers our nonce | The answer was made now, for this request | |
| 3. The boot log replays to PCR 0 and names AMD SEV | Google's firmware says that the VM's memory is encrypted | That it is. AMD's SEV, without SNP, signs nothing |
| 4. PCR 4 and 7 are the pinned ones, 12 and 13 are zero | The VM started our one signed file and nothing beside it: that kernel, that command line, and by the root hash on it that disk, NVIDIA's modules and our programs included | That those programs have no holes. **Without these pins every later step is the VM's own word** |
| 5. Engine, server, manifest and model are the expected ones | The server measured those files at its start | It measured them itself, so this is as good as step 4. Settings are not measured: context length, the model's name. What the image fixes is on its disk, so step 4 covers it |
| 6. The TLS key is the one of this connection | The connection ends in that server, not in something between | Anything about a load balancer behind which other servers answer: check each |
| 7. NVIDIA certified the key of the GPU's report, and the report is for this nonce and these measurements | A genuine NVIDIA GPU signed it now, for a server with this TLS key, model and engine | See the next two sections |
| 8. The engine's digest is `tie-gpu-cc`'s | The engine cannot run the model on the CPU: without a card that works it gives an error | The GPU does not sign answers. This is what the program does, by its source and its tests |

**For one answer**, ask for a receipt (`"receipt": true`; the server has to run in exact mode) and check it against the saved evidence:

```bash
tie verify --receipt ANSWER.json --evidence DIR --request REQUEST.json   # and the platform and pins as above
```

It proves that this server signed this output for this request with this model. The GPU has no part in that signature. Two things to know:

- `REQUEST.json` has to be the bytes that were sent. `curl -d @FILE` leaves out the line end; `--data-binary @FILE` does not.
- **The receipt covers the answer's tokens, not its text.** Change a word in the saved answer and this check still passes.
  `tie replay` finds that: it computes the answer again, on any machine with the model, a CPU too, and compares the text.

On our G4 the receipt named the same output, by its SHA-256, as the CPU engine's 80 tokens for that prompt on another machine.
That is the strongest check here, as it needs nobody's word. It shows that the answer is right, not where it was computed.

### What the GPU's report leaves out

- **Whether its firmware is NVIDIA's, and whether a certificate was revoked.** Add `--fetch-certs`: `tie` then gets NVIDIA's
  signed reference values and its answers on revocation and holds the report against them
  ([how](ATTESTATION.md#nvidia-gpu-reports)). Without it two warnings say that old or changed firmware would pass. The evidence
  of our G4 passed with it.
- **Confidential mode is not in the report**, as far as we know. NVIDIA's driver says that it is on, for production, with developer
  mode off, and the server does not start otherwise. With step 4 that driver is the one in the image.

### The relay gap

**The GPU's report does not say which machine the GPU is in.** A VM without one could send the number to be signed to somebody who has a
genuine GPU, and put the signed report into its own evidence. `tie` cannot tell the difference: such a report passes step 7.

What closes the gap is step 4, not the GPU:

- The programs that the pins cover ask only the driver of their own machine. The image has no login and no shell to change them.
- The driver opens the card with a signed key exchange, and all that crosses is encrypted with keys from it. The report is
  asked for inside that session. The engine checks a report of its own, up to NVIDIA's root, before any of the model goes to the card.
- So something that only passes messages on between the VM and a genuine GPU elsewhere would hold neither the keys nor the text. It could stop them,
  and see sizes and times.

What stays open:

- **Without the pins the gap is wide open.** The report then says only that somebody has a genuine GPU.
- **Google** could give false PCR values, and with them any program.
- That the driver and the engine behave so is read from NVIDIA's source and ours. **We have not tried a false or a distant GPU against them.**
- We know of nothing in the report that names the VM, so no verifier can close the gap from the GPU's side.  From the VM's side it can be: [our no-OS image](#the-evidence-of-this-image)
  has the GPU's signature under the key exchange measured.  NVIDIA's driver, which makes the exchange under Linux, keeps it to itself.

### Try to break it

A check that never fails proves little. Each of these failed on evidence from a G4, on a line of its own:

- with our image and GPU engine: another digest for the engine, the server and the model; no model named; another PCR 4; another nonce;
  the TLS key of another connection; one digit changed in the receipt; another request with it
- with Ubuntu's image: the platform not named, no boot log, no GPU report, and one byte changed in the quote, its signature, the GPU's report,
  its certificates or Google's

In our tests only: a VM that is not in production, a report of a GPU for another server.

### Before you give anybody the evidence

Google's certificate in it names your project and VM in clear text, and cannot be cut out
([ATTESTATION.md](ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).

## What a session costs

| when | what | time |
|---|---|---|
| start | opening the driver, memory, three channels and their keys | 1.9 s, most of it the driver's |
| start | the model: encrypted by the CPU, 3.4 GB/s on one core; decrypted by one copy engine, 3.2 to 3.7 GB/s in pieces of 4 MiB, each piece's launch not counted | about 2 s for a 5 GB file if both run at once (an estimate) |
| now and then | new keys for both copy channels | 5 to 14 ms, once in 389 GB |
| now and then | a new IV | 2 to 3 ms, once in 2^31 messages |

One token: 32 bytes in, a kernel of 256 threads, 32 bytes out, every answer checked.

| way | tokens | median | 99% within | worst |
|---|---|---|---|---|
| fixed schedule, the GPU rings | 3 x 20,000 | 18.3, 18.5, 20.3 us | 24.5 to 26.6 us | 2.14 ms |
| the same after new keys | 3 x 20,000 | 18.3, 18.7, 19.2 us | 22.0 to 24.3 us | 0.10 ms |
| the same, longer | 200,000 and 200,000 | 19.3 and 18.9 us | 25.8 and 23.5 us | 2.13 and 0.11 ms |
| fixed schedule, the CPU rings | 16 x 20,000 | 25.1 to 29.4 us | 32 to 47 us | 2.21 ms |
| simple way, one push | 3 x 2,000 | 0.98 ms | 0.99 to 1.03 ms | 1.59 ms |
| simple way, two pushes | 3 x 2,000 | 1.23 ms | 1.32 to 2.09 ms | 3.96 ms |

The worst case of the fixed schedule is near 2.14 ms in every run before the first key change and gone after it;
we have not looked for the reason.

The security engine is only for small things: 0.17 GB/s, and 0.58 ms for one
decryption of 64 bytes.

## The proof

`server/cmd/gpucc-probe` (its code is in `server/internal/gpucc/card`) is a static Go program: no NVIDIA library, no C. For the
test it makes the ioctls itself. It launches one kernel whose answer is known
(`gpu/cc/page.asm`: 256 threads, thread t writes 3t + 4096), after filling the
answer's place with other bytes. `server/internal/gpucc` is the part to keep; its
tests run it against a model of the card written from this page
(`gpucctest`), which refuses a wrong tag, IV, signature, alignment or kind of memory as
the card does.

Run on an RTX PRO 6000 Blackwell in a Google Cloud g4-standard-48 Confidential VM
(AMD SEV), us-central1-f, driver 595.112.07, firmware 98.02.C4.00.02,
confidential mode on, environment production, developer mode off, as an ordinary
user:

| step | result |
|---|---|
| a security-engine channel and its keys, without root | given |
| 64 bytes into protected memory by the security engine, back by the copy engine | the same |
| 4 KiB in and out by the copy engine | the same |
| the kernel | 256 of 256 right, 1.18 ms from the first byte sent to the last read |
| the secret, the code and the result searched for in shared memory | not there |
| the whole run again | right in all 10 runs whose output was kept, over 4 boots (two more were cut off by the tests of refused messages) |
| one bit of a tag changed, to the security engine | refused (Xid 60) |
| the same, to the copy engine | refused (Xid 71) |

The second run, the same day in us-central1-b, 8:21 to 8:54 am Pacific, had the count buffer, the
rotations and the fixed schedule: about 1.4 million tokens, all right.

**A refused message ends the card's session, and nothing we tried saves it.** The driver
stays in its error handling, whether the program first resets the channel or only stops it. A
normal run after it does not start. The VM needs a reset, about 50 seconds until the card is ready
again. A host that changes bytes can so stop the service, which it can do anyway.

The program itself always ends. It works in a child process, with a parent that only watches,
says which channel ended and what the driver's notifier holds, and stops waiting for the
driver after 20 seconds: 27 to 31 seconds in all. Exit codes: 0 all right, 1 a failure, 3 the
card's session is lost. The child stays in the driver, using a CPU, until the reset. It holds
nothing of the caller's open; the first version did, and a caller that read its output waited.

**A hang, and what makes it go away.** With the count buffers for the copy channels (above), the card
sometimes hung at the start of a session: the security engine stopped answering within the first few
messages, once inside NVIDIA's own setup, before we had sent any. It happened only after a long run
(20,000 tokens or more, with key changes): 7 of 30 such starts, and none of the 41 after a short run or
the first after a boot. The driver logs no error of its own before it.

| December 23, 2026 | starts after a long run | hung |
|---|---|---|
| with count buffers for the copy channels (8:22 to 8:52 am) | 26 | 6 |
| without them (9:10 to 9:12 am) | 20 | 0 |
| with them again, the same boot (9:15 am) | 4 | 1 |
| without them, another machine and zone, back to back (10:21 to 10:29 am) | 92, and the first after the boot | 0 |

Together 7 of 30 with them and 0 of 113 without. By chance alone that comes about once in 100,000 times, so we
take it as settled. We leave the buffers out; on Blackwell the driver has no use for them. **Why** a buffer that stays
mapped stops the security engine, and why only after long runs, we do not know. The first suspect, the
card dropping its clocks, looks innocent: one session rested eight times for 20 seconds, the stall of 2.1 ms
that we take for the clocks going up came back after each rest, and every answer was right, the security
engine's in 0.55 ms. We did not read the clocks, and the test with locked clocks was not run, as there was no
hang left to explain. A week later there was one ([below](#a-hang-at-the-first-load)).

### A hang at the first load

**While the card's clocks went up by themselves, its security engine could stop for good.**  On December 30 and 31, 2026, on RTX PRO 6000s at
Google (driver 595.112.13, exact mode, four requests at a time), it did so at the first load after a start, 0.16 to 0.32 s after the
card got work.  About 30 seconds later the driver said Xid 109, and the server ended.  Later loads in the same session never hung, in about 80.

| first load after a start, or after a reset of the card | loads | hung |
|---|---|---|
| the clocks as the card moves them | 14 | 8 |
| fixed at the maximum beforehand (`nvidia-smi -lmc`, `-lgc`) | 8 | 0 |
| raised by the engine itself beforehand | 12 | 0 |

These are from one build, and each of the two good series followed a hang on the same machine.  Only its first load followed a start; the others followed a reset of the
card, and we haven't shown that the card hangs after a reset too when its clocks are free.  Newer code without the repair loaded in three starts
of three, which is too few to say that it couldn't hang.

So the engine asks the driver for full clocks before the card's first work, and has them until it ends (`fullClocks` in
[`rm.go`](../server/internal/gpucc/card/rm.go); any user may ask).  If the driver refuses, the log says so and the engine goes on.  With that our Linux image loaded a model at 10
starts out of 10, the machine stopped and started again in between.  A load is faster by it too: the server had its engine
after 3.0 s in seven of the ten starts and 3.9 s in three, where it took 4.3 to 4.9 before.  Our [no-OS driver](#without-nvidias-driver) asks for the same at every start.

**What we don't know:** why the engine stops, whether an H100 does the same, and how much power a card takes that never lowers its clocks.

## Without NVIDIA's driver

**It works on a card, and nothing of it is released.**  Our no-OS image ran on a GPU in confidential mode (RTX PRO 6000 Blackwell, Google's g4-standard-48) on December 25, 2026:
no Linux, and none of NVIDIA's code on the CPU.  The GPU's own firmware stays NVIDIA's.

### What was shown, and where

| | on the card | on the simulated card only |
|---|---|---|
| the start, the session, its keys, encrypted messages to the firmware | yes, at every start | each message changed, cut, repeated or left out: the session ends |
| page tables, the security engine, the copy engine, compute | yes: a page in and out again, the same bytes; a small kernel with 256 of 256 right | bytes changed on the way, in both directions: the driver stops |
| answers | exact mode's, the same as the CPU engine's: Qwen3-4B's five [recorded answers](EXACT.md#reference-answers), which ARM and x86-64 CPUs, NVIDIA GPUs and an AMD one gave too, token for token, before and after a second start, with 595.112.07 and with 610.57.04; and three of Qwen3-0.6B, in two starts with 610.57.04 | |
| fast mode | no | the start and a request; nothing is computed there |
| the short way for a token | it's in the code that gave those answers, which takes it by itself; nothing on the card counted it | 58 of 60 tokens |
| new keys for the copy channel | **no**: they come after 370 GB, and no run was that long | yes, after every 8 MB |
| the evidence, for a nonce and for a receipt | with 595.112.07 yes, every check, in both starts: Google's word on the start and the encrypted memory, the VM's name, our files, the GPU's certificates and signature, the session, the version of its boot code, and all 41 measurements for which NVIDIA publishes a value.  With 610.57.04 all but [one that this firmware can't pass](#the-one-check-that-fails) | a TPM that gives wrong lengths, a card that doesn't answer |
| one bit of that evidence changed | refused, with either firmware, in each of ten places: the quote, its signature, PCR 15, two entries of the boot log, the model's entry, the report, its nonce, its signature, the key exchange.  A letter of the answer changed: refused | |
| a stop and a second start | stopped from the cloud's side, off after 34 s (610.57.04: 40 s), started again, the same answers and new evidence.  The GPU's report or session of the one start in the evidence of the other is refused.  Whether our driver shut the GPU down in that stop we don't know: Google drops the console when the machine goes off | |
| runs of hours, many clients, a model larger than Qwen3-4B | no | no |

How the first starts on a card went, and what each one taught, is [below](#what-the-first-starts-on-a-card-taught).

### Which code does the cryptography

| what | whose code | checked by |
|---|---|---|
| the session with the GPU: ECDHE and ECDSA on P-384, SHA-384, HKDF, HMAC, AES-256-GCM | [ring](https://github.com/briansmith/ring) 0.17.14 | Cure53, in 2020, with rustls.  Not formally proven |
| everything that crosses to the GPU: weights, tokens, results (AES-256-GCM), and the signatures for the security engine (HMAC) | ring | the same |
| the GPU's certificates, up to NVIDIA's root | [webpki](https://github.com/rustls/webpki) 0.103.17 | the same |
| random numbers | the CPU's RDRAND | |
| the connection to the client: HTTPS | [rustls and HACL\*](../shared/tls/README.md), as in our other images | an audit of rustls in 2020; HACL\* is formally proven |
| SHA-256 of what the image measures: settings, manifest, model, firmware, session, and the nonces | **ours**, `x86/baremetal/platform/sha256.asm`, as in our other images that attest | the verifier computes the same values with Go's library: one wrong bit and no evidence passes |
| the TPM's quote | Google's virtual TPM | |
| the GPU's report | the GPU | |
| the check, `tie verify` | Go's standard library | |

So no cipher, signature or key exchange is ours.  ring makes and compares every tag.  Laying out the messages, counting, and choosing which key goes where are ours, in `gpu/cc/session/src`.
Tests hold that against a second version in Go, against DMTF's libspdm and against the recording of NVIDIA's driver.

### How it's built

The session, the keys and the encrypted messages are here twice, in Go and as one object file for the image, each a check of the other.

| part | where | held against |
|---|---|---|
| the session: SPDM 1.1 with secured messages | `server/internal/gpucc/spdm` | DMTF's libspdm 3.5.0 in the GPU's place, and in the driver's place against our model of the GPU |
| the certificates, up to NVIDIA's root, before anything else is sent | `verify.SessionKey` | the chain and the report of a real RTX PRO 6000 |
| the keys of all channels, and the firmware's message queue | `server/internal/gpucc/keys.go` | our model of the GPU, whose code for this is its own, and Python's HMAC for the names |
| writing the GPU's memory through its firmware | `server/internal/gpucc/memory.go` | our model of the GPU |
| all of that for the no-OS image | [`gpu/cc/session`](../gpu/cc/session/README.md) | our model of the GPU, and libspdm in the GPU's place |
| the no-OS driver's start with all of that, through the page tables and the three channels to a first launch | [`gpu/bm/gb20x/cc`](../gpu/bm/gb20x/cc) | a card, and a simulated GPU under QEMU, on a machine like Google's and with simulated encrypted memory: `make test-gpu-gb20x-cc` |
| the model of the GPU: refuses all but the driver's bytes | `server/internal/gpucc/gpucctest` | libspdm's host side, set up as NVIDIA's driver sets it up |

`make test-gpu-cc` runs them.  Every message of a session is also changed, cut, repeated and left out, in both directions, and each time the
session ends.

**The steps**, as NVIDIA's open driver does them for this chip:

1. The driver starts the GPU's firmware and gives it the address of one shared buffer, 4,608 bytes.  Two mailbox registers say whose turn it is.
2. Version, capabilities, algorithms: one set of each (ECDHE and ECDSA on P-384, SHA-384, AES-256-GCM).  Anything else ends it.
3. The GPU gives its two certificates.  We check them here.  NVIDIA's driver leaves NVIDIA's root to the verifier.
4. A signed key exchange, then a proof from each side that it saw the same messages.
5. The session exports a secret.  From its first 32 bytes both sides make every other key, each by a name.  A copy channel's keys come from
   a seed that moves on with each such channel, so both sides have to open channels in the same order.
6. The driver says that it has its keys, and the firmware goes on.  From here on each message to it is encrypted, in whole pages, and numbered.
7. The driver asks the firmware for the security engine's three IV masks, then tells it to take clients' work, and opens channels.  The first count and nonce of a channel with keys go to the firmware in the request for it.

At the end the driver sends the unload message.  When the firmware has wiped its keys, it says so in the second mailbox and waits for the driver's word there.

There is a heartbeat too, for a driver that has told the firmware to expect one.  In NVIDIA's open driver 610.43.02 nothing does that, so our start goes without.

**Does the GPU ask who is there?**  Not on Blackwell, by the source.  On Hopper (H100) it does: the driver answers with a certificate and a
private key of NVIDIA's that stand in its source.  We don't use that key, so an H100 is out by this way.  What switches the question off is one line
of generated code, `spdmMutualAuthSupported` in `src/nvidia/generated/g_spdm_nvoc.c`: `GH100` gets the function that returns true, every other chip the
one that returns false.

| driver | lines |
|---|---|
| 595.112.07 | 361 to 370 |
| 610.43.02 and 610.57.04 | 363 to 372 |
| 620.85.02 | 308 to 317 |

A later firmware could ask all the same.  The GPU's capabilities say today that it could, and we only take the ones it has today.  If its
answer to the key exchange asks for a certificate, our side stops and says so.

**Recording NVIDIA's driver.**  All of this came from reading, so the first thing on a card was to listen.  [`gpu/cc/record/record.py`](../gpu/cc/record/record.py) puts a recorder into
a copy of NVIDIA's open modules: every message of the session, everything that is encrypted, with its keys, the signatures, and every register.  `go test -v ./internal/gpucc/recording` with
`TIE_CC_RECORDING=FILE` (in `server`) holds a recording against our side.  A recording has the session's keys in it: only on a machine that is thrown away, with nothing secret on it, and delete it afterwards.  We did, and there is none here.

#### What the recording showed

One card, driver 595.112.07 once and 610.43.02 twice, each with a small program that opens the three kinds of channel.

- **The session:** our four requests before the key exchange are the driver's, byte for byte, and so is the key exchange but for its random numbers.  The card's certificates lead to NVIDIA's root.
- **The keys:** every encrypted message, about 1,400 to the firmware in each run and some hundred through the channels, has a key that we make too, the count that we expect, and our tag.
- **The message queue:** the heads of all messages to the firmware are ours, in both forms (48 bytes for 595, 56 for 610).
- **The security engine:** all signatures and nonces are ours, and the operations have the methods that ours have.
- **The channels:** which of them have keys, where their queues and end pointers lie, the first counts and nonces: as here.

Not compared: what goes into the queues of the copy channels, which the recorder doesn't see, and the proof that ends the session, which nobody can open afterwards.

What was wrong on our side, by the recording or by the first starts on a card:

| | we had | right in this mode |
|---|---|---|
| the firmware's second stage | the ordinary one | one of its own, 503,808 bytes, from the same source release |
| a request for the certificates | 1,024 bytes | 4,096; the card has 1,598 and gives them at once |
| settings in the start parameters | none | 0x40, encryption on NVLink, which NVIDIA's driver sets on this chip even for one card |
| memory for the firmware's heap | 135 MiB, for a card of 32 GB | 132 MiB; the driver can't read the card's size before the start |
| order | "ready", then the masks | the masks first |
| the length of a page's head, in the firmware's arguments | 16 bytes | 56.  With 16 the firmware stops before it reads a message |
| the falcon's state register before the start | a pattern that says "locked" | 0 |
| where our memory may lie | the unprotected part | the protected part, which is all of it |
| the PCI bus | bus 0, on a machine without a table of its buses | all of them: the card is on bus 5, behind a second root bridge |

After NVIDIA's driver was unloaded, the next one didn't take the card until it had a function reset (PCIe FLR), which a program in the VM can ask for.  The VM needn't be started again.

#### Two releases of the firmware

**What changes with the driver's version.**  Between 595.112.07 and 610 the session and the keys are the same line for line.  620.85.02 changes the heartbeat, which we haven't followed.
The image is built for one of two releases of NVIDIA's firmware, `GB20X_CC=595` or `GB20X_CC=610`.  This is all that differs for our driver, by the sizes and offsets that a compiler gives for the structures of both
source releases, and by reading the code that fills them:

| | 610.57.04 | 595.112.07 |
|---|---|---|
| the head of a page in the message queue | 56 bytes: two headers, check sum, number, length, tag, extra data | 48 bytes: tag, extra data, check sum, number, how many pages |
| the firmware's arguments | 152 bytes | 136: none for a file of tables at the end, which we leave 0 |
| system information, the second message | 952 bytes | 944: without the last field |
| the firmware's answer about the card | 1,600 bytes | 1,592: the handles from 1,536 on, not 1,544 |
| the request for a channel | 376 bytes | 368: one handle fewer, so all behind it is 8 lower |
| which copy engines there are | places for 64 units | for 32 |
| the version of the messages, in the first call | 0x2e, 0x0d | 0x2d, 0x03 |
| memory that the GPU's power controller keeps, at the end | 0x19A0000 bytes | 0x1920000 |
| the firmware and its two stages for this mode | NVIDIA's of that release | NVIDIA's of that release; the same sizes for the stages |

The same in both: the start parameters with the shared buffer, the numbers of the messages and commands, the registers, the classes, the page tables, the heap's size.

**Where it comes from.**  Read, not copied: NVIDIA's open kernel modules (MIT), `src/nvidia/src/kernel/gpu/spdm/spdm.c` and `arch/hopper/spdm_gh100.c`,
`conf_compute/conf_compute.c`, `ccsl.c`, `arch/hopper/conf_compute_keystore_gh100.c` and `arch/blackwell/conf_compute_keystore_gb100.c`,
`gsp/message_queue_cpu.c` and `gsp/arch/hopper/kernel_gsp_gh100.c`, `mem_mgr/mem_utils.c`, `bus/arch/maxwell/kern_bus_gm107.c`, and for the parameters `gspifpub.h`; DMTF's libspdm (BSD, 3 clauses), whose copy in NVIDIA's tree the driver runs.
The formats are DMTF's standards DSP0274 and DSP0277.  The two certificates between NVIDIA's root and this chip are from a real card's report.
Tests fetch libspdm by its sha256; nothing of it is here or in what we ship.

#### What the first starts on a card taught

Each of these stopped a start, or a check, on December 25, 2026, and none of them showed on the simulated GPU, which now refuses them all.

| | we had | what a card needs |
|---|---|---|
| the security engine took its channel and did nothing | no context for it | 64 KB of the GPU's memory, zeroed, mapped in the channel's address space, and the firmware told (0x2080012b) before the first work |
| no copy engine said that it encrypts | the question that NVIDIA's CPU driver answers itself (0x20802a03) | the firmware's own (0x20802a07), after telling it which engines there are (0x20802a0d).  None may be shared with the graphics engine: a shared one doesn't encrypt |
| the GPU's report was good, but named no driver, VBIOS and board, so NVIDIA's reference values for it couldn't be found | nothing | one more command (0x20800ad9, type 4), with which the firmware gives those names to the part that signs |

When a channel's work doesn't end, the console now has the channel's state and the registers of its runlist.

### What this mode closes for our no-OS driver

Our no-OS image can start a Blackwell GPU without this mode ([gpu/README.md](../gpu/README.md)), with a driver that writes only the registers on one list.  This is what has to
change there, by NVIDIA's source.  All of it is built (`gpu/bm/gb20x/cc`).  It runs on a card.  Whether a GPU is in confidential mode, it says in bit 0 of its register 0x590.

| what it does today | in confidential mode | instead |
|---|---|---|
| starts the firmware's ordinary first and second stage, with the ordinary signature | NVIDIA's driver takes others | the two stages for this mode, out of the same source release, and the signature for it, which is in the firmware file that we have (`.fwsignature_cc_gb20x`) |
| start parameters without a session | the first stage waits for one | the address and size of the shared buffer, at 56, 64 and 72 of the parameters |
| puts the first two messages (system information, settings) in the queue before the start | the firmware takes only encrypted ones | the session first, then the two messages, encrypted.  The firmware waits for them |
| writes its page tables into the GPU's memory through the PCI window (BAR 1), and switches that window to plain addresses | the window is closed | asks the firmware to write them: the bytes encrypted in shared memory, the request in the encrypted queue |
| reads the page tables back the same way | closed | the same request, the other way round |
| reads where the firmware's protected memory lies (two registers) | may not be readable | NVIDIA's driver takes it as not there, before the start.  We do the same |
| queues, launch descriptors, code and semaphores in system memory | the GPU takes them only from its own | the security engine's channel brings them in, as [above](#starting-work).  The queues lie in the GPU's memory |
| makes the page tables in memory that the GPU can read | the host can write there too, and could turn a page of the GPU's memory into one of its own before the table is encrypted | makes them in the VM's encrypted memory, and compares what comes back with that |
| the engine writes and reads the GPU's memory itself | closed | [the calls of the worker](#go-and-the-assembly-worker), answered in the image itself: `gpu/bm/gb20x/cc/gb20x_cc_work.inc` |
| registers a buffer for memory faults | the firmware keeps its own | leave it out |
| the start through the GPU's security processor, the mailboxes, the doorbells, the page for flushes | NVIDIA's driver does the same in this mode | nothing |

The fourth row was the open question: how page tables get into closed memory before there is a channel to write them with.  The firmware has a command for it (0x20800afa),
with a pair of keys of its own, and NVIDIA's driver tests it at every start before it relies on it.  It copies, both ways, and fills.

**One library for the GPU and another for HTTPS.**  The image has both: ring for the session with the GPU, and HACL\* under rustls for its [HTTPS](../shared/tls/README.md).  Neither can do the other's work as it is.
This chip asks for P-384, SHA-384 and AES-256-GCM.  HACL\* has no P-384, and its AES-GCM isn't in the C version that the images use.  rustls could run on ring, so ring alone would be enough and the smaller choice:
HACL\*'s part, and our glue for it, would go.  We keep both all the same:

- The HTTPS is one object file, byte for byte the same in every image that has it.  What is found, tested or fixed in one holds for all.  On ring this image would have an HTTPS of its own, which nobody else runs.
- HACL\* is formally proven, and ring is not.  The HTTPS is what strangers can reach.
- They don't meet.  Each object shows only its own entry points and brings all it needs but memory functions, so no name of one can stand in for the other's.  Neither sees the other's keys.

**Why ring.**  The [cryptography](#which-code-does-the-cryptography) is audited, not formally proven.  The proven libraries don't have all that this chip asks for: HACL* has no P-384, and s2n-bignum has
its arithmetic, but not the signature or the key exchange on top, which we would have to write.

**The engine in the image.**  It makes the same calls as the worker under Linux, and the driver answers them, with one copy channel in place of two.  What the engine
writes itself lies in the VM's encrypted memory, and the GPU has memory of its own mapped at the same addresses; the engine says what has to go over.  All of the GPU's
free memory is mapped once, before the GPU sees the tables, so nothing has to be flushed later.  Bytes on their way are encrypted and checked in memory that the host doesn't see, and copied from there.
After the first error nothing more is sent.

On the simulated GPU, `make test-gpu-gb20x-cc`, the image loads a small model and answers a request.  The simulated GPU reads the page tables that the driver wrote and translates every
address by them, checks every signature and every tag, and stops at what a real one wouldn't allow.  It doesn't compute: whether an answer is right, only a card can show, and [one did](#what-was-shown-and-where).

**New keys.**  After 23.3 billion blocks and messages, about 370 GB, or half of the messages that a count has room for, the driver asks the firmware for the
copy channel's next keys (0x20800b07) and makes the same ones itself.  It does so when nothing is under way: before a call of the engine's, and after each GB of a long one.  If the firmware refuses, nothing more goes to the card.  In the test
new keys come after every 8 MB.  A card hasn't been asked for them yet.

**The short way for a token**, as [above](#what-crosses-for-one-token), but with one copy channel instead of two and without a doorbell for the GPU: the CPU rings twice, first for the state block
and then, when the GPU says that the block is in, for the launch.  The security engine has no part in it.  Any other call of the engine's goes back to the long way, and so does the token at which new keys are due.

### The evidence of this image

The image answers `GET /v1/attestation` ([how to check it](ATTESTATION.md#the-no-os-image-with-a-gpu-in-confidential-mode)).  Two sign: Google's virtual TPM for what the VM started, and the GPU for its own
firmware.  Neither says anything about the other, so the image ties them together:

```
the firmware measures  the image                                        -> PCR 4 -+
the image measures     LLM.CFG, manifest, model, GPU firmware  -+                 |
the image makes        the key of its HTTPS                    -+                 |
the GPU signs          this start's key exchange (its session) -+-> PCR 15 -------+-> Google's TPM signs PCRs and nonce
                              ^                                       |
                       the same key signs the GPU's report over the nonce and PCR 15
```

- The key exchange holds random numbers and one-time keys of both sides, so no two starts have the same.  The image checks NVIDIA's signature chain and this signature
  before anything else goes to the GPU, and puts the SHA-256 of all that was signed into PCR 15.  The evidence has the bytes.
- The GPU makes the key that signs at each of its own starts.  The same key has to be under the key exchange and under the report.
- The report's nonce is a hash of the client's nonce and PCR 15, so it is for this session and this HTTPS key too.
- The key of the HTTPS is made in the VM's memory at each start.  It is measured before the GPU's session, right after the files ([the order](ATTESTATION.md#the-no-os-image-with-a-gpu-in-confidential-mode)).

What somebody who runs or reaches the machine could swap, and whether `tie verify` notices:

| swapped | noticed |
|---|---|
| the boot file, `LLM.CFG`, the model, the GPU's firmware file | **yes**: PCR 4 and 15, against the files you give |
| the report of another genuine GPU, made for the same nonce | **yes**: another key than the one under the key exchange |
| the report or the session of another start, or of another VM with the same image and model | **yes**: PCR 15 is another |
| all of the evidence, by that of another VM with the same image | only with `--machine-id`: Google's certificate names the project, the zone and the VM.  Without it a warning says so |
| the GPU, by another genuine one, before the start | no.  The evidence shows which GPU it is: its certificate has a digest that stays the same |
| the wire: the GPU is somewhere else, and somebody passes the messages on | no.  Whoever passes them on has neither the keys nor the text; that person can stop them, and sees sizes and times |
| old contents of the VM's memory, put back | no.  AMD SEV as the G4 has it encrypts memory but doesn't check it |
| **the session's keys, read out of the VM** | **no.**  SEV without SEV-ES leaves the CPU's registers open to the host at every exit, and the keys are in registers while the image encrypts.  A host that wants to can take them.  This is the weakest place, and it belongs to the machine: SEV-SNP or Intel TDX with such a GPU would close it |
| Google's word | no.  Google makes the TPM's signature and could write any PCR |

So the evidence is good against everybody but the host itself, which on a G4 is Google.  The claim stays the one of [`google-vtpm`](ATTESTATION.md#google-cloud-with-an-nvidia-gpu), but one gap is
closed: under Linux [the relay gap](#the-relay-gap) rests on the pinned image alone, and here the verifier sees for itself that the GPU in the report has the other end of the session.

**The firmware for it.**  NVIDIA publishes reference values for 25 releases of its driver for this chip (as of December 25, 2026), 595.112.07 and 610.57.04 among them, and none for 610.43.02, which our other images had until v0.9.4; they have 610.57.04 now.  So the image for confidential mode
has one of these two (`gpu/firmware-cc-595.pins`, `gpu/firmware-cc-610.pins`).  Between 610.43.02 and 610.57.04, by NVIDIA's source, nothing that our driver uses is different: the messages, the commands and their layouts, the registers, the heap's size and the checks
are the same.  What changed for us is the firmware file and its length, the two stages of this mode, and the version's name.  [595.112.07 differs more](#two-releases-of-the-firmware).  The new release also sets a longer time limit for answers on the PCI bus on
cards for servers; we don't.  The recording on a card was of 610.43.02.  Our driver started a card with these two, and with 595.112.07.

#### The one check that fails

With the firmware 610.57.04, `tie verify --fetch-certs` ends with a failure on this evidence, and it should.  NVIDIA's file for this card's VBIOS asks that the report give the security version of the code in the GPU's boot processor, 3 at least.
The firmware 610.57.04 writes its reports in the older form, which has no place for it.  So nothing shows whether that code is one with known holes.  NVIDIA's own verifier counts a missing version as a failure too.
The report of driver 595.112.07 from the same kind of card has it, and says 3.  Held against NVIDIA's values of today, that report passes every check of `tie gpu --fetch-certs`.  So we take 595.112.07.  Our driver has its
messages and start parameters now, and with it the evidence of our image passes this check and all others, on the same kind of card.  We haven't loosened the check.

**What the check doesn't use.**  The boot log's entries carry text beside their digests.  `tie verify` replays the digests and believes a text only where it draws something from it, the memory's encryption, and there it
checks the text against its digest.  A changed letter in another entry's text goes unnoticed, and nothing follows from it.

**What is still missing**

- On a card: HTTPS, more than one client at a time, new keys, runs of hours, larger models.  On the simulated card the first three work: 24 clients at once over HTTPS, one answered, 16 waiting and the rest told to come back, with new keys in between.
- Fast mode, and sampling at length.
- The image as something to download.  The release workflow can make it, and doesn't yet (`DIST_GPU_CC_ROWS`, [DISTRIBUTION.md](DISTRIBUTION.md#the-image-for-a-gpu-in-confidential-mode)).  `tie build --row qwen3-4b-q4_k_m --form gpu --gpu nvidia-gb20x-cc` builds it, and
  `tie start google --gpu g4-standard-48` starts it: [step by step](CONFIDENTIAL-GPU.md).
- A machine that hides the CPU's registers from its host: SEV-SNP or Intel TDX with such a GPU.

## Hopper: H100 and H200

With Hopper the CPU maker can vouch for the VM, Intel (TDX) or AMD (SEV-SNP), and NVIDIA for the GPU.  That is more than the
G4 has, where Google vouches for the VM.

**Run twice, with test builds, on December 29 and 30, 2026.**  Google's a3-highgpu-1g with Intel TDX, NVIDIA's driver 595.112.13, exact mode, as an ordinary user, each answer against v0.9.3's CPU server:

| model | what was asked | against the CPU |
|---|---|---|
| Qwen3-4B Q4_K_M (Unsloth) | December 29: eight prompts of 15 to 1,220 tokens, 1,506 tokens written | the same tokens (`tie replay`) |
| the same | December 30: five answers, 1,193 tokens with their log-probabilities, and two `/v1/decide` | the same |
| Qwen3.5-4B Q4_K_M (Unsloth) | five answers, 1,341 tokens with their log-probabilities, and two `/v1/decide` | the same |
| Qwen3-Embedding-0.6B Q8_0 | four vectors | the same numbers; all zeros before the vector was copied out of the card's memory |

`HOPPER=1 sh scripts/gpu/cc.sh` builds it.  It isn't in any release, and it isn't finished: its key changes haven't run on a card ([below](#new-keys-on-hopper)).  Two things differ from the G4:

- **The CPU rings through BAR1** (class C661), as NVIDIA's memory driver does there.
- **A doorbell is an ordinary store.**  Go's atomic one is a locked exchange, and behind the Intel CPU the card didn't answer to it.

What follows is read in
NVIDIA's open driver 620.85.02, commit f6913565.

**With NVIDIA's driver in the VM**, as in [our image for the G4](#the-image-for-it), four things are missing:

- **Hopper's classes** in our Go side: only a build with `HOPPER=1` has them.
- **New keys** on a card: [built](#new-keys-on-hopper), and tried against a model of the driver alone.
- **The VM's evidence.**  RTMR2 (TDX) or the vTPM (Azure) has to show our kernel, command line and NVIDIA's modules
  ([what each platform shows](#what-the-vms-evidence-must-add)).
- **More runs on a card:** the other families, fast mode, hours.

<a id="new-keys-on-hopper"></a>**New keys on Hopper**, read in the drivers 580.196.07 and 610.43.02.  On Blackwell the client counts what a key has done.  On Hopper the driver counts, from a buffer that each channel with
keys hands over with GET_KMB.  It looks once a second, and adds what processes that have ended did with the same keys.  Past the lower limit it writes 1 into the status of the channel's third notifier.  Then
every channel with these keys has 5 seconds to stop and to report itself idle (2080111A), or it is ended.  A user who asks for new keys before (2080111C) is refused.  In this build:

- every channel with keys has its buffer.  On December 30 the copy channels had none, as on Blackwell: the driver could count nothing of theirs, and logged two failed assertions for each at its end;
- the notifier is read after each launch and token, before each copy, and twice a second while the engine has nothing to do;
- the notifier is in memory that the host can write.  A host that keeps the driver's word from us, or makes one up, ends the session.  A key that has done all it may (the driver's upper limit, 389 GB) is not used on.

A launch of more than 5 seconds at the wrong moment would end the session, too.

`gpucc-engine move 1200` (`server/cmd/gpucc-engine`, built with `-tags hopper`) is the test for a card: it moves 1,200 GB there, takes one block in 64 back and compares it, and says when the keys changed.

**With a driver of our own and none of NVIDIA's code**, as in [the image without an operating system](#without-nvidias-driver), there is
more to it:

- **The GPU asks who is there.**  When the session's keys are agreed, Hopper wants a certificate from the driver
  (`spdmMutualAuthSupported`, true for GH100 alone).  NVIDIA's driver answers with a certificate and a private key that stand in
  its source (`spdm_certs_gh100.c`).  We don't use that key.  So this way is closed unless NVIDIA gives us an identity
  of our own, or says in writing that this one may be used.  Everything else below is work, this is a question to NVIDIA.
- **The GPU's start.**  Our driver starts Blackwell chips only.  Hopper's start has its own code for the security processor and the firmware
  (`kern_fsp_gh100.c`, `kernel_gsp_gh100.c`), and its own signed firmware files.
- **The key store.**  Hopper's has its own order of slots and IV masks for the copy engines, the security engine and the firmware's
  queues (`conf_compute_keystore_gh100.c`).
- **The CPU's side.**  Our own system runs as a guest under AMD SEV on Google's G4.  Under TDX or SEV-SNP memory is shared with
  devices by other calls, and the GPU's transfers have to go through such memory.

So the way with NVIDIA's driver comes first.  It leaves NVIDIA's kernel modules in what a verifier has to trust.

### Where such a GPU can be rented

One H100 with a confidential VM, prices an hour in US dollars, looked up on December 28, 2026; Google's are from a copy of its pages of October 27.
Prices change, so follow the links.

| cloud | GPU | the CPU's side | price an hour | |
|---|---|---|---|---|
| Azure, NCC40ads_H100_v5 | H100 NVL, 94 GB | AMD SEV-SNP | 6.98 (East US 2), 7.89 (Central and South Central US), 8.90 (West Europe); Spot from 1.29 | [Azure's price list](https://prices.azure.com/api/retail/prices?$filter=armSkuName%20eq%20%27Standard_NCC40ads_H100_v5%27) |
| Google, a3-highgpu-1g | H100, 80 GB | Intel TDX | Spot and flex-start only.  On top of the machine's price, confidential mode costs 0.44 (Spot) or 0.51 (flex-start) | [prices](https://cloud.google.com/confidential-computing/confidential-vm/pricing), [how](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/create-a-confidential-vm-instance-with-gpu) |
| Phala | H100; H200 | Intel TDX | H100 3.08, on request; H200 5.50, for 24 hours at least | [prices](https://phala.com/gpu-tee) |
| VoltageGPU | H100, 80 GB; H200 | Intel TDX | H100 7.88; H200 11.25, sold out that day | [prices](https://voltagegpu.com/pricing) |

Google's page doesn't name a price for the a3-highgpu-1g itself.  An eighth of its
[a3-highgpu-8g](https://cloud.google.com/products/compute/pricing/accelerator-optimized) would be 6.59 (Spot) or 4.79 (flex-start), so about 7.03 or 5.30 with
confidential mode.  Phala runs your container in its own confidential VM, which doesn't fit an image of ours.  VoltageGPU gives you a VM with SSH and
`sudo`.  We have rented Google's alone, on Spot.

## Before this is more than a proof

1. What the image needs before it is published ([above](#the-image-for-it)): licences, a place for the signing key, new kernels.
2. Runs of hours, and key changes that come by themselves.
3. Sampling: with a temperature the scores of every token, 0.6 MB, cross encrypted, about 2.5 ms a token.
4. One driver (595) and one card were tried. The channel structure is different from
   driver 610 on; the probe has only the older one. Hopper's own key changes haven't run on a card.
