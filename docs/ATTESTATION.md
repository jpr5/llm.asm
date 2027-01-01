# Attestation: proof of which engine and model a server runs

A TIE server on a confidential VM can prove to a
client, with evidence rooted in the CPU vendor's signature chain, which
engine binary, server binary, build manifest and model file it runs, and,
when it serves HTTPS, that the client's TLS connection ends in that server.
The measurements are made once per start; every request for evidence gets
a fresh quote or report over the client's nonce. `tie verify --attest URL`
checks it. The server also signs the [replay receipts](RECEIPTS.md#signed-receipts)
it gives with a key the evidence names, so a receipt can be tied to it later.

**On by default, and nothing to notice where it can't work.**  Every server image has it.  At its start the server
finds out whether anybody signs for the machine that it's on, and whether it may ask them.  If so it measures and gives evidence.  If not
it starts as fast as ever, says why in one line of its log, and [answers a request for evidence with that reason](#when-there-is-no-proof).

| `TIE_ATTEST` | |
|---|---|
| not set | attests where the machine can prove something, and starts in any case |
| `1` | attests, or doesn't start. For a server that has to prove itself: `tie start` sets it |
| `0` | doesn't attest |

The API, exact mode and everything else are the same either way.
Built for the container (`server/`) on AMD SEV-SNP confidential VMs and
run and verified on Azure, AWS and Google Cloud (on the last two the SNP
report itself carries the measurements; [Clouds](#clouds)), and on Intel TDX
on Google Cloud and Azure ([below](#intel-tdx)). The x86 bare-metal
image attests on Azure confidential VMs ([below](#the-bare-metal-image)).
On AWS Graviton, where there are no confidential VMs, AWS's NitroTPM signs
instead: a weaker claim, run and verified on a c7g.large, that the verifier
accepts only when asked to ([below](#aws-graviton-nitrotpm)). The same goes for Google
Cloud's machines with an NVIDIA GPU in confidential mode, where Google signs for the VM
and NVIDIA for the GPU ([below](#google-cloud-with-an-nvidia-gpu)).

[What it proves](#what-it-proves) · [No proof](#when-there-is-no-proof) · [Without HTTPS](#without-https) · [Building](#building-an-image-that-attests) · [Running it](#running-it) ·
[Verifying](#verifying) · [The evidence](#the-evidence) ·
[The TLS key](#the-tls-key) · [The receipt key](#the-receipt-key) · [Libraries](#libraries-and-what-each-does) ·
[Clouds](#clouds) · [Intel TDX](#intel-tdx) · [Graviton](#aws-graviton-nitrotpm) · [Google with a GPU](#google-cloud-with-an-nvidia-gpu) · [NVIDIA GPUs](#nvidia-gpu-reports) · [Limits](#limits-and-unknowns) ·
[Bare metal](#the-bare-metal-image) · [Tested](#tested)

## What it proves

The claim is the same on every confidential VM: the CPU vendor's signature chain (AMD's
here; Intel's on [TDX](#intel-tdx)) covers, for
this request's nonce, the digests of the engine, server, manifest, model,
TLS key and receipt key that the server measured at start. How the measurements reach
the signed report differs.

**Azure** (platform `azure-sev-snp`; on Intel TDX [the same with Intel's quote](#azure)): the vTPM sits inside SNP's trust
boundary (Azure's paravisor at VMPL0 hosts it), so the measurements go into
a vTPM PCR and the SNP report vouches for the key that quotes it:

```
AMD root key (ARK) ─► ASK ─► VCEK (this chip, this firmware TCB)
                              │ signs
                              ▼
SEV-SNP report  (launch measurement of Azure's paravisor, VMPL0, debug off,
                 REPORT_DATA = SHA-256(runtime data))
                              │ covers
                              ▼
runtime data    (JSON from the paravisor: the vTPM's attestation key HCLAkPub,
                 VM configuration, user data = SHA-256(nonce))
                              │ names
                              ▼
vTPM attestation key ─ signs ─► TPM quote over SHA-256(nonce):
                              │   PCRs 0-7 (boot chain) and PCR 15
                              │
                              └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                         (each ⊕ is a TPM extend: SHA-256(PCR || sha256 of the file);
                                          tls: SHA-256 of the TLS certificate's public key;
                                          receipt: SHA-256 of the key that signs receipts)
```

**AWS and Google Cloud** (platform `sev-snp`): their vTPMs (NitroTPM,
Google's vTPM) are provided by the hypervisor, outside SNP's boundary, so
a quote from them proves nothing about the hardware. The guest asks the
AMD secure processor for the report itself (`/dev/sev-guest`) and puts the
nonce and the measurements in it:

```
AMD root key (ARK) ─► ASK  ─► VCEK (this chip; Google Cloud)
                  └─► ASVK ─► VLEK (AMD's key for the cloud; AWS)
                              │ signs
                              ▼
SEV-SNP report  (launch measurement of the cloud's guest firmware, VMPL0,
                 debug off,
                 REPORT_DATA = SHA-256(nonce) || M)
                              │
                              └─ M = 0 ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                     (the same chain of SHA-256 extends as PCR 15
                                      on Azure, started from 32 zero bytes)
```

A verifier that accepts the chain knows: the report came from a genuine AMD
SEV-SNP chip running Azure's paravisor, or the cloud's guest firmware on
AWS and Google Cloud (there only if the launch measurement is pinned); the quote came from that VM's vTPM, now (the nonce); the server
extended the vTPM's PCR 15 with exactly these digests and nothing has
extended it since (on AWS and Google Cloud: the server asked for this
report over exactly these digests); the measured model is the one the build manifest names;
and, over HTTPS, the key of the certificate its connection was made with is
the one the server measured, so the answers on that connection come from
the attested server and not from something in between. A different model
file fails the check, even when it answers the same (see [Tested](#tested)).

What it rests on, besides AMD and Azure's paravisor or the cloud's
firmware: **the guest OS**. In
the container path the server measures the files itself, so the guarantee
is as good as the Linux image, its kernel and whoever can log in: root on
the VM can run another server that extends PCR 15 with the right digests
and uses the same vTPM (on AWS and Google Cloud, that asks the secure
processor for a report with the right REPORT_DATA: the same exposure). PCRs 0-7 in the Azure quote record the boot chain
(firmware, boot loaders, secure boot state), so a
verifier can pin a known OS image with `--pcr N=HEX`, but a stock
distribution image with SSH access is not a sealed one. On AWS and Google
Cloud the launch measurement covers the firmware only; nothing in the
evidence records the kernel or OS image. The bare-metal
image, where nothing else runs, removes this layer
([below](#the-bare-metal-image)).

## When there is no proof

`GET /v1/attestation` answers 404 then, with an error whose code is `no_proof`:

```json
{"error": {"code": "no_proof", "message": "NO PROOF: this server can't prove what it runs.  Why: nobody signs for this machine: …", …}}
```

- **It's never something that could pass for a proof.**  `tie verify --attest` prints it as a failed check, says `NOT verified` and ends with status 1.  Every
  program that wants evidence fails on it, because it has none of evidence's fields.
- **The reason is only the server's word.**  Somebody who controls the machine can take the device away, or answer in the server's place.
  What they get by that is no proof.  So whoever needs one goes by `tie verify`, and never by what the server says.
- **It needs the token,** as evidence does.
- **`TIE_ATTEST=1` makes a missing proof stop the server.**  Set it where you rely on the proof, so that you hear of it at the start.

The reason names what is missing, where something is.  A container sees of the host only what you give it, so these are the usual ones:

| the machine | what the container needs |
|---|---|
| Azure confidential VM | `--device /dev/tpmrm0 --group-add "$(getent group tss \| cut -d: -f3)"` |
| AMD SEV-SNP on AWS or Google Cloud | `--device /dev/sev-guest`, and a group that may open it ([below](#running-it)) |
| Intel TDX on Google Cloud | a report entry as a volume, and `TIE_ATTEST_TSM` ([below](#running-it-on-google-cloud)) |
| AWS with NitroTPM | `--device /dev/tpmrm0`, and a group that may open it ([below](#aws-graviton-nitrotpm)) |
| Google Cloud with an NVIDIA GPU in confidential mode | `TIE_ATTEST_PLATFORM=google-vtpm` and more ([below](#google-cloud-with-an-nvidia-gpu)).  It is never chosen by itself: that proof names your project to everybody who gets it |

**What it looks at, and does:** what the kernel shows of the machine's maker and devices, and the devices themselves.  It writes nothing to a TPM before
it's clear that somebody signs with it, so a laptop's TPM isn't touched.  Where there is a proof, two things happen that you may want to know:
with a TPM the measurements go into its PCR 15, and on Google Cloud's SEV-SNP machines the server asks AMD's key service for the chip's certificate
(it learns the chip's id; without an answer the start goes on after some seconds, and `tie verify --fetch-certs` gets it).  `TIE_ATTEST=0` leaves both out.

**Never less than it seems.**  On a machine with AMD SEV-SNP or Intel TDX whose device is out of reach, the server gives no evidence at all, and not
AWS's weaker one.  Each proof names its kind, and `tie verify` takes `nitrotpm` and `google-vtpm` only when you ask for them.

**A certificate with a new key.**  With `TIE_ATTEST=1` the server refuses one until it is started again.  Without it, it takes the new key, so that a renewal never
stops your service.  The proof still names the old key, `tie verify` fails from then on, and the log says so.  Start the server again, or have your
renewals keep the key.

## Without HTTPS

The containers serve plain HTTP unless you give them a certificate.  A proof is worth less then:

| | with HTTPS | without |
|---|---|---|
| a machine that runs this engine, server and model exists, and has just answered | yes | yes |
| your connection ends in that machine | yes | **no.**  Somebody in between can pass its proof on, and answer in its place |
| nobody reads what you send and get, the token too | yes | **no** |
| one answer came from it | yes | with [a signed receipt](RECEIPTS.md#signed-receipts), which takes exact mode |

- The evidence says so itself, in the field `note`.  Nobody signs that field, and nothing is decided by it.
- `tie verify --attest http://…` can still say `verified`, because everything that it checks is right.  It warns about both things, in one line.  When the server wants its token, `tie` doesn't send it over plain HTTP to another machine unless you add `--plain-http`; `tie verify --url` and `tie replay` do the same.
- Over https to a proxy in front of the server, `tie verify` fails: the key of the connection isn't one that the server measured.
- To have the proof cover the connection, give the server a certificate, a self-signed one will do: `TIE_TLS_CERT` and `TIE_TLS_KEY` ([The TLS key](#the-tls-key)).

## Building an image that attests

Every image does.  `tie build` and the Dockerfile build the front end with `go build -tags attest` (static, `CGO_ENABLED=0`).

```bash
tie build FILE.gguf --name NAME ...                           # a model of your own
make image-server ...                                         # the Dockerfile directly; ATTESTATION=0 leaves the code out
make build/server/server-linux-amd64                          # the server binary alone
```

The server image's build manifest records it (`"attest": true` in
`/licenses/BUILD.JSON`, measured with the rest) and so does the
label `io.github.jpr5.tie.build.attest`. On ARM64 the Dockerfile adds the tag `nocvm`:
NitroTPM is the only evidence there, so SEV-SNP, TDX, Azure's and Google's code
isn't in that server. A plain `go build`, and `make server ATTESTATION=0`, have none of it (`attest_off.go`):
that binary is standard library only, and `TIE_ATTEST=1` stops it at its start.

**The images whose names end in `-attest`** were built apart up to v0.9.1, when the ordinary ones had no attestation.  The names go on:
each is now another name of the ordinary image, with the same digest.  To deploy an attested server, pin that digest, and give
`tie verify` its build manifest (`--manifest`).

## Running it

On an Azure confidential VM (AMD: DCasv5/DCadsv5, DCasv6/ECasv6; Intel TDX:
DCesv6/ECesv6; Linux with a vTPM, e.g. `Canonical:ubuntu-24_04-lts:cvm:latest`, security type
`ConfidentialVM`, vTPM on):

```bash
docker run -d -p 8443:8443 --read-only -v /etc/tie:/etc/tie:ro \
  --device /dev/tpmrm0 --group-add "$(getent group tss | cut -d: -f3)" \
  -e TIE_ATTEST=1 -e TIE_EXACT=1 -e TIE_LISTEN=:8443 \
  -e TIE_TLS_CERT=/etc/tie/tls.crt -e TIE_TLS_KEY=/etc/tie/tls.key -e TIE_API_KEY_FILE=/etc/tie/token ... \
  IMAGE
```

On AWS (SEV-SNP: m6a, c6a, r6a launched with `--cpu-options
AmdSevSnp=enabled`, in the regions AWS offers it) and Google Cloud (an N2D
Confidential VM, `--confidential-compute-type=SEV_SNP`), with Ubuntu 24.04
or another kernel with the `sev-guest` driver: the same, with the guest
device in place of the TPM. `/dev/sev-guest` is root's only; give the
server's user a group for it first:

```bash
sudo groupadd -f sevguest && sudo chgrp sevguest /dev/sev-guest && sudo chmod 0660 /dev/sev-guest
docker run -d -p 8443:8443 --read-only -v /etc/tie:/etc/tie:ro \
  --device /dev/sev-guest --group-add "$(getent group sevguest | cut -d: -f3)" \
  -e TIE_ATTEST=1 -e TIE_EXACT=1 -e TIE_LISTEN=:8443 \
  -e TIE_TLS_CERT=/etc/tie/tls.crt -e TIE_TLS_KEY=/etc/tie/tls.key -e TIE_API_KEY_FILE=/etc/tie/token ... \
  IMAGE
```

`TIE_ATTEST=1` in these commands means: a proof, or no server.
The server picks the platform itself (`TIE_ATTEST_PLATFORM=auto`): `tdx` when
configfs-tsm says the guest is an Intel TDX one, `sev-snp`
when an SEV-SNP guest device answers (configfs-tsm or `/dev/sev-guest`),
otherwise the TPM, where Azure's paravisor says whether the VM is an AMD
(`azure-sev-snp`) or an Intel one (`azure-tdx`). On Google Cloud the host returns no certificates with
the report, so the server fetches the chip's VCEK and its ASK/ARK from
AMD's KDS once at start (outbound HTTPS to `kdsintf.amd.com`; a VM without
an external IP needs Cloud NAT); without it the evidence has no VCEK and
the verifier needs `--fetch-certs`. On AWS the host returns the VLEK, and
only the VLEK, with every report; the verifier supplies the ASVK and ARK.

At start, before the engine reads the model, the server hashes
`TIE_ENGINE_PATH`, its own binary, `TIE_BUILD_MANIFEST` (absent is recorded as
absent) and `TIE_MODEL_PATH` (and `TIE_PLE_PATH`, `TIE_MTP_PATH`, `TIE_DRAFT_MODEL_PATH`, `TIE_KEV_HEAD` when set),
takes the SHA-256 of its TLS certificate's public key when `TIE_TLS_CERT` is
set ([The TLS key](#the-tls-key)), makes [the receipt key](#the-receipt-key)
and takes the SHA-256 of its public half, and logs every digest. Last comes `start`:
which measurement is which, and the value that they start from
([below](#names-and-the-value-before-them)). The `model` event
of a model [in several files](MODELS.md#models-in-several-files) is one hash over all of them. On Azure it
extends `TIE_ATTEST_PCR` (default 15) with each, reads the PCR back and checks
it equals the replay; on `sev-snp` it keeps the replayed value for the
reports and asks for one report to check the device works. With `TIE_ATTEST=1` any
failure stops the server: a server asked to attest does not run
unattested.

Hashing takes about 0.65 seconds for each GiB of the model, one core at work: 13 seconds for 20 GiB that are in memory
already (measured on an AMD Zen 4 and a Google Axion), or as long as the disk takes to read them. The
[model check](../server/README.md) isn't done on top of that where the hash is the one that the image's build manifest names.

| setting | env | default | |
|---|---|---|---|
| `-attest` | `TIE_ATTEST` | where it can | measure, serve `GET /v1/attestation` and sign receipts. `1`: or don't start. `0`: don't |
| `-attest-platform` | `TIE_ATTEST_PLATFORM` | `auto` | `azure` (the vTPM, on AMD and Intel), `sev-snp` (`/dev/sev-guest`: AWS, Google Cloud), `tdx` (configfs-tsm: Google Cloud), `nitrotpm` ([AWS, signed by AWS](#aws-graviton-nitrotpm)), `google-vtpm` ([Google and NVIDIA](#google-cloud-with-an-nvidia-gpu); its evidence names your project and VM), `auto`: on arm64 `nitrotpm`; on x86-64 `tdx` or `sev-snp` if the guest gives such reports, else `azure`, and without `TIE_ATTEST=1` also `nitrotpm` |
| `-attest-tsm` | `TIE_ATTEST_TSM` | none | `tdx`: the directory of a configfs-tsm report entry mounted into the container ([Intel TDX](#running-it-on-google-cloud)); without it the server makes entries itself |
| `-attest-tpm` | `TIE_ATTEST_TPM` | `/dev/tpmrm0` | the TPM (through the kernel's resource manager; Azure, `nitrotpm`, `google-vtpm`) |
| `-attest-pcr` | `TIE_ATTEST_PCR` | 15 | 8..15: PCRs software cannot reset (Azure, `nitrotpm`, `google-vtpm`) |
| `-attest-event-log` | `TIE_ATTEST_EVENT_LOG` | `/sys/kernel/security/tpm0/binary_bios_measurements` | `google-vtpm`: the firmware's boot log |

| `-attest-open` | `TIE_ATTEST_OPEN` | off | `1`: `GET /v1/attestation` needs no token ([below](#evidence-without-a-token)). Needs `TIE_ATTEST=1` |
| `-attest-machine-secret-file` | `TIE_ATTEST_MACHINE_SECRET_FILE` | none | a file with 64 hex digits that whoever starts the machine makes and keeps: the event `machine` ties them to the TLS key ([Whose machine it is](#whose-machine-it-is)). Needs `TIE_TLS_CERT` |

`TIE_RECEIPTS=1`, a setting of old builds, stops the server at start: a
request asks for its receipt itself ([RECEIPTS.md](RECEIPTS.md#asking-for-one)).

`GET /v1/attestation?nonce=HEX` (16 to 64 bytes, behind the bearer token
like every `/v1/` route) answers with [the evidence](#the-evidence). Each
call runs a dozen vTPM commands on Azure, one SNP report request on
`sev-snp`, one call at a time. Azure's paravisor makes a new report only some
two seconds after the last one, so a call right after another waits for it.

### Evidence without a token

With `TIE_ATTEST_OPEN=1` a client can check the server before it sends the token. Only
`GET /v1/attestation` is open then, and only for a request that has no `Authorization` at all; everything
else still answers 401. All such requests together get five at once and then one every ten seconds
(429, with `Retry-After`), because each keeps the TPM or the secure processor busy. A
request with the token isn't counted.

**The images without an operating system** do the same with a line `TIE_ATTEST_OPEN=1` in the user data, or
`attest_open=1` in `LLM.CFG`.  The user data wins.  This differs:

- **The owner's requests come first.**  While a chat request runs or waits, there's no evidence without the token:
  the answer is a 429 with `Retry-After: 1`.  One stranger is served at a time.  A request that arrives while
  the TPM works for a stranger waits until that's done.
- **Not with `api_key=` in `LLM.CFG`.**  The evidence has that file's hash, so a stranger could try out tokens against it at home.
  That goes for a token there that isn't in force, too.  The console says so, and the evidence stays closed.  Give the token in the user data.
- **Evidence [for a receipt](#evidence-for-a-receipt) needs the token.**  Whether an image wrote a certain receipt can tell what somebody asked, and when.
- **Strangers can tell when a chat request runs,** by the 429 they get.

**What it shows to anybody who reaches the port:** the build manifest, the digests of what runs, the
settings `mode` and `arch`, the chip's certificate, which names the one chip, on Azure the VM's id, on `google-vtpm` your
project and the VM's name, on AWS (`nitrotpm`) the instance's id. Not the token, no request, no answer. It is off unless you turn it on;
[`tie start`](START.md) turns it on for its servers, whose port is open to one address only.

## Verifying

```bash
make tie                              # writes build/tie; again after every upgrade
tie verify --attest https://HOST:8443 --token "$TOKEN" \
    --manifest BUILD.JSON [--insecure-tls] \
    --snp-measurement 6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48
```

`tie` is one compiled program (`server/cmd/tie`).  `tie verify --attest` runs it too, and refuses
one of another release.  `tie verify --attest` makes
a fresh 32-byte nonce, `GET /v1/attestation`, then every check below, one
line each, exit status 0 only if none failed. Over https it also holds
the measured TLS key to the key of the connection the evidence came over;
`--insecure-tls` accepts a certificate no CA signed (self-signed, in a
VPC), whose key the attestation then vouches for. The token doesn't go to such a server
before its evidence has passed, for [the machine that you named](#whose-machine-it-is). So a server that gives no evidence without the token
([`TIE_ATTEST_OPEN=1`](#evidence-without-a-token) opens it) can only be checked with `--tls-key HEX`, its key (SHA-256 of the
SubjectPublicKeyInfo) as you know it from the machine itself: a server with another key gets nothing. With a certificate that a CA signed for the
host, the token goes with the first request. Over plain HTTP it goes to a server that asks for it, and anybody on the way can read it. `--save DIR` keeps the evidence, the nonce and the
connection's TLS key, which `tie offline --evidence FILE --nonce HEX
[--tls-key HEX]` checks again later, offline. The same directory is what
`tie verify --receipt FILE --evidence DIR` checks a signed receipt
against; it holds for one start of the server, so save it after each.

| check | how |
|---|---|
| the SNP report is AMD's | go-sev-guest: VCEK or VLEK signature (ECDSA P-384) over the report, VCEK ← ASK ← ARK or VLEK ← ASVK ← ARK against AMD's certificates embedded in go-sev-guest (the ASK and ARK served with the evidence are not trusted), TCB fields of the certificate against the report; the VCEK or VLEK comes with the evidence (Azure: from the host's THIM endpoint; AWS: from the host with each report; Google Cloud: fetched from AMD's KDS by the server at start), or from AMD's KDS with `--fetch-certs` (a VCEK only) |
| guest policy | debug off, no migration agent (a VM of the host's choice that would get the guest's memory); report from VMPL0 (Azure: the paravisor; AWS, Google Cloud: the guest kernel) |
| launch measurement | equals one given with `--snp-measurement`. Not given: on Azure it must be [one TIE has seen there](#azures-launch-measurements), or the check fails.  On AWS and Google Cloud it is the cloud's guest firmware, on AWS with the vCPU count: [one TIE has seen on AWS](#awss-launch-measurements) passes, and any other is a warning. Observed December 2026: AWS c6a.large, us-east-2, `7a89ccea…b1dc766`; Google n2d-standard-2, us-central1-a, `f6790085…eec4ea28` on December 8 and `b75f6e56…57bf7` on December 22; the full values are in `server/internal/attest/verify/cloud_test.go` |
| runtime data (Azure) | SHA-256 equals the first 32 bytes of REPORT_DATA (of the SNP report or [the TD quote](#azure)); its `HCLAkPub` (RSA) is the key that signed the quote; its `user-data` is SHA-256(nonce), so the report was made for this request. A live server whose report was not fails. In saved evidence (`tie offline`, `--receipt`) that is a warning: the firmware and launch measurement are then those of some earlier time |
| the quote (Azure) | TPM_GENERATED, type quote, extraData = SHA-256(nonce), or with [a GPU's report](#which-gpu) its hash too, RSASSA-SHA256 signature by the attestation key (crypto/rsa), the PCR values given hash to the quoted digest |
| REPORT_DATA (`sev-snp`) | the first 32 bytes are SHA-256(nonce), or with [a GPU's report](#which-gpu) the hash of both, so the report was made for this request; the last 32 are the events replayed from zero |
| the measurements | the events, replayed from the recorded base value (Azure) or from zero (`sev-snp`, where a base other than zero fails), give the quoted PCR 15 or REPORT_DATA's measurement value; the PCR is one of 8 to 15, which software cannot reset; names in the fixed order. The names, and a base other than zero, have to be measured too ([below](#names-and-the-value-before-them)), or known to you |
| the GPU | if there is a report: [these checks](#nvidia-gpu-reports), for this nonce and these measurements. `--need-gpu`: there has to be one |
| beside the boot file (`google-vtpm`) | PCR 12 and 13 are zero, or as pinned. A signed boot file that is given other options there could start another system. For [the sealed image](GPU-CC.md#the-image-for-it) `--pcr 4=` and `--pcr 7=` are needed too |
| the TLS key | over https: the `tls` event equals SHA-256 of the SubjectPublicKeyInfo of the certificate this connection was made with (every connection of the run must present the same key); over plain HTTP, a warning that nothing ties the connection to the server |
| whose machine | `--machine-id`, `--machine-secret` ([below](#whose-machine-it-is)); with neither, a warning |
| the operating system | what of its boot is pinned, and what isn't, in one line: on `tdx` `--tdx-measurement`, `--rtmr 1` and `--rtmr 2`; with a TPM `--pcr 4`, `7`, and `8`, `9`, `12`, `13` where they have something in them; on `sev-snp` nothing in the evidence shows it.  The server measured its files, and the system under it could have shown it others.  An image without an operating system has none of this, and its boot file is checked |
| what runs | the measured manifest is byte for byte the one given (`--manifest`; default the served one, which checks only consistency, and a warning says so).  If the server measured one and it isn't in the evidence, the check fails; if the server measured that it has none, `--model-sha256` is needed; the measured model sha256 is the manifest's, and with a manifest that names no model (an image that fetches it at start) `--model-sha256` is needed, or the check fails; the same for a Qwen4 model's second file, the PLE table, with `--ple-sha256`; `--model FILE` and `--ple FILE` take the files themselves; a draft model and a Kev head are compared only when given (`--draft-sha256`, `--kev-sha256`), and a warning says so otherwise; the measured engine is the one the manifest's reference answer was recorded with, if that is an engine for this machine: a confidential VM is x86-64 whatever `arch` in the evidence says, and on `nitrotpm` `arch` counts when the server measured it (`start`), or else `--engine-sha256` is needed; a warning says when the engine is for another machine and was not compared; `--engine-sha256`, `--server-sha256`, `--model-sha256`, `--pcr N=HEX` pin more |

Informational lines: the Azure AK certificate's issuer (Azure's vTPM CA;
the chain to Microsoft's root is not checked), the VM configuration the
paravisor reports (`console-enabled`, `secure-boot`, ...), on `sev-snp`
the product line, report version, reported TCB and policy, every measured
digest.

A value you pin is checked or refused, never ignored: one that the evidence
cannot show fails the check, with a line that says why. An empty value (a shell
variable nobody set), a second value for an option that takes one, and a word
that is no option end the command with status 2. `--pcr` needs a TPM
quote that covers the PCR (Azure: 0-7 and the measurement PCR; `sev-snp` has
none); `--efi`, `--image-digest` and `--config` need evidence from the
[bare-metal image](#the-bare-metal-image); `--snp-measurement` needs an SEV-SNP
report; `--tdx-measurement` and `--rtmr` need a TD quote (`tdx`, `azure-tdx`), and
on `tdx` `--rtmr` needs [`--tdx-measurement`](#what-an-unknown-launch-measurement-leaves-open) beside it.
`tie verify` takes `--attest`, `--receipt` or both (the receipt against evidence it asks for
now), and refuses an option that nothing in the command would check.  They don't go
with `--url` or `--image`, which are checks of their own. `--model FILE` beside them is the model you expect.

### Names and the value before them

A register holds a chain of digests. It holds no names, and it needn't have been zero when the server started: on Ubuntu systemd has
measured the machine's id into PCR 15 by then, and a container that is started again goes on from the value of its last start. So the server measures one more thing, last,
as the event `start`: the SHA-256 of a text with its architecture, its mode, the register's number, the value it found there, and the names of the events in their order
(`StartStatement` in `server/internal/attest/evidence.go`). Whoever hands the evidence on can't call a measurement something else, or
count one into the value before.

**Evidence without that event** is from a server of v0.9.0 or older, or from an image without an operating system. It still passes where the digests alone settle it:

| evidence | passes | fails, and what helps |
|---|---|---|
| containers on AWS and Google Cloud (`sev-snp`, `tdx`) | yes | |
| containers on Azure; on `nitrotpm` and `google-vtpm` after another start | with `--pcr-base HEX` | without it: nothing signed says what was in the PCR before. Take the value from the machine itself, before the server starts (`tpm2_pcrread sha256:15`), not from the evidence. Or start the server from a newer image |
| a model built for the engine's `qwen35` form, Qwen4 among others, with a TLS key, a draft model or a Kev head that nothing is compared with | when one of them is compared | without: it could be a Qwen4 model's table under another name. `--tls-key`, `--draft-sha256` or `--kev-sha256`. Over https, and with what `--save` wrote, the key is compared by itself |
| `nitrotpm`, a container on another architecture than the manifest's engine | with `--engine-sha256` | without: the architecture is only the server's word |
| an image without an operating system with HTTPS, from saved evidence | over https, with what `--save` wrote, with `--expect`, or with `--efi` | with `--image-digest` alone: nothing says whether that image has a key. `--tls-key` |

An older `tie` refuses evidence with the event `start`, and says that it needs an update.

### Whose machine it is

A genuine VM that runs the right programs doesn't have to be yours. Somebody on the network between you and your
server, with a confidential VM of their own and root in it, can measure the digests that you expect and a TLS key of theirs.
Every other check then passes. Two options tell the machines apart:

- **`--machine-id ID`**, where the signed part of the evidence names the machine. Take the id from the cloud, with your own login, never from the server.

| platform | the id | where the evidence has it |
|---|---|---|
| `azure-sev-snp`, `azure-tdx` | `az vm show --query vmId` | `vmUniqueId` in the runtime data, which REPORT_DATA covers |
| `tdx` (Google Cloud), the no-OS image only | PROJECTNUMBER/ZONE/INSTANCEID, from `gcloud projects describe` and `gcloud compute instances describe` | [MR_OWNER](#what-the-check-covers), which the host sets and Intel's quote covers |
| `google-vtpm` (the no-OS image) | the same PROJECTNUMBER/ZONE/INSTANCEID | the extension of Google's certificate for the TPM's key |
| `nitrotpm` | the instance's id | the document's `module_id` up to `-tpm`, signed by AWS |

- **`--machine-secret FILE`**, for the container with TLS, on every platform. AMD's report on AWS and Google Cloud (`sev-snp`) names no
  machine, and on `tdx` a container's names only what the host says, so there it is the only way. Whoever starts the machine makes 32 random bytes, gives them to it with the token
  (`TIE_ATTEST_MACHINE_SECRET_FILE`), and keeps them. The server measures, as the event `machine`,

```
HMAC-SHA256(secret, "tie-start-binding/1" || SHA-256 of the TLS key's SubjectPublicKeyInfo)
```

The value is in the evidence for anybody to read, and that doesn't help them. In evidence with their own TLS key it is the wrong one, and the right one for that key takes the secret. Evidence of your
server that they pass on names your server's key, and they don't have that key, so the TLS check fails.

**What is left:** whoever can read the secret can pass for the machine. That is root in it, and whoever may read the machine's user
data in your cloud account, the cloud included. On Azure `--machine-id` holds against them too.

**An older server** has no such event. With `--machine-secret` the check then fails and says so.

[`tie start`](START.md) gives both options by itself, whichever apply.

### Azure's launch measurements

On Azure the launch measurement is the paravisor's, and everything else rests on
it: the paravisor holds the vTPM, and the vTPM signs the measurements. So an
unknown one is not accepted, on `azure-sev-snp` and `azure-tdx`, live and with
`--receipt`:

| the launch measurement is | the check |
|---|---|
| pinned (`--snp-measurement`, on TDX `--tdx-measurement`) | passes if it equals one you gave, fails otherwise; the list below plays no part |
| not pinned, but on the list below | passes, and the line says where and when TIE saw it |
| not pinned and not on the list | fails, and the line gives the value and the option to pin it |

Microsoft [publishes no values](https://github.com/microsoft/openvmm/issues/2247).
These are the ones TIE has read on Azure machines of its own. The list is in the
verifier (`server/internal/attest/verify/launch.go`):

| platform | launch measurement | seen on | when |
|---|---|---|---|
| `azure-sev-snp` | `6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48` | westus, DC2as_v5 | December 8 to 23, 2026 |
| `azure-tdx` | `efef2fafedab1cecacab0acbb3ec70ab6638b474a4469022745c1c8ba0470be4cfa1170ad5c82f57bff4833acde55e4c` | westus, DC4es_v6 and DC2es_v6 | December 23, 2026 |

Azure will update its paravisor, and other regions may run another one. When a
value is refused, create a confidential VM of the same kind and region in your
own Azure account and run the check against it: Azure started that one, so what
it shows is Azure's. If it is the same value, pin it. Don't take a value from
the evidence of the server you are checking.

#### The boot drivers on Azure

For the [bare-metal image](#the-bare-metal-image), PCR 2 follows the same rule.  It holds the drivers that the firmware
loaded before the image, and somebody else's driver would run first without showing in PCR 4.  So a value that is neither
pinned (`--pcr 2=HEX`) nor in this list fails, and so does a quote that doesn't cover PCR 2.  The list is in the same file:

| platform | PCR 2 | seen on | when |
|---|---|---|---|
| `azure-sev-snp` | `31bab2da1c9a8a6059eac59a4b7e5dec065190a834fce18beb34bf5ccd3e3443` | westus, DC2as_v5 | December 8 to 23, 2026 |
| `azure-tdx` | `e374878cf67398386faf3462d3dd209a3440ab48ffe861574deb6ada75f698b5` | westus, DC4es_v6 and DC2es_v6 | December 23, 2026 |

On AWS's NitroTPM TIE has no list, and a PCR 2 that isn't pinned stays a warning.

### AMD's firmware levels

An SEV-SNP report gives the level of the chip's firmware and of its microcode.  AMD's security bulletins say from which
level a known hole is closed.  `tie verify` has those levels built in, as of December 30, 2026, and holds the
report to them (`server/internal/attest/verify/amd.go`):

| the chip | the check |
|---|---|
| has every level AMD asks for | passes, and the line gives the day of the list |
| is below the level of AMD-SB-3019 (CVE-2024-56161) | **fails**: the host could load microcode of its own, so the report itself proves nothing |
| is below the level of another bulletin | a warning with the chip's levels, the ones it needs and the bulletins.  Only the cloud can update the chip, and AMD's newest fixes often take months to get there.  Whether you accept that is your decision |
| isn't one the list knows | a warning that the level was not judged |

- **The levels when the VM was started count as well**, where they are lower: the host can bring its firmware up to date under a running VM, and the
  launch measurement was made by the older one.  A new start of the VM ends that.
- **The levels come from AMD's certificate too.**  AMD makes a chip's key for its levels and names them in the certificate.  A report
  that claims others fails: an old firmware's key could sign anything.
- **Which bulletins**: AMD-SB-3019, AMD-SB-3020, AMD-SB-3023, AMD-SB-3027, AMD-SB-3033, AMD-SB-3037, AMD-SB-3038, AMD-SB-3054, AMD-SB-3058,
  AMD-SB-3059, AMD-SB-3061, AMD-SB-3064 (memory with error correction has to be on) and AMD-SB-7073.  All of them name something that a report
  shows.  AMD has bulletins without a level for a report, and nothing here can check those.  AMD-SB-3034 is one since September 24, 2026, when AMD took its levels out.
- **What we saw** in December 2026: AWS's and Google Cloud's chips (Milan) had every level.  Azure's in westus (Genoa) didn't have the
  four newest, AMD-SB-3037, 3038, 3059 and 3061.
- **After 180 days** a warning says that the list is old.  A newer `tie` has a newer one.

**Revocation.**  With `--fetch-certs`, `tie verify` also gets AMD's revocation list from its key service (`kdsintf.amd.com`; AMD learns the
chip's product line).  AMD's root has to have signed it, it has to be in date, and the certificate behind the chip's or the cloud's key must not be on
it.  AMD doesn't revoke single chips.  It raises the level instead.  With `--save` the list is kept as `amd-crl.der` beside the evidence, for
`tie offline` and `verify --receipt`.  Once it has run out, use `--at` with the day you saved it.  Without the list, or when AMD's service doesn't answer, a
warning says that nothing was checked.  On December 23, 2026 it ran against AMD's service with two saved proofs from Azure (DC2as_v5), one of the
container and one of the no-OS image: neither was revoked, by AMD's list of November 23, 2026.

### AWS's launch measurements

On AWS (`sev-snp`) the launch measurement covers AWS's guest firmware and the
number of vCPUs. Without `--snp-measurement`, a value on this list passes, and the
line says where and when TIE saw it. Any other value is a warning, not a failure.

**Known means that TIE read the value on AWS machines of its own.** It isn't a
statement by AWS, and it says nothing about other regions, sizes or later days:

| launch measurement | seen on | when |
|---|---|---|
| `7a89cceaaba0bbdddc4f775acca3ef15d1f9bf8abccdc6115cfad7fb8eae113df3ee0bb50efa34db9c53ae065b1dc766` | us-east-2, c6a.large and m6a.large (2 vCPUs) | December 8 to 29, 2026 |

The list is in the verifier (`server/internal/attest/verify/launch.go`). You don't
have to take our word for it: AWS publishes the firmware, though not the values.
We calculated the value above from `ovmf_img.fd` of
[release 20260814](https://github.com/aws/uefi/releases/tag/20260814) (sha256
`67aaae01a6f4245cc071e008859b00ea2b5c05824362c41d165c3b4751372bc9`) for 2 vCPUs,
and it is the same:

```sh
pip install sev-snp-measure
sev-snp-measure --mode snp --vmm-type=ec2 --vcpus=2 --ovmf=ovmf_img.fd
```

For another size, give its number of vCPUs and pin the result with
`--snp-measurement`. AWS updates this firmware, so expect other values. A known
value shows which firmware started the VM, not which disk it booted
([what that leaves open](#what-an-unknown-launch-measurement-leaves-open)).

### Google Cloud's launch measurements

For the [bare-metal image](#on-google-clouds-intel-tdx) on Google Cloud's Intel
TDX the rule is the same as on Azure: MRTD must be one you pinned
(`--tdx-measurement`) or one in this list, or the check fails. It is Google's
firmware, and only that firmware's word says which image booted. For the server
in a container an MRTD that is not pinned stays a warning
([why](#what-an-unknown-launch-measurement-leaves-open)).

These are the values TIE has read on machines of its own. The list is in the
verifier (`server/internal/attest/verify/launch.go`), and `--tdx-measurement`
takes one of yours in its place:

| MRTD | seen on | when |
|---|---|---|
| `8fd75eca6224a7adfb22d3c65d41cd0e8ba0e5d9a67d97f084fafa9aa2c1eff61829137cfd58e7e3cdaa7602c58912c5` | us-central1-a, c3-standard-4 and a3-highgpu-1g | December 22 to 29, 2026 |

Google updates this firmware, so expect other values. When one is refused, create
a confidential VM of the same kind in your own project, run the check against
it, and pin what it shows if it is the same. Don't take a value from the
evidence of the server you are checking.

### What an unknown launch measurement leaves open

Someone who can start a confidential VM with firmware of their own, on hardware
they run themselves or as the cloud's operator, gets genuine signatures from AMD
or Intel over what that firmware says. What that is worth to them:

| platform | what they can fake | what pinning the launch measurement adds |
|---|---|---|
| `azure-sev-snp`, `azure-tdx` | everything the vTPM says: the runtime data names a key of theirs, which signs any PCR values, those you pinned with `--pcr` included, and any measurements | the vTPM is Azure's: PCRs 0-7 are what booted, and PCR 15 can't be set back |
| `tdx` (Google Cloud) | any measurements (engine, server, manifest, model, TLS and receipt key): REPORT_DATA is what the VM's software asks for. And any RTMRs, those you pinned with `--rtmr` included: they start at zero, and their firmware can extend them just as Google's would. So `--rtmr` without `--tdx-measurement` fails | with the RTMRs pinned too, they are what booted |
| `sev-snp` (AWS, Google Cloud) | any measurements, for the same reason. There is no boot chain to fake: the evidence has none | the cloud's firmware started the VM. That firmware boots any disk, and nothing records which, so root in another VM on the same cloud can still fake the measurements |

On `tdx`, live and with `--receipt`, RTMRs pinned without MRTD fail the check, and the
line gives the MRTD and the option to pin it. Read it on a VM of your own on Google
Cloud, not on the server you are checking. On `azure-tdx` a pinned RTMR needs no
`--tdx-measurement` beside it: there MRTD is checked anyway, and one on the list is a
paravisor TIE saw on Azure, so the RTMRs under it are what that paravisor left in them
(zeros so far; the PCRs are the ones worth pinning).

With nothing pinned, `tdx` and `sev-snp` pass for the server in a container, with a
warning unless the value is [one TIE has seen on AWS](#awss-launch-measurements); the bare-metal image needs [a known MRTD](#google-clouds-launch-measurements).
What holds without it: a genuine chip signed for your nonce, debugging
is off, and the measurements and the TLS key are what the VM that asked put there.

The pin is not the whole answer on any of them: root in a genuine VM can also
have false measurements signed ([Limits](#limits-and-unknowns)).

## The evidence

`GET /v1/attestation` returns JSON (`tie.attestation/v1`); byte fields are
base64, digests hex:

| field | |
|---|---|
| `nonce`, `arch`, `mode` | the nonce as given; `runtime.GOARCH`; the engine's prompt mode |
| `pcr`, `pcr_base`, `events` | the measurement PCR (Azure; absent on `sev-snp`), its value before the server's first extend (on Ubuntu, systemd has already measured the machine id into PCR 15; a restarted container finds its previous run's value; zeros on `sev-snp`; [measured as part of `start`](#names-and-the-value-before-them)), and `{name, path, sha256, absent}` per measurement: `engine`, `server`, `manifest`, `model`, then `ple`, `draft`, `kev`, `tls` where they apply, then `receipt` and `start` (no path). Verifiers from before one of these events refuse it as unknown |
| `pcrs` | the quoted SHA-256 PCR values (0-7 and the measurement PCR; Azure only) |
| `quote` | `attest` (TPMS_ATTEST) and `signature` (TPMT_SIGNATURE), TPM wire format (Azure only) |
| `ak` | the attestation key's TPMT_PUBLIC, its handle (`0x81000003`), Azure's certificate for it (NV `0x01C101D0`) (Azure only) |
| `platform` | `tdx`: the TD quote (`td_quote`), Intel's certificates inside it. `azure-sev-snp`: the HCL report (NV `0x01400001`), the VCEK and ASK/ARK (PEM, from the Azure host's `THIM` endpoint at start), the user data written to NV `0x01400002` before the read. `azure-tdx`: the HCL report, the user data, and the TD quote for the TD report in it (`td_quote`). `sev-snp`: the SNP report (`report`, 1184 bytes), the VCEK or VLEK (`vcek`, `vlek`, PEM) and the ASK or ASVK and ARK (`chain`) as the host returned them or AMD's KDS gave them at start. `nitrotpm`: the attestation document (`document`, COSE_Sign1 over CBOR); `pcr_base` is then a SHA-384 value. `google-vtpm`: the CA certificates below Google's root (`chain`, PEM) |
| `gpu` | [the report of an NVIDIA GPU](#nvidia-gpu-reports) in confidential mode, if the server has one |
| `event_log` | `google-vtpm`: the firmware's boot log. `quote`, `pcrs` (0-9, 11-15) and `ak` are there as on Azure, with Google's certificate for the key (NV `0x01C10002`) |
| `steering`, `steering_files` | only on a server with a [steering file](STEERING.md#what-is-proven), measured as the event `steer` after the model: the file, or all those that requests choose from |
| `build` | the build manifest's bytes as measured |

### What is measured of a model's volume

| on the volume | measured | otherwise |
|---|---|---|
| the model, a PLE table, a draft model, a Kev head | yes: all their bytes, at every start, whatever the notes beside them say | |
| the check file (`.crc`) and the note of a finished download (`.sha256`) | no | they only find damage and save time. Somebody who writes the volume can write them too, and the evidence then shows the other model's digest |
| a file changed after it was measured | no | each time an engine has loaded its files, the server looks whether the engine, the model, the PLE table and the draft model are still the ones measured (inode, size, times of change). If not, it doesn't use that engine and answers 503 until it is started again. The Kev head is read once, at the start, and looked at then: if it changed, the server stops |
| what an engine reads later from a file that it has mapped, a PLE table above all | no | mount the volume read-only once the files are there |

## The TLS key

With `TIE_TLS_CERT` and `TIE_TLS_KEY` set, the server measures one more event,
`tls`: SHA-256 of its certificate's SubjectPublicKeyInfo (the public key,
not the certificate, so a renewal for the same key keeps the digest; its
`path` is `TIE_TLS_CERT`). The quote then covers the key, and a client that
compares it with the key its own TLS connection was made with knows the
connection ends in the attested server: anything that terminates TLS in
between presents another key and fails the check. That is what ties the
answers on the connection to the evidence. To tie one answer to it for
later, ask for a receipt ([below](#the-receipt-key)).

The key is fixed for the run: a certificate reloaded from disk
(`TIE_TLS_RELOAD`) is taken only if it is for the same key; a new key is
refused, logged, and needs a restart (which measures again). Behind a load
balancer that terminates TLS the check fails, as it should: attest the
server directly, or let the load balancer pass TLS through.

## The receipt key

Every start makes an Ed25519 key pair in the server's memory (Go's
`crypto/ed25519`, the kernel's random numbers) and measures it as the
event `receipt`: SHA-256 of the public key's SubjectPublicKeyInfo, the
rule the TLS key follows. The server signs every
[replay receipt](RECEIPTS.md#signed-receipts) with it and uses it for
nothing else. TIE never writes the private key out and no route returns
it; a restart makes another. So a receipt that this key signed came from
the start this evidence describes, and saved evidence is enough to check
that later: the nonce makes evidence fresh, which this does not need.

It is a key in guest memory, not in the vTPM: only Azure's vTPM is inside
the trust boundary, and one rule for all three clouds is simpler than two.
What that costs is small, since root in the guest, who could read the key,
could also make the vTPM sign.

## Libraries and what each does

No cryptography is implemented in TIE. The attestation key stays in the
vTPM and the report key in AMD's secure processor, which make every
signature in the evidence; the server only marshals TPM commands or asks the kernel's
`sev-guest` driver for a report. Receipts are signed by Go's `crypto/ed25519`.
The verifier uses:

| library | used for |
|---|---|
| Go standard library | SHA-256 (measurements, nonce, replay, the TLS and receipt keys), crypto/ed25519 (receipts: the key, signing, checking), crypto/rsa (quote signatures, PKCS#1 v1.5), crypto/x509 and encoding/asn1 (certificates), crypto/tls (the connection's key), crypto/rand (nonce) |
| [go-tpm](https://github.com/google/go-tpm) `tpm2` (Google, Apache-2.0) | TPM 2.0 command and structure marshalling on the server (`/dev/tpmrm0`) and parsing in the verifier |
| [go-sev-guest](https://github.com/google/go-sev-guest) `abi`, `verify` (Google, Apache-2.0) | parsing the SNP report, checking its signature and the VCEK/VLEK chain against AMD's roots embedded in it (verifier); on the server, `client` asks for reports (`/dev/sev-guest` or configfs-tsm, with go-configfs-tsm) and `verify` fetches a missing VCEK from AMD's KDS |
| [go-tdx-guest](https://github.com/google/go-tdx-guest) `abi`, `verify` (Google, Apache-2.0) | verifier only: parsing the TD quote, checking its signatures and certificates against Intel's root embedded in it, and Intel's collateral. Its latest tag (v0.3.1, 2024) lacks fixes to the TCB check, so a commit of December 21, 2026 is pinned. It brings go-cose (MPL-2.0), cbor and float16 (MIT) for a quote format TIE does not use |
| [go-configfs-tsm](https://github.com/google/go-configfs-tsm) `report` (Google, Apache-2.0) | the server's requests for TD quotes |
| [fxamacker/cbor](https://github.com/fxamacker/cbor) (MIT) | reading and writing CBOR for `nitrotpm`, on both sides; the document's signature is checked with crypto/ecdsa and crypto/sha512, its certificates with crypto/x509 |
| [goxmldsig](https://github.com/russellhaering/goxmldsig) v1.6.1 (Apache-2.0), [etree](https://github.com/beevik/etree) v1.8.1 (BSD-2-Clause) | verifier only: NVIDIA's reference files are signed XML. etree reads it and goxmldsig puts it into canonical form. Neither decides whether a signature is good: crypto/ecdsa does, over one fixed form of signature, and the values are then read from the bytes that were hashed, not from the file. Both are the versions after their last published advisories (goxmldsig's signature bypass, CVE-2026-33487, among them) |
| golang.org/x/crypto `ocsp` (BSD-3-Clause) | verifier only: NVIDIA's revocation answers |
| [go-tpm-tools](https://github.com/google/go-tpm-tools) `simulator` (tests only) | the TCG reference TPM (Microsoft's ms-tpm-20-ref, C, cgo) for `make test-attest` |
| go-sev-guest `testing` (tests only) | a test-only AMD signer (ARK, ASK, ASVK, VCEK, VLEK) that signs SNP reports for any REPORT_DATA |

Only a server built with `-tags attest` links go-tpm, cbor and go-sev-guest (with
go-configfs-tsm, google/logger, google/uuid, float16, multierr, protobuf, x/crypto
and x/sys; still static, `CGO_ENABLED=0`); the default server links no
module outside the standard library. The verifier is its own binary.

## Clouds

Confidential VMs are x86-64 only on all three clouds.

| cloud | hardware | vTPM inside the trust boundary | evidence | status |
|---|---|---|---|---|
| Azure | SEV-SNP: DCasv5/ECasv5, DCadsv5, DCasv6/ECasv6 | yes: the paravisor at VMPL0 hosts it and the SNP report names its attestation key | `azure-sev-snp`: vTPM quote + HCL report | **built and run** (DC2as_v5, westus) |
| AWS | SEV-SNP: m6a, c6a, r6a with `AmdSevSnp=enabled` (us-east-2, eu-west-1); reports signed by a VLEK | no: NitroTPM is the Nitro hypervisor's | `sev-snp`: SNP report with the measurements in REPORT_DATA | **built and run** (c6a.large, us-east-2) |
| Google | SEV-SNP: N2D Confidential VM | no: a Google-managed software vTPM | `sev-snp`, as AWS, VCEK from AMD's KDS | **built and run** (n2d-standard-2, us-central1-a) |
| Azure | TDX: DCesv6/ECesv6 | yes: the paravisor hosts it and the TD quote names its attestation key | `azure-tdx`: vTPM quote + HCL report + TD quote | **built and run** (DC4es_v6 and DC2es_v6, westus; [below](#azure)); ECesv6 not tried |
| Google | TDX: C3 and C4 Confidential VMs | no | `tdx`: TD quote with the measurements in REPORT_DATA | **built and run** (c3-standard-4, us-central1-a; [Intel TDX](#intel-tdx)); C4 not tried |
| AWS | none: Graviton, not a confidential VM | no: NitroTPM is the Nitro hypervisor's | `nitrotpm`: a document signed by AWS over the PCRs and the nonce | **built and run** (c7g.large, us-east-2; [below](#aws-graviton-nitrotpm)) |
| AWS | none: g5, g6, g6e, g7 and g7e with an NVIDIA GPU, not confidential VMs | no: NitroTPM | `nitrotpm`, from the no-OS GPU image | **built and run** (g5.xlarge, g6.xlarge, g6e.xlarge, g7.2xlarge and g7e.2xlarge, us-west-2; [below](#on-awss-gpu-instances)) |
| AWS | none: the no-OS CPU image on Intel, AMD and Graviton, not confidential VMs | no: NitroTPM | `nitrotpm`, from the no-OS CPU image | **built and run** (c7i, c7a and c7g.xlarge, us-west-2; [below](#on-awss-cpu-instances)) |
| Google | SEV without SNP, with an RTX PRO 6000: g4-standard-48 | no: Google's virtual TPM | `google-vtpm`: vTPM quote with Google's certificate, the boot log, the GPU's report | verified, with a signed receipt ([below](#google-cloud-with-an-nvidia-gpu)) |
| Google | the same machine with the no-OS GPU image | no: Google's virtual TPM | `google-vtpm`, with the GPU's session too | on a card, not released ([below](#the-no-os-image-with-a-gpu-in-confidential-mode)) |

Why the report and not the vTPM on AWS and Google: a quote from a vTPM the
hypervisor runs is signed by a key the cloud controls; Google's AK
certificate and AWS's NitroTPM attestation document root it in the
cloud's CA, not in the CPU vendor's. Putting the measurements in
REPORT_DATA keeps the claim the Azure path makes (AMD signs, for this
nonce, over these digests) with one report per request and no TPM at all.
The vTPMs still exist on those VMs; the server does not use them there. It does where there is no such report:
on Graviton, and on Google's machines with a GPU.

On Graviton there is no such report, and the document rooted in AWS's Nitro
CA is what there is ([below](#aws-graviton-nitrotpm)).

Not chosen, for later: Google's launch endorsements (Google signs the expected launch
measurement of its firmware, which would replace pinning an observed one;
it does so for TDX too).

## Intel TDX

Two platforms: `tdx`, for Google Cloud's C3 and C4 Confidential VMs, and
`azure-tdx`, for Azure's DCesv6 and ECesv6 ([below](#azure)). Run and verified
on a c3-standard-4 and on a DC4es_v6 and DC2es_v6 ([Tested](#tested)); C4 and
ECesv6 have not been tried.

**`tdx` needs release 0.8.4 or later, `azure-tdx` the one after it.** In the x86 engine of 0.5.5 to 0.8.3 (the
Qwen3.5 build excepted) a locked instruction straddles two cache lines. Linux
traps that, and a TDX guest cannot switch the trap off to get past it, so the
engine hangs on its first prompt. Seen on the code that followed 0.8.3, which
had the instruction in the same place.

On Google Cloud the shape is `sev-snp`'s. The VM's vTPM is Google's, outside the trust
boundary, so the TD quote carries the nonce and the measurements:

```
Intel SGX root CA ─► PCK Platform CA ─► PCK (this platform, this firmware TCB)
                                         │ signs
                                         ▼
report of Intel's quoting enclave (names its attestation key)
                                         │ signs
                                         ▼
TD quote  (MRTD: Google's guest firmware; RTMR0-3: what booted after it;
           debugging off; REPORT_DATA = SHA-256(nonce) || M)
                                         │
                                         └─ M = 0 ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
```

[Signed receipts](#the-receipt-key) and [the TLS key](#the-tls-key) work as on
`sev-snp`; the measurements are the same events.

**With an NVIDIA GPU in confidential mode** (an H100 in Google's a3-highgpu-1g) the evidence has two makers' words in one: Intel's for the VM, and NVIDIA's for the GPU, in `gpu`.  The GPU signs for the
request and the measurements, and Intel's quote for the request and [the GPU's report](#which-gpu).  So a report can't be put in, exchanged or cut out.  Give the server the GPU's devices
(`--device /dev/nvidiactl --device /dev/nvidia0`), and it does the rest by itself.

- **`tie verify --need-gpu`** fails when the GPU's half isn't there.  Without the option you get a warning, if the build manifest is a GPU container's, for a machine
  whose GPU isn't in confidential mode.  For an engine that takes no other GPU (`nvidia-cc` in the manifest) it fails without the option.
- **A GPU that isn't in confidential mode,** or is in developer mode, gives nothing: the server says so in its log, and its proof is about the VM alone.
- **Which NVIDIA driver asked the GPU isn't shown.**  `--tdx-measurement`, `--rtmr 1=HEX` and `--rtmr 2=HEX` pin the kernel and its command line.  The driver comes from the VM's disk, which nothing here shows unless the
  pinned system checks it, as [our own image](GPU-CC.md#the-image-for-it) does.  A warning says so.
- The same goes for `sev-snp` and Azure's confidential VMs.  On `sev-snp` nothing shows the VM's system at all.  On Azure it takes `--pcr 4=HEX` and `--pcr 7=HEX`, and 4 has the kernel only if that is the file which the firmware starts.

**No machine has given this evidence yet.**  Intel's half and NVIDIA's each came from an H100's machine at Google on December 29, 2026 ([what ran](#tested)), the second under `google-vtpm`.  Together they are
tested with made-up signers in place of both.

### Running it on Google Cloud

The quote comes from the kernel's `tdx_guest` driver through
[configfs-tsm](https://docs.kernel.org/ABI/testing/configfs-tsm-report)
(Linux 6.7 or later): report data goes into an entry's `inblob`, the quote
comes out of `outblob`. Google's Ubuntu 24.04 image (kernel 7.0.0-1022-gcp)
loads the driver by itself; if `modprobe` does not find it on another kernel,
[install](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/attestation)
`linux-modules-extra-gcp`. A container has no `/sys/kernel/config`, and
Docker's AppArmor profile keeps even root from writing to one that is mounted,
so make one entry on the host, give it to the server's user and mount that:

```bash
sudo modprobe tdx_guest
e=/sys/kernel/config/tsm/report/tie
sudo mkdir -p $e && cat $e/provider            # tdx_guest
sudo chown 65532 $e/*                          # the image's user
docker run -d -p 8443:8443 --read-only -v /etc/tie:/etc/tie:ro \
  -v $e:/run/tsm -e TIE_ATTEST_TSM=/run/tsm \
  -e TIE_ATTEST=1 -e TIE_EXACT=1 -e TIE_LISTEN=:8443 \
  -e TIE_TLS_CERT=/etc/tie/tls.crt -e TIE_TLS_KEY=/etc/tie/tls.key -e TIE_API_KEY_FILE=/etc/tie/token ... \
  IMAGE       # built with --attest
```

The entry is gone after a reboot: make it again before the container starts.
Without `TIE_ATTEST_TSM` the server says that it finds no TPM (`auto`) or no
quotes (`tdx`), and stops. Whoever can write to it can ask for a quote over any report data, so
give it only to the server. The server fetches nothing: the quote has its
certificates in it.

### What the check covers

The same on both platforms, except that on Azure REPORT_DATA covers the vTPM's
key ([below](#azure)).

| check | without `--fetch-certs` (offline) | with it |
|---|---|---|
| the quote's signatures, and its certificates up to Intel's root, which go-tdx-guest embeds | yes | yes |
| the quoting enclave is Intel's (`MRSIGNER`, `ISVPRODID`) and not a debug one; the platform's key would certify any enclave its owner runs | yes, against the values Intel publishes | also against Intel's current statement |
| the TDX module is Intel's and not a debug one | yes | also against Intel's current statement |
| the TD's attributes: a TD in debug mode is refused, its host can read its memory, and so is one that can be migrated, whose memory goes to a service TD the host picks | yes | yes |
| nonce and measurements in REPORT_DATA | yes | yes |
| MRTD (`--tdx-measurement`) and the RTMRs (`--rtmr N=HEX`) | when pinned. Not pinned: on Azure MRTD must be [one TIE has seen there](#azures-launch-measurements), on Google Cloud a warning ([for the bare-metal image](#google-clouds-launch-measurements) as on Azure), and a failure if RTMRs are pinned without it; the RTMRs are listed | the same |
| **TCB status**: are the platform's firmware, the TDX module and the quoting enclave up to date | **no**: the line `TCB status NOT checked` says so, as a warning | yes; anything but `UpToDate` fails, and so does no answer from Intel |
| **revocation** of the platform's certificates | **no**, the same warning | yes, against Intel's lists |

A quote does not say whether its platform is up to date. Intel does, in signed
collateral (TCB info, enclave identity, revocation lists) that runs out after
about a month. `--fetch-certs` gets it from Intel's public service
(`api.trustedservices.intel.com`, no account); Intel learns the platform's
model, not the quote. With `--save` it is kept as `collateral.json` beside the
evidence, and `tie offline` and `verify --receipt` use it from there
without a network. The check goes by the dates Intel signed, and the line gives
them: when Intel issued it, and until when it is good. After that day the check
fails. Then either get today's (`--fetch-certs`), or name the day you mean with
`--at YYYY-MM-DD`, say the day the evidence was saved: everything is then
checked as of that day, which is your word and not something the evidence
proves. The time the file says it was fetched is not looked at. Collateral from the server would not be taken: an
older answer that still checks out could hide a newer one.

```bash
tie verify --attest https://HOST:8443 --token "$TOKEN" --manifest BUILD.JSON \
    --insecure-tls --fetch-certs --save DIR [--tdx-measurement HEX [--rtmr N=HEX]]
```

On Google Cloud, unlike `sev-snp`, the hardware records the boot chain: Google measures the
firmware into MRTD and what boots after it (boot loader, kernel) into the
RTMRs. TIE shows them and holds them to values you give; it does not read the
boot event log or say which OS image a value belongs to. The guest OS stays in
the trust base all the same ([Limits](#limits-and-unknowns)).

| register | what the event log of the c3-standard-4 showed in it | seen to change |
|---|---|---|
| MRTD | Google's firmware | with Google's updates |
| RTMR0 | the firmware's settings: secure boot, boot order, the ACPI tables (which describe the machine, so expect another value on another machine type) | no |
| RTMR1 | the disk's partition table, the boot loader (shim, GRUB) | **once, after the first boot**: a new VM enlarges its root partition. Take the value after a reboot; it was the same after the next one |
| RTMR2 | GRUB's commands, the kernel and its command line | no; a kernel update would |
| RTMR3 | nothing (zeros) | no |

A container restart changes none of them.

**MR_OWNER.** On Google Cloud every TD quote also has a field `MR_OWNER`, filled
in by Google and covered by Intel's signature: SHA-384 over the VM's instance
id, project number and zone, as the text
`{"instanceId":N,"numericalProjectId":N,"zone":"ZONE"}`. The verifier prints it, and
`--machine-id PROJECTNUMBER/ZONE/INSTANCEID` compares it, so that you see that
the evidence is from [your own VM](#whose-machine-it-is). Whoever runs a TDX host can have it write any value there, so the verifier
compares it only for the no-OS image, whose firmware and program are checked too; for a container `--machine-id` fails, and
`--machine-secret` shows it. It is a digest: the three cannot be read
from it, but someone who knows them all can recognise the VM in evidence you
publish.

### Azure

Platform `azure-tdx`: the `azure-sev-snp` path with Intel's report in it. Azure
runs its paravisor inside the TD, in front of the guest OS, and the paravisor
holds the vTPM. So the measurements go into PCR 15, and the TD quote vouches
for the key that quotes it:

```
Intel SGX root CA ─► PCK Platform CA ─► PCK ─► Intel's quoting enclave
                                                │ signs
                                                ▼
TD quote        (MRTD: Azure's paravisor; RTMR0-3: zeros; debugging off;
                 REPORT_DATA = SHA-256(runtime data))
                              │ covers
                              ▼
runtime data    (from the paravisor: the vTPM's attestation key HCLAkPub,
                 VM configuration, user data = SHA-256(nonce))
                              │ names
                              ▼
vTPM attestation key ─ signs ─► TPM quote over SHA-256(nonce): PCRs 0-7 and PCR 15
```

**Running it**: the [Azure command](#running-it), unchanged; the server sees
which of the two it is on. The paravisor gives a TD report, which only the
machine it was made on can check, so for every request the server has the Azure
host's quoting enclave sign it: a POST to `http://169.254.169.254/acc/tdquote`,
the VM's metadata address. A container reaches it over Docker's default
network. A server that gets no quote at start stops. The kernel's configfs-tsm
gives none on these VMs.

**Verifying**: as above, with `--fetch-certs` for the TCB status, and with the
vTPM's PCRs to pin as well:

```bash
tie verify --attest https://HOST:8443 --token "$TOKEN" --manifest BUILD.JSON \
    --insecure-tls --fetch-certs --save DIR --attest-platform azure-tdx \
    [--tdx-measurement HEX] [--pcr 4=HEX --pcr 7=HEX]
```

| register | what is in it |
|---|---|
| MRTD | Azure's paravisor: [checked, pinned or not](#azures-launch-measurements) |
| RTMR0-3 | zeros. The boot chain is in the vTPM's PCRs |
| PCRs 0-7 | firmware, boot loader, secure boot. After the VM's first reboot PCR 5, which holds the disk's partition table, had another value, as RTMR1 has on Google Cloud: take it after a reboot; 0-4, 6 and 7 stayed the same |

The runtime data holds the VM's Azure id (`vmUniqueId`) in clear text. The
verifier prints it only when it compares it (`--machine-id`), but whoever gets the evidence can read it, and it
can't be taken out: the hardware's signature covers it. The same goes for
`azure-sev-snp`.  The [bare-metal image's](#the-bare-metal-image) evidence has it a second time, in
the event log.

## AWS Graviton (NitroTPM)

Platform `nitrotpm`. Run and verified on one instance type, a c7g.large
([Tested](#tested)). ARM instances have no confidential-computing hardware, so there is no CPU
vendor to sign anything. What AWS offers on them is NitroTPM: a TPM that the
Nitro hypervisor runs, and that hands out *attestation documents* AWS signs.

**It is a weaker claim than the others here, and not a confidential VM:**

| | `sev-snp`, `azure-sev-snp`, `tdx`, `azure-tdx` | `nitrotpm` |
|---|---|---|
| who signs | AMD's or Intel's hardware | AWS's hypervisor |
| who has to be believed about what was measured | AMD or Intel (and the guest OS) | AWS (and the guest OS) |
| the VM's memory | encrypted against the cloud | not encrypted against AWS |

What a check does show: AWS vouches that an instance's TPM held exactly these
measurements when it was asked with your nonce. That catches a wrong or
changed model, engine or server, and anything between you and the server. It
does not protect against AWS. So the verifier refuses this evidence unless you
ask for it by name, `--attest-platform nitrotpm`, and then still opens with a
warning that says whose word it is.

```
AWS Nitro root ─► AWS's CAs ─► signing certificate (valid three hours)
                              │ signs (ECDSA P-384)
                              ▼
attestation document  (your nonce, the time, the TPM's SHA-384 PCRs)
                              │
                              ├─ PCR 4, 7, 12: what booted
                              └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                         (each ⊕ is SHA-384(PCR || SHA-384(the event's SHA-256 digest)))
```

The document holds only the SHA-384 bank, hence the second hash. The server
extends the SHA-256 bank too, by the rule of the other platforms; the evidence does
not use it.

**What it needs**

- An instance type on [AWS's NitroTPM list](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/enable-nitrotpm-prerequisites.html).
  For Graviton that has M, C and R from the 6th generation on, X8g and later,
  I8g and later, Im4gn, T4g, T9g and G5g, in virtualized sizes. AWS's
  [attestable AMIs](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/attestable-ami.html)
  support `arm64`. Some types have a NitroTPM too small for a document (one is
  [reported for t3](https://github.com/sealzone/nitrotpm#requirements)); the server then stops at start and says
  so. T4g has not been tried.
- An AMI registered with UEFI boot and TPM 2.0. AWS publishes no Linux AMI that
  has it, and it [cannot be added later](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/enable-nitrotpm-support-on-ami.html):
  register a snapshot of a stock image's root volume again.

  ```bash
  aws ec2 register-image --name NAME --architecture arm64 --boot-mode uefi --tpm-support v2.0 \
    --ena-support --virtualization-type hvm --root-device-name /dev/sda1 \
    --block-device-mappings 'DeviceName=/dev/sda1,Ebs={SnapshotId=snap-…}'
  ```
- Linux 6.3 or later, whose `/dev/tpmrm0` carries AWS's command. On an older
  kernel (Amazon Linux 2023 with 6.1) the server goes to `/dev/tpm0` for it: give
  the container that device as well, and `--group-add 0`, its group on Ubuntu.
- `/dev/tpmrm0` open to a group. On a stock Ubuntu image it is root's only;
  installing `tpm2-tools` makes the `tss` group the command below uses.
- The TPM's owner password left empty, as AWS delivers it.

**Running it**: the [Azure command](#running-it), on the arm64 image. On ARM
`TIE_ATTEST_PLATFORM=auto` means `nitrotpm`. On x86-64 it has to be asked for with
`TIE_ATTEST_PLATFORM=nitrotpm`, so that an instance started without
`AmdSevSnp=enabled` by mistake stops instead of quietly giving the weaker evidence. (Without `TIE_ATTEST=1` it's found by itself,
and `tie verify` refuses it until you ask for it.) At start the
server measures, extends the PCR, asks for one document and checks that it holds the
PCR; if any of that fails there is no evidence, and with `TIE_ATTEST=1` no server.

**How the document is asked for**: as AWS's own
[nitro-tpm-attest](https://github.com/aws/NitroTPM-Tools) does it, without
that tool in the image. The server defines a temporary NV index of 5 KB in the TPM
with a random password, writes the request into it, sends vendor command
`0x20000001`, reads the answer and removes the index. A server killed in
between leaves the index behind (`tpm2_nvundefine` removes it).
The index has the attribute `no_da`, so a machine that loses its power doesn't count as somebody
guessing its password. Without it (up to v0.9.1) the TPM locked itself after a few hard stops,
and there was no evidence until the lock ran out, after about a quarter of an hour on a c7i.large. Nothing is lost by it: the password is
random, or empty in the images without an operating system, where nobody else reaches the TPM, and the index is gone after one request.

**Verifying**: as for the others, with the platform named:

```bash
tie verify --attest https://HOST:8443 --token "$TOKEN" --manifest BUILD.JSON --insecure-tls \
    --attest-platform nitrotpm [--pcr 4=HEX --pcr 7=HEX] --save DIR
```

Without `--attest-platform nitrotpm` it fails on that one check, which says why. The checks:

| check | how |
|---|---|
| the document is AWS's | its signing certificate chains to AWS's Nitro root, which is built into the verifier (SHA-256 `641a0321…8f79bb5b`, as [AWS publishes it](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/nitrotpm-attestation-document-validate.html)), and every certificate is valid now (crypto/x509; the root served with the document is not trusted; revocation is not checked, as AWS says to). The signature is COSE_Sign1 with ES384 and nothing else (crypto/ecdsa) |
| it is a NitroTPM's | a Nitro Enclave's document, which the same root signs, is refused |
| it is fresh | it holds the nonce |
| the measurements | the events replayed from the base give the signed PCR, one of 8 to 15, which software cannot reset |
| what runs, the TLS key | as for the others |
| the boot chain | `--pcr N=HEX` pins a SHA-384 PCR: 4 (what the firmware booted), 7 (secure boot), 12 (the kernel command line of a unified kernel image; zero on Ubuntu, where it pins nothing). Read them on an instance you trust with `tpm2_pcrread sha384:4,7`; they were the same after a reboot, and a new kernel or boot loader changes PCR 4. A warning names those of 4, 7, 8, 9, 12 and 13 that have something in them and no pin: with GRUB the kernel is in 9 and its command line in 8, not in 4 |

`--attest-platform P` (repeatable) names the platforms you accept, and no
other passes then: `azure-sev-snp`, `sev-snp`, `azure-tdx`, `tdx`, `nitrotpm`, `google-vtpm`.
Without it all but the last two pass. `--snp-measurement`, `--tdx-measurement` and `--rtmr`
fail on `nitrotpm` evidence, which has nothing to hold them to.

**Receipts** are signed and checked as on the other platforms. AWS's signing
certificates are valid for three hours, so `--receipt` checks them as of the time in the document
and says so (it needs `--attest-platform nitrotpm` too). That time is AWS's, signed with the rest. `tie offline` goes by
the clock; for saved evidence give it `--at TIME`.

**What it does not show**, besides the [limits](#limits-and-unknowns) of every
container: root on the instance can measure what it likes, and so can anyone
with an AWS account on an instance of their own. The document names the
instance (`module_id`, shown by the verifier); `--machine-id` compares it with the one you started.

## Google Cloud with an NVIDIA GPU

Platform `google-vtpm`, for a g4-standard-48 Confidential VM: an RTX PRO 6000 in
confidential mode, on a machine whose memory AMD SEV encrypts. SEV, unlike SEV-SNP, signs nothing.
**Run on such a VM on December 23, 2026: the evidence and a signed receipt verified on another machine** ([Tested](#tested)).

**The claim: Google says that this VM booted this, and NVIDIA says that this GPU is genuine.**
No CPU vendor signs, so it does not protect against Google. It has the rank of
[`nitrotpm`](#aws-graviton-nitrotpm), and like that one the verifier refuses it unless you ask for it by name.

> **Privacy, before you switch it on.** Google's certificate for the VM's key names your Google Cloud
> project (id and number) and the VM (name, id and zone) in clear text. It is part of the
> evidence, and Google's signature covers it, so it cannot be cut out. Everyone who may ask the
> server for evidence, or to whom you give a saved one, can read them. The server prints them at its start.

**Evidence of a server up to v0.9.3 fails here** from v0.9.4's `tie` on: Google's TPM hadn't signed [which GPU's report](#which-gpu) it was, so nobody can tell it from one that
somebody put in.  Update the server.  And a `tie` up to v0.9.3 refuses a newer server's.

**It does not say that the GPU computed the answers.** What says so is the digest of the measured
engine, with the boot values pinned: `tie-gpu-cc` runs the model on the GPU only ([GPU-CC.md](GPU-CC.md#the-server-on-this-engine)), and no release has it yet. What each check proves, and what it leaves
open, is [there too](GPU-CC.md#checking-the-evidence-step-by-step).

```
Google's EK/AK root ─► intermediate ─► certificate of the VM's attestation key
                                          │ signs (ECDSA P-256)
                                          ▼
TPM quote  (the nonce and the GPU's report; PCRs 0-9, 11-15)
   ├─ PCR 0: the firmware, and in the boot log its word that memory encryption is on
   ├─ PCR 4, 7, 8, 9: what booted
   └─ PCR 15 = base ⊕ engine ⊕ server ⊕ manifest ⊕ model ⊕ tls ⊕ receipt
                                          │ replayed, hashed with the nonce
                                          ▼
GPU report  (signed by the GPU, certified by NVIDIA)
```

**Running it.** `TIE_ATTEST_PLATFORM=google-vtpm`; `auto` never chooses it. The server needs
the TPM (`/dev/tpmrm0`), the GPU (`/dev/nvidiactl`, `/dev/nvidia0`), and the firmware's boot log,
which only root and its group may read:

```bash
docker run … -e TIE_API_KEY -e TIE_ATTEST=1 -e TIE_ATTEST_PLATFORM=google-vtpm \
  --device /dev/tpmrm0 --group-add "$(stat -c %g /dev/tpmrm0)" \
  --device /dev/nvidiactl --device /dev/nvidia0 \
  -v /sys/kernel/security/tpm0:/boot-log:ro -e TIE_ATTEST_EVENT_LOG=/boot-log/binary_bios_measurements \
  --group-add "$(stat -c %g /sys/kernel/security/tpm0/binary_bios_measurements)"
```

The log goes to a place of its own because a container's `/sys` has no such directory, and Docker can't make one there.

**Now and then Google's certificate is missing after a restart of the VM.**  The server waits a minute for it.  With `TIE_ATTEST=1` it ends then and says why, and our
[Linux image](GPU-CC.md#the-image-for-it) turns the machine off.  On December 30 and 31, 2026 that was so after 2 of 16 restarts of that image on a g4-standard-48, and in one
of them the certificate wasn't there after almost four minutes either.  After the other 14 it was there at once, so stop the VM and start it again.

On Google's Ubuntu 24.04 image the TPM is root's alone (mode 0600, no group), and the server then says "permission
denied". Give it to a group first: `sudo chgrp docker /dev/tpmrm0 && sudo chmod 660 /dev/tpmrm0`, after every start of the VM.

At start it measures, makes Google's key in the TPM from the template that Google keeps there, gets the
certificates above it from the address in the certificate (Google's storage, plain HTTP; nothing is taken on
trust), and has the GPU sign once.

Google's key counts each start after a hard stop as a wrong password, and after three the TPM signs nothing
for up to 17 minutes. The key's template says so, and another template would make another key. So the server ends such a
lock at its start, as anybody may who has the TPM. If you have set a password for that (`tpm2_changeauth -c lockout`),
it doesn't try, and says why it doesn't start; `tpm2_dictionarylockout --clear-lockout --auth=PASSWORD` ends the lock.

It does not start if

- the boot log is missing, says "none" for memory encryption, or is not this start's;
- the key is not the one Google's certificate is for;
- there is not exactly one NVIDIA GPU, or it is not in confidential mode for production, or developer mode is on, by
  the word of NVIDIA's driver.

Every request for evidence has the GPU sign anew. If the GPU cannot, NVIDIA's driver ends
confidential mode for it until the next boot, so give the token only to clients you trust with that.

**Verifying**, with the platform named:

```bash
tie verify --attest https://HOST:8443 --token "$TOKEN" --manifest BUILD.JSON --insecure-tls \
    --attest-platform google-vtpm [--pcr 4=HEX --pcr 7=HEX --pcr 8=HEX --pcr 9=HEX] --save DIR
```

| check | how |
|---|---|
| the key is a VM's of Google's | its certificate chains to Google's root `EK/AK CA Root`, which is built into the verifier and pinned by its SHA-256 (`594759594b9b61524f6c8ef668f7177f7b9066bc0674f2f49fe9e052be78beb2`). It must be for a key that signs, and name a Compute Engine VM in production. Google's documentation prints no fingerprint that we found; the certificate is in Google's [go-tpm-tools](https://github.com/google/go-tpm-tools/tree/main/server/ca-certs) and at the address that its intermediates name, the same in both. Revocation is not checked |
| the quote | signed by that key, over the nonce and [the GPU's report](#which-gpu), covering PCRs 0-9 and 11-15. Not 10, which Linux extends as it runs |
| the VM's memory is encrypted | the boot log replays to the quoted PCR 0, and Google's entry in it names AMD SEV (or SEV-ES, SEV-SNP, TDX). Only an entry from before the firmware's separator counts: any program with full rights can extend PCR 0 later. **Evidence without the log, or whose log says "none", fails.** The certificate says nothing about it |
| the GPU | its report must be there and pass, for this nonce and these measurements ([NVIDIA GPU reports](#nvidia-gpu-reports)) |
| what runs, the TLS key | as for the others |
| the boot chain | `--pcr`. With an image that GRUB starts, as Ubuntu's: 4, 7, 8 and 9. Without them a warning says that nothing covers what booted, nor the NVIDIA driver that checked the GPU. Secure Boot (by the firmware's own entry) and the kernel's command line are shown from the log, where it replays |

What a stock image leaves open, and what an image has to do about it, is in [GPU-CC.md](GPU-CC.md#the-image-for-it).

## NVIDIA GPU reports

An NVIDIA data center GPU can sign a report of its own: measurements of its
firmware and settings, for a nonce, by a key NVIDIA certified for that chip.
`tie` checks one. A server asks its GPU for one, if that is in confidential mode, on [Intel TDX](#intel-tdx), AMD SEV-SNP, Azure's
confidential VMs and `google-vtpm` ([above](#google-cloud-with-an-nvidia-gpu)), through NVIDIA's kernel driver with no library of NVIDIA's
(`server/internal/nvgpu`).

```sh
tie gpu --report FILE --nonce HEX
```

FILE is `{"report", "chain", "nonce"}` (the report in base64, the certificates as
PEM), or the list NVIDIA's own tools write.

| check | how |
|---|---|
| the key is a GPU's | the certificates chain to NVIDIA's device root, which is built into `tie` (crypto/x509). The chip's own certificate, issued by NVIDIA, must name a GPU: NVIDIA's switches have the same root and send the same kind of report |
| the report is signed by that key | ECDSA P-384 with SHA-384 over the request and the response (crypto/ecdsa) |
| the report is for this nonce | the request in the signed bytes carries it |
| the firmware | the report's firmware digest is one the key's certificate names |

**With what NVIDIA publishes**, three more checks. `--fetch-certs` gets it from
NVIDIA, for `tie gpu`, `verify` and `offline` alike (and `tie verify`). Without it nothing goes over the
network, and two warnings say what was not compared.

| check | how |
|---|---|
| the firmware is NVIDIA's, and not an old one | NVIDIA publishes a file of reference values for each driver and each VBIOS. Both have to be there, name this driver, VBIOS and chip, and be signed by NVIDIA (ECDSA P-384 over the canonical XML; the root is built in). Every value that they give has to be the report's. They do not give all: on our RTX PRO 6000 41 of 64 |
| its security version | where the files ask for a least one, the report's is not below it |
| nothing is revoked | NVIDIA's signed answer (OCSP) for each certificate of the GPU and of the two files. Not for the roots, and not for the certificate that the GPU makes for its signing key at each start, which NVIDIA does not know |

NVIDIA's answers on revocation hold for a day. `verify --save DIR` keeps all of it in `nvidia.json` beside the
evidence, `tie gpu --fetch-certs --save FILE` in a file of its own. So one machine with a network can get it, and another
without can check: with `--nvidia-collateral FILE`, or with the file beside saved evidence, and after that day with `--at`.
NVIDIA sees which driver and VBIOS you ask about, and the serial numbers of the GPU's certificates.

What the check does **not** show, and says in its output:

- That confidential mode is on.
- Which machine the GPU is in, or that it computed any answer.

Evidence has a place for such a report (`gpu`). There the GPU's nonce must be
SHA-256 of `"TIE GPU nonce v1\0"`, SHA-256(nonce) and the measurements replayed
from zero, which include the TLS and receipt keys. So a report made for another
request, or for a server that measured something else, fails.

<a id="which-gpu"></a>**Whose GPU it is.**  All that the GPU signs is in the evidence, for everybody to read.  So the owner of any genuine GPU can have it sign the same.  What the machine itself has signed says which report is
its own: where SHA-256(nonce) stands without a GPU, in REPORT_DATA on `tdx` and `sev-snp` and in the TPM's quote on Azure and `google-vtpm`, stands

```
SHA-256( "TIE evidence with a GPU v1" 0x00 | SHA-256(nonce) | D )
D = SHA-256( "TIE GPU report v1" 0x00 | the report | its certificates | the session, each with its length in 8 bytes before it )
```

The server asks the GPU first, then has this signed.  A report put in, exchanged or cut out fails, also in saved evidence.  SHA-256(nonce) alone says that the server had no GPU to ask, or none in confidential mode.
`nitrotpm` has no place for a report: a document of AWS's holds the nonce as it was sent.  The no-OS image does it [another way](#the-no-os-image-with-a-gpu-in-confidential-mode): it measures its session with the GPU, and the
report has to be signed by the key that opened it.

**Is it the GPU that computes?**  Shown: the measured server had this report from the driver of the machine that signed.  The server takes a report, and the engine starts, only if there is exactly one NVIDIA GPU, and both reach it through that
driver.  `tie-gpu-cc` asks the GPU for a report of its own before it loads the model.  Not shown: that the driver is NVIDIA's own, but for what [you pin](#intel-tdx); and nothing in the evidence ties the report to the keys of the
channels that the engine uses.  In the no-OS image that tie is there, as it opens the session itself.  Nothing here says that an answer is right: [the replay](RECEIPTS.md#replaying) does.

Tested with NVIDIA's published samples (an H100, a Blackwell GB100, and a switch,
which is refused), with a made-up GPU inside recorded evidence, and on a real card:

- An RTX PRO 6000 Blackwell in confidential mode, on Google Cloud's
  g4-standard-48 Confidential VM (AMD SEV), us-east5-a, driver 595.112.07,
  December 23, 2026. A test program asked the GPU through NVIDIA's kernel driver,
  with no NVIDIA library, and put the report into evidence quoted by the VM's
  vTPM: every check on both passed, and with another nonce they failed. Google's
  [go-nvattest-tools](https://github.com/google/go-nvattest-tools), which does
  compare the measurements with NVIDIA's values and asks about revocation, passed
  the same card. Recording: `testdata/google-g4-gpu.json`, the GPU's report alone.
- That VM's evidence is signed by Google's vTPM key, not by AMD: with SEV, unlike
  SEV-SNP, there is no report from the CPU. The platform for it is
  [`google-vtpm`](#google-cloud-with-an-nvidia-gpu).
- Developer mode was off there, by the driver's word. No field of the report is
  known to say so.
- The engine for a card in confidential mode is in no release yet, so a released server answers there from the
  CPU. The engine ran on December 23, 2026 ([GPU-CC.md](GPU-CC.md#the-engine-on-a-card)).

- The three checks with NVIDIA's files: in software with files, certificates and answers of the test's own, one change at a
  time (`server/internal/nvrim`), and on a driver file that NVIDIA signed. Live on December 23, 2026: that card's recorded report, and
  the evidence that our system image gave on a G4 the same day, passed.

## Limits and unknowns

- **SEV-SNP firmware level**: the verifier holds the chip to [AMD's levels](#amds-firmware-levels) of the day
  its list was made. It learns of a newer hole only with a newer `tie`. On Intel TDX
  `--fetch-certs` asks Intel instead.
- **The server binary** is measured and shown. It is what measured the rest, so
  give `tie verify` its digest from the image you built (`--server-sha256`);
  without it a warning says that it was compared with nothing.
- **Guest OS in the trust base** (container path), as above. Pin PCRs 0-7
  to a known image and keep shell access off for anything stronger.
- **Launch measurement**: Microsoft does not publish the paravisor's
  measurements; the verifier takes [the ones TIE has seen](#azures-launch-measurements),
  and it refuses the next one until you pin it or update `tie verify`. On AWS it depends on AWS's OVMF build (published
  as source) and the vCPU count, so each instance size has its own; Google
  publishes signed endorsements of its firmware's values, not checked
  here. Pin observed values on both, and expect Google's to change: the value
  of an n2d-standard-2 in us-central1-a was another one two weeks later.
- **No boot chain on AWS and Google Cloud**: the `sev-snp` evidence has no
  PCRs; the kernel and OS image are not recorded anywhere a verifier can
  check.
- **`/dev/sev-guest` in the container**: whoever can use the device can
  ask for a report with any REPORT_DATA, as whoever can use the vTPM can
  extend and quote on Azure. Give it only to the server. Microsoft Azure Attestation (MAA) appraises them
  on Microsoft's side; using its token instead is not built.
- **`console-enabled: true`** on Azure CVMs: the serial console reaches the
  guest OS, another path for whoever manages the VM.
- **Two servers with one TPM**: the second one's start extends PCR 15 too, and the first one's
  proof fails from then on. Give each its own PCR (`TIE_ATTEST_PCR`), or the device to one of them.
- **A GPU container's proof covers the GPU only if that is in confidential mode**: otherwise it names the server, the GPU program and the model
  that were loaded, and `tie verify` warns that nothing says anything about the card.
- **PCR 15 is shared with systemd** on recent distributions (machine id at
  boot, file systems at mount): fine before the server starts, but anything
  that extends it later breaks verification until a restart.
  `TIE_ATTEST_PCR` picks another of 8..15.
- **Model file between hash and load**: the server hashes the file, then
  the engine opens it; mount it read-only (the image is read-only already). What is seen of a change: [the model's volume](#what-is-measured-of-a-models-volume).
- **Settings are not measured** (container): the evidence covers files and keys,
  not the environment or the command line the server was started with
  (`TIE_EXACT`, `TIE_ENGINE_ARGS`, `TIE_VERIFY`, ...), and `mode` in it is only what
  the server says. A signed receipt names the settings of its answer. The
  bare-metal image measures its `LLM.CFG`.
- **Per start, not per answer**: the evidence says what the server ran
  and that the connection ends in it, for as long as the connection is
  open. For a record of one answer that can be checked later, ask for a
  [receipt](RECEIPTS.md#signed-receipts) and keep the evidence of that start.
- **The receipt key is in guest memory**: root in the guest can read it
  and sign anything with it, as root can make evidence for files the
  server does not run. Swap or a memory dump of the guest would hold it too.
- **Whose VM it was** (on Google's TDX, see [MR_OWNER](#what-the-check-covers)): the evidence names the hardware, the firmware and
  what the guest says it measured, not who runs the guest. Someone with a
  confidential VM of their own can have any digests and a key of theirs
  covered. Evidence from a third party is worth what you know of the VM. The same
  goes for your own server when others are on the network between you and it: such a VM
  can answer in its place, unless you check [whose machine it is](#whose-machine-it-is)
  or a CA signed the server's certificate for your host name.
- **The no-OS images without HTTPS:** those up to v0.8.9, and the one for a GPU on Google Cloud.  Others on the way can read the chat and the token, and with the token
  use the server. Those images answer no request without the token, so they can't be checked first. An answer that you
  check with its receipt can't be changed, and with `--machine-id` it is your machine's.
  not checked.
- **TPM object slots**: Azure's vTPM has three; the server keeps none
  loaded (the attestation key is persistent).

## The bare metal image

The x86 confidential VM image (`make baremetal-image-x86-cvm`) attests on Azure
(DCasv5 with AMD SEV-SNP, DCesv6 with Intel TDX) the same way as the
server, through the VM's vTPM, which does all the hashing and signing
(`x86/baremetal/platform/attest.asm`; default images do not contain it). The
same image attests on [Google Cloud's Intel TDX](#on-google-clouds-intel-tdx)
too. On Azure:

- **Measured at boot.** Before it leaves boot services, the image asks the
  firmware (`EFI_TCG2_PROTOCOL.HashLogExtendEvent`) to measure into PCR 15,
  in order: `LLM.CFG`, the build manifest `\LICENSES\BUILD.JSON`, and the
  model as loaded. The engine then runs on those bytes: a GGUF file, of which
  it makes its own image, is read whole into memory first, measured, and given
  to it from there, so the disk cannot answer one way for the measurement and
  another for the engine. While it loads, that takes the file's size in memory
  beside the engine's image. Each is an
  `EV_IPL` event named `tie:config`, `tie:manifest`, `tie:model` whose
  SHA-256 is the file's, extended by the server's rule, so PCR 15 replays
  from zero. A missing file is measured as zero bytes and marked absent.
  A model stored in [parts](BAREMETAL.md#models-of-4-gib-and-more) is one
  event with the whole file's SHA-256. `make test-baremetal-measured-x86`
  shows it under QEMU with a software TPM (swtpm): the digest extended for
  a model in three parts, and another digest when the last byte of the last
  part is changed and `MODEL.CRC` is made again to match. Not run on a
  confidential VM, nor with a model of 4 GiB or more.
  `LLM.CFG` holds no token: an `api_key=` line stops the boot (the image prints
  why and does not leave boot services). The bearer token is `TIE_API_KEY` in
  the VM's user data, so the measurement is the same for every deployment
  of a given configuration and the token is not in measured data.
  The firmware itself measures the image (`BOOTX64.EFI`, its Authenticode
  digest) into PCR 4. The image keeps a copy of the TCG event log.
- **Cost.** About 7–8 s for a 643 MB model on DC2as_v5 and 5.3 s on DC4es_v6 (all
  three PCR banks are active; limiting the TPM to SHA-256 made no difference under
  OVMF).
- **Evidence.** `GET /v1/attestation?nonce=HEX` (behind the token) answers
  the server's `tie.attestation/v1` with `"kind":"baremetal"`, events
  `config`, `manifest`, `model`, PCRs 0–7 and 15 quoted by the vTPM's
  attestation key, the HCL report refreshed with the nonce, the AK
  certificate, the manifest and the event log. The nonce is hashed by the
  vTPM (`TPM2_Hash`), giving the server's exact qualifying data and report
  data. The image does not fetch the VCEK; `tie verify --fetch-certs` gets
  it from AMD. On Intel TDX the image has the Azure host's quoting enclave sign the
  TD report in the HCL report, as the server does, and the platform is `azure-tdx`.
- **How often.** The paravisor makes a new HCL report at most every two seconds.
  A request that comes sooner waits for it, and requests are answered one at a
  time, in the order they came. Chats go on meanwhile.
- **Verifying.** `tie verify --attest URL --token T --fetch-certs
  --efi BOOTX64.EFI [--manifest BUILD.JSON] [--config LLM.CFG]`: the
  server's checks (AMD chain, HCL report bound to the AK, quote, nonce,
  manifest and model; on Intel TDX Intel's chain and the TD quote), plus the event log replayed to PCR 4 and PCR 15,
  which the quote must cover, PCR 15's events equal to the served
  measurements, and everything PCR 4 records as booted equal to the
  Authenticode digest of the `BOOTX64.EFI` given (`--image-digest` takes the
  digest instead). Nobody signs the event types in the log, so any digest in
  PCR 4 but the firmware's own marks (boot action, separator) counts as a
  program that booted. PCR 2 holds the drivers the firmware loaded before the
  image, since a driver in the boot options would run first and not show in
  PCR 4. It must be [the value TIE has seen](#the-boot-drivers-on-azure), or the one you
  pin (`--pcr 2=HEX`, from an instance you trust). A warning says when
  `LLM.CFG` was compared with nothing. `--config` refuses an
  `LLM.CFG` with an `api_key=` line (read as `cfg.asm` reads it), since the
  image would not have started with it. Without `--efi` or `--image-digest` a
  warning says that the image was compared with nothing, and more than one
  program in PCR 4 fails.
- **Who answered: ask with a receipt.** The evidence for a nonce shows that a genuine
  confidential VM runs this image and this model. It does not show that your
  chats are answered there. Over HTTPS the key of your connection shows it (next point).
  An image without HTTPS has nothing in that evidence that belongs to your connection: whoever sits
  between you and the VM, the cloud's host included, can read and change
  requests and answers, or answer the chats with another model and pass only
  `/v1/attestation` on to the genuine VM. Every check passes then. A TLS
  proxy in front of the image does not change that: its key is not measured.
  In exact mode, evidence [for a receipt](#evidence-for-a-receipt) closes that gap: it
  shows that this VM gave this answer to this request. Anybody on the way can still
  read both.
- **HTTPS.**  The images have it from v0.9.0 on, at port 8443.  Each
  makes a key at every start, before it leaves boot services.  It
  measures the public half as the last of its measurements: `tie:tls` in PCR 15, or the fourth digest in
  RTMR3.  `tie verify` over https compares that with the key of its own connection.  Somebody in
  between who passes everything on has another key, and fails.  The key says nothing about whose machine it
  is: that is [`--machine-id`](#whose-machine-it-is).  Evidence that names such a key fails over plain HTTP.
  [What this HTTPS holds and what it doesn't](SECURITY.md#https-in-the-image).
- **Not covered.** The token from the VM's user data (read after boot) and
  anything the host writes later are not measured; nor are the other user
  data lines (`TIE_ALLOW_UNPROTECTED_MEMORY`, `TIE_TCP_PEER_CONNS`,
  `TIE_ALLOW_UNPROTECTED_TCP`, `TIE_WATCHDOG`, `TIE_ATTEST_OPEN`, `TIE_PROMPT_CACHE`), so a changed value doesn't show in
  `tie verify`. `TIE_PROMPT_CACHE` can only be stricter than `prompt_cache=` in `LLM.CFG`, which is measured. The token decides who may call the API, not
  which engine, model or configuration answers; the host that supplies the
  user data could read it anyway. The launch measurement is the paravisor's and checked
  [as for the server](#azures-launch-measurements).
- **Running it.** `TIE_CVM=1` in the Azure rig (`scripts/baremetal/azure/`,
  [BAREMETAL.md](BAREMETAL.md#azure-scripts-scriptsbaremetalazure)).

### Evidence for a receipt

A container signs its receipts with a key that it measured. The image has no key. The
hardware signs for the one receipt instead:

```
GET /v1/attestation?nonce=HEX&receipt=HEX      the SHA-256 of the receipt, from { to }, as it was sent

B = SHA-256( "TIE receipt v1" 0x00 | SHA-256(nonce) | SHA-256(receipt) )
```

- **Where B goes.** In the place of SHA-256(nonce): on Azure into the vTPM's quote, on
  Google Cloud's TDX into the first half of REPORT_DATA, on AWS into the document's nonce. On Azure the HCL report's user data
  stays SHA-256(nonce). The evidence says `"receipt":"HEX"` behind the nonce.
- **Only for its own.** The image keeps the SHA-256 of the last 1,024 receipts it
  wrote since it started, and asks the hardware for nothing else: any other is a 404,
  `unknown_receipt`. So ask while it runs, and before 1,024 more. After that the check
  works offline from what `--save` kept.
- **Never one for the other.** A nonce has at most 64 bytes, and B is a hash of 79, so no
  nonce gives a receipt's B. The image, the server and `tie verify` all refuse a longer nonce, and
  `tie verify` takes evidence for a receipt only for that receipt.
- **In turn.** Such a request waits in the same line as every other one for evidence.
- **It gives no secrecy.** That is what HTTPS is for. In an image without it the answer travels in clear text.

How to use it: [RECEIPTS.md](RECEIPTS.md#receipts-of-the-no-os-image).

### On AWS's GPU instances

The no-OS GPU image ([gpu/README.md](../gpu/README.md#the-bare-metal-gpu-image-bm_gpu)) attests with NitroTPM on EC2's g5
(A10G), g6 (L4), g6e (L40S), g7 (RTX PRO 4500 Blackwell) and g7e (RTX PRO 6000 Blackwell).  It ran on all five ([Tested](#tested)).  Only our own code and
NVIDIA's firmware start there: no operating system and no NVIDIA driver (`x86/baremetal/platform/nitro.asm`).

**Step by step**, from the start to the replay on a CPU: [ATTESTED-GPU.md](ATTESTED-GPU.md).

**What it shows.**  AWS vouches that the instance started this image, with this model, these settings and this GPU firmware.  With a receipt, that it gave
this answer to this request.

**What it does not show:**

- **Nothing about the GPU.**  These cards have no confidential mode on AWS and sign nothing.  Nobody vouches that the card is genuine.
- **Nothing is hidden from AWS.**  The instance's memory and the GPU's are not encrypted against it.
- **Up to v0.8.9 nothing is secret on the way.**  Those images have no HTTPS, so anybody between you and the machine can read the chat and the token, and use the server with it.  Changing an answer shows, with a
  receipt.  From v0.9.0 on they [have it](#on-aws-with-https).
- The user data is not measured, neither its token nor its settings (`TIE_WATCHDOG` and the others), as [above](#the-bare-metal-image): `tie verify` doesn't show them.  An `api_key=` in `LLM.CFG` is, so somebody who has your evidence
  could try out a weak one.  Give the token in the user data.

It is the weaker claim of [NitroTPM](#aws-graviton-nitrotpm), so `tie verify` takes it only with `--attest-platform nitrotpm`.

| in the document | what it is | the check |
|---|---|---|
| PCR 4 | the programs that the firmware started, by Authenticode SHA-384 | the event log replays to it, and everything that ran is the `BOOTX64.EFI` given (`--efi`, or `--image-digest` with the SHA-384) |
| PCR 15 | `LLM.CFG`, the build manifest, the model and `GSP.DAT`, in this order, from zero | the events served replay to it; the manifest, the model and the GPU firmware are compared with `--manifest`, the settings with `--config` |
| PCR 2 | drivers that the firmware loaded before the image | shown; pin it with `--pcr 2=HEX` |
| nonce | SHA-256(nonce), or B [for a receipt](#evidence-for-a-receipt) | compared; never your own bytes |

- **Measured from memory.**  The image hashes the bytes that it then uses.  PCR 15 becomes SHA-384(PCR || SHA-384(the file's SHA-256)), the
  rule of the [server](#aws-graviton-nitrotpm).
- **Measured before anything looks at the model.**  The image reads the model with its own disk driver, after the firmware's services have ended
  (`x86/baremetal/platform/late.asm`).  It compares the model with its check file, hashes it, and extends PCR 15 itself (`TPM2_PCR_Event`).  Only then does it look into the
  file, start the network and touch the GPU.  So a model file made to break the image can't write the measurement of another one.  If PCR 15 isn't zero before,
  or the TPM refuses one of the events, there's no evidence, and `/v1/attestation` is a 404.  The firmware's event log doesn't have these events.  The evidence lists them, and `tie verify`
  replays them to PCR 15.  Read before that are the volume's FAT32, `LLM.CFG`, the build manifest, `MODEL.CRC` and `GSP.DAT`.
- **The disk may change while the image reads.**  It doesn't have to be trusted: a byte that the image reads twice counts as it was the second time, or stops the
  machine.
- **What the evidence can't show**: that nobody changed the machine's memory afterwards.  The hypervisor can, and so can the disk's controller, the network card and the
  GPU, since instances have no IOMMU for the image to hold them off with.  At AWS the first three are Nitro, and Nitro also signs the evidence.  So you trust AWS here, not the
  account that runs the instance.
- **The AMI needs a TPM**: `register-image` with `--tpm-support v2.0`.  It can't be added to an AMI that exists.  Without it, and
  outside AWS, the image measures nothing, and `/v1/attestation` is a 404.
- **Receipts need exact mode**: `TIE_EXACT=1` in the user data.
- **A request for evidence holds up the others** while NitroTPM answers, about 0.1 s.
- **The document names your instance** (`module_id`), and AWS's signature covers that.  Whoever gets the evidence can read it.

```bash
tie verify --attest https://HOST:8443 --insecure-tls --token "$TOKEN" --attest-platform nitrotpm \
    --efi BOOTX64.EFI --config LLM.CFG --manifest BUILD.JSON [--receipt answer.json --request request.json]
```

**One file instead of three.**  A build writes `IMAGE.img.expect.json` beside the image: the boot file's Authenticode SHA-384 (and its SHA-256, which Azure's vTPM needs), `LLM.CFG` and
`BUILD.JSON`.  `--expect IMAGE.img.expect.json` compares all three, just as `--efi`, `--config` and `--manifest` do, and can't be given together with them.
Take the file from whoever built the image, not from the server you check.  `tie expect --efi BOOTX64.EFI --config LLM.CFG --manifest BUILD.JSON`
prints one for the files of an image.  There is none for an image with its token in `LLM.CFG`.

**Tested** with `make test-baremetal-nitro-x86`: the platform of the GPU image with a test engine in place of the GPU's, a software TPM that answers
AWS's command, and a test root in place of AWS's.  Evidence and receipts pass.  A changed image, model, GPU firmware or `LLM.CFG` starts and
serves, and fails exactly its own check.  A TPM that refuses an event, answers in another form, or has something in PCR 15 already leaves the start without evidence.  What ran on AWS is [below](#tested).

### On AWS's CPU instances

The no-OS image for CPUs attests with NitroTPM as [the GPU image](#on-awss-gpu-instances) does: the same evidence, the same
`tie verify`, the same receipts.  It ran on a c7i.xlarge (Intel), a c7a.xlarge
(AMD) and a c7g.xlarge (Graviton3) ([Tested](#tested)).  The image is the ordinary one of a release, not the one for confidential VMs.

**AWS vouches** that the instance started this image, with this model and these settings.  With a receipt, that it gave this
answer to this request.

**Nobody vouches for more than that:**

- **No chip maker signs.**  Neither Intel, AMD nor Arm has a part in it.  If AWS lies, or somebody has AWS's hypervisor in his hands, the evidence is worth nothing.
- **Nothing is hidden from AWS.**  The instance's memory is not encrypted against it.  Where that matters, use a confidential VM: there AMD or Intel signs.
- **Up to v0.8.9 nothing is secret on the way.**  Those images have no HTTPS, so anybody between you and the machine can read the chat and the token.  Changing an answer shows, with a receipt.  From v0.9.0 on they [have it](#on-aws-with-https).
- The user data is not measured, neither its token nor its settings (`TIE_WATCHDOG` and the others): `tie verify` doesn't show them.

`tie verify` takes it only with `--attest-platform nitrotpm`, and says whose word it is.

| in the document | what it is | the check |
|---|---|---|
| PCR 4 | the programs that the firmware started, by Authenticode SHA-384 | the event log replays to it, and everything that ran is the boot file given (`BOOTX64.EFI`, on Graviton `BOOTAA64.EFI`) |
| PCR 15 | `LLM.CFG`, the build manifest and the model, in this order, from zero | the events served replay to it, and each is compared with what you give |
| PCR 2 | drivers that the firmware loaded before the image | shown; pin it with `--pcr 2=HEX` |
| nonce | SHA-256(nonce), or B [for a receipt](#evidence-for-a-receipt) | compared; never your own bytes |

```bash
tie verify --attest https://HOST:8443 --insecure-tls --token "$TOKEN" --attest-platform nitrotpm --expect IMAGE.img.expect.json \
    [--receipt answer.json --request request.json]
```

Why `--insecure-tls` is right here: [below](#on-aws-with-https).  An image without HTTPS answers at `http://HOST:8080`.

`tie build ... --form raw` writes `IMAGE.img.expect.json` beside the image.  Take it from whoever built the image, not from
the server you check.

- **The AMI needs a TPM**: `register-image` with `--tpm-support v2.0`.  `publish-aws.sh` and the import image do that now.  An AMI that exists
  can't get one, so those of earlier releases give no evidence.  An AMI with a TPM starts only on
  [AWS's list of instance types](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/enable-nitrotpm-prerequisites.html), and not on Outposts, in Local Zones or
  in Wavelength Zones.  `TPM_SUPPORT=none` makes one without.
- **Memory at the start.**  The image reads the model whole into memory, hashes it, and gives it to the engine from there.  So the disk can't
  show one model to the hash and another to the engine.  While a GGUF file loads, that takes the file's size beside the engine's own copy.  If there
  is no room for both, the image starts as it did before and says on the console that this start gives no evidence.
- **Receipts need exact mode**: `engine_args=--exact` in `LLM.CFG`.  The x86-64 images have it.  The ARM64 images start in fast mode, so build one with
  `EXTRA_CFG="engine_args=--exact"`.
- **Outside AWS, and without a TPM,** the image measures nothing, and `/v1/attestation` is a 404.
- A request for evidence holds up the others while NitroTPM answers, and the document names your instance, as on the GPU instances.

The code is `x86/baremetal/platform/nitro.asm`, shared with the GPU image, and `aarch64/baremetal/platform/nitro.s`.

**Tested** with `make test-baremetal-nitro-x86` and `make test-baremetal-nitro-a64`, under QEMU, with a software TPM that answers AWS's command and a test
root in place of AWS's.  QEMU's ARM machine has no TPM with the registers of AWS's, so there the driver talks to a test program through a page of
memory.  A changed image, model or `LLM.CFG` starts and serves, and fails exactly its own check.  What ran on AWS is [below](#tested).

### On AWS with HTTPS

The images have it from v0.9.0 on, a GPU's and the CPU's, x86-64 and ARM64, at port 8443.  Nothing else answers there or at 8080.  `TIE_NOOS_HTTPS=0` builds one without.

- **The key is the last event in PCR 15**, `tls`, after the model, the GPU's firmware and a second model file.  (With [a GPU in confidential mode](#the-no-os-image-with-a-gpu-in-confidential-mode) the GPU's session follows it.)  AWS signs that with the rest.  `tie verify` over https
  holds it to the key of its own connection.
- **Give `--machine-id`.**  Somebody with an instance of the same image has evidence that is as good, for a key of theirs.  `tie start` gives it.
- **AWS is still trusted.**  The key is in the instance's memory, which isn't encrypted against AWS.  HTTPS keeps others on the way out, not AWS.
- **Without a TPM, or outside AWS,** the image serves HTTPS too, and nothing vouches for its key: `/v1/attestation` is a 404, and `tie verify` fails.

```bash
tie verify --attest https://HOST:8443 --insecure-tls --token "" --attest-platform nitrotpm \
    --expect IMAGE.img.expect.json --machine-id i-… --save proof
```

`--insecure-tls` because no CA signed the certificate: the evidence names its key.  When everything passes, `proof/server.crt` is the certificate, [for other programs](START.md#using-the-server).  Without `--machine-id` it isn't written.

**Tested** with `make test-baremetal-tls-nitro-x86` and `test-baremetal-tls-nitro-a64`: the tests of the images without HTTPS, over HTTPS, with somebody in between who passes the evidence on.  The GPU's images with Qwen3-4B also ran on a g6.xlarge and a g5.xlarge, and the CPU's with Qwen3-0.6B on a c7i.large, a c6g.large, a c7g.large and a c8g.large, on December 27, 2026
([what was tried](../shared/tls/REVIEW.md#what-has-run)).

### On Google Cloud's Intel TDX

Run on a c3-standard-4 ([what was seen](BAREMETAL-X86.md#on-a-c3-standard-4)). There
is no vTPM in it. The CPU keeps the registers, and Intel signs
them with the quote:

| register | what is in it | the check |
|---|---|---|
| MRTD | Google's firmware | [pinned, or one TIE has seen](#google-clouds-launch-measurements), or it fails |
| RTMR0 | the firmware's settings and the machine's ACPI tables, which the host writes | shown; pin it with `--rtmr 0=HEX` |
| RTMR1 | every driver and program the firmware ran, by Authenticode SHA-384, and the partition table | the event log replays to it, and everything in it that ran is the `BOOTX64.EFI` given (`--efi`, or `--image-digest` with the SHA-384) |
| RTMR3 | `LLM.CFG`, the build manifest and the model, extended by the image in this order | the events served replay to it |
| REPORT_DATA | SHA-256 of the nonce, then the same three replayed from zero | both compared |

- **RTMR3.** An extend takes 48 bytes: the file's SHA-256, then 16 zero bytes. The
  register becomes SHA-384(register || those 48 bytes), starting from zeros.
- **The event log** is only the server's word. What counts as harmless in RTMR1 is
  an event whose digest is that of the firmware's own marks or of a
  well-formed partition table. Any other digest counts as a program that ran,
  whatever the log calls it. Drivers are in the same register, so there is no
  second one to pin.
- **Asking for it.** `GET /v1/attestation?nonce=HEX`, as on Azure. Google's quoting
  service took about 0.1 s: the request waits, chats go on, and other
  requests wait their turn, in the order they came. No quote within 60 seconds is a 500; a request
  made while the host still holds an earlier one gets a 503.
- **Verifying.** As above, without `--fetch-certs` (the quote has its certificates
  in it), or with it for [Intel's word on the platform](#what-the-check-covers).
- **Who answered**: the same as on Azure. Ask for evidence [for a receipt](#evidence-for-a-receipt).

### The no-OS image with a GPU in confidential mode

**Run on a card on December 25, 2026, without HTTPS, and not released.**  With NVIDIA's firmware 595.112.07 its evidence passed every check, with 610.57.04 [all but one](GPU-CC.md#the-one-check-that-fails).  **With HTTPS it has run on a simulated card only.**  How to start it and check it, step by step: [CONFIDENTIAL-GPU.md](CONFIDENTIAL-GPU.md).  For Google's g4-standard-48, a Confidential VM with an RTX PRO 6000.  Only our own code
and the GPU's firmware run there: no operating system, and none of NVIDIA's code on the CPU (`x86/baremetal/platform/google.asm`).

**Google vouches** that the VM started this image, with this model, these settings and this GPU firmware.  **NVIDIA vouches** that the GPU is genuine.  The evidence also shows that this GPU has the other end
of this start's encrypted session.  With a receipt, that the image gave this answer to this request.  No CPU vendor signs, so
it doesn't protect against Google: [what a hostile host could swap](GPU-CC.md#the-evidence-of-this-image).

| in the evidence | what it is | the check |
|---|---|---|
| the TPM's key | Google's certificate for it names the project and the VM in clear text | it leads to Google's root; `--machine-id PROJECTNUMBER/ZONE/INSTANCEID` compares the VM |
| PCR 0 | Google's firmware | the boot log replays to it and says that the VM's memory is encrypted |
| PCR 4 | the programs that the firmware started, by Authenticode SHA-256 | the boot log replays to it, and everything that ran is the `BOOTX64.EFI` given |
| PCR 15 | `LLM.CFG`, the build manifest, the model, `GSP.DAT`, the key of the image's HTTPS and the GPU's session, in this order, from zero | the events served replay to it; the files are compared with yours, and the key with the one of the connection |
| `gpu.session` | what the GPU signed when this start opened its session | its SHA-256 is the last event, and the key that signed the report signed it |
| `gpu.report` | the GPU's report, for SHA-256("TIE GPU nonce v1", 0, N, PCR 15) | [as every report of a GPU's](#nvidia-gpu-reports) |
| the quote's nonce | N: SHA-256(nonce), or B [for a receipt](#evidence-for-a-receipt) | compared |

```bash
tie verify --attest https://HOST:8443 --insecure-tls --token "" --attest-platform google-vtpm --fetch-certs \
    --expect IMAGE.img.expect.json --machine-id PROJECTNUMBER/ZONE/INSTANCEID --save proof
```

- **`--fetch-certs` is needed**: the image doesn't fetch the certificates between its key and Google's root, so `tie` gets them from Google.  It also gets NVIDIA's reference values for the GPU's report.
- **The order in PCR 15.**  The files come first, a second model file (`ple`) after the GPU's firmware if there is one, then `tls`, then `gpu`.  The key is made and measured before the image leaves the firmware's
  services, and the GPU's session exists only later, so it is the last.  `tie verify` takes `tls` in that one place and nowhere else.  The GPU's report covers PCR 15 too, so it is for this key as well.
- **`--insecure-tls`** because no CA signed the certificate: the evidence names its key.  An image built with `TIE_NOOS_HTTPS=0` has no such event and answers at `http://HOST:8080`, and `tie verify` over https fails on it.
- **Give `--machine-id`.**  Somebody with a VM of the same image has evidence that is as good, for a key of theirs.  `tie start` gives it.
- **Google is still trusted,** with the key too: [what a hostile host could do](GPU-CC.md#the-evidence-of-this-image).
- A request for evidence holds up the others while the GPU and the TPM sign.
- If the GPU once doesn't answer a request for its report, there is no more evidence until the image starts again.  Chats go on.
- Anywhere but on Google Cloud, and without a virtual TPM, the image measures nothing, and `/v1/attestation` is a 404.

**Tested** with `make test-gpu-gb20x-cc`, under QEMU, over HTTPS: a simulated GPU, the TCG's reference TPM, and test certificates in place of Google's and NVIDIA's.  Evidence for a nonce and for a receipt passes.  `TestGoogleImage`
mixes parts of two starts, two GPUs and two VMs, and each fails on its own line.  `TestGPUSessionOfACard` checks the GPU's half of the evidence from a real card, and nine changes to it.

## Tested

- A container that nobody told anything about attesting, on December 29, 2026, with a small test model, checked with `tie verify` from another
  machine. On an Azure DC2as_v5 (AMD SEV-SNP) and, with a NitroTPM, on an AWS c7a.large (x86-64) and c7g.large (ARM64), the server found the
  proof itself and `tie verify` said `verified`. Without the TPM's device it said NO PROOF and `tie verify` exited with 1. With another model
  file than the image's the server didn't start, and with `TIE_VERIFY=0` it did and `tie verify` failed on the model. On an ordinary Azure
  D2as_v7, which has a virtual TPM and is no confidential VM: NO PROOF, with the device too, and its PCR 15 stayed as it was. The
  same on Google Cloud, on an n2d-standard-2 (AMD SEV-SNP) and a c3-standard-4 (Intel TDX). And with v0.9.3 as released, on a c6a.large in us-east-2 (AMD SEV-SNP).
- Google's a3-highgpu-1g (Intel TDX, an H100 in confidential mode, driver 595.112.13), on December 29, 2026, with the server and the `tie` of v0.9.3 and Qwen3-0.6B on the CPU:
  `tdx` verified, and so did `google-vtpm` with the H100's report, NVIDIA's reference values and revocation.  From the saved `google-vtpm` evidence, each of these was refused: one bit
  of the GPU's report, the report of an earlier start, no report, no boot log, a boot log that says "none" for memory encryption, a changed PCR, one bit of the quote.  On the same kind of machine
  without confidential mode the server said NO PROOF, and with `google-vtpm` it didn't start.  Google's TPM has no certificate for its key there.
- Evidence for a receipt, under QEMU only, **not yet on a cloud**: the confidential VM image with the echo engine, on a stand-in
  for Azure's Intel TDX (`make test-baremetal-azure-x86`) and for Google Cloud's (`make test-baremetal-tdx-x86`). A
  receipt, streamed or not, with its request and its text; another request, a changed text, evidence for a nonce given
  for a receipt and the other way round, a receipt the image did not write or has forgotten, nonces of 15, 65 and 79 bytes.
- `make test-attest` (CI job `attest`): measurement and quote against the
  TCG reference TPM: the round trip; a different model than the
  manifest's; a nonce not ours; no platform report; a forged event or PCR
  value; the PCR extended after start; a restart on the same TPM; an
  absent manifest; the Azure user-data index defined on first use; the
  `tls` event: verifies against its own key, fails against another key and
  when the server measured none. The HTTP path over TLS (the server with
  `-tags tpmsim,attest`): the evidence's `tls` event is the key the
  client's connection was made with, another key fails; receipts asked for,
  streamed and not, verify against the evidence and fail against that of
  the server's next start. A reloaded certificate for the measured key is taken, one for
  another key refused. The verifier against evidence recorded on Azure
  (`server/internal/attest/verify/testdata`): it verifies, and a flipped
  byte in the SNP report, changed runtime data, another nonce, another
  launch measurement, another manifest, a missing VCEK and an expected TLS
  key the recording does not have each fail; the `tls` recordings below
  verify against their connection's key and fail against the
  terminator's. The VCEK in those recordings verifies against AMD's
  certificates embedded in go-sev-guest, not against the chain served
  with them.
- Pinned values (`TestPinsNeverIgnored`): each option against evidence
  recorded on AWS, Google Cloud and Azure (container and bare metal), against
  TDX evidence from the test signer, and against evidence without a platform
  report: a right value passes, a wrong
  one fails, one the evidence has nothing for fails, and so does a PCR value
  served beside the quote but not covered by it.
- Azure's launch measurement (`TestAzureLaunchMeasurement`), on evidence
  recorded there, container and bare metal, AMD and Intel, live and with a
  receipt: pinned right, pinned wrong, not pinned and on the list, not pinned and
  not on it. Google Cloud's recordings still pass with the warning.
- AWS's launch measurement (`TestAWSLaunchMeasurement`), on evidence recorded there,
  live and with a receipt: one on the list passes without a warning, one that isn't
  passes with it, and a wrong pin fails.
- The bare-metal image's evidence on Google Cloud's TDX (`TestTDXBareMetal`), made
  up with the test signer: it passes, and each of these fails: an MRTD
  neither pinned nor on the list; another program or a driver before the image
  or in its place, under any name in the event log; a log that is missing, cut
  off, or doesn't replay; other measurements in RTMR3 than in REPORT_DATA; another
  model, manifest or `LLM.CFG`; an old nonce; a TD in debug mode or one that can
  be migrated; container evidence passed off as the image's, and the reverse. The
  replay itself is checked on a genuine boot (`TestTDXGenuineEventLog`): the quote
  and event log that Google publishes with go-tdx-guest. `make
  test-baremetal-tdx-x86` boots the image under QEMU with stand-ins and holds what
  it serves to the same checks.
- The no-OS image for confidential VMs on Azure, started and checked with [`tie start azure --no-os`](START.md), December 23, 2026: a
  DC2as_v5 (AMD SEV-SNP) in westus, Unsloth's Qwen3-4B Q4_K_M in exact mode, a GGUF of 2.5 GB in 8 GB of memory.  It served 52 seconds after
  Azure had made the machine.  Two answers passed with evidence for their receipts, and again offline.  Refused, from the saved files: one
  changed word, another question, another boot file and other settings.
- The no-OS GPU image on a g6.xlarge (L4) with NitroTPM, us-west-2, December 23, 2026
  (`TestCloudNitroTPMBareMetal`, recordings `testdata/nitrotpm-bm*`): Qwen3-0.6B Q4_K_M in exact mode, serving
  17 seconds after the instance was asked for. `tie verify` on a Mac passed with the boot file, `LLM.CFG`, the manifest, the
  model and the GPU firmware given. Five answers were the ones recorded from the CPU engine, and each receipt got
  evidence that passed. Refused: another boot file, another model, no `--attest-platform`, no token, and from the saved
  files a changed answer, another request, and evidence for a nonce alone. A changed image was not started on AWS.
- The same checks with larger models, December 24, 2026: gpt-oss-20b, Muse Glimmer 1.5 30B and Gemma 4 26B-A4B,
  each on a g5.xlarge, a g6.xlarge and a g6e.xlarge, Qwen3.8-27B on a g6e.xlarge, and Qwen4-35B-A3B on a g6.xlarge.  Muse Glimmer, Gemma and Qwen4 are
  larger than the memory that's free in the first two.  All of it passed.  The images' receipts replayed on the CPU engine, and the CPU engine's on the images.
  Qwen4's evidence has a fifth event, `ple`, for its second file; a `tie verify` that doesn't know it says so and passes nothing.
- Muse Glimmer 1.5 30B and Qwen4-35B-A3B again, December 27, 2026: private AMIs built from 0945ab11 with the release's own scripts, each on a
  g5.xlarge, a g6.xlarge and a g6e.xlarge.  Passed on each: the evidence, with the instance's id; the five recorded answers; one receipt with its
  evidence.  Refused: the other images' files, and offline another request.  Muse Glimmer also proved itself in fast mode, on the g6.xlarge.
- Qwen3-4B on NVIDIA's Blackwell cards, a g7.2xlarge (RTX PRO 4500) and a g7e.2xlarge (RTX PRO 6000), us-west-2, December 28, 2026: a private AMI
  built from a3ce40fc with the release's own scripts, over HTTPS, with `tie start`, `tie verify` and `tie stop` on a Mac.  Passed on both: the evidence with
  the instance's id, two answers with evidence for their receipts, and the five recorded answers.  Not tried there: a changed image or answer, a reboot,
  many people at once.
- The no-OS CPU image on a c7i.xlarge (Intel), a c7a.xlarge (AMD) and a c7g.xlarge (Graviton3) with NitroTPM, us-west-2,
  December 24, 2026 (`TestCloudNitroTPMCPU`, recordings `testdata/nitrotpm-cpu*`): Qwen3-4B Q4_K_M in exact mode, a GGUF of
  2.5 GB in 8 GB of memory, serving 56, 50 and 58 seconds after the instance was asked for.  `tie verify` on a Mac passed with
  the file that the build wrote beside the image.  Five answers were the recorded ones, and each receipt got evidence that
  passed.  For two minutes people chatted and one asked for evidence every second: every answer was right and every document
  passed.  Refused: another image, other settings, another model, no `--attest-platform`, no token, a changed answer or
  receipt, another request, and evidence for a nonce alone.  After a reboot, and after a stop and a start, new evidence
  passed.  A changed image was not started on AWS.
- The same on a g5.xlarge (A10G) and a g6e.xlarge (L40S), us-west-2, December 24, 2026: private AMIs of Qwen3-4B and
  Qwen3.5-4B Q4_K_M, built from 4a3d2197 with the release's own scripts, each on both cards.  Passed on each: the evidence, before the first
  question; the five answers recorded from the CPU engine, with evidence for each receipt; four people chatting for 3 or 10
  minutes while somebody asked for evidence every second, every answer right and all evidence good; 20 requests for evidence at once.  Refused:
  another boot file, other settings, another model, no `--attest-platform`, no token, a changed receipt, and from the
  saved files a changed answer, a changed receipt, another request, and evidence for a nonce alone.  After a reboot, and on the A10G after a stop
  and start, new evidence passed, the answers were the same, and the server gave no evidence for a receipt from before; with the
  evidence saved for it, that receipt still passed.  `tie replay` and `scripts/tie replay` gave the same tokens and text on an x86-64 CPU, and
  for Qwen3-4B on the L40S also on an ARM64 one.  EC2 needs about 5 minutes to stop or end such a machine, although the image switches
  itself off at once.
- The bare-metal image on a c3-standard-4 with Intel TDX, us-central1-a, December 23,
  2026 (`TestCloudTDXBareMetal`, recordings `testdata/gcp-bm*`): every check passed,
  Intel's collateral included. One bit of the model changed, one line of `LLM.CFG`, and
  one letter of `BOOTX64.EFI` each failed exactly the check meant for it, though all
  three started and answered.
- RTMRs pinned without MRTD (`TestCloudTDX`), on the evidence recorded on Google
  Cloud, live and with a receipt: right or wrong values fail; with MRTD pinned
  too, or no RTMR pinned, it passes. On Azure's a right RTMR passes with an MRTD on
  the list and a wrong one fails.
- The `sev-snp` path (`go test -tags attest ./internal/...`), against
  go-sev-guest's test-only AMD signer (its own ARK, ASK, ASVK, VCEK and
  VLEK as roots), with `attest.OpenSNP` asking a fake guest for reports:
  the report asked for carries SHA-256(nonce) and the measurements; VCEK-
  and VLEK-signed evidence verifies, launch measurement pinned, TLS key
  matched, manifest given. Another nonce, a forged model digest, a flipped
  byte in the report, a non-zero base, another launch measurement and a
  pinned PCR each fail; another model fails exactly one check (the model)
  and a terminator's key exactly one (the TLS key); the same evidence
  against AMD's real roots fails the chain (the served chain is not
  trusted); a VLEK report without its certificate fails; a VCEK missing
  from the host's table is filled by the fetch at start. Signed receipts:
  [RECEIPTS.md](RECEIPTS.md#tests).
- AWS, c6a.large (2 vCPU, AMD EPYC Milan, `AmdSevSnp=enabled`), us-east-2,
  and Google Cloud, n2d-standard-2 SEV_SNP Confidential VM (Milan),
  us-central1-a, both Ubuntu 24.04 (kernel 7.0), December 8, 2026: on each,
  an image built on the VM from this tree with `scripts/tie build --row
  qwen3-0.6b-q8_0 --form server --attest` (linux/amd64; the engine and
  server binaries came out byte for byte the same on both), run as above
  with `TIE_ATTEST=1`, `TIE_EXACT=1`, a self-signed `TIE_TLS_CERT` and the
  container's non-root user given `/dev/sev-guest` through a group. The
  server picked `sev-snp` by itself. `tie verify --insecure-tls`
  from a Mac over https (Google: through an IAP TCP tunnel, the VM having
  no external IP; TLS end to end) passed every check, launch measurement
  pinned and manifest given: AWS's report signed by its VLEK, Google's by
  the chip's VCEK as fetched from AMD's KDS by the server at start, both
  chained to AMD's embedded roots; events `engine, server, manifest,
  model, tls`, the `tls` digest the key of the connection. The answer to
  the reference message was the manifest's exact-mode reference. Through
  a TLS terminator (socat with its own key) on the same VM exactly one
  check failed on each: the measured TLS key is not the connection's. The
  same image with one bit flipped in the model (400 MB in) gave the same
  reference answer and failed exactly one check, the model. AWS's reports
  set guest policy bit 25 (page-swap disable), which go-sev-guest before
  v0.15.0 rejects as reserved. Recordings: `testdata/aws-snp-*`,
  `testdata/gcp-snp-*`, checked by `TestCloudSNPEvidence`: each verifies;
  held to the terminator's key, through the terminator and with the
  tampered model exactly one check fails; the tampered evidence with the
  genuine model digest written in, another nonce, a flipped report byte,
  another launch measurement and a missing endorsement key each fail.
- Azure, Standard_DC2as_v5, westus, Ubuntu 24.04 CVM image, December 8,
  2026: an image built on the VM from this tree with `scripts/tie build
  --row qwen3-0.6b-q8_0 --form server --attest` (linux/amd64; the
  manifest says `"attest": true`, the label `build.attest` is 1, the
  notice names go-tpm), run with `TIE_ATTEST=1`, `TIE_EXACT=1` and a
  self-signed `TIE_TLS_CERT`. `tie verify --insecure-tls` from a Mac
  over https passed every check, launch measurement pinned (the same value
  as before): events `engine, server, manifest, model, tls`, the `tls`
  digest equal to the key of the connection. The answer to the reference
  message was the manifest's exact-mode reference, with no `tie_receipt`.
  Through a TLS terminator (socat with its own key) on the same VM the
  evidence was genuine and exactly one check failed: the measured TLS key
  is not the connection's. Without `--insecure-tls` the self-signed
  certificate was refused, with the hint. A renewed certificate for the
  same key was taken on reload; one for another key was refused and
  logged, the measured certificate kept. `TIE_RECEIPTS=1` stopped the
  server at start. The same image with one bit flipped in the model (400
  MB in) gave the same reference answer and failed exactly one check, the
  model; it started from a non-zero base (a restart on the same vTPM), as
  did the clean model again after it, which verified. Recordings:
  `testdata/azure-snp-tls-*`, `-tls-tampered-*`, `-terminator-*`.
- Azure, Standard_DC2as_v5 (2 vCPU, AMD EPYC 9V74, SEV-SNP), westus,
  Ubuntu 24.04 CVM image, the published `server-qwen3-0.6b` image (0.6.1)
  with the attestation server binary of the time (with receipts): `tie
  verify --attest` from a Mac passed every check, with the launch
  measurement pinned. A container restart verified (non-zero base). The
  same image with one bit flipped in the model file (400 MB in) gave the
  same reference answer and failed exactly one check: the measured model
  is not the manifest's. The tampered evidence with the genuine digest
  written in failed the replay. Those recordings are the testdata above;
  the evidence format, quote and measurements are unchanged since.
- `nitrotpm` on AWS, c7g.large (Graviton3, 2 vCPU), us-east-2, Ubuntu 24.04
  arm64 (kernel 7.0) from an AMI registered as [above](#aws-graviton-nitrotpm),
  December 22, 2026: the image built on the instance with `scripts/tie build
  --row qwen3-0.6b-q8_0 --form server --attest` (linux/arm64), run with
  `TIE_ATTEST=1`, `TIE_EXACT=1` and a self-signed `TIE_TLS_CERT`, as the container's
  non-root user with `/dev/tpmrm0` through the `tss` group. The server picked
  `nitrotpm` by itself. `tie verify --attest --attest-platform nitrotpm`
  from a Mac, over https through an SSH tunnel, passed every check against AWS's
  root, manifest given and PCR 4 and 7 pinned to what `tpm2_pcrread` gave on the
  instance. Exactly one check failed for each of: the platform not named, another PCR 4 or
  7, a launch measurement or RTMR pinned, a TLS terminator in between, one bit
  of the model flipped (it gave the same reference answer). A plain and a
  streamed receipt verified with their requests; after a container restart the
  old one failed against the new evidence and the new one against the old, on
  the key alone. It also verified with `TIE_ATTEST_TPM=/dev/tpm0`, and after a reboot with the
  same pinned PCRs. A document was 4.9 KB and took 0.26 s; no NV index stayed
  behind. AWS's signing certificate was valid for three hours. Recordings:
  `testdata/nitrotpm-*`, checked by `TestCloudNitroTPM`.
- `nitrotpm` offline (`go test
  ./internal/...`), a NitroTPM in software with a certificate chain of its own
  (`internal/attest/nitrotest`), written from AWS's documentation and the
  source of its tool: the server measures, asks and gets a document that
  verifies. Each of these fails: a changed byte in the document, another nonce, an
  expired or not yet valid certificate, a chain to another root, a CA missing from it, another
  key's signature, another algorithm, a Nitro Enclave's document, a swapped or
  forged measurement, a PCR extended after start, a resettable PCR, another
  model, a terminator's TLS key, evidence nobody asked for by name. Receipts verify after the certificate has expired and fail against another
  start. The request: both TPM devices, NV indices in use, a busy TPM, one
  too small. With `make test-attest` the PCRs are those of the TCG reference TPM. The built-in
  root has the fingerprint AWS publishes.
- The default build (CI job `attest`): no go-tpm, go-sev-guest or
  `internal/attest` symbols (`go tool nm`), no module dependency (`go
  version -m`), static on amd64 and arm64; `TIE_ATTEST=1` refused at
  start, `/v1/attestation` 404. It is 2.1 MB smaller (linux/amd64 7.8 MB
  against 9.9 MB stripped). The attest build has no verifier code
  (`go-sev-guest/verify`, `internal/attest/verify`).
- `tie start aws` on AWS, m6a.large (`AmdSevSnp=enabled`), us-east-2, December 24, 2026: the container of
  Qwen3-0.6B from v0.8.6 with the server of 4a3d2197, which the VM built itself, as no image with attestation is
  published.  The machine check, a question and its signed answer passed, again after a reboot, and again after
  the VM was off and on with a new address.  The launch measurement was the c6a.large's of December 8.  Refused:
  another machine's secret, another server program, another launch measurement, Azure's platform, an instance's id
  (AMD's report names none), and a saved answer with one word changed.  `tie stop` left nothing, also after Ctrl-C
  while the machine was being created and while it started.
- `tie start aws --gpu g6.xlarge`, us-west-2, December 24, 2026: a private no-OS GPU image of Qwen3-4B Q4_K_M with
  a TPM, built from 4a3d2197.  AWS's document named the instance that was started, and the evidence for the answer's
  receipt passed.  Refused: another instance's id, and what the Qwen3.5-4B image has to prove.  With no vCPUs of G
  machines left, AWS refused the machine, and nothing stayed.  After `aws ec2 reboot-instances` the server stopped
  answering and came back, and `tie verify` passed again, with a new question and answer.  It passed too after the
  machine was off and on, and found its new address by itself.
- The same on g5.xlarge (A10G) and g6e.xlarge (L40S), us-west-2, December 24, 2026, with the images of the same
  model: the machine check, a question and the evidence for its answer passed.  Not tested on these two: a restart.
- Signed receipts on AWS, c6a.large (AMD EPYC Milan, `AmdSevSnp=enabled`),
  us-east-2, Ubuntu 24.04 (kernel 7.0), December 22, 2026: the image built
  on the VM as above, in exact mode over https, checked from a Mac through
  an SSH tunnel. The evidence passed every check with `receipt` as its last
  event, manifest given and the launch measurement of December 8 pinned. A
  plain and a streamed receipt verified with `--request`, and replayed to
  the same tokens (the plain one to the same text). After a container
  restart the old receipts failed against the new evidence and a new one
  against the old, each on exactly one check, the key. With the VM
  terminated, all of it checked the same offline. Recordings:
  `testdata/aws-snp-receipt-*`, checked by `TestCloudReceipts`.
- Signed receipts on Azure, Standard_DC2as_v5 (AMD EPYC Genoa), westus,
  Ubuntu 24.04 CVM image, December 22, 2026: the same steps as on AWS, with
  the same results. The `receipt` event is the last one extended into PCR 15,
  the launch measurement (Azure's paravisor) is the one of December 8, and
  after the container restart PCR 15 went on from the value the first start
  left, so each start's evidence replays from its own base. Recordings:
  `testdata/azure-snp-receipt-*`, checked by `TestCloudReceipts`.
- Intel TDX on Google Cloud, c3-standard-4 (Sapphire Rapids), us-central1-a,
  Ubuntu 24.04 (kernel 7.0), December 22, 2026: the image built on the VM as
  above, run with the commands under [Intel TDX](#running-it-on-google-cloud)
  in exact mode over https, checked from a Mac through an IAP tunnel. The
  server picked `tdx` by itself. With `--fetch-certs` every check passed;
  Intel's collateral of that evening gave the host's **TCB status as up to
  date**, no certificate revoked. MRTD and all four RTMRs, pinned, passed
  again, also after a container restart; after a reboot RTMR1 differed, as
  described there. The reference answer was the manifest's. A plain and a
  streamed receipt verified and replayed to the same tokens; across a restart
  old and new told apart on exactly one check, the key. Through a TLS
  terminator exactly one check failed, the TLS key. With one bit flipped in the
  model the server refused to start (its [model check](../server/README.md));
  with that switched off (`TIE_VERIFY=0`) the reference answer was the same and
  exactly one check failed, the model. `MR_OWNER` was the digest of our VM's
  id, project number and zone. With the VM gone, all of it checked the same
  offline. The first attempt hung in the engine; the
  fix is in, and 12 requests at once with 1070-token prompts then ran without
  another such trap. Recordings: `testdata/gcp-tdx-*`, checked by `TestCloudTDX`
  ("restart" there is after the reboot).
- Intel TDX, offline (`tdx_test.go` in `server/internal/attest`, `verify` and
  `cmd/tie`). With a test-only signer in Intel's place and
  `attest.OpenTDX` asking it for quotes: evidence verifies, and a signed
  receipt against it. Another nonce, each digest changed or two swapped,
  another model, a non-zero base, a byte flipped in each part of the quote,
  another MRTD or RTMR, another TLS key, Intel's real root or another test
  root, an expired certificate, a TD in debug mode, a debug or foreign TDX
  module or quoting enclave each fail, as do values of another platform
  pinned. Collateral: up to date passes; out of date, configuration needed,
  revoked, a changed or missing part, one past its date or signed by someone
  else each fail. With the genuine quotes published with go-tdx-guest, one of
  them from Google Cloud: signatures, certificates and the enclave, module
  and debug checks pass against Intel's root, and only the nonce and the
  measurements fail, since they were made for other report data. The requests
  to the kernel run against go-configfs-tsm's fake of configfs-tsm. By hand,
  December 22, 2026: `tie offline --fetch-certs` on two of those quotes
  got today's collateral from Intel's service and accepted it; one platform
  was up to date, the Google one (an old quote) out of date, and failed.
- Intel TDX on Azure, Standard_DC4es_v6 (4 vCPU, Emerald Rapids), westus,
  Ubuntu 24.04 CVM image (kernel 7.0), December 23, 2026: the image built on
  the VM with `scripts/tie build --row qwen3-0.6b-q8_0 --form server --attest`,
  run with the [Azure command](#running-it) in exact mode over https, checked
  from a Mac through an SSH tunnel. The server picked `azure-tdx` by itself.
  Every check passed with the manifest given, MRTD, the four RTMRs, PCR 4 and 7
  and the platform pinned; with `--fetch-certs` the host's **TCB status was up
  to date** and no certificate revoked. Exactly one check failed for each of:
  another MRTD, RTMR, PCR 4, a PCR the quote does not cover, an SNP measurement
  pinned, another platform named, a TLS terminator in between, one bit of the
  model flipped (with `TIE_VERIFY=0`: otherwise the server refused to start; it
  gave the same reference answer, the manifest's). A plain and a streamed
  receipt verified with their requests and replayed to the same tokens; across a container
  restart old and new told apart on the key alone. The same pins held after the
  restart, after a reboot, and with the VM resized to a DC2es_v6. Checks
  one straight after the other were each fresh. 12 requests at once with 1,216-
  to 1,516-token prompts ran through. With the VM deleted, all of it checked the
  same offline. Recordings: `testdata/azure-tdx-*`, checked by
  `TestCloudAzureTDX`. In them the VM's id is overwritten with zeros, so exactly
  one check fails on them, "REPORT_DATA covers the runtime data"; the
  files as recorded pass it.
- Azure's SEV-SNP again with the server code it now shares with `azure-tdx`,
  Standard_DC2as_v5, westus, December 23, 2026: the image built on the VM as
  above. The server picked `azure-sev-snp` by itself; every check passed with
  the launch measurement of December 8 and the manifest pinned. Five requests one
  straight after the other were each fresh, each after a wait of about two
  seconds. Another launch measurement, an MRTD and another platform each failed
  exactly one check. A plain and a streamed receipt verified, and across a
  container restart old and new told apart on the key alone; the same offline
  with the VM deleted. Not recorded in `testdata`.
- The bare-metal image on Azure's Intel TDX, Standard_DC4es_v6 and DC2es_v6, westus,
  December 23, 2026 ([what was seen](BAREMETAL-X86.md#intel-tdx-on-azure)): every check passed, with a
  GGUF model too, and with one bit of the model changed exactly that one failed.  The
  same image passed on SEV-SNP, Standard_DC2as_v5.  Recordings: `testdata/azure-tdx-bm*`, checked
  by `TestCloudAzureTDXBareMetal`, with the VM's id overwritten with zeros as in the
  server's.
- The bare-metal checks on the reference TPM (`TestSimBareMetalForged`, in
  `make test-attest`): evidence of the image verifies; evidence of another
  system does not, whatever its event log says.
- `azure-tdx` and `azure-sev-snp` offline: Azure's paravisor in software
  (`azure_sim_test.go`, in `make test-attest`), the TCG reference TPM with Azure's key
  and indices in it and a test-only signer in Intel's or AMD's place. The server
  opens it, evidence and receipts verify. Each of these fails, on exactly the check
  meant for it: every pin with another value, or one the evidence has nothing for; an older
  platform report; a changed quote, runtime data, report type, measurement, PCR
  value or TPM signature; a genuine quote for another report; a TPM quote signed
  again with another key; a TD in debug mode; another model; another start's
  receipt. The server does not start without a quoting service, or when it
  gives a quote for something else.
- Signed receipts on Google Cloud's SEV-SNP, n2d-standard-2 (AMD EPYC Milan),
  us-central1-a, Ubuntu 24.04 (kernel 7.0), December 22, 2026: the same steps
  as on AWS, with the same results; the engine, server and manifest came out
  byte for byte those built on the TDX machine. The launch measurement was not
  the one of December 8, so evidence pinned to that one failed, on that check
  alone; Google publishes an endorsement for both values. Recordings:
  `testdata/gcp-snp-receipt-*`, checked by `TestCloudReceipts`.
- `google-vtpm`, in software, December 23, 2026: `TestSimGoogle` runs the server's side on the TCG reference TPM with
  a boot log of Google's extended into it, a CA and a GPU of the test's own, and the verifier on what comes
  out. `TestGoogle` changes that evidence: no boot log, a log that says "none", one written over or cut, a
  value the quote does not cover, another key, a certificate for a key that does not sign or not for
  production, no GPU report or one for another nonce, each pin; each fails, on its own line. `TestGoogleRoot`
  chains a certificate that Google gave a VM of its own to the pinned root (samples:
  `testdata/GOOGLE-SAMPLES.md`). The call for the GPU's report runs against a made-up driver, its structures compared
  with NVIDIA's headers.
- `google-vtpm` with our system image and the GPU engine, on two g4-standard-48 Confidential VMs (AMD SEV, Spot), us-central1-f and us-central1-b,
  December 23, 2026, 4:58 to 5:03 pm and 6:00 to 6:02 pm Pacific, Unsloth's Qwen3-4B Q4_K_M. `tie` on a Mac passed every check with PCR 4, 7, 12 and 13, engine,
  server, model and manifest pinned, also while the server was answering. On the second, in exact mode, a signed receipt passed, and its output was
  the CPU engine's by SHA-256. What was refused is in [GPU-CC.md](GPU-CC.md#try-to-break-it). A changed word in the answer's text was not refused: that receipt covered the
  tokens only. Receipts made since cover [the text](RECEIPTS.md#the-text) too.
- `google-vtpm` on a g4-standard-48 Confidential VM (AMD SEV, Spot), us-east5-a, Ubuntu 24.04 (kernel
  7.0.0-1022-gcp), driver 595.112.07, December 23, 2026, 10:12 to 10:16 am Pacific. The server ran as an ordinary user,
  with TLS, on the CPU, with a made-up model of 40 MB. Evidence takes 0.17 s, the GPU's signature included. `tie`
  on a Mac passed all checks: Google's chain, the quote, the boot log (AMD SEV), the GPU's report, the TLS key; again
  with PCR 4, 7, 8 and 9 pinned, again from the saved files, and once more after a restart of the server. A receipt signed in
  exact mode verified against that evidence. Refused, each on a line of its own: the platform not named, no boot log,
  no GPU report, another nonce, another PCR 4, and one byte changed in the quote, its signature, the GPU's
  report, its certificates, or Google's. The server does not start without the boot log. One bit
  changed in the boot log, at every fifth byte (10,094 places): 410 refused; the others are bytes that the verifier does not use, or
  the entry on Secure Boot or on the command line, and then it no longer shows that entry. It never showed a false one.
  Secure Boot was off, as on every stock image. The evidence is not in the repository, as Google's certificate in it names our
  project and VM; its boot log is (`testdata/google-g4-ubuntu.eventlog`, checked by `TestGoogleG4Log`).
- Not tested: `tie build FILE.gguf --attest` for a model of your
  own (the row builds above ran); Intel TDX on C4 and ECesv6, on other sizes,
  zones and regions, on a host that is not up to date, and with a kernel update between
  two pinned checks; AWS eu-west-1, r6a and larger sizes
  (other launch measurements); Google zones other than us-central1-a;
  Genoa hosts on AWS and Google Cloud, Turin hosts; a certificate
  signed by a CA (`tie verify` without `--insecure-tls`); a load balancer
  passing TLS through; Azure DCasv6 and other sizes or regions (other
  launch measurements); `TIE_ATTEST_PCR` other than 15 on Azure; draft and Kev
  events on a real vTPM; AMD's revocation list for a cloud's key (VLEK), as on AWS; `nitrotpm`
  on other instance types than c7g.large, on x86-64, and on a kernel before 6.3.
