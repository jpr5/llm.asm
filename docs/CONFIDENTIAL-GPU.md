# A GPU server whose card NVIDIA itself vouches for

You start TIE on Google Cloud, on a confidential VM with an NVIDIA RTX PRO 6000 in confidential mode.  Google signs what the machine started.  NVIDIA vouches that the GPU is genuine and runs NVIDIA's own firmware.  Everything between the two is encrypted, and so is your connection to the server.

**No release has this image yet.**  You can [build it yourself](#an-image-of-your-own) from the main branch.  [What has run so far, and what has not](#what-has-run).

| | here | [on AWS](ATTESTED-GPU.md) |
|---|---|---|
| The machine | a confidential VM: Google says that its memory is encrypted with AMD SEV | an ordinary one |
| Who vouches for what it started | Google | AWS |
| Who vouches for the GPU | NVIDIA | nobody |
| The GPU's memory, and the way to it | closed to the machine's owner, and encrypted | open to AWS |
| Price | about $5.03 an hour, or $2.02 on Spot | from $0.84 an hour |

## What you need

- `tie`, [with its signature checked](START.md#get-tie), and Google's tool `gcloud`, signed in (`gcloud auth login`).
- **A paid Google Cloud account.**  An account on the free trial [can't have a GPU, nor ask for one](https://docs.cloud.google.com/free/docs/free-cloud-features).
- **Two quotas,** each 1 or more.  Both start at 0, and Google decides, so [ask first](https://console.cloud.google.com/iam-admin/quotas):

  | quota | where |
  |---|---|
  | GPUs (all regions), `GPUS_ALL_REGIONS` | the whole project |
  | GPUs per GPU family, for `NVIDIA_RTX_PRO_6000`; for `--spot` instead `PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS` | the region, for example us-central1 |

  `tie` looks at the first before it creates anything.  It can't read the second, so there Google refuses the machine, and `tie` says why and deletes what it had made.
- `jq` and `curl`.

## 1. Start it

```bash
tie start google --gpu g4-standard-48 --model qwen3-4b --name tie-proof --off-after 2h
```

It shows what it will create and the price, and waits for your `yes`.

- `--off-after 2h`: Google deletes the machine after that time, whatever happens to your computer.
- `--spot` takes a cheaper machine.  Google can take it back at any time, and then it's gone.
- `--wait` asks again every 15 seconds when Google has no such machine free.  Another `--zone` may have one, for example `us-east4-b`.  Not every zone with this machine has it for confidential VMs, and `tie` says which do.
- `--dry-run` shows the commands and changes nothing.

Prices are from Google's lists of December 28, 2026, for us-central1: [the machine](https://cloud.google.com/products/compute/pricing/accelerator-optimized), and [on top of it](https://cloud.google.com/confidential-computing/confidential-vm/pricing) the confidential VM and NVIDIA's licence for this mode.

| | on demand | Spot |
|---|---|---|
| g4-standard-48 | $4.50 | $1.85 |
| confidential VM | $0.45 | $0.09 |
| NVIDIA's licence | $0.08 | $0.08 |
| together, with the address | **$5.03 an hour** | **$2.02 an hour** |

Then `tie` checks the machine before it sends anything secret, asks a question, and checks that the answer is this machine's.

## 2. What the check says

| who | vouches for what | `tie` compares it with |
|---|---|---|
| Google, with the VM's virtual TPM | this is the VM that you started; its memory is encrypted; it started this image, with these settings, this model and this GPU firmware | what the image has to prove (`image.expect.json`) |
| NVIDIA, with the GPU's certificate | the GPU is genuine, not revoked, and runs the firmware that NVIDIA published | NVIDIA's reference values, fetched for each check |
| both together | the GPU that signed has the other end of this start's encrypted session | the key exchange, which Google's signature covers |
| the image, in what Google signs | your connection ends in this image | the key of your own connection |

If one of these fails, `tie` sends neither the token nor a question, and deletes the machine.

**What it leaves open:**

- **You still trust Google.**  Google signs for the machine, and AMD signs nothing here.  This is AMD SEV without SNP: the CPU's registers are open to Google's host whenever the VM stops for it, and the session's keys pass through them.  So Google could read the chats if it wanted to.  Others can't.
- **The code of the HTTPS has had no review from outside** ([what it is made of](../shared/tls/README.md)).  Nor has the part that talks to the GPU ([whose code does the cryptography](GPU-CC.md#which-code-does-the-cryptography)).
- **It doesn't say that the answer is right,** only where it comes from.  [Compute it again on a CPU](ATTESTED-GPU.md#4-compute-the-answer-again-on-a-cpu) for that: `tie start` has the image run in exact mode, so the answer is the same bit for bit.  (Its receipt names the mode.  The setting itself is in the user data, which no signature covers.)
- **The evidence names your Google Cloud project and the VM** in clear text.  Think of that before you give it to somebody.

## 3. Ask your own question, and check the answer

```bash
S=~/.tie/tie-proof
URL=https://$(jq -r .address $S/server.json):8443
export TIE_API_KEY=$(jq -r .token $S/server.json)

echo '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":60,"receipt":true}' > request.json
curl -s -K $S/curl.conf $URL/v1/chat/completions --data-binary @request.json > answer.json

tie verify --attest $URL --insecure-tls --attest-platform google-vtpm --fetch-certs --expect $S/image.expect.json \
    --machine-id $(jq -r .machine $S/server.json) \
    --receipt answer.json --request request.json --save proof
```

`curl.conf` holds the token and the key of the server that was checked.  `--insecure-tls` because no authority signed the certificate: `tie` compares its key with the one that Google signed.  The last line says `verified`, and the exit status is 0.

`tie verify tie-proof` checks the whole machine again.  Do that after each restart: the key and the GPU's session are new then.

## 4. Several people at once

The image answers one request at a time.  Sixteen more wait, in the order they came, and whoever comes after that gets status 503 with `Retry-After: 1`.  `queue_size=N` in `LLM.CFG` changes the sixteen, and the image holds 32 connections in all.  One address gets 16 of them, also when many people share it, such as an office: the next one waits until one of them ends.  The last four are for addresses that have none yet.  An image of your own can change that, with `EXTRA_CFG="tcp_peer_conns=32"`.  A client that goes away while it waits frees its place.  A request for evidence holds up the others while the GPU and the TPM sign.

## 5. Stop it

**It costs money until you do this,** or until the time of `--off-after` is over.

```bash
tie stop tie-proof
```

It asks, deletes the machine with its disk, and the network that it was in, looks again, and says that nothing is left.

## An image of your own

On x86-64 Linux, in a checkout ([what a build needs](build-your-own.md)):

```bash
sh scripts/dist/fetch-weights.sh qwen3-4b-q4_k_m     # says where the model file is: TIE_WEIGHTS below
make tie
export TIE_PROJECT=tie TIE_OWNER=me TIE_COPYRIGHT_NOTICE='Copyright (c) 2026 NAME'     # for the image's name and its licence notice; no default
TIE_WEIGHTS=FILE build/tie build --row qwen3-4b-q4_k_m --form gpu --gpu nvidia-gb20x-cc
```

It runs the engine once in Docker for a reference answer; `--skip-reference` does without both.

The image is in `build/dist/qwen3-4b-q4_k_m/gpu/`, with `IMAGE.img.expect.json` beside it.  It has NVIDIA's firmware 595.112.07 in it, unmodified, under NVIDIA's licence.  Make it an image in your project, and start that:

```bash
python3 scripts/baremetal/gcp/pack.py IMAGE.img image.tar.gz
gcloud storage cp image.tar.gz gs://BUCKET/
gcloud compute images create tie-cc --source-uri gs://BUCKET/image.tar.gz --architecture X86_64 \
    --guest-os-features UEFI_COMPATIBLE,GVNIC,SEV_CAPABLE
tie start google --gpu g4-standard-48 --image PROJECT/tie-cc --expect IMAGE.img.expect.json --off-after 2h
```

## What has run

| | on a card | on a simulated card |
|---|---|---|
| the image without HTTPS: the session with the GPU, Qwen3-4B's recorded answers, and evidence that passes every check | yes, December 25, 2026, on a g4-standard-48 | yes |
| **HTTPS in this image, and its key in the evidence** | **no** | yes, December 28, 2026 |
| **24 clients at once, with the queue** | **no** | yes |
| **new keys for the GPU's channel,** due after 370 GB | **no** | yes, after every 8 MB, also between requests |
| **`tie start google --gpu`, `tie verify` after a restart, `tie stop`** | **no** | yes, with a stand-in for `gcloud` and for Google's virtual TPM.  Not there: Google's own certificates, and NVIDIA's reference values for the card |
| runs of an hour or more | no | no |

The simulated card checks every message, signature and address, but computes nothing.  How all of it works: [GPU-CC.md](GPU-CC.md#without-nvidias-driver).
