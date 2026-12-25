# An NVIDIA GPU server that proves its answers

You start TIE on a machine with an NVIDIA GPU in your own AWS account.  AWS signs what the machine started: which image, model and settings.  For each answer you can get AWS's signature that this machine gave it.  Later, anyone with the model can compute the answer again on a CPU, without AWS or us.

**This works from the next release on.**  The images up to v0.8.6 have no TPM, so they can't prove anything.  Until then, use [an image of your own](START.md#an-image-of-your-own).

## What you need

- `tie`, attached to each release from the next one on, or built with `make tie`.
- An AWS account, and its tool `aws`, signed in, from May 2025 or later.
- Room for 4 vCPUs of "Running On-Demand G and VT instances" in us-west-2.  A new account often has none.  `tie` looks first, and says where to ask.
- `jq` and `curl`.  For the last check also Docker.

## 1. Start it

```bash
tie start aws --gpu g6.xlarge --plain-http --model qwen3-4b --name tie-proof
```

It shows what it will create and the price, and waits for your `yes`.  If AWS has no such machine free just now, add `--wait`.  A minute later it has checked the machine, asked it a question and checked the answer.  Shortened:

```
The server is up, after 31s.
The server: 23 checks passed
The answer: 29 checks passed

NOT ENCRYPTED: the token and the chats can be read on the way to this server.

AWS vouches that this machine started this image, with nothing else in it, and this model, and gave this answer.
```

| `--gpu` | card | price | image |
|---|---|---|---|
| `g6.xlarge` | L4 | $0.82 an hour | `tie-ROW-vVERSION-amd64-nvidia-ad10x` |
| `g6e.xlarge` | L40S | $1.88 an hour | the same |
| `g5.xlarge` | A10G | $1.02 an hour | `tie-ROW-vVERSION-amd64-nvidia-ga10x` |

ROW is `qwen3-4b-q4_k_m` or `qwen3.5-4b-q4_k_m`.  You don't have to look for the image: `tie` knows its release's images, and what each has to prove.

## 2. What the check says

**AWS vouches for this:**
- The machine is the one you just started.
- It booted this image.  There is no operating system in it, and nobody can log in.
- It runs this model, with these settings and NVIDIA's unchanged GPU firmware.
- This answer belongs to this request.

**It leaves this open:**
- **It's AWS's word, not a chip maker's.**  The machine isn't a confidential VM, so its memory isn't encrypted against AWS.
- **Nobody vouches for the GPU itself.**
- **Drivers that the machine's own firmware loads before the image** are shown (PCR 2), but compared with nothing.
- **Nothing is secret on the way.**  The image has no HTTPS yet, which is why you have to say `--plain-http`.  Whoever is between you and the machine can read the chat and the token.  They can't change an answer without your check failing.
- **It doesn't say that the answer is right,** only where it comes from.

The check prints three warnings about this.  [All the details](ATTESTATION.md#on-awss-gpu-instances).

## 3. Ask your own question, and check the answer

Put `"receipt": true` in the request, and keep the request and the answer as they are:

```bash
S=~/.tie/tie-proof
URL=http://$(jq -r .address $S/server.json):8080
export TIE_TOKEN=$(jq -r .token $S/server.json)

echo '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":60,"receipt":true}' > request.json
curl -s -K $S/curl.conf $URL/v1/chat/completions --data-binary @request.json > answer.json

tie verify --attest $URL --attest-platform nitrotpm --expect $S/image.expect.json \
    --machine-id $(jq -r .machine $S/server.json) \
    --receipt answer.json --request request.json --save proof
```

The last line says `verified`, and the exit status is 0.  If anybody changed the request or the answer, it's `NOT verified` and 1.  Ask while the machine runs: it remembers its last 1,024 receipts, until it stops.

`proof/` now holds AWS's signed evidence for this answer.  With it you can check again later, without a network and after the machine is gone:

```bash
tie verify --receipt answer.json --request request.json --evidence proof \
    --attest-platform nitrotpm --expect ~/.tie/tie-proof/image.expect.json \
    --machine-id $(jq -r .machine ~/.tie/tie-proof/server.json)
```

## 4. Compute the answer again on a CPU

Now without trusting AWS.  The GPU gives the CPU's answers bit for bit, so any computer with Docker and about 4 GB of free memory can do it.  Take the server of the release that made the receipt:

```bash
V=$(jq -r .receipt.engine.version answer.json)
docker run -d --rm --name tie-replay -p 127.0.0.1:8081:8080 -e TIE_EXACT=1 -e NO_API_KEY=1 \
    ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v$V
until curl -sf localhost:8081/readyz > /dev/null; do sleep 1; done
tie replay answer.json request.json --url http://localhost:8081
docker stop tie-replay
```

```
MATCH: 16 output tokens, sha256 c60365d3e88a30b03f96850b88bc2d11e4d3918cb166d73143156bf8d15d60b0, and the same text
```

`NO MATCH` names the first thing that differs ([what it compares](RECEIPTS.md#replaying)).

## 5. Stop it

**It costs money until you do this.**

```bash
tie stop tie-proof
```

It asks, deletes the machine, its disk and its firewall rule, looks again, and says that nothing is left.  AWS takes some minutes to end a machine with a GPU.  Your answers and proofs stay.

## Run

Every command on this page ran as printed, on December 24, 2026: `tie` and Docker on an Apple silicon Mac, a g6.xlarge in us-west-2.  An answer that we changed got `NOT verified`, and after `tie stop` the check of section 3 still passed.  The images were private ones, built from the main branch, and `tie` was built to know them as a release's knows its own.
