# An NVIDIA GPU server that proves its answers

You start TIE on a machine with an NVIDIA GPU in your own AWS account.  AWS signs what the machine started: which image, model and settings.  For each answer you can get AWS's signature that this machine gave it.  Later, anyone with the model can compute the answer again on a CPU, without AWS or us.

**This works from v0.8.7 on, and with HTTPS from v0.9.0 on.**  The images up to v0.8.6 have no TPM, so they can't prove anything.  Those from v0.8.7 to v0.8.9 have no HTTPS: with a `tie` of these versions add `--plain-http`, and others on the way can read the chat and the token.

## What you need

- `tie`, from v0.8.7 on: [get it, and check its signature](START.md#get-tie).
- An AWS account, and its tool `aws`, signed in, from May 2025 or later.
- Room for 4 vCPUs, on a G7 or G7e 8, of "Running On-Demand G and VT instances" in us-west-2, the region where our images are ([about regions](START.md#where-it-runs-on-aws)).  AWS's default is 0, and it decides about more, so ask first.  `tie` looks before it creates anything, and says where to ask.
- The region's default VPC, or [a subnet of yours](START.md#in-a-companys-aws-account), and [the rights](START.md#in-a-companys-aws-account).
- `jq` and `curl`.  For the last check also Docker, with 5 GB of room on the disk.

## 1. Start it

```bash
tie start aws --gpu g6.xlarge --model qwen3-4b --name tie-proof
```

It shows what it will create and the price, and waits for your `yes`.  To see the commands first, add `--dry-run`.  If you've used the name `tie-proof` for a server before, take another one, on the rest of this page too.  If AWS has no such machine free just now, add `--wait`.  A minute later it has checked the machine, asked it a question and checked the answer.  Shortened:

```
The server is up, after 16s.
The server: 24 checks passed
The answer: 30 checks passed

AWS vouches that this machine started this image, with nothing else in it, and this model, and gave this answer.
```

| `--gpu` | card | price | image |
|---|---|---|---|
| `g6.xlarge` | L4 | $0.84 an hour | `tie-ROW-vVERSION-amd64-nvidia-ad10x` |
| `g6e.xlarge` | L40S | $1.89 an hour | the same |
| `g5.xlarge` | A10G | $1.03 an hour | `tie-ROW-vVERSION-amd64-nvidia-ga10x` |
| `g7.2xlarge` | RTX PRO 4500 Blackwell | $2.55 an hour | `tie-ROW-vVERSION-amd64-nvidia-gb20x` |
| `g7e.2xlarge` | RTX PRO 6000 Blackwell | $3.39 an hour | the same |

ROW is `qwen3-4b-q4_k_m` or `qwen3.5-4b-q4_k_m`.  You don't have to look for the image: `tie` knows its release's images, and what each has to prove.

**The two Blackwell cards** have images from the release after v0.9.0 on: `qwen3-4b` for both, `qwen3.5-4b` for the G7e, and `gemma-4-26b-a4b-it` for the G7.  Each is for the card on which the model gave its recorded answers, and `tie` refuses the other one.

From v0.8.9 on there are images of larger models too: gpt-oss-20b and Gemma 4 26B-A4B for the A10G, L4 and L40S, and Qwen3.8-27B for the L40S.  From v0.9.0 on also Qwen4-35B-A3B and Muse Glimmer 1.5 30B, for the same three.  Give `--model` as `gpt-oss-20b`, `gemma-4-26b-a4b-it`, `qwen3.8-27b`, `qwen4-35b-a3b` or `muse-glimmer-1.5-30b`.  Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies to Muse Glimmer.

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
- **Others on the way can't read the chat or the token, but AWS could.**  The machine makes the key of its HTTPS at each start, and `tie` compares it with the one that AWS signed.  The key is in the machine's memory ([what this HTTPS holds and what it doesn't](SECURITY.md#https-in-the-image)).
- **It doesn't say that the answer is right,** only where it comes from.

The check prints three warnings about this.  [All the details](ATTESTATION.md#on-awss-gpu-instances).

**You don't have to take `tie`'s word for what the image has to prove.**  The release has that as a signed file of its own.  Here it's for an L4 or L40S; for an A10G write `ga10x`, for a Blackwell card `gb20x`:

```bash
V=v0.9.0                                              # as "tie version" says it
N=tie-qwen3-4b-q4_k_m-$V-amd64-nvidia-ad10x.img.expect.json
curl -fL --remote-name-all https://github.com/jpr5/llm.asm/releases/download/$V/$N{,.sigstore.json}
cosign verify-blob --bundle $N.sigstore.json $N \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
diff <(jq -S . $N) <(jq -S . ~/.tie/tie-proof/image.expect.json) && echo the same
```

## 3. Ask your own question, and check the answer

Put `"receipt": true` in the request, and keep the request and the answer as they are:

```bash
S=~/.tie/tie-proof
URL=https://$(jq -r .address $S/server.json):8443
export TIE_TOKEN=$(jq -r .token $S/server.json)

echo '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":60,"receipt":true}' > request.json
curl -s -K $S/curl.conf $URL/v1/chat/completions --data-binary @request.json > answer.json

tie verify --attest $URL --insecure-tls --attest-platform nitrotpm --expect $S/image.expect.json \
    --machine-id $(jq -r .machine $S/server.json) \
    --receipt answer.json --request request.json --save proof
```

`curl.conf` holds the token and the key of the server that `tie start` checked.  `--insecure-tls` because no authority signed the certificate: `tie` compares its key with the one that AWS signed.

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

It asks, deletes the machine, its disk and its firewall rule, looks again, and says that nothing is left.  AWS takes some minutes to end a machine with a GPU, almost seven when we last tried.  Its list shows the machine as terminated for a while longer, which costs nothing.  Your answers and proofs stay.

## Run

The commands on this page ran on December 24, 2026, then over plain HTTP: `tie` and Docker on an Apple silicon Mac, a g6.xlarge in us-west-2.  An answer that we changed got `NOT verified`, and after `tie stop` the check of section 3 still passed.  The images were private ones, built from the main branch, and `tie` was built to know them as a release's knows its own.  On December 25, 2026, they ran again with `tie`, the image and the server of the v0.8.7 release: 26 and 50 seconds from the command to the checked answer, and the same answer again on the Mac's CPU.  With HTTPS, `tie start`, a chat and the check of its receipt ran on December 27, 2026, on a g6.xlarge and a g5.xlarge with Qwen3-4B.  An L40S hasn't run an image with HTTPS yet.

On December 28, 2026, `tie start`, `tie verify` and `tie stop` ran on a g7.2xlarge and a g7e.2xlarge with Qwen3-4B, a private image built from the source, over HTTPS.  Both gave the five recorded answers.  The Blackwell images of Qwen3.5-4B and Gemma 4 26B-A4B haven't run on a card yet.
