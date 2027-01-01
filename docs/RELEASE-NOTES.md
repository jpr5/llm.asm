# Release notes template

The blocks that go between a release's headline and its "Since X:" list
(v0.5.4 is the model). Fill in VERSION, the AMI ids from the release's
`*.aws.txt` files and the rows, one column per region of `DIST_AMI_REGIONS`
(now us-west-2 only). The AMI block follows the public AMI switch
(`python3 scripts/site/public-amis.py`, [DISTRIBUTION.md](DISTRIBUTION.md#public-amis-the-limit-and-the-switch)).

```markdown
**Containers** (linux/amd64 + linux/arm64, cosign-signed, provenance + SBOM). Mirrored at `public.ecr.aws/jpr5/tie`.

- `ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0`
- `ghcr.io/jpr5/tie:server-qwen3-1.7b-q8_0`
- `ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m`
- `ghcr.io/jpr5/tie:server-qwen3.5-4b-q4_k_m`
- `ghcr.io/jpr5/tie:server-kev-4b-q8_0` (Kev decisions at `/v1/systemone`)
- `ghcr.io/jpr5/tie:eval-qwen3-0.6b-q8_0`
- `ghcr.io/jpr5/tie:eval-qwen3-1.7b-q8_0`
- `ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-vVERSION`, `gpu-qwen3.5-4b-q4_k_m-vVERSION` (NVIDIA GPUs, linux/amd64)
- `ghcr.io/jpr5/tie:gpu-gpt-oss-20b-mxfp4-vVERSION`, `gpu-gemma-4-26b-a4b-it-ud-q4_k_m-vVERSION`, `gpu-qwen3.8-27b-q4_k_m-vVERSION`, `gpu-qwen4-35b-a3b-ud-iq4_xs-vVERSION`, `gpu-nemotron-3.5-lightning-30b-a3b-q4_0-vVERSION`, `gpu-muse-glimmer-1.5-30b-q4_k-vVERSION`, `gpu-gemma-4-31b-it-q4_k_m-vVERSION` (NVIDIA A10G, L4, L40S, the last one L40S only; each downloads its model at the first start: `-v tie-models:/models`)
- `ghcr.io/jpr5/tie:gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION` (AMD Radeon PRO V710 on Azure, linux/amd64)
- `ghcr.io/jpr5/tie:import-vVERSION` (makes an AMI of a bare-metal image in your own AWS account)

All of them: `curl -L trustedinference.ai/images`
```

<!-- public-amis:limited (switched off)
```markdown
**AMIs** (arm64, no operating system, IMDSv2 only, owner 035136508051). Pass `TIE_API_KEY=...` in the user data. Without a token the image refuses `/v1/`. It answers with HTTPS on port 8443, with a key that it makes at each start ([how a client knows it](https://github.com/jpr5/llm.asm/blob/main/docs/build-your-own.md#https-in-a-disk-without-an-operating-system)).

| | us-west-2 |
|---|---|
| Qwen3-0.6B | ami-… |
| Qwen3-1.7B | ami-… |
| Qwen3-4B (4-bit) | ami-… |
| Qwen3.5-4B (4-bit) | ami-… |

Another region: `aws ec2 copy-image --source-region us-west-2 --source-image-id ami-… --region REGION --name NAME` copies one into your own account.

AWS lets our new account make only 5 AMIs public per region until it raises the limit (we've asked), so older releases aren't public. Any release, any region, in your own account: `docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE ghcr.io/jpr5/tie:import-vVERSION qwen3-0.6b-q8_0 --region us-west-2` prints the AMI id ([how it works](https://github.com/jpr5/llm.asm/blob/main/docs/DISTRIBUTION.md#your-own-ami)).
```

A row the release could not make public (the `public` job's summary says
which) gets "not public yet: use the import image" in place of its ids.
/public-amis:limited -->
<!-- public-amis:open -->
```markdown
**AMIs** (arm64, no operating system, IMDSv2 only, owner 035136508051). Pass `TIE_API_KEY=...` in the user data. Without a token the image refuses `/v1/`. It answers with HTTPS on port 8443, with a key that it makes at each start ([how a client knows it](https://github.com/jpr5/llm.asm/blob/main/docs/build-your-own.md#https-in-a-disk-without-an-operating-system)).

| | us-west-2 |
|---|---|
| Qwen3-0.6B | ami-… |
| Qwen3-1.7B | ami-… |
| Qwen3-4B (4-bit) | ami-… |
| Qwen3.5-4B (4-bit) | ami-… |

Another region: `aws ec2 copy-image --source-region us-west-2 --source-image-id ami-… --region REGION --name NAME` copies one into your own account.

The ten newest releases stay public. Any release, any region, made in your own account from the signed raw image: `docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE ghcr.io/jpr5/tie:import-vVERSION qwen3-0.6b-q8_0 --region us-west-2` prints the AMI id ([how it works](https://github.com/jpr5/llm.asm/blob/main/docs/DISTRIBUTION.md#your-own-ami)).
```
<!-- /public-amis:open -->

Once the release workflow publishes on Azure and Google Cloud (its `azure`
and `gcp` jobs ran; their ids are in the release's `*.azure.txt` and
`*.gcp.txt`), add this block; until then leave it out. GALLERY is the
community gallery's public name, PROJECT the Google project that holds the
images.

```markdown
**Azure and Google Cloud images** (no operating system; HTTPS on port 8443; pass `TIE_API_KEY=...` as user data). Boot one by name:

| | Azure (westus2), community gallery `GALLERY` | Google Cloud, project `PROJECT` |
|---|---|---|
| Qwen3-0.6B | `tie-qwen3-0.6b-q8_0-arm64`, `-amd64`, version `VERSION` | family `tie-qwen3-0-6b-q8-0-arm64`, `-amd64` |
| Qwen3-1.7B | `tie-qwen3-1.7b-q8_0-arm64`, `-amd64`, version `VERSION` | family `tie-qwen3-1-7b-q8-0-arm64`, `-amd64` |
| Qwen3-4B (4-bit) | `tie-qwen3-4b-q4_k_m-arm64`, `-amd64`, version `VERSION` | family `tie-qwen3-4b-q4-k-m-arm64`, `-amd64` |
| Qwen3.5-4B (4-bit) | `tie-qwen3.5-4b-q4_k_m-arm64`, `-amd64`, version `VERSION` | family `tie-qwen3-5-4b-q4-k-m-arm64`, `-amd64` |

Azure: `az vm create --image /CommunityGalleries/GALLERY/Images/tie-qwen3-0.6b-q8_0-arm64/Versions/VERSION --specialized --security-type Standard --accelerated-networking false ...`. Google: `gcloud compute instances create --image-family tie-qwen3-0-6b-q8-0-arm64 --image-project PROJECT --no-shielded-secure-boot ...`. Full commands on each model's page at trustedinference.ai.
```

```markdown
**Raw images** for Azure, Google Cloud or your own hardware are attached below, signed (`.sigstore.json`), with sha256.
```
