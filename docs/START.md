# A server that proves what it runs, with one command

`tie` creates a TIE server on a confidential VM in your own cloud account, checks its proof, asks it a question and checks the signed answer.  It is one program for Mac, Linux and Windows.

**From v0.8.7 on.**  `start` takes the images of its own release: Qwen3-4B in a container on all three clouds, and with `--gpu` on AWS Qwen3-4B, Qwen3.5-4B and [larger models](#without-an-operating-system).  `--no-os` on Azure and Google Cloud needs [an image of your own](#an-image-of-your-own) so far.  What ran before the release, with images built for the test: on Azure the container with Qwen3-4B and Qwen3.5-4B, and `--no-os` with Qwen3-4B (December 23, 2026), and on AWS the container with Qwen3-0.6B, in us-east-2, and `--gpu` with Qwen3-4B on g5.xlarge, g6.xlarge and g6e.xlarge, in us-west-2 (December 24).  On Google Cloud the container with Qwen3-0.6B, in us-central1-a (December 24).

```bash
tie start azure --model qwen3-4b     # or google, or aws
tie start aws --model gpt-oss-20b    # a model that needs an NVIDIA GPU: shows the two ways
tie list                             # what is still there
tie verify NAME                      # check it again
tie stop NAME                        # delete it
```

## Get `tie`

Each release has it, from v0.8.7 on: `tie-macos-arm64`, `tie-macos-amd64`, `tie-linux-amd64`, `tie-linux-arm64` and `tie-windows-amd64.exe`.  In `zsh` or `bash`:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # newest release
F=tie-macos-arm64                                                                                             # your system's
curl -fL --remote-name-all https://github.com/jpr5/llm.asm/releases/download/$V/$F{,.sigstore.json}
cosign verify-blob --bundle $F.sigstore.json $F \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  && chmod +x $F && mv $F tie && ./tie version
```

`Verified OK` says that this repository's release workflow made the file, for that version.  Without it, don't use the file.  It takes [cosign](https://docs.sigstore.dev/cosign/system_config/installation/) 3.1.3 or newer, or 2.6.5 or newer of the 2.x line.  Then move `tie` to a folder in your `PATH`.  On a Mac use `curl`, not the browser: macOS stops programs that a browser downloaded.

**Trust in `tie` is where all the rest starts.**  What each image has to prove is built into it, so you need no other file.

## What you need

- An account on Azure, Google Cloud or AWS, and that cloud's own command-line tool, signed in: `az login`, `gcloud auth login` or `aws login`.  `tie` runs that tool.  It never sees your password or a key, and it uses no shell.
- Room in your quota for 2 vCPUs.  Azure often starts at 0 for its confidential machines, and a new AWS account can start low too.  `start` looks before it creates anything, and says where to ask for more.
- For `--gpu` on AWS: 4 vCPUs of "Running On-Demand G and VT instances".  AWS's default is 0, and it decides about more, so ask first.
- [In a company's AWS account](#in-a-companys-aws-account): a default VPC or a subnet of yours, and the rights below.

## What start does

1. It shows the account, the region, the machine, who may connect and the price an hour.  Then it asks.  Only `yes` creates anything.
2. It creates the machine and everything it needs under one name.  On Azure that is a resource group of its own, on Google Cloud a network of its own, on AWS a security group.  Each carries the mark `tie-start=NAME`, and a second one, `tie-run=NUMBER`, that no other start has.  On Azure the group is called NAME and the start of that number.  Marks only help to find these things, because others in the account can write them too: `tie` knows what is its own by the ids that the cloud gave them, which it keeps in `~/.tie/NAME`, or by what a cloud never changes once a thing is made.
3. The machine installs Docker and starts the image.  Port 8443 (https) is open to your address only.  There is no ssh and no user to log in as.  The TLS key is made in the machine, in memory.
4. It checks the proof, as `tie verify --attest` does ([what is checked](ATTESTATION.md#verifying)): a genuine AMD chip vouches for a VM, that VM says it runs this engine, this server and this model, your connection ends in it, and [it is the VM that `start` created](ATTESTATION.md#whose-machine-it-is).  Only then does it send the access token.
5. It asks a question, and checks that the signed answer is this server's.
6. It keeps the request, the answer, the evidence and the result in `~/.tie/NAME/check-TIME/`.  [They can be checked later](RECEIPTS.md#signed-receipts), when the server is gone.

If anything fails on the way, `start` deletes what it created.  If it can't, it names what is still there.  With `--keep` the machine stays when a check fails, so that you can look into it.

**It costs money until you run `tie stop`,** or until [the time that you give it](#a-machine-that-ends-by-itself) is over.  `start` says what an hour and a day cost.  `stop` deletes what `start` made for this server, and nothing that only has its name or a copy of its marks, looks again, and says that nothing is left, or what is.  AWS can take several minutes to end a machine with a GPU, and `stop` waits for it.  What it leaves alone, it names.

| cloud | machine | about | default place |
|---|---|---|---|
| azure | Standard_DC2as_v5 | $0.11 an hour | westus |
| google | n2d-standard-2 | $0.10 an hour | us-central1-a |
| aws | m6a.large | $0.10 an hour | [your region](#where-it-runs-on-aws), or us-east-2 |

These are list prices of December 2026, with the disk and the address.  On Azure `start` asks for the price of the day.  In other regions AWS often charges more, and `start` shows that region's price.

## Where it runs on AWS

Without `--region`, `start` takes the region that your `aws` command is set to, if that has what the server needs.  If not, it takes one that has, in your part of the world if there is one, and says so before anything else.

| | regions |
|---|---|
| `--gpu`, with a proof | us-west-2, where our images are, or [with a copy of your own](#an-image-in-another-region) |
| `--no-proof` | every region where AWS has the machine |
| neither, on a confidential VM | us-east-2 and eu-west-1: AWS has AMD SEV-SNP in no other |

- **To stay in the EU:** without a GPU it runs in eu-west-1, with its proof.  With a GPU only `--no-proof` runs there so far, for example in eu-central-1 or eu-north-1.  eu-west-1 has g5 machines only: add `--gpu g5.xlarge`.
- **The machine is where your chats are.**  When `start` can't stay in your part of the world, it says that too.  With `--yes` it then refuses, unless you name the `--region` yourself.
- Your account's limit for machines with a GPU is one per region, and 0 in most.
- **`start` finds out first, and creates nothing** when the region doesn't have the image or the machine, or your account's limit there is too small.  It says which of these it is, where the image or the machine is, and how to ask AWS for a larger limit.

### An image in another region

The images without an operating system for GPUs are in our AWS account, in us-west-2.  AWS starts a machine only from an image in the same region, so elsewhere a copy has to be there first.

```bash
tie start aws --model qwen3-4b --gpu auto --region eu-central-1 --copy-image
```

**It works with our images from v0.8.9 on.**  AWS lets another account copy an image only if the snapshot behind it is shared too.  `start` looks first: if it isn't, it says so and creates nothing.  Nobody outside our account has tried a copy yet.

- **What happens:** AWS copies the image into your own account in that region.  Then the machine starts from the copy.  Before you say yes, `start` shows the size and what the copy costs a month.
- **What it costs:** AWS's price for a snapshot, by the GB, for as long as the copy is there.  In eu-central-1 that's $0.054 a GB each month: at most $0.16 for Qwen3-4B (3 GB) and $0.92 for Gemma 4 26B-A4B (17 GB).
- **It stays.**  `tie stop` deletes the server and leaves the copy, and the next `start` there takes it, without `--copy-image`.  `stop` prints the command that deletes it.  A newer release needs a copy of its own.
- **You don't have to trust the copy.**  The machine proves what it runs, against the values of our release that are built into `tie`.  And `start` takes an image in your account only when AWS says that it was copied from ours: the machine has its access token before it proves anything, and an image with the same name could be anybody's who may make images there.

Without a copy, `--no-proof` runs in every region that has the machine.  Or [build the image yourself](build-your-own.md) as an AMI in your region (`tie build --ami`), and start it with `--image`.

## A machine that ends by itself

```bash
tie start aws --model qwen3-4b --off-after 2h
```

Without `--off-after` a machine runs until you stop it.  With it the machine ends that long after its start, also when your computer is off or somewhere else.  It takes 10 minutes to 6 days, such as `90m`, `2h` or `3d`.

| cloud | who ends it | what's left |
|---|---|---|
| aws | the machine switches itself off, and AWS then deletes it with its disk | its firewall rule, which costs nothing |
| google | Google Cloud deletes the machine and its disk, whatever runs on it | its network, which costs nothing |
| azure | Azure switches it off.  From 1 hour to 23 hours only, because Azure's own switch is a time of day | everything but the running machine: about $0.20 a day for the disk and the address |

`tie stop NAME` removes what's left.  The answers and proofs in `~/.tie/NAME` stay either way.  A machine that you turn off and on again on AWS counts from its last start.

On December 25, 2026 it was tried on AWS, on a g6.xlarge with `--off-after 10m`: with `--gpu` and with `--no-proof` the machine ended by itself 10 to 11 minutes after its start.  On AWS without a GPU, on Google Cloud and on Azure it hasn't been tried yet.

## What the proof leaves open

**Whoever has root in the VM can make it say anything about its programs.**  Nobody can log in, but whoever may change machines in your cloud account can get root, and so could someone who changes the machine's disk.

**Whoever can read the machine's settings could pass for it.**  `start` gives the machine a secret in its user data, and that secret shows that it is yours.  On Google Cloud and AWS, people who may read the user data in your account have the secret too.  On Azure the hardware's proof also names the machine, so the secret alone isn't enough.

**`tie verify NAME` works on the computer that ran `start`.**  The secret is there, in `~/.tie/NAME/server.json`.  From another computer, `tie verify --attest URL` checks what the server runs, but not whose machine it is, and a warning says so.

**Anybody who reaches the port can see the proof,** which has no secrets in it ([what it shows](ATTESTATION.md#evidence-without-a-token)).  `start` opens the port to one address.  An image without an operating system that you start yourself shows it only to who has the token, unless its user data has `TIE_ATTEST_OPEN=1`.

[All limits](ATTESTATION.md#limits-and-unknowns).

**On Azure, TIE has only been tested in `westus`.**  Another region can run other firmware, and the check refuses firmware that TIE has not seen ([the list](ATTESTATION.md#azures-launch-measurements)).  `start` says so before it asks.  The check names the firmware's value.  Once [you trust it](ATTESTATION.md#azures-launch-measurements), `--snp-measurement VALUE` accepts it.  The same goes for Google Cloud with `--no-os` outside `us-central1-a`, with `--tdx-measurement`.

## Without an operating system

```bash
tie start azure --no-os --model qwen3-4b            # or google
tie start aws --gpu g6.xlarge --model qwen3-4b      # with an NVIDIA GPU
tie start google --gpu g4-standard-48 --image PROJECT/IMAGE --expect FILE   # with an NVIDIA GPU in confidential mode
```

These start [the image in which only TIE runs](BAREMETAL-X86.md).  Nobody can log in, because there is nothing to log in to.  Instead of a signature, each answer gets [evidence from the hardware](RECEIPTS.md#receipts-of-the-no-os-image).

- **The connection is HTTPS,** from v0.9.0 on.  The machine makes its key at each start, and the evidence names it, so `start` sends the token only to the machine that passed.  After a restart, run `tie verify NAME` again.  [What this HTTPS holds and what it doesn't](SECURITY.md#https-in-the-image).
- **On Google Cloud `--gpu` is a confidential VM whose GPU is in confidential mode too,** and NVIDIA vouches for the GPU: [step by step](CONFIDENTIAL-GPU.md).  No release has its image yet, so it needs [one of your own](CONFIDENTIAL-GPU.md#an-image-of-your-own).
- **On AWS with `--gpu` it is AWS's word.**  The machine isn't a confidential VM, no chip maker vouches for it, and nobody vouches for the GPU ([what it shows](ATTESTATION.md#on-awss-gpu-instances)).
- **Models with `--gpu`:** `qwen3-4b` and `qwen3.5-4b`.  From v0.8.9 on also `gpt-oss-20b`, `gemma-4-26b-a4b-it` and, on the L40S, `qwen3.8-27b`.  From v0.9.0 on also `qwen4-35b-a3b` and `muse-glimmer-1.5-30b`.  Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies to Muse Glimmer.
- **On NVIDIA's Blackwell cards,** from v0.9.1 on: `qwen3-4b` on g7 and g7e, `qwen3.5-4b` on g7e, and `gemma-4-26b-a4b-it` on g7.  These machines start at `2xlarge`.
- `--gpu` takes g5, g6, g6e, g7 and g7e machines with one GPU.  `start` says which it has not been tested on.  An image from v0.8.6 or earlier has no TPM, so it can't prove anything, and `start` refuses it.
- **`--gpu auto` takes the machine that suits the model:** the cheapest one whose card writes 20 tokens a second or more with it.  A card that hasn't run the model is refused, and `start` says which have.

| cloud | machine | about | default place |
|---|---|---|---|
| azure `--no-os` | Standard_DC2as_v5 (AMD) | $0.11 an hour | westus |
| google `--no-os` | c3-standard-4 (Intel) | $0.23 an hour | us-central1-a |
| aws `--gpu g6.xlarge` | g6.xlarge, one NVIDIA L4 | $0.84 an hour | [us-west-2](#where-it-runs-on-aws) |
| aws `--gpu g5.xlarge` | g5.xlarge, one NVIDIA A10G | $1.03 an hour | us-west-2 |
| aws `--gpu g6e.xlarge` | g6e.xlarge, one NVIDIA L40S | $1.89 an hour | us-west-2 |
| aws `--gpu g7.2xlarge` | g7.2xlarge, one NVIDIA RTX PRO 4500 Blackwell | $2.55 an hour | us-west-2 |
| aws `--gpu g7e.2xlarge` | g7e.2xlarge, one NVIDIA RTX PRO 6000 Blackwell | $3.39 an hour | us-west-2 |
| google `--gpu g4-standard-48` | g4-standard-48 (AMD), one NVIDIA RTX PRO 6000 | $5.03 an hour, $2.02 with `--spot` | us-central1-f |

On AWS with `--gpu`, AWS also charges once, when it makes the disk: about $0.0036 for each GB of the image, so that it fetches the image quickly.  Without that, a large model loads very slowly on a new machine.  `start` says how much it is.  The disk is ordered with 600 MB/s, for about $0.03 an hour, which is in the price above.  A g5.xlarge or g5.2xlarge can't read more than 437 MB/s, so it gets that, for $0.02.  The small machines (`xlarge`, and `2xlarge` of g5, g6, g6e and g7e) read that fast only in bursts, half an hour a day by AWS's word, and then 87 to 250 MB/s.  That's enough for a start; a machine that you restart many times a day may start slower ([AWS's table](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-optimized.html)).  It needs an `aws` tool from May 2025 or later.

## With an NVIDIA GPU, without a proof

```bash
tie start aws --no-proof --model gpt-oss-20b
```

This starts [the GPU container](../gpu/README.md#images-that-download-their-model) on Ubuntu with NVIDIA's driver, for models that have no image without an operating system, such as Nemotron 3.5 Lightning and Gemma 4 31B, and for fast mode.  From v0.8.9 on, on AWS.

| | `--gpu auto` | `--no-proof` |
|---|---|---|
| What runs | [the image in which only TIE runs](ATTESTED-GPU.md) | Ubuntu, NVIDIA's driver, Docker, the GPU container |
| It proves what it runs, and which answers are its own | yes, by AWS's word | **no** |
| Others on the way can read the chats and the token | no, it has HTTPS | no, it has HTTPS |
| Mode | exact | fast |
| Start | about a minute | about 2 to 5 minutes, most of it the model's download |

- **You still know whose machine answers.**  The machine makes its TLS key itself and shows its fingerprint on its console, which only your AWS account can read.  `start` compares it with the connection before it sends the token, and `curl.conf` holds it.  `tie verify NAME` does the same again, says `NOT verified` and ends with status 1: status 0 is for a proof that passed.
- **The machine is the one whose id AWS gave to `start`,** not one that has its name.  A server from `--dry-run`, or from `tie` v0.9.3 or before, has no id here: `tie verify NAME --instance i-…`, with the id that the command `run-instances` printed or AWS's console shows.
- **You trust your account and the image.**  `start` names the image by its digest, so nobody can swap it in the registry.  Nothing shows what runs on the machine later.
- There is no ssh and no login here either.  The model stays on the machine's disk.
- Without `--gpu TYPE` it takes these machines:

| model | machine | about |
|---|---|---|
| qwen3-4b, qwen3.5-4b, gpt-oss-20b, gemma-4-26b-a4b-it, nemotron-3.5-lightning-30b-a3b, qwen4-35b-a3b | g6.xlarge (L4) | $0.84 an hour |
| qwen3.8-27b, muse-glimmer-1.5-30b | g5.xlarge (A10G) | $1.03 an hour |
| gemma-4-31b-it | g6e.xlarge (L40S) | $1.89 an hour |

  With `--gpu g6e.xlarge` they all run on an L40S, faster, for $1.89 an hour.
- A GPU container of your own: `--image REGISTRY/NAME@sha256:… --gpu g6.xlarge`.

Run on December 25, 2026 in us-west-2, from a Mac, with v0.8.7's containers and a `tie` built from source that knows them: gpt-oss-20b on a g6.xlarge, Qwen3.8-27B on a g5.xlarge and Qwen4-35B-A3B on a g6e.xlarge, each answered its question 2 to 5 minutes after the command.  With Qwen3-4B on a g6.xlarge the machine was turned off and on again, and `tie verify` found it at its new address with its new key.  `tie stop` left nothing of the four.

## Options

| option | |
|---|---|
| `--dry-run` | `start` and `stop`: show the commands and change nothing in the cloud.  The commands go to standard output and nothing else does, so they can be pasted into sh, bash, zsh or, on Windows, PowerShell.  `start --dry-run` writes the machine's setup file, which they use, and remembers the server: after pasting, `tie verify NAME` and `tie stop NAME` work |
| `--account NAME` | the Azure subscription, Google project or AWS account.  Without it, `start` takes the one your tool is set to, shows it and asks |
| `--yes` | don't ask.  For `start` it needs `--account` |
| `--off-after TIME` | [end the machine by itself](#a-machine-that-ends-by-itself), for example after `2h` |
| `--subnet ID` | aws: a subnet of yours, [for an account without a default network](#in-a-companys-aws-account) |
| `--region`, `--zone` | where ([on AWS](#where-it-runs-on-aws)).  `--zone` is for google, and for aws with `--gpu` or `--no-proof` |
| `--copy-image` | aws with `--gpu`: [copy the image into your account](#an-image-in-another-region), in a region where TIE has none |
| `--token-of NAME` | take over the access token of a server of yours, [to replace it](#a-newer-release) |
| `--allow ADDRESS` | who may connect, instead of this computer: an IPv4 address, or a range such as `203.0.113.0/24` |
| `--ask TEXT` | the question |
| `--wait` | aws and google: when your account's limit is used up, or AWS has no such machine free, ask again every 15 seconds until there is room.  Ctrl-C stops it and deletes what was made.  The machine costs money as soon as it starts, also if you have gone away by then |
| `--gpu TYPE` | the machine: on aws for example `g6.xlarge`, on google `g4-standard-48`, or `auto` |
| `--spot` | google with `--gpu`: a cheaper machine, which Google can take back at any time |
| `--no-proof` | aws: a machine with an NVIDIA GPU that [proves nothing](#with-an-nvidia-gpu-without-a-proof) |
| `--plain-http` | for an image without HTTPS, such as those up to v0.8.9 or [one that you built so](build-your-own.md): go on although the token and the chats can be read on the way.  With the others it changes nothing |
| `--name tie-NAME` | the name, instead of one made from the model's |
| `stop NAME --cloud CLOUD --account NAME` | delete a server that was started from another computer.  On AWS also `--region`, if it isn't us-east-2 |

`~/.tie` is only for you to read: `server.json` in it holds the server's access token and its secret.  `stop` forgets the token, and keeps the secret, so that saved answers can still be checked.  `TIE_HOME` puts it elsewhere.  To learn your address, `start` asks `checkip.amazonaws.com`, unless you give `--allow`.  `verify` asks it too, when the server doesn't answer.

## Using the server

`start` and `verify` print a `curl` command.  Its file, `curl.conf`, holds the token and the key of the server that was checked, so curl talks to no other.  The API is [OpenAI's](USAGE.md).

**OpenAI's own programs, and others,** can take the server's certificate from a file.  That's for the images [without an operating system](#without-an-operating-system): their certificate names the machine's address, inside the cloud's network and outside.  `start` and `verify` write it as `server.crt` once the machine has passed the check, and print a line that starts with `Others`:

```bash
export SSL_CERT_FILE=~/.tie/NAME/server.crt SSL_CERT_DIR=/nonexistent
export NODE_OPTIONS=--use-openssl-ca       # Node only
export OPENAI_BASE_URL=https://ADDRESS:8443/v1 OPENAI_API_KEY=$(jq -r .token ~/.tie/NAME/server.json)
```

**Set all of them, and only for this program.**  It then trusts this certificate and no other.  Many programs read the system's certificates too when `SSL_CERT_DIR` or `--use-openssl-ca` is missing.  Then somebody in between gets the token and the chat if an authority that your computer trusts, such as your company's proxy, gives them a certificate for this address.  Node's `NODE_EXTRA_CA_CERTS` has the same hole: it only adds a certificate.

Tried on Ubuntu 24.04, with ours accepted and another site's refused: OpenAI's Python client 3.76, Node 22's `fetch`, Python's `urllib`, Go and curl 8.5.  OpenAI's Node client accepted ours.  On a Mac, Go and curl use Apple's certificates, so these settings may not hold there.  **To try yours,** let it open any public https address with these settings: it has to refuse.  With curl, take `curl.conf`, which names the key itself.

**After a restart, run `tie verify NAME`.**  The server has a new TLS key then, so the old `curl.conf` and `server.crt` no longer fit, and `verify` writes new ones once the machine has passed the check.  On AWS a machine that was off and on again also has a new address, and `verify` asks AWS for it.  A machine with a GPU gives its place back while it's off: AWS can refuse to start it again when your account's limit is used up by others.

**To keep a server for weeks,** see [below](#a-server-that-you-keep).

**When your own address has changed,** the server doesn't let you in any more.  `tie verify NAME` says so, and on AWS it prints the command that lets the new address in.  A company's network can have several addresses and use another one each time: give their range with `--allow`.

**A name is for one server.**  After `tie stop` its directory keeps the proofs, so `start` doesn't take the name again, unless it was only for a `--dry-run`.

## A server that you keep

| | |
|---|---|
| Turn it off and on again | works.  On AWS it has a new address then, unless you give it [one of its own](#an-address-that-stays).  Run `tie verify NAME` afterwards |
| Another access token | [start another server](#a-newer-release), without `--token-of`.  A server's token can't be changed from outside, because nobody can log in to it |
| A newer release | [start another server](#a-newer-release) beside it.  A running one is never changed |

While a machine is off, AWS charges for its disk and for an address of its own, not for the machine:

```bash
R=us-west-2                                             # its region, from "tie list"
I=$(aws ec2 describe-instances --region $R --filters Name=tag:tie-start,Values=NAME \
    Name=instance-state-name,Values=running,stopped --query 'Reservations[].Instances[].InstanceId' --output text)
aws ec2 stop-instances --region $R --instance-ids $I    # off
aws ec2 start-instances --region $R --instance-ids $I   # on again
tie verify NAME
```

Don't use `aws ec2 terminate-instances`: that deletes it.  With `--off-after` the time starts anew.

### An address that stays

On AWS, take an address (an "Elastic IP"), and give it to the server:

```bash
A=$(aws ec2 allocate-address --region $R --query AllocationId --output text)
aws ec2 associate-address --region $R --allocation-id $A --instance-id $I
tie verify NAME                                         # finds it there
```

It's yours until you give it back, and `tie stop` doesn't: `aws ec2 release-address --region $R --allocation-id $A`.  AWS charges $0.005 an hour for it, also while the server is off.

### A newer release

Get the new `tie`, start a second server with it, and stop the old one when the new one is good:

```bash
tie start aws --model qwen3-4b --name tie-new --token-of tie-old
aws ec2 associate-address --region $R --allocation-id $A --instance-id $NEW --allow-reassociation   # with an address of its own
tie verify tie-new
tie stop tie-old
```

- `$NEW` is the new machine's id, found like `$I` above.  Until you move the address, the old server answers there.
- With `--token-of` your programs go on with the same token.  Leave it out to change the token.
- **With HTTPS they also need the new server's key:** each server makes its own, and a new one at each start.  It's in the new `curl.conf`.
- For a while both servers cost money, and with a GPU your account's limit has to have room for both.

## In a company's AWS account

- **It uses the region's default VPC,** and the machine gets a public address.  When there's no default VPC, name a subnet of yours: `--subnet subnet-0123456789abcdef0`.  It needs an internet gateway, which `start` checks.  Where a company forbids public addresses, `start` doesn't work.  Azure and Google Cloud need no such option: there `start` makes a network of its own.
- **The limit for machines with a GPU is 0 in a new account.**  `start` looks at it first, and prints the number to ask for, the page to ask on and the command.
- **If your account allows only approved images,** allow the owner of ours, `035136508051`.  They're only in us-west-2.  Without `--gpu` the machine starts from Canonical's Ubuntu 24.04.
- **The rights.**  With these and no others, `tie start aws --gpu` and `tie stop` ran, on December 25, 2026.  `ec2:DescribeInstanceTypeOfferings` came later: with it `start` says when a region has no such machine, and without it AWS says so, after the first step.  With `--subnet` it also needs `ec2:DescribeSubnets`, and reads `ec2:DescribeRouteTables` if it may.  `start` without `--gpu` also reads one public parameter, for Ubuntu's newest image (`ssm:GetParameters`); that wasn't tried with so few rights.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "Look", "Effect": "Allow", "Resource": "*",
     "Action": ["ec2:DescribeVpcs", "ec2:DescribeImages", "ec2:DescribeInstances", "ec2:DescribeVolumes",
                "ec2:DescribeSecurityGroups", "ec2:DescribeInstanceTypeOfferings",
                "servicequotas:GetServiceQuota"]},
    {"Sid": "Create", "Effect": "Allow", "Resource": "*",
     "Action": ["ec2:CreateSecurityGroup", "ec2:RunInstances"]},
    {"Sid": "Mark", "Effect": "Allow", "Resource": "*", "Action": "ec2:CreateTags",
     "Condition": {"StringEquals": {"ec2:CreateAction": ["CreateSecurityGroup", "RunInstances"]}}},
    {"Sid": "OnlyWhatStartMade", "Effect": "Allow", "Resource": "*",
     "Action": ["ec2:AuthorizeSecurityGroupIngress", "ec2:GetConsoleOutput", "ec2:TerminateInstances",
                "ec2:DeleteVolume", "ec2:DeleteSecurityGroup"],
     "Condition": {"Null": {"aws:ResourceTag/tie-start": "false"}}}
  ]
}
```

For `--copy-image` it also needs `ec2:DescribeSnapshots` and `ec2:CopyImage`, and `ec2:CreateTags` when `ec2:CreateAction` is `CopyImage`.  To delete the copy: `ec2:DeregisterImage` and `ec2:DeleteSnapshot`.  Those weren't tried with so few rights.

The last part covers only what has the mark `tie-start`.  `Create` lets its holder start any machine; your administrator may want to narrow it to a region and to machine types.

## An image of your own

```bash
export TIE_PROJECT=tie TIE_OWNER=me TIE_COPYRIGHT_NOTICE='Copyright (c) 2026 NAME'     # --row needs them, a model of your own doesn't
tie build --row qwen3-4b-q4_k_m --form server       # or a model of your own
tie start azure --image REGISTRY/NAME@sha256:… --manifest BUILD.JSON [--server-sha256 HEX]
```

The machine has to be able to pull the image without a login.  The first command only writes a file: `--push` puts the image into the registry that `TIE_REGISTRY`, `TIE_OWNER` and `TIE_IMAGE_NAME` name, or for a model of your own `--push REGISTRY/OWNER/NAME`.

A container needs its digest, and an image on AWS its id: under a name alone there could be another image by now, and the machine has its access token before it proves what it runs.

Without an operating system, `--image` is your cloud's name for the image (on Google Cloud `PROJECT/IMAGE`, which doesn't go with `--token-of`, on AWS the AMI's id), and `--expect IMAGE.img.expect.json` says what it has to be ([how to make that file](ATTESTATION.md#on-awss-gpu-instances)).
