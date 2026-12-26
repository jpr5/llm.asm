# A server that proves what it runs, with one command

`tie` creates a TIE server on a confidential VM in your own cloud account, checks its proof, asks it a question and checks the signed answer.  It is one program for Mac, Linux and Windows.

**From v0.8.7 on.**  `start` takes the images of its own release: Qwen3-4B in a container on all three clouds, and with `--gpu` on AWS Qwen3-4B and Qwen3.5-4B.  `--no-os` on Azure and Google Cloud needs [an image of your own](#an-image-of-your-own) so far.  What ran before the release, with images built for the test: on Azure the container with Qwen3-4B and Qwen3.5-4B, and `--no-os` with Qwen3-4B (December 23, 2026), and on AWS the container with Qwen3-0.6B, in us-east-2, and `--gpu` with Qwen3-4B on g5.xlarge, g6.xlarge and g6e.xlarge, in us-west-2 (December 24).  On Google Cloud the container with Qwen3-0.6B, in us-central1-a (December 24).

```bash
tie start azure --model qwen3-4b     # or google, or aws
tie list                             # what is still there
tie verify NAME                      # check it again
tie stop NAME                        # delete it
```

## What you need

- An account on Azure, Google Cloud or AWS, and that cloud's own command-line tool, signed in: `az login`, `gcloud auth login` or `aws login`.  `tie` runs that tool.  It never sees your password or a key, and it uses no shell.
- Room in your quota for 2 vCPUs.  Azure often starts at 0 for its confidential machines, and a new AWS account can start low too.  `start` looks before it creates anything, and says where to ask for more.

## What start does

1. It shows the account, the region, the machine, who may connect and the price an hour.  Then it asks.  Only `yes` creates anything.
2. It creates the machine and everything it needs under one name.  On Azure that is a resource group of its own, on Google Cloud a network of its own, on AWS a security group.  Each carries the mark `tie-start=NAME`.
3. The machine installs Docker and starts the image.  Port 8443 (https) is open to your address only.  There is no ssh and no user to log in as.  The TLS key is made in the machine, in memory.
4. It checks the proof, as `tie verify --attest` does ([what is checked](ATTESTATION.md#verifying)): a genuine AMD chip vouches for a VM, that VM says it runs this engine, this server and this model, your connection ends in it, and [it is the VM that `start` created](ATTESTATION.md#whose-machine-it-is).  Only then does it send the access token.
5. It asks a question, and checks that the signed answer is this server's.
6. It keeps the request, the answer, the evidence and the result in `~/.tie/NAME/check-TIME/`.  [They can be checked later](RECEIPTS.md#signed-receipts), when the server is gone.

If anything fails on the way, `start` deletes what it created.  If it can't, it names what is still there.  With `--keep` the machine stays when a check fails, so that you can look into it.

**It costs money until you run `tie stop`.**  `stop` deletes everything with the server's mark, looks again, and says that nothing is left, or what is.  AWS can take several minutes to end a machine with a GPU, and `stop` waits for it.  It never touches anything without that mark.

| cloud | machine | about | default place |
|---|---|---|---|
| azure | Standard_DC2as_v5 | $0.11 an hour | westus |
| google | n2d-standard-2 | $0.10 an hour | us-central1-a |
| aws | m6a.large | $0.10 an hour | us-east-2 |

These are list prices of December 2026, with the disk and the address.  On Azure `start` asks for the price of the day.

## What the proof leaves open

**Whoever has root in the VM can make it say anything about its programs.**  Nobody can log in, but whoever may change machines in your cloud account can get root, and so could someone who changes the machine's disk.

**Whoever can read the machine's settings could pass for it.**  `start` gives the machine a secret in its user data, and that secret shows that it is yours.  On Google Cloud and AWS, people who may read the user data in your account have the secret too.  On Azure the hardware's proof also names the machine, so the secret alone isn't enough.

**`tie verify NAME` works on the computer that ran `start`.**  The secret is there, in `~/.tie/NAME/server.json`.  From another computer, `tie verify --attest URL` checks what the server runs, but not whose machine it is, and a warning says so.

**Anybody who reaches the port can see the proof,** which has no secrets in it ([what it shows](ATTESTATION.md#evidence-without-a-token)).  `start` opens the port to one address.

[All limits](ATTESTATION.md#limits-and-unknowns).

**On Azure, TIE has only been tested in `westus`.**  Another region can run other firmware, and the check refuses firmware that TIE has not seen ([the list](ATTESTATION.md#azures-launch-measurements)).  `start` says so before it asks.  The check names the firmware's value.  Once [you trust it](ATTESTATION.md#azures-launch-measurements), `--snp-measurement VALUE` accepts it.  The same goes for Google Cloud with `--no-os` outside `us-central1-a`, with `--tdx-measurement`.

## Without an operating system

```bash
tie start azure --no-os --plain-http --model qwen3-4b            # or google
tie start aws --gpu g6.xlarge --plain-http --model qwen3-4b      # with an NVIDIA GPU
```

These start [the image in which only TIE runs](BAREMETAL-X86.md).  Nobody can log in, because there is nothing to log in to.  Instead of a signature, each answer gets [evidence from the hardware](RECEIPTS.md#receipts-of-the-no-os-image).

- **They have no TLS yet,** so `start` goes on only with `--plain-http`.  Others between you and the machine can read the chat and the access token, and use the server with it.  They can't change an answer that you check, and another machine in place of yours is refused.
- **With `--gpu` it is AWS's word.**  The machine isn't a confidential VM, no chip maker vouches for it, and nobody vouches for the GPU ([what it shows](ATTESTATION.md#on-awss-gpu-instances)).
- `--gpu` takes g5, g6 and g6e machines with one GPU.  `start` says which it has not been tested on.  An image from v0.8.6 or earlier has no TPM, so it can't prove anything, and `start` refuses it.
- **It starts only images that prove what they run.**  The [GPU container](../gpu/README.md#the-gpu-container) runs more models, and can't do that, so `start` doesn't start it.

| cloud | machine | about | default place |
|---|---|---|---|
| azure `--no-os` | Standard_DC2as_v5 (AMD) | $0.11 an hour | westus |
| google `--no-os` | c3-standard-4 (Intel) | $0.23 an hour | us-central1-a |
| aws `--gpu g6.xlarge` | g6.xlarge, one NVIDIA L4 | $0.84 an hour | us-west-2 |
| aws `--gpu g5.xlarge` | g5.xlarge, one NVIDIA A10G | $1.03 an hour | us-west-2 |
| aws `--gpu g6e.xlarge` | g6e.xlarge, one NVIDIA L40S | $1.89 an hour | us-west-2 |

With `--gpu`, AWS also charges once, when it makes the disk: about $0.0036 for each GB of the image, so that it fetches the image quickly.  Without that, a large model loads very slowly on a new machine.  `start` says how much it is.  The disk is ordered with 600 MB/s, for about $0.03 an hour, which is in the price above.  A g5.xlarge or g5.2xlarge can't read more than 437 MB/s, so it gets that, for $0.02.  The small machines (`xlarge`, and `2xlarge` of g5, g6 and g6e) read that fast only in bursts, half an hour a day by AWS's word, and then 87 to 250 MB/s.  That's enough for a start; a machine that you restart many times a day may start slower ([AWS's table](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-optimized.html)).  It needs an `aws` tool from May 2025 or later.

## Options

| option | |
|---|---|
| `--dry-run` | `start` and `stop`: show the commands and change nothing in the cloud.  The commands go to standard output and nothing else does, so they can be pasted into sh, bash, zsh or, on Windows, PowerShell.  `start --dry-run` writes the machine's setup file, which they use, and remembers the server: after pasting, `tie verify NAME` and `tie stop NAME` work |
| `--account NAME` | the Azure subscription, Google project or AWS account.  Without it, `start` takes the one your tool is set to, shows it and asks |
| `--yes` | don't ask.  For `start` it needs `--account` |
| `--region`, `--zone` | where.  `--zone` is for google, and for aws with `--gpu` |
| `--allow ADDRESS` | who may connect, instead of this computer: an IPv4 address, or a range such as `203.0.113.0/24` |
| `--ask TEXT` | the question |
| `--wait` | aws: when your account's limit is used up, or AWS has no such machine free, ask again every 15 seconds until there is room.  Ctrl-C stops it and deletes what was made.  The machine costs money as soon as it starts, also if you have gone away by then |
| `--plain-http` | with `--no-os` or `--gpu`: go on although the token and the chats can be read on the way |
| `--name tie-NAME` | the name, instead of one made from the model's |
| `stop NAME --cloud CLOUD --account NAME` | delete a server that was started from another computer.  On AWS also `--region`, if it isn't us-east-2 |

`~/.tie` is only for you to read: `server.json` in it holds the server's access token and its secret.  `stop` forgets the token, and keeps the secret, so that saved answers can still be checked.  `TIE_HOME` puts it elsewhere.  To learn your address, `start` asks `checkip.amazonaws.com`, unless you give `--allow`.

## Using the server

`start` and `verify` print a `curl` command.  Its file, `curl.conf`, holds the token and the key of the server that was checked, so curl talks to no other.  The API is [OpenAI's](USAGE.md).

**OpenAI's own programs, and others,** can take the server's certificate from a file.  So far that's for an image [with HTTPS of its own](ATTESTATION.md#on-aws-with-https), which is in no release: its certificate names the machine's address, inside the cloud's network and outside.  `start` and `verify` write it as `server.crt` once the machine has passed the check, and print a line that starts with `Others`:

```bash
export SSL_CERT_FILE=~/.tie/NAME/server.crt SSL_CERT_DIR=/nonexistent
export NODE_OPTIONS=--use-openssl-ca       # Node only
export OPENAI_BASE_URL=https://ADDRESS:8443/v1 OPENAI_API_KEY=$(jq -r .token ~/.tie/NAME/server.json)
```

**Set all of them, and only for this program.**  It then trusts this certificate and no other.  Many programs read the system's certificates too when `SSL_CERT_DIR` or `--use-openssl-ca` is missing.  Then somebody in between gets the token and the chat if an authority that your computer trusts, such as your company's proxy, gives them a certificate for this address.  Node's `NODE_EXTRA_CA_CERTS` has the same hole: it only adds a certificate.

Tried on Ubuntu 24.04, with ours accepted and another site's refused: OpenAI's Python client 3.76, Node 22's `fetch`, Python's `urllib`, Go and curl 8.5.  OpenAI's Node client accepted ours.  On a Mac, Go and curl use Apple's certificates, so these settings may not hold there.  **To try yours,** let it open any public https address with these settings: it has to refuse.  With curl, take `curl.conf`, which names the key itself.

**After a restart, run `tie verify NAME`.**  The server has a new TLS key then, so the old `curl.conf` and `server.crt` no longer fit, and `verify` writes new ones once the machine has passed the check.  On AWS a machine that was off and on again also has a new address, and `verify` asks AWS for it.  A machine with a GPU gives its place back while it's off: AWS can refuse to start it again when your account's limit is used up by others.

## An image of your own

```bash
scripts/tie build --row qwen3-4b-q4_k_m --form server --attest       # or a model of your own
tie start azure --image REGISTRY/NAME@sha256:… --manifest BUILD.JSON [--server-sha256 HEX]
```

The machine has to be able to pull the image without a login.  The first command only writes a file: `--push` puts the image into the registry that `REGISTRY`, `OWNER` and `IMAGE_NAME` name, or for a model of your own `--push REGISTRY/OWNER/NAME`.

Without an operating system, `--image` is your cloud's name for the image (on Google Cloud `PROJECT/IMAGE`, on AWS the AMI's id), and `--expect IMAGE.img.expect.json` says what it has to be ([how to make that file](ATTESTATION.md#on-awss-gpu-instances)).
