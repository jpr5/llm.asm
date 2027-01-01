# Kubernetes

The Helm chart in [`deploy/helm/tie`](../deploy/helm/tie) runs a server image
on any cluster with arm64 or x86-64 (AVX2) nodes. The images are multi-arch,
so the same release runs on either.

```bash
git clone --depth 1 https://github.com/jpr5/llm.asm.git
helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \
  --set model=qwen3-1.7b-q8_0
kubectl -n tie rollout status deployment/tie --timeout 15m
TOKEN=$(kubectl -n tie get secret tie -o jsonpath='{.data.api-key}' | base64 -d)
kubectl -n tie port-forward svc/tie 8080:8080 &
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

`model` is a row of [`scripts/dist/models.tsv`](../scripts/dist/models.tsv)
that ships a server image; the pod runs `ghcr.io/jpr5/tie:server-<model>`.
Each row has a preset in `values.yaml` with the memory it needs. Every value
is described in [`values.yaml`](../deploy/helm/tie/values.yaml).

## What it creates

- A Deployment, or a StatefulSet when the model downloads into a volume (below).
- A ClusterIP Service on port 8080.
- A Secret with a generated bearer token (48 characters, kept across
  upgrades), mounted as a file and passed with `TIE_API_KEY_FILE`. Every request
  but `/healthz` and `/readyz` needs it.
- A ServiceAccount with no API token mounted.
- Optional: an Ingress, a PodDisruptionBudget, a NetworkPolicy.

Your own token: `--set apiKey.existingSecret=NAME` (key `api-key`, or set
`apiKey.existingSecretKey`), or `--set apiKey.value=...`. The server reads it
at start, so restart the pods after changing it:
`kubectl -n tie rollout restart deployment/tie`. `apiKey.enabled=false`
leaves the API open to anyone who can reach the Service; the chart then sets
`TIE_NO_API_KEY=1`, without which the server does not start.

## CPUs, threads and memory

`cpu` (default 4, 16 for Qwen3.6-35B-A3B) is both the request and the limit.
The server reads the pod's CPU quota from its cgroup and runs the engine with
one thread per core of it, so `cpu` is the number of cores TIE uses: the
engine is built to use every CPU it is given, and threads beyond the quota
only compete with each other. Whole cores with equal requests and limits give
the pod the Guaranteed QoS class, and with the kubelet's `static` CPU manager
policy, cores of its own.

`memory` defaults to the model's preset: the model plus four slots of
2,048-token cache with headroom. The engine takes as long a context as the limit
holds for each of `TIE_SLOTS` requests, so raise `memory` for longer prompts.

`resources` replaces both when set. Without `limits.cpu` the chart passes
`TIE_THREADS` as `requests.cpu` rounded up; `threads` sets it outright.

Other server settings go in `env`, as in [server/README.md](../server/README.md#configuration):

```yaml
env:
  TIE_SLOTS: "8"
  TIE_CTX_LEN: "4096"
  TIE_QUEUE_SIZE: "16"
  TIE_LOG_FORMAT: json
```

## Models downloaded on first start

The Qwen3.6-35B-A3B image holds no model: on first start the server downloads
the pinned 22.1 GB file and the model's 2.0 GB guessing layer into `/models`,
checks their size and sha256, then loads them. Where only the layer can't be
had, it starts without it. For such a model the chart runs a StatefulSet with one ReadWriteOnce claim
per replica (32 GiB), so every replica downloads once and keeps the file
across restarts and upgrades. The claims stay after `helm uninstall`
(`persistence.retain`); delete them with the namespace or by hand.

```bash
helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \
  -f llm.asm/deploy/helm/tie/examples/qwen3.6-35b.yaml
kubectl -n tie logs -f statefulset/tie      # download progress
kubectl -n tie rollout status statefulset/tie --timeout 60m
```

Set `persistence.storageClass` where the cluster has no default class. A
StatefulSet does not replace a pod that keeps failing when you upgrade it:
after fixing the values, delete the pod (`kubectl -n tie delete pod tie-0`). To
share one volume, give `persistence.existingClaim` (a Deployment then mounts
it; use ReadWriteMany for more than one replica. One pod downloads and the
others wait for it, where the volume has file locks; where it has none, which the
log says, put the file into it first). Behind a proxy, add
`HTTPS_PROXY` to `env`.

`modelFile` (`url`, `sha256`, `size`, `name`) makes the server download
another file the same way. Only the download images carry a CA bundle; the
others have no certificates to check HTTPS with.

## Probes

`/healthz` answers 200 while the process runs, through the download and the
model load; `/readyz` answers 200 once the engine has loaded the model. The
liveness and startup probes use `/healthz`, so a pod still downloading or
loading is never restarted, and the readiness probe keeps it out of the
Service until `/readyz` passes.

The server gives the engine 2 minutes, plus the time to read the model's files
at 50 MB/s, to load the model.  An engine that takes longer is killed and
started again, and the pod stays unready.  For a slower disk set
`TIE_ENGINE_STARTUP_TIMEOUT` in `env`: it is used as given (the chart sets 15
minutes for two models).

A model that the GPU engine cannot run (exact mode for Qwen4, say) ends the
server with status 1, so the pod shows `CrashLoopBackOff`; the last line of
`kubectl logs --previous` says why.

## Security

The images are built from scratch and run as user 65532. The chart runs them
with a read-only root filesystem, no privilege escalation, all capabilities
dropped and the runtime's default seccomp profile; the only writable path is
the model volume.

TIE speaks plain HTTP. Keep the Service inside the cluster, or terminate TLS
at the ingress controller:

```yaml
ingress:
  enabled: true
  className: nginx
  annotations:
    nginx.ingress.kubernetes.io/proxy-read-timeout: "600"
    nginx.ingress.kubernetes.io/proxy-buffering: "off"   # streamed answers
  hosts:
    - host: tie.example.com
      paths: [{path: /, pathType: Prefix}]
  tls:
    - secretName: tie-tls
      hosts: [tie.example.com]
```

`networkPolicy.enabled=true` admits port 8080 from `networkPolicy.from`
(default: pods in the same namespace) and allows egress only to DNS and, for
a model that downloads, to port 443. Add the ingress controller's namespace to
`from` when using an Ingress.

## Choosing nodes

```yaml
nodeSelector:
  kubernetes.io/arch: arm64     # or amd64
```

[`examples/arm64.yaml`](../deploy/helm/tie/examples/arm64.yaml) and
[`examples/amd64.yaml`](../deploy/helm/tie/examples/amd64.yaml) do the same
with node affinity, with commented instance-type, toleration and AVX2 label
examples. Several replicas spread with `topologySpreadConstraints`; with
`podDisruptionBudget.enabled=true` a drain keeps `minAvailable` of them up.

## NVIDIA GPUs

The GPU container ([gpu/README.md](../gpu/README.md), "The GPU container")
runs on nodes with an A10G, L4 or L40S, or a V100 or a Blackwell card for some
files ([which image, which release](../gpu/README.md#the-gpu-container)), NVIDIA's
kernel driver, container toolkit and [device plugin](https://github.com/NVIDIA/k8s-device-plugin). Install
the chart with [`examples/nvidia-gpu.yaml`](../deploy/helm/tie/examples/nvidia-gpu.yaml), which
asks for one `nvidia.com/gpu` a pod:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # newest release
helm install tie deploy/helm/tie --namespace tie --create-namespace \
  -f deploy/helm/tie/examples/nvidia-gpu.yaml \
  --set image.tag=gpu-qwen3-4b-q4_k_m-$V
```

For Qwen3.5-4B, set `model=qwen3.5-4b-q4_k_m` and
`image.tag=gpu-qwen3.5-4b-q4_k_m-$V`.  The images that
[download their model](../gpu/README.md#images-that-download-their-model) need a volume and more
memory: use [`examples/nvidia-gpu-download.yaml`](../deploy/helm/tie/examples/nvidia-gpu-download.yaml)
instead.  For another model, build the image
([gpu/README.md](../gpu/README.md#the-gpu-container)), push it to a registry of
yours, and set `image.repository=REPOSITORY,image.tag=TAG`.

Where NVIDIA's runtime is not the nodes' default one, as on k3s, add
`--set runtimeClassName=nvidia` (and give the device plugin's DaemonSet the
same class). The chart's security settings are the CPU images': user
65532, read-only root, no capability. One pod takes one whole GPU and serves
one request at a time; `replicaCount` adds GPUs.

A Tesla V100 node takes the same chart and image.  It needs NVIDIA's 580 driver
in its proprietary form, and runs fewer files ([gpu/README.md](../gpu/README.md#the-gpu-container),
"Tesla V100"); with any other, the container stops and its log says why.  In a
cluster with several kinds of GPU, choose the node with a `nodeSelector`.

Run on December 22, 2026: k3s v1.37.4 on one A10G (AWS g5.xlarge), NVIDIA's
driver 610.43.02, device plugin v0.18.0, Qwen3-4B Q4_K_M: the pod turned ready
and answered a chat request. Not run: a V100 node (the container has run on a
V100 under Docker, with the chart's user and restrictions), a managed cluster,
more than one GPU or node, time-slicing, MIG.

## AMD Radeon PRO V710

The V710 container ([GPU-AMD.md](GPU-AMD.md#the-container)) on an Azure node of
size Standard_NV24ads_V710_v5.  Releases later than v0.8.6 have the image, as
`gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION`; until one is out, build it and push it to a
registry of yours.  Prepare each node with `scripts/gpu/v710-host.sh` at every boot, label it, and
install the chart with [`examples/amd-v710.yaml`](../deploy/helm/tie/examples/amd-v710.yaml):

```bash
kubectl label node NODE tie.v710=ready
helm install tie deploy/helm/tie --namespace tie --create-namespace \
  -f deploy/helm/tie/examples/amd-v710.yaml \
  --set image.tag=gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION     # yours: image.repository=REPOSITORY,image.tag=TAG
```

The example runs one privileged pod a node, as root: Kubernetes has no device
plugin that hands out this kind of device.  Keep such nodes for TIE, and the
namespace has to allow privileged pods.  Not run on a cluster yet; CI renders it.

## Pinning a release

From the repository, the chart runs the moving `server-<model>` tag. Pin a
release with `--set image.tag=server-<model>-v<release>`, or a digest with
`image.digest`. The chart published with each release (below) pins its own
release's tags.

## Published chart

Each release tag also pushes the chart to
`oci://ghcr.io/jpr5/charts/tie`, versioned as the release and signed with
the same keyless identity as the images:

```bash
helm install tie oci://ghcr.io/jpr5/charts/tie --version <release> \
  --namespace tie --create-namespace --set model=qwen3-0.6b-q8_0
```

## Tested

CI (`.github/workflows/helm.yml`) lints the chart, renders it for every
model, validates every optional object against a kind API server, and on
kind clusters on x86-64 and arm64 runners installs Qwen3-0.6B, waits for it
to be ready, checks a chat answer and that requests without the token or with
a wrong one get 401, and runs `helm test`. It also installs the download path:
the Qwen3.6 image with Qwen3.5-2B's 2 GB file in place of its own, which runs
as a StatefulSet that downloads into its claim through the NetworkPolicy and
turns ready, refuses a pod in another namespace, and after an upgrade starts
from the file already in its claim. Not tested: the 22.1 GB file, an Ingress
controller in front, and managed clusters (EKS, AKS, GKE).
