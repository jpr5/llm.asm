# AWS deployment templates (ECS on Graviton or x86, behind an ALB)

**Untested.** None of this has been applied to an AWS account. The files are
templates to start from, not a verified deployment. What was tested is the
server image itself (amd64 on an EC2 c7a instance, see
[docker/README.md](../../docker/README.md)), not ECS, the load balancer or
the scaling policies.

Files: `task-definition.json` (ECS task, awsvpc, the server image, non-root,
read-only root filesystem, all capabilities dropped, container health check,
awslogs) and `service.json` (`aws ecs create-service` input behind an
Application Load Balancer target group). Everything in `<...>` is a
placeholder.

## Architecture

The same two files serve both engines. Set `<CPU_ARCHITECTURE>` in
`runtimePlatform` and point `<CAPACITY_PROVIDER>` at an Auto Scaling group of
matching instances:

| `cpuArchitecture` | engine | instances |
|---|---|---|
| `ARM64` | AArch64 (needs dotprod + LSE) | Graviton2 and later: c6g/m6g/r6g, c7g/m7g/r7g, c8g/m8g/r8g, c9g (not a1) |
| `X86_64` | x86-64 (needs AVX2 + FMA + F16C) | Haswell / Zen and later: c6i/m6i/r6i, c7i/m7i/r7i, c6a/m6a/r6a, c7a/m7a/r7a (also c5/m5/c5a) |

A multi-arch image (`make image-server-multi`) gives one tag for both, and
ECS pulls the matching variant. An engine started on a CPU without the
features it needs prints one error line and exits 4, so the task fails its
health check instead of crashing on an illegal instruction. To run both
architectures side by side, register the task definition twice under two
families (for example `asm-llm-server-arm64` and `asm-llm-server-x86`) and
create one service per family.

## Instance choice

Left as a parameter. Measured decode throughput per generation (1 thread,
16 threads, best thread count) is in the
[docs/BENCHMARKS.md](../../docs/BENCHMARKS.md); `make bench-a64`
(ARM) or the x86 binary's own timing lines measure other sizes. On the
`.16xlarge` instances measured, one engine peaked at 32-48 threads
(Graviton2-4) and at 16 threads (Graviton5), not at 64. Running more than
one task per instance was not measured.

Set `<TASK_CPU_UNITS>` and `TIE_THREADS` together: with `TIE_THREADS=0` the server
passes its usable CPUs as `-t` (at most 64; affinity mask capped by a cgroup CPU quota,
if the container has one), and CPU units that are only shares do not
restrict either, so set `TIE_THREADS` explicitly to the vCPUs the task is meant
to use (and reserve that many: 1024 units per vCPU).

Memory: the engine's peak RSS with a short prompt was 631 MB without a
weight copy and 849 MB with one (which machines and thread counts make a
copy: [docker/README.md](../../docker/README.md#memory)), plus up to about
470 MB of KV cache as the context fills at `TIE_CTX_LEN=2048`. The template's
2048 MiB covers both.

## Bearer token

The server doesn't start without a token.  The task takes it as `TIE_API_KEY` from
AWS Secrets Manager.  Make one, and put the ARN it prints in
`<API_KEY_SECRET_ARN>`:

```bash
(umask 077; openssl rand -hex 32 | tr -d '\n' > api-key)
aws secretsmanager create-secret --name asm-llm-api-key --secret-string file://api-key \
  --query ARN --output text --region <REGION> --profile <PROFILE>
```

The task execution role needs `secretsmanager:GetSecretValue` on that ARN.
Clients send `Authorization: Bearer` and the token; the health checks need none.
For a server that's open to everyone who reaches the load balancer, take
`secrets` out and set `TIE_NO_API_KEY` to `1` in `environment`.

## Load balancer

- Target group: target type `ip`, protocol HTTP, port 8080, health check path
  `/readyz`, matcher 200, deregistration delay at least `TIE_SHUTDOWN_TIMEOUT`
  (e.g. 30 s), so draining tasks finish their requests.
- The templates use plain HTTP between the ALB and the task, with TLS ending
  at the ALB. For TLS up to the task, give the container `TIE_TLS_CERT` and
  `TIE_TLS_KEY` with the files mounted
  ([server/README.md](../../server/README.md#tls)) and set the target group
  and its health check to HTTPS; the container health check needs no change.
- ALB idle timeout above the longest gap a client sees: a non-streaming
  request returns only when generation ends, so set it to `TIE_REQUEST_TIMEOUT`
  (e.g. 300 s) or use `"stream": true`.
- `stopTimeout` (30 s) is above `TIE_SHUTDOWN_TIMEOUT` (25 s): ECS sends SIGTERM,
  the server drains, and only then SIGKILL.

## Scaling

Each engine serves one request at a time (one engine per task unless
`TIE_WORKERS` is set), so the useful signal is per-task load:
`asmllm_requests_in_flight + asmllm_queue_depth` from `/metrics`, divided by
`asmllm_workers` when it is above 1.
Publish both to CloudWatch (CloudWatch agent with Prometheus scraping, or an
ADOT collector sidecar) and use Application Auto Scaling target tracking on
their sum averaged over tasks, with a target below 1 (for example 0.7), plus
a step policy on 503 `queue_full` responses (`asmllm_requests_total{code="503"}`).
`ALBRequestCountPerTarget` is a weaker fallback because request durations vary
with `max_tokens`. Behind the ALB keep `TIE_QUEUE_SIZE` at the template's 4, so a
busy task answers 503 at once instead of holding requests
([server/README.md](../../server/README.md#queue-size-behind-a-load-balancer-or-on-its-own)).
Set `TIE_TRUSTED_PROXIES` to the VPC's address range, so that clients behind the
ALB take turns when the queue is full
([server/README.md](../../server/README.md#clients-take-turns)).

## Push the image to ECR

```bash
ACCOUNT=<ACCOUNT_ID> REGION=<REGION> REPO=asm-llm TAG=<TAG>
aws ecr create-repository --repository-name $REPO --region $REGION --profile <PROFILE>
aws ecr get-login-password --region $REGION --profile <PROFILE> \
  | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$REGION.amazonaws.com
make image-server-multi WEIGHTS=models/qwen3-0.6b-bf16 \
  IMAGE=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:$TAG PUSH=1
```

(one tag covering linux/amd64 and linux/arm64; `PLATFORMS=linux/arm64` or
`linux/amd64` pushes a single architecture under the same name).

Then, after filling in the placeholders:

```bash
aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.json --profile <PROFILE>
aws ecs create-service --cli-input-json file://deploy/aws/service.json --profile <PROFILE>
```

Fargate also runs these tasks, ARM64 or X86_64 (`requiresCompatibilities:
["FARGATE"]`, a valid cpu/memory pair, and no `dockerSecurityOptions`), but
the processor generation is not selectable there; on X86_64 the engine's
startup check reports a host without AVX2/FMA/F16C.
