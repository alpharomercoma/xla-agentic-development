# Provisioning

## The deprecation that changes the default answer

The Cloud TPU API — `gcloud compute tpus tpu-vm create` — is **no longer under active
development**, and it is **not supported on tpu7x (Ironwood) or later**. Google's own
management docs now steer users to Compute Engine or GKE.

It still works for v4 through v6e, and it appears in almost every tutorial, so it is the
path a model reaches for by default. Use it only when the user already has that workflow
and is on v4–v6e; never emit it for tpu7x.

## Compute Engine (single development VM)

```bash
gcloud compute tpus tpu-vm create my-tpu \
  --zone=us-central2-b \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite

gcloud compute tpus tpu-vm ssh my-tpu --zone=us-central2-b
```

Remember that `v5litepod-8` is **8 chips** while `v4-8` is **4 chips** — see
`naming-traps.md` before sizing anything.

Delete when finished; TPU VMs bill while they exist, not while they compute:

```bash
gcloud compute tpus tpu-vm delete my-tpu --zone=us-central2-b
```

## Queued resources (capacity you cannot get on demand)

TPU capacity is frequently unavailable for immediate creation. A queued resource requests
it and waits rather than failing:

```bash
gcloud compute tpus queued-resources create my-qr \
  --node-id=my-tpu \
  --zone=us-central2-b \
  --accelerator-type=v5litepod-8 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --spot
```

`--spot` gives preemptible pricing; the job can be reclaimed at any time, so checkpoint
frequently. `--reserved` uses a committed reservation. `--valid-until-duration` bounds how
long the request stays queued.

Check status with `gcloud compute tpus queued-resources describe my-qr --zone=...`; the
node does not exist until the request reaches `ACTIVE`.

## GKE (production)

Add a TPU node pool to an existing cluster:

```bash
gcloud container node-pools create tpu-pool \
  --cluster=my-cluster \
  --zone=us-central2-b \
  --machine-type=ct5lp-hightpu-8t \
  --num-nodes=1
```

Pods request chips through `google.com/tpu` resource limits and a node selector for the
topology. GKE handles restarts and rescheduling, which matters for long training runs —
a bare VM that gets preempted simply stops.

Note that vLLM-on-TPU under GKE has historically lacked multi-host serving support; verify
before designing around it.

## Regions and availability

TPU generations are available in different zones, and availability shifts. Query rather
than assuming:

```bash
gcloud compute tpus accelerator-types list --zone=us-central2-b
gcloud compute tpus locations list
```

If creation fails with a quota error, the fix is a quota increase request, not a retry.
`RESOURCE_EXHAUSTED` on creation means no capacity right now — use a queued resource.

## Choosing a generation

| Need | Generation |
|---|---|
| Cheapest inference | v5e |
| Balanced training and inference | v6e |
| Largest memory per chip, big models | v5p or tpu7x |
| Highest throughput inference | tpu7x |
| Whatever is available | v5e; broadest zone coverage |

Per-generation constants are in `generations.md`, generated from the canonical table in
`hooks/scripts/detect-tpu.py`.

## Sources

See `SOURCES.md`.
