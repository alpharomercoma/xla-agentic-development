# When one chip is not enough

Colab CLI gives a single chip. These are the options when you need more.

## Kaggle — free 8-chip v5e

The best free multi-chip option. Kaggle replaced its v3-8 offering with **v5e-8** in 2025,
giving 8 chips and real collectives, with sessions up to roughly 9 hours.

Headless execution through the Kaggle API:

```bash
pip install kaggle
# credentials in ~/.kaggle/kaggle.json
kaggle kernels push -p ./my-kernel-dir
kaggle kernels status <user>/<kernel-slug>
kaggle kernels output <user>/<kernel-slug> -p ./out
```

The directory needs a `kernel-metadata.json` declaring the accelerator. The current
official field is **`machine_shape`**; the older `enable_tpu` boolean is legacy.

**Unverified:** the exact `machine_shape` value for v5e-8 is not in Kaggle's published
metadata documentation, and quota figures conflict across sources (20h/week and 20h/month
both appear). Confirm both against Kaggle's own docs before relying on them, and say the
value is unconfirmed rather than guessing one.

Trade-off: turnaround is slower than Colab because each run is a queued kernel submission
rather than a live session, and you cannot keep state between runs.

## Cloud TPU queued resources with `--spot`

Real pods at preemptible pricing. This is the path when you need a topology, multi-host
behavior, or a specific generation.

```bash
gcloud compute tpus queued-resources create my-qr \
  --node-id=my-tpu \
  --zone=us-central2-b \
  --accelerator-type=v5litepod-8 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --spot
```

Requires a GCP project with preemptible TPU quota. Spot capacity can be reclaimed at any
time, so checkpoint often. See `tpu-env-setup` for the full provisioning workflow,
including the caveat that the Cloud TPU API is deprecated and unsupported on tpu7x+.

## TPU Research Cloud

Free access to a large Cloud TPU cluster for researchers who commit to publishing results
or providing feedback. Application-gated, and the program page does not specify which
generations or how long access lasts — do not promise specifics.

## Choosing

| Need | Use |
|---|---|
| Write and test a Pallas kernel | Colab, one chip |
| Verify numerics against a reference | Colab, one chip |
| Profile a single-device workload | Colab, one chip |
| Collectives, `shard_map`, multi-device sharding | Kaggle v5e-8 |
| Megacore behavior (v4/v5p only) | Cloud TPU |
| Multi-host, specific topology, tpu7x | Cloud TPU |
| A durable environment you control | Cloud TPU VM — see `tpu-env-setup` |

## Sources

See `SOURCES.md`.
