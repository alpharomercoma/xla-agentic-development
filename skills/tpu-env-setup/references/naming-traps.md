# Naming traps

## The suffix means different things on different generations

This is the single most expensive mistake in TPU capacity planning, because it silently
halves or doubles every number you derive from it.

| Accelerator type | Suffix counts | `v?-8` means |
|---|---|---|
| `v4-8` | **TensorCores** | 4 chips (2 TensorCores each) |
| `v5p-8` | **TensorCores** | 4 chips (2 TensorCores each) |
| `v5litepod-8` | **chips** | 8 chips (1 TensorCore each) |
| `v6e-8` | **chips** | 8 chips (1 TensorCore each) |
| `tpu7x-standard-4t` | **chips** | 4 chips |

So `v5p-8` and `v6e-8` differ by 2× in chip count, not by generation alone. When
translating a memory budget from one generation to another, convert through chips
explicitly — never assume the suffix is comparable.

Note also that v5e is spelled `v5litepod` in accelerator-type strings but `v5e` in
documentation and in `tpu-info` output.

## Megacore is not universal

v4 and v5p place two TensorCores on a chip and expose them as one logical device via
Megacore. v5e and v6e have one TensorCore per chip. Ironwood (tpu7x) has two chiplets but
exposes each as a **separate** TPU device — it does not present a Megacore view.

This matters for Pallas: `dimension_semantics=("parallel", "arbitrary")` lets Mosaic split
a grid dimension across Megacore. On a generation without Megacore, that annotation is
accurate but buys nothing.

## Chips per host varies

| Generation | Chips per host |
|---|---|
| v5e | 8 |
| v5p | 4 |
| v6e | 8 |
| tpu7x | 4 |

A "16-chip" job is two hosts on v5p and two on tpu7x, but one host plus half of another
on v5e if you slice it wrong. Multi-host changes the programming model — you need
`jax.distributed.initialize()` or `torchrun`-equivalent coordination — so knowing whether
your slice crosses a host boundary is not a detail.

## Slices, pods, and multislice

Within a slice, chips talk over **ICI** (inter-chip interconnect: 2D torus on v5e and
v6e, 3D torus on v4, v5p, and tpu7x). Across slices, traffic goes chip → host → **DCN**
(data center network), which is far slower.

The practical consequence: shard model parallelism *inside* a slice and reserve
cross-slice boundaries for data parallelism, where the communication is infrequent enough
to tolerate DCN latency.

## Sources

See `SOURCES.md`.
