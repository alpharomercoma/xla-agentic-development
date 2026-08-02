<!-- GENERATED FILE -- DO NOT EDIT BY HAND.
     Source: hooks/scripts/detect-tpu.py
     Regenerate: python3 .github/scripts/gen_generations_doc.py -->

# TPU generations

Canonical hardware constants. Every tiling calculation, VMEM budget, and roofline
estimate in this repository reads from these figures. They are generated from
`hooks/scripts/detect-tpu.py`; edit that file, not this page.

VMEM and SMEM are **per TensorCore**. HBM figures are **per chip**. `mxu` is the edge
length of the systolic array.

| generation | TensorCores/chip | MXU | MXUs/core | VMEM (MiB) | CMEM (MiB) | SMEM (KiB) | HBM (GiB) | HBM BW (GBps) | topology | SparseCores/chip | megacore | suffix counts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v4 | 2 | 128 | 4 | 16 | 128 | 1024 | 32 | 1200 | 3D torus | 0 | yes | tensorcores |
| v5e | 1 | 128 | 4 | 128 | — | 1024 | 16 | 800 | 2D torus | 0 | no | chips |
| v5p | 2 | 128 | 4 | 64 | — | 1024 | 95 | 2765 | 3D torus | 4 | yes | tensorcores |
| v6e | 1 | 256 | 2 | 128 | — | 1024 | 32 | 1638 | 2D torus | 2 | no | chips |
| tpu7x | 2 | 256 | 2 | 64 | — | 1024 | 192 | 7380 | 3D torus | 4 | no | chips |

## Aliases

These names all resolve to a generation above:

- `ironwood` → `tpu7x`
- `trillium` → `v6e`
- `v5lite` → `v5e`
- `v5litepod` → `v5e`
- `v7` → `tpu7x`
- `v7x` → `tpu7x`

## Reading this table

**`suffix counts`** resolves the most expensive naming trap in TPU capacity planning:
`v4-8` and `v5p-8` mean 4 chips (the suffix counts TensorCores), while `v5litepod-8` and
`v6e-8` mean 8 chips (the suffix counts chips). Convert through chips explicitly when
comparing generations.

**`megacore`** means two TensorCores present as one logical device, so
`dimension_semantics=("parallel", "arbitrary")` can split a Pallas grid dimension across
them. Ironwood has two chiplets but exposes each as a separate device, so it is not
Megacore.

**`mxu`** jumps from 128 to 256 at v6e. Matmul shapes that were well-tiled for v5p leave
three quarters of the array idle on v6e if they are not re-tiled.

## Native vector register tiles

Independent of generation, the last two dimensions of a Pallas block map onto 2D vector
registers of these shapes. Anything else is padding.

| Element width | Tile (sublanes, lanes) |
|---|---|
| 32-bit (float32) | (8, 128) |
| 16-bit (bfloat16) | (16, 128) |
| 8-bit (int8) | (32, 128) |

## Sources

See `SOURCES.md`.
