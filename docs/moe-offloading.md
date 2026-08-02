# MoE expert offloading on 16 GB — full curves

When a Mixture-of-Experts model does not fit in VRAM, `--n-cpu-moe N` keeps the
expert weights of the first N layers in system RAM. The dense layers and
attention stay on the GPU, where they matter most.

This is the single most useful lever on a 16 GB card, and the numbers below are
the ones you would otherwise have to find by trial and error.

All measurements: Tesla T4 16 GB, `-fa on`, KV cache `q8_0`, `--n-gpu-layers 99`,
~1800-token prompt, median of three runs after two warm-ups.

## Gemma-4-26B-A4B — 14.2 GB, 128 experts, 30 layers

At 16k context:

| Offloaded | VRAM | Prefill tok/s | Gen tok/s |
|---:|---:|---:|---:|
| all (`--cpu-moe`) | 2635 MB | 278.0 | 24.1 |
| 24 | — | — | — |
| 20 | 6569 MB | 379.2 | 29.9 |
| 16 | — | — | — |
| 12 | 9713 MB | 531.8 | 36.1 |
| 10 | 10499 MB | 595.2 | 37.8 |
| 8 | 11285 MB | 670.1 | 40.4 |
| 6 | 12073 MB | 746.6 | 42.3 |
| 4 | 12707 MB | 818.6 | 44.5 |
| 2 | 13493 MB | 913.3 | 46.8 |
| **0** | **14119 MB** | **1029.3** | **51.2** |

Roughly 790 MB of VRAM per layer. Fully on the GPU it is **2.1× faster at
generation** than with everything offloaded.

Context versus offloading:

| Context | Offloaded | VRAM | Result |
|---|---:|---:|---|
| 64k | 0 | 14869 MB | fits, full speed |
| 128k | 0 | — | out of memory |
| 128k | 2 | — | out of memory |
| **128k** | **4** | 14421 MB | fits, ~44.5 tok/s |
| 128k | 6 | 13645 MB | fits, more headroom |

**64k is the sweet spot** — it still fits with nothing offloaded. Going to 128k
costs four layers and about 13 % of generation speed.

## Ornith-1.0-35B — 17.5 GB, 256 experts (8 active), 40 layers

Never fits entirely; some offloading is always required.

At 16k context:

| Offloaded | VRAM | Prefill tok/s | Gen tok/s |
|---:|---:|---:|---:|
| all (`--cpu-moe`) | 2017 MB | 284.3 | 28.8 |
| 24 | 8547 MB | 395.6 | 36.3 |
| 16 | 11809 MB | 514.3 | 41.7 |
| 12 | 13441 MB | 594.1 | 44.3 |
| 10 | 14257 MB | 638.9 | 47.3 |
| **9** | **14665 MB** | **660.1** | **47.4** |
| 8 | — | out of memory | |

Practical configurations:

| Context | Offloaded | VRAM | Prefill tok/s | Gen tok/s |
|---|---:|---:|---:|---:|
| 16k | 9 | 14665 MB | 660.1 | 47.4 |
| **64k** | **12** | 13999 MB | 596.0 | **45.0** |
| 64k | 14 | 13183 MB | 553.3 | 44.4 |
| **128k** | **18** | 12425 MB | 480.4 | **41.0** |

A 35B model at 128k context and 41 tok/s on a 16 GB card is, we think, the most
surprising number in this whole set.

## Laguna-XS-2.1 — 18.9 GB, 256 experts, 40 layers

At 16k context:

| Offloaded | VRAM | Prefill tok/s | Gen tok/s |
|---:|---:|---:|---:|
| 16 | 13091 MB | 527.0 | 42.0 |
| **13** | **14453 MB** | **588.9** | **44.1** |
| 11 | — | out of memory | |

Its tokenizer produced 3009 tokens for the same text where others needed 1806 —
see the main README before reading these numbers as competitive.

## Qwen3.6-35B-A3B — 16.5 GB, 256 experts, 40 layers

| Context | Offloaded | VRAM | Prefill tok/s | Gen tok/s |
|---|---:|---:|---:|---:|
| 16k | 8 | 14205 MB | 667.4 | 36.8 |
| 16k | 6 | — | out of memory | |
| 64k | 10 | 14051 MB | 632.6 | 36.1 |

Slower than Ornith-35B despite a smaller file and less offloading — the two share
an architecture family, so the difference is in the model, not the runtime.

## Rules of thumb

**Offload the minimum, not a round number.** The curve is monotonic; every layer
kept on the GPU is worth something. Find the point where it stops loading, then
back off by one.

**Re-tune when you change context size.** The KV cache grows with context and
competes for the same VRAM. A configuration tuned at 16k will fail at 128k.

**Watch the VRAM ceiling, not the model size.** What matters is model plus KV
cache plus compute buffers. Our 128k failures at 2 offloaded layers happened
with the model itself comfortably fitting.

**Compare like with like.** Offloading changes both speed and memory, so a
comparison between models is only meaningful at the same context size and with
each one tuned to its own optimum.

## The alternative that did not work

The test machine also has an Intel Arc iGPU with access to 47 GB of shared
memory — enough to hold any of these models with no offloading at all. Measured
with the Vulkan build on the dense 9B: **150.7 tok/s prefill, 7.7 tok/s
generation**, against 921 / 33.4 on the T4.

That is 6.1× and 4.3× slower. Shared memory is not the same as fast memory:
roughly 120 GB/s here versus 320 GB/s on the T4, plus far fewer execution units.
The MoE case did not rescue it either — Gemma-4-26B-A4B managed 51.8 / 7.0 on the
iGPU against 1029 / 51.2 on the T4.

Worth knowing if you are weighing a machine with lots of unified memory: capacity
without bandwidth does not buy inference speed.
