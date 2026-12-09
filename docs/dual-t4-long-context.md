# Two T4 at full context, compared with an Arc Pro B70

Measured 2026-12-06 on the dual-T4 machine described in [dual-t4.md](dual-t4.md).

`llama-bench` numbers say little about a server that holds 128K–256K tokens. So
we ran five models with the **same GGUF files and the same server flags** as on
our Intel Arc Pro B70 (32 GB, 608 GB/s, see
[intel-arc-pro-b70-llm](https://github.com/LyriC-spec/intel-arc-pro-b70-llm)):
context, KV cache type, `-ub 1024`, speculative decoding. Same seven German
prompts from 60 to 86K tokens, 700-token answers, thinking off, the sampling of
each model card.

`llama-server` from `ghcr.io/ggml-org/llama.cpp:full-cuda`, tensor split where
the architecture supports it, layer split otherwise.

## Generation (tok/s, mean over the prompts)

| Model | Configuration | 2× T4 | B70 | T4 share |
|---|---|---:|---:|---:|
| Ornith-1.5-35B-A3B Q5_K_M | 256K, KV f16, no speculation, **tensor** | **79.9** | 88.8 | 90 % |
| Nemotron-3.5-Lightning-30B UD-Q5_K_XL | 128K, KV f16, MTP n3, layer `-ts 52/48` | **75.2** | ~146 / 116 / 74¹ | ~55–98 % |
| Qwen3.8-27B UD-Q5_K_M | 128K, KV f16, MTP n3, **tensor** | **23.5**² | 33.1 | 71 % |
| Qwen3.8-27B UD-Q5_K_M | 128K, KV f16, no MTP, **tensor** | 16.5² | ~21³ | ~79 % |
| Gemma-4-31B QAT UD-Q4_K_XL | 128K (instead of 192K⁴), KV q8_0, MTP head n3, **tensor** | 27.6 | 54.5 | 51 % |
| Inkling-2-Mini UD-Q4_K_XL | 128K, KV f16, DSpark n2, layer `-ts 1/2` | 17.2 | 57.5 / 46.9 / 37.9¹ | ~30 % |

## The long prompt in detail

| Model | T4 generation | B70 generation | T4 prefill | B70 prefill |
|---|---:|---:|---:|---:|
| Ornith (86K) | 63.0 | 65.4 | 1,157 | 1,794 |
| Ornith (243K) | 44.6 | 46.7 | 658 | 1,209 |
| Nemotron (86K) | 72.5 | ~74¹ | 1,175 | – |
| Qwen3.8 + MTP (86K) | 22.1 | 25.4 | 328 | 845 |
| Gemma-4 + MTP (88K) | 21.1 | 46.0 | 268 | 610 |
| Inkling + DSpark (83K / 126K) | 9.2 | 37.9¹ | 233 | ~800 |

¹ B70 value from a different measurement series (short / medium / long prompt).
Rough comparison only.
² Prompts 2–7. Prompt 1 ran cold: 152 s prefill for 104 tokens, because CUDA
compiles its kernels on the first run. Later runs got a warm-up request.
³ B70 at the time with UD-Q6_K without MTP, not the same file.
⁴ 192K with `q8_0` KV and the MTP head does not fit: card 1 lacks 2 GB.

## Findings

* **Ornith and Nemotron run almost as fast on two T4 as on a B70**, 95–98 % at long
  context. Ornith fits its full 256K on the two cards (15.2 GB per card). Two T4
  have about the same memory bandwidth as one B70 (2 × 320 vs 608 GB/s), and for
  MoE models with 3B active parameters bandwidth is nearly all that counts.
* **Qwen3.8 with MTP reaches 71 %.** MTP adds a good 40 % on the T4 (16.5 → 23.5)
  with the same acceptance rate as on the B70. **Only with tensor split**: with
  layer split, 128K plus MTP ran out of memory, because each card then needs the
  full compute buffers.
* **Gemma (51 %) and Inkling (30 %) fall behind.** On the B70 both have dedicated
  kernel work that upstream CUDA on Turing does not have. Inkling also cannot do
  tensor split and drops to 9 tok/s at long context.
* **Prefill** is at 40–55 % of the B70 for dense models and 55–80 % for Ornith.
  Prefill is compute-bound, not bandwidth-bound.
* In tensor mode llama.cpp samples on the CPU (warning in the log). On an 8-core
  Xeon D that costs a few percent.
* Nemotron fits 128K plus MTP only with `-ts 52/48`. With 1:1, card 2 lacks
  91 MB; with 11/9, card 1 overflows.

Raw data and scripts: [data/dual-t4/b70vergleich/](../data/dual-t4/b70vergleich/).
The answer texts are not included because the prompts contain private notes; the
timings per request are in `results-t4.jsonl`.
