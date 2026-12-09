# Two T4 in one machine

Measured 2026-12-06 to 2026-12-09 on a second machine: ASRock Rack D1541D4U
(Xeon D-1541, 8 cores, AVX2 only, 128 GB DDR4-2400), **two Tesla T4**, each on
PCIe 3.0 x8 directly at the CPU, no NVLink, ECC off on both. TrueNAS, driver
580.173.02.

## Overview: eleven models

Best measured generation speed per model, on one card and on two. "Bench" is
`llama-bench` tg128 (short prompt, no chat template), "server" is
`llama-server` through the OpenAI API.

| Model | Type | 1 card | 2 cards | Best way on 2 cards | Details |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** UD-Q6_K | MoE, 3B active | 26.7 bench | **51–52 server** · 58.3 bench | llama.cpp tensor split | [dual-t4-qwen4.md](dual-t4-qwen4.md) |
| Ornith-1.5-35B-A3B Q5_K_M | MoE | 43.7 bench | 85.6 bench · 79.9 server at 256K | tensor split | below, [long context](dual-t4-long-context.md) |
| Nemotron-3.5-Lightning-30B-A3B UD-Q5_K_XL | MoE | 24.0 bench | 70.0 bench · 75.2 server with MTP | layer split (no tensor support) | below, [long context](dual-t4-long-context.md) |
| GLM-4.7-Flash UD-Q5_K_XL | MoE | 32.6 bench | 58.8 bench | layer split (no tensor support) | below |
| Qwen3.8-Flash-Next 80B Q2_0 | MoE | 35.1 server | 43.9 server | Strata, layer split | [strata-on-t4.md](strata-on-t4.md) |
| Orca IQ3_XXS (Flash-Next fine-tune) | MoE | 25–27 server | 37–44 server | Strata, layer split | [strata-on-t4.md](strata-on-t4.md) |
| Gemma-4-31B UD-Q4_K_XL | dense | 5.9 bench | 21.1 bench · 27.6 server with MTP | tensor split | below, [long context](dual-t4-long-context.md) |
| Qwen3.8-27B | dense | 14–18 server (IQ4_XS + MTP) | 25–27 (IQ4_XS) · 21–24 (Q6_K, 128K, MTP) | tensor split | [dual-t4-qwen38.md](dual-t4-qwen38.md) |
| Mistral-Small-3.2-24B Q6_K | dense | 5.4 bench | 19.7 bench | tensor split | below |
| Inkling-2-Mini UD-Q4_K_XL | MoE | **21.5 bench** | 18.0 bench · 17.2 server | one card wins | below |
| Hy4-Flash SQ-128 (220B, 12B active) | MoE | 4.3–4.8 server | 6.6–7.1 server | Strata; CPU-bound, not usable | [strata-on-t4.md](strata-on-t4.md) |

**What we would run on this box:** Qwen4-35B-A3B Q6 with `-sm tensor` for
everything, including agent work. Ornith or Nemotron when speed matters more
than anything else. Qwen3.8-27B Q6_K with MTP if you want a dense model with
128K context.

## llama-bench: one card, layer split, tensor split

llama.cpp image `ghcr.io/ggml-org/llama.cpp:full-cuda`, build `b13004`,
`llama-bench` with flash attention, three repetitions, prompt 512 and 2048 tokens,
128 generated tokens.

* **1 card**: what does not fit goes to system RAM: expert layers for MoE models
  (`-ncmoe N`, smallest N that fits), whole layers for dense models (`-ngl`).
* **2 cards, layer split**: default `-sm layer`.
* **2 cards, tensor split**: `-sm tensor` (tensor parallel).

### Generation (tg128, tok/s)

| Model | File | 1 card | 2 cards layer | 2 cards tensor |
|---|---|---:|---:|---:|
| Qwen3.8-27B (dense) | UD-Q5_K_M, 19.9 GB | 3.7 | 13.8 | **19.4** |
| Gemma-4-31B (dense) | UD-Q4_K_XL, 17.3 GB | 5.9 | 15.4 | **21.1** |
| Mistral-Small-3.2-24B (dense) | Q6_K, 19.3 GB | 5.4 | 14.2 | **19.7** |
| Ornith-1.5-35B-A3B (MoE) | Q5_K_M, 25.3 GB | 43.7 | 76.9 | **85.6** |
| Nemotron-3.5-Lightning-30B-A3B (MoE) | UD-Q5_K_XL, 30.4 GB | 24.0 | **70.0** | not supported¹ |
| GLM-4.7-Flash (MoE) | UD-Q5_K_XL, 21.7 GB | 32.6 | **58.8** | not supported¹ |
| Inkling-2-Mini (MoE) | UD-Q4_K_XL, 17.6 GB | **21.5** | 18.0² | not supported¹ |

### Prompt processing (pp2048, tok/s)

| Model | 1 card | 2 cards layer | 2 cards tensor |
|---|---:|---:|---:|
| Qwen3.8-27B | 201 | 518 | 535 |
| Gemma-4-31B | 222 | 477 | 503 |
| Mistral-Small-3.2-24B | 263 | 610 | 684 |
| Ornith-1.5-35B-A3B | 318 | 1858 | 1679 |
| Nemotron-3.5-Lightning-30B | 189 | 1913 | – |
| GLM-4.7-Flash | 323 | 1355 | – |
| Inkling-2-Mini | 299 | 409 | – |

¹ `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture` (deepseek2,
nemotron_h_moe, inkling2_loop) in this build.
² With `-ts 1/2`; with an even split the first card ran out of memory.

### Takeaways

* **Dense 24–31B models need both cards.** On one card with partial offload they
  crawl at 4–6 tok/s. With two cards they reach ~20 tok/s.
* **Tensor split beats layer split by ~40 %** for dense models at generation. With
  long prompts layer split catches up, because both cards then work in turns.
* **MoE models with ~3B active parameters** run 1.8–2.9× faster on two cards than
  on one card with experts in RAM, and read prompts 4–10× faster.
* `-sm row` fails in this build ("device CUDA0 does not support split buffers").

## More pages on this machine

* [dual-t4-qwen4.md](dual-t4-qwen4.md): Qwen4-35B-A3B Q6, tensor split against
  Strata, quality, coding, agent, and a multi-hour agent task.
* [dual-t4-qwen38.md](dual-t4-qwen38.md): Qwen3.8-27B on one card against two,
  quants IQ4_XS to Q6_K, MTP, 48K to 128K.
* [dual-t4-long-context.md](dual-t4-long-context.md): five models as servers at
  128K–256K context, compared with an Intel Arc Pro B70.
* [strata-on-t4.md](strata-on-t4.md): the MoE runtime Strata with Flash-Next
  Q2_0, Orca, Qwen4 and Hy4-Flash, quality and agent tests.

Raw data and scripts: [data/dual-t4/](../data/dual-t4/).

Not measured: vLLM tensor parallel (it needs its own model files, on Turing only
4-bit AWQ/GPTQ, so no fair comparison with Q5/Q6 GGUF), concurrent requests.
