# Two T4 in one machine

Measured 2026-12-06 on a second machine: ASRock Rack D1541D4U (Xeon D-1541,
128 GB DDR4-2400), **two Tesla T4**, each on PCIe 3.0 x8 directly at the CPU, no
NVLink, ECC off on both. TrueNAS, driver 580.173.02.

llama.cpp image `ghcr.io/ggml-org/llama.cpp:full-cuda`, build `b13004`,
`llama-bench` with flash attention, three repetitions, prompt 512 and 2048 tokens,
128 generated tokens.

* **1 card**: what does not fit goes to system RAM: expert layers for MoE models
  (`-ncmoe N`, smallest N that fits), whole layers for dense models (`-ngl`).
* **2 cards, layer split**: default `-sm layer`.
* **2 cards, tensor split**: `-sm tensor` (tensor parallel).

## Generation (tg128, tok/s)

| Model | File | 1 card | 2 cards layer | 2 cards tensor |
|---|---|---:|---:|---:|
| Qwen3.8-27B (dense) | UD-Q5_K_M, 19.9 GB | 3.7 | 13.8 | **19.4** |
| Gemma-4-31B (dense) | UD-Q4_K_XL, 17.3 GB | 5.9 | 15.4 | **21.1** |
| Mistral-Small-3.2-24B (dense) | Q6_K, 19.3 GB | 5.4 | 14.2 | **19.7** |
| Ornith-1.5-35B-A3B (MoE) | Q5_K_M, 25.3 GB | 43.7 | 76.9 | **85.6** |
| Nemotron-3.5-Lightning-30B-A3B (MoE) | UD-Q5_K_XL, 30.4 GB | 24.0 | **70.0** | not supported¹ |
| GLM-4.7-Flash (MoE) | UD-Q5_K_XL, 21.7 GB | 32.6 | **58.8** | not supported¹ |
| Inkling-2-Mini (MoE) | UD-Q4_K_XL, 17.6 GB | **21.5** | 18.0² | not supported¹ |

## Prompt processing (pp2048, tok/s)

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

## Takeaways

* **Dense 24–31B models need both cards.** On one card with partial offload they
  crawl at 4–6 tok/s. With two cards they reach ~20 tok/s.
* **Tensor split beats layer split by ~40 %** for dense models at generation. With
  long prompts layer split catches up, because both cards then work in turns.
* **MoE models with ~3B active parameters** run 1.8–2.9× faster on two cards than
  on one card with experts in RAM, and read prompts 4–10× faster.
* `-sm row` fails in this build ("device CUDA0 does not support split buffers").

## Strata (MoE runtime)

[Strata](https://github.com/Niko1221/Strata) 0.2.x (`latest-cuda13`) splits MoE
models between card and RAM. It uses multiple cards only as layer split.

| Model | Package | Cards | Generation tok/s |
|---|---|---:|---:|
| Qwen3.8-Flash-Next (80B MoE) | ISTA-DASLab Q2_0 | 1 | 35.1 |
| same | same | 2 | **43.9** |
| Qwen4-35B-A3B | Strata Balanced | 1 | 19–31 (short prompt only) |

Qwen4-35B-A3B crashed on prompts beyond a few hundred tokens
(`gdn_chunk kkt: invalid argument`), probably a CUDA kernel that does not run on
Turing (sm_75). The first start of a Flash-Next package takes about 30 minutes
while Strata prepares it from the GGUF files.

Not measured: vLLM tensor parallel, concurrent requests.
