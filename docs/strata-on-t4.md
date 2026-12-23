# Strata on one and two T4

Measured 2026-12-06 to 2026-12-09 on the dual-T4 machine described in
[dual-t4.md](dual-t4.md) (Xeon D-1541, 8 cores, AVX2 only, 128 GB DDR4-2400).

[Strata](https://github.com/Niko1221/Strata) (MIT) is a runtime for large MoE
models that keeps the hot experts on the GPU and the rest in system RAM. It runs
models that do not fit two 16 GB cards at all. With several cards it splits by
layers (main and helper), never tensor parallel. Image
`ghcr.io/niko1221/strata:latest-cuda13`, Strata 0.2.x.

**Short version:** for the 80B Qwen3.8-Flash-Next family Strata is the way to
run it on T4 at all, at 35–44 tok/s. For Qwen4-35B-A3B it is the wrong tool
(see [dual-t4-qwen4.md](dual-t4-qwen4.md)). Hy4-Flash with 12B active
parameters is too much for this CPU.

The [October host RAM comparison](strata-host-ram.md) covers IQ3, Q4 and Q5 on one T4 with and without a 64 GiB container limit.

## Overview

| Model | Package | 1 card (tok/s) | 2 cards (tok/s) | Quality (of 34) |
|---|---|---:|---:|---:|
| Qwen3.8-Flash-Next (80B MoE) | ISTA-DASLab Q2_0 (37.6 + 28.8 GB) | 35.1 | **43.9** | 30 |
| Orca (Flash-Next fine-tune) | IQ3_XXS (85.2 GB) | 25.2–27.0 | 37.2–44.1 | **33** |
| Qwen4-35B-A3B | Strata Ultra (28.1 GB) | 20.8 | (one card only) | 32 |
| Hy4-Flash (220B MoE, 12B active) | SQ-128 (113.7 GB + 67.6 GB engram table) | 4.3–4.8 | 6.6–7.1 | 32 |

## Qwen3.8-Flash-Next Q2_0

Generation measured through the OpenAI API with streaming, 400-token answers,
median of three runs, short prompt 78 tokens, long prompt 3,263 tokens.

| Cards | Generation | Long prompt, first run |
|---:|---:|---:|
| 1 | 35.1 | 5.9 s to first token |
| 2 | **43.9** | 6.0 s to first token |

The first start of a Flash-Next package takes about 30 minutes while Strata
prepares it from the GGUF files. Runs 2 and 3 of the long prompt came from
Strata's prompt cache (under 0.2 s to first token); the prefill values in those
JSON files are therefore meaningless.

## Orca IQ3_XXS: then and now

`orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` IQ3_XXS (gated on Hugging Face),
packed with `iq_pack.py --compat-bf16`, MTP draft head from the original
Flash-Next. We ran this package in October 2026 on the same machine with one T4
(Ubuntu, Strata 0.1.45 as our own sm_75 build) and repeated it with the official
image (Strata 0.2.28, engine 0.1.73).

Engine flags: `--max-context 262144 --kv int8 --spec 4 --spec-min-p 0.70
--prefill auto --expert-cache auto --ple-io mmap --pcie-frac 0.20 --adapt-every 1
--adapt-swaps 160 --adapt-decay 0.97 --vram-reserve-mib 1024`, plus
`STRATA_BF16_TC=1 STRATA_SELECT_SIMT=1 STRATA_ROUTE_TAIL_SKIP=0
STRATA_PIN_GUARD=2`. Two cards with `--layer-split auto` (layers 0–23 on card 0,
24–47 on card 1).

| | October, 1 T4 | December, 1 T4 | December, 2 T4 |
|---|---:|---:|---:|
| Generation, 400 tokens | 20–22 | 25.2–27.0 | 37.2–44.1 |
| Cold prefill ~4–5K | ~465 | 479–531 | 522–573 |
| Cold prefill ~16–20K | ~630 | 707–712 | 847–866 |
| Experts on GPU | 2,598 slots | 3,071 slots | 9,748 pairs cached |

MTP accepted 65–80 % of the drafts. With one card the expert cache hit 67–72 %,
3–4 % of the experts came over PCIe. Strata measures 6.0 GB/s per card, which
matches PCIe 3.0 x8.

**Near 256K** (one cold run, unique text with a number hidden in the middle that
the model has to name, 128-token answer):

| | October, 1 T4 | December, 1 T4 | December, 2 T4 |
|---|---:|---:|---:|
| Prompt tokens | 259,925 | 259,181 | 259,232 |
| Total time | 464.7 s | 398.5 s | **214.8 s** |
| Prefill | ~560 | 659 | **1,224** |
| Generation afterwards | – | 16.7 | 31.7 |
| Number found | – | yes | yes |

At long context the second card almost doubles prefill. A first attempt with
266,002 tokens was rejected with HTTP 400 ("requests are never truncated"):
Strata does not cut prompts silently.

## Quality, coding, agent: Orca against Q2_0

Both packages on two cards with identical flags: 32K, INT8 KV, MTP 4.

**Quality test, 34 tasks, temperature 0**, reasoning budget 2,048 tokens, one run:

| Area | Orca IQ3_XXS | Q2_0 |
|---|---:|---:|
| Arithmetic (10) | 10 | 10 |
| Logic (4) | 4 | 4 |
| Knowledge (6) | 6 | 6 |
| Code (8, run against tests) | **8** | 5 |
| Long context (4, 12K-token server list) | 3 | 3 |
| Format (2) | 2 | 2 |
| **Total** | **33** | 30 |
| Tokens generated | 19,454 | 13,889 |
| Total time | 509 s | 294 s |

Q2_0 failed twice on naming (it renamed the requested German function names);
the code itself would have been right. Both missed the RAM sum over all servers
in one city: their reasoning budget ran out and they estimated the sum of ~50
numbers.

**Coding (12 tasks) and agent (8 tool-calling tasks), four runs each**, with the
sampling from the model card (temperature 1.0, top_p 0.95, top_k 20, min_p 0):

| Run | Orca coding | Orca agent | Q2_0 coding | Q2_0 agent |
|---|---|---|---|---|
| 1 | 10/12 | 8/8 | 11/12 | 8/8 |
| 2 | 10/12 | 8/8 | 12/12 | 8/8 |
| 3 | 10/12 | 8/8 | 10/12 | 8/8 |
| 4 | 9/12 | 7/8 | 12/12 | 8/8 |
| **Total** | **39/48** | **31/32** | **45/48** | **32/32** |
| Time per coding run | 903 s | | 436 s | |
| Time per agent run | 187 s | | 102 s | |

Coding tasks: duration parser, LRU cache, topological sort, Dijkstra, CSV line
with quotes, spiral matrix, bracket check, RLE, path access in nested dicts,
SemVer compare, line wrapping, working days. Agent tasks include editing a config
file, querying a database, booking a shared appointment, fixing a bug and running
the tests, and retrying after a failing API call. They are scored by the final
state of the environment.

At temperature 1.0 Orca misspelled function names and made logic errors; Q2_0
failed only on the CSV line (2×) and once on SemVer. At temperature 0 it was the
other way round. Small samples, but with the recommended sampling **Q2_0 is at
least as good at coding and twice as fast**; both are nearly perfect as agents.
Orca thinks about 40–60 % longer.

For a long agent task over hours (Orca against Qwen4-35B-A3B) see
[dual-t4-qwen4.md](dual-t4-qwen4.md#a-long-agent-task).

## Qwen4-35B-A3B on Strata

The engine for Qwen4 (`strata-q4-lite`) uses one card only, even with two
configured. With the Balanced package (22.6 GB) it crashed on prompts beyond a
few hundred tokens with `gdn_chunk kkt: invalid argument`, probably a CUDA kernel
that does not launch on Turing (sm_75). `STRATA_Q4_NO_CHUNK=1` works around it;
with that, the Ultra package runs at 20 tok/s. llama.cpp does 51–52 on two cards.
Details: [dual-t4-qwen4.md](dual-t4-qwen4.md).

## Hy4-Flash SQ-128

Tencent Hy4-Flash (220B MoE, 12B active) in Strata's own SQ-128 format (113.7 GB)
plus an engram table (67.6 GB, read from SSD), engine `strata-hy4` 0.1.67 (built
for sm_75 too). Strata's fit calculator says SQ-128 fits without SSD offload:
21 GB on the cards, 85 GB in RAM. 32K context, DFly2 draft model on, vision off.

| | 1 card | 2 cards |
|---|---:|---:|
| Generation, short prompt | 4.3 | 6.6 |
| Generation, 3K prompt | 4.8 | 7.1 |
| Prefill 5.4K | 95 | 110 |
| Prefill 21.7K | 101 | 115 |
| Quality (34 tasks, temperature 0) | | 32/34 in 3,673 s |

For comparison, Orca on two cards: 37–44 tok/s, prefill at 20K 850 tok/s,
quality 33/34 in 509 s.

Why so slow: 12 billion active parameters per token instead of 3 for Flash-Next,
and most experts are computed by the CPU (8 cores, AVX2 only, 850 % CPU during
the run). The second card only holds additional experts and stays almost idle.
The draft model hit 1.2–1.4 tokens per step on average. RAM in use: 121 GB.
**Not an option on this class of machine**; a CPU with AVX-512 and more cores
would change the picture.

Raw data and scripts: [data/dual-t4/](../data/dual-t4/), folders `strata-*`.
