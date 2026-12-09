# Qwen3.8-27B (dense): one T4 or two

Measured 2026-12-09 on the dual-T4 machine described in [dual-t4.md](dual-t4.md).

The question: one T4 runs Qwen3.8-27B usefully (the `qwen38-t4-48k-mtp` entry in
the [main README](../README.md)), yet `llama-bench` gave only 3.7 tok/s on one
card. The difference is the quant. `UD-Q5_K_M` (19.9 GB) does not fit on one card,
so part of it runs on the CPU. `UD-IQ4_XS` (14.3 GB) fits completely, and MTP
speculative decoding does the rest. So what does a second card buy: the same file
faster, or a better quant with more context?

## Setup

`llama-server` from `ghcr.io/ggml-org/llama.cpp:full-cuda`, flash attention,
`--fit off`, one request at a time. Two server configurations:

* **Single-card config** (the same as on the one-T4 machine): 48K context, KV
  `q8_0`, `--spec-type ngram-mod,draft-mtp --spec-draft-n-max 2`, `-ub 256 -b 256`.
* **128K config**: 128K context, KV `f16`, `--spec-type draft-mtp
  --spec-draft-n-max 3`, `-b 4096 -ub 1024`.

Two cards always with `-sm tensor`. Generation: 400-token answers at temperature
0.6, short prompt and 3K-token prompt. Prefill: a cold prompt with a unique start,
two runs each. The IQ4_XS file is byte-identical (SHA-256) to the one on the
single-T4 machine.

## Results

| Quant, cards, config | VRAM per card | Generation short / 3K prompt (tok/s) | Prefill 4.9K / 19.5K (tok/s) |
|---|---:|---:|---:|
| IQ4_XS, 1 card, single-card config | 15.5 GB | 14.3 / 17.9 | 292 / 266 |
| IQ4_XS, 2 cards, single-card config | 8.1 GB | 25.4 / 27.0 | 420 / 404 |
| IQ4_XS, 2 cards, 128K + MTP | 12.1 GB | 24.5 / 28.9 | 458 / 450 |
| Q5_K_M, 2 cards, 128K + MTP | 14.7 GB | 22.2 / 26.2 | 438 / 432 |
| **Q6_K, 2 cards, 128K + MTP** | 15.6 GB | **20.8 / 23.6** | 411 / 424 |
| Q5_K_M, 2 cards, 128K, no MTP | 13.9 GB | 17.9 / 16.7 | 448 / 453 |

## What it means

* **One card:** IQ4_XS with MTP gives 14–18 tok/s, but only 48K context with a
  `q8_0` KV cache. That matches the 12–19 tok/s on the single-T4 machine.
* **Two cards:** the same file runs **75 % faster** with tensor split (25–27
  tok/s), and each card is only half full. The free memory pays for 128K context
  in `f16` or for a better quant. **Q6_K with 128K and MTP gives 21–24 tok/s**:
  faster than IQ4_XS on one card, with a much better quant and almost three times
  the context. Q8_0 (29 GB) with 128K no longer fits.
* **MTP** accepted 42–44 % of the drafted tokens on long German answers and adds
  24–57 % (Q5_K_M: 17.9/16.7 without, 22.2/26.2 with). `ngram-mod` mainly helps
  when the answer repeats the input (rewriting a file: 110 instead of 21 tok/s on
  one card, see [speculative-decoding.md](speculative-decoding.md)); these text
  prompts do not exercise it.
* **Prefill** grows by about 50 % with two cards; the quant hardly matters.
* **Only tensor split works at 128K with MTP.** With layer split the run ran out
  of memory while loading or on the first request, because every card needs the
  full compute buffers there.

Rule of thumb: **one card → the quant that fits; two cards → one step up in quant
and context, keep MTP on.**

Raw data and scripts: [data/dual-t4/qwen38-27b/](../data/dual-t4/qwen38-27b/).
