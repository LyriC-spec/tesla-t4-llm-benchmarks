# LLM inference on a Tesla T4 — measured, not guessed

Benchmark data for running modern Mixture-of-Experts models with `llama.cpp` on a
**Tesla T4** (16 GB, Turing, SM 7.5, 320 GB/s).

The T4 is cheap on the used market and common in home labs, but current numbers
for today's MoE models are hard to find. These are ours, taken on 2026-08-02.
The findings transfer roughly to any 16 GB card.

> **What this is not:** a quality comparison. We measured **speed and memory
> only**. Nothing here says which model gives better answers. See
> [Limitations](#limitations).

## Headline results

All at 16k context, `-fa on`, KV cache `q8_0`, `--n-gpu-layers 99`.
Generation speed is the number you feel while reading a reply.

| Model | File | Offloaded layers | Prefill tok/s | **Gen tok/s** |
|---|---:|---:|---:|---:|
| **GPT-OSS 20B** (MXFP4) | 11.3 GB | none | **1276** | **56.4** |
| Gemma-4-26B-A4B (IQ4_XS) | 13.2 GB | none | 1029 | 51.2 |
| Ornith-1.0-35B (IQ4_XS) | 17.5 GB | 9 | 660 | 47.4 |
| Laguna-XS-2.1 (Q4_K_M) | 18.9 GB | 13 | 589 | 44.1 |
| Qwen3.6-35B-A3B (UD-IQ4_XS) | 16.5 GB | 8 | 667 | 36.8 |
| Ornith-1.0-9B (Q4_K_M, **dense**) | 5.2 GB | — | 921 | 33.4 |

### Three things worth knowing

**MoE beats dense, decisively.** Every MoE model here outruns the dense 9B while
being three to four times larger. A 26B model at 51 tok/s versus a 9B at 33 tok/s
is not a rounding error — it is what "few active parameters" actually buys you.

**The smallest model won.** GPT-OSS 20B leads in every column and is the only one
that fits **128k context with no offloading at all** (13.1 of 15.4 GB). Its MXFP4
weights and ~3.6B active parameters are a very good match for a 16 GB card.

**Count tokens, not just tokens per second.** For one identical German test text
the tokenizers disagreed sharply: 1806 tokens for Ornith/Qwen/GPT-OSS, 1927 for
Gemma — but **3009 for Laguna**. Corrected for that, Laguna needs 5.1 s where
GPT-OSS needs 1.4 s for the same input. A 20 % gap in tok/s hid a 3.6× gap in
real work. Non-English users especially should measure this.

## MoE expert offloading

`--n-cpu-moe N` keeps the expert weights of the first N layers in system RAM.
This is the main lever when a model does not fit. Measured on Gemma-4-26B-A4B
at 16k context:

| Offloaded layers | VRAM | Prefill tok/s | Gen tok/s |
|---:|---:|---:|---:|
| all (`--cpu-moe`) | 2635 MB | 278 | 24.1 |
| 20 | 6569 MB | 379 | 29.9 |
| 12 | 9713 MB | 532 | 36.1 |
| 8 | 11285 MB | 670 | 40.4 |
| 4 | 12707 MB | 819 | 44.5 |
| **none** | **14119 MB** | **1029** | **51.2** |

The curve is monotonic across the whole range: every layer you can keep on the
GPU helps. Offload the minimum your VRAM allows, never a round number.

Full curves for both MoE models, plus context-vs-offload tables, are in
[docs/moe-offloading.md](docs/moe-offloading.md).

## Flags that matter on Turing

| Flag | Effect on T4 | Verdict |
|---|---|---|
| `-fa on` (flash attention) | −220 MB VRAM, prefill +2.6 %, generation unchanged | **enable** |
| `-ctk q8_0 -ctv q8_0` | ~1 GB saved at 64k, no measurable speed cost | **enable** |
| `-ctk q4_0 -ctv q4_0` | slightly smaller, −3 % generation | not worth it |

Note that `--flash-attn` defaults to `auto`, so llama.cpp may already have it on.
This is llama.cpp's own flash-attention implementation — the *FlashAttention-2*
library requires Ampere and is irrelevant here.

Quantization level, measured on a dense 9B — generation scales with file size
because it is bandwidth-bound, while prefill barely moves:

| Quant | File | Prefill tok/s | Gen tok/s |
|---|---:|---:|---:|
| Q4_K_M | 5.6 GB | 921 | 33.4 |
| Q5_K_M | 6.5 GB | 896 | 29.5 |
| Q6_K | 7.4 GB | 861 | 22.9 |

Q6_K loses more than its size increase explains — its block format costs extra on
top of the bandwidth. **Q5_K_M is the reasonable stopping point.**

**Do not re-quantize GPT-OSS.** MXFP4 is its *native* format, not a compression.
Higher quants (Q8, F16) are upcasts: bigger files, identical quality. Lower quants
quantize an already-quantized model and lose more than a single pass would.

## Read this before you benchmark anything

**Warm up with a prompt the size you intend to measure.** CUDA builds its graphs
per batch size on first use. A short warm-up call does not cover a long prompt.

This is not a footnote — it produced two confidently wrong conclusions here
before we caught it:

| Claim from a badly warmed run | After proper warm-up |
|---|---|
| "Flash attention gives +50 % generation" | identical (32.6 vs 32.7) |
| "q8_0 KV cache costs 65 % of generation" | costs 0.3 % |

Both were pure artifacts. Method: two warm-up calls at the target prompt size,
then the median of three measured runs. Spread should land under 1 % — ours was
`[927 921 918]`. If your numbers are noisy, you are still measuring warm-up.

Details and the full procedure: [docs/methodology.md](docs/methodology.md).

## Reproducing this

```bash
docker run -d --name llama --gpus all -p 8080:8080 \
  -v /path/to/models:/models:ro \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m /models/your-model.gguf --host 0.0.0.0 --port 8080 \
  --n-gpu-layers 99 --ctx-size 16384 --parallel 1 --jinja \
  -fa on -ctk q8_0 -ctv q8_0
```

Then `python3 scripts/measure.py <label>` against it. `scripts/gguf-info.py`
reads native context, layer and expert counts straight from a GGUF header
without loading the model.

[examples/llama-swap-config.yaml](examples/llama-swap-config.yaml) shows a
working [llama-swap](https://github.com/mostlygeek/llama-swap) setup that serves
several models — and several *configurations of the same model* — behind one
OpenAI-compatible endpoint, swapping on demand.

## Limitations

Please weigh these before quoting any number here.

* **Speed only.** No quality, accuracy or benchmark scores were measured. The
  ranking above says nothing about which model answers better.
* **One sample per configuration** (median of three runs, but a single session).
  No variance across reboots, driver versions or thermal states.
* **One German test prompt.** The tokenizer findings in particular are
  language-specific; English or code input will shift them.
* **One build**: llama.cpp `b10200`, driver 590.44.01, CUDA 13.1, Linux 6.18.
  Kernels change, sometimes a lot.
* **One card.** Results should transfer to other 16 GB cards in shape, but
  Turing has quirks (no BF16, no FP8) that newer architectures do not.

**How this was produced.** All measurements were taken on a single machine over
one session, scripted and analysed with the help of an AI assistant. The scripts
are included so the numbers can be checked independently.

Corrections and additional data points are welcome — especially from other GPUs
and other languages.

## License

MIT — see [LICENSE](LICENSE). The measurement data is free to reuse; a link back
is appreciated but not required.

## Test system

UGREEN NASync iDX6011 running TrueNAS SCALE 26.0.0-BETA.2 · Intel Core Ultra 5
125H · 62 GB LPDDR5-7467 · Tesla T4 16 GB on PCIe 3.0 x8 · models on NVMe.

The integrated Intel Arc GPU was measured too, via the Vulkan build. It can
address 47 GB of shared memory but is **6.1× slower at prefill and 4.3× slower at
generation** than the T4 (150.7 / 7.7 tok/s on the dense 9B) — roughly 120 GB/s
of memory bandwidth against the T4's 320, plus far fewer execution units. It is
only interesting for models that do not fit the T4 at all. The Meteor Lake NPU is
not usable: llama.cpp has no support for it.
