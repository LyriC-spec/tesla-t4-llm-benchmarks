# LLM inference on a Tesla T4 — measured, not guessed

Benchmark data and working configurations for running current open-weight models
with `llama.cpp` on a **Tesla T4** (16 GB, Turing, SM 7.5, 320 GB/s).

The T4 is cheap on the used market and common in home labs, but current numbers
for today's models are hard to find. These are ours. The findings transfer
roughly to any 16 GB card.

> **What this is not:** a broad quality comparison. Most numbers here are
> **speed and memory**. Where we checked answers (needle tests, a few task
> samples) it says so, together with the sample size. See [Limitations](#limitations).

**Deutsche Kurzfassung:** [README.de.md](README.de.md)

## Two T4 in one machine (December 2026)

[NCCL vs internal AllReduce](benchmarks/muse-glimmer-1m/nccl.md) changed decode throughput by +2.7%, −0.7% and −5.8% at 128K, 256K and 512K.
An [experimental DFlash-2 patch](benchmarks/muse-glimmer-1m/dflash-mirror.md) enabled tensor split with 15 proposals at **51.95, 37.04 and 27.98 tok/s**. One 512K answer missed a code.

[Follow-up with 176 requests](benchmarks/muse-glimmer-1m/tensor-dflash.md) — At 512K, splitting DFlash-2 across both T4s reached **28.04 tok/s** versus **13.15 tok/s** with the draft on CUDA0 alone. Muse used tensor split in both cases. The new comparison includes a narrower patch and matched controls.

[Qwen4-35B-A3B with a 256K context](benchmarks/qwen4-mtp-dflash-256k/README.md) (26 December 2026). After 240K input tokens, the B70 generated the list at **84.89 tok/s** with DFlash-2 Q8 and three proposals. Two T4s reached **71.11 tok/s** with seven MTP proposals. Input processing dominated the time to a complete answer on a fresh document.

[Qwen4-35B-A3B on two T4s with MTP and IncoAI DFlash-2](benchmarks/qwen4-mtp-dflash/README.md) (26 December 2026). With seven MTP proposals, one B70 over USB4 v2 generated the list at 171.08 tok/s after 4K input tokens versus 95.09 on two T4s. At 120K the T4s led decode at 82.56 versus 65.70 tok/s. The B70 processed the input faster and finished the entire request 37 seconds sooner.

[Qwen3.8-27B with MTP versus DFlash-2 on two T4s](benchmarks/qwen38-mtp-dflash/README.md) reached **28.41 tok/s with MTP** and **25.05 with DFlash Q8** at three proposals on 120K-token lookups. A single MTP proposal led the prose test. Short replies to new long documents arrived sooner with speculation off.

[One B70 over USB4 v2 versus the same T4 pair](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/c0cb0790968cb37722c2fe1ed32559cacc74c6a1/benchmarks/qwen38-mtp-dflash/). With seven MTP proposals the B70 reached 45.67 tok/s on the 120K lookup and the two T4s reached 32.78. Without speculation the full request took 210 s on the B70 and 457 s on the pair.

[Qwen4 UD-Q4_K_XL with IncoAI DFlash-2](benchmarks/muse-glimmer-1m/qwen4-tp.md) reached **63.60 tok/s** with three proposals versus **46.51 tok/s** with the normal tensor split and speculation off. For 120K inputs and 150-token answers, the complete response arrived four seconds earlier with speculation off.

[Layer vs tensor parallelism with FP16 KV at 128K, 256K and 512K](benchmarks/muse-glimmer-1m/fp16.md).
Tensor split generated tokens 18–30% faster. Layer split read new documents faster
and finished the first reply 42 seconds to 4 minutes 21 seconds sooner.

[3 vs 15 draft tokens at 256K and 512K](benchmarks/muse-glimmer-1m/dflash15.md). With 15 proposals,
the T4 pair decoded 49% and 20% faster, while the B70 decoded 23% and 43% slower.

**[Muse Glimmer 1.5 with DFlash-2 at one million input tokens](benchmarks/muse-glimmer-1m/README.md)** (24 December 2026).
Two 16 GB T4s decoded at 9.64 tok/s and one Arc Pro B70 at 22.86 tok/s
with a Q8 KV cache. Both scored 14/14 twice on the synthetic lookup task.
The first request took about 119 minutes on the pair and 48 minutes on the B70.

On a second machine with **two T4** (Xeon D-1541, 128 GB RAM, PCIe 3.0 x8 each, no
NVLink) we measured eleven models on one card against two:

* **Qwen4-35B-A3B in Q6 runs at 51–52 tok/s** with llama.cpp tensor split
  (`-sm tensor`), reads 19.5K tokens in 17 s, scores on par with 80B MoE models
  in our quality and coding tests, and was the only model that finished a
  multi-hour agent task on its own. → [docs/dual-t4-qwen4.md](docs/dual-t4-qwen4.md)
* **Tensor split beats layer split by ~40 %** for dense 24–31B models and turns
  4–6 tok/s (one card plus offload) into ~20. Not every architecture supports it
  yet: Nemotron, GLM-4.7-Flash and Inkling need layer split.
  → [docs/dual-t4.md](docs/dual-t4.md)
* **One card → the quant that fits; two cards → one step up.** Qwen3.8-27B IQ4_XS
  does 14–18 tok/s at 48K on one card; on two it is 25–27, or Q6_K with 128K and
  MTP at 21–24. → [docs/dual-t4-qwen38.md](docs/dual-t4-qwen38.md)
* **Two T4 come close to an Arc Pro B70** for MoE models with 3B active
  parameters (90–98 % at long context): both have about 600 GB/s of memory
  bandwidth. Dense models reach 50–70 %.
  → [docs/dual-t4-long-context.md](docs/dual-t4-long-context.md)
* **Strata** runs the 80B Qwen3.8-Flash-Next family at 35–44 tok/s, but uses
  multiple cards only as layer split, runs Qwen4 on one card only, and is
  CPU-bound with Hy4-Flash (7 tok/s). → [docs/strata-on-t4.md](docs/strata-on-t4.md)

| Model | 1 card (tok/s) | 2 cards (tok/s) | Best way on 2 cards |
|---|---:|---:|---|
| **Qwen4-35B-A3B** UD-Q6_K | 26.7 | **51–52** | tensor split |
| Ornith-1.5-35B-A3B Q5_K_M | 43.7 | 85.6 | tensor split |
| Nemotron-3.5-Lightning-30B-A3B | 24.0 | 70.0 (75 with MTP) | layer split |
| GLM-4.7-Flash | 32.6 | 58.8 | layer split |
| Qwen3.8-Flash-Next 80B Q2_0 | 35.1 | 43.9 | Strata |
| Orca IQ3_XXS (Flash-Next fine-tune) | 25–27 | 37–44 | Strata |
| Gemma-4-31B | 5.9 | 21.1 (28 with MTP) | tensor split |
| Qwen3.8-27B | 14–18 (IQ4_XS) | 25–27 (IQ4_XS), 21–24 (Q6_K) | tensor split |
| Mistral-Small-3.2-24B Q6_K | 5.4 | 19.7 | tensor split |
| Inkling-2-Mini | **21.5** | 18.0 | one card |
| Hy4-Flash SQ-128 (220B) | 4.3–4.8 | 6.6–7.1 | not usable |

Mixed sources (`llama-bench` and server runs); each page says which number is
which. Raw data and scripts: [data/dual-t4/](data/dual-t4/).

## Host RAM for Strata on one T4

With a [64 GiB container limit](docs/strata-host-ram.md), time to first token
after 16K input tokens stayed near 26 seconds for Orca IQ3_XXS. For Unsloth
Q4 it rose from 36 to 109 seconds and for Orca Q5 from 33 to 172 seconds.
We measured both settings on the same 128 GB host in October 2026.

## What changed in the December 2026 update

The first version (August 2026, llama.cpp `b10200`) is still below, unchanged.
Since then:

* **ECC off** gives the T4 the full 16 GB: **+1 GB usable VRAM** and 4–6 % more
  speed. That gigabyte decides what fits. → [docs/ecc-off.md](docs/ecc-off.md)
* **Seven models in daily use**, each tested with a needle-in-a-haystack prompt
  just below its context limit — from gpt-oss 20B at 128K to a 2-bit
  ternary 27B at 160K. → [Current models](#current-models-december-2026)
* **Speculative decoding works on Turing.** MTP heads give a dense 27B 1.7–1.8×,
  and `ngram-mod` makes "write this file back with two edits" 5× faster.
  → [docs/speculative-decoding.md](docs/speculative-decoding.md)
* **Running close to the limit** needs more than "free VRAM at idle". The
  compute buffer, batch size and the draft model all need their own share.
  → [docs/memory-budget.md](docs/memory-budget.md)
* **Two T4 in one box**: eleven models on one card against two, see
  [below](#two-t4-in-one-machine-december-2026). → [docs/dual-t4.md](docs/dual-t4.md)
* A current [llama-swap configuration](examples/llama-swap-config.yaml) with all
  entries below.

## Current models (December 2026)

Tesla T4 with **ECC off** (15,929 MiB usable), `-fa on`, KV cache `q8_0`,
`--n-gpu-layers 99`, `--fit off`, nothing offloaded to system RAM.
llama.cpp `b12977` unless noted. Each entry was loaded at its full context and
fed a needle prompt filling the context almost completely; **all needles were
found** (single run each).

| Entry | Model / quant | Context | VRAM peak | Prefill at full context | Decode |
|---|---|---:|---:|---:|---|
| `gptoss` | gpt-oss 20B, MXFP4 | 128K | 13,159 MiB | 585 tok/s (126K) | 55 short · 42 after 10K input |
| `gemma26b` | Gemma 4 26B-A4B QAT, Unsloth UD-Q4_K_XL | 96K | 15,469 MiB | 472–550 tok/s (91K) | 60 short · 26 at 91K |
| `gemma26b-mtp` | same + Unsloth MTP head | 64K | 15,577 MiB | 698 tok/s (59K) | 65 prose · 87 code · 45 at 59K |
| `qwen38-t4-48k-mtp` | Qwen3.8 27B (dense), UD-IQ4_XS | 48K | 15,847 MiB | ~290 tok/s | 18 normal text · 36 tool edits · 110 copy-with-edits |
| `lfm24b` | LFM2.5-24B-A2B, UD-Q4_K_XL | 64K | 15,221 MiB | 1,269 tok/s (60K) | 40 at 60K |
| `ornith9b-q8` | Ornith 1.5 9B (dense), Q8_0 | 128K | 11,117 MiB | 593 tok/s (125K) | 11 at 125K |
| `bonsai25` | Ternary Bonsai 2.5 27B, PQ2_0 + MTP | 160K | 14,205 MiB | 127 tok/s (152K, 20 min) | 19 at 152K |

How to read the decode column: "short" means a short prompt. The values "at
NK" were measured right after a near-full context and from only 100–300
generated tokens, so they show the long-context slowdown, not the typical speed.

Notes per model:

* **gpt-oss 20B** is still the safest default: fastest, fits 128K with 2.7 GB to
  spare. Use `--reasoning-format deepseek`: with the default parser 11 of 97
  attempts failed with a format error, with `deepseek` 0 of 122.
* **Gemma 4 26B QAT** fits **96K completely on the card** only with ECC off. 128K
  also runs, but only with `-ub 256 -b 256` and ~90 MiB headroom; with thinking
  enabled it spent its whole 4,096-token budget thinking and returned nothing. We
  run 96K.
* **Gemma + MTP head**: 64K is the ceiling; at 96K the MTP context's compute
  buffer (~525 MiB) no longer fits. We have no same-script run without MTP on the
  T4; on a 16 GB RTX 2000 Ada the same head took code from 70 to 106 tok/s and
  prose from 70 to 87.
* **Qwen3.8 27B dense** is slow on a T4 (10 tok/s plain) but becomes usable with
  MTP and `ngram-mod`, see [docs/speculative-decoding.md](docs/speculative-decoding.md).
* **LFM2.5-24B-A2B** (2B active) has the fastest prefill of anything we ran.
* **Bonsai 2.5 27B** needs the vendor's llama.cpp fork (PrismML, CUDA 12.8 build).
  Its numbers are **not upstream llama.cpp**. 160K context in 14 GB is remarkable,
  but reading 152K tokens took 20 minutes.

Older entries with their measurements (Gemma QAT with offloaded layers,
Ornith 1.0/1.5 35B, Qwen3.8 without MTP) are in
[docs/history.md](docs/history.md).

## Lessons from running at the limit

The short version of [docs/memory-budget.md](docs/memory-budget.md):

1. **Idle free VRAM is not your budget.** Gemma QAT 64K loaded with 315 MiB
   free and then died in CUDA graph capture. Ornith 1.5 35B loaded with 455 MiB
   free and crashed on an 18K-token prompt. **Always test with a long prompt.**
2. **Batch size sets the compute buffer.** Gemma at 128K: `-ub 512` → 705 MiB →
   out of memory; `-ub 256 -b 256` → 608 MiB → runs.
3. **Speculative decoding needs its own memory**: draft model, draft KV
   (`-ctkd/-ctvd`) and a second compute buffer. MTP n-max 3 failed at 48K by
   73 MiB where n-max 2 runs.
4. **`--fit` measures idle memory.** It reserves too much (Gemma 128K: wanted
   1 GB headroom and moved parts of four expert layers to RAM) or too little for
   long prompts. Once an entry is tuned by hand, set `--fit off`.
5. **One offloaded MoE expert layer = 408 MiB** for Gemma 26B and Ornith 35B,
   very constant. KV `q8_0` costs about 1 GB per 64K for Gemma.

---

# Original results (August 2026)

Taken on 2026-08-02 with llama.cpp `b10200`, **ECC on** (15,360 MiB), 16k
context. Not re-measured; with ECC off expect roughly +4–6 % (verified only for
gpt-oss).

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

**Flags from guides that do not exist:** `--cache-type-k turbo4` / `turbo3`
(llama.cpp aborts with "Unsupported cache type"). `--mlock` and `--no-mmap` are
deprecated in favour of `--load-mode`. Check unfamiliar flags against `--help`
of your own build.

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

Two more traps found later: decode speed from fewer than ~50 generated tokens
is meaningless (we once saw "5.5 tok/s" from 10 tokens), and the T4 is
**power-limited at 70 W**. It clocks down as it heats up, so start comparison runs
at the same card temperature.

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

* **Mostly speed.** Answer quality was checked only by needle tests (one run per
  entry) and a few small task samples. None of this ranks models by quality.
* **Small samples.** The August data is the median of three runs in one session.
  Many December numbers are single runs at the end of a long-context test.
* **Builds differ.** August: `b10200`. December: mostly `b12977`; some November
  runs did not record the build. Our serving image updates itself, so kernels
  changed between measurements.
* **One German test prompt** for the August data. The tokenizer findings in
  particular are language-specific.
* **Quality tests are small**: 34 tasks, 12 coding and 8 agent tasks, one to
  four runs each, German prompts. Good enough to spot large gaps, not to rank
  close models.
* **One card per machine**, except the [dual-T4 pages](docs/dual-t4.md). Turing has
  quirks (no BF16, no FP8) that newer architectures do not.

**How this was produced.** Measurements were taken on our own hardware, scripted
and analysed with the help of an AI assistant. The scripts are included so the
numbers can be checked independently.

Corrections and additional data points are welcome — especially from other GPUs
and other languages.

## License

MIT — see [LICENSE](LICENSE). The measurement data is free to reuse; a link back
is appreciated but not required.

## Test systems

Dual-T4 pages: ASRock Rack D1541D4U · Intel Xeon D-1541 (8 cores) · 128 GB
DDR4-2400 · two Tesla T4 on PCIe 3.0 x8 each · TrueNAS · driver 580.173.

Everything else: UGREEN NASync iDX6011 running TrueNAS SCALE · Intel Core Ultra 5 125H · 64 GB
LPDDR5-7467 · Tesla T4 16 GB on PCIe 3.0 x8 · NVIDIA driver 580.173 · models on
NVMe · served through llama-swap (`ghcr.io/mostlygeek/llama-swap:cuda`).

The integrated Intel Arc GPU was measured too, via the Vulkan build. It can
address 47 GB of shared memory but is **6.1× slower at prefill and 4.3× slower at
generation** than the T4 (150.7 / 7.7 tok/s on the dense 9B) — roughly 120 GB/s
of memory bandwidth against the T4's 320, plus far fewer execution units. It is
only interesting for models that do not fit the T4 at all. The Meteor Lake NPU is
not usable: llama.cpp has no support for it.
