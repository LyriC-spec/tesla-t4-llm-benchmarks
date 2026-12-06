# Measurements between August and December 2026

Entries we ran for a while and replaced, kept here because the numbers are
still useful. Same card (Tesla T4 in the iDX6011) unless noted. "ECC" is the
state at measurement time.

## Gemma 4 26B-A4B QAT (Unsloth UD-Q4_K_XL, 14.25 GB), ECC on

From 2026-08-16 the QAT file replaced IQ4_XS: same file size, trained towards
4-bit instead of quantized afterwards. The non-QAT file would be 17 GB.

| Context | Offloaded expert layers | VRAM | Prefill | Decode |
|---|---:|---:|---:|---:|
| 64K | 0 | OOM in CUDA graph capture (315 MiB free on paper) | – | – |
| 64K | 1 | 14,691 MiB | 960–985 | 50.2–50.3 |
| 64K | 4 | 13,469 MiB | 759 | 44.8 |
| 128K | 3 | 14,833 MiB | 802 (3.6K prompt), 419 (120K prompt) | 46.2 |
| 128K | 4 / 6 | 14,413 / 13,593 MiB | – | – |

Two values are recorded for 64K / 1 layer (960/50.3 and 985/50.2); both were
measured the same day with slightly different prompts.

Same file at 64K **after ECC off** (2026-11-08), 31K-token input:

| Offloaded | VRAM peak | Prefill | Decode short / after 31K |
|---:|---:|---:|---:|
| 1 | 14,683 MiB | 883 | 57.6 / 39.6 |
| 0 | 14,969 MiB | **926** | **60.1 / 40.7** |

A note on behaviour from a five-task sample (2026-08-16): asked about a city that
does not exist, Gemma answered "does not exist", while gpt-oss spent its full
3,000-token budget reasoning and gave no answer. Gemma thinks much longer
(2,756 vs 391 tokens for the same three bullet points), so give it generous
`max_tokens` or a variant with `--reasoning off`. Five tasks are a sample, not a
ranking.

For strict JSON output (document classification), Gemma with thinking was
unreliable: 1 of 8 valid answers with a 2,048-token limit, two endless loops
(16K and 22K tokens) without a limit. With thinking off and
`response_format: json_object` it returned 16 of 16 valid answers in 3–13 s. See
the `gemma-json-64k` entry in the example config.

## Qwen3.8 27B dense (UD-IQ4_XS, 14.25 GB)

| Date | Setup | Prefill | Decode | Note |
|---|---|---:|---:|---|
| 2026-08-19 | 32K, KV q8_0, ECC on, b10380 | 293 | 10.0 | MTP head ignored by this build; 48K+ did not fit |
| 2026-11-08 | 64K, KV q8_0, ECC off | 230–300 | 10.2 at 9.6K, 7.7 at 37.7K | MTP did not start |
| 2026-11-08 | 64K, KV q4_0, MTP | 230–300 | 16.4 / 13.9 / 12.6 at 9.6K / 37.7K / 59K | quality effect of q4_0 KV not measured |
| 2026-11-21 | 48K, KV q8_0, MTP n-max 2 + ngram-mod | ~290 | see [speculative-decoding.md](speculative-decoding.md) | current entry |

On a sample of 14 identification tasks × 3 variants it matched gpt-oss hit for
hit (13/13/10), but took 4–8× longer (140 s vs 30 s per case) and once stayed in
thinking for 24 minutes.

## Ornith 1.0 35B and Ornith 1.5 35B-A3B (IQ4_XS), ECC on

| Model | Context | Offloaded | VRAM | Prefill | Decode |
|---|---|---:|---:|---:|---:|
| Ornith 1.0 35B (17.5 GB) | 128K | 14 | 14,083 MiB | 669 (4K prompt) | 43.0 |
| Ornith 1.5 35B-A3B (19.3 GB) | 128K | 14 | ~14,090 MiB | ~274–302 (18–50K prompt) | – |
| same | 128K | 12 | 14,905 MiB | OOM at 18,617-token prompt | – |
| same, `--fit-target 450` vs 12 by hand | 128K | auto / 12 | 1,011 / 467 MiB free | – | 31.5 / 34.4 |

## Other T4 card (PCIe x4), ECC on

A second T4 in a UGREEN DXP6800 Pro, which gives the card only **PCIe x4**:

* gpt-oss 20B: **49.5 tok/s** decode vs 56.4 on the x8 slot. We attribute the gap
  to the link width, but did not test that separately.
* Qwen3.8 27B, 32K, KV q8_0, no speculation (b11347): prefill 234, decode 9.1
  short / 8.0 code / 6.3 after 22K input. MTP and DFlash did not fit with ECC on.
* Ornith 1.5 35B-A3B **Q4_K_M** (21.7 GB), 64K, **f16 KV**, `--n-cpu-moe 17`,
  `-b 2048 -ub 1280` (b11118): prefill 260 at 65K input, decode 25.2, 14,159 MiB
  peak, 8.9 GiB host RAM.
* Qwen3.6 35B-A3B Q4_K_M (20.4 GB), 64K f16 KV, `--n-cpu-moe 16`, `-ub 512`:
  prefill 188 at 65K input, decode 24.5.

## Thermals and power

The T4 is **power-limited, not thermally limited**. During 24 minutes of
continuous gpt-oss load: mean 78.8 °C / 67 W, max 81 °C / 71 W, the only active
clock limiter was the software power cap. A loaded but idle model keeps the card
at ~59 °C / 28 W instead of 46 °C / 10 W until llama-swap's `ttl` unloads it.
Under load the clock drops from ~1320 to ~1170 MHz around 72 °C.

The PCIe link idles at Gen1 and switches to Gen3 x8 under load. That only affects
model load time.
