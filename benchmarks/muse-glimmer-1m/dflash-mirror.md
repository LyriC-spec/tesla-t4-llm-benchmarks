# Running DFlash-2 with tensor split on two Tesla T4s

**Keeping a complete copy of Muse's output weight on each GPU let DFlash-2 run with tensor split.** With 15 draft tokens, FP16 KV and NCCL we measured **51.95, 37.04 and 27.98 tok/s** at 128K, 256K and 512K. This is a local experiment on Muse Glimmer 1.5 30B with llama.cpp b13537. It changes how Muse's output projection is stored. We did not disable any assertion.

[Follow-up with 176 requests](tensor-dflash.md) — At 512K, splitting DFlash-2 across both T4s reached **28.04 tok/s** versus **13.15 tok/s** with the draft on CUDA0 alone. Muse used tensor split in both cases. The new comparison includes a narrower patch and matched controls.

[One-line patch](muse-mirror.diff) · [12 long requests (CSV)](dflash-mirror.csv) · [9 short checks (CSV)](dflash-mirror-short.csv) · [Unmodified NCCL comparison and crash analysis](nccl.md)

## Why it works on this model

Our DFlash-2 GGUF shares the target's output projection. In the stock tensor build the selector asks for the top 16 candidates on a vocabulary row split across GPUs. The backend requires a full row for that operation. Even pinning the drafter to CUDA0 left the shared projection split.

The patch extends the existing mirrored placement of `output.weight` to Muse Glimmer. Each device can compute the full row. Other layers still use tensor split. The target's reported `Meta() model buffer size` rose from 7,115.52 to 7,476.23 MiB. The draft model and its buffers use additional memory. The highest sampled NVML reading during the 512K test was about 14,575 MiB per card, including driver reservations.

## New documents with DFlash-2

Same machine and documents as the [unmodified build](nccl.md). Each row averages two initial requests. Accepted percentage is the total accepted draft tokens divided by all proposals for those two requests. Follow-up time averages two separate cached questions.

| Window | Actual prompt tokens, seeds 41 / 42 | Prefill (tok/s) | Decode (tok/s) | Accepted | First response (s) | Follow-up (s) | Correct fields, 41 / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128K | 120,134 / 120,160 | 403.24 | 51.95 | 38.62% | 309.97 | 5.06 | 14 / 14 |
| 256K | 240,140 / 240,169 | 327.83 | 37.04 | 29.89% | 749.11 | 7.98 | 14 / 14 |
| 512K | 480,154 / 480,147 | 236.20 | 27.98 | 27.59% | 2,055.71 | 12.43 | 13 / 14 |

Five of six initial responses were perfect. The 512K seed 41 answer was identical to the unmodified NCCL answer, including the missing Moosburg code. All six follow-ups were correct. The data cover one structured retrieval task with a repetitive output format. We have not established general output equivalence or reliability on other models.

At 512K the unmodified tensor build with NCCL and no drafter decoded at 14.39 tok/s and took 2,110.03 seconds for the first answer. The modified build with DFlash-2 cut about 54 seconds from that wait. Reading the input dominated the request. The unmodified layer control still finished sooner at 1,886.07 seconds. The experiment changes both output placement and speculative decoding, so the rate difference cannot be attributed to NCCL alone.

## Short checks

These used a 131,072-token allocation with **4,220–4,241 actual input tokens**. Means over seeds 41, 42 and 43. All nine answers scored 14/14 and the server recorded accepted proposals in every run.

| Tensor communication | Draft limit | Mean decode (tok/s) |
|---|---:|---:|
| Internal AllReduce | 3 | 29.78 |
| NCCL | 3 | 30.30 |
| NCCL | 15 | 64.29 |

## Reproduce the experiment

Use a **separate checkout** of [llama.cpp b13537](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d/). This change affects every Muse Glimmer tensor-split run made with the patched library, including runs without DFlash. In the source root, apply the [patch](muse-mirror.diff) and build in a separate directory using the [NCCL build settings](nccl.md#reproduce).

```bash
git apply --check /path/to/muse-mirror.diff
git apply /path/to/muse-mirror.diff
```

Use the [FP16 launch command](fp16.md#reproducing-the-comparison) with the patched library, `SPLIT=tensor`, `GGML_CUDA_ALLREDUCE=nccl`, and the same window and template date. Add the following arguments for the long tests. Leave the drafter's placement at its default.

```bash
--spec-type draft-dflash \
--spec-draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
--spec-draft-n-max 15
```

The server selected `draft-dflash2` from the draft metadata. The draft SHA-256 is `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`. We used the same target weights, warm-up, sampling and [replay script](replay.py) as in the paired comparison. Use targets 120000, 240000 and 480000 with seeds 41 and 42. For the short checks use target 4096 and seeds 41–43 after the arithmetic warm-up.

To undo the source change, run `git apply -R /path/to/muse-mirror.diff` and rebuild, or switch back to the unmodified binary and libraries. This patch is experimental and has only been checked on the hardware and inputs above.
