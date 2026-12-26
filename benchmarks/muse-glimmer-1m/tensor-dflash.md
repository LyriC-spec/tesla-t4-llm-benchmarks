# Where should DFlash-2 run on two Tesla T4s?

**Split both Muse Glimmer 1.5 and its draft model across the two cards.** At 512K, moving the draft from CUDA0 alone to both cards improved generation from **13.15 to 28.04 tokens/s** and saved 1,150 MiB on the busier card. The answers matched, including one missed code. Pinning the draft to one T4 was slower than disabling it at that window size.

[All 176 requests](tp-runs.csv) · [13 placement checks](tp-checks.csv) · [Patch](muse-tp-dflash.diff) · [Offline verification and short tasks](tp-replay.py) · [Earlier crash investigation](nccl.md)

[Qwen4 UD-Q4_K_XL with IncoAI DFlash-2](qwen4-tp.md) reached **63.60 tok/s** with three proposals versus **46.51 tok/s** with the normal tensor split and speculation off. For 120K inputs and 150-token answers, the complete response arrived four seconds earlier with speculation off.

## What changes in practice?

Muse always used tensor parallelism across both T4s. In the first comparison NCCL and the mirrored output matrix were fixed. Only the draft changed. **n0** disables DFlash, **s15** pins it to CUDA0 and **n15** uses both cards with the same limit of 15 proposals. Each row averages two different journals followed by one cached question each. Energy covers the initial request. Memory is the highest sampled usage for the configuration.

| Window | Mode | Read (tok/s) | Decode (tok/s) | Full answer (s) | Follow-up (s) | Fields /28 | GPU Wh | Peak MiB on busier GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | n0 | 401.70 | 16.32 | 334.30 | 9.57 | 28 | 12.21 | 9337 |
| 128K | s15 | 342.89 | 19.96 | 381.12 | 12.17 | 28 | 13.03 | 12857 |
| 128K | n15 | 394.49 | 50.61 | 316.86 | 5.20 | 28 | 11.55 | 11693 |
| 256K | n0 | 322.57 | 15.07 | 784.92 | 14.51 | 28 | 28.42 | 10297 |
| 256K | s15 | 284.07 | 15.32 | 884.77 | 17.57 | 28 | 30.52 | 13801 |
| 256K | n15 | 318.06 | 35.93 | 772.13 | 8.20 | 28 | 27.93 | 12651 |
| 512K | n0 | 238.43 | 14.45 | 2060.26 | 17.49 | 27 | 74.40 | 12215 |
| 512K | s15 | 215.44 | 13.15 | 2276.28 | 23.99 | 27 | 79.18 | 15725 |
| 512K | n15 | 235.87 | 28.04 | 2058.56 | 12.42 | 27 | 74.25 | 14575 |

This matches the output layout to isolate the effect of DFlash. A single short check with 4,220 input tokens reached 24.02 tok/s with the ordinary split (u0) and 20.60 with the mirrored control (n0). The long comparisons below use n0, so they do not measure speedup over a stock build. See the [earlier unmodified results](nccl.md) for context.

At 128K, n15 generated text 3.10× as fast as n0. At 512K it was 1.94× as fast. For a new 480,000-token input, reading the text dominated the wait. The mean time saved on the complete first response was only **1.70 seconds in about 34 minutes**, well within plausible run-to-run variation. For a follow-up on the cached text, the mean dropped from 17.49 to 12.42 seconds.

The two draft placements gave identical visible answers on all six long documents and all six follow-ups. For each placement the server accepted the same fraction of proposals in each window. Most of the time difference was outside the measured draft generation call. We did not isolate verification, scheduling and transfers from one another.

| Window | Mode | Accepted | Accepted per call | Draft ms/call | Total decode ms/call |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128K | s15 | 38.62% | 5.79 | 24.98 | 339.98 |
| 128K | n15 | 38.62% | 5.79 | 25.59 | 134.03 |
| 128K | i15 | 34.90% | 5.24 | 25.68 | 133.25 |
| 256K | s15 | 29.89% | 4.48 | 25.04 | 357.39 |
| 256K | n15 | 29.89% | 4.48 | 25.74 | 152.37 |
| 256K | i15 | 30.19% | 4.53 | 25.43 | 148.30 |
| 512K | s15 | 27.59% | 4.14 | 25.03 | 391.73 |
| 512K | n15 | 27.59% | 4.14 | 25.05 | 183.74 |
| 512K | i15 | 31.10% | 4.67 | 25.63 | 190.02 |

These measurements pool the two initial requests per row. With n15, the average number of accepted tokens per call fell from 5.79 to 4.14 with longer context. With i15 it actually rose a little from 256K to 512K while total time per call increased. A higher acceptance rate alone cannot predict throughput.

## Draft limit and communication between cards

The n modes use NCCL and the i modes use llama.cpp's internal AllReduce. Both cards run the draft whenever enabled in this table.

| Mode | 128K tok/s | 256K tok/s | 512K tok/s | 128K fields | 256K fields | 512K fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| n0 | 16.32 | 15.07 | 14.45 | 28/28 | 28/28 | 27/28 |
| n3 | 24.11 | 22.87 | 21.97 | 28/28 | 28/28 | 28/28 |
| n7 | 23.32 | 21.22 | 21.55 | 28/28 | 28/28 | 28/28 |
| n11 | 45.41 | 37.72 | 30.65 | 28/28 | 27/28 | 27/28 |
| n15 | 50.61 | 35.93 | 28.04 | 28/28 | 28/28 | 27/28 |
| i0 | 15.90 | 15.63 | 13.39 | 28/28 | 28/28 | 28/28 |
| i3 | 25.14 | 22.61 | 23.49 | 28/28 | 28/28 | 28/28 |
| i7 | 22.78 | 20.46 | 20.06 | 28/28 | 27/28 | 28/28 |
| i11 | 46.52 | 36.70 | 31.66 | 28/28 | 26/28 | 28/28 |
| i15 | 46.91 | 37.97 | 29.96 | 28/28 | 28/28 | 28/28 |

**For one setting across all three windows, we would start with internal AllReduce and 15 proposals.** It returned all 84 fields correctly, and the 512K follow-up averaged 9.32 seconds. For 128K, n15 had the highest measured decode rate. For 512K, i11 had the highest decode rate, but i11 also missed a field in each 256K document. With two samples per cell, small differences cannot establish a stable ranking. In particular, the first answer at 512K took longer with i15 than with n15 (2,161 vs 2,059 seconds).

### Accuracy

The two inputs contained 120,134 / 120,160, 240,140 / 240,169 and 480,154 / 480,147 tokens respectively, including chat formatting. Each journal asks for twelve current codes, four of which supersede earlier entries, and two absent locations. A correct answer for an absent location is `FEHLT`. We checked all 924 fields and all 66 separate follow-up answers. The only eight errors were incorrect `FEHLT` responses.

| Window | Seed | Missed entry | Modes |
|---|---:|---|---|
| 256K | 41 | Lindenried 969818 | n11, i7, i11 |
| 256K | 42 | Dornheim 768768 | i11 |
| 512K | 41 | Moosburg 756315 | n0, s15, n15, n11 |

All 66 follow-ups were correct. The 512K miss recurred with speculation off. The test uses sampling and only two seeds. It cannot establish a quality effect of DFlash or NCCL, or guarantee exact lookup on other documents.

### Short tasks with the 128K window

| Mode | Prose tok/s | Prose s | SQL tok/s | SQL s |
| --- | ---: | ---: | ---: | ---: |
| n0 | 18.60 | 62.44 | 18.10 | 24.01 |
| s15 | 15.24 | 75.09 | 12.47 | 39.08 |
| n15 | 44.61 | 25.84 | 36.53 | 13.57 |
| i15 | 36.49 | 26.47 | 35.01 | 17.90 |

The German prose task requested a 100–140 word explanation. All 22 answers met the length constraint (111–137 whitespace-separated words). We did not grade the explanations for factual quality. All 22 SQL answers passed all five [SQLite fixtures](quality.py), including ties, duplicates and nulls. Output lengths varied with sampling. These two prompts illustrate different workloads and are too small for a general coding or writing evaluation.

## How to repeat the comparison

Use two Tesla T4s (16 GB, ECC off, 70 W each, PCIe 3.0 ×8 per card, no NVLink) and a single request at a time. Our host has a Xeon D-1541 and 128 GB RAM. See the [toolchain and NCCL build](nccl.md#reproduce). Start from a clean [llama.cpp b13537](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) and apply only [this patch](muse-tp-dflash.diff) before building. It replaces the [earlier experiment](dflash-mirror.md). It adds a field to `llama_model_params`. Rebuild the server and libraries together in a fresh directory, and keep the original binaries separate for rollback.

```bash
git apply --check /path/to/muse-tp-dflash.diff
git apply /path/to/muse-tp-dflash.diff
```

The [drafter borrows the target output projection](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/models/dflash.cpp#L319-L340). The stock tensor split divides the vocabulary row needed for top-16 selection. The patch keeps a copy on each T4 when Muse uses DFlash with tensor split. Setting `MUSE_TP_MIRROR_CONTROL=1` also enables it for a matched no-draft control. The target model buffer in the log grew from 7,115.52 to 7,476.23 MiB. The server reported 53/53 target layers and, where used, 6/6 draft layers on GPU. It used the device buffer for target features. We checked the selected AllReduce implementation at every launch.

| Label | Communication | Drafter | Output projection |
|---|---|---|---|
| n0 / i0 | NCCL / internal | Off | Mirrored using the control switch |
| n3, n7, n11, n15 | NCCL | Both T4s | Mirrored automatically |
| i3, i7, i11, i15 | Internal | Both T4s | Mirrored automatically |
| s15 | NCCL | CUDA0 only | Mirrored automatically |
| u0, s3 | NCCL | Off, CUDA0 only | Standard split, mirrored respectively. Short checks only |

Use the [FP16 launch settings](fp16.md#reproducing-the-comparison) with the following equivalent example. The main weights are quantized. FP16 refers to the target KV cache. The suffix on a mode is the draft limit. The server identifies the draft as `draft-dflash2`.

```bash
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM
export NCCL_SOCKET_IFNAME='=lo' NCCL_RAS_ENABLE=0
mode=n15
ctx=131072  # or 262144 or 524288
unset MUSE_TP_MIRROR_CONTROL
export GGML_CUDA_ALLREDUCE=nccl
if [[ $mode == i* ]]; then export GGML_CUDA_ALLREDUCE=internal; fi
draft=()
if [[ $mode == n0 || $mode == i0 ]]; then
    export MUSE_TP_MIRROR_CONTROL=1
elif [[ $mode != u0 ]]; then
    draft=(--spec-type draft-dflash --spec-draft-n-max "${mode:1}"
           --spec-draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf)
    if [[ $mode == s* ]]; then draft+=(--spec-draft-device CUDA0); fi
fi
build/bin/llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --alias muse1.5 --host 127.0.0.1 --port 18885 --split-mode tensor \
  --main-gpu 0 --gpu-layers all -fit off --parallel 1 --cache-ram 0 \
  --no-context-shift --ctx-size "$ctx" --batch-size 4096 --ubatch-size 512 \
  --flash-attn on --cache-type-k f16 --cache-type-v f16 -lv 4 --jinja \
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 \
  --chat-template-kwargs '{"reasoning_effort":"medium","current_date":"2026-12-24"}' \
  "${draft[@]}"
```

The SHA-256 digests are `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` for the target and `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` for the [Unsloth Q4_K_M draft](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf).

### Requests and checks

Use Python 3 and the files in this directory. [matrix.py](matrix.py) defines the prompts, order, seeds and settings. Warm each fresh server with “Wie viel ist 17 plus 8? Antworte nur mit der Zahl.” (seed 42, limit 160). At 128K, run prose and SQL for each seed in sequence. Then, at every window size, prime with the short lookup and send both long requests with their immediate follow-ups. For the separate placement checks, run only the arithmetic warm-up and the short lookup in a fresh 128K server.

```bash
python3 tp-replay.py                    # offline checks of published hashes and coverage
python3 tp-replay.py --task prose --seed 41
python3 tp-replay.py --task sql --seed 41
# repeat the two tasks for seed 42, then prime
python3 replay.py --target 4096 --seed 43
python3 replay.py --target 120000 --seed 41  # includes the follow-up
python3 replay.py --target 120000 --seed 42
```

Use targets 240000 and 480000 for the other windows. Order varies by configuration. Long requests allow 1,536 generated tokens and follow-ups allow 512. The prose and SQL tasks allow 4,096 each. In a separate pilot, 1,024 tokens cut off both prose answers, so we restarted before completing a long request. The pilot is excluded from all tables.

### Reading the CSV files

- `input_hash` identifies the UTF-8 prompt before chat formatting. A follow-up carries the hash of the original journal. `prompt` counts newly evaluated tokens, `cached` counts reused tokens. A new journal starts with zero cached tokens.
- `generation_ms` and `decode_tps` include reasoning. `elapsed_s` is wall time for the complete non-streaming chat request, excluding model load and local input construction. We did not measure time to first visible token.
- `rounds` and `draft_ms` come from differences in the cumulative [draft call and timing counters](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/common/speculative.cpp#L3760-L3790). We cross-checked proposed and accepted counts against the API. `decode_ms_per_call` divides the whole generation time by the number of draft calls. It includes verification and other work and is not an isolated kernel measurement.
- `gpu_j` sums both NVML board energy deltas over `monitored_s`, including local journal sizing where applicable. Host power is excluded. Temperature and used memory are sampled roughly once per second, including driver reservations. Brief peaks can fall between samples.
