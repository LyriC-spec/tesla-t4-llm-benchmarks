# Qwen4-35B-A3B on two Tesla T4s with MTP and IncoAI DFlash-2

[Follow-up at 256K with Q8_0 KV cache](../qwen4-mtp-dflash-256k/README.md) includes tests at 240K and a near-full baseline check.

**With a 120K document already processed, MTP with seven proposals generated the 150-token list at 82.56 tokens/s.** The same setting reached 65.70 on [one Arc Pro B70 over USB4 v2](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/qwen4-mtp-dflash). For a fresh document, the B70 finished sooner. The T4 pair spent 160 seconds on the input alone with this setting.

[100 timed requests](requests.csv) · [Seven separate checks](checks.csv) · [Replay and scoring](reproduce.py) · [Model checksums](models.sha256) · [B70 comparison and paired results](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/qwen4-mtp-dflash)

## Which setting to use

- **Structured output.** MTP with seven proposals led generation at both input lengths. With three, MTP still beat all four DFlash settings on the long list and needed no external draft file or output workaround.
- **Free writing.** Leaving speculation off produced 58.55 tokens/s. MTP with one proposal came closest at 51.36. MTP with seven fell to 26.10, accepting only 10.24% of proposed tokens on prose, compared with 84.72% on the long list.
- **Short SQL.** MTP with three led at 79.72 tokens/s. Total time differed by less than a tenth of a second between that setting and the baseline on this single query.
- **A new long document with a short answer.** Use the baseline. Higher generation rates saved less time than the extra input processing cost in all speculative modes.

## Decode rates in tokens per second

`base0` uses normal tensor split without speculation. `mtp` uses the embedded prediction layer. `d4` and `d8` denote IncoAI DFlash-2 Q4_K_M and Q8_0. The final digit gives the maximum proposals per step. The two controls `mirror0` and `mtpm3` replicate the output matrix on both cards with speculation off and with three MTP proposals, respectively. All four DFlash modes use the same replication.

| Mode | 4K | 120K | Prose | SQL | Peak MiB / card |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 55.38 | 46.05 | 58.55 | 55.81 | 14,537 |
| mtp1 | 66.55 | 55.66 | 51.36 | 63.19 | 15,213 |
| mtp3 | 88.21 | 71.73 | 43.23 | 79.72 | 15,215 |
| mtp7 | 95.09 | 82.56 | 26.10 | 54.72 | 15,219 |
| mirror0 | 51.35 | 43.47 | 53.64 | 51.56 | 14,737 |
| mtpm3 | 78.83 | 65.71 | 38.77 | 71.75 | 15,413 |
| d43 | 72.51 | 61.43 | 34.56 | 72.63 | 15,245 |
| d47 | 69.10 | 57.94 | 24.83 | 62.56 | 15,251 |
| d83 | 77.64 | 61.45 | 35.14 | 72.62 | 15,373 |
| d87 | 73.31 | 60.25 | 24.82 | 69.38 | 15,379 |

**What the workaround costs.** With three MTP proposals at 120K, mirroring reduced decode from 71.73 to 65.71 tokens/s. Comparing the mirrored MTP control to DFlash Q8 at the same limit leaves a smaller gap of 4.26 tokens/s. The [earlier startup test](../muse-glimmer-1m/qwen4-tp.md#short-checks-and-startup-failure) explains why DFlash uses this layout. We observed the CPU sampler fallback with MTP. This refers to proposal sampling. The target layers remained on the GPUs.

## Time to the full answer

The short journals contained 4,105 and 4,095 input tokens. The longer ones contained 120,041 and 120,067. Each produced a list of 150 tokens. The separate follow-up reused the conversation and generated seven tokens.

| Mode | 120K prefill (tok/s) | 120K elapsed (s) | Follow-up (s) | Prose (s) | SQL (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 885.72 | 138.92 | 0.64 | 3.05 | 1.09 |
| mtp1 | 749.20 | 163.04 | 0.78 | 3.81 | 1.13 |
| mtp3 | 747.91 | 162.73 | 0.79 | 4.49 | 1.01 |
| mtp7 | 750.18 | 161.97 | 0.83 | 7.33 | 1.27 |
| mirror0 | 873.19 | 141.05 | 0.65 | 3.31 | 1.16 |
| mtpm3 | 752.11 | 162.02 | 0.78 | 4.94 | 1.07 |
| d43 | 809.63 | 150.84 | 0.77 | 5.42 | 1.05 |
| d47 | 805.29 | 151.80 | 0.87 | 7.66 | 1.17 |
| d83 | 803.59 | 151.94 | 0.83 | 5.37 | 1.05 |
| d87 | 808.60 | 151.07 | 0.85 | 7.67 | 1.10 |

### Why the earlier 120K test finished sooner

We used batch 512 and microbatch 256 in every mode to match the [Qwen3.8 test](../qwen38-mtp-dflash/README.md). The [earlier Qwen4 series](../muse-glimmer-1m/qwen4-tp.md) used 4,096 and 512. With speculation off the same long inputs took 112.88 seconds there, compared with 138.92 here. Decode was similar at 46.51 and 46.05 tokens/s. These are separate runs and builds. The [B70 batch check](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/qwen4-mtp-dflash#batch-size-check) also measured both settings.

## Correctness and hardware checks

All 560 lookup fields, 20 follow-ups and 100 SQLite fixture checks passed. All 20 prose responses met the word-count constraint. These tests cover two seeds per task. They cannot establish general answer quality or sustained generation speed.

All 100 requests finished normally. The two cards reached 72 and 75 °C in 123 fan checks across the short checks and the main series. Neither card reported thermal slowdown in those samples. The highest sampled memory use was 15,413 MiB per card in the mirrored MTP control. We verified NCCL initialization in each mode.

## Reproduce the test

We ran llama.cpp b13537 on a Xeon D-1541 with 128 GB RAM, two Tesla T4s (16 GB, ECC off, 70 W each, PCIe 3.0 ×8 per GPU), driver 580.173.02, GCC 12.2, CUDA 12.8 and NCCL 2.27.5. We used the [same two opt-in patches as the earlier Qwen4 test](../muse-glimmer-1m/qwen4-tp.md#reproduction). Apply [the base change](../muse-glimmer-1m/muse-tp-dflash.diff) and [the Qwen4 change](../muse-glimmer-1m/qwen4-tp.diff) in that order to a separate checkout of [3e09b6332](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d). Then use the [NCCL build settings](../muse-glimmer-1m/nccl.md#reproduce). The output layout switch is specific to this build.

[Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) · [IncoAI DFlash-2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) · [maternion GGUF files](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/tree/7be07e1b0043b6de7365249638ff8444041f6c9c) · [SHA-256 checksums](models.sha256)

The target contains one MTP layer (`qwen4exp.nextn_predict_layers = 1`). The second shard contains the per-layer embedding table (`per_layer_token_embd.weight`). The server mapped 10,986.57 MiB on the CPU. The mapping size does not tell us how much RAM was resident. All 42 target layers ran on GPU. Both DFlash-2 files use a block size of eight, selector top-k 16 and `attn_input` at layers 20, 24, 28, 32 and 36. Q4 and Q8 refer to draft weights. The target and FP16 KV cache stay the same.

### Launch one mode at a time

```bash
mode=mtp3
export GGML_CUDA_ALLREDUCE=nccl NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM NCCL_SOCKET_IFNAME='=lo' NCCL_RAS_ENABLE=0
unset QWEN4_TP_MIRROR
spec=()
case "$mode" in
  base0) ;;
  mirror0) export QWEN4_TP_MIRROR=1 ;;
  mtp1|mtp3|mtp7|mtpm3)
    if [[ $mode == mtpm3 ]]; then export QWEN4_TP_MIRROR=1; fi
    spec=(--spec-type draft-mtp --spec-draft-n-max "${mode: -1}") ;;
  d43|d47|d83|d87)
    export QWEN4_TP_MIRROR=1
    quant=Q4_K_M
    if [[ $mode == d8* ]]; then quant=Q8_0; fi
    spec=(--spec-type draft-dflash --spec-draft-n-max "${mode: -1}"
          --spec-draft-model "Qwen4-35B-A3B-DFlash2-$quant.gguf") ;;
  *) exit 2 ;;
esac
build/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --alias qwen4 --host 127.0.0.1 --port 18886 --split-mode tensor \
  --main-gpu 0 --gpu-layers all -fit off --parallel 1 --cache-ram 0 \
  --no-context-shift --ctx-size 131072 --batch-size 512 --ubatch-size 256 \
  --flash-attn on --cache-type-k f16 --cache-type-v f16 -lv 4 --jinja \
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 \
  --chat-template-kwargs '{"enable_thinking":false}' "${spec[@]}"
```

### Replay and scoring

From this directory in a checkout of the benchmark repository, run [reproduce.py](reproduce.py) with Python 3. It uses the shared [journal generator](../muse-glimmer-1m/replay.py), [prompts](../muse-glimmer-1m/matrix.py) and [SQLite checks](../muse-glimmer-1m/quality.py). Only standard library modules are required.

```bash
python3 reproduce.py --verify-only
python3 reproduce.py --task warm
for seed in 41 42; do
    python3 reproduce.py --task prose --seed "$seed"
    python3 reproduce.py --task sql --seed "$seed"
done
python3 reproduce.py --target 4096 --seed 43
for seed in 41 42; do
    python3 reproduce.py --target 4096 --seed "$seed"
    python3 reproduce.py --target 120000 --seed "$seed"
done
```

We started a fresh server for each mode in the following order. `base0 d43 mtp3 d87 mirror0 mtp7 d83 mtp1 d47 mtpm3`. The two loops used seed order 42 then 41 in the second, fourth, sixth, eighth and tenth modes. The arithmetic warm-up and the 4,133-token seed 43 primer are excluded. The independent startup checks used the same primer. Each 120K request immediately triggers a follow-up with the previous answer. All other requests start without cached tokens.

The journals contain twelve current codes and two absent locations. Four codes replace older values. The scorer checks each field once. The follow-up asks for one current six-digit code. SQL scores count fixtures passed out of five. The prose score checks only the requested 100–140 whitespace-separated words. It cannot assess the factual or stylistic quality of the explanation.

`input_hash` identifies the UTF-8 prompt before chat formatting. Follow-up rows reuse the journal hash. `prompt` counts newly evaluated tokens and `cached` counts reused tokens. The tables show arithmetic means of two server-reported rates and two complete non-streaming request times per workload. Timing excludes model load and input construction. Acceptance pools accepted tokens divided by proposed tokens. NVML energy sums both GPUs over `monitored_s`, including local input sizing where applicable. Host power is excluded. Used memory includes driver reservations. The approximately one-second sampling interval can miss peaks.

These are two examples per task, with sampling enabled. The lookup text has a predictable answer format. Do not extrapolate its decode rates to general chat or infer general quality differences from two seeds.
