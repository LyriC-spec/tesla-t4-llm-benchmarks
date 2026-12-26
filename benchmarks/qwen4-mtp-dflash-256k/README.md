# Qwen4-35B-A3B at 256K on two Tesla T4s

**For a fresh 240K document and a 150-token answer, the T4 pair finished in 317.10 seconds with speculation off.** Seven MTP proposals raised decode from 39.75 to 71.11 tokens/s, but input processing took longer. The full request took 366.88 seconds. Both results use batch 512 and microbatch 256.

[100 timed requests](requests.csv) · [Larger batches and near-full context](large.csv) · [Startup checks](checks.csv) · [Python replay](reproduce.py) · [One B70 compared with two T4s](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/qwen4-mtp-dflash-256k/)

## What fits in 16 GiB per card

We configured a 262,144-token window and used 4,095 or 4,105 input tokens for the short lookup and 240,020 or 240,028 for the long one, including chat formatting. We left room for an answer and a follow-up. We also ran a separate baseline check near the window limit.

**The [128K setup](../qwen4-mtp-dflash/README.md) with FP16 K and V ran out of memory at 256K.** We tried three starts with tensor parallelism, NCCL and the same 512/256 batches. CUDA device 0 failed to allocate 219.08 MiB for the baseline and 1,280 MiB for each of MTP 7 and DFlash-2 Q8 with seven proposals. These numbers describe the failed allocations. They do not measure the extra VRAM required. No prompt ran in those three starts.

We set both target caches to Q8_0 on both systems for the timed comparison. The target's main and indexer buffers totaled 3,400 MiB logically, down from 6,400 MiB with FP16. The additional MTP buffers still used FP16 (512 + 128 MiB). Context length and cache precision both changed from 128K, so the two series cannot isolate the effect of context length.

## Decode rates in tokens per second

`base0` uses normal tensor split without speculation. `mtp` uses Qwen4's built-in prediction layer. `d4` and `d8` use the separate IncoAI DFlash-2 draft in Q4_K_M or Q8_0. The final digit gives the maximum proposals per step. DFlash uses a copy of the output matrix on each GPU. The `mirror0` and `mtpm3` controls use the same layout without speculation and with three MTP proposals, respectively. Peak memory is the highest sampled value on either card for the ten requests in that row.

| Mode | 4K | 240K | Prose | SQL | Peak MiB / card |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 54.47 | 39.75 | 56.99 | 54.90 | 15,139 |
| mtp1 | 65.41 | 46.85 | 49.32 | 61.47 | 16,111 |
| mtp3 | 87.16 | 61.34 | 39.97 | 77.56 | 16,113 |
| mtp7 | 94.50 | 71.11 | 26.52 | 55.39 | 16,117 |
| mirror0 | 50.83 | 37.99 | 52.49 | 50.75 | 15,339 |
| mtpm3 | 78.36 | 57.02 | 35.96 | 70.06 | 16,311 |
| d43 | 72.64 | 55.11 | 36.66 | 69.68 | 15,843 |
| d47 | 69.59 | 51.70 | 26.91 | 63.68 | 15,851 |
| d83 | 74.07 | 56.75 | 36.79 | 65.55 | 15,971 |
| d87 | 70.52 | 55.42 | 26.53 | 63.53 | 15,979 |

- **Structured output.** MTP 7 led at both lengths. For the 240K lookup, [one B70](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/qwen4-mtp-dflash-256k/) reached 72.82 tokens/s with MTP 7 and 84.89 with DFlash-2 Q8 and three proposals.
- **Output placement.** Mirroring reduced 240K MTP 3 from 61.34 to 57.02 tokens/s, very close to DFlash Q8 at 56.75. The [earlier startup test](../muse-glimmer-1m/qwen4-tp.md#short-checks-and-startup-failure) explains this layout. MTP logged CPU sampling of proposals in tensor mode. All 42 target layers stayed on the GPUs.
- **Prose and SQL.** MTP 7 accepted 84.72% of proposals on the long list and 11.05% on prose. The baseline led on prose. MTP 3 led on SQL, saving only 0.07 seconds over the baseline for this short query.

## Time to the full answer

The follow-up asks for one six-digit code with the long prompt still cached. Its time is separate from the first request.

| Mode | 240K prefill (tok/s) | 240K elapsed (s) | Follow-up (s) | Prose (s) | SQL (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 766.53 | 317.10 | 0.72 | 3.49 | 1.10 |
| mtp1 | 661.37 | 366.29 | 0.92 | 4.20 | 1.14 |
| mtp3 | 660.01 | 366.30 | 0.93 | 5.02 | 1.03 |
| mtp7 | 658.35 | 366.88 | 0.97 | 6.94 | 1.29 |
| mirror0 | 765.74 | 317.56 | 0.78 | 3.75 | 1.16 |
| mtpm3 | 663.12 | 364.77 | 0.91 | 5.53 | 1.08 |
| d43 | 713.77 | 339.17 | 0.95 | 5.43 | 1.07 |
| d47 | 717.36 | 337.68 | 1.03 | 6.86 | 1.18 |
| d83 | 712.21 | 339.82 | 0.98 | 5.41 | 1.12 |
| d87 | 715.51 | 338.35 | 0.99 | 6.93 | 1.17 |

## Larger batches and the near-full window

With batch 4,096 and microbatch 512, the [baseline](large.csv) averaged **262.41 seconds** at 240K, down from 317.10. Decode barely changed (39.88 versus 39.75 tokens/s). The two answers scored 27/28 fields combined. With seed 41, the model reported the code for Sonnenau as missing. Both follow-ups passed. Two samples are too few to attribute the miss to batching.

With **260,043 actual input tokens**, the same baseline scored 14/14 and answered the follow-up correctly. It took 291.90 seconds for the initial answer at 39.18 tokens/s during generation. One B70 took 335.40 seconds at 35.83 tokens/s. This was one run per system.

**DFlash-2 Q8 with three proposals hit the VRAM limit at 4,096/512.** The server started and answered the arithmetic warm-up, then failed on the 4K primer. Both devices reported failed 32 MiB CUDA allocations. We recorded no 240K timing for that configuration. Keeping the batch at 4,096 and reducing only the microbatch to 256 [worked for both 240K inputs](micro.csv). The T4 pair averaged 321.62 seconds and 56.07 tokens/s, with 28/28 fields and both follow-ups correct. Peak sampled usage was 16,111 MiB per card.

## Correctness and hardware checks

In the main series all 560 lookup fields, 20 follow-ups and 100 SQLite fixture checks passed. Fifteen of 20 prose responses met the word-count constraint. All seven Q8_0 startup checks scored 14/14. We verified NCCL initialization in each mode. The mirrored MTP 3 control reached 16,311 MiB on a 16,384 MiB card. Small configuration changes could affect whether this fits.

One-second request monitoring recorded peaks of 72 and 75 °C respectively. Neither card reported thermal slowdown in 302 separate cooling checks.

## Reproduce the test

We ran llama.cpp b13537 on a Xeon D-1541 with 128 GB RAM, two Tesla T4s (16 GB, ECC off, 70 W each, PCIe 3.0 ×8 per GPU), driver 580.173.02, GCC 12.2, CUDA 12.8 and NCCL 2.27.5. We used the [same two opt-in patches as the earlier Qwen4 test](../muse-glimmer-1m/qwen4-tp.md#reproduction). Apply [the base change](../muse-glimmer-1m/muse-tp-dflash.diff) and [the Qwen4 change](../muse-glimmer-1m/qwen4-tp.diff) in that order to a separate checkout of [3e09b6332](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d). Then use the [NCCL build settings](../muse-glimmer-1m/nccl.md#reproduce). The output layout switch is specific to this build.

[Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) · [IncoAI DFlash-2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) · [maternion GGUF files](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/tree/7be07e1b0043b6de7365249638ff8444041f6c9c) · [SHA-256 checksums](models.sha256)

The target contains one MTP layer (`qwen4exp.nextn_predict_layers = 1`). The second shard contains the per-layer embedding table (`per_layer_token_embd.weight`). The server mapped 10,986.57 MiB on the CPU. The mapping size does not tell us how much RAM was resident. All 42 target layers ran on GPU. Both DFlash-2 files use a block size of eight, selector top-k 16 and `attn_input` at layers 20, 24, 28, 32 and 36. Q4 and Q8 refer to draft weights. We used the same target weights and Q8_0 K and V settings for all timed runs.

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
  --no-context-shift --ctx-size 262144 --batch-size 512 --ubatch-size 256 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -lv 4 --jinja \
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
    python3 reproduce.py --target 240000 --seed "$seed"
done
```

We started a fresh server for each mode in the following order. `base0 d43 mtp3 d87 mirror0 mtp7 d83 mtp1 d47 mtpm3`. The two loops used seed order 42 then 41 in the second, fourth, sixth, eighth and tenth modes. The arithmetic warm-up and the 4,133-token seed 43 primer are excluded. The independent startup checks used the same primer. Each 240K request immediately triggers a follow-up with the previous answer. All other requests start without cached tokens.

For [the larger baseline batches](large.csv), change the server flags to `--batch-size 4096 --ubatch-size 512`. For the [working DFlash retry](micro.csv) use `--batch-size 4096 --ubatch-size 256`. Start a fresh server for each mode, first `base0` and then `d83`. Run the following in a second terminal. The 260K check uses just one seed and includes its own follow-up.

```bash
mode=base0  # match the server
python3 reproduce.py --task warm
python3 reproduce.py --target 4096 --seed 43
if [ "$mode" = base0 ]; then
    python3 reproduce.py --target 240000 --seed 41
    python3 reproduce.py --target 240000 --seed 42
    python3 reproduce.py --target 260000 --seed 41
else
    python3 reproduce.py --target 240000 --seed 42
    python3 reproduce.py --target 240000 --seed 41
fi
```

The journals contain twelve current codes and two absent locations. Four codes replace older values. The scorer checks each field once. The follow-up asks for one current six-digit code. SQL scores count fixtures passed out of five. The prose score checks only the requested 100–140 whitespace-separated words. It cannot assess the factual or stylistic quality of the explanation.

`input_hash` identifies the UTF-8 prompt before chat formatting. Follow-up rows reuse the journal hash. `prompt` counts newly evaluated tokens and `cached` counts reused tokens. The main tables show arithmetic means of two server-reported rates and two complete non-streaming request times per workload. Timing excludes model load and input construction. Acceptance pools accepted tokens divided by proposed tokens. NVML energy sums both GPUs over `monitored_s`, including local input sizing where applicable. Host power is excluded. Used memory includes driver reservations. The approximately one-second sampling interval can miss peaks.

The main comparison uses two examples per task, with sampling enabled. The lookup text has a predictable answer format. Do not extrapolate its decode rates to general chat or infer general quality differences from two seeds.
