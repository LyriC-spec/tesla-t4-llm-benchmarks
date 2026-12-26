# Qwen3.8-27B on two Tesla T4s — built-in MTP versus DFlash-2

**Start with built-in MTP on this setup.** With three proposals and the normal tensor split it generated 28.41 tokens/s on the long lookup, compared with 24.72 for DFlash Q4 and 25.05 for DFlash Q8. MTP needed no separate draft file or output patch. For a short reply to a new 120K document, leaving speculation off finished sooner than either method.

[100 timed requests](requests.csv) · [11 startup checks](checks.csv) · [Reproduction script](reproduce.py) · [Experimental output patch](qwen38-tp.diff) · [Model checksums](models.sha256)

## One Arc Pro B70 versus this T4 pair

[We repeated the eight shared modes on one B70 over USB4 v2](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/c0cb0790968cb37722c2fe1ed32559cacc74c6a1/benchmarks/qwen38-mtp-dflash/). With seven MTP proposals, the pair generated 32.78 tokens/s after 120K input tokens and the B70 reached 45.67. With one proposal, the pair was slightly ahead at 21.07 versus 20.53. Reading the same document and completing the reply took 456.76 s on the pair and 209.71 s on the B70 with speculation off. The B70 used a different host and a patched SYCL build. The comparison includes those differences.

## Pick a setting for the workload

- **Structured output:** MTP with seven proposals led the two lookup tests at 39.24 and 32.78 tokens/s. The answers use a very regular list format. Seven proposals performed poorly on prose.
- **Free writing:** MTP with one proposal had the highest measured rate at 21.30 tokens/s. Its responses were longer, so wall time was about the same as without speculation. None of the modes reliably followed the word limit.
- **Short SQL:** MTP with three proposals reached 33.66 tokens/s. DFlash Q4 with seven was close at 33.11. This is one small SQLite task.
- **New long documents:** A faster token rate could not make up for slower prefill on these 150-token answers. Repeated questions that generated just seven tokens also showed little benefit.

### Decode rates in tokens/s

| Mode | 4K lookup | 120K lookup | Prose | SQL | Peak MiB / card |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 16.06 | 12.76 | 18.13 | 17.73 | 13,967 |
| mtp1 | 26.29 | 21.07 | 21.30 | 26.68 | 14,549 |
| mtp3 | 34.06 | 28.41 | 16.92 | 33.66 | 14,551 |
| mtp7 | 39.24 | 32.78 | 10.87 | 27.26 | 14,559 |
| mirror0 | 15.00 | 12.30 | 15.63 | 15.38 | 14,465 |
| mtpm3 | 30.05 | 25.47 | 15.10 | 30.39 | 15,049 |
| d43 | 30.62 | 24.72 | 15.12 | 31.03 | 15,531 |
| d47 | 31.10 | 23.79 | 10.09 | 33.11 | 15,539 |
| d83 | 30.27 | 25.05 | 15.03 | 31.29 | 16,045 |
| d87 | 31.15 | 23.02 | 9.94 | 33.04 | 16,053 |

All runs use the same Qwen3.8-27B UD-Q5_K_M file and 131,072-token context. The first four modes use the ordinary output layout. The remaining six use a copy of the output weight on each GPU. The final digit gives the maximum number of proposals. For example, `d43` means DFlash Q4_K_M with three proposals and `d87` means Q8_0 with seven. `base0` and `mirror0` disable speculation. `mtpm3` is MTP with mirrored output.

**The output layout matters.** At 120K, MTP with three proposals dropped from 28.41 to 25.47 tokens/s with mirroring. With the layout matched, MTP and DFlash Q8 differed by only 0.42 tokens/s. The difference between the practical configurations therefore includes the cost of the workaround. Q8 took about 514 MiB more per card than Q4 with three proposals and added just 0.34 tokens/s on this lookup.

### How long the user waited

The two short documents used 4,094 and 4,084 tokens including the template. The long pair used 120,030 and 120,056. The first response and cached follow-up are separate requests. Energy covers the long initial request on both GPUs.

| Mode | 4K total (s) | 120K prefill (tok/s) | 120K total (s) | Follow-up (s) | 120K GPU Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| base0 | 18.07 | 269.84 | 456.76 | 1.34 | 16.70 |
| mtp1 | 15.25 | 253.53 | 480.77 | 1.34 | 17.53 |
| mtp3 | 14.02 | 252.57 | 480.74 | 1.44 | 17.52 |
| mtp7 | 13.53 | 253.69 | 477.93 | 1.52 | 17.44 |
| mirror0 | 18.76 | 270.74 | 455.71 | 1.34 | 16.67 |
| mtpm3 | 14.61 | 252.27 | 481.90 | 1.46 | 17.56 |
| d43 | 14.32 | 262.15 | 464.14 | 1.50 | 16.86 |
| d47 | 14.35 | 262.31 | 464.12 | 1.59 | 16.86 |
| d83 | 14.29 | 264.81 | 459.46 | 1.48 | 16.72 |
| d87 | 14.33 | 262.57 | 463.87 | 1.58 | 16.86 |

### Why the task matters

| Mode | 120K accepted | Prose accepted | SQL accepted | Prose tokens | Prose time (s) | SQL time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base0 | — | — | — | 206 | 11.73 | 2.62 |
| mtp1 | 100.00% | 53.48% | 97.44% | 242.5 | 11.86 | 1.99 |
| mtp3 | 97.37% | 28.77% | 95.00% | 252.5 | 15.38 | 1.69 |
| mtp7 | 92.14% | 13.82% | 59.05% | 243 | 22.85 | 2.04 |
| mirror0 | — | — | — | 206 | 13.54 | 2.96 |
| mtpm3 | 97.37% | 28.77% | 95.00% | 252.5 | 17.22 | 1.81 |
| d43 | 84.92% | 27.20% | 95.00% | 252.5 | 17.12 | 1.78 |
| d47 | 60.40% | 12.11% | 78.57% | 243 | 24.56 | 1.79 |
| d83 | 84.92% | 25.91% | 95.00% | 252.5 | 17.20 | 1.77 |
| d87 | 57.87% | 11.71% | 77.38% | 243 | 24.92 | 1.78 |

The ten modes gave identical visible answers for each lookup, follow-up and SQL seed. All **560 fields**, **20 follow-ups** and **100 SQLite fixture checks** were correct. All 20 prose responses exceeded the word limit, ranging from 141 to 206 words. Within each proposal limit the prose answers also matched for a given seed. Different limits produced different responses. This makes generation rate and total time complementary measurements.

## Two different startup failures

1. **Output layout.** DFlash Q4 with three proposals and the standard split stopped at the [per-row assertion](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-backend-meta.cpp#L585-L589). Mirroring the output weight fixed this case. The target model buffer in the log grew from 8,962.83 to 9,460.14 MiB. No assertion was disabled.
2. **Capacity.** With mirrored output, batch 4,096 and microbatch 512, Q8 failed to allocate a 400 MiB CUDA buffer on GPU 0 at both three and seven proposals. Q4 passed. Switching to batch 512 and microbatch 256 allowed both Q8 settings to run with the full 128K window. We used those smaller batches for **every** mode in the main comparison.

The three failed starts are excluded from throughput results. [checks.csv](checks.csv) records the successful probes separately. Labels containing `b` in the DFlash checks indicate the smaller batches. The main 100 requests all finished normally. Maximum observed temperature across both series was 76 °C. Both thermal slowdown counters remained at zero on each GPU.

## Reproduce the test

Use a separate checkout of [llama.cpp b13537](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) and the [NCCL build settings](../muse-glimmer-1m/nccl.md#reproduce). Before building, apply the [opt-in patch](qwen38-tp.diff) from the source root. It affects tensor split for the `qwen35` architecture when `QWEN38_TP_MIRROR=1` is set. Qwen3.8-27B uses that architecture in this GGUF. Leave the switch unset for the ordinary output layout. Build all components in isolation and keep the original binaries for rollback.

```bash
git apply --check /path/to/qwen38-tp.diff
git apply /path/to/qwen38-tp.diff
```

The test used two Tesla T4s (16 GB, ECC off, 70 W each, PCIe 3.0 ×8 per GPU, no NVLink) on a Xeon D-1541 with 128 GB RAM, NVIDIA driver 580.173.02, GCC 12.2, CUDA 12.8 and NCCL 2.27.5. We confirmed NCCL initialization and the selected speculative implementation in each run. Both T4s used tensor split. MTP used the embedded prediction layer. llama.cpp reported a CPU sampler for MTP. This refers to sampling, not placement of the model weights.

[Unsloth target weights](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) · [z-lab DFlash-2 weights](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610) · [SHA-256 checksums](models.sha256)

The Q5 target reports one `nextn_predict_layers` layer and contains `blk.64.nextn` tensors. Both DFlash-2 files use a block size of eight and selector top-k 16. They tap layers 6, 20, 34, 48 and 62 and have no separate embedding or output weight. Q4 and Q8 below refer to the **draft weights**. The target KV cache is FP16 throughout.

### Launch one mode at a time

```bash
mode=mtp3
export GGML_CUDA_ALLREDUCE=nccl NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM NCCL_SOCKET_IFNAME='=lo' NCCL_RAS_ENABLE=0
unset QWEN38_TP_MIRROR
spec=()
case "$mode" in
  base0) ;;
  mirror0) export QWEN38_TP_MIRROR=1 ;;
  mtp1|mtp3|mtp7|mtpm3)
    if [[ $mode == mtpm3 ]]; then export QWEN38_TP_MIRROR=1; fi
    spec=(--spec-type draft-mtp --spec-draft-n-max "${mode: -1}") ;;
  d43|d47|d83|d87)
    export QWEN38_TP_MIRROR=1
    quant=Q4_K_M
    if [[ $mode == d8* ]]; then quant=Q8_0; fi
    spec=(--spec-type draft-dflash --spec-draft-n-max "${mode: -1}"
          --spec-draft-model "Qwen3.8-27B-DFlash2-$quant.gguf") ;;
  *) exit 2 ;;
esac
build/bin/llama-server -m Qwen3.8-27B-UD-Q5_K_M.gguf \
  --alias qwen38 --host 127.0.0.1 --port 18887 --split-mode tensor \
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

A fresh server per mode, in this order: `base0 d43 mtp3 d87 mirror0 mtp7 d83 mtp1 d47 mtpm3`. The two loops used seed order 42 then 41 in the second, fourth, sixth, eighth and tenth modes. The arithmetic warm-up and the 4,122-token seed 43 primer are excluded. The latter is also the input for the independent startup checks. Each 120K request immediately triggers a follow-up with the previous answer. All other requests start without cached tokens.

The journals contain twelve current codes and two absent locations. Four codes replace older values. The scorer checks each field once. The follow-up asks for one current six-digit code. SQL scores count fixtures passed out of five. The prose score checks only the requested 100–140 whitespace-separated words. It cannot assess the factual or stylistic quality of the explanation.

`input_hash` identifies the UTF-8 prompt before chat formatting. Follow-up rows reuse the journal hash. `prompt` counts newly evaluated tokens and `cached` counts reused tokens. The tables show arithmetic means of two server-reported rates and two complete non-streaming request times per workload. Timing excludes model load and input construction. Acceptance pools accepted tokens divided by proposed tokens. NVML energy sums both GPUs over `monitored_s`, including local input sizing where applicable. Host power is excluded. Used memory includes driver reservations. The approximately one-second sampling interval can miss peaks.

These are two examples per task, with sampling enabled. The lookup text has a predictable answer format. Do not extrapolate its decode rates to general chat or infer general quality differences from two seeds.
