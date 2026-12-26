# Qwen4 with IncoAI DFlash-2 on two Tesla T4s

[Follow-up with MTP, two draft quantizations and a single B70](../qwen4-mtp-dflash/README.md). The follow-up uses smaller batches. The results below cover DFlash versus the baseline at batch 4,096 and microbatch 512.

**For this 128K setup, three draft tokens gave the fastest generation.** With [IncoAI's long-context draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) and the experimental mirrored output projection, Qwen4-35B-A3B generated **63.60 tokens/s** versus **46.51** with the normal tensor split and speculation off. For a short answer after reading a long document, we would leave DFlash off. The complete response arrived about four seconds earlier that way.

[Individual requests](qwen4-tp.csv) · [Replay](qwen4-replay.py) · [Qwen4 patch](qwen4-tp.diff) · [Related Muse comparison](tensor-dflash.md)

## Two documents in a 128K window

These are two synthetic German journals, one with 120,041 and one with 120,067 input tokens including the template. The same seeds and input hashes were used in every mode. Each fresh request asks for 14 fields. A separate cached follow-up asks for a single six-digit code. Rates and times are arithmetic means. The acceptance percentage pools the two initial responses.

| Mode | Draft limit | Prefill (tok/s) | Decode (tok/s) | Accepted | Full answer (s) | Follow-up (s) | Fields /28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| u0 | Off | 1,095.94 | 46.51 | — | 112.88 | 0.62 | 28 |
| m0 | Off | 1,078.07 | 43.84 | — | 114.88 | 0.65 | 28 |
| m3 | 3 | 1,048.79 | **63.60** | 79.92% | 116.94 | 0.78 | 28 |
| m7 | 7 | 1,049.87 | 57.40 | 44.84% | 117.08 | 0.84 | 28 |

The four modes returned identical visible answers on each document and each follow-up. Every initial answer used 150 generated tokens and every follow-up used seven. All eight follow-ups were correct. Relative to u0, m3 increased generation throughput by 37% but reduced prefill throughput by about 4%. Relative to m0, which uses the same mirrored output as m3, generation throughput rose by 45%. We did not test sustained long-form generation.

## Short checks and startup failure

Each successful mode also ran one short journal of 4,133 input tokens at the same context allocation. All four scored 14/14.

| Output layout | Draft limit | Decode (tok/s) | Full response (s) |
|---|---:|---:|---:|
| Split | Off | 58.36 | 5.89 |
| Mirrored | Off | 54.76 | 6.09 |
| Mirrored | 3 | 74.16 | 5.65 |
| Mirrored | 7 | 68.65 | 5.88 |

With the normal output split and draft limit 3, the process aborted at startup before serving a request. The [per-row assertion in ggml-backend-meta.cpp](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-backend-meta.cpp#L585-L589) rejected a split over axis 0. This failure is excluded from the timing tables. Replicating the Qwen4 output matrix on both cards let the same draft run with tensor split. The target model buffer in the log grew from 11,673.41 to 11,872.34 MiB. No assertion was disabled. This is a local workaround tested only on this build and these prompts.

Peak sampled NVML usage reached 15,861 MiB per T4 with driver reservations included. This left little headroom. There was no observed thermal slowdown. The highest sampled temperature was 73 °C.

## Model and test conditions

We used [Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) with a 131,072-token context and FP16 KV on two 16 GB Tesla T4s. The second shard contains the `per_layer_token_embd.weight` table. llama.cpp reported 10,986.57 MiB in a CPU-mapped buffer for that shard. The mapping size does not measure resident RAM. It also reported 42/42 target layers and, for the speculative runs, 6/6 draft layers on the GPUs. This is a different target quantization from the [older Q6 tests](../../docs/dual-t4-qwen4.md).

[IncoAI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) fine-tuned the RadixArk draft on long-context examples. We used the [maternion Q8_0 conversion](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/tree/7be07e1b0043b6de7365249638ff8444041f6c9c). We did not compare the two training checkpoints. The selected GGUF has block size 8, selector top-k 16 and taps layers 20, 24, 28, 32, 36. We verified `dflash.target_feature_tap=attn_input` in the GGUF and server logs. See the [llama.cpp explanation](https://github.com/ggml-org/llama.cpp/pull/33695) of why this matters. This draft uses the target's embedding and output weights. It is specific to Qwen4.

SHA-256 checksums in order of target shard 1, target shard 2 and Q8_0 draft:

```text
df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
17c84eccc8a932aa29a80d9b7458d47d186b2ce22a796a35155a4701a9ad0d62
```

## Reproduction

Use an isolated checkout of [llama.cpp b13537](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) and the [same hardware and NCCL build options](nccl.md#reproduce) as for Muse. Apply [the base patch](muse-tp-dflash.diff), then [the opt-in Qwen4 change](qwen4-tp.diff). Rebuild all components together. There is no need to change an existing installation. To roll back, use the original binaries and libraries.

```bash
git apply --check /path/to/muse-tp-dflash.diff
git apply /path/to/muse-tp-dflash.diff
git apply --check /path/to/qwen4-tp.diff
git apply /path/to/qwen4-tp.diff
```

The `u0` control uses the normal output layout. The three `m` modes explicitly replicate the output projection, including the no-draft `m0` control. All four use the same test binary and tensor split across both cards. Both T4s run the draft when enabled. The label suffix is the maximum draft length.

```bash
mode=m3   # u0, m0, m3, m7
export GGML_CUDA_ALLREDUCE=nccl NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM NCCL_SOCKET_IFNAME='=lo' NCCL_RAS_ENABLE=0
unset MUSE_TP_MIRROR_CONTROL QWEN4_TP_MIRROR
if [[ $mode == m* ]]; then export QWEN4_TP_MIRROR=1; fi
draft=()
if [[ $mode == m3 || $mode == m7 ]]; then
    draft=(--spec-type draft-dflash --spec-draft-n-max "${mode:1}"
           --spec-draft-model Qwen4-35B-A3B-DFlash2-Q8_0.gguf)
fi
build/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --alias qwen4 --host 127.0.0.1 --port 18886 --split-mode tensor \
  --main-gpu 0 --gpu-layers all -fit off --parallel 1 --cache-ram 0 \
  --no-context-shift --ctx-size 131072 --batch-size 4096 --ubatch-size 512 \
  --flash-attn on --cache-type-k f16 --cache-type-v f16 -lv 4 --jinja \
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 \
  --chat-template-kwargs '{"enable_thinking":false}' "${draft[@]}"
```

Run the [Qwen4 replay](qwen4-replay.py) in this directory with [replay.py](replay.py) and [the data](qwen4-tp.csv). Use `--verify-only` for offline hash checks. The prompt generator and scoring are shared with Muse. Row counts are specific to Qwen4's tokenizer. The short check at seed 43 ran separately after the same arithmetic warm-up as in [the Muse test](tensor-dflash.md#requests-and-checks). For each long test we restarted the server, warmed it with arithmetic, primed it with the short request and ran both long documents with immediate follow-ups.

```bash
python3 qwen4-replay.py --target 4096 --seed 43
python3 qwen4-replay.py --target 120000 --seed 41
python3 qwen4-replay.py --target 120000 --seed 42
```

Long-test order was u0, m7, m0, m3. Seed order was reversed for m7 and m3. All initial requests used zero cached tokens. Timings cover complete HTTP requests, excluding model load. See [the column definitions](tensor-dflash.md#reading-the-csv-files). Two samples per mode are insufficient for a general speed or accuracy claim.
