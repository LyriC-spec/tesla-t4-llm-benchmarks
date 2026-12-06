# ECC off: the missing gigabyte

The T4 ships with ECC enabled. ECC stores check bits in the card's own memory, so
`nvidia-smi` shows **15,360 MiB** instead of 16,384. On a card where every model
in this repo runs within a few hundred MiB of the limit, that gigabyte decides
what fits.

## How

```bash
nvidia-smi -q -d ECC | grep -A2 "ECC Mode"   # Current / Pending
sudo nvidia-smi -e 0                         # disable; shows "Pending: Disabled"
sudo reboot                                  # takes effect after reboot (or GPU reset)
```

Things we ran into:

* The change only takes effect after a **reboot or GPU reset**. Until then
  `nvidia-smi` shows *Pending: Disabled* and the card still has ECC on.
* On one host the pending change was lost on a reboot triggered through the NAS
  API. Running `sudo nvidia-smi -r` (GPU reset, nothing may use the card)
  right after `-e 0` worked reliably.
* The setting is stored on the card. But one card that had a pending change and
  was then moved to another machine still had ECC on there, and the command had
  to be repeated. **Check after every move or firmware update.**

## What you gain

| State | `memory.total` | reserved by driver | usable by llama.cpp |
|---|---:|---:|---:|
| ECC on (default) | 15,360 MiB | ~448 MiB | 14,912 MiB |
| ECC off | 16,384 MiB | 455 MiB | **15,929 MiB** |

Note the driver reserve: with ECC off `nvidia-smi` reports 16,384 MiB total, but
llama.cpp can allocate 15,929. Compute your headroom against that, not
against 16,384.

**Speed**, gpt-oss 20B MXFP4, 32K context, flash attention, KV `q8_0`, three runs
each, same card, measured the evening before and right after the reboot:

| | short answer (500 tokens) | answer after 10K input | prefill 10,224 tokens |
|---|---:|---:|---:|
| ECC on | 51.0 / 51.7 / 52.4 | 40.2 / 40.4 / 40.8 | 1221 / 1229 / 1235 |
| ECC off | 54.3 / 54.9 / 55.8 | 41.7 / 42.1 / 42.5 | 1266 / 1277 / 1290 |
| | **+6 %** | **+4 %** | **+4 %** |

Three runs per side is a small sample. The direction is consistent with ECC
check-bit traffic eating memory bandwidth, but treat the size of the effect as
approximate.

**What now fits that did not before:**

* Gemma 4 26B-A4B QAT at **64K with nothing offloaded** (before: one expert layer
  in system RAM). 3–5 % faster: prefill 883 → 926 tok/s at 31K input, decode
  57.6 → 60.1.
* The same Gemma at **96K completely on the card** (15,469 MiB peak).
* Qwen3.8 27B dense with an MTP head at 48K (15,847 MiB peak).
* Gemma 26B with its MTP head at 64K (15,577 MiB peak).

## The trade-off

Without ECC, a bit flip in VRAM is neither corrected nor reported. For LLM
inference at home a flipped bit would at worst disturb one generation. For
training or anything where silent corruption matters, keep ECC on. Our card has
run without ECC since November 2026 and we noticed nothing unusual, but without
ECC we would not have been told either.
