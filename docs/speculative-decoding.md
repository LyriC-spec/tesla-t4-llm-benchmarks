# Speculative decoding on a T4

Speculative decoding lets a cheap predictor propose a few tokens that the real
model then verifies in one pass. On a bandwidth-bound card like the T4 that can
pay off well, but only if the predictor is right often enough and its memory
fits next to the model.

Three kinds were used here:

* **MTP head** (`--spec-type draft-mtp`): some models ship extra
  "multi-token prediction" layers, either inside the GGUF (Qwen3.8, Bonsai 2.5)
  or as a separate small file (Unsloth's head for Gemma 4 26B).
* **`ngram-mod`**: no model at all. It proposes continuations from text that
  already appeared in the context. Ideal when the answer repeats the input.
* Combined: `--spec-type ngram-mod,draft-mtp`.

## Qwen3.8 27B dense: from unusable to usable

Plain, the dense 27B decodes at **10 tok/s** on a T4. In August (llama.cpp
`b10380`) its MTP head was simply ignored (`unused tensor blk.64.nextn.*`); by
November llama.cpp supported it.

48K context, KV `q8_0`, `-ub 256 -b 256`, `--spec-draft-n-max 2`, llama.cpp
`b12602`:

| Task | MTP only | MTP + `ngram-mod` |
|---|---:|---:|
| Normal text | 18.2 | 18.5 |
| Normal text after 9.5K input | 17.3 | 17.3 |
| Write a file back with two edits | 20.9 | **109.9** |
| Same, 5,343-token Python file | — | 108.4 |
| Edit through tool calls (agent style) | 20.5 | **35.2** |

Outputs were byte-identical to the expected result. The copy task took 13 s
instead of 68 s. The n-gram table persists across requests, so repeated text
gets faster as well.

The `ngram-mod` settings used:

```
--spec-type ngram-mod,draft-mtp
--spec-draft-n-max 2
--spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 64
```

Earlier, with KV `q4_0` to make 64K fit, MTP alone gave 16.4 / 13.9 / 12.6
tok/s at 9.6K / 37.7K / 59K input, against 9.6 / 8.0 / 7.1 without (1.7–1.8×,
74–76 % of drafts accepted). We did not measure how `q4_0` KV affects answer
quality, so we went back to `q8_0` at 48K.

**n-max 3 vs 2:** at 40K, n-max 3 was 2–10 % faster. At 48K it did not start: the
MTP context was **73 MiB** short. Not worth giving up 8K of context for.

## Gemma 4 26B-A4B with Unsloth's MTP head

The head is a separate 252 MB file
(`mtp-gemma-4-26B-A4B-it.gguf` from `unsloth/gemma-4-26B-A4B-it-qat-GGUF`).

```
--spec-type draft-mtp
--spec-draft-model /models/mtp-gemma-4-26B-A4B-it.gguf
--spec-draft-ngl 99
-ctkd q8_0 -ctvd q8_0
--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0
```

T4, 64K, two runs each:

| Task | tok/s | drafts accepted |
|---|---:|---:|
| Code | 87.4 / 81.5 | 73 % / 69 % |
| Prose | 65.9 / 64.6 | 48 % / 48 % |
| List | 90.3 / 86.4 | 78 % / 75 % |
| Answer after 59K-token needle prompt | 44.7 | 62 % |

**Caveat:** we have no run with the same script *without* MTP on the T4. Our
plain-Gemma references on the T4 are 60–62 tok/s on short prompts and 26 tok/s at
91K, from different prompts. On a 16 GB RTX 2000 Ada the same script gave
code 70 → 106, prose 70 → 87, list 71 → 115 and 34 → 47–52 at 59K.

The price is memory: draft KV plus the MTP context's own compute buffer
(~525 MiB, 454 MiB with `-ub 256`). That is why this entry runs at 64K while
plain Gemma runs at 96K.

## What did not help or did not fit

* **MoE models with few active parameters** gain little from MTP in our tests on
  other hardware. Gemma 26B (4B active) is the exception here, with a dedicated
  head.
* gpt-oss 20B, Gemma 26B (base GGUF) and LFM2.5-24B contain no MTP layers.
* On a T4 **with ECC on**, neither MTP nor a DFlash draft model fit next to
  Qwen3.8 27B at 32K (128 MiB short / 662 MiB draft).
* Do not compare acceptance across sampling settings: the same Qwen3.8 entry
  accepted 45–63 % of drafts with thinking at temperature 0.6 and 83–90 % in the
  later production setup.
