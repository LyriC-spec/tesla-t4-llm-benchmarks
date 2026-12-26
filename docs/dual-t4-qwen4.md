# Qwen4-35B-A3B Q6 on two T4: the best model for this box

Measured 2026-12-07 on the dual-T4 machine described in [dual-t4.md](dual-t4.md).

[Qwen4 UD-Q4_K_XL with IncoAI DFlash-2](../benchmarks/muse-glimmer-1m/qwen4-tp.md) reached **63.60 tok/s** with three proposals versus **46.51 tok/s** with the normal tensor split and speculation off. For 120K inputs and 150-token answers, the complete response arrived four seconds earlier with speculation off.

**Short version:** with llama.cpp and tensor split, Qwen4-35B-A3B in Unsloth
`UD-Q6_K` (51 GB on disk, split over two files) runs at **51–52 tok/s** on two T4
and reads a 19.5K-token prompt in 17 s. It is the only model we tested that
finished a multi-hour agent task on its own. Strata, the MoE runtime, gets the
same model to 20 tok/s on one card and is the wrong tool here.

## Setup

* **llama.cpp**: `ghcr.io/ggml-org/llama.cpp:full-cuda` (build of 2026-12-05),
  `llama-server -ngl 99 -fa on -c 32768`, either `-sm layer` or `-sm tensor`.
  We observed about 14 GB of VRAM in use per card. The command did not
  explicitly move experts to the CPU. The model also includes a per-layer
  embedding (PLE) table that [llama.cpp can read on demand](https://github.com/ggml-org/llama.cpp/blob/a105b192467c08611c1a00aec4f322bb947275ee/src/models/qwen4exp.cpp#L217-L218).
  We did not record how much of that table was resident in host RAM.
* **Strata Ultra**: `strata-engine/Qwen4-35B-A3B-Strata` (28.1 GB, 97.6 % top-1
  agreement with the original according to its model card), Strata 0.2.28, engine
  `strata-q4-lite` 0.1.75.1, 32K context. Needs `STRATA_Q4_NO_CHUNK=1`, otherwise
  it crashes on Turing with `gdn_chunk kkt: invalid argument` as soon as a prompt
  exceeds a few hundred tokens. This engine uses **one card only**, even with two
  configured: 44 % of the experts on the card, the rest plus a 20.3 GB PLE table
  in system RAM.

## Speed (tok/s)

Server measurements through the OpenAI API with streaming, 400-token answers.
"Cold prefill" uses a unique prompt start on each run, so the prompt cache cannot
help.

| | Strata Ultra (1 card) | llama-server Q6, layer | llama-server Q6, **tensor** |
|---|---:|---:|---:|
| Generation short / 3K prompt | 20.8 / 19.9 | 46.1 / 45.6 | **52.5 / 51.1** |
| Cold prefill ~4.8K tokens | 181–200 (24–27 s) | 865–1,124 (4–6 s) | 1,031–1,041 (4.6–4.7 s) |
| Cold prefill ~19.5K tokens | 208–209 (93–94 s) | 1,144–1,217 (16–17 s) | 1,127–1,142 (17 s) |

`llama-bench` (pp2048 / tg128):

| | pp2048 | tg128 |
|---|---:|---:|
| 1 card, `-ncmoe 24` (experts of 24 layers in RAM) | 223 | 26.7 |
| 2 cards, layer split | 466 | 43.8 |
| 2 cards, **tensor split** | **1,305** | **58.3** |

In the server, tensor split adds 12–14 % at generation and nothing at prefill.
`llama-bench` shows a bigger gain because it uses a fixed prompt without chat
template.

## Quality, coding, agent

Same test sets as for the Strata models in [strata-on-t4.md](strata-on-t4.md),
all scored automatically:

* **Quality (34 tasks, temperature 0):** arithmetic, logic, knowledge, 8 Python
  functions run against our own tests, 4 questions about a 12K-token server
  inventory, 2 format tasks.
* **Coding (12 tasks × 4 runs)** and **agent (8 tool-calling tasks × 4 runs)**
  with the sampling from the model card (temperature 1.0, top_p 0.95, top_k 20,
  min_p 0). Agent tasks are scored by the final state of the environment, not by
  the text.

Model-generated code ran only inside a container without network.

| | Strata Ultra | llama Q6 layer | llama Q6 tensor | Orca IQ3_XXS¹ | Flash-Next Q2_0¹ |
|---|---:|---:|---:|---:|---:|
| Quality (of 34) | 32 | **33** | 32 | 33 | 30 |
| Coding (of 48) | 42 | 43 | 40 | 39 | **45** |
| Agent (of 32) | 28 | 28 | 28 | 31 | **32** |
| Time per run, coding / agent | 700 s / 288 s | 236 s / 86 s | **213 s / 77 s** | 903 s / 187 s | 436 s / 102 s |

¹ Qwen3.8-Flash-Next 80B (MoE) through Strata on two cards, see
[strata-on-t4.md](strata-on-t4.md).

Layer and tensor split compute with the same file. Their differences (33 vs 32,
43 vs 40) are within the spread caused by temperature 1.0; single coding runs
ranged from 9 to 12 of 12.

One agent task fails in all eight runs on both paths: "change the port in one of
several YAML files and nothing else". The final answer always names the right
file, but the check requires all other files unchanged. We did not log the tool
arguments, so we cannot say what Qwen4 changed.

## A long agent task

We gave models a half-finished web app (Node.js, SQLite, appointment booking)
and asked them to finish it and test it themselves, inside a sandbox without
network, with up to several hundred tool-calling rounds and a six-hour limit.
An independent script checked the result afterwards.

* **Qwen4-35B-A3B Q6** (llama.cpp, tensor split, 96K context): declared itself
  done after 130 rounds in 25 minutes. The app worked, its own 25 tests (API,
  mail, headless Chromium) were green. The independent check found a layout bug
  in the week view. After one round of feedback it needed 67 more rounds and 12
  minutes, fixed the bug with a test, and the re-check was fully green.
* **Orca IQ3_XXS** (Strata, two cards), same task and limits: not finished after
  291 rounds when the six-hour limit hit. Tool calls stayed clean, but each round
  took 1–2 minutes and for over three hours it only read code. It left 1,344 lines,
  a server that starts, and a test file with a syntax error.

Two earlier Orca runs failed for a reason that was ours: the sandbox had Node 20,
the app's SQLite binding needs Node 22, so every database access crashed. Only
the runs above used the repaired sandbox.

## Verdict

For a box with two T4, **Qwen4-35B-A3B Q6 on llama.cpp with `-sm tensor`** is the
pick: 51–52 tok/s, prefill above 1,000 tok/s, quality on par with the larger
Flash-Next models, and it gets agent work done. Strata does not help this
model on Turing.

Raw data and scripts: [data/dual-t4/qwen4-35b/](../data/dual-t4/qwen4-35b/)
(German file names, see [data/dual-t4/README.md](../data/dual-t4/README.md)).
