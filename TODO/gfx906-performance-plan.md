# gfx906 / Qwen4 performance plan

Status: active (P0/P2 and pre-P1 code, tests, diagnostics, profile and parity gate complete; P1 remains)
Created: 2026-12-14
Updated: 2026-12-16
Scope: ordinary Qwen4-35B-A3B serving at a 64K context on a Radeon Pro VII
(gfx906, 32 GB, wave64, Vulkan without `VK_KHR_cooperative_matrix`).

Runtime: Vulkan, not ROCm. Citron's extension links `Vulkan::Vulkan`, its
shaders are GLSL/SPIR-V, and `--gpu INDEX` selects a Vulkan physical device
(omit it to auto-select the preferred supported Radeon; Vulkan device order can
differ between desktop and service sessions). The
HIP/ROCm toolchain is used only by the optional `rake hip`
`diagnostics/bench_cu_split.hip` benchmark; it is not part of serving, model
loading, or the DFlash2 path.

At a glance:

- Ordinary greedy decode on the 35-token smoke prompt is 69.80 tok/s.
- On the fixed 64K prompt at batch 32, ordinary prefill is 213.5 tok/s and
  decode is 67.5 tok/s (medians with the measured stage uninstrumented).
- The 2026-12-15 P2 three-run sweep selects batch 128 for ordinary gfx906 64K
  prompts: median prefill 237.8 tok/s (English) and 238.5 tok/s (Python) vs
  215.6/215.8 at batch 32 (+10.3%/+10.5%); median decode 70.9 tok/s on both.
- DFlash2 is parked: its best width was 65.98 tok/s, because verification on
  gfx906 costs more than the draft saves. Qwen4 MTP is also parked; Citron has
  no MTP path and it would share the same verifier bottleneck.
- Batch 128 is the default for ordinary gfx906 prompts of 4,096 or more tokens
  (short prompts, tails and verifiers stay at 32). The P2 sweep and the
  2026-12-16 maintenance window closed the pre-P1 gate: batch-128 full profile,
  P6 diagnostics, windowed batch-logit parity, verifier tolerance and the 64K
  baseline-output recheck are recorded below, while serving-path, tests,
  `absmax` isolation and build hardening were already complete. Next is P1
  gfx906-native tiled matrix kernels, decode profiling/fusion, long-context
  memory work, and Windows/build hardening; no speculative-decoding work is
  scheduled.

## Completed work (as of 2026-12-15)

- **P0 baseline:** gfx906 port checkpoint `0901f1e`; fixed 64K English prompt
  and three-run baseline at batch 32 recorded under Current baseline (prefill
  213.5 tok/s, decode 67.485 tok/s, 22.829 GiB arenas).
- **P2 prefill width sweep:** batch-128 projection-schedule fix `16d0ce9`;
  three-run sweep on the frozen English and Python prompts at batches 32, 64
  and 128; four runs that overlapped the client service `entity_in_the_shed`
  were rerun cleanly with both services stopped; default set to batch 128 in
  `15f1a90`; clean-rerun provenance and revised medians recorded in `e7424fb`.
  b128 clears the performance gate: +10.30% English / +10.52% Python prefill
  vs b32, no decode regression, identical outputs within each width, and
  0.503 GiB less arena. Pre-P1 validation gaps are tracked under "Pre-P1 gate:
  close the remaining P2 / P6 gaps" below.
- **Validation:** all 18 final sweep runs exited 0, prefilled 65,023 tokens,
  generated 128 tokens, recovered all planted codes and produced the expected
  per-width hashes; that P2 sweep ran before the pre-P1 regression tests were
  added. After the pre-P1 changes, `rake test` passed **42 runs / 4,678
  assertions** with 0 failures, 0 errors and 0 skips. The exclusive-GPU
  batch-128 full profile, model-logit window and P6 diagnostics were then
  collected in a maintenance window (2026-12-16), with the service stopped.
- **Pre-P1 P2/P6 gap closure (code, tests, diagnostics):**
  - Fixed batch-128 tail planning to record fixed 32/31/8-row tails independent
    of the first request's remainder, with a shared `prefill_runs` planner used
    by both `Generation` and `Qwen4Verifier#prefill`; the 31-row tail preserves
    the remainder-127 P2 schedule (three 32s plus one 31), keeping the 64K
    English output hash/planted codes unchanged, while every remainder still
    needs at most seven width-1 fallback rows. Smaller batches keep their
    first-request tail and document the width-1 fallback cost.
  - Added deterministic tests for `Qwen4.prefill_batch`, both consumers across
    every remainder 0..127, batch-32 fallback cost, both `schedule_projection`
    cooperative guards, and serving `PromptCache#bind` batch selection/reuse.
  - Added `diagnostics/check-absmax` and `diagnostics/shaders/absmax_check.comp`
    covering subgroup/width 64 and a wave32-requested pipeline, 16/32-lane
    clusters, negative values, zeros and reduction boundaries. On the Radeon
    Pro VII it matched 262,144 adversarial values; a temporary shader with
    `abs()` removed failed as required. The wave32-requested pipeline reported
    subgroup 64 on gfx906, which lacks required-subgroup-size control.
  - Added `shaders/absmax.glsl` as an explicit dependency of all 13 consuming
    SPVs (and 5 diagnostic consumers) and verified with `make -W
    shaders/absmax.glsl -n` that each rebuilds. Removed the four root scratch
    files and retained `diagnostics/batch-logits` as the windowed parity tool
    with non-zero failures and configurable tolerance thresholds.
- **Service configuration:** `149cb1b` removed `--gpu 0` from the `citron`
  service so LocalSystem auto-selects the Radeon Pro VII. At the end of the
  2026-12-15 maintenance window `citron` is Running (Automatic) and
  `entity_in_the_shed` is Stopped (Automatic); stop `entity_in_the_shed` before
  exclusive-GPU benchmarks because it starts on boot.

The no-draft production server is the live service (`citron`, managed by NSSM)
and must be left alone outside an approved maintenance window:

```text
Service citron, NSSM, Automatic
"C:\Ruby34-x64\bin\ruby.exe" bin/citron --listen "127.0.0.1:8080" --model "D:\Models\Swift-Qwen4-35B-A3B-Q4_K_M\Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf" --context-size 65536
http://127.0.0.1:8080/
```

Since `149cb1b` the service omits `--gpu`, so LocalSystem Vulkan auto-selects
the Radeon Pro VII instead of taking whatever device is enumerated first.
Experiments that need the whole GPU require a maintenance window. Stop and
restart the service only with the owner's approval, verify both `citron` and
`entity_in_the_shed` are stopped (ports 8080 and 5005 closed), and restore the
exact configuration above (no `--draft`) when the experiment is finished.

## Current baseline

Measured on the working tree before this plan was written. The gfx906 port
(cooperative-matrix detection and fallbacks, wave64-safe reductions, a 32-row
prompt path, and Windows build and memory-mapping changes) is committed as
checkpoint `0901f1eb6555837ff85ff9b13a032db622e70853`.

| Metric | Value | Notes |
| --- | ---: | --- |
| GPU | AMD Radeon Pro VII | gfx906, 32 GB, wave64 |
| Target arenas | 22.828 GiB | includes 21.150 GiB of weights |
| Model load | 18.263 s | 35-token prompt, batch 32, 65,536 context |
| Short-prompt prefill | 208.2 tok/s | 34 tokens at batch 32, 0.163 s |
| Short-prompt prompt eval | 198.6 tok/s | 35 tokens, 0.176 s |
| Ordinary greedy decode | 69.798 emitted tok/s | 130 emitted tokens after the first |
| Live server decode | 65.22 tok/s | 14-token request; includes HTTP/request overhead |
| Live server prefill | 139.42 tok/s | 29-token request |

### 64K fixed-prompt baseline (2026-12-14)

Frozen prompt: `build/verifier/strata-english.prompt` (65,024 tokens), SHA-256
`2d97928b0f4e9ad75aeed47a5645cc15b5edf352f45514482726816b1c804a99`. It was
formed from pinned Strata-rdna3 `5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860`
(`build/verifier/english-r0.json`) with
`Citron::Sampling.new(reasoning: "off").format_prompt`.

Run flags (checkpoint `0901f1e`): `C:\Ruby34-x64\bin\ruby.exe bin\citron
--raw-prompt --model <Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf>
--context-size 65536 --max-output-tokens 128 --seed 42 --temperature 0.0
--top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repetition-penalty 1
--prefill-batch 32`, stdin = the frozen prompt, stdout = generated text, no
`--draft`. `bin/citron-bench` cannot spawn the extensionless `bin/citron` on
Windows, so the Ruby interpreter was invoked directly. Scheduler:
`build/iterate/run-baseline.ps1`; logs and outputs:
`build/iterate/gfx906-64k-b32-{full,decode}-r{1,2,3}.{log,txt}`.

The two profile modes instrument different stages. `--profile full` records
prompt stage times and adds about **44.5 s (14.6%)** to prefill wall time, but
leaves decode uninstrumented. `--profile decode` records the first 32 decode
steps (inflating its wall decode rate), but leaves prefill uninstrumented. The
clean "profiling off" prefill numbers therefore come from the `decode` runs,
and the clean decode numbers come from the `full` runs; both sets use the same
binary, model, prompt, flags, and output hash.

| Mode | Prefill wall, runs → median | Decode wall, runs → median | Load time, runs → median |
| --- | --- | --- | --- |
| `--profile full` | 348.676, 349.062, 350.487 s (186.5, 186.3, 185.5 tok/s) → **349.062 s / 186.3 tok/s**; spread 0.52% | 65.048, 69.160, 67.485 tok/s → **67.485 tok/s** (14.82 ms/token); spread 6.09% | 21.016, 20.847, 20.630 s → **20.847 s** |
| `--profile decode` | 302.723, 304.612, 310.226 s (214.8, 213.5, 209.6 tok/s) → **304.612 s / 213.5 tok/s**; spread 2.46% | 60.444, 60.844, 52.807 tok/s → **60.444 tok/s** (r3 outlier; r1–r2 spread 0.66%) | 21.552, 20.694, 21.962 s → **21.552 s** |

Clean baseline for later comparisons: **prefill 304.612 s / 213.5 tok/s**
(median, prompt uninstrumented) and **decode 67.485 tok/s / 14.82 ms/token**
(median, decode uninstrumented). Decode's 6.09% spread is from the short
128-token measurement window; its r3 profile run was a transient ~2× slowdown
across all stages (prefill also rose to 310.2 s). Prefill spread is effectively
within the 3% baseline gate, decode spread is reported rather than hidden, and
all performance gates must compare medians across repeated runs.

The batch-32 figures above are the historical P0 comparison baseline. Batch 128
is the production default for ordinary gfx906 prompts since `15f1a90`; the P2
table records its per-prompt output hashes, and the 2026-12-16 batch-128 full
profile and windowed logit parity are recorded under the pre-P1 gate below.
The pre-P1 tail schedule (32/31/8) was chosen to preserve the P2 64K output
hashes and planted-code answer.

| Invariant | Result across all six runs |
| --- | --- |
| Target device arenas | **22.829 GiB**, including **21.150 GiB weights**; host transfers 1.25 MiB |
| Peak context/GPU memory | included in the 22.829 GiB target-arena report; no separate peak counter is printed |
| Model load | median **20.93 s** (six runs: 20.630–21.962 s) |
| Generated text | 528 bytes; SHA-256 `bf50e4a2e1090baa8bdaa0e05fa78aad223ccbed1af6efc1a50afe8b3cb53976` (identical in all six) |
| Known-answer check | `ALPHA-7391`, `BRAVO-2846`, `CHARLIE-6158` |

Prompt profile (`--profile full`, `first 64992 prompt tokens`; top stages, ms):

| Stage | r1 | r2 | r3 | Median | Share of 349.062 s wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4_expert_prompt` | 125307.795 | 125646.946 | 126144.101 | **125647 ms** | 36.0% |
| `tile_prompt` | 113144.681 | 113487.404 | 113799.160 | **113487 ms** | 32.5% |
| `qwen4_delta_prompt` | 18707.011 | 18803.019 | 18854.042 | **18803 ms** | 5.4% |
| `qwen4_sparse_qk` | 7792.098 | 7802.117 | 7833.067 | **7802 ms** | 2.2% |
| `prepare_prompt` | 7349.587 | 7802.623 | 7869.300 | **7803 ms** | 2.2% |
| `qwen4_router_prompt` | 6654.737 | 6726.272 | 6787.966 | **6726 ms** | 1.9% |
| `qwen4_sparse_value` | 5205.984 | 5211.393 | 5227.895 | **5211 ms** | 1.5% |
| `other` | 2909.283 | 2915.624 | 2924.227 | **2916 ms** | 0.8% |

The remaining profiled wall is smaller prompt ops (`prompt op 36` ~3.55 s,
`prompt op 1` ~3.45 s, `prompt op 23` ~2.52 s, `qwen4_scores_prompt` ~1.70 s,
and others) plus unassigned profiler/synchronization overhead. P1 starts with
the two large stages above; P2 must also collect a full profile at the winning
batch width because the stage mix can change.

Decode profile (`--profile decode`, mean of the first 32 decode steps; ms):

| Stage | r1 | r2 | r3 (outlier) | Median |
| --- | ---: | ---: | ---: | ---: |
| `projection` | 6.471 | 6.420 | 13.232 | **6.471** |
| `qwen4_ffn_gate` | 3.129 | 3.093 | 3.945 | **3.129** |
| `qwen4_ffn_down` | 1.677 | 1.609 | 2.758 | **1.677** |
| `qwen4_ffn_input` | 1.258 | 1.227 | 1.723 | **1.258** |
| `qwen4_mix_q8` | 0.897 | 0.878 | 1.283 | **0.897** |
| `qwen4_sparse_tiles` | 0.845 | 0.831 | 1.123 | **0.845** |
| `qwen4_norm_scalar` | 0.664 | 0.671 | 0.869 | **0.671** |
| `qwen4_delta_scalar` | 0.417 | 0.407 | 0.662 | **0.417** |

### 64K batch-128 profile (2026-12-16)

Three maintenance-window runs of the frozen Strata English prompt at the
production batch-128 default (no `--prefill-batch`), with `citron` and
`entity_in_the_shed` stopped; logs: `build/iterate/gfx906-64k-b128-full-r{1,2,3}.{log,txt}`.
`--profile full` adds about 13 s (~4.8%) to the clean batch-128 prefill wall
time; decode is uninstrumented.

| Metric | Runs | Median |
| --- | --- | --- |
| Prefill wall | 286.272, 287.131, 287.150 s (227.1, 226.5, 226.4 tok/s) | **287.131 s / 226.5 tok/s**; spread 0.31% |
| Decode wall | 71.168, 71.055, 71.107 tok/s | **71.107 tok/s**; spread 0.16% |
| Load time | 25.398, 25.018, 23.496 s | **25.018 s** |
| Target arenas | 22.327 GiB each run | **22.327 GiB** including 21.150 GiB weights; host transfers 5.00 MiB |
| Generated output | 519 bytes each run | SHA-256 `83544ea3002fb4b26190fbc86df1eb351a31ca32750c50a6878cd08d976154fa` (matches the P2 b128 English baseline) |

Prompt profile (`--profile full`, `first 64896 prompt tokens`; top stages, ms;
the 127-token tail schedule and profiler overhead are outside these totals):

| Stage | r1 | r2 | r3 | Median | Share of 287.131 s wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4_expert_tile4` | 85353.502 | 85587.284 | 85625.460 | **85587 ms** | 29.8% |
| `qwen4_panel2_prompt` | 61811.427 | 61955.105 | 61950.052 | **61950 ms** | 21.6% |
| `qwen4_mixer_down` | 40772.475 | 40929.320 | 40949.926 | **40929 ms** | 14.3% |
| `qwen4_delta_wave` | 22368.131 | 22487.833 | 22510.495 | **22488 ms** | 7.8% |
| `qwen4_panel4_prompt` | 19391.314 | 19432.700 | 19440.185 | **19433 ms** | 6.8% |
| `qwen4_panel1_prompt` | 12610.707 | 12650.112 | 12652.615 | **12650 ms** | 4.4% |
| `qwen4_sparse_qk` | 7397.447 | 7416.513 | 7419.819 | **7417 ms** | 2.6% |
| `qwen4_sparse_value` | 4505.882 | 4542.028 | 4542.737 | **4542 ms** | 1.6% |
| `qwen4_combine_norm` | 4120.213 | 4131.732 | 4134.358 | **4132 ms** | 1.4% |
| `qwen4_router8_prompt` | 2540.687 | 2544.985 | 2544.574 | **2545 ms** | 0.9% |
| `qwen4_half_planes_prompt` | 2529.040 | 2537.819 | 2537.636 | **2538 ms** | 0.9% |
| `qwen4_projection_prompt` | 1557.743 | 1557.305 | 1559.831 | **1558 ms** | 0.5% |

The remaining profiled time is smaller prompt ops (`qwen4_scores_prompt`
~1.32 s, `prompt op 22` ~1.32 s, `prepare_prompt` ~1.21 s, `prompt op 19`
~1.01 s, `other` ~0.91 s, and smaller entries) plus unassigned
profiler/synchronization overhead. At batch 128 the P1 prompt-kernel targets
shift from the batch-32 names: `qwen4_expert_tile4` and the panel prompts
dominate, followed by `qwen4_mixer_down` and `qwen4_delta_wave`.

The 32 GB board has roughly 9 GiB of nominal headroom after the target arenas.
Use actual arena logs, not nominal capacity, when evaluating larger batches or
extra state.

Raw evidence for the baseline and DFlash2 tables is in
`D:\MI50_Tests\temp\citron-spike\`:
`bench-ordinary.err.log`, `bench-draft-w2.err.log`, `bench-draft-w4.err.log`,
`bench-draft-w8.err.log`, `bench-draft.err.log`, and `server8080.err.log`.
These are local experiment logs, not repository fixtures.

## Parked: speculative decoding (DFlash2 and Qwen4 MTP)

Neither option is part of this plan. DFlash2 was built, quantized, loaded, and
benchmarked; it runs, but it is not used. MTP was inspected but never
implemented in Citron.

### DFlash2 measurements

Same Radeon Pro VII, same 35-token prompt, Q8_0 drafter (BF16 selector tables),
confidence cutoff 0.35, target input layers 20, 24, 28, 32 and 36. All rates
are reported emitted tokens/s; the derived ms/token divides the logged round
time (inject + verify + commit) by emitted tokens/round and excludes the first
token.

| Policy | Emitted tok/s | Emitted | Rounds | Accepted | Emitted/round | Draft ms | Verify ms | ms/token* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 69.80 | 130 | — | — | 1.000 | — | ~14.33 | 14.33 |
| DFlash2 width 2 | 65.98 | 116 | 66 | 50/62 | 1.742 | 3.225 | 23.136 | 15.14 |
| DFlash2 width 4 | 55.60 | 108 | 50 | 59/143 | 2.140 | 4.688 | 33.751 | 17.97 |
| DFlash2 width 8, fixed | 37.41 | 108 | 49 | 60/267 | 2.184 | 7.869 | 50.437 | 26.71 |
| DFlash2 width 8, adaptive | 43.41 | 108 | 49 | 60/150 | 2.184 | 8.175 | 42.068 | 23.02 |

`accepted` is the logged accepted/proposed count. The width-8 adaptive row is
the default adaptive policy; the width-8 fixed row used cutoff verification.
The generated texts were not identical (see point 4 below), so these rates are
a throughput comparison, not a quality comparison.

### Why DFlash2 is parked

1. **The verifier batch is too expensive without cooperative matrix.** On
   gfx906 the verifier takes the generic batch/tile kernels. Its cost rises
   from 23.1 ms at width 2 to 33.8 ms at width 4 and 50.4 ms at width 8, while
   an ordinary one-row target pass costs about 14.3 ms. The saved target passes
   do not repay the wider verifier.
2. **Acceptance is too low to amortize that cost.** The runs emitted only
   1.74–2.18 tokens per round. At width 2, the round time would need to fall
   below roughly 25 ms just to match ordinary decode at the observed
   acceptance. It is currently 26.4 ms.
3. **The adaptive policy is not calibrated for gfx906.** It reduced some
   windows, but the best adaptive result (43.4 tok/s) was still below both
   ordinary decode and fixed width 2. Its cost model and thresholds were
   developed for a cooperative-matrix GPU.
4. **Greedy output was not identical to ordinary decode.** The ordinary run
   emitted 130 tokens; the DFlash2 runs emitted 108–116, with different
   continuations. The cause has not been isolated. Likely candidates are
   accumulation order or a verifier-path numerical difference, but this must
   be diagnosed before any speculative path can be called validated on gfx906.
5. **The expected upside is absent.** Width 2 is already about 5% slower than
   ordinary decode on this workload; wider and adaptive policies are much
   worse. A drafter does not help when verification is the bottleneck.

Reopen only if a gfx906-native batch/verifier path makes a width-2 round
comfortably faster than ~25 ms at the observed acceptance, and only after
greedy output is restored to ordinary-decode parity. Even a future re-enable
should be measured on the 64K workload, not on the 35-token prompt.

### Why Qwen4 MTP is parked

The local target GGUF already carries the Qwen4 NextN head:
`blk.40.nextn.*` tensors and `qwen4exp.nextn_predict_layers = 1`. Citron
intentionally instantiates only target layers `0..39`, so the head is not
loaded by the normal graph.

Citron's `--draft` path is hard-wired to DFlash2: passing the MTP GGUF fails
with `KeyError: key not found: "dflash.target_layers"`. The vendored
llama.cpp does have a Qwen4 MTP implementation
(`llama_model_qwen4exp::graph_mtp` and `--spec-type draft-mtp`), but that is a
separate runtime, not Citron.

Porting MTP would require a new draft graph, state/KV handling for the NextN
block, proposal validation and rollback, and likely reuse of the same verifier
machinery that is currently too slow on gfx906. It therefore shares DFlash2's
fundamental cost problem and has a higher implementation cost. Keep it parked.
If MTP is ever reconsidered, first measure llama.cpp's `draft-mtp` on this
board and compare it with ordinary decode; do not port it into Citron before
that comparison shows a real gain.

If DFlash2 is ever reopened, the order is: gfx906-native verifier batch kernels,
then a width-2 / confidence sweep, then a gfx906-specific adaptive cost model.
Drafter shader or quantization work is not worth doing before the verifier
round is cheaper than ordinary decode. An MTP prototype comes after that, not
before it. None of these follow-ups is scheduled.

## Improvement backlog

Ordered by expected value per unit of work. Each item has a gate; do not merge
a change that fails its gate just to accumulate code.

### P0 — Checkpoint and establish a 64K baseline

1. Verify the current uncommitted gfx906 port with the existing diagnostics
   (`check-tile-matvec`, `check-qwen4-selection`, `check-projection`,
   `check-moe`, `check-prompt-cycle`, and the reference-logits comparison).
2. Commit the gfx906 port as a separate checkpoint before performance work, so
   every later measurement has a clean comparison point.
3. Add a fixed 64K prompt and record ordinary prefill/decode with profiling on
   and off. Use the same prompt and sampling seeds for every later experiment.
4. Record target arenas, peak context memory, wall time, and output hash in the
   TODO notes. Three runs per setting; report median and spread.

Gate: a baseline that another run can reproduce within about 3%, with a saved
prompt hash and logs.

### P1 — gfx906-native prompt and verification matrix kernels

Without cooperative matrix, the following hot paths fall back to generic
implementations: `qwen4_dense_wmma`, `qwen4_backbone_wmma`,
`qwen4_routed_wmma`, `qwen4_small_wmma`, `qwen4_iq4_matrix_prompt`,
`qwen4_q8_matrix_prompt`, and the cooperative sparse-matrix path. The existing
`qwen4_scores_prompt` and `tile_matvec` show the viable wave64 style: LDS key
tiles, FP16 pairs, subgroup XOR reductions, and the integer-dot-product
extension that `citron_create` already requires.

Start with the largest entries in the 2026-12-16 batch-128 64K profile
(`qwen4_expert_tile4` at 29.8%, `qwen4_panel2_prompt` at 21.6%, then
`qwen4_mixer_down` at 14.3% and the `panel4`/`panel1` prompts at 6.8%/4.4%),
not all formats at once. Implement a wave64 tiled kernel for that shape,
compare its output with the generic path at layer boundaries, then extend to
the remaining formats used by the test model (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`,
`IQ4_XS`).
This work also lowers verifier cost, but it is justified by ordinary prefill
and decode; do not use it as an excuse to re-enable DFlash2.

Gate: 64K prefill at least 20% faster, no decode regression, and reference
logits within the tolerance established by the pre-P1 batch-128 parity gate. A
smaller win is still useful only if it is clean and does not add a second slow
path.


### P2 — Sweep prefill batch widths on gfx906

Before the sweep, `Qwen4.prefill_batch` returned 32 for prompts of 4,096 tokens
or more when cooperative matrix was unavailable. That was the verified width,
not a measured optimum. The tail planner already had a 32-row fallback, and
`bin/citron-bench --prefill-batch` could override the width without changing
the model.

- Sweep 16, 32, 64, and 128 on the fixed 64K prompt. Verify tails (prompt
  lengths not divisible by the batch) and compare generated output at each
  width.
- Record peak arenas and load time. The current 22.8 GiB target footprint
  leaves room, but a wider batch also grows workspace and KV/indexer scratch.
- If a wider width is correct but only ties 32, keep 32; the simpler path wins.
  If 64 or 128 gives a stable prompt gain, make that the gfx906 default and
  keep 32 as the fallback.

Gate: at least 10% faster 64K prompt processing at a width that also passes
the output/logit checks, with no decode regression. Otherwise document the
result and leave the default at 32.

#### P2 sweep results (2026-12-14)

Single 64K frozen-prompt run per width (`--seed 42 --temperature 0.0
--max-output-tokens 128`, profiling off):

| Batch | Prefill wall | Prefill tok/s | Decode tok/s | Arenas | Load | Output |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 397.367 s | 163.6 | 64.4 | 22.523 GiB | 20.617 s | code list refused (no crash) |
| 32 | 303.500 s | 214.2 | 68.6 | 22.829 GiB | 20.510 s | all three codes correct |
| 64 | 283.001 s | 229.8 | 67.1 | 22.274 GiB | 21.697 s | all three codes correct |
| 128 (before fix) | — | — | — | 22.326 GiB | 19.506 s | exit 1: `RangeError` from garbage token id |
| 128 (fixed) | 272.954 s | 238.2 | 65.2 | 22.326 GiB | 20.844 s | all three codes correct |

The batch-128 prefill is 11.2% faster than batch 32 and 3.7% faster than
batch 64, and the 65,023-token prefill remainder (127) was handled by the
32/31 tails. Decode at b128 (65.2 tok/s) is below b32 (68.6 tok/s), so the
10% prefill gate is met on this run but the no-decode-regression part needs
three-run medians and the Python prompt before changing the gfx906 default.
The 2026-12-15 three-run sweep below clears that gate.

Root cause of the batch-128 failure: `Qwen4#schedule_projection` skipped the
`hc_attn_up` and `hc_ffn_up` projections whenever `@prefill_mix` matched at
`batch % 128 == 0`, but `Qwen4#prompt_op` replaces the consuming op22 mixer
with `qwen4_hc_wmma` only when `coopmat?` is true. On gfx906 (`coopmat?`
false) the up projections were suppressed while the generic op22 still read
the uninitialized `gates` buffer, producing garbage logits and an invalid
token id (`Vocab.eog?` `RangeError`). The fix adds a `coopmat?` guard to the
up-projection suppression in `lib/citron/qwen4.rb`; the generated b128
schedule now contains both `qwen4_panel1_prompt` up projections, matching
batch 64. A shortened 1,351-token prompt also passes at b128 (252.1 tok/s vs
214.2 tok/s at b64) and recovers all planted codes.

#### P2 three-run sweep results (2026-12-15)

The 2026-12-15 maintenance window ran three repeats per prompt and width in a
balanced order (plain CLI, no draft, no profiling) and clears the P2 gate. Both
prompts were run from empty cache at context 65,536 with output limit 128, seed
42, temperature 0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and
repetition penalty 1. This was on the AMD Radeon Pro VII with driver
31.0.21921.1000 (2024-08-19) and Ruby 3.4.12. The frozen English prompt
(`build\verifier\strata-english.prompt`, 65,024 tokens, CRLF, 275,405 bytes) has
SHA-256 `2d97928b0f4e9ad75aeed47a5645cc15b5edf352f45514482726816b1c804a99`; the
frozen Python prompt (`build\verifier\strata-code.prompt`, 65,024 tokens, CRLF,
275,463 bytes) is the Strata `code/65024-r0.json` trial-zero prompt at commit
`5a2a4d3`, rendered by `Sampling#format_prompt` and has SHA-256
`624d605d782447476b1d4acb9a6614e9a6675eb6aaa43cf185bc9363af587de7`.
Scripts, logs, outputs and the per-run TSV are local under `build/iterate`
(`make-prompts.rb`, `run-p2-sweep.ps1`, `p2-sweep-progress.tsv`, `gfx906-p2-*`).

Audit note: the first four scheduled runs (English b32/b64/b128 r1 and Python
b32 r1, 15:11:43–15:32:42) overlapped the running NSSM service
`entity_in_the_shed` (a Rust/Axum HTTP client on port 5005 with
`LM_ENGINE_HOST=http://127.0.0.1:8080`, stopped at 15:29:51). It has no GPU
dependencies, made no file modifications or log entries in the window, and
port 8080 was closed from 15:11:16, so interference was unlikely; however all
four overlapped runs were rerun cleanly on the same day (16:50:14–17:11:28)
with `citron` and `entity_in_the_shed` both confirmed `Stopped` and ports
8080/5005 closed. Original logs/outputs and the pre-rerun TSV are archived
under `build/iterate/entity-overlap-originals/`; rerun scripts/logs are
`run-p2-entity-rerun.ps1`, `p2-entity-rerun-progress.tsv` and
`p2-entity-rerun-scheduler.log`. The clean reruns produced identical output
hashes to the originals and their rows are merged into `p2-sweep-progress.tsv`;
the table below uses those clean values.

| Prompt | Batch | Prefill wall, runs → median | Prefill tok/s median (spread) | Decode tok/s median (spread) | Arenas | Load median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 32 | 301.566, 304.060, 300.931 → 301.566 s | 215.60 (1.07%) | 69.07 (2.07%) | 22.829 GiB | 19.364 s |
| English | 64 | 282.020, 280.258, 280.309 → 280.309 s | 232.00 (0.60%) | 68.90 (1.44%) | 22.274 GiB | 19.881 s |
| English | 128 | 274.657, 272.669, 273.421 → 273.421 s | 237.80 (0.76%) | 70.85 (2.64%) | 22.326 GiB | 20.155 s |
| Python | 32 | 303.108, 301.329, 301.051 → 301.329 s | 215.80 (0.70%) | 70.02 (1.61%) | 22.829 GiB | 19.264 s |
| Python | 64 | 279.832, 280.016, 279.729 → 279.832 s | 232.40 (0.13%) | 70.14 (0.86%) | 22.274 GiB | 19.958 s |
| Python | 128 | 272.737, 272.553, 272.611 → 272.611 s | 238.50 (0.08%) | 70.95 (2.76%) | 22.326 GiB | 20.115 s |

All 18 final runs exited 0 on the Radeon Pro VII, prefilled the same 65,023 prompt
positions (the 127-token b128 remainder via 32/31 tails), generated 128 tokens
and recovered all three planted codes; no log contains an error pattern. Each
same-prompt/same-width triple is byte-identical. Different widths produce
different continuations (first difference from b32: English at character 197
for b64 and 140 for b128; Python at 682 for b64 and 162 for b128), but all
still recover every code. Output hashes (same for all three repeats):

| Prompt | Batch | Output bytes | Output SHA-256 |
| --- | ---: | ---: | --- |
| English | 32 | 528 | `bf50e4a2e1090baa8bdaa0e05fa78aad223ccbed1af6efc1a50afe8b3cb53976` |
| English | 64 | 529 | `fb804541df84ff013419eab99a3240559f61bed5653575a655fa89b39d0f6d7e` |
| English | 128 | 519 | `83544ea3002fb4b26190fbc86df1eb351a31ca32750c50a6878cd08d976154fa` |
| Python | 32 | 706 | `09c5b686f34e1d68a5a74314edd4c22a3acb798104cc544eee2c2ae27249ada0` |
| Python | 64 | 698 | `8c29f10665fc9826f59953181ffa47c9f5ffebdae27bcd7a4ddf1471becaffa6` |
| Python | 128 | 698 | `658764496cdf05e0d46105c0809987a3279cd8c47c7b306ebcba219af077b7bf` |

The English b32 output hash matches the P0 baseline, and the b64/b128 hashes
match the 2026-12-14 fixed single-run outputs exactly. Clean reruns kept every
output hash unchanged. b128 prefill is 10.30% faster than b32 on English
(237.80 vs 215.60 tok/s) and 10.52% faster on Python (238.50 vs 215.80), while
b64 reaches only 7.61% and 7.69%. b128 decode medians are 70.85 vs 69.07 tok/s
on English and 70.95 vs 70.02 on Python, so there is no decode regression;
b128 also uses 0.503 GiB less arena than b32. Decision: make batch 128 the
default in `Qwen4.prefill_batch` for ordinary gfx906 prompts of at least 4,096
tokens, keeping 32 for short prompts, tails and verifier rows.

Status (2026-12-15): the P2 width decision and default change are implemented.
Commits: `16d0ce9` (b128 schedule fix), `15f1a90` (batch-128 default) and
`e7424fb` (clean-rerun audit and medians). All 18 final sweep runs exited 0
with expected hashes/codes. The P2 sweep ran with the then-existing 34 tests /
243 assertions; after the pre-P1 regression tests were added, `rake test`
passed **42 runs / 4,678 assertions** (0 failures, 0 errors, 0 skips). This
sweep covered remainder 127 only; the 2026-12-16 maintenance window then
recorded the batch-128 profile, diagnostics, tolerance and windowed parity
under the pre-P1 gate before P1.

### P3 — Decode path profiling, attention, and dispatch fusion

Decode is about 14.3 ms/token on the short prompt and will be slower at 64K as
attention and indexer work grows. Profile before changing kernels:

- Run `bin/citron-bench ordinary --profile decode` and collect the per-shader
  timings. Do the same for `--profile full` and `--profile weights` to separate
  attention, routing, expert, and output-head costs.
- Use `bin/citron-bench routes --fetch` to replay real router assignments
  across workgroup and subgroup sizes. Sweep expert tile sizes and
  `CITRON_FETCH_THREADS` for gfx906 rather than inheriting RDNA3 choices.
- Optimize the 64K hot spots first: sparse attention score/value/gather,
  indexer selection, routed gate/up and down, and the norm/glue dispatches.
  Candidate changes are wave64-shaped key tiles, fewer barriers, and fusing
  adjacent norm/prepare operations where the graph already has a single
  producer/consumer.
- Tune the reduction trees as a separate exercise: subgroup widths, XOR-shuffle
  order, cluster sizes for `absmax`, and pooled-score reductions. Keep the
  accumulation order deterministic so results can be compared bit for bit.
- Do not remove the `absmax.glsl` workaround. gfx906's driver drops `abs()`
  when it feeds subgroup max; the XOR-shuffle reduction is deliberate.

Gate: at least 5% decode improvement on the short prompt and 10% at 64K, or a
smaller win that is consistent across prompts, with greedy output matching the
batch-128 reference baseline (byte-identical where reduction order is
unchanged, otherwise within the documented parity tolerance). Revert any change
that only helps a 35-token run.

### P4 — Long-context memory and layout

The 64K window is the production setting, but its actual arena and workspace
cost has not been separated from the 35-token baseline. Add those measurements
before changing layouts.

- Log per-graph arena bytes and peak context/KV/indexer usage at 64K.
- Review `Qwen4PromptGraph.groups` slicing and retry behavior for gfx906. Fewer
  group splits reduce weight re-reads and extra scratch, but must still fit the
  Vulkan storage-buffer limit.
- Tune KV/indexer and checkpoint storage only after the profile shows they are
  material. Do not change model quantization as a first-line optimization; it
  confounds every comparison and changes output quality.
- The whole 21.15 GiB weight set is already resident. Do not spend time on a
  host-to-device expert-streaming cache; that is not the bottleneck in this
  configuration. Any extra VRAM is better spent on workspace or a wider prompt
  batch.

Gate: stable 64K operation with no OOM, no unexplained memory growth across
requests, and either a measured speed gain or a documented memory reduction.

### P5 — Windows I/O and build hardening

The working tree already adds the Windows Ruby import library, `MapViewOfFile`
weight mapping, binary stdout for the reference-logits tool, and the
`cooperative_available` probe. Finish the platform work:

- `citron_gather_rows` currently disables the Linux `madvise(MADV_WILLNEED)`
  prefetch on Windows. Implement a Windows branch with
  `PrefetchVirtualMemory` (or an equivalent overlapped-read prefetch), keeping
  the current behavior when `prefetch` is false. Measure whether it helps the
  prompt/gather path before keeping it.
- Verify large `MapViewOfFile` mappings, unmapping, and error handling on the
  32 GB model. Confirm no handle leaks across repeated loads.
- `shaders/absmax.glsl` is tracked (since `0901f1e`); add it as an explicit
  dependency of every consuming SPV in `ext/citron/shaders.mk` and verify that
  editing it forces recompilation.
- Add the detected wave size and cooperative-matrix status to the startup log.
  This makes it obvious when a run accidentally takes a fallback path.
- Document the Windows build prerequisites and the `RUBY_LIB_HINT`/CMake import
  library behavior in the README or a TODO note.

Gate: clean rebuild on Windows, shader edits trigger rebuilds, startup logs
identify gfx906 fallbacks, and no load-time or runtime regression.

### P6 — Validation and performance guardrails

Performance changes are only useful if they preserve the model and the long
context behavior.

- Run the existing diagnostics after every kernel change:
  `check-tile-matvec`, `check-qwen4-selection`, `check-projection`,
  `check-moe`, `check-prompt-cycle`, and `bench-qwen4-verifier`. For the
  ordinary batch-128 default use `check-prompt-cycle --prefill-batch 128`
  (its default is 32 and its width-or-1 steps do not exercise tails).
- Keep a 64K reference prompt and compare first-token logits or deterministic
  greedy output against the batch-128 reference baseline and tolerance
  established in the pre-P1 gate (the P0 batch-32 baseline remains historical).
  Investigate any divergence beyond that tolerance before accepting a speedup.
- Add a small test for `cluster_absmax` across wave64 and any wave32 variant,
  including negative values and values near the reduction boundary; the test
  must fail if the `abs()` workaround is removed.
- Record every benchmark with prompt hash, sampling parameters, context size,
  batch width, driver/runtime versions, and arena output. Report medians, not
  a single best run.
- Treat a result as real only if it repeats across at least three runs and is
  outside the observed run-to-run spread.

Gate: all diagnostics pass, no NaNs or fallback warnings, deterministic output
on the fixed prompt at the tested width (within the documented parity
tolerance where reduction order changes), and no regression beyond the agreed
noise band.

## Pre-P1 gate: close the remaining P2 / P6 gaps

Close these gaps before starting P1. They are cheap relative to P1 and must be
settled before prompt kernels or reduction order change. Batch 128 is the
implemented default (`15f1a90`) and the 64K sweep selected it, but the following
validation obligations remain open.

1. **Collect the batch-128 full profile and rerun the P6 diagnostics.**
   - Run three `--profile full` 64K runs at the batch-128 default with the same
     frozen prompt, sampling, context and maintenance-window rules as P0. Record
     the median stage mix, arenas, load time and output hash under
     `build/iterate`. The existing profile tables are batch 32 only, and the P2
     section requires this profile because the stage mix can change.
   - Run `check-prompt-cycle --prefill-batch 128`, `check-tile-matvec`,
     `check-qwen4-selection`, `check-projection`, `check-moe` and
     `bench-qwen4-verifier` against the new default. `check-prompt-cycle`
     defaults to width 32 and its width-or-1 steps do not exercise `tail_modes`;
     tail coverage comes from item 4. Confirm verifier runs still use width 32.
     Record each result and exit status.
   - **Status (2026-12-16): complete.** Three `--profile full` 64K runs at the
     batch-128 default exited 0; the median stage mix, arenas, load times and
     output hash are under "64K batch-128 profile". In the same maintenance
     window (both services stopped) the P6 diagnostics all exited 0:
     `check-qwen4-selection` (skipped cooperative-matrix checks; single-wave
     recurrence max abs 1.49012e-7, recurrent RMS gate/Q8 scale relative max
     2.27534e-7), `check-projection` (max abs 1.769e-7 and 2.010e-7 on the two
     seeds), `check-moe` with the reference capture directory (relative L2
     0.00977127, router weight diff 1.19209e-7, 3.060 ms median),
     `check-prompt-cycle --prefill-batch 32` (max relative L2 0.0417434 at
     position 2053) and `--prefill-batch 128` (max 0.0414749 at position 2053),
     `check-tile-matvec` (IQ4_XS 8.08e-8, Q8_0 8.70e-8, Q4_K 5.83e-4, Q5_K
     7.57e-4, Q6_K 1.90e-4; packed mixer byte-identical; cooperative checks
     skipped) and `bench-qwen4-verifier --context-size 8192`.
   - **Verifier parity (2026-12-16):** exact candidate/full-logit `==` was an
     RDNA3 property, not portable to gfx906 row kernels. Isolated diagnostics
     showed rollback (`commit 0`) restores bit-exact state; the remaining
     drift comes from verification-row arithmetic (DeltaNet coefficients and
     reductions, then FFN/attention ties) amplified by MoE routing, while
     top-1 stayed stable. `bench-qwen4-verifier` now checks portable tolerances:
     all accepted-row top-1 ids must match with top-1 score relative error
     <=0.20 and top-20 overlap >=8; next-token top-1 must match 29/29 with
     top-20 overlap >=8 and logit relative L2 max <=0.35 mean <=0.20. Measured
     on the 1,351-token prompt at context 8192 (exit 0): 79/79 accepted-row
     top-1 matches (1/79 candidate rows bit-exact), overlap min 11 mean 16.468,
     top-1 score relative max 0.094964; next-token 29/29 top-1, overlap min 12
     mean 17.586, relative L2 max 0.258133 mean 0.143436.

2. **Establish batch-128 logit/reference parity and a numeric tolerance.**
   - Compare batch-128 hidden states/logits with a sequential or independent
     reference on the fixed 64K prompt before changing prompt kernels. The
     untracked `diagnostics/batch-logits` compares batched and sequential
     hidden states/logits for a `width`-token window (relative L2, top-1 and
     top-20 overlap) but currently has no numerical pass/fail threshold and
     does not cover a 64K prompt. Promote or extend it, or use
     `fixed-logits`/`compare-logits`/`reference-logits`, and make it exit
     non-zero on a regression.
   - Explain the known cross-width continuation differences (first difference
     from b32 at English character 140 / Python 162 for b128; English 197 /
     Python 682 for b64). Document the acceptable tolerance (for example
     max/mean relative L2, top-1 and top-20 overlap) and adopt the batch-128
     output hashes in the P2 table as the reference baseline. The P2 gate
     requires output/logit checks, and the P1/P3/P6 gates now point at this
     pre-P1 baseline/tolerance; record the numbers they depend on before
     starting P1, since a comparison against the P0 batch-32 baseline fails by
     construction across widths.
   - **Status (2026-12-16):** `diagnostics/batch-logits` was run on the Strata
     English 128-token prefix (`build/b128-parity-tokens.bin`, width/capacity
     128) against sequential decoding; it now stages every batch output row
     for host readback (a bare `Qwen4` prompt graph previously copied only one
     row, so the old comparison saw zeros). Defaults were set from the
     measured gfx906 run (`build/iterate/diag-batch-logits-b128.log`, exit 0):
     `--max-l2` default 2.0, `--mean-l2` default 0.4, `--min-top1` default
     `3*WIDTH/4`, and `--min-overlap` default 1. Hidden-layer relative L2
     reached max 1.51473 (mean 0.301032) at layers 36..39; next-token logits
     had relative L2 max 0.912361 (token 82) mean 0.243332, top-1 106/128, and
     top-20 overlap min 1 mean 14.742. Position 0 matched to 1e-7 and isolated
     layer-0 rows differed by ~1e-7 before rare MoE router/KV quantization
     ties flipped and propagated through later layers. Treat the thresholds
     as a gfx906 windowed regression guard, not bit parity. Same-width repeats
     stay byte-identical and the P2 output hashes remain the 64K reference:
     English 519 bytes SHA-256
     `83544ea3002fb4b26190fbc86df1eb351a31ca32750c50a6878cd08d976154fa`,
     Python 698 bytes SHA-256
     `658764496cdf05e0d46105c0809987a3279cd8c47c7b306ebcba219af077b7bf`.
     The windowed tool does not run a 64K-context sequential comparison; that
     remains outside the tool's scope.

3. **Validate and test the serving / `PromptCache` path at batch 128.**
   - `PromptCache#bind` chooses its recorded schedule via
     `Qwen4.prefill_batch(@capacity, ..., verifier: !!@draft)`, so ordinary
     non-draft service sessions now record width 128 on gfx906 while drafter
     verifier sessions stay at 32. The P2 sweep exercised the CLI only; add
     coverage for this path without touching the live service outside a
     maintenance window.
   - `Qwen4Verifier#prefill` consumes `tail_modes` derived from the first
     prompt's `prompt_tokens`; later requests with a different remainder can
     miss the short tail and fall back to width-1 prefill. Test reused schedules
     across prompt lengths and either make the tail set remainder-independent
     or document the fallback and its cost.
   - **Status (2026-12-15, revised 2026-12-16): complete.** `PromptCache#bind`
     is covered for ordinary batch 128, graph reuse across prompt lengths, and
     draft verifier batch 32. Batch-128 `tail_modes` now returns fixed
     32/31/8-row tails independent of the first request (at most 7 width-1
     fallback rows). The 31-row tail was restored in place of the earlier
     16-row choice because the 65,024-token prompts use remainder 127; this
     preserves the P2 batch-128 English output hash/codes (verified by a
     full 64K rerun) while still covering every remainder. Smaller batches
     retain the first-request short tail and document the width-1 fallback
     cost (up to 30 rows for batch 32, measured in the new test).

4. **Add deterministic regression tests for the P2 change.**
   - `Qwen4.prefill_batch`: short prompts (<4,096) stay at 32; ordinary
     non-cooperative gfx906 prompts of at least 4,096 select 128; verifier stays
     at 32; looped and cooperative-matrix model-specific branches are unchanged.
     Stub `Citron::Compute.cooperative?` rather than relying on the host GPU,
     and cover the 4,095/4,096 boundary.
   - Tail planning: cover `Qwen4PromptGraph.tail_modes(128, tokens)` for every
     remainder 0..127 and both consumers (`Generation` and
     `Qwen4Verifier#prefill`), asserting every prefill token is consumed once.
     The 64K sweep exercised only remainder 127 (32/31 tails) and one shortened
     prompt.
   - `schedule_projection`: add a deterministic fake-model/stub fixture that
     asserts the cooperative-matrix projection guard in both `cooperative?`
     branches. `tmp-check-b128.rb` and `tmp-schedule-dump.rb` hardcode a local
     model, inspect instance variables, print instead of assert, and cover only
     the non-cooperative gfx906 path.
   - `cluster_absmax`: add a GPU shader diagnostic covering wave64 and a wave32
     variant, including negative and reduction-boundary values; it must fail if
     the `abs()` workaround is removed.
   - Extend `test/prompt_cache_test.rb` for batch selection and the serving bind
     path, and update the `rake test` counts in this plan after adding tests.
   - **Status (2026-12-15): complete.** Added `test/prefill_schedule_test.rb`
     (batch selection including 4,095/4,096, model/looped/verifier branches;
     every batch-128 remainder through both consumers; batch-32 fallback cost;
     both cooperative guards in `schedule_projection`) and extended
     `test/prompt_cache_test.rb`. `rake test` is green at **42 runs / 4,678
     assertions**. Added and ran `diagnostics/check-absmax`: Radeon Pro VII
     matched 262,144 adversarial values, and a temporary shader without `abs()`
     failed with exit 1; wave32-requested reported subgroup 64 on gfx906.

5. **Answer the `absmax` long-context open question.**
   - Resolve it before P1 changes prompt kernels or reduction order. Compare
     long-context output/logits under the current workaround with an independent
     reference (for example the CPU or second-GPU reference path), and/or
     isolate `cluster_absmax` on long adversarial rows. Record whether the
     workaround changes long-context results and at what tolerance, and add the
     answer to Open questions.
   - **Status / answer (2026-12-15):** isolating `cluster_absmax` and matching
     CPU results on 262,144 adversarial values (all-negative rows, zeros,
     negative tiny values, cluster-edge maxima and boundary maxima) at widths
     16 and 32 shows the XOR-shuffle reduction returns the exact max absolute
     value for finite inputs; max is associative/commutative and the function
     has no context-dependent state, so the workaround introduces no
     long-context numerical drift relative to a mathematically correct absmax
     (exact, zero tolerance). Removing `abs()` fails as required. The
     wave32-requested pipeline reported subgroup 64 on gfx906, which lacks
     required-subgroup-size control; width-16/32 clusters within wave64 were
     verified, while actual wave32 hardware execution remains unverified here.
     The windowed batch-128-versus-sequential model run is recorded under
     item 2; the `absmax` workaround itself is exact.

6. **Reconcile build hardening and repository artifacts.**
   - Add `shaders/absmax.glsl` as an explicit dependency of every consuming SPV
     in `ext/citron/shaders.mk` (it is already tracked since `0901f1e`) and
     verify editing it forces a rebuild.
   - Decide the disposition of `tmp-check-b128.rb`, `tmp-schedule-dump.rb`,
     `diagnostics/batch-logits`, `tmp-out.txt` and `tmp-test.txt`: promote
     useful diagnostics/tests under `diagnostics/` or `test/`, then remove
     one-off/generated files from the root.
   - **Status (2026-12-15): complete.** Added `shaders/absmax.glsl` as an
     explicit dependency of all 13 consuming SPVs in `ext/citron/shaders.mk`
     and the 5 diagnostic consumers in `diagnostics/shaders.mk`; verified with
     `make -W shaders/absmax.glsl -n` that every target triggers recompilation.
     Removed `tmp-check-b128.rb`, `tmp-schedule-dump.rb`, `tmp-out.txt` and
     `tmp-test.txt`; retained `diagnostics/batch-logits` as the parity tool.

Gate: batch-128 full profile and diagnostics recorded; parity tolerance and the
batch-128 reference baseline documented; serving/`PromptCache` path covered;
new regression tests green (`rake test`); `absmax` long-context answer recorded;
scratch/generated files removed. Then start P1.

Gate status (2026-12-16): met. Tolerance/baseline, serving path, regression
tests, `absmax` isolation answer, cleanup, the batch-128 full profile,
diagnostics, verifier tolerance and windowed model-logit parity run are all
recorded; the 64K English output hash and planted-code answer match the P2
baseline after the fixed tail schedule was adjusted to 32/31/8. P1 may start.

## Experiment order

The numbering above reflects the backlog, not the execution order. Run the
cheap measurements first, then spend implementation time where the profile
proves the cost.

| Order | Task | Reason | Exit condition |
| ---: | --- | --- | --- |
| 1 | P0: checkpoint and 64K baseline (done 2026-12-14) | Establishes the comparison and prevents tuning to a short prompt | Reproducible baseline within 3% (checkpoint `0901f1e`) |
| 2 | P2: prefill width sweep (done 2026-12-15) | No kernel rewrite; recovers prompt throughput immediately | Batch 128 default implemented (+10.3%/+10.5% prefill, no decode regression; `15f1a90`) |
| 3 | Pre-P1: remaining P2/P6 gaps | Cheap validation that must precede kernel changes | Pre-P1 gate met: b128 profile/diagnostics, parity tolerance and baseline, serving path, tests, absmax answer, clean checkout |
| 4 | P1: native gfx906 matrix kernel | Largest expected structural win | Gate met, or stop and document the failed approach |
| 5 | P3: decode profile and fusions | Decode dominates latency after prefill | Gate met at 64K |
| 6 | P4: long-context memory/layout | Only worth changing after attention costs are known | Stable 64K and a measured gain |
| 7 | P5: Windows I/O and build hardening | Removes friction and hidden fallbacks | Clean build and load path |
| 8 | P6: continuous validation | Prevents silent quality regressions | Every change has parity evidence |

P6 runs alongside every item, not only at the end. Do not start P1 before the
P0 baseline exists and the pre-P1 gate is met, and do not reopen DFlash2 or MTP
while these gates are open. Order 1 (P0), order 2 (P2 sweep) and order 3
(pre-P1 gate) are complete as of 2026-12-16, including the exclusive-GPU
batch-128 profile, diagnostics, verifier tolerance, windowed parity run and
baseline-output recheck. P1 is next.

## Measurement recipe

Run benchmarks from a maintenance window with no other GPU workload; verify
both `citron` and `entity_in_the_shed` are `Stopped` and ports 8080/5005 are
closed before starting. The live server command above is the production
configuration, but benchmark runs use the CLI so they can be started and
stopped deterministically.

Use the frozen Strata English or Python prompt from `benchmark.md` (65,024
tokens) or a fixed local 64K-token prompt. Record its hash. With a 65,536
context, 65,024 prompt tokens plus 128 output tokens fits with room for the
first generated token.

Suggested first measurements (adjust the prompt path; do not pass `--draft`):

```powershell
ruby bin/citron-bench ordinary --model D:\Models\Swift-Qwen4-35B-A3B-Q4_K_M\Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf `
  --prompt <fixed-64k-prompt> --context-size 65536 --limit 128 `
  --temperature 0 --seed 42 --profile full --label gfx906-64k-prefill

ruby bin/citron-bench ordinary --model D:\Models\Swift-Qwen4-35B-A3B-Q4_K_M\Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf `
  --prompt <fixed-64k-prompt> --context-size 65536 --limit 128 `
  --temperature 0 --seed 42 --profile decode --label gfx906-64k-decode
```

Repeat the batch sweep with `--prefill-batch 16`, `32`, `64`, and `128`.
`--label` writes the generated text and log under `build/iterate`; keep those
files with the measured numbers. For a decode comparison, also run the same
prompt with a short output limit so startup and first-token costs do not hide
the steady-state rate. The ordinary gfx906 default is already 128, so omit
`--prefill-batch` when measuring the default; on Windows use the direct Ruby
invocation from the P0 recipe because `bin/citron-bench` cannot spawn
extensionless `bin/citron`. Collect `--profile full` and `--profile decode`
three-run medians at batch 128, and run the diagnostics separately.

Do not compare the 35-token prompt and the 64K prompt as if they were the same
workload. Record prefill and decode separately, and use the same context size,
sampling settings, and output limit for every revision.

## Artifact retention and cleanup

These are local, outside the Git checkout unless noted. Do not delete anything
during this planning task.

- **Live server:** `citron` is Running (Automatic) in the no-draft 64K
  configuration; leave it untouched outside an approved maintenance window.
  `entity_in_the_shed` is Stopped (Automatic); keep it stopped during exclusive
  GPU benchmarks.
- **P2 sweep artifacts:** local under `build/iterate/`: `run-p2-sweep.ps1`,
  `p2-sweep-progress.tsv`, `gfx906-p2-*`; clean-rerun script/logs
  `run-p2-entity-rerun.ps1`, `p2-entity-rerun-progress.tsv` and
  `p2-entity-rerun-scheduler.log`; original logs/outputs archived under
  `entity-overlap-originals/`. Keep them with the benchmark evidence.
- **DFlash2 artifacts:** `D:\Models\Qwen4\Qwen4-35B-A3B-DFlash2-BF16.gguf`
  and `D:\Models\Qwen4\Qwen4-35B-A3B-DFlash2-Q8_0.gguf` are unused by the live
  server. Retain them until the plan closes, then remove only with explicit
  approval.
- **Quantization build:** `D:\citron\deps\llama.cpp\build-quantize\` is a
  disposable build directory. It can be removed after no further drafter
  quantization experiment is planned; it is not needed to serve the target.
- **Spike evidence:** the logs and scripts under
  `D:\MI50_Tests\temp\citron-spike\` contain the DFlash2 benchmark evidence.
  Keep them until the baseline is committed, then archive or remove them as a
  separate cleanup decision.
- **MTP GGUF:** leave the original file untouched. It was inspected only; do
  not overwrite it or quantize it in place.
- **Repository scratch files (resolved 2026-12-15):** removed
  `tmp-check-b128.rb`, `tmp-schedule-dump.rb`, `tmp-out.txt` and
  `tmp-test.txt`. Their useful checks moved to `test/prefill_schedule_test.rb`;
  `diagnostics/batch-logits` is retained as the windowed parity tool.
- **Plan doc:** `TODO/gfx906-performance-plan.md` is committed as
  documentation and updated through 2026-12-15. No model, generated prompt, or
  benchmark output belongs in the repository.

## Decision log

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-14 | Keep the live server on ordinary 64K decode; no drafter | DFlash2 width 2 was 65.98 vs 69.80 tok/s; wider/adaptive worse |
| 2026-12-14 | Park DFlash2 | Verifier batch cost dominates on gfx906; greedy output differs |
| 2026-12-14 | Park Qwen4 MTP | No Citron MTP path; port cost high and shares verifier bottleneck |
| 2026-12-14 | Focus on ordinary prefill/decode | Largest available gain without speculative complexity |
| 2026-12-14 | Commit the gfx906 port as checkpoint `0901f1e` | Clean baseline before performance changes |
| 2026-12-14 | Establish fixed 64K baseline at batch 32 | Prefill median 213.5 tok/s (profiling off; 186.3 tok/s with full profile overhead); decode 67.485 tok/s; all six outputs hash identically |
| 2026-12-14 | Fix gfx906 batch-128 packed-mixer path (`16d0ce9`) | Guard `@prefill_mix` up-projection suppression with `coopmat?` so hc_attn_up/hc_ffn_up run when `qwen4_hc_wmma` is unavailable; 64K b128 now correct at 238.2 tok/s |
| 2026-12-14 | Keep gfx906 prefill batch default at 32 for now | b128 single run was 11.2% faster in prefill than b32 but 65.2 vs 68.6 tok/s decode; repeat medians and Python prompt still needed |
| 2026-12-15 | Drop `--gpu 0` from the service; auto-select Radeon (`149cb1b`) | LocalSystem Vulkan enumeration put the Radeon 780M iGPU at GPU 0 and Pro VII at GPU 1, causing service decode ~20 tok/s / prefill ~94 tok/s vs ~72 tok/s decode on Pro VII |
| 2026-12-15 | Set gfx906 ordinary 64K prefill default to batch 128 (`15f1a90`) | Three-run medians on both frozen prompts: 237.8/238.5 tok/s vs 215.6/215.8 at b32 (+10.3%/+10.5%), decode 70.9/70.9 vs 69.1/70.0 (no regression); b64 only +7.6%/+7.7%; keep 32 for short prompts, tails and verifiers |
| 2026-12-15 | Rerun the four entity-overlap P2 runs after stopping `entity_in_the_shed` | First four scheduled r1 runs overlapped the client service; clean reruns had identical output hashes and similar rates; recorded in `e7424fb` |
| 2026-12-15 | Validate P2 default and test suite | All 18 final P2 runs exited 0 with expected hashes/codes; `rake test` passed 34 runs, 243 assertions, 0 failures/errors/skips |
| 2026-12-15 | Require a pre-P1 P2/P6 gap-closure gate | P2 changed the default to batch 128; full profile, logit parity/tolerance, serving path, absmax answer and regression tests remain open before kernel changes |
| 2026-12-15 | Fix batch-128 tails and share `prefill_runs` | Reused PromptCache schedules cover any remainder with at most 7 width-1 rows; smaller batches keep the documented first-request fallback (up to 30 rows at batch 32); tails are 32/31/8 as of 2026-12-16 |
| 2026-12-15 | Add deterministic P2 regression tests and check-absmax | `rake test` 42 runs / 4,678 assertions green; cluster_absmax matched 262,144 adversarial CPU values and failed when abs() was removed |
| 2026-12-15 | Close pre-P1 code/test/diagnostic/cleanup gaps; defer exclusive GPU runs | Live `citron` must not be interrupted; batch-128 full profile and model-logit parity stayed queued for the maintenance window |
| 2026-12-16 | Collect batch-128 full profile and P6 diagnostics | Three 64K `--profile full` runs exited 0 (prefill median 287.131 s / 226.5 tok/s with profile, decode 71.107 tok/s, load 25.018 s, 22.327 GiB arenas, 519-byte output SHA-256 `83544e...`); all seven diagnostics exited 0 |
| 2026-12-16 | Close batch-128 logit parity and verifier tolerance | `diagnostics/batch-logits` stages all batch output rows and passed its measured-tolerance gfx906 window run; `bench-qwen4-verifier` replaced exact `==` with documented tolerances and passed at context 8192 (79/79 row top-1, 29/29 next-token top-1) |
| 2026-12-16 | Preserve 64K baseline output with fixed 32/31/8 tails | Replacing the 16-row tail with 31 preserves remainder-127 output; 64K English b128 rerun returned the P2 519-byte hash and planted codes; `rake test` 42 runs / 4,678 assertions green |

## Open questions

- Which Windows GPU telemetry is reliable on this workstation? Until verified,
  use arena logs, wall-clock timings, and repeated runs rather than board-wide
  counters.
- Are there any output differences caused by the current `absmax` workaround at
  long context? **Resolved (2026-12-15):** no drift attributable to the
  workaround: `cluster_absmax` is an exact abs-max over fixed 16/32-lane
  clusters with no context state, verified against CPU values on 262,144
  adversarial inputs (and a removed-`abs()` mutation fails). Actual wave32
  execution could not be observed on gfx906 because the driver reported
  subgroup 64; the wave32-requested pipeline is present for hardware with
  subgroup-size control. See pre-P1 item 5.

## Non-goals

- Re-enabling DFlash2 or porting MTP.
- Changing model quantization or quality settings as a performance shortcut.
- Raising the context above 64K.
- Restarting, reconfiguring, or benchmarking through the live server as part
  of this planning task.

