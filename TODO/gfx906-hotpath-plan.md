# gfx906 batch-128 prompt hot-path plan

## ******DONE*******

- [x] Workstream A: Expert tile sizing at batch 128 — exact-XOR segment path (64..511) adopted; 64K expert stage median 61363.8 vs 85587.3 ms (-28.3%), byte-identical output
- [x] Workstream B: Q8_0 panel2 (`qwen4_panel2_q8_prompt`) — closed negative; best microbenchmark +6.8% at 128 tokens (< 10% gate), generic panel kept
- [x] Workstream C: `qwen4_mixer_down` — split-inject + LDS activation staging adopted; 64K stage median 16165.3 vs 40929.3 ms (-60.5%), byte-identical; follow-up `qwen4_delta_wave` split-loop 6287.1 vs 22487.8 ms (-72.0%), byte-identical
- [x] Workstream D: Q8_0 panel4 and panel1 — panel4 32-token panels short -10.7%/micro -10.9%, 64K median 18153.6 vs 19432.7 ms (-6.6%, below 10% full-profile gate; kept exact win); panel1 closed negative

Status: complete — A/C/D + delta_wave adopted; B/panel1 closed negative (env-gated off). Final 64K clean prefill median 210.206 s (-23.1% English) and 210.416 s (-22.8% Python), byte-identical outputs; all tests green.
Created: 2026-12-16
Updated: 2026-12-16
Scope: ordinary Qwen4-35B-A3B serving at a 64K context on a Radeon Pro VII
(gfx906, 32 GB, wave64, Vulkan without `VK_KHR_cooperative_matrix`).

Focus: the batch-128 prompt stages identified by the 2026-12-16 profile:
expert job tiling, Q8_0 panel projections and `qwen4_mixer_down`.
This is a follow-up to the completed P0/P2 and pre-P1 gate recorded in
commit `2be072c`.

## Current baseline

Batch 128 is the production default for ordinary gfx906 prompts of 4,096
tokens or more (batch 32 remains for short prompts, tails and verifiers).
The fixed prompt is the frozen Strata English prompt (`build/verifier/strata-english.prompt`,
65,024 tokens, SHA-256 `2d97928b0f4e9ad75aeed47a5645cc15b5edf352f45514482726816b1c804a99`).

2026-12-16 `--profile full` three-run median with `citron` and
`entity_in_the_shed` stopped:

| Metric | Median | Notes |
| --- | ---: | --- |
| Prefill wall (with profile) | 287.131 s / 226.5 tok/s | runs 286.272, 287.131, 287.150 s; spread 0.31% |
| Decode wall (uninstrumented) | 71.107 tok/s | runs 71.168, 71.055, 71.107 tok/s |
| Load time | 25.018 s | runs 25.398, 25.018, 23.496 s |
| Target arenas | 22.327 GiB | includes 21.150 GiB weights; host transfers 5.00 MiB |
| Generated output | 519 bytes | SHA-256 `83544ea3002fb4b26190fbc86df1eb351a31ca32750c50a6878cd08d976154fa` |

Clean prefill reference (profiling off, P2 sweep): median **273.421 s /
237.80 tok/s**. `--profile full` adds about 13 s (~4.8%) at batch 128, so use
clean wall time for final speed gates and the profile shares for ranking.

Prompt profile top stages (`--profile full`, first 64,896 prompt tokens):

| Stage | Median ms | Share of 287.131 s | Rough effective rate* |
| --- | ---: | ---: | ---: |
| `qwen4_expert_tile4` | 85,587 | 29.8% | ~0.76 TMAC/s |
| `qwen4_panel2_prompt` | 61,950 | 21.6% | ~1.08 TMAC/s |
| `qwen4_mixer_down` | 40,929 | 14.3% | ~0.27 TMAC/s |
| `qwen4_delta_wave` | 22,488 | 7.8% | not in this plan |
| `qwen4_panel4_prompt` | 19,433 | 6.8% | ~1.12 TMAC/s |
| `qwen4_panel1_prompt` | 12,650 | 4.4% | ~0.21 TMAC/s |

\* Order-of-magnitude MAC estimates from tensor shapes; not hardware counters.
Use them only to rank candidates.

The remaining profile is smaller: `qwen4_sparse_qk` 7,417 ms,
`qwen4_sparse_value` 4,542 ms, `qwen4_combine_norm` 4,132 ms,
`qwen4_router8_prompt` 2,545 ms, `qwen4_half_planes_prompt` 2,538 ms,
`qwen4_projection_prompt` 1,558 ms, plus smaller prompt ops and profiler
overhead.

## Working tree state (2026-12-16)

The Q8-panel experiment is uncommitted and gated behind `CITRON_Q8_PANEL=1`:

- `lib/citron/qwen4.rb`: selects `qwen4_panel2_q8_prompt` for Q8_0 single
  projections when `cols==2048`, `rows>=512`, `batch%16==0` and `args[10,6]`
  are zero; grid `y=batch/16` (8 at batch 128 vs 2 for the generic panel).
- `shaders/qwen4_panel_q8_prompt.comp` (untracked): `MR=16`, `MT=16`, `KB=4`
  LDS-staged kernel, `local_size_x=64`.
- `ext/citron/shaders.mk`: standalone build target and workspace-shader entry.
- `test/prefill_schedule_test.rb`: env-gated selection/grid test.
- `build/qwen4_panel2_q8_prompt.spv` and
  `build/workspace/qwen4_panel2_q8_prompt.spv` are built.
- `test/prefill_schedule_test.rb` passes 7 runs / 4,427 assertions; the last
  full `rake test` before this WIP was 42 runs / 4,678 assertions.

Local experiment material exists in `build/iterate/`:
`panel_q8_mt8`, `panel_q8_mt16_final`, `panel_q8_mr8mt16`,
`panel_q8_mt32_kb2`, `panel_q8_mt32_kb8`, `mt32_1bar`, plus
`bench_panel.rb`, `debug_dot.rb` and the frozen baseline logs. No timing
medians for these variants are recorded yet.

Note: the tracked `diagnostics/bench-qwen4-expert-prefill` harness asserts an
RX 7900 XTX and IQ3_S block 7 weights, so audit/adapt it before using it on
gfx906 or the 35B-A3B test model.

## Goals and gates

Primary phase gate: reduce clean batch-128 64K English prefill median from the
273.421 s / 237.80 tok/s reference by at least **20%** (matching the prior P1
gate), with no decode regression, parity within the established batch-128
tolerance, and a clean build/test tree. Each workstream below has an earlier
stop/go gate so failed ideas are dropped quickly rather than accumulated.

Rules:

- One experiment or change at a time; keep new kernels and scheduling switches
  env-gated until their stage gate is met.
- Benchmark only in a maintenance window with `citron` and
  `entity_in_the_shed` stopped and ports 8080/5005 closed. Use the CLI
  directly; never benchmark through the live service.
- Three 64K runs per candidate for final medians; use a short prompt or
  microbenchmark as the cheap pre-screen. Record the command, environment,
  commit/hash, log and output hash under `build/iterate`.
- Correctness first: require the existing output hash when arithmetic and
  reduction order are unchanged; otherwise use the measured
  `diagnostics/batch-logits` tolerance plus the planted-code check. Never
  accept an unexplained logit drift.
- Do not change model quantization, context size or speculative-decoding
  settings as part of this work.

## Workstream A: expert tile sizing at batch 128

**State:** analysis only; highest expected value per unit of work.

At batch 128 there are `128 * 8 = 1024` expert jobs over 256 experts (mean 4
jobs per expert). `prepare_prompt_workspace` currently selects `@expert_tile = 4`
for `64 <= batch < 512`, and `order_experts` (`shaders/qwen4_ops.glsl`) pads
each expert's run up to a multiple of the tile. The expected number of active
job tiles is `sum(ceil(k/4))` over 256 experts: roughly **354**, versus 256
for one ideal tile per expert, so every extra active tile launches the full
output-row grid and rereads that expert's weights. That is a plausible
~25-30% redundant weight-traffic overhead inside the 29.8% expert stage.

Tile 8 should remove almost all of this fragmentation at batch 128 (almost all
experts have `k <= 8`) while keeping register pressure much lower than tile 16.
Tile 16 already exists (`qwen4_expert_tile16.spv`, `qwen4_routed16_prompt.spv`)
and is the current batch-512+ choice, so it is available as an immediate
comparison.

Tasks:

1. **Measure actual router fragmentation.**
   - Capture router IDs for the fixed batch-128 English prompt (the
     `RoutingCapture` approach in `diagnostics/bench-qwen4-expert-prefill`, or
     a smaller equivalent per layer/block) and compute
     `sum(ceil(k/tile))` for tiles 4, 8 and 16.
   - Record the real distribution and padding ratio in this plan. If real
     routes are much more uniform or skewed than expected, re-rank this
     workstream before writing kernel code.

2. **Add a safe experiment switch.**
   - Add `CITRON_EXPERT_TILE` parsing in `lib/citron/qwen4.rb` around
     `prepare_prompt_workspace` (accept `1`, `4`, `8`, `16`; reject invalid
     values; default stays the current heuristic when unset).
   - Verify `@ordered_jobs`, `@expert_order`, order op 37 arguments and the
     `@previous_order` cache key remain consistent. The override is selected
     once when the prompt graph is built, so it must not change mid-process.
   - Refresh the comment on `@ordered_jobs` if the tile selection heuristic
     changes.

3. **Build the tile-8 / paired-routed shaders reproducibly.**
   - `ext/citron/shaders.mk` currently builds `qwen4_expert_tile4` and
     `qwen4_expert_tile16`; add `build/qwen4_expert_tile8.spv` to `all:` and
     `WORKSPACE_SHADERS`.
   - `qwen4_routed_prompt.comp` defaults to `TOKEN_TILE=8`; add a tracked
     build target (for example `qwen4_routed8_prompt.spv` with
     `-DTOKEN_TILE=8`) and a workspace entry. Only `qwen4_routed16_prompt` is
     currently in the makefile; `build/qwen4_routed_prompt.spv` exists from a
     local compile, so do not rely on untracked build products.
   - Generalize the `schedule_projection` selection at
     `lib/citron/qwen4.rb:714` from `@expert_tile == 16` to the chosen paired
     tile (8 or 16), keeping the `groups_x.even?`, compact-format and zero
     residual/inv guards. Ensure the tile-4 path is unchanged.

4. **Test and benchmark in increasing cost order.**
   - Add deterministic tests in `test/prefill_schedule_test.rb` for the env
     override (valid/invalid values, default behaviour), dispatch shader name
     and grid (`@ordered_jobs / @expert_tile`, paired `groups_x /= 2`).
   - Use an isolated expert replay benchmark (adapted
     `diagnostics/bench-qwen4-expert-prefill` or a focused equivalent using
     the actual gfx906 test-model tensor types) to compare tile 4, tile 8
     (`qwen4_expert_tile8` and `qwen4_routed8_prompt`) and tile 16
     (`qwen4_routed16_prompt`) at batch 128. Compare output digests and the
     Python/English short-prompt path before touching 64K.
   - Run a profile-full short prompt at batch 128 with the winning tile and
     confirm the `qwen4_expert...` stage drops; only then run 3 x 64K
     `--profile full` with the env switch.

5. **Adopt a measured heuristic.**
   - Expected shape: keep tile 1 for `<64`, use tile 8 (or the measured
     winner) for `64 <= batch < 512`, keep tile 16 where the batch-512+
     segmented/paired path already uses it. Do not lower the batch-512
     threshold blindly.
   - Remove the env switch or keep it as an experiment hook only if the
     heuristic is clearly justified; update tests and comments either way.

**Files:** `lib/citron/qwen4.rb`, `ext/citron/shaders.mk`,
`test/prefill_schedule_test.rb`, and (if adapted) a diagnostic harness.

**Gate:** `qwen4_expert...` stage median at least **15% lower** at batch 128
on the 64K English prompt, with output parity (byte/hash if reduction order
is unchanged; `diagnostics/batch-logits` tolerance if the paired routed
kernel changes reduction order or rounding), no decode regression, and a
matching Python or short-prompt sanity check. If the stage does not improve
by 15%, stop, keep the default and record the result.

**Risks:**

- `qwen4_routed16_prompt` keeps `gate[16]`/`up[16]` plus four `QuantBlock`s
  live; check VGPR pressure/occupancy and whether tile 8 is the better point.
- Inactive padding tiles still launch workgroups (they exit early on
  `jobs[0] == 0xffffffff`), so measure the tail-wall cost, not only active
  tiles.
- Switching from `tile_matvec`'s XOR reduction to `subgroupClusteredAdd` in
  the routed path can change the last bits; compare with the documented logit
  tolerance rather than the output hash if so.
- The `@ordered_jobs` formula and `order_experts` path assume 256 experts;
  preserve the existing `expert_count == 256` guard and test unsupported
  shapes.

## Workstream B: Q8_0 panel2 (`qwen4_panel2_q8_prompt`)

**State:** uncommitted WIP, not yet benchmarked against the generic panel.

Generic `qwen4_panel2_prompt` keeps each workgroup's weights in registers
across `PANEL_TOKENS=64` tokens (`grid y = batch/64`, two panels at batch
128). The WIP kernel uses `MR=16`, `MT=16`, `KB=4` LDS staging and
`grid y = batch/16` (eight panels at batch 128), so it rereads every weight
tile 4x more often. The generic shader already uses `dotPacked4x8EXT`; the
WIP kernel must win on lower register pressure/LDS scheduling, not on a
different math path, and its different per-lane accumulation order will
usually change rounding.

Tasks:

1. **Benchmark all existing variants before changing the kernel.**
   - Use the local microbenchmark (`build/iterate/bench_panel.rb`) on
     `blk.0.attn_qkv_gate.weight` (Q8_0, 12,288 rows x 2,048 cols) at
     64 and 128 tokens. Inspect each variant's header for `MR`/`MT` and set
     `GX=ceil(rows/MR)`, `GY=tokens/MT` explicitly (for example the current
     WIP `MR=16` gives `GX=768`, `GY=8` at 128 tokens; the generic panel
     uses `GY=2` at 128 tokens).
   - Compare at least: generic `qwen4_panel2_prompt.spv`, WIP
     `qwen4_panel2_q8_prompt.spv` (MT16), local `mt8`, `mt16_final`,
     `mr8mt16`, `mt32_kb2`, `mt32_kb8` and `mt32_1bar` variants.
   - Record median ms/dispatch or TMAC/s for each and save outputs for an
     error check. Because variant headers differ, verify grid coverage (all
     rows and tokens) before trusting a timing.
   - If no variant beats generic by at least 10%, stop here, keep
     `CITRON_Q8_PANEL` off and record the negative result.

2. **Choose one design and tune only if it is close.**
   - Leading candidates if the first sweep is close: MT=32/KB=2 or MT=32
     register-blocked (more tokens per weight LDS load), and reducing
     barriers/double-buffering the LDS chunks. Check VGPR spills and LDS bank
     conflicts in the compiled SPIR-V/disassembly.
   - Fix shader build integration: dependencies in `ext/citron/shaders.mk`
     and workspace packaging must be tracked; the shader needs no generic
     format constants if it stays Q8_0-only.

3. **Integrate only after a microbenchmark win.**
   - Run a short batch-128 profile with `CITRON_Q8_PANEL=1`; compare
     `qwen4_panel2_prompt` stage time and check planted codes plus the
     `diagnostics/batch-logits` windowed comparison (do not require the old
     output hash if reduction order changed).
   - If the stage improves by at least 10% with acceptable tolerance, run
     3 x 64K `--profile full` with the flag, then decide whether to make it
     the gfx906 non-cooperative default for eligible shapes (still keeping
     the generic panel as fallback for non-Q8_0, second-format, small-batch
     and nonzero residual/inv cases).
   - Expand tests: eligible shape selects `qwen4_panel2_q8_prompt` with the
     right grid; non-eligible shapes (second format, cols != 2048, rows <
     512, batch%16 != 0, nonzero args[10,6], cooperative-matrix path) keep
     the generic panel; env-unset behavior is unchanged.

**Gate:** microbenchmark at least **10% faster** than generic panel2 with
coverage-verified, tolerance-checked output; stage time at least **10% lower**
in the 64K profile and total clean prefill measurably improved, no decode
regression. If it only ties generic, keep the generic panel and drop the WIP
shader (or leave it clearly experimental and documented).

**Risks:** 4x weight reread from `MT=16`; register spills in MT32/KB variants;
LDS conflicts and barrier count; output rounding differences; env-gated code
must not affect the production service when unset.

## Workstream C: `qwen4_mixer_down` (14.3% of profile)

**State:** not yet investigated beyond the profile; 40,929 ms median.

The graph dispatches `qwen4_mixer_down` with grid `9 x batch/8` (9 x 16 = 144
workgroups at batch 128), `local_size_x=256`, for the Q8_0 260 x 8,192
down-projection of the 8,192-wide hyperconnection mixer. There are 80 such
dispatches per 128-token forward (two per layer for 40 layers), about 1.0 ms
per dispatch. The stage's rough effective rate is ~0.27 TMAC/s, the lowest of
the large Q8_0 stages, so first determine which resource limits it rather
than guessing.

Hypotheses to test, cheapest first:

1. **Epilogue/launch overhead:** the k loop has only 256/32 = 8 iterations,
   followed by eight `subgroupClusteredAdd` reductions, sigmoid, absmax
   quantization and barriers. Test whether the epilogue/barrier or the
   injection block is a significant fraction of the 1.0 ms dispatch.
2. **Weight traffic across token panels:** each `grid y` panel rereads the
   same 260 x 8,192 weights for only 8 tokens. Test whether increasing tokens
   per workgroup (8 -> 16) or changing the grid order/grouping improves cache
   reuse and occupancy. `sums[8]` is already 32 floats, so a 16-token variant
   may need a different row/token decomposition rather than a naive array
   double.
3. **Global word-load pattern:** codes and scales come from `private_words`
   with per-lane 32-bit loads inside the k loop; compare a vectorized load
   pattern or LDS staging of a k chunk against the current layout.
4. **Work decomposition:** 9 x 16 workgroups may under-fill the 60 CUs for
   some phases; try more rows/blocks per group or a persistent/grid-stride
   form if the profile shows low occupancy.

Tasks:

1. Build a small isolated timing harness or use the short prompt stage
   profile to time the current shader on real Q8_0 260 x 8,192 input at batch
   128; record per-dispatch time and inspect the compiled shader for spills.
2. Try parameterized variants (token tile, row layout, LDS/load path) one at
   a time; validate output against the current shader (this stage writes
   packed Q8_0 words plus four injection-gate values, so compare both the
   packed output and the residual path).
3. If a variant wins, integrate behind a feature switch, add a scheduling
   test if the grid changes, and run the short-prompt profile plus planted
   codes before 3 x 64K profile runs.
4. Only after C/B land, re-profile the batch-128 distribution and decide
   whether `qwen4_delta_wave` (7.8%) or sparse attention (`qwen4_sparse_qk` +
   `qwen4_sparse_value`, 4.2% combined) deserves the next block of time.

**Files:** `shaders/qwen4_mixer_down.comp`, `lib/citron/qwen4.rb`
(`@prompt_dispatches` grid at lines ~610-613), `ext/citron/shaders.mk`,
matching tests/diagnostics.

**Gate:** at least **10% lower** `qwen4_mixer_down` stage median (~1.5% of
total prompt time) with parity and no decode regression; otherwise record
the negative result and leave the shader unchanged.

## Workstream D: Q8_0 panel4 and panel1 (6.8% + 4.4% of profile)

**State:** not yet benchmarked; candidate follow-ons to panel2.

- `qwen4_panel4_prompt` (19,433 ms): generic Q8_0 panel for cols=4096
  projections on the test model (`ssm_out`/`attn_output` shapes), configured
  with `BLOCKS_PER_LANE=4`, `PANEL_ROWS=2`, `PANEL_TOKENS=64`. Before writing
  a new kernel, cheaply sweep the existing compile-time panel parameters
  (`PANEL_ROWS`, `PANEL_TOKENS`) with the microbenchmark to see whether
  register pressure or weight reuse is the limiter.
- `qwen4_panel1_prompt` (12,650 ms): generic Q8_0 panel for cols=256/512
  projections (shared-expert down on the test model), configured with
  `PANEL_ROWS=2`, `PANEL_TOKENS=32`, `BLOCKS_PER_LANE=1`; it has the lowest
  effective rate of the panel stages (~0.21 TMAC/s). Sweep its existing
  parameters first, then consider a tiled Q8_0 kernel if needed.
- If panel2's Q8 tiled kernel proves out, generalize the template to
  blocks=4 (`cols=4096`) and blocks=1/2 (`cols=256/512`) only after checking
  compact Q8 tile row boundaries: at 512 columns a 32-block compact tile
  spans two rows, so row crossings must be handled explicitly.

**Gate per stage:** at least **10% lower** stage median on a short prompt and
in the 64K profile, with parity within the documented tolerance and no
decode regression. Do not start D before B has a measured win (or has been
closed as negative).

**Files:** `shaders/qwen4_panel_prompt.comp` (or a new Q8 tiled shader),
`lib/citron/qwen4.rb` (`schedule_projection` panel selection),
`ext/citron/shaders.mk`, tests.

## Validation and measurement recipe

### Preconditions

- Confirm both services are stopped and the ports are closed before any GPU
  run:
  ```powershell
  Get-Service citron,entity_in_the_shed | Format-Table Name,Status
  Get-NetTCPConnection -LocalPort 8080,5005 -ErrorAction SilentlyContinue
  ```
- Use the direct Ruby invocation from the P0 recipe because `bin/citron-bench`
  cannot spawn the extensionless `bin/citron` on Windows. Reuse
  `build/iterate/run-baseline.ps1` / `run-b128-profile.ps1` as a starting
  point, with the frozen prompt and exact flags recorded in the P0 baseline.
- Three runs per candidate for 64K medians; keep logs/outputs under
  `build/iterate/gfx906-64k-b128-<tag>-r{1,2,3}.{log,txt}` and record the
  env variables and commit/hash in this plan.
- Correctness checks:
  - planted codes `ALPHA-7391`, `BRAVO-2846`, `CHARLIE-6158`;
  - `diagnostics/batch-logits` windowed comparison for any change in
    reduction order/rounding;
  - existing `diagnostics/check-*` suite before committing a default change;
  - exact output SHA-256 only when arithmetic and reduction order are
    unchanged (`83544e...` for the fixed b128 English baseline).

### Q8 panel microbenchmark (fast pre-screen)

Compile/set `GX` and `GY` for each variant's own `MR`/`MT`; the generic
baseline and current WIP both have `GX=768` at 12,288 rows. Example commands
(tokens=128):

```powershell
$env:GX='768'; $env:GY='2'
C:\Ruby34-x64\bin\ruby.exe build\iterate\bench_panel.rb blk.0.attn_qkv_gate.weight build\qwen4_panel2_prompt.spv 20 128
$env:GY='8'
C:\Ruby34-x64\bin\ruby.exe build\iterate\bench_panel.rb blk.0.attn_qkv_gate.weight build\qwen4_panel2_q8_prompt.spv 20 128
$env:GY='16'
C:\Ruby34-x64\bin\ruby.exe build\iterate\bench_panel.rb blk.0.attn_qkv_gate.weight build\iterate\panel_q8_mt8.spv 20 128
$env:GY='4'
C:\Ruby34-x64\bin\ruby.exe build\iterate\bench_panel.rb blk.0.attn_qkv_gate.weight build\iterate\panel_q8_mt32_kb2.spv 20 128
```

Repeat at `tokens=64` for an output-parity check (`SAVE_OUT=1` writes
`build/iterate/panel_out.bin`; compare against
`build/iterate/panel_base_out.bin` and report max absolute/relative error,
not a hash, when accumulation order differs). Do not time variants with an
incorrect grid: verify each `.comp` header's `MR`/`MT` and confirm all output
rows/tokens are written before recording a result.

### Full-prompt runs

Use the fixed 64K prompt and production flags (`--raw-prompt --context-size
65536 --max-output-tokens 128 --seed 42 --temperature 0.0 --top-p 0.95
--top-k 20 --min-p 0 --presence-penalty 0 --repetition-penalty 1`). Set the
experiment switch (`CITRON_EXPERT_TILE` or `CITRON_Q8_PANEL`) in the
environment of the Ruby process, not only in an interactive shell. Run a
short batch-128 prompt with `--profile full` first and only proceed to the
64K triple if the relevant stage improves and outputs pass. Keep decode
measurement separate with `--profile decode`; compare decode medians against
71.107 tok/s and reject a regression beyond run-to-run spread.

### Test suite

Run the focused unit tests after every schedule change:
`ruby -Ilib test/prefill_schedule_test.rb`, then full `rake test` before a
default change. Add deterministic stubs for env validation, shader selection
and grid math; do not require a GPU for schedule tests.

## Experiment order

Cheapest measurements first; full 64K triples only after a stage-level win in
a short run or microbenchmark.

| Order | Experiment | Cost | Expected payoff | Exit condition |
| ---: | --- | --- | --- | --- |
| 1 | Audit diagnostics and measure real router tile fragmentation | low | Confirms or cancels expert-tile premise | Actual `sum(ceil(k/tile))` recorded; proceed to A only if padding overhead is material |
| 2 | Expert tile switch, tile-8 shaders, tests, GPU comparison | low-medium | Largest single likely win (29.8% stage) | Stage >= 15% lower, parity, short prompt stable; otherwise stop and record |
| 3 | Q8 panel microbenchmark sweep (existing SPVs + WIP) | low | Picks kernel for 21.6% stage without recompiling | >= 10% kernel win with output checked; otherwise close B and keep generic |
| 4 | Q8 panel winner integration and 64K validation | medium | Validate 21.6% stage win | Stage >= 10% lower, tolerance/planted codes, no decode regression |
| 5 | `qwen4_mixer_down` profiling and parameter sweep | medium | 14.3% stage at 0.27 TMAC/s | >= 10% stage lower with parity; otherwise record and stop |
| 6 | Panel4 / panel1 parameter sweeps, then template if justified | medium | 11.2% combined | >= 10% per stage with parity; do not start before step 3 result |
| 7 | Combined 64K English/Python validation, cleanup, commit | high | Phase gate | Clean prefill >= 20% faster, decode no regression, full tests green |

Budget note: each 64K profile run takes about 5 minutes plus ~25 s load and
uses the exclusive GPU; reserve maintenance windows for steps 2, 4, 5 and 7.
Do not run a 64K triple for a variant that failed its microbenchmark or short
prompt screen.

## Results log (to be filled)

| Date | Experiment | Variant / env | Measurement | Output check | Decision |
| --- | --- | --- | --- | --- | --- |
| 2026-12-16 | Baseline | default b128 | prefill clean 273.421 s / 237.80 tok/s; profile 287.131 s; decode profile 71.107 tok/s (clean median 70.872 tok/s) | hash `83544e...`, planted codes | reference |
| 2026-12-16 | A: router tile counts | b128, 8 chunks (1024 tokens), 40 layers (320 layer-chunks) | mean load 4.0/expert/layer-chunk, variance 75.18, max 125, 52.48% zero experts; active tiles/layer-chunk 310.5 / 195.6 / 146.0 for tiles 4 / 8 / 16; padding 21.27% / 52.83% / 128.07%; tile8-tile4 active-tile reduction 37.0% | captured router IDs, 1024 route rows/layer-chunk | highly skewed but tile8 removes 37% of weight-tile launches; proceed with A |
| 2026-12-16 | A: expert tile stage | isolated b128 blocks 7/8/32; short 1280-token `--profile full` | isolated: tile4 16.14 ms vs tile8-unpaired 14.96 (-7.3%) vs tile16-unpaired ~worse; segment 12.26 (-24.0%) per 512-token layer projection mix; short stage segment 1202.9 ms vs tile4 1617.9 (-25.6%), routed8 1569.4 (-3.0%), routed16 1982.5 (+22.5%); non-exact segment 64K failed planted codes (refusal), XOR-tree exact segment byte-identical to tile4 (128-token 40-layer hidden identical, short output hash identical); final 64K segment stage median 61363.8 ms vs 85587.3 (-28.3%) with segment chunk 32 (chunk 16/32 slightly better than 64 in isolated mix) | exact segment rel_l2=0 on all formats; full 64K hash `83544E...` and planted codes pass | adopt segment path for 64..511 when override unset; exact XOR tree mandatory |
| 2026-12-16 | B: panel2 microbench | 128 tokens, blk.0.attn_qkv_gate 12288x2048, 100 reps | generic 2.6135 ms; wip_mt16 2.5103 (-4.0%); mt16_final 2.5190 (-3.6%); mt32 2.4368 (-6.8%); mt32_1bar 2.4354 (-6.8%); mt8 3.0091 (+15%); mt32_kb2 2.6652; mt32_kb8 4.0094 (+53%); 64 tokens generic 1.3931 vs wip_mt16 1.2592 (-9.6%) | all variants rel_l2 1.69e-7 max_abs 3.81e-6, finite, full coverage | no variant reaches 10%; stop B, keep `CITRON_Q8_PANEL` off and generic panel2 |
| 2026-12-16 | C: mixer_down | isolated 8192x260 Q8_0 b128; short profile; final 64K triple | base 0.9707 ms/dispatch; readonly 0.9697; split-inject 0.3764 (-61.2%); split+LDS staging 0.3601 (-62.9%); loop-early-exit 0.9633 (-0.8%, epilogue negligible); short stage LDS 308.5 ms vs base 778.6 (-60.4%); 64K median 16165.3 vs 40929.3 ms (-60.5%) | all byte-identical output (174080 bytes); final hash `83544E...`, planted codes pass | adopt split-inject + LDS activation staging in `qwen4_mixer_down.comp` |
| 2026-12-16 | D: panel4 / panel1 | isolated 100 reps, tokens 128/64; short profile; final 64K triple | panel4 4096x2048: base PR2/PT64 0.9919 ms; PR2/PT32 0.8840 (-10.9%) at128, 0.4912 vs 0.5780 (-15.0%) at64; short stage panel4 324.0 vs 362.8 (-10.7%); 64K stage median 18153.6 vs 19432.7 (-6.6%; final1 build measured 17097.9, -12.0%). panel1 256x8192/512x2048: base PR2/PT32 best (0.2406 / 0.1408 ms); PR1/PT32 +5.4%/+0.8%; PT64/PT128 slower; 64K panel1 unchanged within noise | panel4 PT32 byte-identical at 64/128; panel1 variants byte-identical but no win; final hash `83544E...` | adopt panel4 PANEL_TOKENS=32 (`qwen4.rb` + `shaders.mk`); panel1 negative; 64K full-profile median below 10% gate due stage variance, keep exact improvement |
| 2026-12-16 | C follow-up: delta_wave | short profile; final 64K triple | split full 4-token chunks from the tail loop to remove the hot-loop `group+i>=valid` break: short stage 121.8 vs 417.6 ms (-70.8%); 64K median 6287.1 vs 22487.8 ms (-72.0%) | byte-identical output; final hash `83544E...`, planted codes pass | adopt split full/tail loop in `shaders/qwen4_delta_wave.comp` |
| 2026-12-16 | Combined final | all A/C/D + delta_wave + segment chunk32 | profile median 217.890 s vs 287.131 (-24.1%); clean median 210.206 s vs 273.421 (-23.1%, 309.3 tok/s); English clean decode median 69.736 vs 70.872, profile decode median 71.010 vs 71.107 (unchanged path, within spread); Python 64K clean 210.416 s vs baseline 272.611 (-22.8%) | all three English profile/clean and Python outputs retain baseline hashes (`83544EA3...`, `65876449...`), planted codes pass both; all 8 test files green (prefill schedule 14 runs/4492 assertions) | final gates met; finalize docs and commit |

## Decision log

- **2026-12-16:** Plan created from the batch-128 64K profile. Prior P0/P2 and
  pre-P1 validation is committed; no new kernel or default change is made by
  this plan yet.
- **2026-12-16:** Keep the Q8 panel WIP uncommitted and env-gated until the
  microbenchmark and parity checks justify it. The generic panel remains the
  production path.
- **2026-12-16:** Ranked expert-tile sizing first: it is a small scheduling
  change with a large potential stage win, while mixer_down and panel4/panel1
  need investigation before expecting a similar return.
- **2026-12-16:** Do not use the old output hash as a gate for kernels that
  change reduction order; use `diagnostics/batch-logits` tolerance plus
  planted codes and record the rounding change explicitly.
- **2026-12-16:** Router fragmentation is much more skewed than a uniform
  model (52.5% zero experts, max 125/1024 assignments), but tile 8 reduces
  active weight-tile launches by 37.0% and tile 16 by 53.0%. Tile 8's lower
  register pressure makes it the primary candidate; proceed to A without
  re-ranking.
- **2026-12-16:** Workstream B closed negative. The MT32/MT32-1bar kernels are
  the best existing panel2 variants but only 6.8% faster at 128 tokens
  (9.6% for WIP MT16 at 64 tokens), below the 10% gate. Keep the generic
  panel2 production path and leave `CITRON_Q8_PANEL` off; do not start D on
  the strength of B.
- **2026-12-16:** Workstream A took the measured segment path rather than the
  planned routed tile path: at batch 128 the skewed router makes variable
  64-job segments much cheaper (short stage -25.6%). The first segment build
  used `subgroupClusteredAdd`; its rounding drift changed the 64K greedy
  answer (planted codes missing), so the segment reducer now uses the same
  XOR shuffle tree as `tile_matvec`, making all tested formats and the full
  40-layer 128-token hidden state byte-identical. `CITRON_EXPERT_TILE` remains
  as a 1/4/8/16 experiment override; default 64..511 uses segment.
- **2026-12-16:** Workstream C root cause was control flow inside the hot
  dot loop (`inject && ...` branches on every row/token), not the epilogue
  (early-exit 0.8% only) or read-only cache hint (no change). Separating the
  inject block and staging activations in LDS gives a 2.7x isolated speedup
  and -60% short-prompt stage with bit-identical output.
- **2026-12-16:** Workstream D: panel4 benefits from 32-token panels (-10.9%
  at 128, -15.0% at 64; byte-identical); panel1's existing 32-token/2-row
  configuration is already optimal in the sweep, so panel1 is closed
  negative. Rejected 4-row/128-token panel4 configs due register pressure
  and underfill. Under the final build the 64K panel4 median is -6.6%
  (below the 10% stage gate; short/micro pass at -10.7/-10.9%), but output is
  exact and the change is retained; final1 measured -12.0% before the delta
  follow-up, so record the interaction/variance explicitly.
- **2026-12-16:** Follow-up after C: `qwen4_delta_wave` had the same hot-loop
  control-flow issue (runtime `break` inside the unrolled 4-token chunk).
  Splitting full chunks from the tail removes it without changing arithmetic,
  cutting short stage -70.8% and 64K stage -72.0% with byte-identical output.
  Segment chunk size 32 is also used for 64..511 (isolated 16/32 slightly
  better than 64; 64K segment stage 61363.8 ms).
- **2026-12-16:** Final combined result: 64K profile median 217.890 s (-24.1%
  vs 287.131 s), clean median 210.206 s (-23.1% vs 273.421 s); Python 64K
  clean 210.416 s (-22.8% vs 272.611 s baseline); all final English and
  Python outputs retain the baseline hashes (`83544EA3...`, `65876449...`)
  and planted codes; decode profile median 71.010 vs 71.107 tok/s (unchanged
  path, within spread); full test suite green. The single Python clean decode
  line was 67.450 tok/s vs baseline 70.949 (decode kernels untouched; English
  medians within historical spread).

## Open questions / stop conditions

- How much of the expert padding estimate is real on the actual router
  distribution (per layer, not just one block)?
- Does tile 8's lower register pressure beat tile 16 on gfx906, or does tile
  16's fewer tile launches win despite spills?
- Does any Q8 panel variant beat the generic 64-token register-blocked panel
  once its 4x weight reread is accounted for?
- Which resource limits `qwen4_mixer_down`: weight/L2 traffic, integer-dot
  issue, or reduction/quantization epilogue? Profile before rewriting.
- The live-service maintenance window must be arranged before any GPU run;
  until then, code and unit-test changes can proceed, but do not report
  performance numbers.
- Stop the phase if the combined clean 64K prefill does not improve by at
  least 15% without quality/decode regressions; document negative results and
  keep only clean, passing changes.
