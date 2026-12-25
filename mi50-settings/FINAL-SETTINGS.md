# MI50 final settings

Date: 2026-12-18 (local); Citron service updated 2026-12-25

## GPU / PowerPlay

- Card: AMD Instinct MI50 32 GB, reported by Windows as **AMD Radeon Pro VII**
- VBIOS: `113-D1640200-043`, version `016.004.000.043`, date 2019-05-02
- Driver: `31.0.21921.1000` (Adrenalin 24.9.1)
- Registry key: `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0005`
- Value: `PP_PhmSoftPowerPlayTable` (REG_BINARY, 1730 bytes)

Final profile:

- `smcPPTable/MaxVoltageGfx` = 4200 (1050 mV)
- `smcPPTable/FreqTableGfx/8` = 1800 MHz
- `smcPPTable/DcModeMaxFreq/0` = 1800 MHz
- `smcPPTable/GfxclkDsMaxFreq` = 1800 MHz
- `PowerSavingClockTable/PowerSavingClockMax/0` = 1800 MHz
- All five power-limit fields = 178 W
- `smcPPTable/FreqTableUclk/2` and `/3` = 1180 MHz
- Stock: 1800 MHz core, 1000 MHz memory, 178 W, 1125 mV cap

Table: `V420-1050mV-1800MHz-MCLK1180.pp_table`
SHA256: `755C5709B681BBF6D4E7AF4D7F12E95AB0E9BC736C01ACE0A561CFA5D0069E95`

Observed final: ~74 tok/s average, brief 87–93 tok/s peaks; edge 72–73 °C,
hotspot max 99 °C, memory max ~79–80 °C, no GPU errors.

## Citron

- Windows service: `citron-qwen-fable`, NSSM, automatic start; `D:\citron`
  (display name `Citron server - Qwen3.6 14B A3B FableVibes Hf`)
- Service parameters:
  `bin/citron --listen 127.0.0.1:8080 --model D:\Models\Qwen3.6-14B-A3B-FableVibes-Q4_K_M\Qwen3.6-14B-A3B-FableVibes-Q4_K_M.gguf --context-size 65536`
- API model alias: `Qwen3.6 14B A3B FableVibes Hf`; reasoning efforts
  `off, low, high, xhigh` (default `high`); thinking shows up as
  `reasoning_content`, a request with `"reasoning_effort": "off"` returns the
  answer directly.
- Model: Qwen3.6-14B-A3B-FableVibes Q4_K_M (7.9 GB, `qwen35moe` architecture;
  hybrid attention + gated DeltaNet, 90-expert MoE per layer).
- Previous services, still installed but never start on their own:
  - `citron-qwen` — Qwen4-35B-A3B (`Swift-Qwen4-35B-A3B-Q4_K_M`), stopped,
    Manual start. Only one of the two can own port 8080 at a time; to switch
    back, stop `citron-qwen-fable` and start `citron-qwen` (or set the new one to
    Manual first).
  - `citron-qwen-uncen` — the Qwen4 uncensored service; removed 2026-12-25.
- Deploy/replace script: `build\deploy-fable.ps1` (self-elevating; removes
  `citron-qwen-uncen`, sets `citron-qwen` to Manual, installs and starts
  `citron-qwen-fable`, then waits for `/health`).
- Ordinary decoding; DFlash2 is disabled.
- DFlash2 tuning flags are accepted in `--listen` mode (local server patch), but
  DFlash2 was measured slower under sampled agent workloads and is not enabled.
- Local compatibility endpoints were added for LM Studio Code:
  `/lmstudio-greeting`, `/api/v1/models`, `/api/v0/models`.

Measured with the profile above (8192 context, same 202-token prompt, greedy,
alternating runs):

| model | file | decode | prefill |
|---|---:|---:|---:|
| Qwen3.6-14B-A3B FableVibes Q4_K_M | 7.9 GB | 85–88 tok/s | 210–230 tok/s |
| Qwen4-35B-A3B Q4_K_M | 33 GB | 73 tok/s | 231 tok/s |

The FableVibes model uses about 8.6 GB of VRAM at the 65536 context, so it fits
comfortably next to other GPU work where Qwen4 filled most of the card.

## Pithagoras / pi

- Portal: `http://127.0.0.1:4100` (currently running from `D:\pithagoras`)
- Provider: `Citron` → `http://127.0.0.1:8080/v1`
- API: `openai-completions`
- Model: `Qwen3.6 14B A3B FableVibes Hf` (was `Qwen4-35B-A3B` until 2026-12-25)
- Context: 65,536
- Pithagoras defaults: provider `Citron`, model `Qwen3.6 14B A3B FableVibes Hf`
- The `Qwen4-35B-A3B` entry stays in `models.json` so selecting it works again
  after starting the `citron-qwen` service in place of `citron-qwen-fable`.
- Files changed:
  - `C:\Users\AndrewBot\.pi\agent\models.json`
  - `C:\Users\AndrewBot\.pi\agent\settings.json`
  - `D:\pithagoras\data\portal.db` settings provider/model
- Backups: `C:\Users\AndrewBot\.pi\agent\backups-20261218-195920` (Qwen4 setup),
  `C:\Users\AndrewBot\.pi\agent\backups-20261225-113348` (before the FableVibes
  switch; contains `models.json`, `settings.json` and `portal.db`)

Start after reboot: `D:\pithagoras\start-pithagoras.cmd`

Use Pithagoras rather than LM Studio Code for Citron. LM Studio Code's native probes
caused the apparent connection drops/crashes; the GPU and Citron were working.

## AI Monitor

- Monitor: `http://127.0.0.1:8081`, upstream `http://127.0.0.1:8080`
- Live `/metrics` cards are independent of client routing, but `/metrics` can time out while
  Citron is busy.
- Per-request history and cache-hit statistics are only recorded for traffic routed through
  port 8081. Pithagoras uses 8080 directly, so those request records stay empty.

## Rollback

- Current backup: `previous-PP_PhmSoftPowerPlayTable.bin` = **1050 mV / 1800 MHz / 178 W / MCLK 1180**
  (the MCLK 1200 test overwrote the earlier MCLK 1000 backup).
- Run `rollback-mi50-undervolt.ps1` elevated, then reboot.
- The original MCLK 1000 table is still on disk as `V420-1050mV.pp_table`.

## Retired / rejected profiles

- 1025 mV / 1900 MHz: garbled token-level output; do not use.
- 1075 mV / 1850 MHz: no measured decode gain; reverted.
- 195 W power cap: higher heat, no decode gain; reverted.
- MCLK 1200 MHz: the driver fell back to the base 350 MHz memory state under load,
  dropping decode to 41–43 tok/s; reverted to MCLK 1180. Do not exceed 1180.
- DFlash2 Q8 width 4/confidence 0.5: slower under the service's sampled workload; disabled.
