# MI50 final settings

Date: 2026-12-18 (local)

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

- Windows service: `citron`, NSSM, automatic start; `D:\citron`
- Service parameters:
  `bin/citron --listen 127.0.0.1:8080 --model D:\Models\Swift-Qwen4-35B-A3B-Q4_K_M\Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf --context-size 65536`
- Ordinary decoding; DFlash2 is disabled.
- DFlash2 tuning flags are accepted in `--listen` mode (local server patch), but
  DFlash2 was measured slower under sampled agent workloads and is not enabled.
- Local compatibility endpoints were added for LM Studio Code:
  `/lmstudio-greeting`, `/api/v1/models`, `/api/v0/models`.

## Pithagoras / pi

- Portal: `http://127.0.0.1:4100` (currently running from `D:\pithagoras`)
- Provider: `Citron` → `http://127.0.0.1:8080/v1`
- API: `openai-completions`
- Model: `Qwen4-35B-A3B`
- Context: 65,536
- Pithagoras defaults: provider `Citron`, model `Qwen4-35B-A3B`
- Files changed:
  - `C:\Users\AndrewBot\.pi\agent\models.json`
  - `C:\Users\AndrewBot\.pi\agent\settings.json`
  - `D:\pithagoras\data\portal.db` settings provider/model
- Backups: `C:\Users\AndrewBot\.pi\agent\backups-20261218-195920`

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
