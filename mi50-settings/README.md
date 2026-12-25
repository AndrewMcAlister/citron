# MI50 / Radeon Pro VII setup

This folder contains the power/clock profile and notes for the MI50 32 GB card
reported by Windows as **AMD Radeon Pro VII** (V420 VBIOS
`113-D1640200-043`).

The profile is a **Windows registry soft PowerPlay table**, not a VBIOS flash.
It only belongs to the machine it is applied on: installing the card in another
PC gives the stock card until the table is applied there.

## Final profile

| Item | Stock | This profile |
|---|---:|---:|
| Voltage cap (`MaxVoltageGfx`) | 1125 mV | **1050 mV** |
| Core max (`FreqTableGfx/8`) | 1800 MHz | **1800 MHz** |
| Power limit | 178 W | **178 W** |
| Memory max (`FreqTableUclk/2,3`) | 1000 MHz | **1180 MHz** |

The tested configuration reached about **74 tok/s average** on Qwen4-35B-A3B with
brief 87–93 tok/s peaks, edge 72–73 °C, hotspot max 99 °C, memory max about
79–80 °C. That performance/temperature result depends on the workload, cooling
and ambient temperature.

The service running since 2026-12-25 is `citron-qwen-fable`
(Qwen3.6-14B-A3B-FableVibes Q4_K_M), which measures **85–88 tok/s decode** and
210–230 tok/s prefill with the same profile while using about 8.6 GB of VRAM
instead of most of the card. `citron-qwen` (Qwen4-35B-A3B) remains installed,
stopped and set to Manual.

Files:

- `V420-1050mV-1800MHz-MCLK1180.pp_table` — final profile  
  SHA256 `755C5709B681BBF6D4E7AF4D7F12E95AB0E9BC736C01ACE0A561CFA5D0069E95`
- `V420-1050mV.pp_table` — conservative fallback: 1050 mV, 1800 core, 178 W,
  MCLK 1000  
  SHA256 `135E44B071788812CC043F9A9CC440E672AFF4BA1D67E975BE5C18A4889F948E`
- `V420-stock.pp_table` — stock V420 table  
  SHA256 `2D1F5DC0778D2D7EEADA99E99D376AB4476AD07F7945C68AAEDC63B22AF4BE36`
- `apply-mi50-table.ps1` / `rollback-mi50-undervolt.ps1` — installer/reverter
- `previous-PP_PhmSoftPowerPlayTable.bin` — the seller's last backup (see below)
- `FINAL-SETTINGS.md` — full record, including Citron/Pithagoras setup

## Requirements

- Windows 10/11 with the card visible as **AMD Radeon Pro VII**
- VBIOS P/N **113-D1640200-043** (the scripts refuse to run on a different VBIOS)
- Tested driver: `31.0.21921.1000` (Adrenalin 24.9.1). Other driver versions may
  behave differently.
- An elevated PowerShell window.

This profile was tuned on one MI50 32 GB card with a V420 VBIOS. It is an
undervolt plus a **memory overclock**; use it with load testing and output checks.

## Install

1. Open PowerShell as Administrator.
2. Go to this folder:

   ```powershell
   Set-Location 'D:\citron\mi50-settings'
   ```

3. Check that the scripts are pointed at your display adapter. The scripts
   currently assume the adapter key is `0005`. If they report a different
   adapter/key, find yours with:

   ```powershell
   Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' |
     ForEach-Object {
       $p = Get-ItemProperty $_.PSPath
       if ($p.DriverDesc -eq 'AMD Radeon Pro VII') {
         [pscustomobject]@{ Key = $_.PSChildName; DriverDesc = $p.DriverDesc }
       }
     }
   ```

   If it is not `0005`, change `$keyNumber` near the top of both
   `apply-mi50-table.ps1` and `rollback-mi50-undervolt.ps1`.

4. If this is a fresh card that has never been tuned on this PC, the included
   `previous-PP_PhmSoftPowerPlayTable.bin` is the **seller's** backup, not your
   card's. Delete or rename it before the first run; the installer will then
   save your own current table. (Running the installer overwrites it anyway,
   but this avoids confusion if a rollback is run first.)

5. Dry run first:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\apply-mi50-table.ps1 `
     -TableFile V420-1050mV-1800MHz-MCLK1180.pp_table `
     -ExpectedSha256 755C5709B681BBF6D4E7AF4D7F12E95AB0E9BC736C01ACE0A561CFA5D0069E95 `
     -DryRun
   ```

6. Apply it:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\apply-mi50-table.ps1 `
     -TableFile V420-1050mV-1800MHz-MCLK1180.pp_table `
     -ExpectedSha256 755C5709B681BBF6D4E7AF4D7F12E95AB0E9BC736C01ACE0A561CFA5D0069E95
   ```

7. **Reboot.** The driver reads the table at startup.

After reboot, run a real workload and check that clocks/temperatures are sane.
The intended peak values are 1800 MHz core, 1180 MHz memory, 1050 mV voltage cap.

## Revert

To restore whatever table was present before the last install, run the rollback
script and reboot:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rollback-mi50-undervolt.ps1
```

- If `previous-PP_PhmSoftPowerPlayTable.bin` exists, that saved table is restored.
- If it does not exist, the script removes the PowerPlay override, returning to
  stock VBIOS behaviour.

To use the conservative fallback profile instead of reverting to stock, apply
`V420-1050mV.pp_table` with its SHA256 `135E44B071788812CC043F9A9CC440E672AFF4BA1D67E975BE5C18A4889F948E`,
then reboot. The compact stock table can be applied the same way with
`V420-stock.pp_table` and SHA256
`2D1F5DC0778D2D7EEADA99E99D376AB4476AD07F7945C68AAEDC63B22AF4BE36`.

## Warnings

- **Do not go above MCLK 1180.** A 1200 MHz test made the driver fall back to the
  base 350 MHz memory clock and halved decode speed.
- **Do not use a 1900 MHz core profile.** It previously produced garbled output.
- The card's hotspot limit is 105 °C. Keep an eye on hotspot and HBM temperatures,
  especially if ambient/cooling is worse than the test machine.
- A memory overclock can cause silent output corruption. Validate with real
  generations after changing the profile; revert if anything looks wrong.
- Do not flash a modified VBIOS. These files are host-side PowerPlay overrides.

## Optional: the full Citron/Pithagoras stack

The GPU profile is independent of the inference software. The test machine used
the Citron repo (this checkout) and a separate Pithagoras front end. Models are
not included in this folder.

The full local configuration — Citron service command, model, context size,
Pithagoras provider settings, AI Monitor notes and relevant source changes — is
recorded in `FINAL-SETTINGS.md`. For a card-only handover, only the sections
above are required.
