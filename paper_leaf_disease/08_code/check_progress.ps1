# check_progress.ps1 - LIVE monitor: what is running, how far it is, and the expected schedule.
# Read-only. Started by check_progress.bat (double-click that one). Refreshes every $Interval seconds;
# close the window or press Ctrl+C to stop watching (the run itself is NOT affected).
# One-off snapshot instead:  powershell -File check_progress.ps1 -Once
param([int]$Interval = 30, [switch]$Once)
$ErrorActionPreference = 'SilentlyContinue'
$P = 'C:\Users\AUC\Documents\Kamal\codeAgri'
Set-Location $P

function Rows($f) { if (Test-Path $f) { (Get-Content $f | Measure-Object -Line).Lines - 1 } else { 0 } }
function LastRow($f) { if (Test-Path $f) { $c = Import-Csv $f; if ($c) { $c[-1] } } }
function Ago($t) { '{0:N0} min ago' -f ((Get-Date) - $t).TotalMinutes }
function Hm($h) { if ($h -lt 1) { '{0:N0} min' -f ($h * 60) } else { '{0:N1} h' -f $h } }

# ---- plan: order, display name, typical hours ------------------------------------------
$plan = @(
  @{ key = 'Paper2_R9_manifest_and_duplicate_audit';      name = 'R9  manifest + duplicate audit (CPU)';     est = 1.0 },
  @{ key = 'Paper2_R10_A_rerun_nested_ladder_leakage';    name = 'R10 A rerun, nested, ladder, leakage';      est = 4.0 },
  @{ key = 'Paper2_R3_frozen_control_lab';                name = 'R3  frozen ConvNeXt on rice + apple (GPU)'; est = 7.0 },
  @{ key = 'Paper2_R11_confirmatory_PlantPathology2020';  name = 'R11 confirmatory Plant Pathology (GPU)';    est = 5.0 },
  @{ key = 'Paper2_R12_statistics_tables_figures';        name = 'R12 statistics, tables, figures (CPU)';     est = 0.2 }
)

# ---- progress inside each notebook (0..1) and what it is doing right now ---------------
function Progress($key) {
  switch -Wildcard ($key) {
    '*R9*'  { $n = (Get-ChildItem outputs_r9\manifest_*.csv | Where-Object Name -ne 'manifest_summary.csv').Count
              $s = (Get-ChildItem outputs_r9\sheets\*.png).Count
              $f = [math]::Min(1, 0.6 * $n / 5 + $(if (Test-Path outputs_r9\dup_threshold_sweep.csv) { 0.2 } else { 0 }) + $(if ($s -gt 0) { 0.15 } else { 0 }))
              return @($f, "manifests $n/5, contact sheets $s") }
    '*R10*' { $ft = (Get-ChildItem outputs_r10\feat\*.npy).Count; $r = Rows 'outputs_r10\results_per_fold.csv'
              $lr = LastRow 'outputs_r10\results_per_fold.csv'
              $now = if ($lr) { "last fitted: $($lr.run) / $($lr.dataset) seed $($lr.seed) fold $($lr.fold)" } elseif ($ft -lt 25) { 'extracting features (GPU)' } else { 'starting the heads' }
              return @((0.25 * $ft / 25 + 0.75 * $r / 405), "features $ft/25, folds $r/405; $now") }
    '*R3_*' { $r = Rows 'outputs_r3b_frozen\results_per_fold.csv'; $lr = LastRow 'outputs_r3b_frozen\results_per_fold.csv'
              $now = if ($lr) { "last finished: $($lr.dataset) seed $($lr.seed) fold $($lr.fold) ($([math]::Round([double]$lr.train_seconds/60)) min)" } else { '' }
              return @(([math]::Max(0, $r - 10) / 30), "folds $r/40 (10 were done before); $now") }
    '*R11*' { $r = Rows 'outputs_r11\results_per_fold.csv'; $lr = LastRow 'outputs_r11\results_per_fold.csv'
              $now = if ($lr) { "last finished: $($lr.run) seed $($lr.seed) fold $($lr.fold)" } elseif (Test-Path outputs_r11\folds_pp2020.csv) { 'folds built, extracting / training' } else { 'downloading / preparing images' }
              return @(($r / 40), "folds $r/40; $now") }
    default { $n = (Get-ChildItem outputs_r12 -File).Count; return @([math]::Min(1, $n / 15), "$n output files") }
  }
}

function Show-Status {
# ---- status of each notebook from the overnight log -----------------------------------
$log = Get-ChildItem logs\overnight_*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$lines = if ($log) { Get-Content $log.FullName } else { @() }
function StampOf($l) { if ($l -match '^\[(\d{4}-\d\d-\d\d)_(\d\d:\d\d:\d\d)\]') { [datetime]"$($matches[1]) $($matches[2])" } }

$alive = [bool](Get-Process python -ErrorAction SilentlyContinue)
$t = Get-Date; $rows = @()
foreach ($s in $plan) {
  $st = 'waiting'; $start = $null; $end = $null
  foreach ($l in $lines) {
    if ($l -match "START $($s.key)")  { $st = 'running'; $start = StampOf $l }
    if ($l -match "OK\s+$($s.key)")   { $st = 'done';    $end = StampOf $l }
    if ($l -match "FAILED $($s.key)") { $st = 'FAILED';  $end = StampOf $l }
    if ($l -match "$($s.key).*not found") { $st = 'MISSING' }
    if ($s.key -like '*R9*' -and $l -match 'R9 already finished') { $st = 'done (earlier)' }
    if ($s.key -like '*R11*' -and $l -match 'R11 SKIPPED') { $st = 'SKIPPED (no prereg)' }
  }
  if ($st -eq 'running' -and -not $alive) { $st = 'STOPPED?' }
  $pg = Progress $s.key
  $rows += [pscustomobject]@{ s = $s; status = $st; start = $start; end = $end; frac = [double]$pg[0]; info = $pg[1] }
}

# ---- report --------------------------------------------------------------------------
Write-Host ''
Write-Host ("Paper 2 revision run   -   {0:ddd dd MMM HH:mm}" -f $t) -ForegroundColor Cyan
if ($log) { Write-Host "log: $($log.Name)" } else { Write-Host 'No overnight log yet - has run_revision_overnight.bat been started?' -ForegroundColor Yellow }
Write-Host ''

$cursor = $t
foreach ($r in $rows) {
  $s = $r.s; $col = 'Gray'; $when = ''
  switch -Wildcard ($r.status) {
    'done*'   { $col = 'Green';  $when = if ($r.end) { "finished {0:HH:mm}" -f $r.end } else { '' } }
    'running' { $col = 'Yellow'
                $el = ($t - $r.start).TotalHours
                $left = if ($r.frac -gt 0.05) { $el * (1 - $r.frac) / $r.frac } else { [math]::Max(0.1, $s.est - $el) }
                $cursor = $t.AddHours($left)
                $when = "started {0:HH:mm}, running {1}, about {2} left -> ~{3:HH:mm}" -f $r.start, (Hm $el), (Hm $left), $cursor }
    'waiting' { $st = $cursor; $cursor = $cursor.AddHours($s.est)
                $when = "expected {0:ddd HH:mm} -> {1:HH:mm}  (~{2})" -f $st, $cursor, (Hm $s.est) }
    default   { $col = 'Red'; $when = 'see logs folder' }
  }
  Write-Host ('{0,-44} {1,-20} {2}' -f $s.name, $r.status.ToUpper(), $when) -ForegroundColor $col
  if ($r.status -eq 'running' -or $r.status -eq 'STOPPED?') { Write-Host ('      {0:P0} done - {1}' -f $r.frac, $r.info) -ForegroundColor $col }
}
if (-not (Test-Path outputs_r11\preregistration.json)) { Write-Host '  ! outputs_r11\preregistration.json missing - run sections 0-1 of R11 by hand or R11 will be skipped' -ForegroundColor Red }
Write-Host ''
Write-Host ("Everything expected to finish around {0:ddd dd MMM HH:mm}" -f $cursor) -ForegroundColor Cyan
Write-Host '(estimates; the running step is re-estimated from its own progress each time you check)'

Write-Host ''
Write-Host 'Is it alive?' -ForegroundColor Cyan
$p = Get-Process python -ErrorAction SilentlyContinue
if ($p) { '  {0} python process(es), RAM {1:N1} GB' -f $p.Count, (($p | Measure-Object WorkingSet64 -Sum).Sum / 1GB) }
else { '  no python running - the job has finished or stopped' }
$newest = @(Get-ChildItem outputs_r9, outputs_r10, outputs_r3b_frozen, outputs_r11, outputs_r12 -File) +
          @(Get-ChildItem outputs_r10\feat, outputs_r3b_frozen\predictions, outputs_r11\predictions -File) |
          Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($newest) { '  newest result file: {0} ({1})' -f $newest.Name, (Ago $newest.LastWriteTime) }
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
if (-not $smi) { $smi = @('C:\Windows\System32\nvidia-smi.exe', 'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe') | Where-Object { Test-Path $_ } | Select-Object -First 1 }
if ($smi) {
  & $smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader |
    ForEach-Object { '  GPU: ' + $_ + '   (use, memory, temperature)' }
}
Write-Host ''
Write-Host 'Low GPU use is normal for R9 and the R10 heads (CPU). If the newest file is hours old and python is not'
Write-Host 'running, open the newest file in the logs folder: the error is at the end.'
}

$host.UI.RawUI.WindowTitle = 'Paper 2 revision - live monitor'
while ($true) {
  if (-not $Once) { Clear-Host }
  Show-Status | ForEach-Object { Write-Host $_ }   # Write-Host keeps everything in order
  if ($Once) { break }
  Write-Host ''
  for ($i = $Interval; $i -gt 0; $i--) {
    Write-Host ("`rLive - refreshing in {0,3} s  (Ctrl+C or close the window to stop watching; the run keeps going)" -f $i) -NoNewline -ForegroundColor DarkGray
    Start-Sleep -Seconds 1
  }
}
