# Memory-safe training launcher for the poker table-state model.
# Refuses to start unless enough RAM is free, so the machine cannot freeze.
#
#   powershell -File poker\train_run.ps1                 # full 20-epoch run
#   powershell -File poker\train_run.ps1 -Batch 4        # more RAM/VRAM use
#   powershell -File poker\train_run.ps1 -DryRun         # just report memory

param(
    [int]$Epochs = 20,
    [int]$Batch = 2,
    [int]$Short = 640,
    [int]$Workers = 0,
    [double]$MemFloorGB = 4.0,   # refuse to start below this much free RAM
    [string]$Tag = "frcnn_r50",
    [switch]$DryRun
)

$free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
$big = Get-Process | Sort-Object WorkingSet64 -Descending |
       Select-Object -First 3 Name, @{n='GB'; e={ [math]::Round($_.WorkingSet64/1GB, 1) }}
Write-Host "free RAM: $free GB   top consumers: $(($big | ForEach-Object { "$($_.Name) $($_.GB)GB" }) -join ', ')"

if ($DryRun) { return }
if ($free -lt $MemFloorGB) {
    Write-Host "NOT starting: needs $MemFloorGB GB free, only $free GB. Close the memory hog and retry." -ForegroundColor Red
    Write-Host "   (a strata restart usually reclaims ~40 GB)"
    exit 1
}

$env:PYTORCH_HIP_ALLOC_CONF = "expandable_segments:True"
$log = Join-Path $PSScriptRoot "runs\train_$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
Write-Host "logging to $log" -ForegroundColor Green

py -3 (Join-Path $PSScriptRoot "train.py") --epochs $Epochs --batch $Batch --short $Short `
   --max-side ([int]($Short * 1.4)) --workers $Workers --gpu-frac 0.75 --mem-floor 3.0 `
   --lr 0.01 --tag $Tag *>&1 | Tee-Object -FilePath $log
