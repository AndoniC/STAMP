# Annotated video (GStreamer, panel on top) for every model in a folder: .onnx, .trt, .engine and .pth.
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File tools\make_videos.ps1 -Video media\video.mp4 [-Models models] [-Out models\videos] [-Filter "rfdetr_*.onnx"] [-PthPrecision fp16|fp32] [-Force]
# Output: <Out>\<model name>_<extension>.mp4 (+ .stats.json and .log). Existing videos are skipped unless -Force.
#   A .pth checkpoint does not fix its precision, so its video name carries it: <model name>_pth_fp16.mp4.
# -PthPrecision: precision of the .pth checkpoints (PyTorch). Default fp16, which needs an NVIDIA GPU; use fp32 on CPU.
#   A .pth runs at its training resolution.
# Python: $env:STAMP_PYTHON, else stamp_python\python.exe (env\windows\create_package.bat), else python in PATH.
param(
    [Parameter(Mandatory = $true)][string]$Video,
    [string]$Models = "models",
    [string]$Out = "models\videos",
    [string]$Filter = "*",
    [ValidateSet("fp16", "fp32")]
    [string]$PthPrecision = "fp16",
    [switch]$Force
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if ($env:STAMP_PYTHON) { $py = $env:STAMP_PYTHON }
elseif (Test-Path (Join-Path $root "stamp_python\python.exe")) { $py = Join-Path $root "stamp_python\python.exe" }
else { $py = "python" }
New-Item -ItemType Directory -Force $Out | Out-Null

$list = Get-ChildItem $Models -File |
    Where-Object { $_.Extension -in ".onnx", ".trt", ".engine", ".pth" -and $_.Name -like $Filter } | Sort-Object Name
foreach ($m in $list) {
    $ext = $m.Extension.TrimStart(".")
    $extra = @()
    if ($ext -eq "pth") {
        # PyTorch checkpoint: the precision is chosen at inference time.
        $name = "{0}_pth_{1}.mp4" -f $m.BaseName, $PthPrecision
        $extra = @("--precision", $PthPrecision)
    } else {
        $name = "{0}_{1}.mp4" -f $m.BaseName, $ext
    }
    $dst = Join-Path $Out $name
    if ((Test-Path $dst) -and -not $Force) { Write-Host "Exists, skipped: $name"; continue }
    Write-Host ("[{0:HH:mm:ss}] {1} -> {2}" -f (Get-Date), $m.Name, $name)
    & $py tools\video_poly.py $m.FullName $Video $dst --info top @extra *> "$dst.log"
    Write-Host ("[{0:HH:mm:ss}]   exit code {1}" -f (Get-Date), $LASTEXITCODE)
}
