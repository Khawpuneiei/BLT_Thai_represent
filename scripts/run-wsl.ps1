param(
    [ValidateSet("preflight", "prepare", "smoke", "run", "resume", "status", "report", "review")]
    [string]$Action = "status",
    [string]$Run = "pilot-001",
    [string[]]$Models = @("qwen", "blt", "bolmo"),
    [string]$ReviewFile = ""
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$linuxRepo = (wsl.exe --distribution Ubuntu-24.04 --exec wslpath -a $repo).Trim()
if ($LASTEXITCODE -ne 0) { throw "Unable to resolve repository path" }
$arguments = @("-m", "blt_thai", $Action, "--run", $Run)
if ($Action -in @("smoke", "run", "resume", "review")) {
    $arguments += @("--models") + $Models
}
if ($ReviewFile) {
    $linuxReview = (wsl.exe --distribution Ubuntu-24.04 --exec wslpath -a $ReviewFile).Trim()
    $arguments += @("--review-file", $linuxReview)
}
& wsl.exe --distribution Ubuntu-24.04 --cd $linuxRepo --exec env PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/root/.venvs/blt-thai/lib/python3.12/site-packages/nvidia/cuda_runtime /root/.venvs/blt-thai/bin/python @arguments
exit $LASTEXITCODE
