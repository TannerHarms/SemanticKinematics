# Dev environment bootstrap for SemanticKinematics on Windows.
#
# Creates the venv OUTSIDE OneDrive (OneDrive sync on site-packages causes
# file-lock pip failures and permanent churn), installs torch first so the
# CUDA/CPU choice is explicit, installs this package editable, and finally
# overrides the git-pinned lgr with the local checkout, editable. The
# override must come LAST: pip force-reinstalls direct-URL requirements, so
# an editable lgr installed earlier gets clobbered by the pin.
#
# Re-run after any pyproject.toml change. Safe to re-run any time.

param(
    [string]$VenvDir = "$env:LOCALAPPDATA\venvs\semkin",
    [ValidateSet("cu126", "cpu")]
    [string]$Torch = "cu126",
    [string]$LgrPath = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not (Test-Path "$VenvDir\Scripts\python.exe")) {
    Write-Host "Creating venv at $VenvDir"
    py -3.12 -m venv $VenvDir
}
$python = "$VenvDir\Scripts\python.exe"

& $python -m pip install --upgrade pip
& $python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
& $python -m pip install -e "$repo[dev,sam]"
& $python -m pip install -e $LgrPath --no-deps

& $python -c "import torch, lgr, semantic_kinematics; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| lgr + semantic_kinematics OK')"
Write-Host "Done. Interpreter: $python"
