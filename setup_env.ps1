<#
Creates .venv (Python 3.12), installs PyTorch and requirements.txt, then runs scripts\verify_env.py.

  .\setup_env.ps1               pick the PyTorch build from the NVIDIA GPU that nvidia-smi reports
  .\setup_env.ps1 -Torch cu126  force a build: cpu, cu126, cu130 or cu132

How -Torch auto chooses:
  no NVIDIA GPU / no nvidia-smi                                  -> cpu
  compute capability below 7.5 (GTX 9xx/10xx, Titan V) or driver below 580 -> cu126
  anything newer (RTX 20xx and later)                            -> cu132
CUDA 13 builds dropped GPUs older than compute capability 7.5 and need driver 580 or newer.
Running it again with a different build swaps PyTorch in place; the other packages stay.
#>
param(
    [ValidateSet("auto", "cpu", "cu126", "cu130", "cu132")]
    [string]$Torch = "auto"
)

function Invoke-Checked {
    $cmd = $args[0]
    $rest = @($args | Select-Object -Skip 1)  # @() keeps a single argument from being split into characters
    & $cmd @rest
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: $args" }
}

if ($Torch -eq "auto") {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        Write-Host "nvidia-smi not found: no NVIDIA GPU or driver on this machine."
        $Torch = "cpu"
    } else {
        $line = & nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | Select-Object -First 1
        if ($LASTEXITCODE -ne 0 -or -not $line) {
            throw "nvidia-smi could not report the GPU. Update the NVIDIA driver, or pass -Torch cpu/cu126/cu132."
        }
        $name, $cap, $driver = $line.Split(",") | ForEach-Object { $_.Trim() }
        $capValue = [double]::Parse($cap, [Globalization.CultureInfo]::InvariantCulture)
        $driverMajor = [int]$driver.Split(".")[0]
        Write-Host "Found $name (compute capability $cap, driver $driver)."
        $Torch = if ($capValue -lt 7.5 -or $driverMajor -lt 580) { "cu126" } else { "cu132" }
    }
}
Write-Host "PyTorch build: $Torch"

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-Checked py -3.12 -m venv (Join-Path $PSScriptRoot ".venv")
    } else {
        Invoke-Checked python -m venv (Join-Path $PSScriptRoot ".venv")
    }
}
Invoke-Checked $py -m pip install --upgrade pip

# pip treats any installed torch as satisfying "torch", so a different build must be removed first.
$installed = & $py -c "import importlib.util as u, importlib.metadata as m; print(m.version('torch') if u.find_spec('torch') else '')"
if ($installed -and $installed -notlike "*+$Torch") {
    Write-Host "Replacing torch $installed with the $Torch build."
    Invoke-Checked $py -m pip uninstall -y torch
}
Invoke-Checked $py -m pip install torch --index-url "https://download.pytorch.org/whl/$Torch"
Invoke-Checked $py -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")

Invoke-Checked $py (Join-Path $PSScriptRoot "scripts\verify_env.py")
