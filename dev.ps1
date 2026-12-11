# dev.ps1 - build the current checkout's GUI and open it for testing (like `npm run dev`).
# Starts stressbench-gui.exe, which asks for administrator rights (UAC) unless this terminal is elevated.
# Run it through dev.cmd (.ps1 files are blocked by the execution policy on some machines):
#   .\dev.cmd
#   .\dev.cmd -DevProfile
#   .\dev.cmd -Modules <dir with the PawnIO .bin files>
#   .\dev.cmd --plugin "C:\a b\x.dll"
# Note: GUI runs save to the real history DB (%LOCALAPPDATA%\Stressbench\stressbench.db)
# unless you untick "Save run to history".
[CmdletBinding(PositionalBinding = $false)]
param(
  [switch]$DevProfile,   # debug build (target\debug) instead of release
  [switch]$NoLaunch,     # build + copy modules, print exe and final argument string, do not start
  [string]$Modules = $env:STRESSBENCH_PAWNIO_MODULES,  # folder with PawnIO *.bin files (may be empty)
  [Parameter(ValueFromRemainingArguments = $true)] [string[]]$GuiArgs  # passed to stressbench-gui.exe
)
$ErrorActionPreference = 'Stop'

$profileDir = if ($DevProfile) { 'debug' } else { 'release' }
$exe = Join-Path $PSScriptRoot "target\$profileDir\stressbench-gui.exe"
$exeDir = Split-Path $exe

# cargo cannot overwrite a locked exe; an unreadable path means an elevated copy is running.
foreach ($p in Get-Process stressbench-gui -ErrorAction SilentlyContinue) {
  if ($null -eq $p.Path -or $p.Path -ieq $exe) {
    throw 'stressbench-gui is already running (this build, or an elevated copy whose path cannot be read, possibly the installed one); close it first.'
  }
}

# Validate -Modules before the (slow) build.
$dest = Join-Path $exeDir 'pawnio-modules'
$bins = @()
if ($Modules) {
  if (-not (Test-Path -LiteralPath $Modules -PathType Container)) { throw "-Modules directory not found: $Modules" }
  $bins = @(Get-ChildItem -LiteralPath $Modules -Filter *.bin -File)
  if ($bins.Count -eq 0) { throw "no *.bin module files in $Modules" }
}

$cargoArgs = @('build', '--manifest-path', (Join-Path $PSScriptRoot 'Cargo.toml'), '-p', 'gui', '--bin', 'stressbench-gui')
if (-not $DevProfile) { $cargoArgs += '--release' }
& cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { throw "cargo build failed (exit $LASTEXITCODE)" }

# An elevated (UAC) process may not inherit this shell's env, so copy next to the exe, where the GUI looks.
if ($bins.Count -gt 0) {
  New-Item -ItemType Directory -Force $dest | Out-Null
  Copy-Item -LiteralPath $bins.FullName -Destination $dest -Force
  $copying = Join-Path $Modules 'COPYING'
  if (Test-Path -LiteralPath $copying) { Copy-Item -LiteralPath $copying -Destination $dest -Force }
  Write-Host "Copied $($bins.Count) PawnIO module files to $dest"
} elseif (-not (Test-Path -LiteralPath $dest)) {
  Write-Warning 'no PawnIO modules: pass -Modules <dir> once (copied next to the exe); hardware telemetry will be limited'
}

# Quote per Windows CommandLineToArgv rules.
$quoted = foreach ($a in $GuiArgs) {
  if ($a -ne '' -and $a -notmatch '[\s"]') { $a; continue }
  $q = [regex]::Replace($a, '(\\*)"', { param($m) ('\' * (2 * $m.Groups[1].Length)) + '\"' })
  $q = [regex]::Replace($q, '(\\+)$', { param($m) '\' * (2 * $m.Groups[1].Length) })
  '"' + $q + '"'
}
$argLine = @($quoted) -join ' '

if ($NoLaunch) {
  Write-Host "exe: $exe"
  Write-Host "args: $argLine"
  return
}

$sp = @{ FilePath = $exe; WorkingDirectory = $exeDir }
if ($argLine) { $sp.ArgumentList = $argLine }
try { Start-Process @sp } catch { throw "launch cancelled or failed: $($_.Exception.Message)" }
Write-Host "Started $exe"
