# Dev-only: regenerates fp32_logistic.spv from fp32_logistic.hlsl. The .spv is committed; end users never run this.
# Usage (script execution may be disabled by policy): powershell -ExecutionPolicy Bypass -File crates/workloads-gpu/shaders/regen.ps1
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $here '..\..\..')
$dxc = if ($env:DXC) { $env:DXC } else { Join-Path $repo 'tools\dxc\bin\x64\dxc.exe' }
if (-not (Test-Path $dxc)) { Write-Error "dxc not found at $dxc (set `$env:DXC or put dxc in tools/dxc/bin/x64)"; exit 1 }
$src = Join-Path $here 'fp32_logistic.hlsl'
$out = Join-Path $here 'fp32_logistic.spv'
$dis = Join-Path $env:TEMP 'fp32_logistic.spvasm'
& $dxc -spirv -T cs_6_6 -E main "-fspv-target-env=vulkan1.2" -O3 -Fo $out -Fc $dis $src
if ($LASTEXITCODE -ne 0) { Write-Error "dxc failed ($LASTEXITCODE)"; exit 1 }
$text = Get-Content $dis -Raw
$ver = [regex]::Match($text, '(?m)^\s*;\s*Version:\s*(\S+)')
Write-Host "SPIR-V version: $($ver.Groups[1].Value)"
Write-Host "contains Fma: $($text -match 'Fma')"
Write-Host "contains NoContraction: $($text -match 'NoContraction')"
if ($ver.Groups[1].Value -ne '1.5') { Write-Error "expected SPIR-V version 1.5, got '$($ver.Groups[1].Value)'"; exit 1 }
Write-Host "wrote $out; disassembly at $dis"
