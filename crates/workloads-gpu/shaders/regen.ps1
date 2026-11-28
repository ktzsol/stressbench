# Dev-only: regenerates every .spv in this folder from its .hlsl. The .spv files are committed; end users never run this.
# Usage (script execution may be disabled by policy): powershell -ExecutionPolicy Bypass -File crates/workloads-gpu/shaders/regen.ps1
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $here '..\..\..')
$dxc = if ($env:DXC) { $env:DXC } else { Join-Path $repo 'tools\dxc\bin\x64\dxc.exe' }
if (-not (Test-Path $dxc)) { Write-Error "dxc not found at $dxc (set `$env:DXC or put dxc in tools/dxc/bin/x64)"; exit 1 }
foreach ($name in @('fp32_logistic', 'check_eq_u32')) {
    $src = Join-Path $here "$name.hlsl"
    $out = Join-Path $here "$name.spv"
    $dis = Join-Path $env:TEMP "$name.spvasm"
    & $dxc -spirv -T cs_6_6 -E main "-fspv-target-env=vulkan1.2" -O3 -Fo $out -Fc $dis $src
    if ($LASTEXITCODE -ne 0) { Write-Error "dxc failed for $name ($LASTEXITCODE)"; exit 1 }
    $text = Get-Content $dis -Raw
    $ver = [regex]::Match($text, '(?m)^\s*;\s*Version:\s*(\S+)')
    Write-Host "${name}: SPIR-V version: $($ver.Groups[1].Value)"
    if ($ver.Groups[1].Value -ne '1.5') { Write-Error "expected SPIR-V version 1.5 for $name, got '$($ver.Groups[1].Value)'"; exit 1 }
    if ($name -eq 'fp32_logistic') {
        Write-Host "contains Fma: $($text -match 'Fma')"
        Write-Host "contains NoContraction: $($text -match 'NoContraction')"
    }
    if ($name -eq 'check_eq_u32') {
        if ($text -notmatch 'OpAtomicIAdd') { Write-Error "OpAtomicIAdd missing from $name disassembly"; exit 1 }
        Write-Host "contains OpAtomicIAdd: True"
    }
    Write-Host "wrote $out; disassembly at $dis"
}
