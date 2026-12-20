# Dev-only: regenerates every .spv (and, for dxil = $true entries, a signed .dxil) in this folder from its .hlsl. The .spv files are committed; end users never run this.
# Usage (script execution may be disabled by policy): powershell -ExecutionPolicy Bypass -File crates/workloads-gpu/shaders/regen.ps1
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $here '..\..\..')
$dxc = if ($env:DXC) { $env:DXC } else { Join-Path $repo 'tools\dxc\bin\x64\dxc.exe' }
if (-not (Test-Path $dxc)) { Write-Error "dxc not found at $dxc (set `$env:DXC or put dxc in tools/dxc/bin/x64)"; exit 1 }
# Per shader: optional dxc profile (default cs_6_6), extra dxc args, capabilities/ops that must / must not appear in the disassembly.
$shaders = @(
    @{ name = 'fp32_logistic'; extra = @(); required = @(); forbidden = @() },
    @{ name = 'check_eq_u32'; extra = @(); required = @('OpAtomicIAdd', 'PushConstant'); forbidden = @(); dxil = $true },
    @{ name = 'fp16_logistic'; extra = @('-enable-16bit-types'); required = @('OpCapability Float16')
       forbidden = @('OpCapability Int16', 'StorageBuffer16BitAccess', 'OpCapability Float64') },
    @{ name = 'int_hash'; extra = @(); required = @(); forbidden = @('OpCapability Int64', 'OpCapability Float64') },
    @{ name = 'power_mix'; extra = @(); required = @()
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    @{ name = 'fill_hash'; extra = @(); required = @(); forbidden = @('OpCapability Int64', 'OpCapability Float64') },
    @{ name = 'vram_pattern'; extra = @(); required = @('OpAtomicIAdd')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    # gpu.bandwidth: the in-place stream kernel and its fill/check kernel.
    @{ name = 'bandwidth_stream'; extra = @(); required = @()
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    @{ name = 'bandwidth_check'; extra = @(); required = @('OpAtomicIAdd', 'PushConstant')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    @{ name = 'raster_vs'; profile = 'vs_6_6'; extra = @(); dxil = $true; required = @('PushConstant')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    # raster_ps.dxil is the UINT-render-target variant (uint4 output, -D RASTER_UINT_RT); raster_ps.spv is the UNORM one.
    @{ name = 'raster_ps'; profile = 'ps_6_6'; extra = @(); dxil = $true; dxil_extra = @('-D', 'RASTER_UINT_RT'); required = @('PushConstant')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    @{ name = 'rt_trace'; extra = @(); dxil = $true; required = @('OpCapability RayQueryKHR', 'PushConstant')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    # gpu.ray visible-mode display kernel (shaded primary hit + one shadow ray into an RGBA8 pixel buffer).
    @{ name = 'rt_display'; extra = @(); dxil = $true; required = @('OpCapability RayQueryKHR', 'PushConstant')
       forbidden = @('OpCapability Int64', 'OpCapability Float64', 'OpCapability Float16', 'OpCapability Int16') },
    # gpu.mixed (Direct3D 12 only): DXIL only, no SPIR-V variant. mixed_fill fills the texel buffer, mixed_vs / mixed_ps are
    # the vertex-pulling and the raster + inline-ray-query pixel shader (uint4 output for the R8G8B8A8_UINT XOR target).
    @{ name = 'mixed_fill'; extra = @(); dxil = $true; dxil_only = $true; required = @(); forbidden = @() },
    @{ name = 'mixed_vs'; profile = 'vs_6_6'; extra = @(); dxil = $true; dxil_only = $true; required = @(); forbidden = @() },
    @{ name = 'mixed_ps'; profile = 'ps_6_6'; extra = @(); dxil = $true; dxil_only = $true; required = @(); forbidden = @() }
)
foreach ($s in $shaders) {
    $name = $s.name
    $src = Join-Path $here "$name.hlsl"
    $out = Join-Path $here "$name.spv"
    $dis = Join-Path $env:TEMP "$name.spvasm"
    $prof = if ($s.profile) { $s.profile } else { 'cs_6_6' }
    if ($s.dxil_only) {
        $dout = Join-Path $here "$name.dxil"
        & $dxc -T $prof -E main -O3 @($s.extra) -Fo $dout $src
        if ($LASTEXITCODE -ne 0) { Write-Error "dxc (DXIL) failed for $name ($LASTEXITCODE)"; exit 1 }
        $b = [System.IO.File]::ReadAllBytes($dout)
        $magic = [System.Text.Encoding]::ASCII.GetString($b, 0, 4)
        $signed = $b.Length -ge 20 -and $magic -eq 'DXBC' -and (($b[4..19] | Where-Object { $_ -ne 0 }).Count -gt 0)
        Write-Host "${name}: DXIL signed: $signed"
        if (-not $signed) { Write-Error "$name.dxil is not a signed DXBC container"; exit 1 }
        Write-Host "wrote $dout"
        continue
    }
    & $dxc -spirv -T $prof -E main "-fspv-target-env=vulkan1.2" -O3 @($s.extra) -Fo $out -Fc $dis $src
    if ($LASTEXITCODE -ne 0) { Write-Error "dxc failed for $name ($LASTEXITCODE)"; exit 1 }
    $text = Get-Content $dis -Raw
    $ver = [regex]::Match($text, '(?m)^\s*;\s*Version:\s*(\S+)')
    Write-Host "${name}: SPIR-V version: $($ver.Groups[1].Value)"
    if ($ver.Groups[1].Value -ne '1.5') { Write-Error "expected SPIR-V version 1.5 for $name, got '$($ver.Groups[1].Value)'"; exit 1 }
    if ($name -eq 'fp32_logistic') {
        Write-Host "contains Fma: $($text -match 'Fma')"
        Write-Host "contains NoContraction: $($text -match 'NoContraction')"
    }
    foreach ($r in $s.required) {
        if (-not $text.Contains($r)) { Write-Error "$r missing from $name disassembly"; exit 1 }
        Write-Host "contains ${r}: True"
    }
    foreach ($f in $s.forbidden) {
        if ($text.Contains($f)) { Write-Error "$f must not appear in $name disassembly"; exit 1 }
        Write-Host "forbidden $f absent: True"
    }
    if ($s.dxil) {
        $dout = Join-Path $here "$name.dxil"
        $dx = if ($s.dxil_extra) { $s.dxil_extra } else { @() }
        & $dxc -T $prof -E main -O3 @($s.extra) @($dx) -Fo $dout $src
        if ($LASTEXITCODE -ne 0) { Write-Error "dxc (DXIL) failed for $name ($LASTEXITCODE)"; exit 1 }
        $b = [System.IO.File]::ReadAllBytes($dout)
        $magic = [System.Text.Encoding]::ASCII.GetString($b, 0, 4)
        $signed = $b.Length -ge 20 -and $magic -eq 'DXBC' -and (($b[4..19] | Where-Object { $_ -ne 0 }).Count -gt 0)
        Write-Host "${name}: DXIL signed: $signed"
        if (-not $signed) { Write-Error "$name.dxil is not a signed DXBC container"; exit 1 }
        Write-Host "wrote $dout"
    }
    Write-Host "wrote $out; disassembly at $dis"
}
