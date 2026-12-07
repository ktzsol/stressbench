# Builds the Stressbench portable zip and the Inno Setup 7 installer.
#   powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1 [-ModulesZip <path>] [-SkipBuild] [-SkipInstaller]
# Outputs: target\packaging\out\Stressbench-<ver>-portable-x64.zip and ...-setup-x64.exe (-PawnIOTest builds go to target\packaging\out-test\)
# ASCII only on purpose (Windows PowerShell 5.1 reads scripts in the ANSI code page).
param(
  [string]$Version,
  [string]$ModulesZip,
  [string]$Iscc,
  [switch]$SkipInstaller,
  [switch]$SkipBuild,
  [switch]$PawnIOTest,            # installer test build: forces the PawnIO task, never runs PawnIO_setup.exe
  [string]$PawnIOSha256Override   # test-only (needs -PawnIOTest): wrong hash to exercise the failure path
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# ---- pins (single source of truth; passed to ISCC as defines) ----
$ModulesUrl    = 'https://github.com/namazso/PawnIO.Modules/releases/download/0.2.12/release_0_2_12.zip'
$ModulesSha256 = '09698897ce19b92f1043a2e322cfcf0b1fe823e0b576971b178a65244fb0af9d'
$PawnIOUrl     = 'https://github.com/namazso/PawnIO.Setup/releases/download/2.2.0/PawnIO_setup.exe'
$PawnIOSha256  = '1f519a22e47187f70a1379a48ca604981c4fcf694f4e65b734aaa74a9fba3032'
$WantedModules = @('AMDFamily17.bin', 'IntelMSR.bin', 'SmbusPIIX4.bin', 'SmbusI801.bin', 'RyzenSMU.bin')

if ($PawnIOSha256Override -and -not $PawnIOTest) { throw '-PawnIOSha256Override is only valid together with -PawnIOTest' }
if ($PawnIOSha256Override -and $PawnIOSha256Override -notmatch '^[0-9a-fA-F]{64}$') { throw '-PawnIOSha256Override must be 64 hex digits' }

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$work = Join-Path $root 'target\packaging'
$cache = Join-Path $work 'cache'
$stageRoot = Join-Path $work 'stage'
$stage = Join-Path $stageRoot 'Stressbench'
$outDir = 'out'
if ($PawnIOTest) { $outDir = 'out-test' }
$out = Join-Path $work $outDir
foreach ($d in @($cache, $out)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

function Get-Sha256([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }

# Download to the cache unless the cached file already has the pinned hash; a mismatching download is deleted.
function Get-PinnedDownload([string]$Url, [string]$Sha256, [string]$Name) {
  $dest = Join-Path $cache $Name
  if ((Test-Path -LiteralPath $dest) -and ((Get-Sha256 $dest) -eq $Sha256.ToLowerInvariant())) { return $dest }
  Write-Host "downloading $Url"
  Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $dest
  $got = Get-Sha256 $dest
  if ($got -ne $Sha256.ToLowerInvariant()) {
    Remove-Item -LiteralPath $dest -Force
    throw "SHA-256 mismatch for $Name downloaded from ${Url}: expected $Sha256, got $got"
  }
  return $dest
}

function Invoke-Native([string]$What, [scriptblock]$Cmd) {
  & $Cmd
  if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

# a. version
if (-not $Version) {
  $toml = Get-Content -LiteralPath (Join-Path $root 'Cargo.toml') -Raw
  $m = [regex]::Match($toml, '(?ms)^\[workspace\.package\]\s*(?<body>.*?)(?=^\[|\z)')
  if (-not $m.Success) { throw 'no [workspace.package] section in Cargo.toml' }
  $v = [regex]::Match($m.Groups['body'].Value, '(?m)^\s*version\s*=\s*"(?<v>[^"]+)"')
  if (-not $v.Success) { throw 'no version in [workspace.package]' }
  $Version = $v.Groups['v'].Value
}
Write-Host "Stressbench version $Version"

# b. release build
if (-not (Get-Command cargo-about -ErrorAction SilentlyContinue)) { throw 'cargo-about not found (cargo install --locked --features cli cargo-about)' }
Push-Location $root
try {
  if (-not $SkipBuild) {
    Invoke-Native 'cargo build (stressbench)' { cargo build --release --locked -p cli --bin stressbench }
    Invoke-Native 'cargo build (stressbench-gui)' { cargo build --release --locked -p gui --bin stressbench-gui }
  }
} finally { Pop-Location }
foreach ($e in @('stressbench.exe', 'stressbench-gui.exe')) {
  if (-not (Test-Path -LiteralPath (Join-Path $root "target\release\$e"))) { throw "missing target\release\$e (build first or drop -SkipBuild)" }
}

# c. PawnIO modules (hash-checked; a user-supplied zip is never deleted)
if ($ModulesZip) {
  $mz = (Resolve-Path -LiteralPath $ModulesZip).Path
  $got = Get-Sha256 $mz
  if ($got -ne $ModulesSha256) { throw "SHA-256 mismatch for modules zip ${mz}: expected $ModulesSha256, got $got" }
} else {
  $mz = Get-PinnedDownload $ModulesUrl $ModulesSha256 'release_0_2_12.zip'
}
$modTmp = Join-Path $work 'modules-extract'
if (Test-Path -LiteralPath $modTmp) { Remove-Item -LiteralPath $modTmp -Recurse -Force }
New-Item -ItemType Directory -Force -Path $modTmp | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($mz, $modTmp)
$found = @{}
foreach ($n in ($WantedModules + 'COPYING')) {
  $hit = Get-ChildItem -LiteralPath $modTmp -Recurse -File | Where-Object { $_.Name -eq $n } | Select-Object -First 1
  if ($hit) { $found[$n] = $hit.FullName }
}
$missing = @($WantedModules + 'COPYING' | Where-Object { -not $found.ContainsKey($_) })
if ($missing.Count -gt 0) { throw ('modules zip is missing: ' + ($missing -join ', ')) }

# d. prove the PawnIO URL+hash pair compiled into the installer (the setup itself is never staged or shipped)
$null = Get-PinnedDownload $PawnIOUrl $PawnIOSha256 'PawnIO_setup.exe'

# e. stage
if (Test-Path -LiteralPath $stageRoot) { Remove-Item -LiteralPath $stageRoot -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'pawnio-modules') | Out-Null
Copy-Item -LiteralPath (Join-Path $root 'target\release\stressbench.exe') -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'target\release\stressbench-gui.exe') -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination (Join-Path $stage 'LICENSE.txt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'THIRD-PARTY-NOTICES.txt') -Destination $stage
Push-Location $root
try {
  Invoke-Native 'cargo about' {
    cargo about generate --locked --workspace --fail -c packaging/about.toml -o (Join-Path $stage 'THIRD-PARTY-RUST.txt') packaging/about.hbs
  }
} finally { Pop-Location }
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.txt') -Destination $stage
foreach ($n in $WantedModules) { Copy-Item -LiteralPath $found[$n] -Destination (Join-Path $stage "pawnio-modules\$n") }
Copy-Item -LiteralPath $found['COPYING'] -Destination (Join-Path $stage 'pawnio-modules\COPYING.txt')

# f. portable zip (forward-slash entry names, top folder Stressbench/)
$zip = Join-Path $out "Stressbench-$Version-portable-x64.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
$za = [System.IO.Compression.ZipFile]::Open($zip, 'Create')
try {
  $prefixLen = $stageRoot.TrimEnd('\').Length + 1
  foreach ($f in (Get-ChildItem -LiteralPath $stage -Recurse -File)) {
    $entry = $f.FullName.Substring($prefixLen).Replace('\', '/')
    $null = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($za, $f.FullName, $entry, [System.IO.Compression.CompressionLevel]::Optimal)
  }
} finally { $za.Dispose() }

$results = @($zip)

# g. installer
if (-not $SkipInstaller) {
  if (-not $Iscc) {
    $cands = @(
      (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 7\ISCC.exe'),
      (Join-Path $env:ProgramFiles 'Inno Setup 7\ISCC.exe')
    )
    $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if ($pf86) { $cands += (Join-Path $pf86 'Inno Setup 7\ISCC.exe') }
    $Iscc = $cands | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $Iscc) {
      $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
      if ($cmd) { $Iscc = $cmd.Source }
    }
  }
  if (-not $Iscc) { throw 'Inno Setup 7 not found (winget install JRSoftware.InnoSetup.7) or pass -SkipInstaller' }
  $iscArgs = @('/Q', "/DAppVersion=$Version", "/DStageDir=$stage", "/DRepoRoot=$root", "/DPawnIOUrl=$PawnIOUrl")
  if ($PawnIOSha256Override) { $iscArgs += "/DPawnIOSha256=$PawnIOSha256Override" } else { $iscArgs += "/DPawnIOSha256=$PawnIOSha256" }
  if ($PawnIOTest) { $iscArgs += '/DPawnIOTest=1' }
  $iscArgs += "/O$out"
  $iscArgs += (Join-Path $PSScriptRoot 'stressbench.iss')
  Invoke-Native 'ISCC' { & $Iscc @iscArgs }
  $suffix = ''
  if ($PawnIOTest) { $suffix = '-pawniotest' }
  $setup = Join-Path $out "Stressbench-$Version-setup-x64$suffix.exe"
  if (-not (Test-Path -LiteralPath $setup)) { throw "ISCC did not produce $setup" }
  $results += $setup
}

# h. report
foreach ($r in $results) { Write-Host ("{0}  {1}" -f (Get-Sha256 $r), $r) }
