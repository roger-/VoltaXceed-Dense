<#
.SYNOPSIS
  VoltaXceed-Dense (`vxd`) Windows x64 Installer (sm_70 Volta / sm_75 Turing / sm_80-86 Ampere)
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/VoltaXceed-Dense/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\VoltaXceed",
  [string]$Repo = "wjsghk7664/VoltaXceed-Dense",
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "VoltaXceed-Dense requires 64-bit Windows (x64)."
}

$ApiUrl = if ($Version -eq "latest") {
  "https://api.github.com/repos/$Repo/releases/latest"
} else {
  "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

Write-Host "[vxd] Resolving release metadata ($Version) from $Repo..."
$Headers = @{
  "Accept"     = "application/vnd.github+json"
  "User-Agent" = "VoltaXceed-Dense-Installer"
}
$Release = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers -UseBasicParsing
$Tag = $Release.tag_name
if (-not $Tag) {
  throw "Could not resolve release tag from $ApiUrl"
}

$Assets = @($Release.assets)
$WinAsset = $Assets | Where-Object { $_.name -match '(?i)(win64|windows.*x64|win.*x86_64).*\.zip$' } | Select-Object -First 1
if (-not $WinAsset) {
  $WinAsset = $Assets | Where-Object { $_.name -match '(?i)^vxd.*win.*\.exe$' } | Select-Object -First 1
}

if (-not $WinAsset) {
  $AvailNames = ($Assets | ForEach-Object { $_.name }) -join ", "
  if (-not $AvailNames) { $AvailNames = "none" }
  Write-Error (
    "VoltaXceed-Dense release $Tag ($Repo) does not publish a prebuilt Windows x64 binary yet.`n" +
    "Available release assets: $AvailNames`n" +
    "To build natively on Windows with Visual Studio 2022 + CUDA 12.x:`n" +
    "  git clone https://github.com/$Repo.git`n" +
    "  cd VoltaXceed-Dense`n" +
    "  cmake -S . -B build -G Ninja -DVXD_CUDA=ON -DVXD_CUDA_ARCH=70-real`n" +
    "  cmake --build build --target vxd`n" +
    "Or inspect releases at: https://github.com/$Repo/releases/tag/$Tag"
  )
  exit 1
}

$ShaAsset = $Assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1
if (-not $ShaAsset) {
  throw "Release $Tag is missing SHA256SUMS.txt; refusing unverified download."
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vxd-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $AssetName = $WinAsset.name
  $AssetPath = Join-Path $TmpDir $AssetName
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "[vxd] Downloading $AssetName ($Tag) from $Repo..."
  Invoke-WebRequest -Uri $WinAsset.browser_download_url -OutFile $AssetPath -UseBasicParsing
  Invoke-WebRequest -Uri $ShaAsset.browser_download_url -OutFile $SumPath -UseBasicParsing

  $Expected = $null
  foreach ($line in Get-Content -Path $SumPath) {
    $trim = $line.Trim()
    if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(\./)?(.+)$') {
      if ($Matches[3].Trim() -eq $AssetName) {
        $Expected = $Matches[1].ToLowerInvariant()
        break
      }
    }
  }
  if (-not $Expected) {
    throw "Could not find $AssetName checksum in SHA256SUMS.txt"
  }

  $Actual = (Get-FileHash -Path $AssetPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $AssetName! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vxd] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "vxd.exe"
  if ($AssetName -match '(?i)\.zip$') {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $AssetPath -DestinationPath $ExtractDir -Force
    $FoundExe = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vxd.exe" -File | Select-Object -First 1
    if (-not $FoundExe) {
      throw "Archive $AssetName did not contain vxd.exe"
    }
    Copy-Item -Path $FoundExe.FullName -Destination $DestExe -Force
  } else {
    Copy-Item -Path $AssetPath -Destination $DestExe -Force
  }
  Write-Host "[vxd] Installed $Tag to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $InstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$InstallDir"
      Write-Host "[vxd] Added $InstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  vxd probe"
  Write-Host "  vxd pull hf:karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw"
  Write-Host "  vxd serve"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
