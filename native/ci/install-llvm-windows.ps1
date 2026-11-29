# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Install a pinned upstream LLVM for the Windows x64 wheel and put it first on the job's
# PATH (#940).
#
# The windows-2025 image's MSVC STL refuses a Clang older than 22 (STL1000, "Unexpected
# compiler version"), and the LLVM preinstalled on that image is older. The build uses
# Clang with the GNU driver on the MSVC ABI (build-deps-windows.ps1), so it needs a Clang
# the STL accepts and that LLVM's libomp, which build-deps-windows.ps1 copies from the
# first clang on PATH. The release is the official installer, checked against the
# SHA-256 GitHub records for it. OpenBLAS stays one fixed target (Haswell, and Nehalem
# for the x86-64-v2 build), so the AVX-512 kernels newer Clang does not compile are
# never built. The Arm image's STL still accepts its own LLVM, which it keeps.
#
# Usage: native/ci/install-llvm-windows.ps1 -Prefix C:\llvm
param([Parameter(Mandatory = $true)][string]$Prefix)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$version = '22.1.8'
$sha256 = '16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c'
$name = "LLVM-$version-win64.exe"
$installer = Join-Path ([System.IO.Path]::GetTempPath()) $name
Invoke-WebRequest -Uri "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/$name" `
    -OutFile $installer -MaximumRetryCount 3 -RetryIntervalSec 10
$actual = (Get-FileHash $installer -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $sha256) { throw "$name has SHA-256 $actual, expected $sha256" }
# NSIS: silent, and the target directory last and unquoted.
$process = Start-Process -FilePath $installer -ArgumentList '/S', "/D=$Prefix" -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "the LLVM installer exited with $($process.ExitCode)" }
foreach ($file in 'bin\clang.exe', 'bin\clang++.exe', 'bin\libomp.dll', 'lib\libomp.lib') {
    if (-not (Test-Path (Join-Path $Prefix $file))) { throw "LLVM $version has no $file" }
}
& (Join-Path $Prefix 'bin\clang.exe') --version
Add-Content -Path $env:GITHUB_PATH -Value (Join-Path $Prefix 'bin')
