# Build the ignis kernel leaf (CMake + Ninja + nvcc), for the CUDA architectures
# kernel/CMakeLists.txt reads from IGNIS_CUDA_ARCHITECTURES: unset, 120a alone
# (GitHub #456; docs/user/contributing/building.md).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File kernel/build.ps1
#
# Plain PowerShell, no developer prompt needed: imports the MSVC env itself,
# unless the shell already has one (cl.exe on PATH), which it then uses as is.
# Pattern: ninfer's configure-ninja.ps1 / build-ninja.ps1 (proven on this
# machine, see NINFER_WINDOWS_BUILD_NOTES.md sections 10 and 12-14).

$ErrorActionPreference = "Stop"
$Kernel = Split-Path -Parent $MyInvocation.MyCommand.Path
# Optional -BuildDir override (default: the canonical kernel/build, which
# crates/*/build.rs link). A second build dir lets a parallel workstream
# verify new .cu files without contending on the canonical build.
$BuildDir = if ($args -and $args[0] -and ($args[0] -notlike '-*')) { $args[0] } else { "build" }
$BuildPath = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $Kernel $BuildDir }
# -Test also runs the leaf's op-test executable through CTest. These are GPU
# tests and they FAIL (never skip) when the GPU is busy or a kernel errors
# (ADR 0006), so run them on a free GPU: stop the reference runner first.
$RunTests = $args -contains '-Test'
# -ArchivesOnly builds just the two archives the Rust link uses (ignis_kernel,
# ignis_vendor) and none of the CTest executables: crates/artifact/build.rs
# passes it, so a cargo build does not compile kernel/tests/ (GitHub #460).
# A hand run and -Test build everything; -Test wins over -ArchivesOnly.
$ArchivesOnly = ($args -contains '-ArchivesOnly') -and -not $RunTests

function Import-Vcvars {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { Write-Error "vswhere not found at $vswhere"; exit 2 }
    $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $install) { Write-Error "no VS instance with C++ tools found"; exit 2 }
    $vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
    foreach ($line in (cmd /c "`"$vcvars`" >nul && set")) {
        if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path ("Env:" + $Matches[1]) -Value $Matches[2] }
    }
    Write-Host "[ignis-kernel] imported MSVC env from $vcvars"
}

# The MSVC environment imported below, and the ninja directory put on PATH,
# stay this script's own: a caller that runs it in its session, as
# scripts/gpu-profile.ps1 does, gets its environment back as it was, whatever
# the exit. VCINSTALLDIR and VSCMD_ARG_TGT_ARCH are in the build fingerprints
# of the C dependencies (onig_sys, esaxx-rs, ring), so a cargo run after this
# one would otherwise rebuild them and everything above them (GitHub #893).
$CallerEnv = [Environment]::GetEnvironmentVariables()
try {
    # An existing developer environment already supplies cl, LIB and INCLUDE;
    # it need not have a Visual Studio instance registered with vswhere.
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { Import-Vcvars }

    # Ninja (a standalone install): on PATH, else in the directory IGNIS_NINJA_DIR
    # names, which make exports from local.mk.
    if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue)) {
        $fallbackDir = $env:IGNIS_NINJA_DIR
        if ($fallbackDir -and (Test-Path (Join-Path $fallbackDir "ninja.exe"))) {
            $env:PATH = "$fallbackDir;$($env:PATH)"
            Write-Host "[ignis-kernel] ninja: fallback ($fallbackDir)"
        } else {
            Write-Error "ninja not found on PATH$(if ($fallbackDir) { " or in $fallbackDir" }): put it on PATH, or name its directory in IGNIS_NINJA_DIR (local.mk; local.mk.example lists it)"; exit 2
        }
    }

    $CudaPath = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1" }
    # Forward slashes in the nvcc path: CMake (3.28) mis-quotes the generated
    # CMakeCUDACompiler.cmake when the value contains backslashes + spaces.
    # (The ninfer configure scripts use the same forward-slash form.)
    $Nvcc = ("{0}/bin/nvcc.exe" -f ($CudaPath -replace '\\', '/'))
    if (-not (Test-Path $Nvcc)) { Write-Error "nvcc not found at $Nvcc (set CUDA_PATH)"; exit 2 }

    # NOTE: arguments are passed as an array — PowerShell backtick line
    # continuations swallow leading whitespace and merge arguments into one
    # string (the ninja scripts use the same array pattern).
    $cmakeArgs = @(
        '-S', $Kernel,
        '-B', $BuildPath,
        '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_CUDA_COMPILER=$Nvcc",
        '-DCMAKE_C_COMPILER_LAUNCHER=',
        '-DCMAKE_CXX_COMPILER_LAUNCHER=',
        '-DCMAKE_CUDA_COMPILER_LAUNCHER=',
        '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded'
    )
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $buildArgs = @('--build', $BuildPath, '--parallel')
    if ($ArchivesOnly) { $buildArgs += @('--target', 'ignis_kernel', 'ignis_vendor') }
    & cmake @buildArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($RunTests) {
        Write-Host "[ignis-kernel] ctest (GPU: a skip is never green, ADR 0006)"
        & ctest --test-dir $BuildPath --output-on-failure
        exit $LASTEXITCODE
    }
    exit 0
} finally {
    foreach ($name in @([Environment]::GetEnvironmentVariables().Keys)) {
        if (-not $CallerEnv.Contains($name)) { [Environment]::SetEnvironmentVariable($name, $null) }
    }
    foreach ($name in $CallerEnv.Keys) { [Environment]::SetEnvironmentVariable($name, $CallerEnv[$name]) }
}