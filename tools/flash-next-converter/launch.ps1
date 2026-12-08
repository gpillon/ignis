# Launches the Flash-Next conversion detached: a hidden PowerShell runs the converter (streams to
# files, exit code to a sentinel), then, when the pass ends with exit 0 and the packer binary exists,
# the packer and the post-pack verify; the shared GPU lock is held under -LockOwner for the whole
# chain and released at its end, whatever happens. Then, when the packer finished a container whose
# sidecar records a complete conversion, the expert hash on the CPU (GitHub #901): crates/artifact's
# real_flash_next_expert_bytes_are_the_converters on -Out's container, every layer's expert bytes
# against the converter's experts.bin, which the GPU profile does not run.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/flash-next-converter/launch.ps1 `
#       -CkptDir <dir> -CkptSmallDir <dir> [-Out <dir>] [-LockOwner flash-next-convert] `
#       [-StopFile <Out>/STOP] [-Extra "..."]
#
# The machine's paths (GitHub #894): -Out defaults to the directory IGNIS_FLASH_NEXT_DIR names,
# -Python to IGNIS_FLASH_NEXT_PYTHON (local.mk.example), -Study and -Windows to the studies in this
# repository's .scratch; the two checkpoint directories have no default.
#
# A dry run goes to its own -Out (a work tree belongs to one configuration; the converter refuses
# another): -Out <dry-run dir> -Extra "--layers 2 --table-shards 4 --ckpt-every 1"
# -PackerExtra "--accept-status dry-run --keep-work --layers 2".
#
# Files in -Out: convert.out / convert.err (the converter's streams), convert.log (one line per
# layer), convert.exit (0 done, 75 stopped by the stop file, 4 a drive filled, 2 refused, 3 an acceptance check
# FAILED, 1 error); after an exit 0: pack.out / pack.exit (the packer) and verify.log /
# verify.json / verify.exit (the container decode check); after a complete conversion packed:
# hash.out / hash.err / hash.exit (the expert hash, the test's exit code; a dry run's container,
# not of the published geometry the test binds, writes none).
param(
    [string]$Out = $env:IGNIS_FLASH_NEXT_DIR,
    [string]$LockOwner = "flash-next-convert",
    [string]$StopFile = "",
    [string]$Extra = "",
    [string]$Study = "$PSScriptRoot/../../.scratch/flash-next-compression-2026-10-03/real",
    [string]$Windows = "$PSScriptRoot/../../.scratch/kld-2026-09-24",
    [string]$CkptDir = "",
    [string]$CkptSmallDir = "",
    [int]$Prefetch = 0,
    [string]$Python = $env:IGNIS_FLASH_NEXT_PYTHON,
    [string]$Packer = "",
    [string]$PackerExtra = "",
    [switch]$Detached
)
$ErrorActionPreference = "Stop"
foreach ($required in @(@('-Out', $Out, 'IGNIS_FLASH_NEXT_DIR'), @('-Python', $Python, 'IGNIS_FLASH_NEXT_PYTHON'),
                        @('-CkptDir', $CkptDir, ''), @('-CkptSmallDir', $CkptSmallDir, ''))) {
    if (-not $required[1]) {
        $from = if ($required[2]) { " (or set $($required[2]), local.mk.example)" } else { "" }
        Write-Output "launch: pass $($required[0])$from"
        exit 2
    }
}
$tool = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $tool "..\..")
$bash = "C:/Program Files/Git/bin/bash.exe"
# the swarm's lock, beside the main checkout
$lock = "$PSScriptRoot/../../../.inference-qwen-worktrees/.swarm/gpu-lock.sh"
if (-not $Packer) { $Packer = Join-Path $repo "target/x86_64-pc-windows-msvc/release/ignis-artifact-pack.exe" }
$artifact = Join-Path $Out "qwen3_8_flash_next_trellis_a25-v2.ninfer"

function Invoke-Logged([string]$exe, [string[]]$argv, [string]$stdout, [string]$stderr) {
    $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $tool -WindowStyle Hidden `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    return $p.ExitCode
}

if ($Detached) {
    # the chain itself, in the hidden process; the lock is ours until the finally block
    $packed = $false
    try {
        $env:PYTHONIOENCODING = "utf-8"
        $argv = @("convert.py", "run", "--out", "`"$Out`"", "--lock-owner", $LockOwner,
                  "--ood-dir", "`"$Study/ood`"", "--windows-dir", "`"$Windows`"",
                  "--table-cache", "`"$Study/table_cache`"", "--ckpt-dir", "`"$CkptDir`"",
                  "--ckpt-small-dir", "`"$CkptSmallDir`"", "--prefetch", "$Prefetch")
        if ($StopFile) { $argv += @("--stop-file", "`"$StopFile`"") }
        if ($Extra) { $argv += $Extra.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries) }
        $code = Invoke-Logged $Python $argv "$Out/convert.out" "$Out/convert.err"
        Set-Content -Path "$Out/convert.exit" -Value $code -Encoding ascii
        if ($code -eq 0 -and (Test-Path $Packer)) {
            $pargv = @("--work", "`"$Out/work`"", "--out", "`"$artifact`"")
            if ($PackerExtra) { $pargv += $PackerExtra.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries) }
            $pcode = Invoke-Logged $Packer $pargv "$Out/pack.out" "$Out/pack.err"
            Set-Content -Path "$Out/pack.exit" -Value $pcode -Encoding ascii
            if ($pcode -eq 0) {
                $packed = $true
                $vcode = Invoke-Logged $Python @("convert.py", "verify", "--artifact", "`"$artifact`"",
                                                 "--lock-owner", $LockOwner) "$Out/verify.out" "$Out/verify.err"
                Set-Content -Path "$Out/verify.exit" -Value $vcode -Encoding ascii
            }
        }
    } finally {
        & $bash $lock release $LockOwner | Out-Null
    }
    # The expert hash (GitHub #901) needs no card, so it runs after the lock. The test reads the
    # container in the directory IGNIS_FLASH_NEXT_DIR names, -Out's here; a dry run's record (a
    # status other than complete) is not of the published geometry it binds.
    if ($packed -and (Get-Content -LiteralPath "$artifact.conversion.json" -Raw | ConvertFrom-Json).status -eq "complete") {
        $env:IGNIS_FLASH_NEXT_DIR = $Out
        if (-not $env:CARGO_INCREMENTAL) { $env:CARGO_INCREMENTAL = "0" }
        $hargv = @("test", "-p", "ignis-artifact", "--test", "flash_next_artifact", "--", "--ignored", "--exact",
                   "real_flash_next_expert_bytes_are_the_converters")
        $hcode = Invoke-Logged "cargo" $hargv "$Out/hash.out" "$Out/hash.err"
        Set-Content -Path "$Out/hash.exit" -Value $hcode -Encoding ascii
    }
    exit 0
}

New-Item -ItemType Directory -Force $Out | Out-Null
& $bash $lock try $LockOwner "Flash-Next conversion, detached ($Out)"
if ($LASTEXITCODE -ne 0) { Write-Output "GPU lock held by someone else: not launched"; exit 2 }
foreach ($f in @("convert.exit", "pack.exit", "verify.exit", "hash.exit")) { Remove-Item -ErrorAction SilentlyContinue (Join-Path $Out $f) }
try {
    $self = $MyInvocation.MyCommand.Path
    $argv = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$self`"", "-Detached",
              "-Out", "`"$Out`"", "-LockOwner", $LockOwner, "-Study", "`"$Study`"", "-Windows", "`"$Windows`"",
              "-CkptDir", "`"$CkptDir`"", "-CkptSmallDir", "`"$CkptSmallDir`"", "-Prefetch", "$Prefetch",
              "-Python", "`"$Python`"", "-Packer", "`"$Packer`"")
    if ($StopFile) { $argv += @("-StopFile", "`"$StopFile`"") }
    if ($Extra) { $argv += @("-Extra", "`"$Extra`"") }
    if ($PackerExtra) { $argv += @("-PackerExtra", "`"$PackerExtra`"") }
    $p = Start-Process -FilePath "powershell.exe" -ArgumentList $argv -WindowStyle Hidden -PassThru
} catch {
    & $bash $lock release $LockOwner | Out-Null
    Write-Output "launch failed, GPU lock released: $_"
    exit 1
}
Write-Output "launched: pid $($p.Id); watch $Out/convert.log; exit codes in $Out/convert.exit (pack.exit, verify.exit, hash.exit)"
