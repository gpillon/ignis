# The behavioural test of the GPU lock on Windows (GitHub #707): mk/windows/gpulock.ps1 and the
# scripts around it, mk/windows/gpu.ps1 (status, guard, run), mk/windows/server.ps1 (start,
# stop, run), mk/windows/devui.ps1 and scripts/gpu-profile.ps1 (the whole run, -Test). It
# copies them into a temporary tree and runs them on stand-ins: sleeping PowerShells as
# holders, a stub server compiled here that answers any request and copies the lock's record
# as it does, a cargo.cmd and a kernel/build.ps1 that record their arguments (the cargo.cmd
# also prints a run's output from a transcript, on both streams), and an
# nvidia-smi.cmd first on PATH. It checks that the lock names its holder, that a refusal is at
# once and a wait ends at its limit, both naming the holder, that a dead holder or a reused pid
# is free, that two takers of one stale record never both win, that the holder is read under
# the lock's mutex, that the guard exempts its caller's very process, that a start hands the
# lock to the server and a stop, a failed start or a failed hand-over frees it, that a start's
# guard runs under its hold, that a run can refuse at once and skip the guard (make watch), and
# the profile's stages and named tests under it, a failing one's exit code its own, the
# profile's builds before it (#710), a machine path its tests read and the run lacks ending it
# before both (#894), a machine its tests ask more of than it has ending it after the builds
# and before the lock unless -RunShort (#904), each named test in the targets that define it,
# the profile's cargo calls under CARGO_INCREMENTAL=0 unless the caller set its own (#906),
# and the per-binary summary the profile makes of a run's output. TEMP, TMP
# and IGNIS_GPU_LOCK_DIR point under a temporary directory it removes, so the profile's marker
# and the machine's lock are never read or written; no stand-in carries a name the guards look
# for (ninfer*, ignis-server, ignis-bench, *_gpu-*). A hand-over that fails is the copy's
# gpulock.ps1 with Move-GpuLock throwing under STUB_MOVE_FAILS.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File mk/windows/gpu-lock-selftest.ps1

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PowerShell = (Get-Process -Id $PID).Path
$script:failed = 0
function Assert-That([bool]$Ok, [string]$What) {
    if ($Ok) { return }
    $script:failed++
    Write-Host "  FAIL: $What"
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("ignis-gpu-lock-selftest-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
$tree = Join-Path $tmp 'repo'
$bin = Join-Path $tmp 'bin'
$state = Join-Path $tmp 'state'
foreach ($d in @("$tree\scripts", "$tree\mk\windows", "$tree\kernel", "$tree\web\node_modules\vite\bin", $bin, $state, "$tmp\tmp", "$tmp\run")) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}
Copy-Item "$Repo\scripts\gpu-profile.ps1", "$Repo\scripts\gpu-preflight.ps1" "$tree\scripts\"
Copy-Item "$Repo\mk\windows\gpu.ps1", "$Repo\mk\windows\gpulock.ps1", "$Repo\mk\windows\common.ps1", "$Repo\mk\windows\server.ps1", "$Repo\mk\windows\devui.ps1" "$tree\mk\windows\"
# A hand-over that fails, in the copy alone: with STUB_MOVE_FAILS set, Move-GpuLock throws.
Add-Content -Path "$tree\mk\windows\gpulock.ps1" -Encoding ascii -Value "`nif (`$env:STUB_MOVE_FAILS) { function Move-GpuLock { throw 'stand-in: the hand-over failed' } }"
Set-Content -Path "$tree\web\node_modules\vite\bin\vite.js" -Value '' -Encoding ascii
# A stand-in list of the machine paths the profile's tests read (#894): one name, set below
# for every run but the ones that unset it.
Set-Content -Path "$tree\mk\gpu-profile-paths.txt" -Encoding ascii -Value @('# the stand-in', 'IGNIS_SELFTEST_MODEL')

$env:TEMP = "$tmp\tmp"
$env:TMP = "$tmp\tmp"
$env:IGNIS_GPU_LOCK_DIR = "$tmp\lock"
$env:STUB_DIR = $state
$env:IGNIS_SELFTEST_MODEL = "$tmp\model"
$env:PATH = "$bin;$env:PATH"
foreach ($name in @('IGNIS_GPU_CARD', 'IGNIS_MK_FORCE', 'IGNIS_GPU_PROFILE', 'IGNIS_MK_GPU_LOCK', 'IGNIS_MK_GPU_GUARD', 'IGNIS_MK_GPU_THRESHOLD_MIB', 'STUB_MOVE_FAILS', 'CARGO_INCREMENTAL')) {
    Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
}
$Lock = "$tmp\lock\gpu-0.lock"
$Marker = "$tmp\tmp\ignis-gpu-preflight.ok"
. "$tree\mk\windows\gpulock.ps1"
if (-not (Get-GpuLockPath).StartsWith($tmp) -or -not [IO.Path]::GetTempPath().StartsWith($tmp)) {
    Write-Host "gpu-lock-selftest: the lock ($(Get-GpuLockPath)) or TEMP ($([IO.Path]::GetTempPath())) is outside $tmp`: not running"
    exit 1
}

# The stand-ins. nvidia-smi copies the lock's record as it stands when asked for the memory in
# use, the preflight's query.
Set-Content -Path "$bin\nvidia-smi.cmd" -Encoding ascii -Value @'
@echo off
echo %* | findstr /c:"memory.used" >nul
if not errorlevel 1 (
  if exist "%IGNIS_GPU_LOCK_DIR%\gpu-0.lock" copy /y "%IGNIS_GPU_LOCK_DIR%\gpu-0.lock" "%STUB_DIR%\lock-at-preflight.json" >nul
  if defined STUB_USED (echo %STUB_USED%) else (echo 100)
  exit /b 0
)
echo stub-gpu
'@
Set-Content -Path "$bin\cargo.cmd" -Encoding ascii -Value @'
@echo off
setlocal
if not defined STUB_SWEEP_RC set STUB_SWEEP_RC=0
if not defined STUB_ORACLE_RC set STUB_ORACLE_RC=0
if not defined STUB_BUILD_RC set STUB_BUILD_RC=0
if not defined STUB_ENV_RC set STUB_ENV_RC=0
if exist "%TEMP%\ignis-gpu-preflight.ok" (set marker=yes) else (set marker=no)
if exist "%IGNIS_GPU_LOCK_DIR%\gpu-0.lock" (set lock=yes) else (set lock=no)
if "%lock%"=="yes" if not exist "%STUB_DIR%\lock-seen.json" copy /y "%IGNIS_GPU_LOCK_DIR%\gpu-0.lock" "%STUB_DIR%\lock-seen.json" >nul
>>"%STUB_LOG%" echo cargo %* ^| profile=%IGNIS_GPU_PROFILE% marker=%marker% lock=%lock%
>>"%STUB_DIR%\incremental.log" echo incremental=%CARGO_INCREMENTAL%
echo %* | findstr /c:" --environment" >nul
if not errorlevel 1 (
  echo # the machine for the run's tests, a stand-in
  exit /b %STUB_ENV_RC%
)
echo %* | findstr /c:" --no-run" >nul
if not errorlevel 1 exit /b %STUB_BUILD_RC%
if defined STUB_TRANSCRIPT (
  echo %* | findstr /c:" --workspace" | findstr /c:" --ignored" >nul
  if not errorlevel 1 for /f "usebackq tokens=1* delims=|" %%a in ("%STUB_TRANSCRIPT%") do if "%%a"=="E" (>&2 echo(%%b) else if "%%a"=="W" (ping -n %%b 127.0.0.1 >nul) else (echo(%%b)
)
echo %* | findstr /c:" --list" >nul
if not errorlevel 1 (
  if not defined STUB_NO_ORACLE echo gqa_and_gdn_references_cover_two_tokens: test
  if defined STUB_LISTED for %%n in (%STUB_LISTED%) do echo %%n: test
  exit /b 0
)
if defined STUB_FAIL_TEST (
  echo %* | findstr /c:" %STUB_FAIL_TEST%" | findstr /c:"--exact" >nul
  if not errorlevel 1 exit /b 5
)
echo %* | findstr /c:" --workspace" >nul
if not errorlevel 1 exit /b %STUB_SWEEP_RC%
exit /b %STUB_ORACLE_RC%
'@
Set-Content -Path "$tree\kernel\build.ps1" -Encoding ascii -Value @'
$marker = if (Test-Path "$env:TEMP\ignis-gpu-preflight.ok") { 'yes' } else { 'no' }
$lock = if (Test-Path "$env:IGNIS_GPU_LOCK_DIR\gpu-0.lock") { 'yes' } else { 'no' }
Add-Content -Path $env:STUB_LOG -Value "kernel $($args -join ' ') | profile=$env:IGNIS_GPU_PROFILE marker=$marker lock=$lock"
exit [int]$env:STUB_KERNEL_RC
'@
Add-Type -OutputAssembly "$bin\stub-server.exe" -OutputType ConsoleApplication -TypeDefinition @'
using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

// The server's stand-in: records its pid, then answers any request with 200 and copies the
// lock's record as it stands; STUB_SERVER=exit-early exits with 7 before it serves, and
// STUB_SERVER=run copies the record after 1.5 s and exits with 3.
public static class StubServer {
    static void SeeLock(string state) {
        string lockFile = Path.Combine(Environment.GetEnvironmentVariable("IGNIS_GPU_LOCK_DIR"), "gpu-0.lock");
        for (int i = 0; i < 20; i++) {
            try { File.Copy(lockFile, Path.Combine(state, "lock-seen.json"), true); return; }
            catch (FileNotFoundException) { return; }
            catch (IOException) { Thread.Sleep(50); }
        }
    }

    public static int Main(string[] args) {
        string state = Environment.GetEnvironmentVariable("STUB_DIR");
        string mode = Environment.GetEnvironmentVariable("STUB_SERVER") ?? "";
        File.WriteAllText(Path.Combine(state, "server.pid"), System.Diagnostics.Process.GetCurrentProcess().Id.ToString());
        if (mode == "exit-early") { Thread.Sleep(300); return 7; }
        if (mode == "run") { Thread.Sleep(1500); SeeLock(state); return 3; }
        string bind = args[Array.IndexOf(args, "--server-bind") + 1];
        TcpListener listener = new TcpListener(IPAddress.Loopback, int.Parse(bind.Substring(bind.LastIndexOf(':') + 1)));
        listener.Start();
        byte[] answer = Encoding.ASCII.GetBytes("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        while (true) {
            using (TcpClient client = listener.AcceptTcpClient()) {
                NetworkStream stream = client.GetStream();
                stream.Read(new byte[8192], 0, 8192);
                SeeLock(state);
                stream.Write(answer, 0, answer.Length);
            }
        }
    }
}
'@

$sleepers = New-Object System.Collections.ArrayList
function Start-Sleeper([int]$Seconds = 300) {
    $p = Start-Process -FilePath $PowerShell -ArgumentList '-NoProfile', '-Command', "Start-Sleep $Seconds" -WindowStyle Hidden -PassThru
    [void]$sleepers.Add($p)
    $p
}
function Get-FreePort {
    $l = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
    $l.Start(); $port = $l.LocalEndpoint.Port; $l.Stop(); $port
}
function Get-Field([string]$Path, [string]$Name) {
    if (-not (Test-Path -LiteralPath $Path)) { return '' }
    [string](Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json).$Name
}
function Reset-State { Get-ChildItem $state | Remove-Item -Force -Recurse }
function Add-Setting([hashtable]$Settings, [string]$Name, [string]$Value) { $c = $Settings.Clone(); $c[$Name] = $Value; $c }

# Invoke-Script <script> <arguments> [<environment>]: the script in a PowerShell of its own, as
# make runs it; sets $code, $out (stdout and stderr), $secs and $childPid.
function Invoke-Script([string]$Script, [string[]]$Arguments = @(), [hashtable]$Environment = @{}) {
    $saved = @{}
    foreach ($k in $Environment.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        [Environment]::SetEnvironmentVariable($k, $Environment[$k])
    }
    try {
        $o = Join-Path $tmp 'child.out'
        $e = Join-Path $tmp 'child.err'
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $p = Start-Process -FilePath $PowerShell -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError $e `
            -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$Script`"") + $Arguments)
        $null = $p.Handle
        $p.WaitForExit()
        $script:secs = $watch.Elapsed.TotalSeconds
        $script:code = $p.ExitCode
        $script:childPid = $p.Id
        $script:out = [string](Get-Content $o -Raw) + [string](Get-Content $e -Raw)
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
}
function Assert-Code([string]$What, [int]$Expected) { Assert-That ($code -eq $Expected) "$What`: exit $code, expected $Expected`:`n$out" }
function Assert-Says([string]$What, [string]$Text) { Assert-That ($out.Contains($Text)) "$What`: no '$Text' in:`n$out" }

# Whether a guard here would refuse for a process the selftest did not start: then the cases
# that need the guard to pass are skipped, saying so.
$othersOnCard = @(Get-Process | Where-Object {
    $_.ProcessName -like 'ninfer*' -or $_.ProcessName -eq 'ignis-server' -or $_.ProcessName -eq 'ignis-bench' -or $_.ProcessName -like '*_gpu-*'
}).Count -gt 0
if ($othersOnCard) { Write-Host "  (GPU processes run on this machine: the cases where the guard passes are skipped)" }
# The profile runs the preflight alone, which looks for ninfer* only among them.
$ninferRuns = @(Get-Process -Name 'ninfer*' -ErrorAction SilentlyContinue).Count -gt 0
if ($ninferRuns) { Write-Host "  (a ninfer process runs on this machine: the cases where the profile's preflight passes are skipped)" }

try {
    # --- the lock ---------------------------------------------------------------------------
    Write-Host "gpu-lock-selftest: the lock"
    Assert-That ($null -eq (Get-GpuLockHolder)) "no lock yet: a holder is named"
    $first = Start-Sleeper
    $hold = Lock-Gpu -Command 'gpu-profile -Test a_test' -ProcessId $first.Id
    Assert-That ((Get-Field $Lock pid) -eq [string]$first.Id) "acquire: the record names pid $(Get-Field $Lock pid), not $($first.Id)"
    Assert-That ((Get-Field $Lock worktree) -eq $tree) "acquire: the record's worktree is $(Get-Field $Lock worktree)"
    Assert-That ((Get-Field $Lock started) -eq [string]$first.StartTime.ToUniversalTime().Ticks) "acquire: the record's start time is not the process's"
    Assert-That ((Get-Field $Lock command) -eq 'gpu-profile -Test a_test') "acquire: the record's command is $(Get-Field $Lock command)"
    Assert-That ([string](Get-GpuLockHolder).pid -eq [string]$first.Id) "held: the holder is not named"

    $second = Start-Sleeper
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $said = try { Lock-Gpu -Command 'make start' -ProcessId $second.Id | Out-Null; '' } catch { $_.Exception.Message }
    Assert-That ($said -like "GPU lock: the card is held ($Lock) by pid $($first.Id) (powershell) since *, worktree ${tree}: gpu-profile -Test a_test") "a second taker, no wait: '$said'"
    Assert-That ($watch.Elapsed.TotalSeconds -lt 5) "a second taker, no wait: it took $($watch.Elapsed.TotalSeconds)s"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $said = try { (Lock-Gpu -Command 'gpu-run' -WaitSeconds 2 -ProcessId $second.Id 6>&1) | Out-String } catch { $_.Exception.Message }
    Assert-That ($said -like "GPU lock: the card is held ($Lock) by pid $($first.Id)*") "a wait that runs out: '$said'"
    Assert-That ($watch.Elapsed.TotalSeconds -ge 2) "a wait that runs out: it gave up after $($watch.Elapsed.TotalSeconds)s"
    Unlock-Gpu (Get-GpuLockIdentity $second.Id)
    Assert-That ((Get-Field $Lock pid) -eq [string]$first.Id) "a release by a process that does not hold it freed the lock"
    $again = Lock-Gpu -Command 'again' -ProcessId $first.Id
    Assert-That ($again.command -eq 'gpu-profile -Test a_test') "the holder takes it again: the hold was rewritten"

    # A holder that exits during the wait: the waiter takes it.
    Unlock-Gpu $hold
    $brief = Start-Sleeper 2
    $null = Lock-Gpu -Command 'brief' -ProcessId $brief.Id
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $taken = Lock-Gpu -Command 'gpu-run' -WaitSeconds 20 -ProcessId $second.Id 6>$null
    Assert-That ([string]$taken.pid -eq [string]$second.Id -and $watch.Elapsed.TotalSeconds -lt 20) "a wait that ends with the holder: $($taken | ConvertTo-Json -Compress)"

    # A dead holder, a reused pid (another name, another start time): free.
    Stop-Process -Id $second.Id -Force; $second.WaitForExit()
    Assert-That ($null -eq (Get-GpuLockHolder)) "a dead holder is named"
    $null = Lock-Gpu -Command 'after the dead one' -ProcessId $first.Id
    Assert-That ((Get-Field $Lock pid) -eq [string]$first.Id) "taking a dead holder's lock failed"
    [IO.File]::WriteAllText($Lock, (@{ pid = $first.Id; name = 'another'; started = [string]$first.StartTime.ToUniversalTime().Ticks } | ConvertTo-Json -Compress))
    Assert-That ($null -eq (Get-GpuLockHolder)) "a pid that names another program is held"
    [IO.File]::WriteAllText($Lock, (@{ pid = $first.Id; name = 'powershell'; started = '1' } | ConvertTo-Json -Compress))
    Assert-That ($null -eq (Get-GpuLockHolder)) "a pid that names a process started later is held"

    # Five takers of one stale record at once: exactly one holds it. The winner holds it until
    # every taker has written its result (up to 60 s), so none can take it after a release.
    [IO.File]::WriteAllText($Lock, (@{ pid = 999999; name = 'gone'; started = '1' } | ConvertTo-Json -Compress))
    $racers = @(1..5 | ForEach-Object {
        Start-Process -FilePath $PowerShell -WindowStyle Hidden -PassThru -ArgumentList '-NoProfile', '-Command',
            (". '$tree\mk\windows\gpulock.ps1'; try { `$null = Lock-Gpu -Command race; Set-Content ('$state\race.' + `$PID) 'won'; " +
             "`$until = (Get-Date).AddSeconds(60); while (@(Get-ChildItem '$state\race.*').Count -lt 5 -and (Get-Date) -lt `$until) { Start-Sleep -Milliseconds 100 } } " +
             "catch { Set-Content ('$state\race.' + `$PID) 'lost' }")
    })
    $racers | ForEach-Object { $null = $_.Handle; $_.WaitForExit() }
    $won = @(Get-ChildItem "$state\race.*" | Where-Object { (Get-Content $_.FullName -Raw).Trim() -eq 'won' }).Count
    $lost = @(Get-ChildItem "$state\race.*" | Where-Object { (Get-Content $_.FullName -Raw).Trim() -eq 'lost' }).Count
    Assert-That ($won -eq 1 -and $lost -eq 4) "five takers of a stale record: $won won, $lost lost"
    Reset-State

    # One lock per card.
    $env:IGNIS_GPU_CARD = '1'
    $null = Lock-Gpu -Command 'card 1' -ProcessId $first.Id
    Remove-Item Env:\IGNIS_GPU_CARD
    Assert-That (Test-Path "$tmp\lock\gpu-1.lock") "another card: no gpu-1.lock"
    Remove-Item "$tmp\lock\gpu-1.lock"

    # --- gpu.ps1: status, guard, run --------------------------------------------------------
    Write-Host "gpu-lock-selftest: gpu.ps1"
    Remove-Item $Lock -ErrorAction SilentlyContinue
    $hold = Lock-Gpu -Command 'gpu-profile' -ProcessId $first.Id
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'status')
    Assert-Says "gpu.ps1 status" "GPU lock: held ($Lock) by pid $($first.Id) (powershell)"
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'guard')
    Assert-Code "the guard, the lock held" 1
    Assert-Says "the guard, the lock held" "GPU guard: refused -- GPU lock: held ($Lock) by pid $($first.Id)"
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'guard', '-Holder', $first.Id)
    Assert-That (-not $out.Contains('GPU lock: held')) "the guard, the lock held by its caller: refused for it:`n$out"
    if (-not $othersOnCard) { Assert-Code "the guard, the lock held by its caller" 0 }

    # The holder is read under the mutex every change takes: while another holds it, status waits.
    $mutex = [IO.File]::Open("$Lock.mutex", 'OpenOrCreate', 'ReadWrite', 'None')
    $reader = Start-Process -FilePath $PowerShell -NoNewWindow -PassThru -RedirectStandardOutput "$tmp\status.out" `
        -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$tree\mk\windows\gpu.ps1`"", '-Action', 'status'
    $null = $reader.Handle
    Start-Sleep -Seconds 3
    $released = Get-Date
    $mutex.Dispose()
    $reader.WaitForExit()
    Assert-That ($reader.ExitTime -ge $released) "gpu.ps1 status read the lock while its mutex was held (it exited at $($reader.ExitTime.ToString('HH:mm:ss.fff')), the mutex was freed at $($released.ToString('HH:mm:ss.fff')))"
    Assert-That (([string](Get-Content "$tmp\status.out" -Raw)).Contains("GPU lock: held ($Lock) by pid $($first.Id)")) "gpu.ps1 status, after the mutex: $(Get-Content "$tmp\status.out" -Raw)"
    Unlock-Gpu $hold

    # -Holder exempts the very process the record names, not its pid alone: a record of the
    # caller's pid whose start time was not read stays held (the fail-closed rule) and refused.
    [IO.File]::WriteAllText($Lock, (@{ pid = $first.Id; name = 'powershell'; started = ''; worktree = $tree; since = 'then'; command = 'no start time' } | ConvertTo-Json -Compress))
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'guard', '-Holder', $first.Id)
    Assert-Code "the guard, the caller's pid with no start time" 1
    Assert-Says "the guard, the caller's pid with no start time" "GPU guard: refused -- GPU lock: held ($Lock) by pid $($first.Id)"
    Remove-Item $Lock
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'status')
    Assert-Says "gpu.ps1 status, free" "GPU lock: free ($Lock)"
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'guard') @{ STUB_USED = '9000' }
    Assert-Code "the guard, the card's memory held" 1
    Assert-That (-not (Test-Path $Marker)) "the guard left a preflight pass behind"

    $cmd = 'cp "$IGNIS_GPU_LOCK_DIR/gpu-0.lock" "$STUB_DIR/cmd.lock"; exit 7'
    if (-not $othersOnCard) {
        Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'run', '-WaitSeconds', '5') @{ IGNIS_MK_GPU_CMD = $cmd }
        Assert-Code "gpu.ps1 run" 7
        Assert-That ((Get-Field "$state\cmd.lock" pid) -eq [string]$childPid) "gpu.ps1 run: the command ran without the lock under the run's pid ($childPid): $(Get-Content "$state\cmd.lock" -Raw -ErrorAction SilentlyContinue)"
        Assert-That ((Get-Field "$state\cmd.lock" command) -eq "gpu-run: $cmd") "gpu.ps1 run: the hold does not name the command"
        Assert-That (-not (Test-Path $Lock)) "gpu.ps1 run: the lock outlived the run"
    }
    Reset-State
    $hold = Lock-Gpu -Command 'gpu-profile' -ProcessId $first.Id
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'run', '-WaitSeconds', '1') @{ IGNIS_MK_GPU_CMD = $cmd }
    Assert-Code "gpu.ps1 run, held" 1
    Assert-Says "gpu.ps1 run, held" "GPU lock: waiting up to 1s for the card"
    Assert-Says "gpu.ps1 run, held" "the card is held ($Lock) by pid $($first.Id)"
    Assert-That (-not (Test-Path "$state\cmd.lock")) "gpu.ps1 run, held: the command ran"
    Unlock-Gpu $hold
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'run', '-WaitSeconds', '1') @{ IGNIS_MK_GPU_CMD = $cmd; STUB_USED = '9000' }
    Assert-Code "gpu.ps1 run, the guard refuses" 1
    Assert-That (-not (Test-Path "$state\cmd.lock")) "gpu.ps1 run, the guard refuses: the command ran"
    Assert-That (-not (Test-Path $Lock)) "gpu.ps1 run, the guard refuses: the lock was left behind"

    # make watch CUDA=1's run: -WaitSeconds 0 refuses at once, naming the holder, and with
    # IGNIS_MK_GPU_GUARD=0 (GPU_CHECK=0) the command holds the lock with no guard, which here
    # would refuse.
    $hold = Lock-Gpu -Command 'gpu-profile' -ProcessId $first.Id
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'run', '-WaitSeconds', '0') @{ IGNIS_MK_GPU_CMD = $cmd }
    Assert-Code "gpu.ps1 run, no wait" 1
    Assert-Says "gpu.ps1 run, no wait" "the card is held ($Lock) by pid $($first.Id)"
    Assert-That (-not $out.Contains('GPU lock: waiting')) "gpu.ps1 run, no wait: it waited:`n$out"
    Assert-That (-not (Test-Path "$state\cmd.lock")) "gpu.ps1 run, no wait: the command ran"
    Unlock-Gpu $hold
    Invoke-Script "$tree\mk\windows\gpu.ps1" @('-Action', 'run', '-WaitSeconds', '0') @{ IGNIS_MK_GPU_CMD = $cmd; IGNIS_MK_GPU_GUARD = '0'; STUB_USED = '9000' }
    Assert-Code "gpu.ps1 run, no guard" 7
    Assert-That ((Get-Field "$state\cmd.lock" pid) -eq [string]$childPid) "gpu.ps1 run, no guard: the command ran without the lock under the run's pid ($childPid): $(Get-Content "$state\cmd.lock" -Raw -ErrorAction SilentlyContinue)"
    Assert-That (-not (Test-Path $Lock)) "gpu.ps1 run, no guard: the lock outlived the run"

    # --- server.ps1 and devui.ps1: the server holds the lock, a stop or a failed start frees it
    Write-Host "gpu-lock-selftest: server.ps1, devui.ps1"
    $port = Get-FreePort
    $server = @{
        IGNIS_MK_BIN = "$bin\stub-server.exe"; IGNIS_MK_ARGS = "--server-bind 127.0.0.1:$port"
        IGNIS_MK_PID = "$tmp\run\ignis-server.pid"; IGNIS_MK_LOG = "$tmp\run\ignis-server.log"
        IGNIS_MK_URL = "http://127.0.0.1:$port"; IGNIS_MK_READY_TIMEOUT = '10'; IGNIS_MK_GPU_LOCK = '1'
    }
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') $server
    Assert-Code "start" 0
    $spid = (Get-Content "$state\server.pid" -Raw -ErrorAction SilentlyContinue)
    Assert-That ($spid -and (Get-Field "$state\lock-seen.json" pid) -eq $spid.Trim()) "start: the server saw the lock name pid $(Get-Field "$state\lock-seen.json" pid), not its own ($spid)"
    Assert-That ((Get-Field $Lock name) -eq 'stub-server') "start: the record names $(Get-Field $Lock name)"
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'stop') $server
    Assert-Code "stop" 0
    Assert-That (-not (Test-Path $Lock)) "stop: the lock is still there: $(Get-Content $Lock -Raw -ErrorAction SilentlyContinue)"
    Assert-That (-not (Get-Process -Id $spid -ErrorAction SilentlyContinue)) "stop: the server still runs"

    Reset-State
    $hold = Lock-Gpu -Command 'gpu-profile' -ProcessId $first.Id
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') $server
    Assert-Code "start, the lock held" 1
    Assert-Says "start, the lock held" "the card is held ($Lock) by pid $($first.Id)"
    Assert-That (-not $out.Contains('GPU lock: waiting')) "start, the lock held: it waited"
    Assert-That (-not (Test-Path "$state\server.pid")) "start, the lock held: the server was started"
    Invoke-Script "$tree\mk\windows\devui.ps1" @() $server
    Assert-Code "run-ui, the lock held" 1
    Assert-Says "run-ui, the lock held" "the card is held ($Lock) by pid $($first.Id)"
    Assert-That (-not (Test-Path "$state\server.pid")) "run-ui, the lock held: the server was started"
    Unlock-Gpu $hold

    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') (Add-Setting $server STUB_SERVER 'exit-early')
    Assert-Code "start, the server exits early" 1
    Assert-That (-not (Test-Path $Lock)) "start, the server exits early: the lock is still there: $(Get-Content $Lock -Raw -ErrorAction SilentlyContinue)"

    Reset-State
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'run') (Add-Setting $server STUB_SERVER 'run')
    Assert-Code "run" 3
    $spid = (Get-Content "$state\server.pid" -Raw -ErrorAction SilentlyContinue)
    Assert-That ($spid -and (Get-Field "$state\lock-seen.json" pid) -eq $spid.Trim()) "run: the server saw the lock name pid $(Get-Field "$state\lock-seen.json" pid), not its own ($spid)"
    Assert-That ((Get-Field "$state\lock-seen.json" command) -like 'make run: *') "run: the hold does not say make run"
    Assert-That (-not (Test-Path $Lock)) "run: the lock outlived the server"

    # A hand-over that fails (STUB_MOVE_FAILS): the server started is stopped and the lock freed,
    # no server left running with no lock naming it.
    function Get-StubServers { @(Get-Process -Name 'stub-server' -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$tmp*" }) }
    function Assert-HandOverFailed([string]$What) {
        Assert-Code $What 1
        Assert-That ((Get-StubServers).Count -eq 0) "$What`: the server still runs:`n$out"
        Assert-That (-not (Test-Path $Lock)) "$What`: the lock is still there: $(Get-Content $Lock -Raw -ErrorAction SilentlyContinue)"
        Get-StubServers | Stop-Process -Force
        Remove-Item $Lock -ErrorAction SilentlyContinue
    }
    Reset-State
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') (Add-Setting $server STUB_MOVE_FAILS '1')
    Assert-HandOverFailed "start, the hand-over fails"
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'run') (Add-Setting (Add-Setting $server STUB_SERVER 'run') STUB_MOVE_FAILS '1')
    Assert-HandOverFailed "run, the hand-over fails"

    # With IGNIS_MK_GPU_GUARD=1 (GPU_CHECK=1) the guard runs once the start holds the lock: its
    # preflight, which writes and clears the marker a profile reads, sees the start's hold.
    $guarded = Add-Setting $server IGNIS_MK_GPU_GUARD '1'
    if (-not $othersOnCard) {
        Reset-State
        Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') $guarded
        Assert-Code "start with the guard" 0
        Assert-That ((Get-Field "$state\lock-at-preflight.json" pid) -eq [string]$childPid -and (Get-Field "$state\lock-at-preflight.json" command) -like 'make start: *') "start with the guard: the preflight ran without the start's hold (pid $childPid): $(Get-Content "$state\lock-at-preflight.json" -Raw -ErrorAction SilentlyContinue)"
        Assert-That (-not (Test-Path $Marker)) "start with the guard: the guard left a preflight pass behind"
        Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'stop') $server
    }
    Reset-State
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') (Add-Setting $guarded STUB_USED '9000')
    Assert-Code "start, the guard refuses" 1
    Assert-That (-not (Test-Path "$state\server.pid")) "start, the guard refuses: the server was started"
    Assert-That (-not (Test-Path $Lock)) "start, the guard refuses: the lock was left behind"
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'stop') $server

    if (Get-Command node -ErrorAction SilentlyContinue) {
        # Vite's stand-in is node on an empty vite.js: it exits at once, which ends the session.
        Reset-State
        Invoke-Script "$tree\mk\windows\devui.ps1" @() $server
        $spid = (Get-Content "$state\server.pid" -Raw -ErrorAction SilentlyContinue)
        Assert-That ($spid -and (Get-Field "$state\lock-seen.json" pid) -eq $spid.Trim()) "run-ui: the server saw the lock name pid $(Get-Field "$state\lock-seen.json" pid), not its own ($spid):`n$out"
        Assert-That (-not (Test-Path $Lock)) "run-ui: the lock outlived the session"
        Reset-State
        Invoke-Script "$tree\mk\windows\devui.ps1" @() (Add-Setting $server STUB_MOVE_FAILS '1')
        Assert-HandOverFailed "run-ui, the hand-over fails"
    } else {
        Write-Host "  (no node on PATH: the run-ui session case is skipped)"
    }

    Reset-State
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'start') (Add-Setting $server IGNIS_MK_GPU_LOCK '0')
    Assert-Code "start without the lock" 0
    Assert-That (-not (Test-Path $Lock)) "start without the lock took it"
    Invoke-Script "$tree\mk\windows\server.ps1" @('-Action', 'stop') $server

    # --- scripts/gpu-profile.ps1: the lock for the whole run, -Test -------------------------
    Write-Host "gpu-lock-selftest: gpu-profile.ps1"
    $log = "$tmp\calls.log"
    function Invoke-Profile([string[]]$Arguments, [hashtable]$Environment = @{}) {
        Remove-Item $log, "$state\lock-seen.json", "$state\incremental.log" -ErrorAction SilentlyContinue
        New-Item -ItemType File -Path $log | Out-Null
        Invoke-Script "$tree\scripts\gpu-profile.ps1" $Arguments (Add-Setting $Environment STUB_LOG $log)
        $script:calls = @(Get-Content $log)
    }
    $on = '| profile=1 marker=yes lock=yes'
    $off = '| profile= marker=no lock=no'
    # #710: the builds and the CPU oracle's listing, before the lock and the preflight.
    $builds = @("kernel  $off", "cargo test -p ignis-artifact --features cuda --test layer_reference_real --no-run --message-format=json-render-diagnostics $off",
        "cargo test --workspace --exclude ignis-speech --features cuda --no-run --message-format=json-render-diagnostics $off",
        "cargo test -p ignis-artifact --features cuda --test layer_reference_real -- --list $off")
    # The calls of the stages that need the card: none may run without the lock.
    function Get-LockedCalls { @($calls | Where-Object { $_ -like 'kernel -Test*' -or ($_ -like '* --ignored*' -and $_ -notlike '* --list *') }) }
    # A run's output as cargo prints it, E| lines on its stderr, W|<n> a pause of about n-1
    # seconds: three binaries, one with two tests whose first loads once, its placement's line in
    # the middle of its line and its model's after it, and whose second runs about 2 s before
    # its whole line comes, as libtest prints a test that prints nothing, one whose test runs
    # itself again in a child process (its own `test` line and `test result:` inside the
    # parent's test, as attention_set_cost_gpu's do) and loads the first binary's configuration
    # once in the child and once after it.
    $transcript = "$tmp\transcript.txt"
    $load = 'ignis.gpu_profile.load: artifact=m.ninfer device_bytes=1 host_mapped_bytes=0 fp8_bytes=0 tensors=1'
    $model = 'ignis.gpu_profile.load: model=m artifact=m.ninfer lanes=1'
    Set-Content -Path $transcript -Encoding ascii -Value @(
        'E|     Running tests\a_gpu.rs (target\x86_64-pc-windows-msvc\debug\deps\a_gpu-0123456789abcdef.exe)',
        'O|running 2 tests', "O|test a_first ... $load seconds=1.500", "E|$model seconds=2.250", 'O|ok', 'W|3', 'O|test a_second ... ok',
        'O|test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.75s',
        'E|     Running tests\b_gpu.rs (target\x86_64-pc-windows-msvc\debug\deps\b_gpu-00112233445566aa.exe)',
        'O|running 1 test', 'O|test b_child ... ', 'O|running 1 test', "O|test b_child ... $model seconds=4.000", 'O|ok',
        'O|test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 4.00s',
        "E|$model seconds=1.000", 'O|ok',
        'O|test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.00s',
        'E|     Running unittests src\lib.rs (target\x86_64-pc-windows-msvc\debug\deps\ignis_core-fedcba9876543210.exe)',
        'O|running 0 tests', 'O|test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out; finished in 0.00s',
        'E|   Doc-tests ignis_core', 'O|test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s')
    if (-not $ninferRuns) {
        Invoke-Profile @() @{ STUB_TRANSCRIPT = $transcript }
        Assert-Code "profile, a pass" 0
        Assert-That ($calls.Count -eq 7 -and (Compare-Object $builds $calls[0..3] -SyncWindow 0).Count -eq 0 -and $calls[4] -eq "kernel -Test $on" -and
            $calls[5] -like "cargo test -p ignis-artifact * --ignored --nocapture $on" -and $calls[6] -like "cargo test --workspace * $on") "profile, a pass: the stages are not as expected:`n$($calls -join "`n")"
        Assert-That ((Get-Field "$state\lock-seen.json" pid) -eq [string]$childPid) "profile, a pass: the stages ran without the lock under the profile's pid"
        Assert-That (-not (Test-Path $Lock) -and -not (Test-Path $Marker)) "profile, a pass: the lock or the marker outlived the run"
        # The sweep's output on its way out, and what the summary makes of it: the binary that
        # ran tests, its two tests and its one load, the line naming model=, whose two lines'
        # seconds (1.5 + 2.25 s) are its load seconds, each test's own.
        Assert-Says "profile, a pass" "test a_second ... ok"
        Assert-Says "profile, a pass" "GPU profile: wall time per test binary"
        Assert-That ($out -match '(?m)\s2\s+1\s+0\s+0\s+3[.,]8\s+a_gpu\r?$') "profile, a pass: no row of a_gpu with 2 tests, 1 load, no repeat and 3.8 s of loads in:`n$out"
        Assert-That ($out -match '(?m)\s1\s+a_gpu: a_first\r?$' -and $out -match '(?m)\s0\s+a_gpu: a_second\r?$') "profile, a pass: the loads are not each test's own in:`n$out"
        # The pause is a_second's, which ran before its line came, not a_first's.
        $aFirst = [double](([regex]::Match($out, '(?m)^\s+([0-9]+[.,][0-9])\s+1\s+a_gpu: a_first\r?$').Groups[1].Value) -replace ',', '.')
        $aSecond = [double](([regex]::Match($out, '(?m)^\s+([0-9]+[.,][0-9])\s+0\s+a_gpu: a_second\r?$').Groups[1].Value) -replace ',', '.')
        Assert-That ($aSecond -ge 1.5 -and $aFirst -lt 1.5) "profile, a pass: a_second's time is not the pause before its line (a_first $aFirst s, a_second $aSecond s) in:`n$out"
        # The test that runs itself in a child: one test, its two loads (4 + 1 s), the one after
        # the child's `test result:` included, the second a repeat and their configuration the
        # earlier binary's.
        Assert-That ($out -match '(?m)\s1\s+2\s+1\s+1\s+5[.,]0\s+b_gpu\r?$') "profile, a pass: no row of b_gpu with 1 test, 2 loads, 1 repeat, 1 earlier and 5.0 s of loads in:`n$out"
        Assert-That ($out -match '(?m)\s2\s+b_gpu: b_child\r?$') "profile, a pass: b_child's loads are not its own in:`n$out"
        Assert-That ($out -notmatch 'ignis_core \(unit tests\)') "profile, a pass: a binary that ran no test is in the summary:`n$out"

        Invoke-Profile @() @{ STUB_SWEEP_RC = '101' }
        Assert-Code "profile, the sweep fails" 101
        Assert-Says "profile, the sweep fails" "GPU profile: stage wall time"
        Assert-That (-not (Test-Path $Lock) -and -not (Test-Path $Marker)) "profile, the sweep fails: the lock or the marker outlived the run"

        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test,b_gpu_test' }
        Assert-Code "profile, two tests" 0
        $named = "cargo test --workspace --exclude ignis-speech --features cuda --no-fail-fast -- --ignored --exact --test-threads=1 --nocapture"
        Assert-That ($calls.Count -eq 4 -and
            $calls[0] -eq "cargo test --workspace --exclude ignis-speech --features cuda --no-run --message-format=json-render-diagnostics $off" -and
            $calls[1] -eq "cargo test --workspace --exclude ignis-speech --features cuda -- --list --ignored --exact a_gpu_test b_gpu_test $on" -and
            $calls[2] -eq "$named a_gpu_test $on" -and $calls[3] -eq "$named b_gpu_test $on") "profile, two tests: the calls are not as expected:`n$($calls -join "`n")"
        Assert-Says "profile, two tests" "gpu test a_gpu_test"
        Assert-Says "profile, two tests" "gpu test b_gpu_test"
        Assert-That ((Get-Field "$state\lock-seen.json" command) -eq 'gpu-profile -Test a_gpu_test,b_gpu_test') "profile, two tests: the hold does not name them"
        Assert-That (-not (Test-Path $Lock) -and -not (Test-Path $Marker)) "profile, two tests: the lock or the marker outlived the run"

        # #710: each name is built, listed and run in the targets whose sources define it, a
        # test file's or a library's, the speech crate left out as the sweep leaves it.
        foreach ($crate in @(@('core', 'ignis-core', 'tests\named_gpu.rs', 'fn a_gpu_test() {'),
                @('server', 'ignis-server', 'src\lib.rs', 'async fn b_gpu_test() {'),
                @('speech', 'ignis-speech', 'tests\speech_gpu.rs', 'fn a_gpu_test() {'))) {
            New-Item -ItemType Directory -Force -Path (Split-Path "$tree\crates\$($crate[0])\$($crate[2])") | Out-Null
            Set-Content -Path "$tree\crates\$($crate[0])\Cargo.toml" -Encoding ascii -Value @('[package]', "name = `"$($crate[1])`"", '', '[features]', 'cuda = []')
            Set-Content -Path "$tree\crates\$($crate[0])\$($crate[2])" -Encoding ascii -Value @('#[test]', '#[ignore]', $crate[3], '}')
        }
        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test,b_gpu_test' }
        Assert-Code "profile, two tests in their own targets" 0
        $core = 'cargo test -p ignis-core --features cuda --test named_gpu'
        $server = 'cargo test -p ignis-server --features cuda --lib'
        $exact = '--no-fail-fast -- --ignored --exact --test-threads=1 --nocapture'
        Assert-That ($calls.Count -eq 6 -and $calls[0] -eq "$core --no-run --message-format=json-render-diagnostics $off" -and $calls[1] -eq "$server --no-run --message-format=json-render-diagnostics $off" -and
            $calls[2] -eq "$core -- --list --ignored --exact a_gpu_test b_gpu_test $on" -and
            $calls[3] -eq "$server -- --list --ignored --exact a_gpu_test b_gpu_test $on" -and
            $calls[4] -eq "$core $exact a_gpu_test $on" -and $calls[5] -eq "$server $exact b_gpu_test $on") "profile, two tests in their own targets: the calls are not as expected:`n$($calls -join "`n")"
        # #894: a named test's run needs the machine paths its targets name, and only those.
        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test,b_gpu_test'; IGNIS_SELFTEST_MODEL = '' }
        Assert-Code "profile, two tests whose targets name no machine path, none set" 0
        Add-Content -Path "$tree\crates\core\tests\named_gpu.rs" -Encoding ascii -Value '// reads IGNIS_SELFTEST_MODEL'
        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test,b_gpu_test'; IGNIS_SELFTEST_MODEL = '' }
        Assert-Code "profile, a named test's target names a machine path unset" 1
        Assert-Says "profile, a named test's target names a machine path unset" "IGNIS_SELFTEST_MODEL"
        Assert-That ($calls.Count -eq 0 -and -not (Test-Path $Lock)) "profile, a named test's target names a machine path unset: it built or took the lock:`n$($calls -join "`n")"
        Remove-Item -Recurse -Force "$tree\crates"

        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test' }
        Assert-Code "profile, a name that is no #[ignore]d test" 1
        Assert-That ($calls.Count -eq 2 -and (Get-LockedCalls).Count -eq 0) "profile, a name that is no #[ignore]d test: tests ran:`n$($calls -join "`n")"
        # The listing runs under the lock (it starts the `*_gpu-*` binaries the guards look for).
        Assert-That ($calls[1] -like "* --list * $on" -and -not (Test-Path $Lock) -and -not (Test-Path $Marker)) "profile, a name that is no #[ignore]d test: the listing ran without the lock, or the lock or the marker outlived the run:`n$($calls -join "`n")"
        Assert-Says "profile, a name that is no #[ignore]d test" "no #[ignore]d test is named 'b_gpu_test'"

        Invoke-Profile @('-Test', 'a_gpu_test,b_gpu_test') @{ STUB_LISTED = 'a_gpu_test,b_gpu_test'; STUB_FAIL_TEST = 'a_gpu_test' }
        Assert-That ($code -eq 5 -and $calls.Count -eq 3) "profile, the first named test fails: exit $code, not the test's 5, calls:`n$($calls -join "`n")"
        Assert-That (-not (Test-Path $Lock) -and -not (Test-Path $Marker)) "profile, a failed test: the lock or the marker outlived the run"
    }

    # #894: a machine path the run's tests read, unset, ends the run before the builds and the
    # lock, naming it.
    Invoke-Profile @() @{ IGNIS_SELFTEST_MODEL = '' }
    Assert-Code "profile, a machine path unset" 1
    Assert-Says "profile, a machine path unset" "IGNIS_SELFTEST_MODEL"
    Assert-That ($calls.Count -eq 0 -and -not (Test-Path "$state\lock-seen.json") -and -not (Test-Path $Lock)) "profile, a machine path unset: it built or took the lock:`n$($calls -join "`n")"

    # #710: a build that fails ends the run with its own code before the lock.
    Invoke-Profile @() @{ STUB_BUILD_RC = '7' }
    Assert-Code "profile, a build fails" 7
    Assert-That ($calls.Count -eq 2 -and $calls[1] -like '* --no-run *' -and -not (Test-Path "$state\lock-seen.json") -and -not (Test-Path $Lock)) "profile, a build fails: the run went on or took the lock:`n$($calls -join "`n")"

    Invoke-Profile @() @{ STUB_USED = '9000' }
    Assert-Code "profile, the preflight refuses" 1
    Assert-That ((Compare-Object $builds $calls -SyncWindow 0).Count -eq 0) "profile, the preflight refuses: a stage ran, or the builds did not:`n$($calls -join "`n")"
    Assert-That (-not (Test-Path $Lock)) "profile, the preflight refuses: the lock was left behind"
    # #906: every cargo call of the run (here the builds and the oracle's listing) under
    # CARGO_INCREMENTAL=0, and under the caller's value where it set one.
    $incremental = (@(Get-Content "$state\incremental.log" -ErrorAction SilentlyContinue | Sort-Object -Unique) -join ',')
    Assert-That ($incremental -eq 'incremental=0') "profile, no CARGO_INCREMENTAL: the cargo calls saw '$incremental', not 0"
    Invoke-Profile @() @{ STUB_USED = '9000'; CARGO_INCREMENTAL = '1' }
    Assert-Code "profile, the caller's CARGO_INCREMENTAL" 1
    $incremental = (@(Get-Content "$state\incremental.log" -ErrorAction SilentlyContinue | Sort-Object -Unique) -join ',')
    Assert-That ($incremental -eq 'incremental=1') "profile, the caller's CARGO_INCREMENTAL: the cargo calls saw '$incremental', not 1"

    # #904: with a manifest in the tree, the machine's check (gpu-plan --environment, for every
    # test file of the whole profile) runs after the builds, last before the lock; a short
    # verdict (exit 3) ends the run there, the lock not taken and no stage run, unless -RunShort.
    # A tree without the manifest, as in every case above, declares no need and runs no check.
    Set-Content -Path "$tree\mk\gpu-tests.txt" -Encoding ascii -Value '# the stand-in'
    $check = "cargo run --quiet -p ignis-gpu-plan --bin gpu-plan -- --environment --all $off"
    Invoke-Profile @() @{ STUB_ENV_RC = '3' }
    Assert-Code "profile, a short machine" 1
    Assert-Says "profile, a short machine" "the machine cannot host the run's tests now"
    Assert-That ($calls.Count -eq 5 -and (Compare-Object $builds $calls[0..3] -SyncWindow 0).Count -eq 0 -and $calls[4] -eq $check -and
        -not (Test-Path "$state\lock-seen.json") -and -not (Test-Path $Lock)) "profile, a short machine: it ran a stage or took the lock, or the check is not last before it:`n$($calls -join "`n")"
    if (-not $ninferRuns) {
        Invoke-Profile @('-RunShort') @{ STUB_ENV_RC = '3' }
        Assert-Code "profile, a short machine, -RunShort" 0
        Assert-Says "profile, a short machine, -RunShort" "-RunShort: running although the machine cannot host the run's tests now"
        Assert-That ($calls.Count -eq 8 -and $calls[4] -eq $check -and $calls[5] -eq "kernel -Test $on") "profile, a short machine, -RunShort: the stages are not as expected:`n$($calls -join "`n")"
        Invoke-Profile @() @{}
        Assert-Code "profile, a machine that hosts the run" 0
        Assert-That ($calls.Count -eq 8 -and $calls[4] -eq $check -and $calls[5] -eq "kernel -Test $on") "profile, a machine that hosts the run: the check is not last before the lock:`n$($calls -join "`n")"
    }
    Remove-Item "$tree\mk\gpu-tests.txt"

    $hold = Lock-Gpu -Command 'make start' -ProcessId $first.Id
    Set-Content -Path $Marker -Value 'another run'
    Invoke-Profile @('-WaitSeconds', '2')
    Assert-Code "profile, the lock held" 1
    Assert-That ($secs -ge 2) "profile, the lock held: it gave up after $secs s"
    Assert-Says "profile, the lock held" "GPU lock: waiting up to 2s for the card, held ($Lock) by pid $($first.Id)"
    Assert-Says "profile, the lock held" "the card is held ($Lock) by pid $($first.Id)"
    Assert-That ($calls.Count -eq 4 -and (Get-LockedCalls).Count -eq 0) "profile, the lock held: a stage ran:`n$($calls -join "`n")"
    Assert-That ((Get-Content $Marker -Raw -ErrorAction SilentlyContinue).Trim() -eq 'another run') "profile, the lock held: the marker another run owns was touched"
    Assert-That ((Get-Field $Lock pid) -eq [string]$first.Id) "profile, the lock held: it freed a lock it never held"
    Remove-Item $Marker
    Unlock-Gpu $hold
} finally {
    foreach ($p in $sleepers) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    if (Test-Path "$tmp\run\ignis-server.pid") {
        $left = Get-Process -Id ([int](Get-Content "$tmp\run\ignis-server.pid" -Raw)) -ErrorAction SilentlyContinue
        if ($left -and $left.ProcessName -eq 'stub-server') { Stop-Process -Id $left.Id -Force }
    }
    Get-Process -Name 'stub-server' -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$tmp*" } | Stop-Process -Force
    Start-Sleep -Milliseconds 500
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

if ($script:failed -gt 0) {
    Write-Host "gpu-lock-selftest (Windows): $($script:failed) failure(s)"
    exit 1
}
Write-Host "gpu-lock-selftest (Windows): ok"
