# The MSVC developer environment make gives every recipe (GitHub #893),
# written once into -Out as make assignments, which mk/os/windows.mk reads and
# exports. It holds what vcvars64.bat adds to the environment or changes in
# it: PATH as the prefix it prepends, the rest whole. Make cannot hold a name
# outside [A-Za-z0-9_], so such a name is left out; a $ in a value is doubled,
# a # escaped and a trailing backslash kept from joining the next line.
# __VSCMD_PREINIT_PATH, vcvars' copy of the PATH it started from, is left out
# too: it would pin the PATH of the shell that ran the first make.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File mk/windows/msvc-env.ps1 -Out <file> [-Vcvars <bat>]
#
# -Vcvars names the batch file (make's VCVARS); without it, the vcvars64.bat
# of the newest Visual Studio with the C++ tools, as kernel/build.ps1 finds
# it. With none, the file says so and imports nothing.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Vcvars
)
$ErrorActionPreference = "Stop"
if (-not [System.IO.Path]::IsPathRooted($Out)) { $Out = Join-Path (Get-Location).Path $Out }

if (-not $Vcvars) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($install) { $Vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat" }
    }
}

# `set` as cmd prints it, before and after the batch file, by name (the
# hashtables ignore case, as Windows does).
function Read-Set([string]$Line) {
    $vars = @{}
    foreach ($entry in (& $env:ComSpec /d /c $Line)) {
        if ($entry -match '^([^=]+)=(.*)$') { $vars[$Matches[1]] = $Matches[2] }
    }
    $vars
}

function ConvertTo-MakeValue([string]$Text) {
    $escaped = $Text.Replace('$', '$$').Replace('#', '\#')
    if ($escaped.EndsWith('\')) { $escaped += '$(MSVC_ENV_END)' }
    $escaped
}

$lines = @("# Written by mk/windows/msvc-env.ps1 (GitHub #893). Delete it to import again.")
if ($Vcvars -and (Test-Path $Vcvars)) {
    $before = Read-Set "set"
    $after = Read-Set "`"$Vcvars`" >nul 2>&1 && set"
    $lines += "# What $Vcvars adds to the environment."
    $lines += "export IGNIS_MSVC_ENV := $(ConvertTo-MakeValue $Vcvars)"
    foreach ($name in ($after.Keys | Sort-Object)) {
        $value = $after[$name]
        if ($before.ContainsKey($name) -and $before[$name] -ceq $value) { continue }
        if ($name -notmatch '^[A-Za-z_][A-Za-z0-9_]*$' -or $name -eq '__VSCMD_PREINIT_PATH') { continue }
        if ($name -eq 'PATH') {
            $was = $before['PATH']
            if ($was -and $value.EndsWith($was)) {
                $lines += "export PATH := $(ConvertTo-MakeValue $value.Substring(0, $value.Length - $was.Length))`$(PATH)"
                continue
            }
            $name = 'PATH'
        }
        $lines += "export $name := $(ConvertTo-MakeValue $value)"
    }
    # The toolset the import names: a make that finds its directory gone (an
    # update removed it) imports again.
    $tools = $after['VCToolsInstallDir']
    if ($tools -and (Test-Path $tools)) {
        $lines += "MSVC_ENV_TOOLS := $(ConvertTo-MakeValue ($tools.TrimEnd('\') -replace '\\', '/'))"
    }
    [Console]::Error.WriteLine("make: imported the MSVC developer environment from $Vcvars into $Out")
} else {
    $lines += "# No vcvars64.bat found (no Visual Studio with the C++ tools): nothing imported."
    $lines += "export IGNIS_MSVC_ENV := none"
    [Console]::Error.WriteLine("make: no vcvars64.bat found: no MSVC developer environment imported ($Out)")
}

$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
# LF line ends: a CR would end up in a value.
[System.IO.File]::WriteAllText($Out, (($lines -join "`n") + "`n"))
