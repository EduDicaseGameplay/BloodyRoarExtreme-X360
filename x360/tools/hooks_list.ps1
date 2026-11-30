# v42: lists the guest functions each runtime replaces (sub_XXXXXXXX defined by its own objects), for calls_local.py:
# a call to one of them must stay on the weak name sub_X, every other call can go straight to __imp__sub_X.
#   powershell -ExecutionPolicy Bypass -File x360\tools\hooks_list.ps1
# Writes x360\tools\hooks_360.txt (from x360\build\rt, build_runtime.ps1 first) and, when the PC reference build's
# objects exist, x360\tools\hooks_pc.txt (llvm-nm of pc-recomp\out\build\release). Run it again after adding a hook.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Resolve-Path (Join-Path $here '..\..')
$X = $env:XEDK
if (-not $X) { throw 'XEDK is not set: install the Xbox 360 SDK' }
$env:PATH = "$X\bin\win32;$env:PATH"

function DefinedSubs360($dir) {
    $names = @()
    foreach ($o in Get-ChildItem $dir -Filter *.obj) {
        foreach ($line in (& dumpbin /nologo /symbols $o.FullName)) {
            # External first: a second -match would replace $matches
            if ($line -match 'External' -and $line -match 'SECT[0-9A-F]+\s.*\|\s*(sub_[0-9A-F]{8})\b') { $names += $matches[1] }
        }
    }
    $names | Sort-Object -Unique
}

$rt = Join-Path $root 'x360\build\rt'
$h360 = DefinedSubs360 $rt
$h360 | Set-Content -Encoding ascii (Join-Path $here 'hooks_360.txt')
"360 runtime: $($h360.Count) functions replaced"

$pcobj = Join-Path $root 'pc-recomp\out\build\release'
$nm = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin\llvm-nm.exe'
if ((Test-Path $pcobj) -and (Test-Path $nm)) {
    $names = @()
    foreach ($o in Get-ChildItem $pcobj -Recurse -Filter *.obj | Where-Object { $_.Name -notmatch '^x86_recomp\.|^x86_func_mapping' }) {
        foreach ($line in (& $nm --defined-only --extern-only $o.FullName 2>$null)) {
            if ($line -match '\s[TtWw]\s+(sub_[0-9A-F]{8})$') { $names += $matches[1] }
        }
    }
    $hpc = $names | Sort-Object -Unique
    $hpc | Set-Content -Encoding ascii (Join-Path $here 'hooks_pc.txt')
    "PC runtime: $($hpc.Count) functions replaced"
} else {
    'PC reference objects or llvm-nm not found: hooks_pc.txt kept as it is'
}
