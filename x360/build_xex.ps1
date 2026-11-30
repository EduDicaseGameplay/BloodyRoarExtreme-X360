# Links the game XEX (x360\build\default.xex) from the compiled runtime (build_runtime.ps1) and the compiled game
# code (build_gen.ps1). The XEX holds code recompiled from your own default.xbe: never share it.
#   powershell -ExecutionPolicy Bypass -File x360\build_xex.ps1 [-Debug]
param([switch]$Debug)
$ErrorActionPreference = 'Stop'
$X = $env:XEDK
if (-not $X) { throw 'XEDK is not set: install the Xbox 360 SDK' }
$env:PATH = "$X\bin\win32;$env:PATH"
$env:LIB = "$X\lib\xbox"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$out = Join-Path $here 'build'
# v42: calls_local.py sends calls straight to __imp__sub_X unless sub_X is in hooks.txt. A function the runtime replaces
# that the list lacks (a hook added after the code was made) would be skipped: stop here instead.
$hooksTxt = Join-Path $here '..\pc-recomp\generated\game\hooks.txt'
if (Test-Path $hooksTxt) {
    $kept = @{}
    Get-Content $hooksTxt | ForEach-Object { $kept[$_.Trim()] = 1 }
    $missing = @()
    foreach ($o in Get-ChildItem "$out\rt" -Filter *.obj) {
        foreach ($line in (& dumpbin /nologo /symbols $o.FullName)) {
            if ($line -match 'External' -and $line -match 'SECT[0-9A-F]+\s.*\|\s*(sub_[0-9A-F]{8})\b' -and -not $kept[$matches[1]]) {
                $missing += "$($matches[1]) ($($o.Name))"
            }
        }
    }
    if ($missing) {
        $missing | ForEach-Object { Write-Host "hook not in hooks.txt: $_" }
        throw 'the runtime replaces functions the generated code calls directly: run x360\tools\hooks_list.ps1, then regs_build.py'
    }
}
$objs = @(Get-ChildItem "$out\rt" -Filter *.obj | ForEach-Object { $_.FullName }) +
        @(Get-ChildItem "$out\gen" -Filter *.obj | ForEach-Object { $_.FullName })
$libs = if ($Debug) { 'xapilibd.lib','d3d9d.lib','d3dx9d.lib','xgraphicsd.lib','xaudiod2.lib','xmcored.lib','xinput2d.lib','xboxkrnl.lib' }
        else { 'xapilib.lib','d3d9.lib','d3dx9.lib','xgraphics.lib','xaudio2.lib','xmcore.lib','xinput2.lib','xboxkrnl.lib' }
# /LTCG when build_gen.ps1 -Ltcg compiled the game code with /GL (the code generation of those files runs here)
$ltcgLink = @()
if (Test-Path "$out\gen\ltcg_on.txt") { $ltcgLink = @('/LTCG') }
& link /nologo @ltcgLink /DEBUG /OPT:REF /OPT:ICF /MAP:"$out\bre360.map" /OUT:"$out\bre360.exe" /PDB:"$out\bre360.pdb" @objs @libs 2>&1 | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw 'link failed' }
& imagexex /nologo /IN:"$out\bre360.exe" /OUT:"$out\default.xex"
if ($LASTEXITCODE -ne 0) { throw 'imagexex failed' }
Get-Item "$out\default.xex" | Select-Object FullName, Length
