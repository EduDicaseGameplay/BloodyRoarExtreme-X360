# Compiles the recompiled game code (pc-recomp/generated/game) for the Xbox 360 into x360\build\gen\*.obj.
# The code comes from your own default.xbe: never share the objects or anything linked from them.
#   powershell -ExecutionPolicy Bypass -File x360\build_gen.ps1 [-Debug] [-Ltcg]
# -Ltcg: /GL (whole program optimization), linked with /LTCG by build_xex.ps1, so the compiler may expand small
# recompiled functions in callers in other files (the JSRF and MC3 ports link this way). Measured on Bloody Roar Extreme
# (2026-11-30): instructions 2,181,104 -> 2,180,641 and bl 66,910 -> 65,900 in the .pe, so it is off by default. Files the
# VS2010 compiler fails on at link time leave /GL (x360\tools\ltcg_skip.txt, written by x360\tools\ltcg_loop.py).
param([switch]$Debug, [switch]$Ltcg)
$ErrorActionPreference = 'Stop'
$X = $env:XEDK
if (-not $X) { throw 'XEDK is not set: install the Xbox 360 SDK' }
$env:PATH = "$X\bin\win32;$env:PATH"
$env:INCLUDE = "$X\include\xbox"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$gen = Resolve-Path (Join-Path $here '..\pc-recomp\generated\game')
$obj = Join-Path $here 'build\gen'
New-Item -ItemType Directory -Force $obj | Out-Null

$opt = if ($Debug) { '/Od','/Zi','/D_DEBUG' } else { '/O2','/Ou','/DNDEBUG' }
# generated code: unused labels and variables, narrowing and unary minus on unsigned are expected there
$flags = @('/nologo','/c','/MP','/EHs','/bigobj','/GF','/Gy','/D_XBOX','/TP',
           '/wd4102','/wd4244','/wd4101','/wd4146','/wd4800',
           "/I$here\runtime", "/I$gen", "/Fo$obj\\") + $opt
$files = Get-ChildItem $gen -Filter *.cpp | ForEach-Object { $_.FullName }
$skipFile = Join-Path $here 'tools\ltcg_skip.txt'
$noGl = @()
if (Test-Path $skipFile) { $noGl = Get-Content $skipFile | Where-Object { $_.Trim() } | ForEach-Object { "x86_recomp.$($_.Trim()).cpp" } }
$useGl = $Ltcg -and -not $Debug
$whole = @($files | Where-Object { $useGl -and $noGl -notcontains (Split-Path $_ -Leaf) })
$plain = @($files | Where-Object { -not ($whole -contains $_) })
# build_xex.ps1 links with /LTCG only when this file says some objects need it
$flag = Join-Path $obj 'ltcg_on.txt'
if ($whole.Count) { Set-Content -Path $flag -Value 'gl' } elseif (Test-Path $flag) { Remove-Item $flag }
$t = Measure-Command {
    $out = ''; $global:LASTEXITCODE = 0
    if ($whole.Count) { $out = & cl @flags '/GL' $whole 2>&1 | Out-String }
    if ($LASTEXITCODE -eq 0 -and $plain.Count) { $out += & cl @flags $plain 2>&1 | Out-String }
}
$bad = $out -split "`n" | Where-Object { $_ -match ': (fatal )?error |: warning ' }
if ($bad) { $bad | Select-Object -First 40 | ForEach-Object { Write-Host $_.Trim() } }
if ($LASTEXITCODE -ne 0) { throw 'compile failed' }
"compiled $($files.Count) files in $([int]$t.TotalSeconds) s ($($whole.Count) with /GL)"
