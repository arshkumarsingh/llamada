# Milestone 1 check: the Ada loader must see exactly the bits run.c sees.
# Compares `llamada --dump-weights` with tools/ref_dump.c line by line.
param([string]$Checkpoint = 'models/stories15M.bin')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$c = @(& bin/ref_dump.exe $Checkpoint)
if ($LASTEXITCODE) { throw 'ref_dump failed' }
$ada = @(& bin/llamada.exe $Checkpoint --dump-weights)
if ($LASTEXITCODE) { throw 'llamada failed' }

$bad = 0
$n = [Math]::Max($c.Count, $ada.Count)
for ($i = 0; $i -lt $n; $i++) {
    if ($c[$i] -cne $ada[$i]) {
        Write-Host "line $($i + 1)"
        Write-Host "  run.c   : $($c[$i])"
        Write-Host "  llamada : $($ada[$i])"
        $bad++
    }
}
if ($bad) {
    Write-Host "MISMATCH: $bad of $n lines differ"
    exit 1
}
Write-Host "OK: all $n lines match run.c bit for bit"
