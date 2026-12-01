# Check pieces of the port against run.c, bit for bit.
#
# For each piece, runs `bin/ref_dump <piece>` (run.c's own code, see
# tools/ref_dump.c) and `bin/llamada_dump <piece>` (the Ada port) on the
# same checkpoint and compares their output line by line.
#
#   .\scripts\check.ps1                   # every piece
#   .\scripts\check.ps1 -Piece kernels    # one piece
#
# Build first: `alr build` and `.\scripts\build-ref.ps1`.
param(
    [ValidateSet('all', 'weights', 'math', 'kernels', 'forward', 'generate')]
    [string]$Piece = 'all',
    [string]$Checkpoint = 'models/stories15M.bin',
    [int]$Show = 10   # mismatching lines to print per piece
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$pieces = if ($Piece -eq 'all') { 'weights', 'math', 'kernels', 'forward', 'generate' } else { , $Piece }
$failed = 0

foreach ($p in $pieces) {
    $c = @(& bin/ref_dump.exe $p $Checkpoint)
    if ($LASTEXITCODE) { throw "ref_dump $p failed" }
    $ada = @(& bin/llamada_dump.exe $p $Checkpoint)
    if ($LASTEXITCODE) { throw "llamada_dump $p failed" }

    $n = [Math]::Max($c.Count, $ada.Count)
    $bad = 0
    for ($i = 0; $i -lt $n; $i++) {
        if ($c[$i] -cne $ada[$i]) {
            if ($bad -lt $Show) {
                Write-Host "  line $($i + 1)"
                Write-Host "    run.c   : $($c[$i])"
                Write-Host "    llamada : $($ada[$i])"
            }
            $bad++
        }
    }
    if ($bad) {
        Write-Host ("FAIL {0,-8} {1} of {2} lines differ" -f $p, $bad, $n)
        $failed++
    } else {
        Write-Host ("OK   {0,-8} {1} lines match run.c bit for bit" -f $p, $n)
    }
}
if ($failed) { exit 1 }
