# Check pieces of the port against run.c, bit for bit.
#
# For each dump piece, runs `bin/ref_dump <piece>` (run.c's own code, see
# tools/ref_dump.c) and `bin/llamada_dump <piece>` (the Ada port) on the
# same checkpoint and compares their output line by line.
#
# The "text" piece instead runs the two programs themselves, run_c.exe and
# llamada.exe, with the same command lines, and compares the bytes each
# writes to stdout and its exit code. Output goes through cmd's
# redirection into files, so PowerShell never re-encodes it.
#
#   .\scripts\check.ps1                   # every piece
#   .\scripts\check.ps1 -Piece kernels    # one piece
#
# Build first: `alr build` and `.\scripts\build-ref.ps1`.
param(
    [ValidateSet('all', 'weights', 'math', 'kernels', 'forward', 'generate',
                 'decode', 'text')]
    [string]$Piece = 'all',
    [string]$Checkpoint = 'models/stories15M.bin',
    [string]$Tokenizer = 'ref/llama2.c/tokenizer.bin',
    [int]$Show = 10   # mismatching lines to print per piece
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$all = 'weights', 'math', 'kernels', 'forward', 'generate', 'decode', 'text'
$pieces = if ($Piece -eq 'all') { $all } else { , $Piece }
$failed = 0

# Command lines for the "text" piece, after "<checkpoint> -z <tokenizer>".
# run.c's edge cases: default steps, 0, too many and negative steps (all
# mean seq_len), an explicit empty prompt, -p and -s (unused at -t 0),
# numbers as atof and atoi read them ("0.0", "abc" = 0, "12abc" = 12), a
# negative temperature (clamped to 0), and three usage errors.
$textCases = @(
    '-t 0',
    '-t 0 -n 1',
    '-t 0 -n 40',
    '-t 0 -n 0',
    '-t 0 -n 1000',
    '-t 0 -n -5',
    '-t 0 -i ""',
    '-t 0.0 -n 30 -p 0.5 -s 42',
    '-t abc -n 5',
    '-t -1 -n 5',
    '-t 0 -n 12abc',
    '-t 0 -n',
    '-t 0 -x 1',
    '-t 0 "" x'
)

function Invoke-ToFile([string]$Exe, [string]$ArgLine, [string]$File) {
    cmd /c "$Exe $ArgLine > $File 2>nul"
    return $LASTEXITCODE
}

function Test-Text {
    New-Item -ItemType Directory -Force out | Out-Null
    $bad = 0
    foreach ($case in $textCases) {
        $argLine = "$Checkpoint -z $Tokenizer $case"
        $cExit = Invoke-ToFile 'bin\run_c.exe' $argLine 'out\text_c.out'
        $aExit = Invoke-ToFile 'bin\llamada.exe' $argLine 'out\text_ada.out'
        $c = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\text_c.out'))
        $a = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\text_ada.out'))
        $same = ($cExit -eq $aExit) -and
                [Linq.Enumerable]::SequenceEqual([byte[]]$c, [byte[]]$a)
        if (-not $same) {
            $at = 0
            while ($at -lt [Math]::Min($c.Length, $a.Length) -and $c[$at] -eq $a[$at]) { $at++ }
            Write-Host ("  {0}: run.c exit {1}, {2} bytes; llamada exit {3}, {4} bytes; first difference at byte {5}" -f
                        $case, $cExit, $c.Length, $aExit, $a.Length, $at)
            $bad++
        }
    }
    return @($bad, $textCases.Count)
}

foreach ($p in $pieces) {
    if ($p -eq 'text') {
        $bad, $n = Test-Text
        if ($bad) {
            Write-Host ("FAIL {0,-8} {1} of {2} command lines differ" -f $p, $bad, $n)
            $failed++
        } else {
            Write-Host ("OK   {0,-8} {1} command lines give run.c's bytes and exit code" -f $p, $n)
        }
        continue
    }

    $c = @(& bin/ref_dump.exe $p $Checkpoint $Tokenizer)
    if ($LASTEXITCODE) { throw "ref_dump $p failed" }
    $ada = @(& bin/llamada_dump.exe $p $Checkpoint $Tokenizer)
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
# Exit explicitly: otherwise a script returns the exit code of the last
# program it ran, here a deliberate usage error in the "text" piece.
if ($failed) { exit 1 }
exit 0
