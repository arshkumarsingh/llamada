# Check pieces of the port against run.c, bit for bit.
#
# For each dump piece, runs `bin/ref_dump <piece>` (run.c's own code, see
# tools/ref_dump.c) and `bin/llamada_dump <piece>` (the Ada port) on the
# same checkpoint and compares their output line by line.
#
# The "text" piece instead runs the two programs themselves, run_c.exe and
# llamada.exe, with the same command lines, and compares the bytes each
# writes to stdout and its exit code. Output goes through cmd's
# redirection into files, so PowerShell never re-encodes it. Non-ASCII
# prompts are compared with run_c_utf8.exe instead, run.c built to run
# with a UTF-8 code page: llamada reads its arguments as UTF-8, and
# run_c.exe would get them in the ANSI code page.
#
#   .\scripts\check.ps1                   # every piece
#   .\scripts\check.ps1 -Piece kernels    # one piece
#
# Build first: `alr build` and `.\scripts\build-ref.ps1`.
param(
    [ValidateSet('all', 'weights', 'math', 'kernels', 'forward', 'generate',
                 'sample', 'decode', 'encode', 'text')]
    [string]$Piece = 'all',
    [string]$Checkpoint = 'models/stories15M.bin',
    [string]$Tokenizer = 'ref/llama2.c/tokenizer.bin',
    [int]$Show = 10   # mismatching lines to print per piece
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$all = 'weights', 'math', 'kernels', 'forward', 'generate', 'sample', 'decode',
       'encode', 'text'
$pieces = if ($Piece -eq 'all') { $all } else { , $Piece }
$failed = 0

# Command lines for the "text" piece, after "<checkpoint> -z <tokenizer>".
# run.c's edge cases: default steps, 0, too many and negative steps (all
# mean seq_len), an explicit empty prompt, -p and -s (unused at -t 0),
# numbers as atof and atoi read them ("0.0", "abc" = 0, "12abc" = 12), a
# negative temperature (clamped to 0), three usage errors, then prompts:
# ordinary, cut short by -n, leading, trailing and doubled spaces, quotes
# and punctuation, the special tokens' text. Then sampling, always with a
# seed (no -s, or -s 0, means time(NULL)): top-p by default and with -p 2
# (both 0.9, so the two must print the same), with a prompt, sample_mult
# (-p 1, -p 0), -p -1 (0.9 again), temperatures from 0.01 to 2, 1e30
# (every probability equal: the choice rests on qsort's order of ties),
# and seeds as atoi reads them (-5 is 2^64 - 5; 12abc; an int overflow).
# Last, -t and -p too big for a float (1e40) or a double (1e999): C has
# infinities where llamada has the largest float, with the same output;
# and -t 8e-38, where softmax's x - max overflows to -infinity (exp 0).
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
    '-t 0 "" x',
    '-t 0 -i "Once upon a time"',
    '-t 0 -n 60 -i "One day, Tom and his dog went to the park"',
    '-t 0 -n 4 -i "One day, Tom and his dog went to the park"',
    '-t 0 -n 40 -i " leading,  doubled  and trailing spaces "',
    '-t 0 -n 40 -i "Sam said \"hello!\" (twice), then left; 3 + 4 = 7."',
    '-t 0 -n 30 -i "x"',
    '-t 0 -n 30 -i "<s>"',
    '-t 0 -n 30 -i "</s> <unk> <0x0A>"',
    '-t 1 -s 42',
    '-t 1 -p 2 -s 42',
    '-t 1 -s 42 -n 60 -i "Once upon a time"',
    '-t 0.8 -p 0.9 -s 7 -n 100',
    '-t 1 -p 1 -s 7 -n 60',
    '-t 1 -p 0 -s 7 -n 60',
    '-t 1 -p -1 -s 7 -n 60',
    '-t 1.5 -p 0.5 -s 123 -n 60',
    '-t 0.01 -s 5 -n 60',
    '-t 2 -s 1 -n 60',
    '-t 1e30 -s 11 -n 30',
    '-t 1 -s -5 -n 40',
    '-t 1 -s 12abc -n 40',
    '-t 1 -s 99999999999 -n 40',
    '-t 1e40 -s 11 -n 30',
    '-t 1e999 -s 11 -n 30',
    '-t -1e999 -n 20',
    '-t 1 -p 1e999 -s 7 -n 30',
    '-t 1 -p -1e40 -s 7 -n 30',
    '-t 8e-38 -s 1 -n 30'
)

# Command lines for run_c_utf8.exe: one ASCII line, to show the manifest
# changes nothing else, then prompts with 2-, 3- and 4-byte characters. The
# characters are built from code points, so this file reads the same
# whatever encoding PowerShell assumes for it. A character the vocabulary
# lacks (the dog) falls back to byte tokens, which safe_printf then skips.
$e = [char]0xE9; $i = [char]0xEF
$dog = [char]::ConvertFromUtf32(0x1F436)
$nihongo = -join [char[]](0x65E5, 0x672C, 0x8A9E)
$utf8Cases = @(
    '-t 0 -n 40',
    "-t 0 -n 30 -i ""caf$e""",
    "-t 0 -n 40 -i ""na${i}ve r${e}sum${e}""",
    "-t 0 -n 30 -i ""$nihongo""",
    "-t 0 -n 40 -i ""Lily saw a $dog and smiled""",
    "-t 1 -p 0.95 -s 3 -n 60 -i ""caf$e"""
)

function Invoke-ToFile([string]$Exe, [string]$ArgLine, [string]$File) {
    cmd /c "$Exe $ArgLine > $File 2>nul"
    return $LASTEXITCODE
}

function Test-Text {
    New-Item -ItemType Directory -Force out | Out-Null
    $bad = 0
    $runs = @($textCases | ForEach-Object { , @('bin\run_c.exe', $_) }) +
            @($utf8Cases | ForEach-Object { , @('bin\run_c_utf8.exe', $_) })
    foreach ($run in $runs) {
        $ref, $case = $run
        $argLine = "$Checkpoint -z $Tokenizer $case"
        $cExit = Invoke-ToFile $ref $argLine 'out\text_c.out'
        $aExit = Invoke-ToFile 'bin\llamada.exe' $argLine 'out\text_ada.out'
        $c = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\text_c.out'))
        $a = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\text_ada.out'))
        $same = ($cExit -eq $aExit) -and
                [Linq.Enumerable]::SequenceEqual([byte[]]$c, [byte[]]$a)
        if (-not $same) {
            $at = 0
            while ($at -lt [Math]::Min($c.Length, $a.Length) -and $c[$at] -eq $a[$at]) { $at++ }
            Write-Host ("  {0} vs {1}: run.c exit {2}, {3} bytes; llamada exit {4}, {5} bytes; first difference at byte {6}" -f
                        $case, $ref, $cExit, $c.Length, $aExit, $a.Length, $at)
            $bad++
        }
    }
    return @($bad, $runs.Count)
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
