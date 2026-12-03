# The speed experiment: run.c against the Ada port built four ways, all
# with the release build's switches (-O3 -gnatn, contracts off):
#
#   checks      Ada's run-time checks on (index, range, overflow,
#               division, ...), as `alr build --release` builds llamada
#   suppressed  every check suppressed (-gnatp), proved or not
#   proved      checks suppressed only in Llamada.Generic_Kernels, the code
#               GNATprove proves cannot fail them (check.ps1's "prove"
#               piece); the engine, sampler and tokenizer keep theirs
#   proved_pre  as "proved", with every precondition checked: the kernels
#               are proved only for callers that meet their preconditions,
#               which nothing proves of the engine's calls
#
# Each variant is built from a copy of src/ in out/speed/<variant>/, with
# its own objects, so nothing here touches obj/ or bin/ (it only runs
# bin/run_c.exe). "proved" is that copy with pragma Suppress (All_Checks)
# added to each generic body in Llamada.Generic_Kernels. It has to be
# inside each one: GNAT compiles an instance's body with the suppression
# in force where the instance is made (in Shapes, in llamada's main), and
# one pragma in the enclosing package body changes nothing.
#
# Before timing, it confirms each binary is what its name says, by counting
# calls to GNAT's check-failure routines (__gnat_rcheck_*) per function in
# its disassembly, and the "failed precondition" messages of the kernels
# compiled into it; and that each still gives run.c's output: check.ps1's
# "text" piece (run.c's bytes and exit code on 48 command lines), and the
# error paths (missing, truncated and malformed checkpoints), which must
# give the "checks" build's message and exit code.
#
# Timing runs rounds: in each, every program runs once per workload, in an
# order rotated from round to round. Each Ada build's speed is its ratio to
# run.c's in the same round, since this laptop's speed drifts (up to 4x
# for the same binary). "checks" runs twice per round under two names, an
# A/A pair: their difference is the noise floor. Every timed run's output
# must match run.c's.
#
#   .\scripts\speed.ps1                 # build, verify, time 10 rounds
#   .\scripts\speed.ps1 -Rounds 20
#   .\scripts\speed.ps1 -Rounds 0       # build and verify only
#
# Needs alr on the PATH and bin/run_c.exe (scripts/build-ref.ps1). Run
# nothing else meanwhile.
param(
    [int]$Rounds = 10,
    [string]$Checkpoint = 'models/stories15M.bin',
    [string]$Tokenizer = 'ref/llama2.c/tokenizer.bin'
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

if (-not (Get-Command alr -ErrorAction SilentlyContinue)) { throw 'alr is not on the PATH' }
if (-not (Test-Path bin\run_c.exe)) { throw 'no bin\run_c.exe: run scripts\build-ref.ps1' }

# Alire's release profile, as config/llamada_config.gpr lists it after
# `alr build --release`; pinned, so the variants don't depend on which
# profile alr built last.
$releaseSwitches = @('-O3', '-gnatn', '-ffunction-sections', '-fdata-sections', '-gnatW8')

$variants = [ordered]@{
    checks     = @{ Switches = @();         SuppressKernels = $false; CheckPre = $false }
    suppressed = @{ Switches = @('-gnatp'); SuppressKernels = $false; CheckPre = $false }
    proved     = @{ Switches = @();         SuppressKernels = $true;  CheckPre = $false }
    proved_pre = @{ Switches = @();         SuppressKernels = $true;  CheckPre = $true }
}

# Where "proved" adds pragma Suppress (All_Checks): first in each generic
# body (Vector_Ops, Matmul, Rotate, Rope, Attention, and the backward
# kernels' own: the two backward matmuls, Rope_Backward and
# Attention_Backward, which llamada doesn't call yet). Each anchor must
# occur exactly once.
$suppress = 'pragma Suppress (All_Checks);  --  proved: no check here can fail'
$kernelEdits = @(
    @("   package body Vector_Ops is`n", "      $suppress`n"),
    @("   procedure Matmul (Xout : out Out_Vector; X : In_Vector; W : Weights) is`n",
      "      $suppress`n"),
    @("      Fcr, Fci : Real)`n   is`n", "      $suppress`n"),
    @("   is`n      procedure Rotate_Q is new", "      $suppress`n"),
    @("   is`n      package Att_Ops is new Vector_Ops", "      $suppress`n"),
    @("   procedure Matmul_Backward_Input`n     (DX : out In_Vector; DXout : Out_Vector; W : Weights)`n   is`n",
      "      $suppress`n"),
    @("   procedure Matmul_Backward_Weights`n     (DW : in out Weights; DXout : Out_Vector; X : In_Vector)`n   is`n",
      "      $suppress`n"),
    @("   is`n      procedure Turn_Q is new", "      $suppress`n"),
    @("   procedure Attention_Backward`n     (DQ           : out Q_Vector;`n", "      $suppress`n")
)

function Build-Variant([string]$Name, $V) {
    $dir = Join-Path $PWD "out\speed\$Name"
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    New-Item -ItemType Directory -Force (Join-Path $dir 'src') | Out-Null
    Copy-Item src\*.ads, src\*.adb (Join-Path $dir 'src')
    if ($V.SuppressKernels) {
        $file = Join-Path $dir 'src\llamada-generic_kernels.adb'
        $text = [IO.File]::ReadAllText($file).Replace("`r`n", "`n")
        foreach ($e in $kernelEdits) {
            $anchor, $line = $e
            $n = ([regex]::Matches($text, [regex]::Escape($anchor))).Count
            if ($n -ne 1) { throw "llamada-generic_kernels.adb: '$($anchor.Trim())' found $n times" }
            # After the anchor's first line ends ("is"), before the next.
            $at = $text.IndexOf($anchor)
            $cut = $text.IndexOf("is`n", $at) + 3
            $text = $text.Insert($cut, $line)
        }
        [IO.File]::WriteAllText($file, $text)
    }
    $adc = [IO.File]::ReadAllText((Join-Path $PWD 'llamada.adc'))
    if ($V.CheckPre) { $adc += "`npragma Assertion_Policy (Pre => Check);`n" }
    [IO.File]::WriteAllText((Join-Path $dir 'speed.adc'), $adc)
    $switches = (@($releaseSwitches) + @($V.Switches) | ForEach-Object { """$_""" }) -join ', '
    $gpr = @"
--  Generated by scripts/speed.ps1: llamada.gpr's build, in this directory.
project Speed is
   for Source_Dirs use ("src");
   for Object_Dir use "obj";
   for Exec_Dir use ".";
   for Main use ("llamada_main.adb");
   package Builder is
      for Executable ("llamada_main.adb") use "llamada";
   end Builder;
   package Compiler is
      for Default_Switches ("Ada") use ($switches);
      for Local_Configuration_Pragmas use "speed.adc";
   end Compiler;
   package Binder is
      for Switches ("Ada") use ("-Es");
   end Binder;
end Speed;
"@
    [IO.File]::WriteAllText((Join-Path $dir 'speed.gpr'), $gpr)
    # Through cmd into a file: Windows PowerShell 5.1 turns a native
    # program's stderr into errors, which 'Stop' makes fatal.
    cmd /c "alr exec -- gprbuild -P ""$dir\speed.gpr"" -p -j0 -q > ""$dir\build.log"" 2>&1"
    if ($LASTEXITCODE) {
        Get-Content "$dir\build.log" | Select-Object -Last 20 | ForEach-Object { Write-Host "  $_" }
        throw "building $Name failed"
    }
    return "out\speed\$Name\llamada.exe"
}

# Calls (or jumps) to __gnat_rcheck_* per function of a program, from its
# disassembly: each is a check that can fail there. Not counted: explicit
# raise statements (Ada.Numerics' domain errors, in its instance in Math)
# and finalization's Program_Error, which no pragma Suppress removes.
function Get-CheckSites([string]$Exe) {
    $asm = "$Exe.asm"
    cmd /c "alr exec -- objdump -d ""$Exe"" > ""$asm"" 2>nul"
    if ($LASTEXITCODE) { throw "objdump $Exe failed" }
    $sites = @{}
    $fn = $null
    foreach ($l in [IO.File]::ReadLines((Join-Path $PWD $asm))) {
        if ($l -match '^[0-9a-f]+ <(.+)>:$') { $fn = $Matches[1]; continue }
        if ($fn -and $l -match '\s(call|jmp)\s.*<__gnat_rcheck_(\w+)>' -and
            $Matches[2] -notmatch 'Explicit_Raise|Finalize_Raised_Exception') {
            $sites[$fn] = 1 + [int]$sites[$fn]
        }
    }
    return $sites
}

# A failed precondition raises through another routine, with a message
# naming where the precondition is: count those of the kernels.
function Get-KernelPreconditions([string]$Exe) {
    $text = [IO.File]::ReadAllText((Join-Path $PWD $Exe), [Text.Encoding]::GetEncoding(28591))
    return ([regex]::Matches($text, 'failed precondition from llamada-generic_kernels')).Count
}

function Get-Sum($Sites, [string]$Pattern) {
    $n = 0
    foreach ($k in $Sites.Keys) { if ($k -match $Pattern) { $n += $Sites[$k] } }
    return $n
}

# Function names: the port's own code; the kernels' instances that stay
# out of line (the Matmuls and Vector_Ops' subprograms of Shapes, and the
# sampler's); Forward, into which -gnatn inlines the other kernels; and
# the loader and tokenizer, which no variant but "suppressed" changes.
$ours = '^(_ada_)?llamada'
$kernels = '__(shape|sampling)__(matmul|\w+_ops__)'
$forward = '__engine__forward\b'
$unproved = '^llamada__(model|tokenizer)__'

New-Item -ItemType Directory -Force out\speed | Out-Null
$failed = 0
$exes = [ordered]@{}
$sites = @{}
$pres = @{}
foreach ($name in $variants.Keys) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    $exes[$name] = Build-Variant $name $variants[$name]
    $sites[$name] = Get-CheckSites $exes[$name]
    $pres[$name] = Get-KernelPreconditions $exes[$name]
    Write-Host ("built {0,-11} {1,4} check sites in the port's code: {2,3} in out-of-line kernels, {3,3} in Forward, {4,3} in the loader and tokenizer; {5,3} kernel preconditions ({6:n0} s)" -f
                $name, (Get-Sum $sites[$name] $ours), (Get-Sum $sites[$name] $kernels),
                (Get-Sum $sites[$name] $forward), (Get-Sum $sites[$name] $unproved),
                $pres[$name], $t.Elapsed.TotalSeconds)
}

# Each build is what its name says.
$c = $sites.checks
$expect = @(
    @('checks has checks in the kernels', ((Get-Sum $c $kernels) -gt 0)),
    @('suppressed has none in the port', ((Get-Sum $sites.suppressed $ours) -eq 0))
)
foreach ($name in 'proved', 'proved_pre') {
    $s = $sites[$name]
    $expect += , @("$name has none in the out-of-line kernels", ((Get-Sum $s $kernels) -eq 0))
    $expect += , @("$name has fewer in Forward", ((Get-Sum $s $forward) -lt (Get-Sum $c $forward)))
    # (Checking preconditions adds sites: their expressions have checks.)
    $expect += , @("$name keeps the loader's and tokenizer's",
                   ((Get-Sum $s $unproved) -ge (Get-Sum $c $unproved)))
}
foreach ($name in 'checks', 'suppressed', 'proved') {
    $expect += , @("$name checks no kernel precondition", ($pres[$name] -eq 0))
}
$expect += , @('proved_pre checks the kernels'' preconditions', ($pres.proved_pre -gt 0))
foreach ($e in $expect) {
    if (-not $e[1]) { Write-Host "FAIL build: $($e[0]) is false"; $failed++ }
}

# Each build gives run.c's output, and the "checks" build's errors.
$probe = [IO.File]::ReadAllBytes((Join-Path $PWD $Checkpoint))
[IO.File]::WriteAllBytes((Join-Path $PWD 'out\speed\truncated.bin'), [byte[]]$probe[0..999999])
[IO.File]::WriteAllBytes((Join-Path $PWD 'out\speed\header_only.bin'), [byte[]]$probe[0..27])
$huge = [byte[]]$probe[0..27]
[Array]::Copy([BitConverter]::GetBytes([int]100000000), 0, $huge, 24, 4)   # seq_len
[IO.File]::WriteAllBytes((Join-Path $PWD 'out\speed\huge_seq.bin'), $huge)
$errorPaths = 'models\nope.bin', 'out\speed\truncated.bin', 'out\speed\header_only.bin',
              'out\speed\huge_seq.bin', $Tokenizer, 'README.md'
function Get-ErrorPath([string]$Exe, [string]$Ckpt) {
    cmd /c "$Exe $Ckpt -z $Tokenizer -t 0 > out\speed\error.out 2> out\speed\error.err"
    return "exit $LASTEXITCODE`: " + ((Get-Content out\speed\error.err) -join ' | ')
}
$expected = @{}
foreach ($ckpt in $errorPaths) { $expected[$ckpt] = Get-ErrorPath $exes.checks $ckpt }
foreach ($name in $exes.Keys) {
    $text = @(& .\scripts\check.ps1 -Piece text -Llamada $exes[$name] *>&1 | ForEach-Object { "$_" })
    $textOk = ($LASTEXITCODE -eq 0)
    $errorsBad = @($errorPaths | Where-Object { (Get-ErrorPath $exes[$name] $_) -ne $expected[$_] })
    if ($textOk -and -not $errorsBad.Count) {
        Write-Host ("OK   {0,-11} {1}; {2} error paths as in checks" -f
                    $name, ($text[-1] -replace '^OK\s+text\s+', ''), $errorPaths.Count)
    } else {
        $text | ForEach-Object { Write-Host "  $_" }
        foreach ($ckpt in $errorsBad) {
            Write-Host "  $ckpt`: checks $($expected[$ckpt]); $name $(Get-ErrorPath $exes[$name] $ckpt)"
        }
        Write-Host "FAIL $name gives other output"
        $failed++
    }
}
if ($failed) { exit 1 }
if ($Rounds -le 0) { exit 0 }

$workloads = [ordered]@{ greedy = '-t 0'; sampled = '-t 1 -p 0.9 -s 42' }
$programs = @(, @('run.c', 'bin\run_c.exe')) +
            @($exes.Keys | ForEach-Object { , @($_, $exes[$_]) }) +
            @(, @('checks (A/A)', $exes.checks))

# One run: its speed, as the program reports it on stderr (tokens after the
# first, per second), and whether its output is run.c's.
function Measure-Run([string]$Exe, [string]$Workload) {
    cmd /c "$Exe $Checkpoint -z $Tokenizer $($workloads[$Workload]) > out\speed\run.out 2> out\speed\run.err"
    if ($LASTEXITCODE) { throw "$Exe exited with $LASTEXITCODE" }
    $line = Get-Content out\speed\run.err | Where-Object { $_ -like 'achieved tok/s:*' }
    $out = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\speed\run.out'))
    $same = [Linq.Enumerable]::SequenceEqual([byte[]]$out, [byte[]]$reference[$Workload])
    return @([double]($line -replace '^achieved tok/s:\s*', ''), $same)
}

# run.c's output for each workload; then one untimed run of everything,
# to warm the file cache.
$reference = @{}
foreach ($w in $workloads.Keys) {
    cmd /c "bin\run_c.exe $Checkpoint -z $Tokenizer $($workloads[$w]) > out\speed\run.out 2>nul"
    $reference[$w] = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\speed\run.out'))
    foreach ($p in $programs) { $null = Measure-Run $p[1] $w }
}

$speeds = @{}
$ratios = @{}
foreach ($w in $workloads.Keys) {
    $speeds[$w] = @{}; $ratios[$w] = @{}
    foreach ($p in $programs) { $speeds[$w][$p[0]] = @(); $ratios[$w][$p[0]] = @() }
}
$different = 0
# Every timed run, as it happens.
$log = Join-Path $PWD 'out\speed\runs.csv'
[IO.File]::WriteAllText($log, "round,workload,program,tok_s,same_output`n")
for ($r = 0; $r -lt $Rounds; $r++) {
    $order = @(for ($i = 0; $i -lt $programs.Count; $i++) { , $programs[($i + $r) % $programs.Count] })
    foreach ($w in $workloads.Keys) {
        $round = @{}
        foreach ($p in $order) {
            $speed, $same = Measure-Run $p[1] $w
            if (-not $same) { $different++ }
            $round[$p[0]] = $speed
            $speeds[$w][$p[0]] += $speed
            [IO.File]::AppendAllText($log, ("{0},{1},{2},{3},{4}`n" -f ($r + 1), $w, $p[0], $speed, $same))
        }
        foreach ($p in $programs) { $ratios[$w][$p[0]] += $round[$p[0]] / $round['run.c'] }
    }
    Write-Host ("round {0} of {1} done" -f ($r + 1), $Rounds)
}

function Get-Median([double[]]$Xs) {
    $s = @($Xs | Sort-Object)
    if ($s.Count % 2) { return $s[($s.Count - 1) / 2] }
    return ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2
}

foreach ($w in $workloads.Keys) {
    Write-Host ''
    Write-Host ("{0} ({1}), {2} rounds: median tok/s; speed as a fraction of run.c's in the same round, median (min - max)" -f
                $w, $workloads[$w], $Rounds)
    foreach ($p in $programs) {
        $name = $p[0]
        $tok = Get-Median $speeds[$w][$name]
        if ($name -eq 'run.c') {
            Write-Host ("  {0,-13} {1,6:n1}" -f $name, $tok)
        } else {
            $x = $ratios[$w][$name]
            Write-Host ("  {0,-13} {1,6:n1}   {2:n3} ({3:n3} - {4:n3})" -f $name, $tok, (Get-Median $x),
                        ($x | Measure-Object -Minimum).Minimum, ($x | Measure-Object -Maximum).Maximum)
        }
    }
}
if ($different) {
    Write-Host "FAIL $different timed runs gave output other than run.c's"
    exit 1
}
exit 0
