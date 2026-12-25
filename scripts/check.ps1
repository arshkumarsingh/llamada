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
# run_c.exe would get them in the ANSI code page. llamada runs each line
# twice, on its default device (the GPU, where there is one) and with
# --device=cpu, its own flag, which run.c doesn't get (see Test-Text).
# Chat mode's lines also give both programs the same standard input, from
# a file.
#
# The "shapes" piece checks the compiler instead of run.c: the typed
# engine must reject wrong-shaped statements. It compiles copies of the
# engine's real source (Forward, its caller in Generation, and Training's
# Forward), which must compile cleanly, then with one statement swapped
# for a wrong one, each of which must fail with a type error on that line
# and nowhere else. Needs alr on the PATH.
#
# The "loss" piece checks what run.c doesn't compute against llama2.c's own
# PyTorch model (tools/torch_ref.py runs ref/llama2.c/model.py), within
# bounds fixed here rather than bit for bit. Needs python with torch and
# numpy (README: Setup). The "backward" piece does the same for the
# backward kernels, against PyTorch's autograd in float64, each element
# within a bound of its float32 rounding error (see Test-Backward).
#
# The "stories" piece checks llamada_train's pretokenizer against run.c's
# own encode(), byte for byte, on stories from TinyStories' validation
# shard; "validation" checks llamada_train's evaluation, train.py's
# estimate_loss, against model.py on windows of them; "training" checks
# llamada_train's training loop, two iterations of train.py's, against
# model.py and torch, one task against three, and its saved checkpoints
# (model.bin, which run.c reads, and ckpt.bin) and a resumed run against
# one that wasn't stopped, byte for byte. Those two also check the device
# eval and train pick (the GPU by default where there is one, saying so on
# stderr; the CPU with --device=cpu or without one). They need the shard
# (-Data; README: Training data). "windows" checks the windows training
# reads across shards and passes over them against tinystories.py's own
# PretokDataset, on small shards it makes.
#
# The "gpu" piece runs llamada's GPU matmul (Llamada.GPU, PTX through the
# CUDA driver) on the kernels piece's matmul cases and two built ones, and
# must give run.c's matmul's bits (ref_dump gpu); then the CPU matmul again,
# with the GPU open; then Training's forward pass with its matmuls on the
# GPU, against ref_dump sequence (every activation and the logits); then
# Device_Engine, run.c's forward () a position at a time on the GPU, against
# ref_dump forward (every position's logits), tied and untied; and
# llamada_train eval --device=cuda, with one task and three, must print the
# CPU's bytes. Without an NVIDIA GPU or driver it is skipped, saying why
# (the user's choice), rather than failed. Its GPU runs are -matmul exact:
# llamada_train's default, the tensor cores, gives other bits ("tf32").
#
# The "tf32" piece checks the matmuls on the tensor cores (GPU.TF32 and
# GPU.TF32x3): llamada_dump tf32 holds each element of the three matmuls
# within a bound derived for it, against the CPU's kernels; then whole
# passes on the GPU against model.py in float64, as "gradients" and
# "training" run them. It needs a GPU with TF32 tensor cores (compute
# capability 8.0), torch and the shard; without the GPU it is skipped.
#
# The "prove" piece runs GNATprove on the kernels: Llamada.Kernel_Proofs
# (the typed instances, for any Config that Read_Config accepts) and
# Llamada.Kernels (the Natural instances), and on Llamada.Optimizer's
# AdamW update. Every check must be proved, except float overflow checks
# justified in the source, whose number is pinned below. A step limit,
# not a time limit, so the result does not depend on the machine's speed.
# Needs alr; takes about half an hour. A proof that passed is kept, and the
# piece says so, until something it read changes (see Get-KeptProof);
# -Reprove proves again regardless.
#
#   .\scripts\check.ps1                   # every piece
#   .\scripts\check.ps1 -Piece kernels    # one piece
#   .\scripts\check.ps1 -Piece gpu,tf32   # some, side by side
#   .\scripts\check.ps1 -Jobs 1           # every piece, one at a time
#   .\scripts\check.ps1 -Reprove          # every piece, no kept proof
#   .\scripts\check.ps1 -Piece text -Llamada out\speed\proved\llamada.exe
#                                         # "text" on another build
#
# Build first: `alr build` and `.\scripts\build-ref.ps1`.
param(
    [ValidateSet('all', 'weights', 'math', 'kernels', 'shapes', 'prove',
                 'forward', 'sequence', 'loss', 'backward', 'gradients',
                 'optimizer', 'stories', 'windows', 'validation', 'training',
                 'generate', 'sample', 'decode', 'encode', 'text', 'gpu', 'tf32')]
    [string[]]$Piece = 'all',
    [string]$Checkpoint = 'models/stories15M.bin',
    # the token sequences "loss" and "gradients" run
    [string]$Sequences = 'tests\loss\sequences.txt',
    [string]$Tokenizer = 'ref/llama2.c/tokenizer.bin',
    # where TinyStories' shards are unpacked (README: Training data)
    [string]$Data = 'C:\llamada-data\TinyStories_all_data',
    [string]$Llamada = 'bin\llamada.exe',   # the program "text" runs
    [int]$Show = 10,  # mismatching lines to print per piece
    # pieces run at once when there are several (1: one after another)
    [int]$Jobs = 4,
    [switch]$Reprove  # "prove" runs GNATprove even if its last proof still holds
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$all = 'weights', 'math', 'kernels', 'shapes', 'prove', 'forward',
       'sequence', 'loss', 'backward', 'gradients', 'optimizer', 'stories',
       'windows', 'validation', 'training', 'generate', 'sample', 'decode',
       'encode', 'text', 'gpu', 'tf32'
# The training pieces' files (60 MB a tensor set) go outside OneDrive.
$scratchDir = Join-Path $env:TEMP 'llamada-check'
New-Item -ItemType Directory -Force $scratchDir | Out-Null
$pieces = if ($Piece -contains 'all') { $all } else { @($Piece) }
$failed = 0

# Several pieces with -Jobs above 1: they run side by side, each a
# check.ps1 -Piece of its own with a TEMP, so a scratch folder, of its own
# (they share only bin\, the checkpoint and the data, which none writes),
# the longest first; each one's lines are printed as it ends, then each
# piece's time. A development build's full run spends most of its time in
# a few pieces (prove, gpu, training: CPU training windows, about 3 minutes
# each with every validity check on), which this overlaps.
if ($Jobs -gt 1 -and $pieces.Count -gt 1) {
    # Longest first, as timed in a development build (10 December 2026).
    $longest = 'prove', 'gpu', 'training', 'text', 'encode', 'generate',
               'gradients', 'validation', 'optimizer', 'stories', 'forward',
               'sequence', 'tf32', 'decode', 'sample', 'loss', 'windows',
               'backward', 'kernels', 'math', 'weights', 'shapes'
    $queue = [Collections.Generic.Queue[string]]::new()
    foreach ($q in $longest + $pieces) {
        if ($q -in $pieces -and -not $queue.Contains($q)) { $queue.Enqueue($q) }
    }
    $common = @('-Checkpoint', $Checkpoint, '-Sequences', $Sequences, '-Tokenizer', $Tokenizer,
                '-Data', $Data, '-Llamada', $Llamada, '-Show', $Show, '-Jobs', 1)
    if ($Reprove) { $common += '-Reprove' }
    $base = Join-Path $env:TEMP 'llamada-jobs'
    New-Item -ItemType Directory -Force out | Out-Null
    $running = @{}; $times = @{}; $failedPieces = @()
    $began = Get-Date
    while ($queue.Count -or $running.Count) {
        while ($queue.Count -and $running.Count -lt $Jobs) {
            $q = $queue.Dequeue()
            $tmp = Join-Path $base $q
            New-Item -ItemType Directory -Force $tmp | Out-Null
            $saved = $env:TEMP, $env:TMP
            $env:TEMP = $tmp; $env:TMP = $tmp
            try {
                $proc = Start-Process -PassThru -NoNewWindow pwsh `
                    -ArgumentList (@('-NoProfile', '-File', $PSCommandPath, '-Piece', $q) + $common) `
                    -RedirectStandardOutput "out\check_$q.txt" -RedirectStandardError "out\check_$q.err"
            } finally { $env:TEMP, $env:TMP = $saved }
            $null = $proc.Handle   # so that ExitCode is kept
            $running[$q] = @{ Proc = $proc; Start = Get-Date }
        }
        Start-Sleep -Milliseconds 500
        foreach ($q in @($running.Keys)) {
            $r = $running[$q]
            if (-not $r.Proc.HasExited) { continue }
            $times[$q] = ((Get-Date) - $r.Start).TotalSeconds
            Get-Content "out\check_$q.txt", "out\check_$q.err" -ErrorAction SilentlyContinue |
                Where-Object { $_ -notmatch '^achieved tok/s' } | ForEach-Object { Write-Host $_ }
            if ($r.Proc.ExitCode) { $failedPieces += $q }
            $running.Remove($q)
        }
    }
    $slowest = ($times.GetEnumerator() | Sort-Object Value -Descending |
                ForEach-Object { '{0} {1:0} s' -f $_.Key, $_.Value }) -join ', '
    Write-Host ('time {0:0} s with {1} jobs: {2}' -f ((Get-Date) - $began).TotalSeconds, $Jobs, $slowest)
    if ($failedPieces) { Write-Host "failed: $($failedPieces -join ', ')"; exit 1 }
    exit 0
}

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
    '-t 0 -n 30 -i --device=cpu',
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
    '-t 8e-38 -s 1 -n 30',
    '-m foo -t 0'
)

# Chat mode's lines, each with what both programs read from standard input
# (written to a file of its own, byte for byte). The system prompt and the
# user's from the input; an empty system prompt (the user template); -y
# and -i (nothing read at position 0), -i alone, -y "" (given and empty:
# no system prompt read, the user template); CRLF line ends, a last line
# without one, and Ctrl-Z (the end, in text mode), as C's fgets reads
# them; a 600-byte line, which fgets cuts at 511 (the rest is the user
# prompt); -i of 511 bytes, the most run.c's buffer holds (both of words,
# with the steps past the prompt, so that a cut elsewhere shows: at 510,
# run.c prints other words); the steps
# ending inside the prompt; UTF-8 through the input; seeded sampling,
# which in chat draws at every step. And EOS, which stories15M never
# picks on its own: at -t 1e30 every token is equally likely, and seed 60
# (found by running run.c on seeds 1 to 640) samples it, so the first turn
# ends with a newline, one more piece, a second "User: " and a second
# turn; given one line too few, that read meets the end of the input and
# run.c goes on with the last user prompt (a long one, so that its length
# shows). That is sample_mult's (-p 1); seed 60 also reaches a second turn
# at the default -p 0.9, where qsort orders the equal probabilities. Last,
# the first of these with -y and -i: the same tokens, the same draws, but
# -i only at position 0, the second turn's prompt from the input.
$e2 = [char]0xE9
$story = 'Once upon a time there was a cat. ' * 18   # 612 bytes of words
$chatCases = @(
    @('-m chat -t 0 -n 120', "You are a kind storyteller.`nTell me about a cat.`n"),
    @('-m chat -t 0 -n 60', "`nOnce upon a time`n"),
    @('-m chat -t 0 -n 60 -y "Be brief." -i "Hi"', ''),
    @('-m chat -t 0 -n 60 -i "Hi"', "Speak like a pirate.`n"),
    @('-m chat -t 0 -n 60 -y ""', "Tell me a story.`n"),
    @('-m chat -t 0 -n 60', "Be kind.`r`nTell me about a dog.`r`n"),
    @('-m chat -t 0 -n 60', "Be kind.`nTell me about a dog."),
    @('-m chat -t 0 -n 60', "Be kind.`nTell me ab$([char]0x1A)out a dog.`nMore.`n"),
    @('-m chat -t 0', ($story.Substring(0, 600) + "`nignored`n")),
    @("-m chat -t 0 -i ""$($story.Substring(0, 511))""", "Be kind.`n"),
    @('-m chat -t 0 -n 5', "Be kind.`nTell me a long story about a dog.`n"),
    @('-m chat -t 0 -n 60', "Caf$e2 au lait.`nTell me about a caf$e2.`n"),
    @('-m chat -t 1 -s 42 -n 100', "Be kind.`nTell me about a dog.`n"),
    @('-m chat -t 1e30 -p 1 -s 60', "Be brief.`nHi there.`nAnd then?`n"),
    @('-m chat -t 1e30 -p 1 -s 60', "Be brief.`nOnce upon a time there was a dog named Max.`n"),
    @('-m chat -t 1e30 -s 60', "Be brief.`nHi there.`nAnd then?`n"),
    @('-m chat -t 1e30 -p 1 -s 60 -y "Be brief." -i "Hi there."', "And then?`n")
)
# Where run.c's behaviour is undefined, llamada stops, exit 1, saying why on
# stderr, after printing what run.c printed before it: the input ending
# before the system prompt, or before the user's (run.c would go on with
# a buffer it never set), and -i or -y of 512 bytes (strcpy past the end).
$chatRefusals = @(
    @('-m chat -t 0 -n 20', '', 'Enter system prompt (optional): ', 'standard input ended before the system prompt'),
    @('-m chat -t 0 -n 20', "Be kind.`n", 'Enter system prompt (optional): User: ', 'standard input ended before the user prompt'),
    @("-m chat -t 0 -n 20 -i ""$($story.Substring(0, 512))""", "Be kind.`n", '', '-i is 512 bytes'),
    @("-m chat -t 0 -n 20 -y ""$($story.Substring(0, 512))""", '', '', '-y is 512 bytes')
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

# llamada runs every line twice: on its default device (the GPU, where
# there is one) and with --device=cpu, right after the checkpoint (where a
# flag may stand, so the pairs after it are run.c's); run.c gets the line
# without it. A few once more with --device=cuda. Then where llamada's own
# flag meets run.c: --device=gpu, a usage error in both (run.c: a flag
# longer than two characters), the same line given to both; and with every
# device hidden (CUDA_VISIBLE_DEVICES=-1), the default must fall back to
# the CPU and still print run.c's bytes, and --device=cuda must stop, exit
# 1, nothing on stdout, saying there is no GPU. Without a GPU the
# --device=cuda lines are left out, and the OK line says so. The flag may
# stand wherever a flag may, so two lines carry it elsewhere: last, and
# between two pairs. A build without the flag (speed.ps1's -Baseline, from
# before it) runs each line once, as it always ran. On the GPU,
# llamada says so on stderr ("llamada: on the GPU (...)"), so that the
# default's device is checked too: every default run must say it where
# there is a GPU, and no --device=cpu run may.
$cudaCases = '-t 0 -n 40', '-t 1 -s 42 -n 60 -i "Once upon a time"',
             '-t 1e30 -s 11 -n 30'

function Test-Text {
    New-Item -ItemType Directory -Force out\text | Out-Null
    $bad = 0
    # Does this build have the flag, and is there a GPU? llamada on it for
    # one step, or its refusal.
    $hasFlag = [bool](Select-String -Path $Llamada -SimpleMatch '--device=' -Quiet)
    $gpu = $false; $probe = ''
    if ($hasFlag) {
        cmd /c "$Llamada $Checkpoint --device=cuda -z $Tokenizer -t 0 -n 1 > nul 2> out\text\probe.err"
        $gpu = -not $LASTEXITCODE
        $probe = (Get-Content out\text\probe.err) -join ' '
        if (-not $gpu -and $probe -notmatch 'no GPU') {
            Write-Host "  llamada --device=cuda: $probe"; $bad++
        }
    }
    $runs = @()
    foreach ($pair in @(@('bin\run_c.exe', $textCases), @('bin\run_c_utf8.exe', $utf8Cases))) {
        foreach ($case in $pair[1]) {
            $runs += @{ Ref = $pair[0]; Case = $case; Dev = '' }
            if ($hasFlag) { $runs += @{ Ref = $pair[0]; Case = $case; Dev = 'cpu' } }
        }
    }
    # Chat's lines with their input, each from a file of its own; none for
    # a build from before chat (a speed.ps1 baseline).
    $hasChat = [bool](Select-String -Path $Llamada -SimpleMatch 'Enter system prompt' -Quiet)
    $k = 0
    foreach ($c in $(if ($hasChat) { $chatCases + $chatRefusals } else { @() })) {
        $k++
        $in = "out\text\chat_in_$k.txt"
        [IO.File]::WriteAllBytes((Join-Path $PWD $in), [Text.Encoding]::UTF8.GetBytes($c[1]))
        if ($c.Count -eq 2) {
            $runs += @{ Ref = 'bin\run_c.exe'; Case = $c[0]; Dev = ''; In = $in; K = $k }
            if ($hasFlag) { $runs += @{ Ref = 'bin\run_c.exe'; Case = $c[0]; Dev = 'cpu'; In = $in; K = $k } }
        } else {
            $runs += @{ Ref = 'bin\run_c.exe'; Case = $c[0]; Dev = ''; In = $in; K = $k; Refuse = $true
                        Out = $c[2]; Err = 'llamada: ' + [regex]::Escape($c[3]) }
        }
    }
    if ($gpu) {
        foreach ($case in $cudaCases) { $runs += @{ Ref = 'bin\run_c.exe'; Case = $case; Dev = 'cuda' } }
    }
    $runs += @{ Ref = 'bin\run_c.exe'; Case = '-t 0 -n 20'; Dev = 'gpu'; Both = $true }
    if ($hasFlag) {
        $runs += @{ Ref = 'bin\run_c.exe'; Case = '-t 0 -n 40'; Ada = '-t 0 -n 40 --device=cpu'; Dev = 'cpu' }
        $runs += @{ Ref = 'bin\run_c.exe'; Case = '-t 1 -s 42 -n 60'; Ada = '-t 1 --device=cpu -s 42 -n 60'; Dev = 'cpu' }
        $runs += @{ Ref = 'bin\run_c.exe'; Case = '-t 1 -s 42 -n 60 -i "Once upon a time"'; Dev = ''; Hide = $true }
        $runs += @{ Ref = 'bin\run_c.exe'; Case = '-t 0 -n 20'; Dev = 'cuda'; Hide = $true; Refuse = $true
                    Out = ''; Err = '^llamada: no GPU: ' }
    }
    # Eight runs at once, each into files of its own; each program gets
    # the same cmd /c line it got when they ran one at a time, so the same
    # arguments.
    $root = (Get-Location).Path
    $exits = @(0..($runs.Count - 1) | ForEach-Object -ThrottleLimit 8 -Parallel {
        Set-Location $using:root
        $r = ($using:runs)[$_]
        $flag = if ($r.Dev -and -not $r.Ada) { " --device=$($r.Dev)" } else { '' }
        $tail = " -z $($using:Tokenizer) $($r.Case)"
        $cFlag = if ($r.Both) { $flag } else { '' }
        $adaTail = if ($r.Ada) { " -z $($using:Tokenizer) $($r.Ada)" } else { $tail }
        $hide = if ($r.Hide) { 'set CUDA_VISIBLE_DEVICES=-1&& ' } else { '' }
        $in = if ($r.In) { " < $($r.In)" } else { '' }
        $cExit = 0
        if (-not $r.Refuse) {
            cmd /c "$($r.Ref) $($using:Checkpoint)$cFlag$tail$in > out\text\c_$_.out 2>nul"
            $cExit = $LASTEXITCODE
        }
        cmd /c "$hide$($using:Llamada) $($using:Checkpoint)$flag$adaTail$in > out\text\ada_$_.out 2> out\text\ada_$_.err"
        [pscustomobject]@{ I = $_; C = $cExit; A = $LASTEXITCODE }
    } | Sort-Object I)
    foreach ($e in $exits) {
        $r = $runs[$e.I]
        $what = if ($r.Ada) { "$($r.Ada) (llamada; run.c without the flag)" } else {
            "$($r.Case)$(if ($r.Dev) { " --device=$($r.Dev)" })$(if ($r.Hide) { ' (no GPU visible)' })" +
            "$(if ($r.In) { " < chat input $($r.K)" })"
        }
        if ($what.Length -gt 160) { $what = $what.Substring(0, 157) + '...' }
        $a = [IO.File]::ReadAllBytes((Join-Path $PWD "out\text\ada_$($e.I).out"))
        if ($r.Refuse) {
            $err = @(Get-Content "out\text\ada_$($e.I).err")
            $out = [Text.Encoding]::ASCII.GetBytes($r.Out)
            if ($e.A -ne 1 -or -not [Linq.Enumerable]::SequenceEqual([byte[]]$out, [byte[]]$a) -or
                -not ($err -match $r.Err)) {
                Write-Host ("  {0}: exit {1}, {2} bytes on stdout, stderr '{3}'" -f $what, $e.A, $a.Length, ($err -join ' '))
                $bad++
            }
            continue
        }
        $cExit = $e.C; $aExit = $e.A
        if (-not $r.Both -and -not $aExit) {
            $said = [bool](Select-String -Path "out\text\ada_$($e.I).err" -Pattern '^llamada: on the GPU \(' -Quiet)
            $should = ($r.Dev -eq 'cuda') -or ($r.Dev -eq '' -and $gpu -and -not $r.Hide)
            if ($said -ne $should) {
                Write-Host ("  {0}: llamada ran on the {1}" -f $what, $(if ($said) { 'GPU' } else { 'CPU' }))
                $bad++
            }
        }
        $c = [IO.File]::ReadAllBytes((Join-Path $PWD "out\text\c_$($e.I).out"))
        $same = ($cExit -eq $aExit) -and
                [Linq.Enumerable]::SequenceEqual([byte[]]$c, [byte[]]$a)
        if (-not $same) {
            $at = 0
            while ($at -lt [Math]::Min($c.Length, $a.Length) -and $c[$at] -eq $a[$at]) { $at++ }
            Write-Host ("  {0} vs {1}: run.c exit {2}, {3} bytes; llamada exit {4}, {5} bytes; first difference at byte {6}" -f
                        $what, $r.Ref, $cExit, $c.Length, $aExit, $a.Length, $at)
            $bad++
        }
    }
    if ($exits.Count -ne $runs.Count) { Write-Host "  $($exits.Count) of $($runs.Count) cases ran"; $bad++ }
    $lines = $textCases.Count + $utf8Cases.Count + $(if ($hasChat) { $chatCases.Count } else { 0 })
    $chatNote = if ($hasChat) {
        "; $($chatCases.Count) of the lines chat with standard input, and $($chatRefusals.Count) refusals where" +
        " run.c is undefined"
    } else { '; no chat lines (a build without chat)' }
    $note = if (-not $hasFlag) {
        "$lines command lines, and a flag of more than two characters a usage error in both (a build without --device)"
    } elseif ($gpu) {
        "$lines command lines, each on the GPU (the default) and with --device=cpu, $($cudaCases.Count) also with" +
        " --device=cuda; --device=cpu last and between pairs; an unknown device a usage error in both; with no" +
        " GPU visible, the default on the CPU and --device=cuda refused$chatNote"
    } else {
        "$lines command lines, each by default and with --device=cpu, on the CPU: no GPU ($probe); --device=cpu" +
        " last and between pairs; an unknown device a usage error in both; --device=cuda refused$chatNote"
    }
    return @($bad, $runs.Count, $note)
}

# Wrong statements for the "shapes" piece, each swapped into a copy of the
# engine's real source: Forward in src/llamada-engine.adb, its caller in
# src/llamada-generation.adb and the chat loop's in src/llamada-chat.adb,
# the sequence Forward and Backward in src/llamada-training.adb, and Forward
# on the GPU a position at a time in src/llamada-device_engine.adb. All are
# generic bodies, compiled with no
# dimension known, so only the index types can reject these.
$shapeCases = @(
    @('engine', 'Wq into the FFN buffer', 'Matmul (Q, Xb, LW.Wq.all);', 'Matmul (Hb, Xb, LW.Wq.all);'),
    @('engine', 'Wk into a Dim buffer', 'Matmul (K, Xb, LW.Wk.all);', 'Matmul (Q, Xb, LW.Wk.all);'),
    @('engine', 'W1 as the down projection', 'Matmul (Xb, Hb, LW.W2.all);', 'Matmul (Xb, Hb, LW.W1.all);'),
    @('engine', 'classifier from Wq', 'Matmul (St.Logits.all, X, W.Classifier.all);', 'Matmul (St.Logits.all, X, W.Layers (Layer_Index''First).Wq.all);'),
    @('engine', 'RoPE with Q and K swapped', 'Rope (Q, K, Natural (Pos), Head_Size);', 'Rope (K, Q, Natural (Pos), Head_Size);'),
    @('engine', 'attention on K', 'Attention (Xb, Att, Q, Keys, Values, Natural (Pos), Head_Size);', 'Attention (Xb, Att, K, Keys, Values, Natural (Pos), Head_Size);'),
    @('engine', 'SwiGLU on a Dim vector', 'SwiGLU (Hb, Hb2);', 'SwiGLU (Xb, Hb2);'),
    @('engine', 'RMS norm with FFN-sized weights', 'RMS_Norm (Xb, X, LW.RMS_Att.all);', 'RMS_Norm (Xb, X, Hb);'),
    @('engine', 'Q into the key cache', 'Keys (Pos, J) := K (J);', 'Keys (Pos, J) := Q (J);'),
    @('engine', 'FFN hidden state into the residual', 'X (J) := X (J) + Xb (J);', 'X (J) := X (J) + Hb (J);'),
    @('engine', 'embedding row by position', 'X (J) := W.Token_Embedding (Token, J);', 'X (J) := W.Token_Embedding (Pos, J);'),
    @('engine', 'cache row by token', 'Values (Pos, J) := V (J);', 'Values (Token, J) := V (J);'),
    @('generation', 'Forward with token and position swapped', 'Forward (E.S.Vocab_Index (Token), E.S.Position (Pos));', 'Forward (E.S.Position (Pos), E.S.Vocab_Index (Token));'),
    @('chat', 'chat, Forward with token and position swapped', 'Forward (E.S.Vocab_Index (Token), E.S.Position (Pos));', 'Forward (E.S.Position (Pos), E.S.Vocab_Index (Token));'),
    @('training', 'stored gate from W2', "Matmul_Rows (LA.Hb (R'Range), LA.Xb_FFN (R'Range), LW.W1.all);", "Matmul_Rows (LA.Hb (R'Range), LA.Xb_FFN (R'Range), LW.W2.all);"),
    @('training', 'keys from Wq, rows of every position', "Matmul_Rows (K_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wk.all);", "Matmul_Rows (K_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wq.all);"),
    @('training', 'FFN norm over hidden rows', 'RMS_Norm (LA.Xb_FFN (T), LA.X_Mid (T), LW.RMS_FFN.all);', 'RMS_Norm (LA.Xb_FFN (T), LA.Hb2 (T), LW.RMS_FFN.all);'),
    @('training', 'a query row into the key cache', 'Keys (T, J) := K_Rows (T) (J);', 'Keys (T, J) := LA.Q (T) (J);'),
    @('training', 'logits from logits rows', "Matmul_Rows (A.Logits (R'Range), A.X_Norm (R'Range), W.Classifier.all);", "Matmul_Rows (A.Logits (R'Range), A.Logits (R'Range), W.Classifier.all);"),
    @('training', "W2's gradient into W1's", "Backward_Weights_Rows (LG.W2.all, DX (R'Range), LA.H (R'Range));", "Backward_Weights_Rows (LG.W1.all, DX (R'Range), LA.H (R'Range));"),
    @('training', "the gate's gradient back through W2", "Backward_Input_Rows (D1 (R'Range), B.DHb (R'Range), LW.W1.all);", "Backward_Input_Rows (D1 (R'Range), B.DHb (R'Range), LW.W2.all);"),
    @('training', "the logits' gradient back into hidden rows", "Backward_Input_Rows`n        (D1 (R'Range), B.DLogits (R'Range), W.Classifier.all);", "Backward_Input_Rows (B.DH (R'Range), B.DLogits (R'Range), W.Classifier.all);"),
    @('training', "RoPE's backward with the query and key gradients swapped", 'Rope_Backward (B.DQ (T), B.DK (T), Natural (T), Head_Size);', 'Rope_Backward (B.DK (T), B.DQ (T), Natural (T), Head_Size);'),
    @('training', "attention's backward into a key gradient", '(B.DQ (T), B.DKeys.all, B.DValues.all, B.DAtt.all, D1 (T),', '(B.DK (T), B.DKeys.all, B.DValues.all, B.DAtt.all, D1 (T),'),
    @('training', "on the GPU, queries from Wk", 'Matmul_Rows (LA.Q, LA.Xb_Att, LD.Wq, Count, Space);', 'Matmul_Rows (LA.Q, LA.Xb_Att, LD.Wk, Count, Space);'),
    @('training', "on the GPU, an activation as the weight", 'Matmul_Rows (LA.Q, LA.Xb_Att, LD.Wq, Count, Space);', 'Matmul_Rows (LA.Q, LA.Xb_Att, LA.X, Count, Space);'),
    @('training', "on the GPU, the FFN norm over hidden rows", 'RMS_Norm_Rows (LA.Xb_FFN, LA.X_Mid, LD.RMS_FFN, Count, Space);', 'RMS_Norm_Rows (LA.Xb_FFN, LA.Hb2, LD.RMS_FFN, Count, Space);'),
    @('training', "on the GPU, Wk as attention's keys", '(LA.Xb_Out, LA.Att, LA.Q, LA.Keys, LA.Values, Count, Space);', '(LA.Xb_Out, LA.Att, LA.Q, LD.Wk, LA.Values, Count, Space);'),
    @('training', "on the GPU, W1's gradient into W2's", 'Backward_Weights_Rows (LDG.W1, BD.DHb, LA.Xb_FFN, Count, Space);', 'Backward_Weights_Rows (LDG.W2, BD.DHb, LA.Xb_FFN, Count, Space);'),
    @('training', "on the GPU, the embedding's gradient from hidden rows", 'Embedding_Backward (DG.Embedding, BD.DX, Count, Space);', 'Embedding_Backward (DG.Embedding, BD.DH, Count, Space);'),
    @('device', 'a position at a time, the key from Wq', 'Matmul (K, St.Xb, LD.Wk, Space);', 'Matmul (K, St.Xb, LD.Wq, Space);'),
    @('device', 'a position at a time, the query into the key cache', 'Matmul (St.Q, St.Xb, LD.Wq, Space);', 'Matmul (St.Keys (L), St.Xb, LD.Wq, Space);'),
    @('device', 'a position at a time, RoPE with Q and K swapped', 'Rope (St.Q, K, Row (D.Rope, Pos), Space);', 'Rope (K, St.Q, Row (D.Rope, Pos), Space);'),
    @('device', "a position at a time, attention on the key", 'Attention (St.Xb, St.Att, St.Q, Keys, Values, Pos, Space);', 'Attention (St.Xb, St.Att, K, Keys, Values, Pos, Space);'),
    @('device', 'a position at a time, W1 as the down projection', 'Matmul (St.Xb, St.H, LD.W2, Space);', 'Matmul (St.Xb, St.H, LD.W1, Space);'),
    @('device', 'a position at a time, the cache row by token', 'K      : constant T.KV_Rows_Device := Row (Keys, Pos);', 'K      : constant T.KV_Rows_Device := Row (Keys, Token);'),
    @('device', 'a position at a time, the logits from Wq', 'Matmul (St.Device_Logits, St.Xb, D.Classifier, Space);', 'Matmul (St.Device_Logits, St.Xb, D.Layers (Layer_Index''First).Wq, Space);')
)
$shapeTargets = @{ engine = 'llamada-engine.adb'; generation = 'llamada-generation.adb'
                   training = 'llamada-training.adb'; device = 'llamada-device_engine.adb'
                   chat = 'llamada-chat.adb' }

# Compile out\shapes\<File> (semantic check only) with the project's own
# switches; return the exit code and the compiler's lines.
function Invoke-Shapes([string]$File) {
    $flags = [regex]::Matches((Get-Content config/llamada_config.gpr -Raw), '"(-[^"]+)"') |
             ForEach-Object { $_.Groups[1].Value }
    $src = (Resolve-Path src).Path
    $cfg = (Resolve-Path config).Path
    # Through cmd into a file, like the "text" piece: Windows PowerShell 5.1
    # turns a native program's stderr into errors, which 'Stop' makes fatal.
    $command = "alr exec -- gcc -c -gnatc $($flags -join ' ') ""-I$src"" ""-I$cfg"" $File"
    Push-Location out\shapes
    try {
        cmd /c "$command > compile.log 2>&1"
        $code = $LASTEXITCODE
        $lines = @(Get-Content compile.log | Where-Object { $_ -notlike 'ERROR: Command*' })
        return @($code, $lines)
    } finally { Pop-Location }
}

function Test-Shapes {
    if (-not (Get-Command alr -ErrorAction SilentlyContinue)) {
        Write-Host '  alr is not on the PATH'
        return @($true, 0, $shapeCases.Count)
    }
    New-Item -ItemType Directory -Force out\shapes | Out-Null
    $controlBad = $false
    $bad = 0
    # The control: each file, unchanged, compiles cleanly.
    foreach ($file in $shapeTargets.Values) {
        Copy-Item (Join-Path 'src' $file) out\shapes\ -Force
        $code, $lines = Invoke-Shapes $file
        if ($code -or @($lines).Count) {
            Write-Host "  control ${file}: exit $code"
            $lines | Select-Object -First $Show | ForEach-Object { Write-Host "    $_" }
            $controlBad = $true
        }
    }
    foreach ($case in $shapeCases) {
        $which, $name, $old, $new = $case
        $file = $shapeTargets[$which]
        # LF, as the cases are written, whatever the checkout's line ends
        $source = [IO.File]::ReadAllText((Join-Path $PWD (Join-Path 'src' $file))) -replace "`r`n", "`n"
        $target = Join-Path $PWD (Join-Path 'out\shapes' $file)
        $at = $source.IndexOf($old)
        if ($at -lt 0 -or $source.IndexOf($old, $at + 1) -ge 0) {
            Write-Host "  ${name}: '$old' is not in $file exactly once"
            $bad++
            continue
        }
        $line = ($source.Substring(0, $at) -split "`n").Count
        [IO.File]::WriteAllText($target, $source.Remove($at, $old.Length).Insert($at, $new))
        $code, $lines = Invoke-Shapes $file
        [IO.File]::WriteAllText($target, $source)
        $errors = @($lines | Where-Object { $_ -match ':\d+:\d+: error:' })
        $elsewhere = @($errors | Where-Object { $_ -notmatch ('^' + [regex]::Escape($file) + ":${line}:") })
        $typed = @($errors | Where-Object { $_ -match 'expected type|no candidate interpretations' })
        if (-not $code -or -not $errors.Count -or $elsewhere.Count -or -not $typed.Count) {
            Write-Host ("  {0} ({1}:{2}): exit {3}, {4} errors, {5} elsewhere, {6} type errors" -f
                        $name, $file, $line, $code, $errors.Count, $elsewhere.Count, $typed.Count)
            $lines | Select-Object -First $Show | ForEach-Object { Write-Host "    $_" }
            $bad++
        }
    }
    return @($controlBad, $bad, $shapeCases.Count)
}

# Float overflow checks justified in src/llamada-generic_kernels.adb, over
# all the instances GNATprove analyses, and in src/llamada-optimizer.adb
# (5, proved once). A new justification changes it, so it has to be made
# here on purpose.
$proveJustified = 233

# A proof with nothing left unproved is recorded in
# obj\<profile>\prove-passed.json (each profile has its own compiler
# switches, so its own proof) with everything it read: the command, whose
# --RTS names the run-time library's release; the versions of GNATprove and
# its provers; ADAFLAGS, which config's switches take in; and the SHA-256 of
# each source. Which sources is GNATprove's own account, the "D" lines of
# the .ali files it leaves, not a list to keep in step here. It counts for
# as long as all of that is the same; anything missing or unknown means
# proving again.
$proveUnits = 'llamada-kernel_proofs.adb', 'llamada-kernels.ads', 'llamada-optimizer.adb'
$proveProject = 'llamada.gpr', 'llamada.adc', 'config\llamada_config.gpr'

function Get-ProveHashes([string[]]$files) {
    $hashes = @{}
    foreach ($f in $files) {
        $hashes[$f] = if (Test-Path -LiteralPath $f) {
            (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash
        } else { 'absent' }
    }
    return $hashes
}

# The project's files the proof in $dir read, or nothing if they can't all
# be told: a source found in neither the project nor the run-time library,
# or no account of a unit that was to be proved.
function Get-ProvedFiles([string]$dir, [string]$rts) {
    $names = Get-ChildItem $dir -Recurse -Filter *.ali | Get-Content |
        ForEach-Object { if ($_ -match '^D (?:"([^"]+)"|(\S+))') { Split-Path -Leaf "$($Matches[1])$($Matches[2])" } } |
        Sort-Object -Unique
    $files = @($proveProject)
    foreach ($n in $names) {
        $own = "src\$n", "config\$n", $n | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if ($own) { $files += $own }
        elseif (-not (Test-Path -LiteralPath "$rts\adainclude\$n")) { return }
    }
    if ($proveUnits | Where-Object { "src\$_" -notin $files }) { return }
    return $files | Sort-Object -Unique
}

# The recorded proof, if it was made with $about and its files are as they
# were; otherwise nothing.
function Get-KeptProof([string]$record, [hashtable]$about) {
    if (-not (Test-Path $record)) { return }
    try { $kept = Get-Content $record -Raw | ConvertFrom-Json } catch { return }
    foreach ($k in $about.Keys) { if ($kept.$k -cne $about[$k]) { return } }
    $files = @($kept.files.PSObject.Properties)
    if (-not $files -or @($kept.counts).Count -ne 5) { return }
    $now = Get-ProveHashes $files.Name
    foreach ($f in $files) { if ($now[$f.Name] -ne $f.Value) { return } }
    return $kept
}

function Test-Prove {
    if (-not (Get-Command alr -ErrorAction SilentlyContinue)) {
        Write-Host '  alr is not on the PATH'
        return @($true, @(0, 0, 0, 0, 0))
    }
    New-Item -ItemType Directory -Force out | Out-Null
    # GNATprove does not find GNAT's run-time library by itself; ask GNAT.
    cmd /c "alr exec -- gcc -print-file-name=adainclude > out\prove_rts.txt 2>nul"
    $rts = Split-Path ((Get-Content out\prove_rts.txt | Select-Object -Last 1).Trim())
    $profile = [regex]::Match((Get-Content config/llamada_config.gpr -Raw),
                              'Build_Profile_Kind := "(\w+)"').Groups[1].Value
    $dir = "obj\$profile\gnatprove"
    $command = "alr gnatprove -f $(($proveUnits | ForEach-Object { "-u $_" }) -join ' ')" +
               " ""--RTS=$rts"" --mode=silver -j0 --prover=cvc5,altergo,z3 --steps=100000" +
               " --timeout=0 --checks-as-errors=on --report=fail --output=brief"
    $record = "obj\$profile\prove-passed.json"
    $tools = (cmd /c "alr gnatprove --version 2>nul") -join "`n"
    $about = @{ command = $command; tools = $tools; adaflags = "$env:ADAFLAGS" }
    $kept = if ($tools -and -not $Reprove) { Get-KeptProof $record $about }
    if ($kept) {
        $counts = @($kept.counts)
        $bad = $counts[3] -ne $proveJustified
        if ($bad) {
            Write-Host ("  {0} justified in the proof of {1}, expected {2}" -f $counts[3], $kept.date, $proveJustified)
        }
        return @($bad, $counts, $kept.date)
    }
    Remove-Item $record -ErrorAction SilentlyContinue
    # Before the proof, so that a file edited during its half hour isn't
    # recorded as proved.
    $before = Get-ProveHashes ($proveProject + @(Get-ChildItem src, config -Filter *.ad? |
                                                 ForEach-Object { Join-Path $_.Directory.Name $_.Name }))
    # Stale result files (of units since renamed) count in the summary.
    Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
    cmd /c "$command > out\prove.log 2>&1"
    $code = $LASTEXITCODE
    $total = (Get-Content "$dir\gnatprove.out" -ErrorAction SilentlyContinue |
              Select-String -Pattern '^Total\s' | Select-Object -First 1).Line
    if (-not $total) {
        Write-Host "  gnatprove exit $code, no summary"
        Get-Content out\prove.log | Select-Object -Last $Show | ForEach-Object { Write-Host "    $_" }
        return @($true, @(0, 0, 0, 0, 0))
    }
    # Total, flow, provers, justified, unproved ("." for none).
    $counts = @(($total -replace '\(\d+%\)', '') -split '\s+' | Select-Object -Skip 1 |
                Where-Object { $_ } | ForEach-Object { if ($_ -eq '.') { 0 } else { [int]$_ } })
    # Recorded whatever the number justified: only the pin above judges it.
    if ($tools -and $code -eq 0 -and $counts[4] -eq 0) {
        $files = @(Get-ProvedFiles $dir $rts)
        $after = Get-ProveHashes $files
        if ($files -and -not ($files | Where-Object { $after[$_] -ne $before[$_] })) {
            $about + @{ date = Get-Date -Format 'yyyy-MM-dd HH:mm'; counts = $counts; files = $after } |
                ConvertTo-Json | Set-Content $record
        } else {
            Write-Host '  the proof is not kept: its sources changed during it, or could not all be told'
        }
    }
    $bad = ($code -ne 0) -or ($counts[4] -ne 0) -or ($counts[3] -ne $proveJustified)
    if ($bad) {
        Write-Host ("  gnatprove exit {0}; {1} unproved; {2} justified, expected {3}" -f
                    $code, $counts[4], $counts[3], $proveJustified)
        Get-Content out\prove.log | Where-Object { $_ -match ': (medium|high|low|error)' } |
            Select-Object -First $Show | ForEach-Object { Write-Host "    $_" }
    }
    return @($bad, $counts)
}

# The "loss" piece's bounds, fixed before the first comparison:
# - Cross_Entropy against the exact value (float64, from the same float32
#   inputs): |ours - exact| <= 2^-24 (4 + 3 ln n + 3 |exact|). To first
#   order: expf and logf within an ulp, the float32 subtraction from the
#   maximum (whose effect on the sum is a softmax-weighted mean of
#   max - x_i, at most ln n), the Long_Float sum exact to 2^-24, and the
#   rounding of the result. About 4e-6 for n = 32,000 and a loss of 10:
#   leaving one of 32,000 near-equal terms out of the sum moves it 3e-5.
# - model.py's logits against ours: 1e-3, and its losses (each position's
#   and their mean): 2e-4. The two compute the same functions with sums in
#   another order, float32 noise of order 1e-5; the smallest plausible
#   bug, the mean divided by 257 instead of 256, moves a loss of 1.5 by
#   6e-3.
$lossLogitsBound = 1e-3
$lossBound = 2e-4

function Test-Loss {
    $none = @(1, 0, 0.0, 0.0, 0.0)   # one failure, no lines compared
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    New-Item -ItemType Directory -Force out | Out-Null
    cmd /c "bin\llamada_dump.exe loss $Checkpoint $Sequences > out\loss_ada.txt 2> out\loss_ada.err"
    if ($LASTEXITCODE) { Get-Content out\loss_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py loss $Checkpoint $Sequences > out\loss_py.txt 2> out\loss_py.err"
    if ($LASTEXITCODE) { Get-Content out\loss_py.err | ForEach-Object { Write-Host "  $_" }; return $none }
    $ada = @(Get-Content out\loss_ada.txt)
    $py = @(Get-Content out\loss_py.txt)
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $ulp = [Math]::Pow(2, -24)
    $bad = 0; $xentWorst = 0.0; $logitsMax = 0.0; $lossMax = 0.0
    function Read-Number([string]$s) {
        $v = 0.0
        if (-not [double]::TryParse($s, [Globalization.NumberStyles]::Float, $inv, [ref]$v) -or
            [double]::IsNaN($v) -or [double]::IsInfinity($v)) { return $null }
        return $v
    }
    $n = [Math]::Max($ada.Count, $py.Count)
    for ($i = 0; $i -lt $n; $i++) {
        $a = if ($i -lt $ada.Count) { $ada[$i] } else { '' }
        $p = if ($i -lt $py.Count) { $py[$i] } else { '' }
        $wa = @($a -split ' '); $wp = @($p -split ' ')
        $why = $null
        if ($wa[0] -eq 'seq' -or $wp[0] -eq 'seq') {
            if ($a -cne $p) { $why = 'different sequence' }
        } elseif ($wa[0] -eq 'xent') {
            if ($wa.Count -ne 5 -or $wp.Count -ne 5 -or $wa[1] -cne $wp[1] -or $wa[3] -ne $wp[3]) {
                $why = 'different case'
            } else {
                $ours = Read-Number $wa[4]; $exact = Read-Number $wp[4]
                if ($null -eq $ours -or $null -eq $exact) { $why = 'not a finite number' } else {
                    $limit = $ulp * (4 + 3 * [Math]::Log([int]$wa[3]) + 3 * [Math]::Abs($exact))
                    $ratio = [Math]::Abs($ours - $exact) / $limit
                    $xentWorst = [Math]::Max($xentWorst, $ratio)
                    if ($ratio -gt 1) { $why = ('{0:0.0} times the bound' -f $ratio) }
                }
            }
        } else {
            # "logits.p<t>[<i>] v ...", "loss.p<t> v" or "loss mean v"
            $skip = if ($wa[0] -eq 'loss') { 2 } else { 1 }
            $isLogits = $wa[0] -like 'logits.*'
            if ($wa.Count -ne $wp.Count -or $wa.Count -le $skip -or
                ($wa[0..($skip - 1)] -join ' ') -cne ($wp[0..($skip - 1)] -join ' ')) {
                $why = 'different label or count'
            } else {
                $limit = if ($isLogits) { $lossLogitsBound } else { $lossBound }
                for ($k = $skip; $k -lt $wa.Count; $k++) {
                    $x = Read-Number $wa[$k]; $y = Read-Number $wp[$k]
                    if ($null -eq $x -or $null -eq $y) { $why = 'not a finite number'; break }
                    $d = [Math]::Abs($x - $y)
                    if ($isLogits) { $logitsMax = [Math]::Max($logitsMax, $d) } else { $lossMax = [Math]::Max($lossMax, $d) }
                    if ($d -gt $limit) { $why = ('differs by {0:0.0e+0}' -f $d) }
                }
            }
        }
        if ($why) {
            if ($bad -lt $Show) {
                Write-Host "  line $($i + 1): $why"
                Write-Host "    model.py : $p"
                Write-Host "    llamada  : $a"
            }
            $bad++
        }
    }
    return @($bad, $n, $xentWorst, $logitsMax, $lossMax)
}

# The "backward" piece: for each element of each backward kernel's output,
# torch_ref.py prints the exact value (PyTorch's autograd in float64, on
# the same float32 inputs) and a magnitude, and per output array a count k
# of the rounding steps its float32 arithmetic takes (derived beside each
# kernel in torch_ref.py). Each element must satisfy
#   |llamada - exact| <= gamma_k * magnitude + 2^-147,  gamma_k = k u / (1 - k u)
# with u = 2^-24: Higham's first-order bound, plus a few subnormals for
# what float32 rounds to zero and float64 keeps. Its finite differences
# (float64, against autograd) and its check of model.py's float32 RMSNorm
# against the float64 formula print a ratio that must be at most 1.
function Test-Backward {
    $none = @(1, 0, 0.0, 0.0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    New-Item -ItemType Directory -Force out | Out-Null
    cmd /c "bin\llamada_dump.exe backward $Checkpoint > out\backward_ada.txt 2> out\backward_ada.err"
    if ($LASTEXITCODE) { Get-Content out\backward_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    # run.c's RoPE cosines and sines, which Python can't compute bit for bit.
    cmd /c "bin\ref_dump.exe rope_coefficients $Checkpoint > ""$scratchDir\rope_coefficients.txt"" 2> ""$scratchDir\rope_coefficients.err"""
    if ($LASTEXITCODE) { Get-Content (Join-Path $scratchDir 'rope_coefficients.err') | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py backward $Checkpoint ""$scratchDir\rope_coefficients.txt"" > out\backward_py.txt 2> out\backward_py.err"
    if ($LASTEXITCODE) { Get-Content out\backward_py.err | ForEach-Object { Write-Host "  $_" }; return $none }
    $ada = @(Get-Content out\backward_ada.txt)
    $py = @(Get-Content out\backward_py.txt)
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $u = [Math]::Pow(2, -24)
    $floor = [Math]::Pow(2, -147)
    $bad = 0; $compared = 0; $worst = 0.0; $oracleWorst = 0.0; $k = 0; $ai = 0
    function Read-Number([string]$s) {
        $v = 0.0
        if (-not [double]::TryParse($s, [Globalization.NumberStyles]::Float, $inv, [ref]$v) -or
            [double]::IsNaN($v) -or [double]::IsInfinity($v)) { return $null }
        return $v
    }
    function Report([string]$why, [string]$p, [string]$a) {
        if ($script:shown -lt $Show) {
            Write-Host "  $why"
            if ($p) { Write-Host "    exact   : $p" }
            if ($a) { Write-Host "    llamada : $a" }
        }
        $script:shown++
    }
    $script:shown = 0
    for ($i = 0; $i -lt $py.Count; $i++) {
        $p = $py[$i]
        $w = @($p -split ' ')
        if ($w[0] -eq 'case') {
            $a = if ($ai -lt $ada.Count) { $ada[$ai] } else { '' }
            $ai++
            if ($a -cne $p) { Report 'different case' $p $a; $bad++ }
        } elseif ($w[0] -eq 'bound') {
            $k = [int]$w[3]
        } elseif ($w[0] -eq 'fd' -or $w[0] -eq 'check') {
            $r = Read-Number $w[-1]
            if ($null -eq $r -or $r -gt 1) { Report "oracle self-check failed: $p" $null $null; $bad++ }
            else { $oracleWorst = [Math]::Max($oracleWorst, $r) }
        } else {
            $m = if ($i + 1 -lt $py.Count) { @($py[$i + 1] -split ' ') } else { @() }
            $i++
            $a = if ($ai -lt $ada.Count) { $ada[$ai] } else { '' }
            $ai++
            $wa = @($a -split ' ')
            if ($wa[0] -cne $w[0] -or $m.Count -eq 0 -or $m[0] -cne $w[0].Replace('[', '|abs[') -or
                $wa.Count -ne $w.Count -or $m.Count -ne $w.Count) {
                Report 'different label or count' $p $a; $bad++; continue
            }
            $gamma = $k * $u / (1 - $k * $u)
            for ($e = 1; $e -lt $w.Count; $e++) {
                $exact = Read-Number $w[$e]; $mag = Read-Number $m[$e]; $ours = Read-Number $wa[$e]
                if ($null -eq $exact -or $null -eq $mag -or $null -eq $ours) {
                    Report 'not a finite number' $p $a; $bad++; break
                }
                $ratio = [Math]::Abs($ours - $exact) / ($gamma * $mag + $floor)
                $worst = [Math]::Max($worst, $ratio)
                $compared++
                if ($ratio -gt 1) { Report ('{0} element {1}: {2:0.0} times its bound' -f $w[0], ($e - 1), $ratio) $p $a; $bad++; break }
            }
        }
    }
    if ($ai -ne $ada.Count) { Report "llamada printed $($ada.Count) lines, the oracle's cases $ai" $null $null; $bad++ }
    return @($bad, $compared, $worst, $oracleWorst)
}

# The "gradients" piece: Training.Backward's gradient of every weight, the
# sequences of $Sequences added into one set, after each sequence against
# model.py's autograd in float64 (tools/torch_ref.py), made to compute
# llamada's forward: run.c's RoPE cosines and sines and its 1e-5f, and no
# float32 casts. Tolerances, per tensor and layer, fixed before the first
# comparison: relative L2 error at most 1e-4, and the largest element's
# error at most 1e-3 of the largest exact element. float32's u is 6e-8; a
# gradient element sums over up to 256 positions and 768 hidden units,
# through a dozen kernels a layer, six layers deep; errors that grow like
# the square root of the terms come to about 1e-5, so 1e-4 leaves a
# margin, and a position left out (1/256 = 4e-3) is 40 times over it.
# PyTorch's own float32 gradients must meet the same tolerances (a check
# on the oracle). Also: llamada's logits (run.c's) at each sequence's
# first and last position within 1e-4 of the exact run's, its mean loss
# within 1e-5; the changes to model.py must change its logits (else they
# didn't take); and finite differences of the exact run at each tensor's
# largest gradient must agree with it (torch_ref.py's bound).
$gradTol = @{ L2 = 1e-4; Max = 1e-3; Logits = 1e-4; Loss = 1e-5 }

# $Dump: llamada_dump's gradients command (gradients on the CPU, or
# tf32x3_gradients on the GPU's tensor cores, "tf32", held to the same
# tolerances: the user's choice); $Tol: its tolerances.
function Test-Gradients([string]$Dump = 'gradients', $Tol = $gradTol) {
    $none = @(1, 0, 0.0, 0.0, 0.0, 0.0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    $out = if ($Dump -eq 'gradients') { 'out\grad' } else { "out\$Dump" }
    New-Item -ItemType Directory -Force $out | Out-Null
    $dir = Join-Path $scratchDir $(if ($Dump -eq 'gradients') { 'grad' } else { $Dump })
    New-Item -ItemType Directory -Force $dir | Out-Null
    Remove-Item (Join-Path $dir 'g.seq*.bin') -ErrorAction SilentlyContinue
    cmd /c "bin\llamada_dump.exe $Dump $Checkpoint $Sequences ""$dir\g"" > $out\ada.txt 2> $out\ada.err"
    if ($LASTEXITCODE) { Get-Content $out\ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "bin\ref_dump.exe rope_coefficients $Checkpoint > ""$scratchDir\rope_coefficients.txt"" 2> ""$scratchDir\rope_coefficients.err"""
    if ($LASTEXITCODE) { Get-Content (Join-Path $scratchDir 'rope_coefficients.err') | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py gradients $Checkpoint $Sequences ""$scratchDir\rope_coefficients.txt"" $out\ada.txt ""$dir\g"" > $out\py.txt 2> $out\py.err"
    if ($LASTEXITCODE) { Get-Content $out\py.err | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; return $none }
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $bad = 0; $n = 0; $worst = 0.0; $oracle = 0.0; $logits = 0.0; $loss = 0.0; $shown = 0
    function Note([string]$why) {
        if ($script:shown -lt $Show) { Write-Host "  $why" }
        $script:shown++
    }
    $script:shown = 0
    foreach ($line in Get-Content $out\py.txt) {
        $w = @($line -split ' ')
        switch ($w[0]) {
            'grad' {
                $n++
                $r = [Math]::Max([double]::Parse($w[4], $inv) / $Tol.L2, [double]::Parse($w[6], $inv) / $Tol.Max)
                $o = [Math]::Max([double]::Parse($w[8], $inv) / $Tol.L2, [double]::Parse($w[10], $inv) / $Tol.Max)
                $worst = [Math]::Max($worst, $r); $oracle = [Math]::Max($oracle, $o)
                if ($r -gt 1) { Note ("sequence {0} {1}: L2 {2}, largest {3}" -f $w[1], $w[2], $w[4], $w[6]); $bad++ }
                if ($o -gt 1) { Note ("oracle: model.py's float32, sequence {0} {1}: L2 {2}, largest {3}" -f $w[1], $w[2], $w[8], $w[10]); $bad++ }
            }
            'logits' {
                $p = [double]::Parse($w[3], $inv); $c = [double]::Parse($w[5], $inv)
                $logits = [Math]::Max($logits, $p)
                if ($p -gt $Tol.Logits) { Note "sequence $($w[1]): logits $p from the exact run's"; $bad++ }
                if (-not ($c -gt 0)) { Note "oracle: the changes to model.py changed nothing (sequence $($w[1]))"; $bad++ }
            }
            'loss' {
                $d = [Math]::Abs([double]::Parse($w[3], $inv) - [double]::Parse($w[5], $inv))
                $loss = [Math]::Max($loss, $d)
                if ($d -gt $Tol.Loss) { Note "sequence $($w[1]): mean loss $d from the exact run's"; $bad++ }
            }
            'fd' {
                $r = [double]::Parse($w[-1], $inv)
                $oracle = [Math]::Max($oracle, $r)
                if (-not ($r -le 1)) { Note "oracle: finite differences, $line"; $bad++ }
            }
        }
    }
    if ($n -eq 0) { Note 'no gradients compared'; $bad++ }
    return @($bad, $n, $worst, $oracle, $logits, $loss)
}

# The "optimizer" piece: train.py's optimizer step. llamada_dump writes, to
# a scratch folder, the gradient of every sequence of $Sequences together
# before and after clipping at 1.0, then the parameters and both moments
# after an AdamW step at iteration 0 (learning rate 0: only the moments
# move); then the last sequence's gradient, clipped at 1000 (not reached),
# and a step at iteration 1500. tools/torch_ref.py runs clip_grad_norm_ and
# torch.optim.AdamW, as model.py's configure_optimizers builds it, in
# float64 on llamada's own inputs (step 2 from llamada's step-1 state) and
# compares every element within per-element bounds derived in
# torch_ref.py (gamma_k times a magnitude, as in "backward"; worst ratio
# printed per tensor), torch's own float32 AdamW within the same bounds.
# Fixed here, before the first comparison: every ratio at most 1; the
# norms within 1e-12 of torch's in relative terms; train.py's learning
# rate (its get_lr, lifted) within 4 ulps.
function Test-Optimizer {
    $none = @(1, 0, 0.0, 0.0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    $dir = Join-Path $scratchDir 'optimizer'
    New-Item -ItemType Directory -Force $dir | Out-Null
    Remove-Item (Join-Path $dir '*.bin') -ErrorAction SilentlyContinue
    cmd /c "bin\llamada_dump.exe optimizer $Checkpoint $Sequences ""$dir"" > out\optimizer_ada.txt 2> out\optimizer_ada.err"
    if ($LASTEXITCODE) { Get-Content out\optimizer_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py optimizer $Checkpoint out\optimizer_ada.txt ""$dir"" > out\optimizer_py.txt 2> out\optimizer_py.err"
    if ($LASTEXITCODE) { Get-Content out\optimizer_py.err | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; return $none }
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $bad = 0; $n = 0; $worst = 0.0; $oracle = 0.0
    $script:shown = 0
    function Note([string]$why) {
        if ($script:shown -lt $Show) { Write-Host "  $why" }
        $script:shown++
    }
    foreach ($line in Get-Content out\optimizer_py.txt) {
        $w = @($line -split ' ')
        switch ($w[0]) {
            'lr' {
                $ours = [double]::Parse($w[4], $inv); $theirs = [double]::Parse($w[6], $inv)
                if ([Math]::Abs($ours - $theirs) -gt 4 * [Math]::Pow(2, -52) * [Math]::Abs($theirs)) { Note "learning rate: $line"; $bad++ }
                $n++
            }
            'clip' {
                $ours = [double]::Parse($w[3], $inv); $exact = [double]::Parse($w[5], $inv)
                if ([Math]::Abs($ours - $exact) -gt 1e-12 * $exact) { Note "clipping norm: $line"; $bad++ }
            }
            { $_ -in 'adamw', 'bound' } {
                $r = [double]::Parse($w[-3], $inv)
                $n++; $worst = [Math]::Max($worst, $r)
                if (-not ($r -le 1)) { Note $line; $bad++ }
            }
            'torch32' {
                $r = [double]::Parse($w[-3], $inv)
                $oracle = [Math]::Max($oracle, $r)
                if (-not ($r -le 1)) { Note "oracle: $line"; $bad++ }
            }
        }
    }
    if ($n -eq 0) { Note 'nothing compared'; $bad++ }
    return @($bad, $n, $worst, $oracle)
}

# The "stories" and "validation" pieces read TinyStories' validation shard,
# data00.json in -Data (README: Training data), through
# tools/tinystories_ref.py, which takes the stories out of the JSON as
# tinystories.py does. The stories they encode: the first 300; the first
# with each character other than printable ASCII and newline that the
# shard holds (curly quotes and apostrophes, in the first 300, then the
# opening single quote, an en dash, a tab, e acute, an em dash, an
# ellipsis, a no-break space, n tilde); the two stories that are empty
# once stripped; the longest; the last.
$storyPick = '0-299,355,936,1111,1133,7786,17258,22731,26324,44150,52743,85709,99999'

function Get-CheckStories {
    $json = Join-Path $Data 'data00.json'
    if (-not (Test-Path $json)) {
        Write-Host "  $json is missing (README: Training data)"
        return $null
    }
    New-Item -ItemType Directory -Force $scratchDir, out | Out-Null
    $stories = Join-Path $scratchDir 'check.stories'
    $err = Join-Path $scratchDir 'stories_py.err'
    cmd /c "python -I tools\tinystories_ref.py stories ""$json"" ""$stories"" $storyPick > nul 2> ""$err"""
    if ($LASTEXITCODE) { Get-Content $err | ForEach-Object { Write-Host "  $_" }; return $null }
    return $stories
}

# The "stories" piece: the stories above encoded by run.c's own encode()
# (ref_dump pretokenize) and by llamada_train pretokenize, with one task
# and with eight; the three shards must hold the same bytes.
function Test-Stories {
    $none = @(1, 0, 0)
    $stories = Get-CheckStories
    if (-not $stories) { return $none }
    $cFile = Join-Path $scratchDir 'stories_c.bin'
    cmd /c "bin\ref_dump.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$cFile"" > nul 2> out\stories_c.err"
    if ($LASTEXITCODE) { Get-Content out\stories_c.err | ForEach-Object { Write-Host "  $_" }; return $none }
    $cBytes = [IO.File]::ReadAllBytes($cFile)
    $bad = 0; $count = 0; $ids = 0
    foreach ($j in 1, 8) {
        $aFile = Join-Path $scratchDir "stories_ada_j$j.bin"
        cmd /c "bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$aFile"" -j $j > out\stories_ada.txt 2> out\stories_ada.err"
        if ($LASTEXITCODE) { Get-Content out\stories_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
        if ((Get-Content out\stories_ada.txt) -match '^(\d+) stories, (\d+) ids$') {
            $count = [int]$Matches[1]; $ids = [int]$Matches[2]
        }
        $aBytes = [IO.File]::ReadAllBytes($aFile)
        if (-not [Linq.Enumerable]::SequenceEqual([byte[]]$cBytes, [byte[]]$aBytes)) {
            $bad++
            $k = 0
            while ($k -lt $cBytes.Count -and $k -lt $aBytes.Count -and $cBytes[$k] -eq $aBytes[$k]) { $k++ }
            $at = [Math]::Floor($k / 2)
            $story = 0
            for ($i = 0; $i -le [Math]::Min($at, [Math]::Floor($cBytes.Count / 2) - 1); $i++) {
                if ($cBytes[2 * $i] -eq 1 -and $cBytes[2 * $i + 1] -eq 0) { $story++ }
            }
            Write-Host ("  -j {0}: {1} ids, run.c {2}; they differ from id {3}, in story {4} of {5} (counting BOS)" -f
                        $j, ($aBytes.Count / 2), ($cBytes.Count / 2), $at, $story, $count)
        }
    }
    return @($bad, $count, $ids)
}

# The "windows" piece: the windows training reads across shards. On 50
# small shards of random ids (data00 .. data49, shard k with 1 + k mod 5
# windows and a last partial batch of 37k mod 256 ids, so every count of
# windows and of left-over ids comes up), tinystories_ref.py train-windows
# lists the first 400 windows of the training split, past two passes over
# its 49 shards, and llamada_train windows reads them: it must print,
# byte for byte, every window's 257 ids as tinystories.py's own
# PretokDataset yields them (torch_ref.py pretok). That holds the lift
# (the names shuffled, each shard's windows in turn from the same rng, the
# next pass's names shuffled again in place, the last partial batch
# dropped, data00 left to the validation split) and llamada's reading
# (each shard in its place in one array of ids) to train.py's own. Then:
# the list made from data26.bin alone (train-windows on a shard, as the
# other pieces make theirs) must be the folder's list's first shard, so a
# list made from more shards goes on from one made from fewer;
# tinystories_ref.py must refuse a count that reads on into a shard that
# isn't there, naming it; and llamada_train must refuse, each with its own
# line: a file that names shards given a shard, one that names none given
# a folder, a named shard that isn't there, one not a whole number of ids,
# a window that runs past its shard (into the next, in the one array),
# windows before the first "shard" line, and, in a list of one shard's
# windows (the form every other piece uses), a window one id past it.
function Test-Windows {
    $none = @(1, 0, 0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    New-Item -ItemType Directory -Force out | Out-Null
    $root = Join-Path $scratchDir 'windows'
    $folder = Join-Path $root 'TinyStories_all_data'   # as tinystories.py names it
    Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $folder | Out-Null
    $rng = [Random]::new(2026)
    $size = @{}
    for ($k = 0; $k -lt 50; $k++) {
        $ids = 256 * (1 + $k % 5 + 1) + ($k * 37) % 256
        $b = [byte[]]::new(2 * $ids); $rng.NextBytes($b)
        $name = 'data{0:D2}.bin' -f $k
        [IO.File]::WriteAllBytes((Join-Path $folder $name), $b)
        $size[$name] = $ids
    }
    $count = 400
    $windows = Join-Path $root 'windows.txt'
    cmd /c "python -I tools\tinystories_ref.py train-windows ""$folder"" $count ""$windows"" > nul 2> out\windows_py.err"
    if ($LASTEXITCODE) { Get-Content out\windows_py.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py pretok ""$folder"" $count > out\windows_py.txt 2>> out\windows_py.err"
    if ($LASTEXITCODE) { Get-Content out\windows_py.err | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "bin\llamada_train.exe windows ""$folder"" ""$windows"" > out\windows_ada.txt 2> out\windows_ada.err"
    if ($LASTEXITCODE) { Get-Content out\windows_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    $bad = 0; $n = 0
    $py = @(Get-Content out\windows_py.txt); $ada = @(Get-Content out\windows_ada.txt)
    for ($i = 0; $i -lt [Math]::Max($py.Count, $ada.Count); $i++) {
        $n++
        if ($i -ge $py.Count -or $i -ge $ada.Count -or $py[$i] -cne $ada[$i]) {
            if ($bad -lt $Show) { Write-Host "  window $($i + 1): llamada's ids are not PretokDataset's" }
            $bad++
        }
    }
    if ($py.Count -ne $count) { Write-Host "  PretokDataset gave $($py.Count) windows, not $count"; $bad++ }
    # Past two passes over the 49 shards.
    $lines = @(Get-Content $windows)
    $readings = @($lines | Where-Object { $_.StartsWith('shard ') }).Count
    $n++
    if ($readings -le 2 * 49) { Write-Host "  $readings shard readings: the windows don't reach a third pass"; $bad++ }
    # The list made from data26.bin alone: the folder's list's first shard.
    $alone = Join-Path $root 'alone.txt'
    $w26 = [Math]::Floor($size['data26.bin'] / 256) - 1
    cmd /c "python -I tools\tinystories_ref.py train-windows ""$folder\data26.bin"" $w26 ""$alone"" > nul 2>> out\windows_py.err"
    $code = $LASTEXITCODE
    $first = @(Get-Content $alone -ErrorAction SilentlyContinue)
    $n++
    if ($code -or $first.Count -ne $w26 + 1 -or $first[0] -cne $lines[0] -or $lines[1] -cne 'shard data26.bin' -or
        ($first[1..$w26] -join "`n") -cne ($lines[2..($w26 + 1)] -join "`n") -or -not $lines[$w26 + 2].StartsWith('shard ')) {
        Write-Host "  the list made from data26.bin alone is not the folder's list's first shard"; $bad++
    }
    # A folder holding data26.bin alone: a count past its windows reads on
    # into data24.bin, which isn't there.
    $only = Join-Path $root 'only26\TinyStories_all_data'
    New-Item -ItemType Directory -Force $only | Out-Null
    Copy-Item (Join-Path $folder 'data26.bin') $only
    cmd /c "python -I tools\tinystories_ref.py train-windows ""$only"" $($w26 + 1) ""$root\past.txt"" > nul 2> out\windows_past.err"
    $code = $LASTEXITCODE
    $n++
    if (-not $code -or -not ((Get-Content out\windows_past.err -Raw) -match "into data24\.bin, which isn't there")) {
        Write-Host "  tinystories_ref.py: a count past data26.bin's windows, with no data24.bin, not refused naming it (status $code)"; $bad++
    }
    # llamada_train's refusals.
    $odd = Join-Path $root 'odd'
    New-Item -ItemType Directory -Force $odd | Out-Null
    $b = [IO.File]::ReadAllBytes((Join-Path $folder 'data24.bin'))
    [IO.File]::WriteAllBytes((Join-Path $odd 'data24.bin'), $b[0..($b.Length - 2)])
    [IO.File]::WriteAllText((Join-Path $root 'odd.txt'), "max_seq_len 256`nshard data24.bin`n0`n")
    # data24 after it, so that the window would read on into it.
    [IO.File]::WriteAllText((Join-Path $root 'past26.txt'), "max_seq_len 256`nshard data26.bin`n$($size['data26.bin'] - 256)`nshard data24.bin`n0`n")
    [IO.File]::WriteAllText((Join-Path $root 'before.txt'), "max_seq_len 256`n0`nshard data26.bin`n0`n")
    [IO.File]::WriteAllText((Join-Path $root 'past_one.txt'), "max_seq_len 256`n0`n$($size['data26.bin'] - 256)`n")
    $cases = @(
        @('a file that names shards, given a shard', """$folder\data26.bin"" ""$windows""", 'names its shards: give the folder'),
        @('a file that names no shard, given a folder', """$folder"" ""$alone""", 'names no shard: give the shard'),
        @('a named shard that is not there', """$only"" ""$windows""", 'data24.bin: no such shard'),
        @('a shard not a whole number of ids', """$odd"" ""$root\odd.txt""", 'data24.bin: not a whole number of uint16 ids'),
        @('a window past its shard', """$folder"" ""$root\past26.txt""", "runs past data26.bin's"),
        @('windows before the first shard line', """$folder"" ""$root\before.txt""", 'windows before its first "shard" line'),
        @('a window past the shard of a list of one', """$folder\data26.bin"" ""$root\past_one.txt""", "window 2 at $($size['data26.bin'] - 256) runs past"))
    foreach ($c in $cases) {
        $why, $line, $words = $c
        $n++
        cmd /c "bin\llamada_train.exe windows $line > out\windows_refused.txt 2> out\windows_refused.err"
        $code = $LASTEXITCODE
        $err = @(Get-Content out\windows_refused.err)
        if ($code -ne 1 -or (Get-Item out\windows_refused.txt).Length -ne 0 -or $err.Count -ne 1 -or
            -not $err[0].StartsWith('llamada_train: ') -or -not $err[0].Contains($words)) {
            Write-Host "  $why`: not refused with its line (status $code): $($err -join ' / ')"; $bad++
        }
    }
    if ($bad -eq 0) { Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue }
    return @($bad, $n, $readings)
}

# The "validation" piece: llamada_train eval against model.py (torch_ref.py
# validation) on the first 8 windows train.py's validation batches would
# read from the stories above, pretokenized, with eight tasks; and at the
# same time the first 2 with one task, the second on the activations the
# first left, which must give the same lines, bit for bit. (A window takes
# about a minute in a development build.) Both run with --device=cpu. Then
# where eval runs, as "text" checks llamada's device: no --device=cpu run
# may say "llamada_train: on the GPU (...)" on stderr; on the first 2
# windows, with exact matmuls, so that every device must print the
# one-task run's bytes, --device=cuda tells whether there is a GPU (without
# one it must say so); no --device must say that line where there is one
# and nothing where there isn't (llamada_train says it only for the
# default, so --device=cuda isn't held to it); and with every device hidden
# (CUDA_VISIBLE_DEVICES=-1) no --device runs on the CPU, saying nothing,
# while --device=cuda stops, exit 1, nothing on stdout, saying there is no
# GPU.
$gpuLine = '^llamada_train: on the GPU \('   # its line, as "training" reads it too
# Its bound, fixed before the first comparison: each window's loss, and
# their mean, within 2e-4 of model.py's, the "loss" piece's bound for a
# sequence's mean loss, for the same reason: the same functions with sums
# in another order, float32 noise of order 1e-5, while the targets one
# position off, or a mean over one position more, moves a loss of 1.5 by
# more than 5e-3.
$validationBound = 2e-4

function Test-Validation {
    $none = @(1, 0, 0.0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    $stories = Get-CheckStories
    if (-not $stories) { return $none }
    $shard = Join-Path $scratchDir 'validation.bin'
    $windows = Join-Path $scratchDir 'validation_windows.txt'
    $first = Join-Path $scratchDir 'validation_windows2.txt'
    cmd /c "bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$shard"" -j 8 > nul 2> out\validation_ada.err"
    if ($LASTEXITCODE) { Get-Content out\validation_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python -I tools\tinystories_ref.py windows ""$shard"" 8 ""$windows"" > nul 2> out\validation_py.err"
    if ($LASTEXITCODE) { Get-Content out\validation_py.err | ForEach-Object { Write-Host "  $_" }; return $none }
    [IO.File]::WriteAllText($first, ((@(Get-Content $windows) | Select-Object -First 3) -join "`n") + "`n")
    $single = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "eval $Checkpoint ""$shard"" ""$first"" --device=cpu -j 1" `
        -RedirectStandardOutput out\validation_ada1.txt -RedirectStandardError out\validation_ada1.err
    $null = $single.Handle   # so that ExitCode is kept
    cmd /c "bin\llamada_train.exe eval $Checkpoint ""$shard"" ""$windows"" --device=cpu -j 8 > out\validation_ada.txt 2> out\validation_ada.err"
    $code = $LASTEXITCODE
    $single.WaitForExit()
    if ($code) { Get-Content out\validation_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    if ($single.ExitCode) { Get-Content out\validation_ada1.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py validation $Checkpoint ""$shard"" ""$windows"" > out\validation_py.txt 2> out\validation_py.err"
    if ($LASTEXITCODE) { Get-Content out\validation_py.err | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; return $none }
    $ada = @(Get-Content out\validation_ada.txt)
    $py = @(Get-Content out\validation_py.txt)
    $one = @(Get-Content out\validation_ada1.txt)
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $bad = 0; $n = 0; $worst = 0.0
    $lines = [Math]::Max($ada.Count, $py.Count)
    for ($i = 0; $i -lt $lines; $i++) {
        $a = if ($i -lt $ada.Count) { $ada[$i] } else { '' }
        $p = if ($i -lt $py.Count) { $py[$i] } else { '' }
        $wa = @($a -split ' '); $wp = @($p -split ' ')
        # "window <k> start <s> loss <v>", or "mean <v> windows <n> ..."
        $at = if ($wa[0] -eq 'window') { 5 } else { 1 }
        $why = $null
        $same = if ($at -eq 5) { ($wa[0..4] -join ' ') -ceq ($wp[0..4] -join ' ') }
                else { $wa[0] -eq 'mean' -and $wp[0] -eq 'mean' -and $wa[3] -eq $wp[3] }
        $x = 0.0; $y = 0.0
        if ($wa.Count -le $at -or $wp.Count -le $at -or -not $same) {
            $why = 'different label'
        } elseif (-not [double]::TryParse($wa[$at], [Globalization.NumberStyles]::Float, $inv, [ref]$x) -or
                  -not [double]::TryParse($wp[$at], [Globalization.NumberStyles]::Float, $inv, [ref]$y) -or
                  [double]::IsNaN($x) -or [double]::IsInfinity($x)) {
            $why = 'not a finite number'
        } else {
            $d = [Math]::Abs($x - $y)
            $worst = [Math]::Max($worst, $d)
            if ($d -gt $validationBound) { $why = ('differs by {0:0.0e+0}' -f $d) }
            if ($at -eq 5) { $n++ }
        }
        if ($why) {
            if ($bad -lt $Show) {
                Write-Host "  line $($i + 1): $why"
                Write-Host "    model.py : $p"
                Write-Host "    llamada  : $a"
            }
            $bad++
        }
    }
    for ($i = 0; $i -lt 2; $i++) {
        if ($i -ge $one.Count -or $one[$i] -cne $ada[$i]) {
            if ($bad -lt $Show) {
                Write-Host "  window $($i + 1), one task : $(if ($i -lt $one.Count) { $one[$i] })"
                Write-Host "  window $($i + 1), eight    : $($ada[$i])"
            }
            $bad++
        }
    }
    # Where eval runs (above).
    foreach ($e in 'out\validation_ada.err', 'out\validation_ada1.err') {
        if (Select-String -Path $e -Pattern $gpuLine -Quiet) {
            Write-Host "  eval --device=cpu ($e): said it ran on the GPU"; $bad++
        }
    }
    $oneBytes = [IO.File]::ReadAllBytes((Join-Path $PWD 'out\validation_ada1.txt'))
    $hide = 'set CUDA_VISIBLE_DEVICES=-1&& '
    $gpu = $false; $probe = ''
    foreach ($r in @(@('cuda', ' --device=cuda', ''), @('default', '', ''),
                     @('hidden', '', $hide), @('hidden_cuda', ' --device=cuda', $hide))) {
        $name, $dev, $h = $r
        $what = "eval$(if ($dev) { $dev } else { ' (no --device)' })$(if ($h) { ' (no GPU visible)' })"
        cmd /c "${h}bin\llamada_train.exe eval $Checkpoint ""$shard"" ""$first""$dev -matmul exact -j 2 > out\validation_$name.txt 2> out\validation_$name.err"
        $code = $LASTEXITCODE
        $out = [IO.File]::ReadAllBytes((Join-Path $PWD "out\validation_$name.txt"))
        $err = @(Get-Content "out\validation_$name.err")
        if ($name -eq 'hidden_cuda' -or ($name -eq 'cuda' -and $code)) {
            # refused: every device hidden, or no GPU at all
            if ($name -eq 'cuda') { $probe = $err -join ' ' }
            if ($code -ne 1 -or $out.Length -ne 0 -or -not ($err -match '^llamada_train: no GPU: ')) {
                Write-Host ("  {0}: exit {1}, {2} bytes on stdout, stderr '{3}'" -f $what, $code, $out.Length, ($err -join ' '))
                $bad++
            }
            continue
        }
        if ($name -eq 'cuda') { $gpu = $true }
        if ($code -or -not [Linq.Enumerable]::SequenceEqual([byte[]]$oneBytes, [byte[]]$out)) {
            Write-Host "  ${what}: exit $code, not the bytes eval --device=cpu printed"
            $err | ForEach-Object { Write-Host "    $_" }
            $bad++
        }
        $said = [bool]($err -match $gpuLine)
        if ($name -ne 'cuda' -and $said -ne ($gpu -and -not $h)) {
            Write-Host ("  {0}: {1}" -f $what, $(if ($said) { 'said it ran on the GPU' } else {
                "no 'llamada_train: on the GPU (...)' line on stderr, with a GPU" }))
            $bad++
        }
    }
    $note = if ($gpu) {
        'with exact matmuls the same bytes by default, on the GPU (saying so on stderr), with --device=cuda, and' +
        ' with no GPU visible, on the CPU (saying nothing; --device=cuda then refused); no --device=cpu run says' +
        ' it is on the GPU'
    } else {
        "with exact matmuls the same bytes by default, on the CPU, saying nothing: no GPU ($probe);" +
        ' --device=cuda refused, also with no GPU visible; no --device=cpu run says it is on the GPU'
    }
    return @($bad, $n, $worst, $note)
}

# The "training" piece: llamada_train train, train.py's training loop, on
# windows of the stories above, pretokenized (tinystories_ref.py
# train-windows: they stand for data26.bin, train.py's first training
# shard), two iterations of two micro-steps of two windows, with three
# tasks, every gradient, weight and moment written out (-dump); and at the
# same time its first iteration with one task, which must write the same
# files and lines, byte for byte. tools/torch_ref.py training takes each
# iteration from llamada's own state before it: train.py's micro-steps on
# model.py in float64 (made to compute llamada's forward, as for
# "gradients") give the exact gradient before clipping and each window's
# loss; torch's clip_grad_norm_ and AdamW in float64, on llamada's own
# gradient, give the clipping and the step, as for "optimizer"; train.py's
# get_lr gives the rate. The settings are train.py's but for batch_size 2,
# gradient_accumulation_steps 2, max_iters 2 and warmup_iters 0 (rates
# 5e-4 at iteration 0 and 2.5e-4 at 1, neither 0, so that the second
# gradient is taken where the first step moved the weights), and grad_clip
# 12.0, between the two iterations' norms (8.4 and 19.8, read from
# llamada alone before any comparison), so that one clips and one doesn't.
# Bounds, fixed before the first comparison:
# - each window's loss within 2e-4 of the exact one, "validation"'s bound;
# - each tensor's gradient, per layer, within "gradients"' tolerances (L2
#   1e-4, the largest element's error 1e-3 of the largest): each window's
#   gradient is Backward's, as checked there, and the four are added in
#   float32, four more roundings an element; a window left out (a quarter
#   of the gradient) or the loss not divided by gradient_accumulation_steps
#   (twice the gradient) is thousands of times over;
# - the norm within 1e-4 of the exact gradient's, which the L2 bound
#   implies;
# - the exact gradient at iteration 1 at least 1e-2 (a hundred times the L2
#   tolerance) from the same micro-steps' at the checkpoint's weights, so
#   that a step not taken, or weights not reloaded, would show;
# - clipping, the rate and AdamW as "optimizer" bounds them (every ratio at
#   most 1, torch's norm of llamada's gradient within 1e-12 of llamada's,
#   the rate within 4 ulps of get_lr's), and iteration 0 not clipped, 1
#   clipped, by llamada's account and by torch's coefficient.
# And saving, resuming and evaluating (llamada_train -save,
# --init_from=resume, and train.py's estimate_loss and its saves, on
# validation windows tinystories_ref.py picks from the same shard):
# - The one-task run, given no validation data, also saves after its
#   iteration. Its model.bin must be the checkpoint's header and RoPE
#   tables with that iteration's weights (iter0.p.bin) in their places,
#   which nothing else would see (run.c skips the tables), and its
#   ckpt.bin the count 1, best_val_loss 1e9 (none yet), those bytes and
#   the moments (iter0.m.bin, .v.bin); run.c must print from that model.bin
#   what llamada prints.
# - The run of two evaluates at both iterations ($evalSettings: two
#   batches of each split, of the 8 training windows and 5 validation
#   windows listed) with always_save_checkpoint. Each evaluation's losses
#   must be within $trainTol.Loss of train.py's estimate_loss on model.py
#   in float64 at llamada's weights before that iteration's step
#   (torch_ref.py), the bound of the window losses they are means of; its
#   "step" lines must be what Python's format prints from them; it must
#   evaluate and save where train.py does (never at iteration 0). The validation loss
#   must rise at iteration 1 (step 0's rate, 5e-4, overfits the windows it
#   reads), by torch's account and by more than twice the bound, so that
#   llamada's comparison can't go the other way, the save at 1 is
#   always_save_checkpoint's (best_val_loss the worse loss, as train.py
#   sets it), and an evaluation of stale weights would show. That save:
#   the count 1, iteration 1's val loss, iteration 0's weights and moments.
# - A run with eval_only, one task, -save: it must print the run of two's
#   iteration-0 evaluation (two tasks') and nothing more, and save the
#   checkpoint untouched with the count 0 and that val loss.
# - Three runs resumed for iteration 1, at once. From the one-task run's
#   save (best_val_loss 1e9, so that its evaluation improves on it and
#   saves without always_save_checkpoint): it must print the run of two's
#   lines from "step 1" on and write iteration 1's files as it did, byte
#   for byte, then save (-save) over the files it resumed from: model.bin
#   with iteration 1's weights and the tables carried through ckpt.bin,
#   ckpt.bin the count 2, iteration 1's val loss, those weights and
#   iteration 1's moments, and no .tmp file left. From the run of two's
#   save without always_save_checkpoint: its evaluation meets the val loss
#   saved as best_val_loss, and must not save (only "<" improves, and
#   best_val_loss must come back from ckpt.bin). From the same save with
#   eval_interval 2 and eval_only: it must not evaluate at iteration 1,
#   and must train (train.py reads eval_only only at iteration 0).
# For "training" alone (seconds each): a model saved untouched (-iters 0)
# must write back the file it came from, tied and untied, and its ckpt.bin
# those bytes after the count 0 and best_val_loss 1e9, with zero moments;
# and a missing, truncated or foreign ckpt.bin, one of version 1, one whose
# best_val_loss is a NaN, one whose best_val_loss is infinite, one with a
# second moment below 0,
# init_from=scratch, a checkpoint given with init_from=resume, an
# evaluation setting without validation data, and training or validation
# windows fewer than an evaluation reads must each be refused with its own
# line of llamada_train's. And train's device, as "validation" checks
# eval's: the checkpoint saved untouched (-iters 0) with --device=cuda,
# where there is a GPU (refused, saying so, without one), and with no
# --device, which must say "llamada_train: on the GPU (...)" on stderr
# where there is a GPU and nothing where there isn't; no --device=cpu
# round trip may say it.
$trainSettings = '--batch_size=2 --gradient_accumulation_steps=2 --max_iters=2 --warmup_iters=0 --grad_clip=12.0'
# An evaluation at every iteration, two batches of each split.
$evalSettings = '--eval_interval=1 --eval_iters=2'
$trainTol = @{ Loss = 2e-4; L2 = 1e-4; Max = 1e-3; Norm = 1e-4; Moved = 1e-2 }

# $Extra: more of llamada_train's options for both runs (--device=cpu,
# or --device=cuda for "tf32"); $Name: the runs' files' name.
function Test-Training([string]$Extra = '--device=cpu', [string]$Name = 'training') {
    $none = @(1, 0, 0.0, 0.0)
    cmd /c "python -c ""import torch, numpy"" > nul 2>&1"
    if ($LASTEXITCODE) {
        Write-Host '  python with torch and numpy is needed (README: Setup)'
        return $none
    }
    $stories = Get-CheckStories
    if (-not $stories) { return $none }
    # The shard stands for data26.bin, train.py's first training shard, in
    # a folder of its own, and the training windows are listed from the
    # folder (a "shard data26.bin" line, then the starts listed from the
    # shard alone), so that every run here reads a folder of shards as the
    # long runs do; the validation windows come from the shard.
    $shards = Join-Path $scratchDir 'training_shards'
    $shard = Join-Path $shards 'data26.bin'
    $windows = Join-Path $scratchDir 'training_windows.txt'
    New-Item -ItemType Directory -Force $shards | Out-Null
    $dir = Join-Path $scratchDir $Name
    $dir1 = Join-Path $scratchDir "${Name}1"
    $dir2 = Join-Path $scratchDir "${Name}2"           # the resumed run's
    $save = Join-Path $scratchDir "${Name}_save"      # its out_dir
    $dirE = Join-Path $scratchDir "${Name}_eval"      # the eval_only run's
    $saveE = Join-Path $scratchDir "${Name}_saveE"    # its out_dir
    $saveB = Join-Path $scratchDir "${Name}_saveB"    # the run of two's
    $valWindows = Join-Path $scratchDir 'training_val_windows.txt'
    foreach ($d in $dir, $dir1, $dir2, $dirE) {
        New-Item -ItemType Directory -Force $d | Out-Null
        Remove-Item (Join-Path $d '*.bin') -ErrorAction SilentlyContinue
    }
    Remove-Item -Recurse -Force $save, $saveE, $saveB -ErrorAction SilentlyContinue
    cmd /c "bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$shard"" -j 8 > nul 2> out\${Name}_prep.err"
    if ($LASTEXITCODE) { Get-Content out\${Name}_prep.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python -I tools\tinystories_ref.py train-windows ""$shards"" 8 ""$windows"" > nul 2>> out\${Name}_prep.err"
    if ($LASTEXITCODE) { Get-Content out\${Name}_prep.err | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python -I tools\tinystories_ref.py windows ""$shard"" 5 ""$valWindows"" > nul 2>> out\${Name}_prep.err"
    if ($LASTEXITCODE) { Get-Content out\${Name}_prep.err | ForEach-Object { Write-Host "  $_" }; return $none }
    $val = """$shard"" ""$valWindows"""   # the validation shard and windows
    $single = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "train $Checkpoint ""$shards"" ""$windows"" $trainSettings $Extra -iters 1 -save --out_dir=""$save"" -dump ""$dir1"" -j 1" `
        -RedirectStandardOutput out\${Name}_ada1.txt -RedirectStandardError out\${Name}_ada1.err
    $null = $single.Handle   # so that ExitCode is kept
    $evalOnly = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "train $Checkpoint ""$shards"" ""$windows"" $val $trainSettings $Extra --eval_iters=2 --eval_only=True -save --out_dir=""$saveE"" -dump ""$dirE"" -j 1" `
        -RedirectStandardOutput out\${Name}_adaE.txt -RedirectStandardError out\${Name}_adaE.err
    $null = $evalOnly.Handle
    cmd /c "bin\llamada_train.exe train $Checkpoint ""$shards"" ""$windows"" $val $trainSettings $evalSettings --always_save_checkpoint=True $Extra --out_dir=""$saveB"" -iters 2 -dump ""$dir"" -j 3 > out\${Name}_ada.txt 2> out\${Name}_ada.err"
    $code = $LASTEXITCODE
    $single.WaitForExit()
    $evalOnly.WaitForExit()
    if ($code) { Get-Content out\${Name}_ada.err | ForEach-Object { Write-Host "  $_" }; return $none }
    if ($single.ExitCode) { Get-Content out\${Name}_ada1.err | ForEach-Object { Write-Host "  $_" }; return $none }
    # The one-task run's save, after iteration 0, compared now, before the
    # resumed run puts its own in its place: model.bin, the checkpoint with
    # that iteration's weights; ckpt.bin, the count, those, and the
    # moments; and run.c reads that model.bin, printing what llamada prints
    # from it. What differs is noted below.
    $saveWhy = @()
    $model = Get-SavedModel $Checkpoint (Join-Path $dir1 'iter0.p.bin')
    if ((Get-FileHash -Algorithm SHA256 (Join-Path $save 'model.bin')).Hash -ne (Get-BytesHash @(, $model))) {
        $saveWhy += "model.bin: not the checkpoint's header and RoPE tables with iteration 0's weights (iter0.p.bin)"
    }
    $m = [IO.File]::ReadAllBytes((Join-Path $dir1 'iter0.m.bin'))
    $v = [IO.File]::ReadAllBytes((Join-Path $dir1 'iter0.v.bin'))
    if ((Get-FileHash -Algorithm SHA256 (Join-Path $save 'ckpt.bin')).Hash -ne (Get-BytesHash @((Get-SavedPrefix 1), $model, $m, $v))) {
        $saveWhy += "ckpt.bin: not the count 1, iteration 0's weights in model.bin's form, and its moments (iter0.m.bin, iter0.v.bin)"
    }
    $model = $null; $m = $null; $v = $null
    cmd /c "bin\run_c.exe ""$save\model.bin"" -z $Tokenizer -t 0 -n 32 > ""$scratchDir\${Name}_run_c.txt"" 2> nul"
    $cCode = $LASTEXITCODE
    cmd /c "$Llamada ""$save\model.bin"" -z $Tokenizer -t 0 -n 32 > ""$scratchDir\${Name}_llamada.txt"" 2> nul"
    $aCode = $LASTEXITCODE
    $cText = [IO.File]::ReadAllBytes((Join-Path $scratchDir "${Name}_run_c.txt"))
    $aText = [IO.File]::ReadAllBytes((Join-Path $scratchDir "${Name}_llamada.txt"))
    if ($cCode -or $aCode -or $cText.Length -eq 0 -or [Convert]::ToBase64String($cText) -cne [Convert]::ToBase64String($aText)) {
        $saveWhy += "the saved model.bin: run.c (status $cCode) and llamada (status $aCode) printed other text"
    }
    # The run of two's evaluations, as it printed them (val losses as
    # floats, for best_val_loss in ckpt.bin), and its save at iteration
    # 1's: the count 1, that val loss, iteration 0's weights and moments.
    $twoLines = @(Get-Content out\${Name}_ada.txt)
    $valLoss = @{}
    foreach ($l in $twoLines) {
        if ($l -match '^iter (\d+) eval train [0-9A-F]{16} val ([0-9A-F]{16})$') {
            $valLoss[[int]$Matches[1]] = [single][BitConverter]::Int64BitsToDouble([Convert]::ToInt64($Matches[2], 16))
        }
    }
    if ($valLoss.Count -ne 2) {
        $saveWhy += "the run of two printed $($valLoss.Count) evaluations' exact losses, not 2"
    } else {
        $model = Get-SavedModel $Checkpoint (Join-Path $dir 'iter0.p.bin')
        if (-not (Test-Path (Join-Path $saveB 'model.bin')) -or
            (Get-FileHash -Algorithm SHA256 (Join-Path $saveB 'model.bin')).Hash -ne (Get-BytesHash @(, $model))) {
            $saveWhy += "the run of two's save at iteration 1's evaluation: model.bin not the checkpoint with iteration 0's weights"
        }
        $m = [IO.File]::ReadAllBytes((Join-Path $dir 'iter0.m.bin'))
        $v = [IO.File]::ReadAllBytes((Join-Path $dir 'iter0.v.bin'))
        if (-not (Test-Path (Join-Path $saveB 'ckpt.bin')) -or
            (Get-FileHash -Algorithm SHA256 (Join-Path $saveB 'ckpt.bin')).Hash -ne (Get-BytesHash @((Get-SavedPrefix 1 $valLoss[1]), $model, $m, $v))) {
            $saveWhy += "the run of two's save at iteration 1's evaluation: ckpt.bin not the count 1, iteration 1's val loss, iteration 0's weights and moments"
        }
        $model = $null; $m = $null; $v = $null
    }
    # The eval_only run: iteration 0's evaluation, one task's, and nothing
    # more; the checkpoint saved untouched, with that val loss.
    if ($evalOnly.ExitCode) {
        Get-Content out\${Name}_adaE.err | ForEach-Object { Write-Host "  $_" }
        $saveWhy += 'the eval_only run failed'
    } else {
        $first = @($twoLines | Where-Object { $_ -match '^(step 0:|iter 0 eval )' })
        $only = @(Get-Content out\${Name}_adaE.txt)
        if (($first -join "`n") -cne ($only -join "`n") -or $first.Count -ne 2) {
            $saveWhy += "eval_only: printed other lines than the run of two's evaluation at iteration 0: $($only -join ' / ')"
        }
        $ck = [IO.File]::ReadAllBytes((Resolve-Path $Checkpoint))
        $heads = [BitConverter]::ToInt32($ck, 12); $seq = [BitConverter]::ToInt32($ck, 24)
        $rope = [long]$seq * ([BitConverter]::ToInt32($ck, 0) / $heads) * 4
        if (-not (Test-Path (Join-Path $saveE 'model.bin')) -or
            (Get-FileHash -Algorithm SHA256 (Join-Path $saveE 'model.bin')).Hash -ne (Get-BytesHash @(, $ck))) {
            $saveWhy += 'eval_only -save: model.bin not the checkpoint'
        }
        if ($valLoss.Count -ne 2 -or -not (Test-Path (Join-Path $saveE 'ckpt.bin')) -or
            (Get-FileHash -Algorithm SHA256 (Join-Path $saveE 'ckpt.bin')).Hash -ne
            (Get-BytesHash @((Get-SavedPrefix 0 $valLoss[0]), $ck) (2 * ($ck.Length - 28 - $rope)))) {
            $saveWhy += "eval_only -save: ckpt.bin not the count 0, iteration 0's val loss, the checkpoint and zero moments"
        }
        $ck = $null
    }
    # The three runs resumed for iteration 1, while torch runs: from the
    # one-task run's save, saving into the same out_dir, over the files it
    # resumed from; from the run of two's, without always_save_checkpoint;
    # and from it with eval_interval 2 and eval_only. The last two read
    # windows 3 and 4 (gradient_accumulation_steps 1), and write nothing.
    $resume = "train ""$shards"" ""$windows"" $val $trainSettings $Extra --init_from=resume"
    $resumed = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "$resume $evalSettings --out_dir=""$save"" -iters 1 -save -dump ""$dir2"" -j 4" `
        -RedirectStandardOutput out\${Name}_ada2.txt -RedirectStandardError out\${Name}_ada2.err
    $null = $resumed.Handle
    $equal = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "$resume $evalSettings --gradient_accumulation_steps=1 --out_dir=""$saveB"" -iters 1 -j 2" `
        -RedirectStandardOutput out\${Name}_adaD.txt -RedirectStandardError out\${Name}_adaD.err
    $null = $equal.Handle
    $skip = Start-Process -PassThru -NoNewWindow -FilePath bin\llamada_train.exe `
        -ArgumentList "$resume --eval_interval=2 --eval_iters=2 --eval_only=True --gradient_accumulation_steps=1 --out_dir=""$saveB"" -iters 1 -j 2" `
        -RedirectStandardOutput out\${Name}_adaF.txt -RedirectStandardError out\${Name}_adaF.err
    $null = $skip.Handle
    cmd /c "bin\ref_dump.exe rope_coefficients $Checkpoint > ""$scratchDir\rope_coefficients.txt"" 2> ""$scratchDir\rope_coefficients.err"""
    if ($LASTEXITCODE) { $resumed.WaitForExit(); $equal.WaitForExit(); $skip.WaitForExit(); Get-Content (Join-Path $scratchDir 'rope_coefficients.err') | ForEach-Object { Write-Host "  $_" }; return $none }
    cmd /c "python tools\torch_ref.py training $Checkpoint ""$scratchDir\rope_coefficients.txt"" ""$shard"" ""$windows"" $val out\${Name}_ada.txt ""$dir"" $trainSettings $evalSettings --always_save_checkpoint=True > out\${Name}_py.txt 2> out\${Name}_py.err"
    if ($LASTEXITCODE) { $resumed.WaitForExit(); $equal.WaitForExit(); $skip.WaitForExit(); Get-Content out\${Name}_py.err | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; return $none }

    $inv = [Globalization.CultureInfo]::InvariantCulture
    $bad = 0; $n = 0; $worst = 0.0; $moved = [double]::PositiveInfinity
    $coeff = @{}; $flag = @{}; $evaluated = @{}; $better = @{}
    $script:shown = 0
    function Note([string]$why) {
        if ($script:shown -lt $Show) { Write-Host "  $why" }
        $script:shown++
    }
    function Num([string]$s) { return [double]::Parse($s, $inv) }
    function Score([double]$r, [string]$why) {
        $script:worstRatio = [Math]::Max($script:worstRatio, $r)
        if (-not ($r -le 1)) { Note $why; $script:badCount++ }
    }
    $script:worstRatio = 0.0; $script:badCount = 0
    foreach ($line in Get-Content out\${Name}_py.txt) {
        $w = @($line -split ' ')
        switch ($w[0]) {
            'start' {
                $n++
                if ($w[4] -ne $w[6]) { Note "iteration $($w[1]), window $($w[2]): read at $($w[4]), train.py's at $($w[6])"; $script:badCount++ }
            }
            'loss' {
                $n++; Score ([Math]::Abs((Num $w[4]) - (Num $w[6])) / $trainTol.Loss) "window loss: $line"
            }
            'grad' {
                $n++; Score ([Math]::Max((Num $w[4]) / $trainTol.L2, (Num $w[6]) / $trainTol.Max)) "gradient: $line"
            }
            'norm' {
                $n++; Score ([Math]::Abs((Num $w[3]) - (Num $w[5])) / (Num $w[5]) / $trainTol.Norm) "norm: $line"
            }
            'moved' {
                $moved = [Math]::Min($moved, (Num $w[2]))
                if (-not ((Num $w[2]) -ge $trainTol.Moved)) { Note "the step hardly moved the gradient: $line"; $script:badCount++ }
            }
            'clip' {
                $n++
                if ([Math]::Abs((Num $w[3]) - (Num $w[5])) -gt 1e-12 * (Num $w[5])) { Note "clipping norm: $line"; $script:badCount++ }
                $coeff[$w[1]] = Num $w[7]; $flag[$w[1]] = $w[9]
            }
            'lr' {
                $n++
                $ours = Num $w[3]; $theirs = Num $w[5]
                if ([Math]::Abs($ours - $theirs) -gt 4 * [Math]::Pow(2, -52) * [Math]::Abs($theirs)) { Note "learning rate: $line"; $script:badCount++ }
            }
            { $_ -in 'adamw', 'bound' } {
                $n++; Score (Num $w[-3]) $line
            }
            'evaluated' {
                $n++
                if ($w[3] -ne $w[5]) { Note "evaluation at iteration $($w[1]): llamada's $($w[3]), train.py's $($w[5])"; $script:badCount++ }
                $evaluated[$w[1]] = $w[3]
            }
            'eval' {
                $n++; Score ([Math]::Abs((Num $w[4]) - (Num $w[6])) / $trainTol.Loss) "evaluation: $line"
            }
            'format' {
                # train.py's line as Python formats llamada's losses
                $n++
                $mine = @($twoLines | Where-Object { $_.StartsWith("step $($w[1]):") })
                $theirs = ($line -split ' ', 3)[2]
                if ($mine.Count -ne 1 -or $mine[0] -cne $theirs) { Note "step line: llamada's '$($mine -join ' / ')', Python's '$theirs'"; $script:badCount++ }
            }
            'saved' {
                $n++
                if ($w[3] -ne $w[5]) { Note "save at iteration $($w[1])'s evaluation: llamada's $($w[3]), train.py's $($w[5])"; $script:badCount++ }
                if (-not ((Num $w[9]) -gt 2 * $trainTol.Loss)) { Note "val loss within twice the bound of best_val_loss: $line"; $script:badCount++ }
                $better[$w[1]] = $w[7]
            }
        }
    }
    # evaluated at both iterations, the val loss risen at the second
    if (-not ($evaluated['0'] -eq '1' -and $evaluated['1'] -eq '1' -and $better['1'] -eq '0')) {
        Note (("evaluations: at iteration 0 {0}, at 1 {1}, the val loss better at 1 {2}; expected both, and" +
               " not better (the save at 1 always_save_checkpoint's)") -f $evaluated['0'], $evaluated['1'], $better['1'])
        $script:badCount++
    }
    # one iteration clipped, the other not, by llamada's account and torch's
    if (-not ($coeff['0'] -eq 1.0 -and $flag['0'] -eq '0' -and $coeff['1'] -lt 1.0 -and $flag['1'] -eq '1')) {
        Note ("clipping: iteration 0 coefficient {0} (llamada: {1}), iteration 1 {2} (llamada: {3}); expected 0 unclipped, 1 clipped" -f
              $coeff['0'], $flag['0'], $coeff['1'], $flag['1'])
        $script:badCount++
    }
    if ([double]::IsPositiveInfinity($moved)) { Note 'no second iteration to see the step'; $script:badCount++ }
    # one task gives the same bits as three, for iteration 0
    foreach ($f in 'g_raw', 'g', 'p', 'm', 'v') {
        $a = (Get-FileHash -Algorithm SHA256 (Join-Path $dir "iter0.$f.bin")).Hash
        $b = (Get-FileHash -Algorithm SHA256 (Join-Path $dir1 "iter0.$f.bin")).Hash
        if ($a -ne $b) { Note "iter0.$f.bin: one task's differs from three tasks'"; $script:badCount++ }
    }
    $three = @(Get-Content out\${Name}_ada.txt | Where-Object { $_ -match '^(iter 0 (?!eval)|0 \|)' })
    $one = @(Get-Content out\${Name}_ada1.txt | Where-Object { $_ -match '^(iter 0 (?!eval)|0 \|)' })
    if (($three -join "`n") -cne ($one -join "`n") -or $three.Count -eq 0) {
        Note 'iteration 0: one task printed other lines than three tasks'; $script:badCount++
    }

    # The one-task run's save, the run of two's and the eval_only run's,
    # as compared above.
    $before = $script:badCount
    $n += 8
    foreach ($why in $saveWhy) { Note $why; $script:badCount++ }
    if ($Name -eq 'training') { $n += Test-SavedForms $shards $windows $shard $valWindows }

    # Resumed: iteration 1's files and lines, as the run of two wrote them.
    $resumed.WaitForExit()
    if ($resumed.ExitCode) {
        Get-Content out\${Name}_ada2.err | ForEach-Object { Write-Host "  $_" }
        Note '--init_from=resume failed'; $script:badCount++
    } else {
        if (Test-Path (Join-Path $dir2 'iter0.*')) { Note 'the resumed run ran iteration 0'; $script:badCount++ }
        foreach ($f in 'g_raw', 'g', 'p', 'm', 'v') {
            $n++
            $a = Join-Path $dir "iter1.$f.bin"; $b = Join-Path $dir2 "iter1.$f.bin"
            if (-not (Test-Path $b) -or (Get-FileHash -Algorithm SHA256 $a).Hash -ne (Get-FileHash -Algorithm SHA256 $b).Hash) {
                Note "iter1.$f.bin: the resumed run's differs from the run of two"; $script:badCount++
            }
        }
        # its lines, the run of two's from its evaluation at iteration 1
        # on (each saving, into its own out_dir)
        $n++
        $at = [Array]::FindIndex([string[]]$twoLines, [Predicate[string]] { param($l) $l.StartsWith('step 1:') })
        $two = @(if ($at -ge 0) { $twoLines[$at..($twoLines.Count - 1)] }) -replace '^saving checkpoint to .*', 'saving checkpoint to'
        $again = @(Get-Content out\${Name}_ada2.txt) -replace '^saving checkpoint to .*', 'saving checkpoint to'
        if (($two -join "`n") -cne ($again -join "`n") -or $two.Count -eq 0) {
            Note 'iteration 1: the resumed run printed other lines than the run of two'; $script:badCount++
        }
        # Its save, in place of the one it resumed from: model.bin with the
        # RoPE tables carried through ckpt.bin, ckpt.bin the count 2 and
        # iteration 1's weights and moments, as the run of two has them;
        # no .tmp file left.
        $model = Get-SavedModel $Checkpoint (Join-Path $dir 'iter1.p.bin')
        $n++
        if ((Get-FileHash -Algorithm SHA256 (Join-Path $save 'model.bin')).Hash -ne (Get-BytesHash @(, $model))) {
            Note "the resumed run's model.bin: not the checkpoint's header and RoPE tables with iteration 1's weights"; $script:badCount++
        }
        $m = [IO.File]::ReadAllBytes((Join-Path $dir 'iter1.m.bin'))
        $v = [IO.File]::ReadAllBytes((Join-Path $dir 'iter1.v.bin'))
        $n++
        if ((Get-FileHash -Algorithm SHA256 (Join-Path $save 'ckpt.bin')).Hash -ne (Get-BytesHash @((Get-SavedPrefix 2 $valLoss[1]), $model, $m, $v))) {
            Note "the resumed run's ckpt.bin: not the count 2, iteration 1's val loss, and iteration 1's weights and moments"; $script:badCount++
        }
        $model = $null; $m = $null; $v = $null
        $n++
        if (Test-Path (Join-Path $save '*.tmp')) { Note "a .tmp file left in out_dir: $(Get-ChildItem $save -Filter *.tmp)"; $script:badCount++ }
    }
    # Resumed from the run of two's save at iteration 1's evaluation: the
    # same evaluation, no save; with eval_interval 2, no evaluation.
    $equal.WaitForExit()
    $n++
    $step1 = @($twoLines | Where-Object { $_.StartsWith('step 1:') })
    $lines = @(Get-Content out\${Name}_adaD.txt)
    if ($equal.ExitCode -or $step1.Count -ne 1 -or $lines.Count -lt 1 -or $lines[0] -cne $step1[0] -or
        @($lines | Where-Object { $_.StartsWith('saving') }).Count) {
        Get-Content out\${Name}_adaD.err | ForEach-Object { Write-Host "  $_" }
        Note "resumed from the save at iteration 1's evaluation without always_save_checkpoint: not the same evaluation without a save: $($lines -join ' / ')"
        $script:badCount++
    }
    $skip.WaitForExit()
    $n++
    $lines = @(Get-Content out\${Name}_adaF.txt)
    if ($skip.ExitCode -or @($lines | Where-Object { $_ -match '^(step |saving)' }).Count -or
        @($lines | Where-Object { $_.StartsWith('1 | loss ') }).Count -ne 1) {
        Get-Content out\${Name}_adaF.err | ForEach-Object { Write-Host "  $_" }
        Note "resumed at iteration 1 with eval_interval 2 and eval_only: it evaluated, didn't train, or failed: $($lines -join ' / ')"
        $script:badCount++
    }
    # Kept only when something differs (C: is short of room).
    if ($script:badCount -eq $before) {
        Remove-Item -Recurse -Force $save, $saveB, $saveE -ErrorAction SilentlyContinue
        Remove-Item (Join-Path $dir2 '*.bin') -ErrorAction SilentlyContinue
    }
    if ($n -eq 0) { Note 'nothing compared'; $script:badCount++ }
    return @($script:badCount, $n, $script:worstRatio, $moved)
}

# The model.bin a save after an iteration must hold: the checkpoint From's
# header and RoPE tables (which run.c skips), with the weights after the
# step (iter<k>.p.bin, in the checkpoint's order without the tables)
# where the checkpoint has its own, the classifier, when not shared, after
# the tables.
function Get-SavedModel([string]$From, [string]$Weights) {
    $ck = [IO.File]::ReadAllBytes((Resolve-Path $From))
    $p = [IO.File]::ReadAllBytes($Weights)
    $dim = [BitConverter]::ToInt32($ck, 0); $vocab = [BitConverter]::ToInt32($ck, 20)
    $cls = if ($vocab -lt 0) { [long](-$vocab) * $dim * 4 } else { 0 }
    $rope = $ck.Length - 28 - $p.Length
    $body = $p.Length - $cls
    $out = [byte[]]::new($ck.Length)
    [Array]::Copy($ck, 0, $out, 0, 28)
    [Array]::Copy($p, 0, $out, 28, $body)
    [Array]::Copy($ck, 28 + $body, $out, 28 + $body, $rope)
    [Array]::Copy($p, $body, $out, 28 + $body + $rope, $cls)
    return , $out
}

# ckpt.bin's first 24 bytes: "llamada-ckpt", version 2, the count,
# best_val_loss (train.py's 1e9 before an evaluation).
function Get-SavedPrefix([int]$Iterations, [single]$Best = 1e9) {
    $b = [byte[]]::new(24)
    [Array]::Copy([Text.Encoding]::ASCII.GetBytes('llamada-ckpt'), 0, $b, 0, 12)
    [Array]::Copy([BitConverter]::GetBytes([int]2), 0, $b, 12, 4)
    [Array]::Copy([BitConverter]::GetBytes($Iterations), 0, $b, 16, 4)
    [Array]::Copy([BitConverter]::GetBytes($Best), 0, $b, 20, 4)
    return , $b
}

# SHA-256 of the byte arrays one after another (Get-FileHash's form), and
# then of Zeros zero bytes.
function Get-BytesHash($Parts, [long]$Zeros = 0) {
    $h = [Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
    foreach ($b in $Parts) { $h.AppendData([byte[]]$b) }
    $z = [byte[]]::new(1MB)
    for ($left = $Zeros; $left -gt 0; $left -= $z.Length) {
        $h.AppendData($z, 0, [int][Math]::Min($left, $z.Length))
    }
    return [BitConverter]::ToString($h.GetHashAndReset()).Replace('-', '')
}

# "training"'s own cases of -save and --init_from=resume (Test-Training):
# a model saved untouched, tied and untied, then by default and with
# --device=cuda (train's device), and twelve resumes or starts that must
# be refused. Returns how many it compared.
function Test-SavedForms([string]$Shard, [string]$Windows, [string]$ValShard, [string]$ValWindows) {
    $count = 0
    $models = @($Checkpoint)
    $untied = Join-Path $scratchDir 'training_untied.bin'
    if (New-UntiedCopy $Checkpoint $untied) { $models += $untied }
    $k = 0
    foreach ($mdl in $models) {
        $k++
        $rt = Join-Path $scratchDir "training_round$k"
        Remove-Item -Recurse -Force $rt -ErrorAction SilentlyContinue
        $count++
        cmd /c "bin\llamada_train.exe train ""$mdl"" ""$Shard"" ""$Windows"" --device=cpu -iters 0 -save --out_dir=""$rt"" > nul 2> out\training_round.err"
        if ($LASTEXITCODE) {
            Get-Content out\training_round.err | ForEach-Object { Write-Host "  $_" }
            Note "-iters 0 -save failed on $(Split-Path -Leaf $mdl)"; $script:badCount++
            continue
        }
        if (Select-String -Path out\training_round.err -Pattern $gpuLine -Quiet) {
            Note "--device=cpu -iters 0 -save on $(Split-Path -Leaf $mdl): said it ran on the GPU"; $script:badCount++
        }
        $ck = [IO.File]::ReadAllBytes((Resolve-Path $mdl))
        $heads = [BitConverter]::ToInt32($ck, 12); $seq = [BitConverter]::ToInt32($ck, 24)
        $rope = [long]$seq * ([BitConverter]::ToInt32($ck, 0) / $heads) * 4
        if ((Get-FileHash -Algorithm SHA256 (Join-Path $rt 'model.bin')).Hash -ne (Get-FileHash -Algorithm SHA256 $mdl).Hash) {
            Note "saved untouched, $(Split-Path -Leaf $mdl) is not its model.bin, byte for byte"; $script:badCount++
        }
        if ((Get-FileHash -Algorithm SHA256 (Join-Path $rt 'ckpt.bin')).Hash -ne
            (Get-BytesHash @((Get-SavedPrefix 0), $ck) (2 * ($ck.Length - 28 - $rope)))) {
            Note "saved untouched, $(Split-Path -Leaf $mdl)'s ckpt.bin is not the count 0, the model and zero moments"; $script:badCount++
        }
        $ck = $null
        if ($k -gt 1) { Remove-Item -Recurse -Force $rt -ErrorAction SilentlyContinue }
    }
    Remove-Item -Force $untied -ErrorAction SilentlyContinue
    # Where train runs, from its own call to Open_GPU, as "validation"
    # checks eval's: the checkpoint saved untouched with --device=cuda,
    # which tells whether there is a GPU (without one it must be refused,
    # saying so), and with no --device, which must say "llamada_train: on
    # the GPU (...)" on stderr where there is one and nothing where there
    # isn't. (The --device=cpu round trips above must not say it.)
    $gpu = $false
    $rt = Join-Path $scratchDir 'training_device'
    foreach ($dev in ' --device=cuda', '') {
        Remove-Item -Recurse -Force $rt -ErrorAction SilentlyContinue
        $what = "-iters 0 -save$(if ($dev) { $dev } else { ', no --device' })"
        $count++
        cmd /c "bin\llamada_train.exe train $Checkpoint ""$Shard"" ""$Windows""$dev -iters 0 -save --out_dir=""$rt"" > nul 2> out\training_device.err"
        $code = $LASTEXITCODE
        $err = @(Get-Content out\training_device.err)
        if ($dev -and $code) {
            if ($code -ne 1 -or -not ($err -match '^llamada_train: no GPU: ')) {
                Note "${what}: status $code, $($err -join ' / ')"; $script:badCount++
            }
            continue
        }
        if ($dev) { $gpu = $true }
        if ($code) { Note "${what}: status $code, $($err -join ' / ')"; $script:badCount++; continue }
        $said = [bool]($err -match $gpuLine)
        if (-not $dev -and $said -ne $gpu) {
            Note "${what}: $(if ($said) { 'said it ran on the GPU, with none' } else { "no 'llamada_train: on the GPU (...)' line on stderr, with a GPU" })"
            $script:badCount++
        }
        if ((Get-FileHash -Algorithm SHA256 (Join-Path $rt 'model.bin')).Hash -ne (Get-FileHash -Algorithm SHA256 $Checkpoint).Hash) {
            Note "${what}: model.bin is not the checkpoint, byte for byte"; $script:badCount++
        }
    }
    Remove-Item -Recurse -Force $rt -ErrorAction SilentlyContinue
    # Refused, each with its own one line of llamada_train's (the run's
    # settings valid, so that nothing else refuses it): no ckpt.bin; a
    # truncated one; run.c's checkpoint as one; one of version 1 (no
    # best_val_loss); one whose best_val_loss is a NaN, one whose is
    # infinite (either would raise in a development build); one with a
    # second moment below 0 (AdamW takes their square roots);
    # init_from=scratch; a checkpoint given with init_from=resume; an
    # evaluation setting without validation data; training windows fewer
    # than an evaluation reads (eval_iters 5: 10 of 8), and validation
    # windows (eval_iters 3: 6 of 5).
    $cut = Join-Path $scratchDir 'training_cut'; $foreign = Join-Path $scratchDir 'training_foreign'
    $negative = Join-Path $scratchDir 'training_negative'; $old = Join-Path $scratchDir 'training_old'
    $nan = Join-Path $scratchDir 'training_nan'; $inf = Join-Path $scratchDir 'training_inf'
    Remove-Item -Recurse -Force (Join-Path $scratchDir 'training_none') -ErrorAction SilentlyContinue
    foreach ($d in $cut, $foreign, $negative, $old, $nan, $inf) { New-Item -ItemType Directory -Force $d | Out-Null }
    $round = Join-Path $scratchDir 'training_round1\ckpt.bin'
    if (Test-Path $round) {
        Copy-Item $round (Join-Path $cut 'ckpt.bin')
        $f = [IO.File]::Open((Join-Path $cut 'ckpt.bin'), 'Open'); $f.SetLength($f.Length - 4); $f.Close()
        Copy-Item $round (Join-Path $negative 'ckpt.bin')
        # its last float, the last second moment, -1
        $f = [IO.File]::Open((Join-Path $negative 'ckpt.bin'), 'Open'); $f.Seek(-4, 'End') | Out-Null
        $f.Write([BitConverter]::GetBytes([single]-1.0), 0, 4); $f.Close()
        # the version, at byte 12, 1
        Copy-Item $round (Join-Path $old 'ckpt.bin')
        $f = [IO.File]::Open((Join-Path $old 'ckpt.bin'), 'Open'); $f.Seek(12, 'Begin') | Out-Null
        $f.Write([BitConverter]::GetBytes([int]1), 0, 4); $f.Close()
        # best_val_loss, at byte 20, a NaN, and +infinity
        foreach ($pair in @(@($nan, 0x7FC00000), @($inf, 0x7F800000))) {
            Copy-Item $round (Join-Path $pair[0] 'ckpt.bin')
            $f = [IO.File]::Open((Join-Path $pair[0] 'ckpt.bin'), 'Open'); $f.Seek(20, 'Begin') | Out-Null
            $f.Write([BitConverter]::GetBytes([int]$pair[1]), 0, 4); $f.Close()
        }
        Remove-Item -Recurse -Force (Split-Path $round) -ErrorAction SilentlyContinue
    }
    Copy-Item $Checkpoint (Join-Path $foreign 'ckpt.bin')
    $resume = "$trainSettings --init_from=resume -iters 1"
    $cases = @(
        @('no ckpt.bin', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$scratchDir\training_none""",
          'training_none\ckpt.bin: '),
        @('a truncated ckpt.bin', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$cut""",
          'its header implies'),
        @("run.c's checkpoint as ckpt.bin", "train ""$Shard"" ""$Windows"" $resume --out_dir=""$foreign""",
          'not a checkpoint llamada_train saved (no'),
        @('a ckpt.bin of version 1', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$old""",
          'a saved checkpoint of version 1, not 2'),
        @('a best_val_loss that is a NaN', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$nan""",
          'a best_val_loss below 0, or not a finite number'),
        @('an infinite best_val_loss', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$inf""",
          'a best_val_loss below 0, or not a finite number'),
        @('a second moment below 0', "train ""$Shard"" ""$Windows"" $resume --out_dir=""$negative""",
          'a second moment below 0'),
        @('init_from=scratch', "train $Checkpoint ""$Shard"" ""$Windows"" $trainSettings --init_from=scratch -iters 1",
          'init_from is resume'),
        @('a checkpoint with init_from=resume', "train $Checkpoint ""$Shard"" ""$Windows"" $resume --out_dir=""$foreign""",
          'give no checkpoint'),
        @('an evaluation setting without validation data', "train $Checkpoint ""$Shard"" ""$Windows"" $trainSettings --eval_interval=1 -iters 1",
          '--eval_interval=1: evaluating needs the validation shard'),
        @('training windows fewer than an evaluation reads',
          "train $Checkpoint ""$Shard"" ""$Windows"" ""$ValShard"" ""$ValWindows"" $trainSettings --eval_iters=5 -iters 1",
          "$(Split-Path -Leaf $Windows): 8 windows, but an evaluation reads the first 10"),
        @('validation windows fewer than an evaluation reads',
          "train $Checkpoint ""$Shard"" ""$Windows"" ""$ValShard"" ""$ValWindows"" $trainSettings --eval_iters=3 -iters 1",
          "$(Split-Path -Leaf $ValWindows): 5 windows, but an evaluation reads the first 6"))
    foreach ($c in $cases) {
        $why, $line, $words = $c
        $count++
        cmd /c "bin\llamada_train.exe $line --device=cpu > out\training_refused.txt 2> out\training_refused.err"
        $code = $LASTEXITCODE
        $err = @(Get-Content out\training_refused.err)
        if ($code -ne 1 -or (Get-Item out\training_refused.txt).Length -ne 0 -or $err.Count -lt 1 -or
            -not $err[-1].StartsWith('llamada_train: ') -or -not $err[-1].Contains($words) -or
            ($err.Count -gt 1 -and -not ($err.Count -eq 2 -and $err[0].StartsWith('resuming from ')))) {
            Note "$why`: not refused with its line (status $code): $($err -join ' / ')"; $script:badCount++
        }
    }
    foreach ($d in $cut, $foreign, $negative, $old, $nan, $inf, $untied, (Join-Path $scratchDir 'training_round1'), (Join-Path $scratchDir 'training_round2')) {
        Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue
    }
    return $count
}

# The backward pass's matmuls on the GPU ("gpu" piece): they keep the
# CPU's order and roundings (Llamada.GPU), so the gradients dump and two
# training iterations must be the CPU's, byte for byte: every gradient file
# of the three sequences (each added to the last), and every gradient,
# parameter and moment file and printed line of "training"'s two
# iterations and their evaluations, with one task and three. On stories15M and on an untied copy
# (its classifier a copy of the embedding, a tensor of its own: on the
# device apart, added and copied back apart), which this makes. With
# -Reversed, the classifier is the embedding's rows in reverse order, values
# of its own, so that a forward pass reading the embedding in its place
# shows (training's copies part as soon as a step updates them).
function New-UntiedCopy([string]$From, [string]$To, [switch]$Reversed) {
    $b = [IO.File]::ReadAllBytes((Resolve-Path $From))
    $dim = [BitConverter]::ToInt32($b, 0)
    $vocab = [BitConverter]::ToInt32($b, 20)
    if ($vocab -le 0) { return $false }   # untied already
    [Array]::Copy([BitConverter]::GetBytes([int](-$vocab)), 0, $b, 20, 4)
    $f = [IO.File]::Create($To)
    try {
        $f.Write($b, 0, $b.Length)
        if ($Reversed) {
            $row = $dim * 4
            for ($r = $vocab - 1; $r -ge 0; $r--) { $f.Write($b, 28 + $r * $row, $row) }
        } else {
            $f.Write($b, 28, $vocab * $dim * 4)   # the embedding, after the rest
        }
    } finally { $f.Close() }
    return $true
}

# The CPU's side of those comparisons, both models' gradients and two
# training iterations, started at once in the background when the piece
# starts: in a development build they take most of its time, and nothing
# else in it waits for them. The training runs take 4 tasks, one round of
# an iteration's 4 windows (their bytes don't depend on -j, which
# "training" shows). Their own shard: "eval" rewrites gpu.bin meanwhile.
function Start-GPUBackward {
    $stories = Get-CheckStories
    if (-not $stories) { return $null }
    $models = @($Checkpoint)
    $untied = Join-Path $scratchDir 'untied.bin'
    if (New-UntiedCopy $Checkpoint $untied) { $models += $untied }
    $shard = Join-Path $scratchDir 'gpu_train.bin'
    $windows = Join-Path $scratchDir 'gpu_train_windows.txt'
    cmd /c "bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$shard"" -j 8 > nul 2> out\gpu_train.err"
    $valWindows = Join-Path $scratchDir 'gpu_train_val_windows.txt'
    if (-not $LASTEXITCODE) { cmd /c "python -I tools\tinystories_ref.py train-windows ""$shard"" 8 ""$windows"" > nul 2>> out\gpu_train.err" }
    if (-not $LASTEXITCODE) { cmd /c "python -I tools\tinystories_ref.py windows ""$shard"" 2 ""$valWindows"" > nul 2>> out\gpu_train.err" }
    if ($LASTEXITCODE) { Get-Content out\gpu_train.err | ForEach-Object { Write-Host "  $_" }; return $null }
    # with the validation windows, and an evaluation at each iteration,
    # the second after the weights on the device are refreshed
    $data = """$shard"" ""$windows"" ""$shard"" ""$valWindows"" $trainSettings --eval_interval=1 --eval_iters=1"
    $state = @{ Models = $models; Data = $data; Cpu = @() }
    $m = 0
    foreach ($model in $models) {
        $m++
        foreach ($r in @(@("bin\llamada_dump.exe gradients $model $Sequences ""{0}\g""", 'grad'),
                         @("bin\llamada_train.exe train $model $data --device=cpu -iters 2 -dump ""{0}"" -j 4", 'train'))) {
            $line, $name = $r
            $dir = Join-Path $scratchDir "gpu_m$m`_$name"
            New-Item -ItemType Directory -Force $dir | Out-Null
            Remove-Item (Join-Path $dir '*.bin') -ErrorAction SilentlyContinue
            $txt = "out\gpu_m$m`_$name.txt"; $err = "out\gpu_m$m`_$name.err"
            $proc = Start-Process -PassThru -NoNewWindow cmd -ArgumentList '/c', (($line -f $dir) + " > $txt 2> $err")
            $null = $proc.Handle   # so that ExitCode is kept
            $state.Cpu += @{ Proc = $proc; Model = $m; Name = $name; Dir = $dir; Txt = $txt; Err = $err }
        }
    }
    return $state
}

# The GPU's side, one run at a time, then each against the CPU's.
function Test-GPUBackward($State) {
    if (-not $State) { return @(1, 0, 0) }
    $bad = 0; $n = 0
    $data = $State.Data
    $outs = @{}
    $m = 0
    foreach ($model in $State.Models) {
        $m++
        $runs = @(
            @("bin\llamada_dump.exe gpu_gradients $model $Sequences ""{0}\g""", 'grad_gpu'),
            @("bin\llamada_train.exe train $model $data --device=cuda -matmul exact -iters 2 -dump ""{0}"" -j 3", 'train_gpu3'),
            @("bin\llamada_train.exe train $model $data --device=cuda -matmul exact -iters 2 -dump ""{0}"" -j 1", 'train_gpu1'))
        foreach ($r in $runs) {
            $line, $name = $r
            $dir = Join-Path $scratchDir "gpu_m$m`_$name"
            New-Item -ItemType Directory -Force $dir | Out-Null
            Remove-Item (Join-Path $dir '*.bin') -ErrorAction SilentlyContinue
            $txt = "out\gpu_m$m`_$name.txt"
            cmd /c (($line -f $dir) + " > $txt 2> out\gpu_train.err")
            if ($LASTEXITCODE) { Get-Content out\gpu_train.err | ForEach-Object { Write-Host "  $_" }; $bad++ }
            $outs["$m $name"] = $dir, $txt
        }
    }
    foreach ($c in $State.Cpu) {
        $c.Proc.WaitForExit()
        if ($c.Proc.ExitCode) { Get-Content $c.Err | ForEach-Object { Write-Host "  $_" }; $bad++ }
        $outs["$($c.Model) $($c.Name)"] = $c.Dir, $c.Txt
    }
    if ($bad) { return @($bad, 0, 0) }
    $m = 0
    foreach ($model in $State.Models) {
        $m++
        foreach ($pair in @(@('grad', 'grad_gpu'), @('train', 'train_gpu3'), @('train', 'train_gpu1'))) {
            $cpuDir, $cpuTxt = $outs["$m $($pair[0])"]
            $gpuDir, $gpuTxt = $outs["$m $($pair[1])"]
            $files = @(Get-ChildItem $cpuDir -Filter '*.bin' | Sort-Object Name)
            if ($files.Count -eq 0) { Write-Host "  $($pair[0]): no files written"; $bad++ }
            foreach ($f in $files) {
                $n++
                $other = Join-Path $gpuDir $f.Name
                if (-not (Test-Path $other) -or
                    (Get-FileHash -Algorithm SHA256 $f.FullName).Hash -ne (Get-FileHash -Algorithm SHA256 $other).Hash) {
                    if ($bad -lt $Show) { Write-Host "  $($pair[1]) $($f.Name) ($(Split-Path -Leaf $model)): not the CPU's bytes" }
                    $bad++
                }
            }
            $n++
            if ([IO.File]::ReadAllText((Join-Path $PWD $cpuTxt)) -cne [IO.File]::ReadAllText((Join-Path $PWD $gpuTxt))) {
                if ($bad -lt $Show) { Write-Host "  $($pair[1]) ($(Split-Path -Leaf $model)): printed other lines than the CPU" }
                $bad++
            }
        }
    }
    return @($bad, $n, $State.Models.Count)
}

$times = [ordered]@{}
$began = Get-Date
$prev = $null; $prevStart = $null
foreach ($p in $pieces) {
    if ($prev) { $times[$prev] = ((Get-Date) - $prevStart).TotalSeconds }
    $prev = $p; $prevStart = Get-Date
    if ($p -eq 'gpu') {
        New-Item -ItemType Directory -Force out | Out-Null
        cmd /c "bin\llamada_dump.exe gpu $Checkpoint > out\gpu_ada.txt 2> out\gpu_ada.err"
        $code = $LASTEXITCODE
        if ($code -eq 3) {
            # llamada_dump's status for "no GPU": its message says why
            Write-Host ("SKIP {0,-8} {1}" -f $p, ((Get-Content out\gpu_ada.err) -join ' '))
            continue
        }
        if ($code) {
            Get-Content out\gpu_ada.err | ForEach-Object { Write-Host "  $_" }
            Write-Host ("FAIL {0,-8} llamada_dump gpu failed" -f $p)
            $failed++
            continue
        }
        # The CPU's references for the backward pass's checks, at once, in
        # the background (Start-GPUBackward); compared at the end.
        $gpuState = Start-GPUBackward
        # The matmul cases, then the GPU's forward passes against run.c's:
        # Training's over whole sequences, and Device_Engine's a position at
        # a time, on the checkpoint and on an untied copy whose classifier
        # is not the embedding.
        $bad = 0; $n = 0
        $pairs = @(@('gpu', 'gpu', 'out\gpu_ada.txt', $Checkpoint),
                   @('gpu_sequence', 'sequence', 'out\gpu_sequence_ada.txt', $Checkpoint),
                   @('gpu_forward', 'forward', 'out\gpu_forward_ada.txt', $Checkpoint))
        $untiedForward = Join-Path $scratchDir 'gpu_forward_untied.bin'
        if (New-UntiedCopy $Checkpoint $untiedForward -Reversed) {
            $pairs += , @('gpu_forward', 'forward', 'out\gpu_forward_untied_ada.txt', $untiedForward)
        }
        foreach ($pair in $pairs) {
            $ours, $theirs, $file, $model = $pair
            if ($ours -ne 'gpu') {
                cmd /c "bin\llamada_dump.exe $ours ""$model"" > $file 2> out\gpu_ada.err"
                if ($LASTEXITCODE) { Get-Content out\gpu_ada.err | ForEach-Object { Write-Host "  $_" }; $bad++; continue }
            }
            $c = @(& bin/ref_dump.exe $theirs $model)
            if ($LASTEXITCODE) { throw "ref_dump $theirs failed" }
            $ada = @(Get-Content $file)
            $m = [Math]::Max($c.Count, $ada.Count)
            for ($i = 0; $i -lt $m; $i++) {
                if ($c[$i] -cne $ada[$i]) {
                    if ($bad -lt $Show) {
                        Write-Host "  $ours ($(Split-Path -Leaf $model)), line $($i + 1)"
                        Write-Host "    run.c   : $($c[$i])"
                        Write-Host "    llamada : $($ada[$i])"
                    }
                    $bad++
                }
            }
            $n += $m
        }
        Remove-Item -Force $untiedForward -ErrorAction SilentlyContinue
        # The GPU's other kernels, each on the GPU and then on the CPU in
        # the same run (its "cpu." lines), fed from the weights or built:
        # bit for bit. gpu_backward: the backward pass's matmuls; gpu_step:
        # the rest of the training step (norms, RoPE, attention, SwiGLU,
        # the loss, and their backward kernels).
        $kernBad = 0; $kernN = 0
        foreach ($dump in 'gpu_backward', 'gpu_step') {
            cmd /c "bin\llamada_dump.exe $dump $Checkpoint > out\$($dump)_ada.txt 2> out\gpu_ada.err"
            if ($LASTEXITCODE) { Get-Content out\gpu_ada.err | ForEach-Object { Write-Host "  $_" }; $kernBad++; continue }
            $lines = @(Get-Content "out\$($dump)_ada.txt")
            $onGpu = @($lines | Where-Object { -not $_.StartsWith('cpu.') })
            $onCpu = @($lines | Where-Object { $_.StartsWith('cpu.') } | ForEach-Object { $_.Substring(4) })
            if ($onGpu.Count -ne $onCpu.Count -or $onGpu.Count -eq 0) {
                Write-Host "  ${dump}: $($onGpu.Count) GPU lines, $($onCpu.Count) CPU lines"; $kernBad++
            }
            $m = [Math]::Max($onGpu.Count, $onCpu.Count)
            for ($i = 0; $i -lt $m; $i++) {
                if ($onGpu[$i] -cne $onCpu[$i]) {
                    if ($kernBad -lt $Show) {
                        Write-Host "  $dump, line $($i + 1)"
                        Write-Host "    CPU : $($onCpu[$i])"
                        Write-Host "    GPU : $($onGpu[$i])"
                    }
                    $kernBad++
                }
            }
            $kernN += $m
        }
        # The GPU's exp, which those kernels share, against this CPU's expf
        # (MinGW's, through the x87) on every float that is not a NaN; and
        # the x87 control word, which decides expf's precision, the same in
        # the main task, after GPU.Open and in every worker task.
        $expBad = 0; $expN = 0
        cmd /c "bin\llamada_dump.exe gpu_exp $Checkpoint > out\gpu_exp_ada.txt 2> out\gpu_ada.err"
        if ($LASTEXITCODE) { Get-Content out\gpu_ada.err | ForEach-Object { Write-Host "  $_" }; $expBad++ } else {
            $lines = @(Get-Content out\gpu_exp_ada.txt)
            $last = $lines[-1]
            if ($last -match '^exp (\d+) floats compared, (\d+) differ$') {
                $expN = [long]$Matches[1]; $expBad = [long]$Matches[2]
            } else { Write-Host "  gpu_exp: $last"; $expBad++ }
            if (-not ($lines -match ' the same in \d+ worker tasks$')) {
                Write-Host "  gpu_exp: $($lines | Where-Object { $_ -like 'x87*' })"; $expBad++
            }
            if ($expBad) { $lines | Select-Object -First $Show | ForEach-Object { Write-Host "  $_" } }
        }
        # eval with the forward passes on the GPU, one task and three: the
        # CPU's bytes, on 4 windows of the stories the "validation" piece reads.
        $evalBad = 0
        $stories = Get-CheckStories
        if (-not $stories) { $evalBad++ } else {
            $shard = Join-Path $scratchDir 'gpu.bin'
            $windows = Join-Path $scratchDir 'gpu_windows.txt'
            cmd /c "bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer ""$stories"" ""$shard"" -j 8 > nul 2> out\gpu_eval.err"
            if (-not $LASTEXITCODE) { cmd /c "python -I tools\tinystories_ref.py windows ""$shard"" 4 ""$windows"" > nul 2>> out\gpu_eval.err" }
            if ($LASTEXITCODE) { Get-Content out\gpu_eval.err | ForEach-Object { Write-Host "  $_" }; $evalBad++ } else {
                $runs = @(@('cpu', 4), @('cuda', 1), @('cuda', 3))
                $outs = @()
                foreach ($r in $runs) {
                    $f = "out\gpu_eval_$($r[0])_j$($r[1]).txt"
                    cmd /c "bin\llamada_train.exe eval $Checkpoint ""$shard"" ""$windows"" --device=$($r[0]) -matmul exact -j $($r[1]) > $f 2> out\gpu_eval.err"
                    if ($LASTEXITCODE) { Get-Content out\gpu_eval.err | ForEach-Object { Write-Host "  $_" }; $evalBad++; break }
                    $outs += , [IO.File]::ReadAllText((Join-Path $PWD $f))
                }
                if (-not $evalBad) {
                    for ($i = 1; $i -lt $outs.Count; $i++) {
                        if ($outs[$i] -cne $outs[0]) {
                            Write-Host "  eval --device=cuda -j $($runs[$i][1]) printed other bytes than on the CPU"
                            $evalBad++
                        }
                    }
                }
            }
        }
        $backBad, $backN, $backModels = Test-GPUBackward $gpuState
        if ($bad -or $kernBad -or $expBad -or -not $expN -or $evalBad -or $backBad -or -not $backN) {
            $message = "FAIL {0,-8} {1} of {2} lines differ from run.c's; {3} of {4} kernel lines from the CPU's; exp" +
                       " differs on {5} of {6} floats (or its control words); eval on the GPU {7}; {8} of {9} gradient" +
                       " and training outputs differ from the CPU's"
            Write-Host ($message -f $p, $bad, $n, $kernBad, $kernN, $expBad, $expN,
                        $(if ($evalBad) { 'differs or failed' } else { 'matches' }), $backBad, $backN)
            $failed++
        } else {
            $message = "OK   {0,-8} {1} lines match run.c bit for bit (matmuls; the training step's forward pass, all" +
                       " on the GPU; forward () a position at a time, tied and untied); {2} lines of the other" +
                       " kernels match the CPU's; exp matches expf on all {3}" +
                       " floats; eval on the GPU gives the CPU's bytes, with 1 and 3 tasks; with the whole step on the" +
                       " GPU, {4} gradient and training outputs are the CPU's bytes ({5} models; 1 and 3 tasks)"
            Write-Host ($message -f $p, $n, $kernN, $expN, $backN, $backModels)
        }
        continue
    }
    if ($p -eq 'tf32') {
        New-Item -ItemType Directory -Force out | Out-Null
        cmd /c "bin\llamada_dump.exe tf32 $Checkpoint > out\tf32_ada.txt 2> out\tf32_ada.err"
        $code = $LASTEXITCODE
        if ($code -eq 3) {
            # llamada_dump's status for "no GPU" (or none with TF32)
            Write-Host ("SKIP {0,-8} {1}" -f $p, ((Get-Content out\tf32_ada.err) -join ' '))
            continue
        }
        if ($code) {
            Get-Content out\tf32_ada.err | ForEach-Object { Write-Host "  $_" }
            Write-Host ("FAIL {0,-8} llamada_dump tf32 failed" -f $p)
            $failed++
            continue
        }
        # Each element within its bound: "tf32 <case> <form> terms <k>
        # elements <n> over <m> worst <ratio> rel_l2 <e>", then "over" lines.
        $inv = [Globalization.CultureInfo]::InvariantCulture
        $kBad = 0; $kN = 0; $cases = 0; $kWorst = @{ 'TF32X3' = 0.0 }
        foreach ($line in Get-Content out\tf32_ada.txt) {
            $w = @($line -split ' ')
            if ($w[0] -eq 'tf32' -and $w[1] -eq 'cases') { $cases = [int]$w[2]; continue }
            if ($w[0] -eq 'over') { if ($kBad -lt $Show) { Write-Host "  $line" }; continue }
            if ($w[0] -ne 'tf32') { continue }
            $kN += [long]$w[6]
            $r = [double]::Parse($w[10], $inv)
            $kWorst[$w[2]] = [Math]::Max($kWorst[$w[2]], $r)
            if ([long]$w[8] -gt 0 -or -not ($r -le 1)) { Write-Host "  $line"; $kBad += [Math]::Max(1, [long]$w[8]) }
        }
        if ($cases -eq 0 -or $kN -eq 0) { Write-Host '  tf32: no cases'; $kBad++ }
        # Whole passes on the GPU against model.py in float64, held to the
        # CPU's own tolerances: the gradients dump; and the training loop
        # with llamada_train's default (3xTF32), within "training"'s bounds,
        # one task giving the same bits as three.
        $g3 = Test-Gradients 'tf32x3_gradients' $gradTol
        $t3 = Test-Training '--device=cuda' 'tf32_training'
        if ($kBad -or $g3[0] -or $t3[0] -or -not $g3[1] -or -not $t3[1]) {
            $message = "FAIL {0,-8} {1} of {2} elements over their bounds; gradients: {3} of {4} outside the CPU's" +
                       " tolerances; training: {5} of {6} outside its bounds (or a program failed, above)"
            Write-Host ($message -f $p, $kBad, $kN, $g3[0], $g3[1], $t3[0], $t3[1])
            $failed++
        } else {
            $message = "OK   {0,-8} {1} elements of {2} cases within their bounds (worst at {3:0.00} of it); on the" +
                       " tensor cores, {4} gradient tensors within the CPU's tolerances of float64 autograd (worst at" +
                       " {5:0.00}), logits within {6:0.0e+0}, mean losses within {7:0.0e+0}; {8} training values" +
                       " within their bounds (worst at {9:0.00}), one task the same bits as three, evaluated and" +
                       " saved where train.py does, saved and resumed the same bits as one run"
            Write-Host ($message -f $p, $kN, $cases, $kWorst['TF32X3'], $g3[1], $g3[2], $g3[4], $g3[5], $t3[1], $t3[2])
        }
        continue
    }
    if ($p -eq 'training') {
        $bad, $n, $worst, $moved = Test-Training
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} of {2} comparisons outside their bounds, or another failure (above)" -f $p, $bad, $n)
            $failed++
        } else {
            $message = "OK   {0} {1} losses, gradients, norms, rates, steps and evaluations of two iterations" +
                       " within bounds of model.py and torch in float64 (worst at {2:0.00} of its bound); the step" +
                       " moved the gradient {3:0.0e+0}; one task gives the same bits as three; evaluated and saved" +
                       " where train.py does (always_save_checkpoint, an improvement, an equal loss, eval_interval," +
                       " eval_only, at iteration 0 only); saved and resumed, the same bits as one run, model.bin the trained weights in" +
                       " run.c's format (run.c prints what llamada does from it), a model saved untouched its own" +
                       " file (tied and untied; on the GPU by default, saying so, where there is one, and never" +
                       " with --device=cpu), and twelve bad starts refused"
            Write-Host ($message -f $p, $n, $worst, $moved)
        }
        continue
    }
    if ($p -eq 'validation') {
        $bad, $n, $worst, $note = Test-Validation
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} lines outside the bound or different, or runs on the wrong device (above)" -f $p, $bad)
            $failed++
        } else {
            $message = "OK   {0} {1} window losses and their mean within {2:0.0e+0} of model.py's;" +
                       " one task gives the same bits as eight; {3}"
            Write-Host ($message -f $p, $n, $worst, $note)
        }
        continue
    }
    if ($p -eq 'windows') {
        $bad, $n, $readings = Test-Windows
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} of {2} comparisons failed (above)" -f $p, $bad, $n)
            $failed++
        } else {
            $message = "OK   {0,-8} 400 windows over {1} readings of 49 shards (past two passes) read as" +
                       " tinystories.py's own PretokDataset yields them, byte for byte; a list made from" +
                       " data26 alone the start of one made from the folder; a count past the shards there" +
                       " refused, and seven bad shard folders and files"
            Write-Host ($message -f $p, $readings)
        }
        continue
    }
    if ($p -eq 'stories') {
        $bad, $count, $ids = Test-Stories
        if ($bad -and -not $count) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} of 2 shards differ from run.c's" -f $p, $bad)
            $failed++
        } else {
            Write-Host ("OK   {0,-8} {1} stories, {2} ids match run.c's encode() byte for byte, with 1 and 8 tasks" -f
                        $p, $count, $ids)
        }
        continue
    }
    if ($p -eq 'optimizer') {
        $bad, $n, $worst, $oracle = Test-Optimizer
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} comparisons outside their bounds" -f $p, $bad)
            $failed++
        } else {
            $message = "OK   {0} {1} learning rates, norms and tensors within bounds of torch in float64" +
                       " (worst at {2:0.00} of its bound); torch's own float32 AdamW at {3:0.00}"
            Write-Host ($message -f $p, $n, $worst, $oracle)
        }
        continue
    }
    if ($p -eq 'gradients') {
        $bad, $n, $worst, $oracle, $logits, $loss = Test-Gradients
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} comparisons outside their tolerance" -f $p, $bad)
            $failed++
        } else {
            $message = "OK   {0} {1} gradient tensors within tolerance of float64 autograd (worst at {2:0.00} of it);" +
                       " the oracle's own checks at {3:0.00} of theirs; logits within {4:0.0e+0}, mean losses within {5:0.0e+0}"
            Write-Host ($message -f $p, $n, $worst, $oracle, $logits, $loss)
        }
        continue
    }
    if ($p -eq 'backward') {
        $bad, $n, $worst, $oracleWorst = Test-Backward
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} lines outside their bounds or different" -f $p, $bad)
            $failed++
        } else {
            $message = "OK   {0,-8} {1} gradient values within bounds of float64 autograd (worst at {2:0.00}" +
                       " of its bound); the oracle's own checks at {3:0.00} of theirs"
            Write-Host ($message -f $p, $n, $worst, $oracleWorst)
        }
        continue
    }
    if ($p -eq 'loss') {
        $bad, $n, $xentWorst, $logitsMax, $lossMax = Test-Loss
        if ($bad -and -not $n) {
            Write-Host ("FAIL {0,-8} no comparison: a program failed (above)" -f $p)
            $failed++
        } elseif ($bad) {
            Write-Host ("FAIL {0,-8} {1} of {2} lines outside their bounds" -f $p, $bad, $n)
            $failed++
        } else {
            $message = "OK   {0,-8} {1} lines within bounds of model.py: cross-entropy at {2:0.00}" +
                       " of its bound, logits within {3:0.0e+0}, losses within {4:0.0e+0}"
            Write-Host ($message -f $p, $n, $xentWorst, $logitsMax, $lossMax)
        }
        continue
    }
    if ($p -eq 'prove') {
        $bad, $counts, $keptFrom = Test-Prove
        if ($bad) {
            Write-Host ("FAIL {0,-8} the kernels are not proved as pinned" -f $p)
            $failed++
        } else {
            $proved = $counts[1] + $counts[2]
            $note = if ($keptFrom) { " (the proof of $keptFrom, nothing it read having changed; -Reprove runs it)" }
            Write-Host ("OK   {0,-8} {1} checks: {2} proved, {3} float overflow checks justified{4}" -f
                        $p, $counts[0], $proved, $counts[3], $note)
        }
        continue
    }
    if ($p -eq 'shapes') {
        $controlBad, $bad, $n = Test-Shapes
        if ($controlBad -or $bad) {
            Write-Host ("FAIL {0,-8} engine {1}; {2} of {3} wrong statements not rejected on their own line by type" -f
                        $p, $(if ($controlBad) { 'fails' } else { 'compiles' }), $bad, $n)
            $failed++
        } else {
            Write-Host ("OK   {0,-8} the engine compiles; all {1} wrong statements are type errors on their own line" -f $p, $n)
        }
        continue
    }
    if ($p -eq 'text') {
        $bad, $n, $note = Test-Text
        if ($bad) {
            Write-Host ("FAIL {0,-8} {1} of {2} runs differ" -f $p, $bad, $n)
            $failed++
        } else {
            Write-Host ("OK   {0,-8} {1} runs give run.c's bytes and exit code: {2}" -f $p, $n, $note)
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
if ($prev) { $times[$prev] = ((Get-Date) - $prevStart).TotalSeconds }
if ($times.Count -gt 1) {
    $slowest = ($times.GetEnumerator() | Sort-Object Value -Descending |
                ForEach-Object { '{0} {1:0} s' -f $_.Key, $_.Value }) -join ', '
    Write-Host ('time {0:0} s: {1}' -f ((Get-Date) - $began).TotalSeconds, $slowest)
}
# Exit explicitly: otherwise a script returns the exit code of the last
# program it ran, here a deliberate usage error in the "text" piece.
if ($failed) { exit 1 }
exit 0
