# Milestone 6's long run (README: The long run): stories15M's training
# continued on TinyStories, on the GPU, with the user's gentle restart
# (AdamW's moments at zero, a short warmup to 5e-5, a tenth of train.py's
# peak, then its cosine down to 0), for 1,000 iterations of train.py's 512
# windows (the user's choice), and the run judged afterwards.
#
#   .\scripts\long-run.ps1             # starts the run, or resumes it
#   .\scripts\long-run.ps1 -Report     # judges what it saved
#
# The settings are fixed here, not given on the command line: ckpt.bin
# carries none, so a resumed run must be given the ones it began with, and
# this file is where they are. A run that stops (a crash, a reboot) is
# started again with the same line: it resumes from out\ckpt.bin, which
# each evaluation writes (always_save_checkpoint), and computes what one
# uninterrupted run does, bit for bit (pieces "training" and "tf32").
# Its log goes to train.log (standard output: train.py's lines) and
# train.err (times, notes), appended to.
#
# -Report evaluates stories15M and the run's model.bin on all 12,800
# validation windows with exact matmuls, and holds the mean of the
# per-window differences (after minus before) to at most +0.005: the run
# may not make the model worse by more than about half a percent, and any
# improvement passes (the user's choice, fixed before the run). Each
# side's windows and starts must be the same, and stories15M's losses must
# be the bytes of val_losses.txt (the CPU's evaluation, README: Training
# data). Then it compares llamada with run.c on the new weights
# (scripts/check.ps1 with -Checkpoint).
#
# -Rehearse runs the same settings for 20 iterations (an evaluation every
# 2, of 2 batches) into another folder, to try the script itself.
#
# Use a release build for the run (`alr build --release`, copied to
# $Train, so that bin\ keeps the development build), and prepare its seven
# shards first (scripts/prepare-shard.ps1 data20 ... data27).
param(
    [switch]$Report,
    [switch]$Rehearse,
    [string]$Train = 'C:\llamada-data\long-run\llamada_train.exe',
    [string]$Data = 'C:\llamada-data\TinyStories_all_data',
    # the run's folder: windows.txt, train.log, train.err, out\
    [string]$Folder = $(if ($Rehearse) { 'C:\llamada-data\long-run\rehearsal' }
                        else { 'C:\llamada-data\long-run' }),
    [string]$Checkpoint = 'models\stories15M.bin',
    # -Report: the model judged
    [string]$Model = ''
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$maxIters = if ($Rehearse) { 20 } else { 1000 }
$settings = @(
    '--device=cuda',            # -matmul tf32x3, llamada_train's default there
    '--batch_size=128', '--gradient_accumulation_steps=4',   # train.py's
    '--learning_rate=5e-5',     # the gentle restart's peak
    "--warmup_iters=$($maxIters / 20)",                      # 5%
    "--max_iters=$maxIters",    # the rate reaches 0 at the last iteration
    '--weight_decay=1e-1', '--beta1=0.9', '--beta2=0.95', '--grad_clip=1.0',
    '--decay_lr=True',
    # an evaluation every tenth of the run, the last one of the final
    # weights (the last step's rate is 0); 100 batches of 128 are all
    # 12,800 validation windows
    "--eval_interval=$($maxIters / 10)",
    "--eval_iters=$(if ($Rehearse) { 2 } else { 100 })",
    '--always_save_checkpoint=True'   # a point to resume from at each
) -join ' '
$out = Join-Path $Folder 'out'
$windows = Join-Path $Folder 'windows.txt'
$valShard = Join-Path $Data 'data00.bin'
$valWindows = Join-Path $Data 'val_windows.txt'
New-Item -ItemType Directory -Force $Folder | Out-Null

if (-not $Report) {
    # train.py's windows for iterations 0 .. max_iters, across the shards
    # in its order; the same list each time, so a resumed run reads on
    # where it stopped.
    python -I tools\tinystories_ref.py train-windows $Data (($maxIters + 1) * 512) $windows
    if ($LASTEXITCODE) { throw "the windows for $maxIters iterations need more shards (scripts/prepare-shard.ps1)" }
    $hash = (Get-FileHash -Algorithm SHA256 $Train).Hash.Substring(0, 16)
    $rev = (git rev-parse --short HEAD)
    $saved = Join-Path $out 'ckpt.bin'
    if (Test-Path $saved) {
        # Its iterations done: the int32 after "llamada-ckpt" and the
        # version (Llamada.Model.Saved_Magic).
        $f = [IO.File]::OpenRead($saved)
        try { $head = [byte[]]::new(20); $null = $f.Read($head, 0, 20) } finally { $f.Close() }
        $done = [BitConverter]::ToInt32($head, 16)
        if ($done -ge $maxIters + 1) {
            Write-Host "the run is done: $saved holds all $done iterations (-Report judges it)"
            exit 0
        }
    }
    if (Test-Path $saved) {
        $from = "resuming from $out"
        $argLine = "train ""$Data"" ""$windows"" ""$valShard"" ""$valWindows"" $settings --init_from=resume --out_dir=""$out"" -save"
    } else {
        $from = "starting from $Checkpoint"
        $argLine = "train $Checkpoint ""$Data"" ""$windows"" ""$valShard"" ""$valWindows"" $settings --out_dir=""$out"" -save"
    }
    $note = "long-run.ps1: $(Get-Date -Format s), $from, $Train (sha256 $hash...), commit $rev"
    Add-Content (Join-Path $Folder 'train.err') $note
    Write-Host $note
    cmd /c """$Train"" $argLine >> ""$(Join-Path $Folder 'train.log')"" 2>> ""$(Join-Path $Folder 'train.err')"""
    if ($LASTEXITCODE) { throw "llamada_train stopped with exit code $LASTEXITCODE (see $Folder\train.err)" }
    Write-Host "done: $out\model.bin"
    exit 0
}

# -Report.
if (-not $Model) { $Model = Join-Path $out 'model.bin' }
$invariant = [Globalization.CultureInfo]::InvariantCulture
function Read-Losses([string]$Path) {
    $starts = [Collections.Generic.List[long]]::new()
    $losses = [Collections.Generic.List[double]]::new()
    foreach ($line in [IO.File]::ReadLines($Path)) {
        if ($line -match '^window (\d+) start (\d+) loss (\S+)$') {
            if ([int]$Matches[1] -ne $starts.Count + 1) { throw "${Path}: window $($Matches[1]) out of order" }
            $starts.Add([long]$Matches[2])
            $losses.Add([double]::Parse($Matches[3], $invariant))
        }
    }
    return , @($starts, $losses)
}
function Get-Losses([string]$Of, [string]$Into) {
    cmd /c """$Train"" eval ""$Of"" ""$valShard"" ""$valWindows"" --device=cuda -matmul exact > ""$Into"" 2> ""$Into.err"""
    if ($LASTEXITCODE) { throw "llamada_train eval failed on $Of (see $Into.err)" }
}
$before = Join-Path $Folder 'before.txt'
$after = "$Model.losses.txt"
if (-not (Test-Path $before)) { Get-Losses $Checkpoint $before }
$cpu = Join-Path $Data 'val_losses.txt'
if (((Get-Content $before) -join "`n") -cne ((Get-Content $cpu) -join "`n")) {
    Write-Host "FAIL long run: stories15M's losses on the GPU (exact) are not the CPU's bytes ($before, $cpu)"
    exit 1
}
# Each side's losses are kept (about 9 minutes each): stories15M's once,
# the model's until the model changes.
if (-not (Test-Path $after) -or (Get-Item $after).LastWriteTime -lt (Get-Item $Model).LastWriteTime) {
    Get-Losses $Model $after
}
$b = Read-Losses $before
$a = Read-Losses $after
$n = $b[0].Count
if ($n -ne $a[0].Count -or $n -lt 2) { throw "$before has $n windows, $after $($a[0].Count)" }
for ($k = 0; $k -lt $n; $k++) {
    if ($b[0][$k] -ne $a[0][$k]) { throw "window $($k + 1): start $($b[0][$k]) in $before, $($a[0][$k]) in $after" }
}
# The mean of the differences, their standard error, and each side's mean,
# in double.
$sum = 0.0; $sumB = 0.0; $sumA = 0.0
for ($k = 0; $k -lt $n; $k++) {
    $sum += $a[1][$k] - $b[1][$k]; $sumB += $b[1][$k]; $sumA += $a[1][$k]
}
$mean = $sum / $n
$square = 0.0
for ($k = 0; $k -lt $n; $k++) { $square += ($a[1][$k] - $b[1][$k] - $mean) * ($a[1][$k] - $b[1][$k] - $mean) }
$stdErr = [Math]::Sqrt($square / ($n - 1) / $n)
$bound = 0.005
$line = ("long run: mean difference {0:+0.000000;-0.000000} (standard error {1:0.0e+00}) over {2} windows, after minus before (means {3:0.000000} and {4:0.000000}); at most +{5}" -f
         $mean, $stdErr, $n, ($sumA / $n), ($sumB / $n), $bound)
if ($mean -gt $bound) {
    Write-Host "FAIL $line"
    exit 1
}
Write-Host "OK   $line"

# The new weights in run.c and in llamada, token for token.
& .\scripts\check.ps1 -Piece weights, forward, generate, sample, text -Checkpoint $Model
if ($LASTEXITCODE) { exit 1 }
