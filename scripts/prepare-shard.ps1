# Prepares one TinyStories training shard for llamada_train (README:
# Training data): unpacks its JSON from the archive, takes its stories out
# (tools/tinystories_ref.py stories), pretokenizes them (llamada_train
# pretokenize), then compares the shard, byte for byte, with run.c's own
# encode() (ref_dump pretokenize), run as one process for each of $Slices
# slices of the stories at once: every shard prepared is checked (the
# user's choice). About 6 minutes for each half with 32 processors, in a
# release build (llamada's) and -O3 (ref_dump).
#
# Prepare shards in train.py's order, data26, data24, data20, data12,
# data05, data45, data27, data10, ... (tinystories_ref.py train-windows on
# the folder lists windows only across a run of them from data26): each
# shard's length decides how many draws the next shuffle takes.
#
#   .\scripts\prepare-shard.ps1 data20
#
# Build first: `alr build --release` and `.\scripts\build-ref.ps1`.
param(
    [Parameter(Mandatory)][ValidatePattern('^data\d\d$')][string]$Name,
    [string]$Data = 'C:\llamada-data\TinyStories_all_data',
    [string]$Archive = 'C:\llamada-data\TinyStories_all_data.tar.gz',
    [string]$Checkpoint = 'models/stories15M.bin',
    [string]$Tokenizer = 'ref/llama2.c/tokenizer.bin',
    [int]$Slices = 32
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$json = Join-Path $Data "$Name.json"
$stories = Join-Path $Data "$Name.stories"
$shard = Join-Path $Data "$Name.bin"
$began = Get-Date
function Seconds { return [int]((Get-Date) - $script:began).TotalSeconds }

New-Item -ItemType Directory -Force $Data | Out-Null
if (-not (Test-Path $json)) {
    # Windows' own tar: a GNU tar earlier on the PATH (Git's) reads "C:" as
    # a host.
    & (Join-Path $env:SystemRoot 'System32\tar.exe') -xzf $Archive -C $Data "./$Name.json"
    if ($LASTEXITCODE) { throw "tar could not unpack $Name.json from $Archive" }
}
python -I tools\tinystories_ref.py stories $json $stories
if ($LASTEXITCODE) { throw "tinystories_ref.py stories failed on $json" }
bin\llamada_train.exe pretokenize $Checkpoint $Tokenizer $stories $shard
if ($LASTEXITCODE) { throw "llamada_train pretokenize failed on $stories" }
Write-Host "$Name.bin pretokenized after $(Seconds) s"

# The stories in $Slices runs of about as many stories each, each ended by
# its NUL, as ref_dump pretokenize reads them; the ids of the slices, one
# after another, are the ids of the whole.
$work = Join-Path $env:TEMP "llamada-shard-$Name"
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $work | Out-Null
$bytes = [IO.File]::ReadAllBytes((Resolve-Path $stories))
$ends = [Collections.Generic.List[int]]::new()
for ($at = [Array]::IndexOf($bytes, [byte]0); $at -ge 0; $at = [Array]::IndexOf($bytes, [byte]0, $at + 1)) {
    $ends.Add($at)
}
if ($ends.Count -eq 0 -or $ends[$ends.Count - 1] -ne $bytes.Length - 1) { throw "$stories does not end with a NUL" }
$procs = @()
for ($k = 0; $k -lt $Slices; $k++) {
    $a = [long]$ends.Count * $k / $Slices; $b = [long]$ends.Count * ($k + 1) / $Slices
    $from = if ($a -eq 0) { 0 } else { $ends[$a - 1] + 1 }
    $to = if ($b -eq 0) { 0 } else { $ends[$b - 1] + 1 }
    $part = Join-Path $work ('s{0:D2}.stories' -f $k)
    $f = [IO.File]::Create($part)
    try { $f.Write($bytes, $from, $to - $from) } finally { $f.Close() }
    $p = Start-Process -PassThru -NoNewWindow -FilePath bin\ref_dump.exe `
        -ArgumentList "pretokenize $Checkpoint $Tokenizer ""$part"" ""$(Join-Path $work ('c{0:D2}.bin' -f $k))""" `
        -RedirectStandardOutput (Join-Path $work ('c{0:D2}.txt' -f $k)) -RedirectStandardError (Join-Path $work ('c{0:D2}.err' -f $k))
    $null = $p.Handle   # so that ExitCode is kept
    $procs += $p
}
$bytes = $null
$failed = 0
foreach ($p in $procs) { $p.WaitForExit(); if ($p.ExitCode) { $failed++ } }
if ($failed) { throw "$failed of $Slices ref_dump pretokenize runs failed (see $work)" }
$whole = Join-Path $work 'c.bin'
$out = [IO.File]::Create($whole)
try {
    for ($k = 0; $k -lt $Slices; $k++) {
        $b = [IO.File]::ReadAllBytes((Join-Path $work ('c{0:D2}.bin' -f $k)))
        $out.Write($b, 0, $b.Length)
    }
} finally { $out.Close() }
$size = (Get-Item $shard).Length
if ((Get-FileHash -Algorithm SHA256 $whole).Hash -ne (Get-FileHash -Algorithm SHA256 $shard).Hash) {
    Write-Host "FAIL $Name.bin: not the bytes of run.c's encode() (those are in $whole)"
    exit 1
}
Remove-Item -Recurse -Force $work
Write-Host ("OK   {0}.bin: {1} stories, {2} ids, run.c's encode()'s bytes ({3} slices), after {4} s" -f
            $Name, $ends.Count, ($size / 2), $Slices, (Seconds))
