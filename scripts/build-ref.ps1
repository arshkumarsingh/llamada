# Build the C reference binaries from ref/llama2.c with the GCC that ships
# in Alire's GNAT toolchain (via `alr exec`), so C and Ada share one
# compiler backend and any speed gap comes from the code, not the compiler.
#
#   bin/run_c.exe       llama2.c's run.c, unmodified
#   bin/run_c_utf8.exe  the same, linked with tools/utf8.manifest: Windows
#                       runs it with UTF-8 as its code page, so its
#                       arguments arrive as UTF-8, as llamada's do
#   bin/ref_dump.exe    run.c's own functions, dumped bit for bit
#
# -O3, never -Ofast: fast-math reorders float arithmetic, and the Ada port
# must be able to match run.c token for token. Single-threaded (no OpenMP)
# until the Ada side has tasks too.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
New-Item -ItemType Directory -Force bin | Out-Null

$flags = @('-O3')

# win.c's mprotect shim (unused by run.c) passes a mismatched pointer to
# VirtualProtect; GCC 14+ makes that an error. Keep ref/ unpatched and
# demote it back to a warning instead. Affects diagnostics, not codegen.
$compat = @('-Wno-error=incompatible-pointer-types')

alr exec -- gcc @flags @compat -o bin/run_c.exe ref/llama2.c/run.c ref/llama2.c/win.c -lm
if ($LASTEXITCODE) { throw 'building run.c failed' }

New-Item -ItemType Directory -Force obj | Out-Null
alr exec -- windres tools/utf8.rc -O coff -o obj/utf8.res.o
if ($LASTEXITCODE) { throw 'compiling the UTF-8 manifest failed' }
alr exec -- gcc @flags @compat -o bin/run_c_utf8.exe ref/llama2.c/run.c ref/llama2.c/win.c obj/utf8.res.o -lm
if ($LASTEXITCODE) { throw 'building run.c with the UTF-8 manifest failed' }

alr exec -- gcc @flags @compat -o bin/ref_dump.exe tools/ref_dump.c ref/llama2.c/win.c -lm
if ($LASTEXITCODE) { throw 'building ref_dump failed' }

Write-Host 'built bin/run_c.exe, bin/run_c_utf8.exe and bin/ref_dump.exe'
