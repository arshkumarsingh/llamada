# llamada

A Llama-style transformer engine in Ada: inference first, then training,
CPU only, at the ~15M-parameter scale. It starts as a port of `run.c` from
Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c), whose
list of ports covers about 20 languages but not Ada.

The name is *llama* + *Ada*, and *llamada* is Spanish for "a call".

## Status

Milestone 1 is done: the checkpoint loader reads `stories15M.bin` and is
verified bit for bit against `run.c`'s own loader. Milestone 2 is done:
the full forward pass produces the same logits as `run.c`'s `forward()`,
bit for bit, at every position of a 256-token sequence, in development
and release builds. Milestone 3 is done: `llamada -t 0` prints the same
bytes as `run.c -t 0`, and exits the same way, over a set of command
lines. Next is milestone 4: the BPE encoder (prompts) and sampling at
temperatures above 0.

```text
> bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
Once upon a time, there was a little girl named Lily. She loved to play
outside in the sunshine. One day, she saw a big, red ball in the sky. ...
achieved tok/s: ...
```

```text
> .\scripts\check.ps1
OK   weights  29 lines match run.c bit for bit
OK   math     2141 lines match run.c bit for bit
OK   kernels  23310 lines match run.c bit for bit
OK   forward  16256 lines match run.c bit for bit
OK   generate 319 lines match run.c bit for bit
OK   decode   32000 lines match run.c bit for bit
OK   text     14 command lines give run.c's bytes and exit code
```

The release build runs this in under half a minute; the development
build (`-Og`, every check on) takes several times longer. On this laptop
the development build's `forward` dump has taken anywhere from about
16 s to 60 s, from the same compiled objects; the cause isn't known, so
single timings mean little.

```text
> bin\llamada_dump info models\stories15M.bin
checkpoint  models\stories15M.bin
shape       dim 288, hidden 768, layers 6, heads 6 (kv 6), head size 48
vocab       32000, context 256, classifier shared with token embedding
parameters  15191712 (57 MiB as float32)
loaded in   24 ms
```

## Milestones

1. [x] Load the checkpoint (identical to `run.c`'s view)
2. [x] Forward pass: logits match `run.c` (goal 1e-5; got bit-identical)
   - [x] `rmsnorm`, `matmul` (bit-identical, development and release builds)
   - [x] `softmax`, RoPE (bit-identical, both builds)
   - [x] Attention, SwiGLU (bit-identical, both builds, overflow included)
   - [x] The full `forward`: embedding, layers, KV cache, residuals, logits
     (bit-identical at all 256 positions, both builds)
3. [x] Greedy generation (`-t 0`), token for token identical to `run.c`
   - [x] The generation loop and greedy choice, on token ids (both builds)
   - [x] Decoding tokens to text, and `llamada <ckpt> -t 0` printing the
     same bytes as `run_c.exe <ckpt> -t 0` (both builds)
4. [ ] Tokenizer and top-p sampling; seeded (`-s`) output identical
5. [ ] Typed-index rewrite and SPARK-proven kernels
6. [ ] Training, measured against stories15M's validation loss of 1.072

## How it is checked

- **Correctness.** Greedy decoding or seeded sampling must produce the same
  tokens as `run.c` built with `-O3` (never `-Ofast`, whose fast-math
  reorders float arithmetic).
- **Piece by piece.** `tools/ref_dump.c` runs `run.c`'s own functions and
  `bin/llamada_dump` runs the Ada port, with the same subcommand per piece
  (`weights`, `math`, `kernels`, `forward`, `generate`, `decode`) and the
  same output: exact bit patterns. Each kernel is fed from the weights
  rather than another kernel's output, so a failure names the kernel at
  fault. `forward` runs a fixed 256-token sequence
  through `run.c`'s real `forward()` and prints, per position, the argmax
  and an order-sensitive hash of all 32,000 logits (every logit for
  positions 0, 1, 2 and 255). `generate` runs greedy generation; for an
  empty prompt the C side calls `run.c`'s real `generate()`, with a
  stand-in tokenizer whose "pieces" are the token ids, so it prints ids
  instead of text. Prompts given as ids use `generate()`'s loop lifted
  verbatim, since `encode()` would mangle the stand-in vocabulary.
  `decode` runs `run.c`'s real `decode()` on all 32,000 tokens, after BOS
  and not, with whether `safe_printf()` would print the result.
  `scripts/check.ps1` compares them line by line.
- **End to end.** The `text` piece runs `run_c.exe` and `llamada.exe`
  themselves with 14 command lines (default steps, `-n 1`, `-n 40`; `-n
  0`, `-n 1000` and `-n -5`, which all mean `seq_len`; `-i ""`; `-t 0.0`
  with unused `-p` and `-s`; `-t abc`, `-t -1` and `-n 12abc` as atof and
  atoi read them; a missing value, an unknown flag and an empty one) and
  compares the bytes each writes to stdout, through `cmd` redirection
  into files so PowerShell never re-encodes them, plus the exit codes.
- **Every check was made to fail on purpose** before it was trusted: a
  transposed matrix for `weights`, `sqrt` nudged by one ULP for
  `math`, and for `kernels` a regrouped multiply, a double accumulator,
  `x * (1/sum)` in place of `x / sum`, RoPE turning the wrong way,
  attention scaled by `1/sqrt` instead of divided by `sqrt`, query heads
  mapped to the wrong key/value head, and SwiGLU's multiply regrouped;
  for `forward`, keys cached before RoPE (only position 0 still matched)
  and the FFN's gate and up projections swapped; for `generate`, no stop
  on BOS, argmax taking the last of equal maxima (only the hand-built
  ties caught that: real logits never tie), and forcing one prompt token
  too few (only the reversed prompt caught that: greedy from BOS writes
  " Once upon a time" by itself, so forcing that prompt looks the same as
  sampling it). Forcing one token too many didn't reach the comparison at
  all: Ada's index check stopped it, release build included. C has no
  such check; `generate()` would read an unset element of its prompt
  buffer. For `decode` and `text`: no space stripped after BOS (both
  failed), Latin-1's idea of printable instead of C's (only `decode`
  failed, on the 96 byte tokens `<0xA0>` to `<0xFF>`; the greedy story is
  plain ASCII), and no clamp on a negative temperature (only the `-t -1`
  case failed).
- **Text alone would not have caught those.** With keys cached unrotated,
  65 of the 255 broken positions still predicted the same top token; with
  the projections swapped, position 0 still predicted `' Once'`. Hence
  comparing the bits of every logit, not generated text.
- **Three oracles in `kernels` are lifted copies.** `run.c` does RoPE,
  attention and SwiGLU inline in `forward()`, so `ref_dump.c` carries
  those lines verbatim as functions. The `forward` piece calls `run.c`'s
  real `forward()`, which covers the originals in place.
- **Speed.** GNAT is a GCC front end, and `scripts/build-ref.ps1` builds
  `run.c` with the GCC inside the same Alire toolchain. A tokens-per-second
  gap between the two comes from the code, not the compiler.
- **The experiment** to write up at the end: C vs. Ada with checks on vs.
  Ada with `pragma Suppress` vs. Ada with SPARK-proven kernels.

## Setup (Windows)

```powershell
winget install --id AdaLang.Alire.Portable -e
alr toolchain --select gnat_native gprbuild
git submodule update --init
curl.exe -L --create-dirs -o models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
```

Developed with GNAT 16.1.0 and gprbuild 26.0.1. `ref/llama2.c` is a
submodule pinned to the `run.c` that the port is checked against.

## Build and run

```powershell
alr build                                   # Ada, -Og, contracts checked
alr build --release                         # Ada, -O3, contracts off
.\scripts\build-ref.ps1                     # bin\run_c.exe, bin\ref_dump.exe
.\scripts\check.ps1                         # every piece vs. run.c
bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
bin\run_c.exe models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
bin\llamada_dump info models\stories15M.bin # checkpoint summary
```

`llamada` takes `run.c`'s flags with `run.c`'s defaults, so without
`-t 0` it means temperature 1.0 and refuses (sampling is milestone 4), as
it does a non-empty `-i` prompt and `-m chat`. `-p`, `-s` and `-y` are
read and ignored, as `run.c` ignores them at temperature 0 and outside
chat. Numbers go through C's own `atof` and `atoi`, so odd inputs parse
as in `run.c` (`-t abc` is 0, `-n 12abc` is 12; both are `text` cases).

## Layout

| Path | What |
| --- | --- |
| `src/llamada.ads` | `Real` (IEEE binary32), `Vector`, row-major `Matrix` |
| `src/llamada-model.ad[sb]` | `Config`, per-layer `Weights`, `Load` |
| `src/llamada-math.ad[sb]` | The one place math functions come from |
| `src/llamada-kernels.ad[sb]` | `RMS_Norm`, `Matmul`, `Softmax`, `Rope`, `Attention`, `SwiGLU` |
| `src/llamada-transformer.ad[sb]` | `Run_State` (activations, KV cache) and `Forward` |
| `src/llamada-sampling.ad[sb]` | Choosing the next token (`Argmax` for now) |
| `src/llamada-generation.ad[sb]` | The generation loop, on token ids |
| `src/llamada-tokenizer.ad[sb]` | `tokenizer.bin`, `Decode`, `safe_printf`'s filter |
| `src/llamada_main.adb` | `run.c`'s command line (`bin/llamada`) |
| `src/llamada-diagnostics.ad[sb]` | Summary and the bit-exact dumps |
| `src/llamada_dump.adb` | Dump tool, one subcommand per piece, plus `info` (`bin/llamada_dump`) |
| `tools/ref_dump.c` | The same dumps from `run.c`'s own code |
| `scripts/` | C reference build and `check.ps1` |
| `ref/llama2.c` | Upstream, unmodified (submodule) |
| `models/` | Checkpoints (not committed) |

## Things that bite

- **Tensors live on the heap.** The token embedding alone is 37 MB; built
  on the stack it raises `Storage_Error`. Allocate with `new Matrix
  (bounds)` and no initial value.
- **A negative `vocab_size`** in the header means the classifier has its
  own weights after the RoPE tables; positive means it reuses the token
  embedding. stories15M shares, so that path was checked with a synthetic
  checkpoint (header negated, a distinct classifier appended): every
  piece, `forward` included, matched `run.c`.
- **The file is tensor-major**: all layers' `wq`, then all layers' `wk`,
  and so on, not layer by layer.
- **Windows has no `mmap`.** `run.c` builds with the repo's `win.c`. GCC
  14+ rejects a pointer mismatch in `win.c`'s unused `mprotect`, so the
  build demotes that one error to a warning rather than patching upstream.
- **A checksum can't see a transpose.** The loader check also probes
  elements on both sides of each matrix's diagonal.
- **"More accurate" is still wrong.** Accumulating `matmul` in
  `Long_Float` changed 88% of the outputs in their last bits. Matching
  `run.c` means float32 accumulators in the same order, and even the
  grouping `w * (s * x)` vs. `(w * s) * x` shows up in the last bit.
- **Contracts are off unless asked for.** Alire's development profile
  doesn't pass `-gnata` by default; `alire.toml` turns it on for
  development builds, and release (`-O3 -gnatn`) leaves it off. A
  wrong-shape `matmul` whose writes stay inside the output array (`Wq`'s
  288 rows into a 768-element buffer) raises nothing without contracts:
  it quietly produces wrong values. Typed indices (milestone 5) are meant
  to make that a compile error.
- **`Real` is a derived type, not a subtype** of `IEEE_Float_32`. A
  subtype would leave `+` and `*` behind in package `Interfaces`,
  invisible to the kernels.
- **GNAT's `Cos` rounds small angles to exactly 1.0.**
  `Ada.Numerics.Elementary_Functions` wraps C's `cosf` but returns `1.0`
  for any `|x| < sqrt (epsilon)` (about 3.45e-4), while `cosf` already
  gives the float just below 1.0 from about 2.44e-4. RoPE produces angles
  in that gap at positions 1 and 2, so `Llamada.Math.Cos` imports `cosf`
  directly. `Exp` (on [-32, 32) and through overflow at [80, 128)), `**`
  (RoPE's exponents) and `Sin` (0 to 256) match C on every tested input
  and stay with `Ada.Numerics`.
- **Softmax subtracts the max for safety, not style.** `exp` overflows
  float above ln(FLT_MAX) ≈ 88.7. With the subtraction removed, the
  ×256-scaled test row overflowed, and the development build's validity
  checks (`-gnatVa`) stopped with `Constraint_Error … invalid data`
  instead of carrying an infinity forward.
- **Infinity is legal inside SwiGLU, nowhere else.** `run.c` computes
  `val * (1 / (1 + expf(-val)))`; for `val` below about -88.72, `expf`
  returns +infinity and the result is a clean -0.0. Release builds match
  that. Development builds' validity checks (`-gnatVa`) treat any
  infinity crossing a function boundary as invalid data, so
  `Llamada.Math` turns them off and owns the whole sigmoid,
  `1 / (1 + exp (-x))`, so only a finite value comes out. Kernels keep the
  checks: an infinite `exp` result stored in an activation raised in both
  cases tried (SwiGLU before the sigmoid moved, softmax without the max
  subtraction). An infinity from a kernel's own arithmetic hasn't been
  tried. The dump harness turns the checks off too, since it has to be
  able to print any bit pattern.
- **Grouped-query attention is only tested synthetically.** stories15M
  has as many key/value heads as query heads, so sharing a key/value head
  between query heads (RoPE's shorter K, attention's head mapping) is
  exercised by hand-built cases (`rope_mqa_*`, `attn_gqa_*`). Mapping
  query head `h` to `h mod kv_heads` instead of `h / kv_mul` fails only
  those cases; with this model the two are the same head. The loader and
  `Forward` have never run a model with fewer key/value heads.
- **Only BOS stops generation.** `run.c` ends a story when the model
  predicts token 1 (BOS, `<s>`), the token that starts every sequence;
  the end-of-sequence token 2 (`</s>`) stops nothing. Greedy from an
  empty prompt, stories15M writes 221 tokens and then predicts BOS.
- **`run.c` reports speed on stderr.** Its `generate()` prints
  `achieved tok/s: …` to stderr, and so does `llamada`; only stdout is
  compared.
- **Pieces are C strings.** `run.c`'s pieces end at the first NUL byte,
  so `<0x00>` decodes to the empty string, not to a NUL. The `decode`
  check found that on token 3; `Decode` now cuts at the first NUL too.
- **"Printable" means the C locale.** `safe_printf()` uses `isprint` and
  `isspace` as `run.c` never calls `setlocale`. Ada's
  `Ada.Characters.Handling` counts bytes 16#A0# to 16#FF# as graphic
  (Latin-1), so the port spells out C's rules instead.
- **Output goes through C's stdout.** `llamada` writes with
  `Interfaces.C_Streams.fwrite` to the stream `run.c`'s `printf` uses, so
  Windows turns `\n` into `\r\n` the same way for both (checked: 4 `CRLF`
  in the 817-byte story, byte-identical). `Ada.Text_IO` was avoided
  because it adds its own processing, and the build's UTF-8 setting
  (`-gnatW8`) may re-encode bytes above 127. No byte above 127 has gone
  through `llamada`'s output yet: the greedy story is plain ASCII.
- **Milestone 3 covers the empty prompt only.** That's the only prompt
  `llamada` accepts until the encoder lands, so `run.c`'s real
  `generate()` with a text prompt is still unchecked.
- **Some command-line rules need the development build to be seen.**
  The greedy story stops at position 222, so removing the clamp that
  turns `-n 1000` into `seq_len` changes no output; in release it passes
  every `text` case. In development builds `Generate`'s precondition
  (`Steps <= Seq_Len`) fails instead, and the exit code gives it away.
- **Scripts return their last program's exit code** unless they `exit`
  explicitly. `check.ps1` once reported failure after all its checks
  passed, because its last program was a deliberate usage error.

## Credits

`run.c`, `win.c` and `tokenizer.bin` are by Andrej Karpathy and
contributors, MIT licensed (see `ref/llama2.c/LICENSE`). The stories15M
checkpoint is from
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
