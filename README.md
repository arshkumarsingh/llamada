# llamada

A Llama-style transformer engine in Ada: inference first, then training,
CPU only, at the ~15M-parameter scale. It starts as a port of `run.c` from
Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c), whose
list of ports covers about 20 languages but not Ada.

The name is *llama* + *Ada*, and *llamada* is Spanish for "a call".

## Status

Milestone 1 is done: the checkpoint loader reads `stories15M.bin` and is
verified bit for bit against `run.c`'s own loader. Milestone 2 is under
way: every building block of `forward()` (`rmsnorm`, `matmul`, `softmax`,
RoPE, attention, SwiGLU) matches `run.c` on every output element. What
remains is assembling them into the full forward pass.

```text
> .\scripts\check.ps1
OK   weights  29 lines match run.c bit for bit
OK   math     2141 lines match run.c bit for bit
OK   kernels  23310 lines match run.c bit for bit
```

```text
> bin\llamada models\stories15M.bin
checkpoint  models\stories15M.bin
shape       dim 288, hidden 768, layers 6, heads 6 (kv 6), head size 48
vocab       32000, context 256, classifier shared with token embedding
parameters  15191712 (57 MiB as float32)
loaded in   24 ms
```

## Milestones

1. [x] Load the checkpoint (identical to `run.c`'s view)
2. [ ] Forward pass: logits match `run.c` to within 1e-5
   - [x] `rmsnorm`, `matmul` (bit-identical, development and release builds)
   - [x] `softmax`, RoPE (bit-identical, both builds)
   - [x] Attention, SwiGLU (bit-identical, both builds, overflow included)
   - [ ] The full `forward`: embedding, layers, KV cache, residuals, logits
3. [ ] Greedy generation (`-t 0`), token for token identical to `run.c`
4. [ ] Tokenizer and top-p sampling; seeded (`-s`) output identical
5. [ ] Typed-index rewrite and SPARK-proven kernels
6. [ ] Training, measured against stories15M's validation loss of 1.072

## How it is checked

- **Correctness.** Greedy decoding or seeded sampling must produce the same
  tokens as `run.c` built with `-O3` (never `-Ofast`, whose fast-math
  reorders float arithmetic).
- **Piece by piece.** `tools/ref_dump.c` runs `run.c`'s own functions and
  `bin/llamada_dump` runs the Ada port, with the same subcommand per piece
  (`weights`, `math`, `kernels`) and the same output: exact bit patterns.
  `scripts/check.ps1` compares them line by line. Each kernel is fed from
  the weights rather than another kernel's output, so a failure names the
  kernel at fault. Each check was made to fail on purpose before it was
  trusted: a transposed matrix for `weights`, `sqrt` nudged by one ULP for
  `math`, and for `kernels` a regrouped multiply, a double accumulator,
  `x * (1/sum)` in place of `x / sum`, RoPE turning the wrong way,
  attention scaled by `1/sqrt` instead of divided by `sqrt`, query heads
  mapped to the wrong key/value head, and SwiGLU's multiply regrouped.
- **Three oracles are lifted copies.** `run.c` does RoPE, attention and
  SwiGLU inline in `forward()`, so `ref_dump.c` carries those lines
  verbatim as functions, changing only how the variables arrive. The
  full-`forward` check will cover the originals in place.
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
bin\llamada models\stories15M.bin           # summary
.\scripts\build-ref.ps1                     # bin\run_c.exe, bin\ref_dump.exe
.\scripts\check.ps1                         # every piece vs. run.c
bin\run_c.exe models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0 -i "Once upon a time"
```

## Layout

| Path | What |
| --- | --- |
| `src/llamada.ads` | `Real` (IEEE binary32), `Vector`, row-major `Matrix` |
| `src/llamada-model.ad[sb]` | `Config`, per-layer `Weights`, `Load` |
| `src/llamada-math.ad[sb]` | The one place math functions come from |
| `src/llamada-kernels.ad[sb]` | `RMS_Norm`, `Matmul`, `Softmax`, `Rope`, `Attention`, `SwiGLU` |
| `src/llamada-diagnostics.ad[sb]` | Summary and the bit-exact dumps |
| `src/llamada_main.adb` | Command-line driver (`bin/llamada`) |
| `src/llamada_dump.adb` | Dump tool, one subcommand per piece (`bin/llamada_dump`) |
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
  embedding.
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
  those cases; with this model the two are the same head.

## Credits

`run.c`, `win.c` and `tokenizer.bin` are by Andrej Karpathy and
contributors, MIT licensed (see `ref/llama2.c/LICENSE`). The stories15M
checkpoint is from
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
