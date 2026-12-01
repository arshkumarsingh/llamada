# llamada

A Llama-style transformer engine in Ada: inference first, then training,
CPU only, at the ~15M-parameter scale. It starts as a port of `run.c` from
Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c), whose
list of ports covers about 20 languages but not Ada.

The name is *llama* + *Ada*, and *llamada* is Spanish for "a call".

## Status

Milestone 1 is done: the checkpoint loader reads `stories15M.bin` and is
verified bit for bit against `run.c`'s own loader.

```text
> bin\llamada models\stories15M.bin
checkpoint  models\stories15M.bin
shape       dim 288, hidden 768, layers 6, heads 6 (kv 6), head size 48
vocab       32000, context 256, classifier shared with token embedding
parameters  15191712 (57 MiB as float32)
loaded in   24 ms
```

## Milestones

1. [x] Load the checkpoint (identical to `run.c`'s view, `scripts/check-loader.ps1`)
2. [ ] Forward pass: logits match `run.c` to within 1e-5
3. [ ] Greedy generation (`-t 0`), token for token identical to `run.c`
4. [ ] Tokenizer and top-p sampling; seeded (`-s`) output identical
5. [ ] Typed-index rewrite and SPARK-proven kernels
6. [ ] Training, measured against stories15M's validation loss of 1.072

## How it is checked

- **Correctness.** Greedy decoding or seeded sampling must produce the same
  tokens as `run.c` built with `-O3` (never `-Ofast`, whose fast-math
  reorders float arithmetic).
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
alr build                                   # Ada, development profile
bin\llamada models\stories15M.bin           # summary
.\scripts\build-ref.ps1                     # bin\run_c.exe, bin\ref_dump.exe
.\scripts\check-loader.ps1                  # Ada loader vs. run.c, bit for bit
bin\run_c.exe models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0 -i "Once upon a time"
```

## Layout

| Path | What |
| --- | --- |
| `src/llamada.ads` | `Real` (IEEE binary32), `Vector`, row-major `Matrix` |
| `src/llamada-model.ad[sb]` | `Config`, per-layer `Weights`, `Load` |
| `src/llamada-diagnostics.ad[sb]` | Summary and bit-exact weight dump |
| `src/llamada_main.adb` | Command-line driver (`bin/llamada`) |
| `tools/ref_dump.c` | `run.c`'s loader printing the same dump format |
| `scripts/` | C reference build and the loader check |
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

## Credits

`run.c`, `win.c` and `tokenizer.bin` are by Andrej Karpathy and
contributors, MIT licensed (see `ref/llama2.c/LICENSE`). The stories15M
checkpoint is from
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
