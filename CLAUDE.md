# Working on llamada

This is a learning project. The user chose to build it **one piece at a
time**: write one piece (a kernel, a step of `forward`, a tool), explain
it, then stop for the user's review before starting the next.

- The oracle is `ref/llama2.c/run.c` (submodule, never modified). Every
  piece gets a mechanical check against it: a subcommand in
  `tools/ref_dump.c` that calls run.c's own function with the arguments
  `forward()` passes, the same subcommand in `src/llamada_dump.adb`, and
  the piece's name in `scripts/check.ps1`. Feed each kernel from the
  weights, not another kernel's output, so a failure names the kernel.
  Show the check can fail with a mutation that touches every element.
- Build Ada with `alr build`; build the C side with
  `scripts/build-ref.ps1`. Never `-Ofast` or `-ffast-math` on either side.
  Checks are scoped to what a change can affect (the user's choice): for
  each piece, run its new or changed pieces and the pieces whose programs
  it touched (`llamada_dump` or `Diagnostics`: the dump pieces;
  `llamada_train`, `Trainer` or `Data`: `stories`, `windows`,
  `validation`, `training`; `Engine`, `Forward` or the kernels: nearly all), with
  `-Piece`, under both `alr build` and `alr build --release`; `prove`
  only when a SPARK unit or `Math`'s contracts change (it keeps a proof
  that passed until something the proof read changes, and says so;
  `-Reprove` runs GNATprove regardless). Say in the commit
  which ran. Before closing a milestone, or every few pieces, run the
  whole `scripts/check.ps1`, `prove` included, in both builds, to catch
  what the scoping missed. The development build is slow (`forward`,
  `generate` and `text` run hundreds of positions with every check on);
  for mutation runs, iterate with `--release` and `-Piece <name>`, then
  do the final check in development. `check.ps1` runs several pieces
  four at a time (`-Jobs`), each a child with its own `TEMP`: a piece
  keeps its scratch files under `$scratchDir` and its `out\` files under
  names no other piece writes (a file two pieces share, as
  `rope_coefficients.txt` was, breaks when they run together). In a
  development build, validity checks (`-gnatVa`) are nine-tenths of a CPU
  training window's three minutes; the pieces that train on the CPU set
  the run's length. Wall-clock time on this laptop has varied about 4x for the
  same compiled code (cause unknown): confirm which build is in `bin/` by
  contents, not by how long it takes (a development `llamada_dump.exe`
  contains "failed precondition" strings, a release one none), and don't
  quote single timings as speed results. Speed results come from
  `scripts/speed.ps1`: ratios to `run.c` within rotated rounds, an A/A
  pair for the noise, and each build's check sites counted in its
  disassembly, so a build that claims to drop checks shows it.
- `llamada` mirrors `run.c`'s command line. Options `run.c` would act on
  but the port can't yet must be refused with a message; options `run.c`
  itself ignores in that situation (`-p`, `-s` at temperature 0, `-y`
  outside chat) may be read and ignored. Add new behavior to the `text`
  piece's command lines in `check.ps1`. Its one flag of its own,
  `--device=cpu|cuda`, is one argument where a flag may stand (`run.c`
  calls any flag longer than two characters a usage error, so no line
  `run.c` accepts changes meaning). The model runs on the GPU by default
  where there is one (`Device_Engine`; the user's choice), on the CPU
  without one (`CUDA.No_GPU`), and a `CUDA_Error` stops with a message.
  On the GPU a line on stderr says so, stdout staying `run.c`'s: the
  `text` piece runs every line on the default device and with
  `--device=cpu`, and checks each run's device by that line, as the
  bytes can't tell. `speed.ps1` times `--device=cpu`: CPU speeds. Chat
  mode (`Llamada.Chat`) is `run.c`'s `chat()` statement for statement
  (it samples at every step, the prompt's included): its input through
  C's own `fgets` on C's `stdin`, never `Text_IO`, so lines, CRLF and
  Ctrl-Z read as `run.c`'s do. Where `run.c`'s behaviour is undefined
  (the input ending before the first prompt it reads, `-i` or `-y` of
  512 bytes or more) `llamada` prints what `run.c` printed before that,
  then stops with a message. The `text` piece's chat lines carry their
  standard input; a line meant to test what is read must run past its
  prompt, and `run.c` must print something else for the input it rules
  out (a 600-byte line cut at 510 instead of 511). stories15M never
  samples EOS: the second turn needs `-t 1e30` and a seed found with
  `run.c` (60).
- Arguments stay UTF-8, as GNAT's `Ada.Command_Line` gives them (the
  user's choice). `run.c` on Windows gets the ANSI code page instead, so
  `text` cases with non-ASCII bytes compare against `bin/run_c_utf8.exe`
  (`run.c` linked with `tools/utf8.manifest`), the rest against
  `bin/run_c.exe`. Build non-ASCII strings in `check.ps1` from code
  points. Still different, and not a case: `"a""b"`, which the C runtime
  reads as `a"b` and GNAT as `ab`.
- Prefer calling run.c's real functions over lifted copies. `generate`
  calls the real `generate()` through a stand-in tokenizer whose pieces
  are the token ids ("9038\n"); only prompts given as ids need the lifted
  loop. Add hand-built inputs for paths real data never takes (argmax
  ties, BOS inside a prompt, a vocabulary built with
  `Llamada.Tokenizer.Hand_Built` and by hand in `ref_dump.c`).
  Development builds check contracts only because `alire.toml` sets
  `development.contracts = "Yes"`; release leaves them off. Leave `bin/`
  holding the development build. Before adding any `-march` flag, pin
  `-ffp-contract=off` on both sides: FMA contraction changes bits.
- `Llamada.Generic_Kernels` is SPARK, and `check.ps1 -Piece prove` must
  stay at zero unproved checks. It proves `Llamada.Kernel_Proofs` (the
  typed instances, for any `Config` that `Model.Valid` accepts),
  `Llamada.Kernels`, and `Llamada.Optimizer` (AdamW's update of one
  element, proved once: a kernel generic over every tensor shape would
  prove its unbounded checks once per instance; `Llamada.Training` loops
  over the tensors). Only float overflow of unbounded sums and products
  may be justified (`pragma Annotate (GNATprove, Intentional, ...)`,
  right after the statement); a new one changes `$proveJustified`, on
  purpose. What the kernels assume of `Llamada.Math` goes in its
  contracts, which must hold for libm on finite inputs (development
  builds check them on every call). For nonlinear index facts, write a
  small ghost lemma in `Long_Long_Integer`, not inline assertions. Pass
  `--RTS` (from `gcc -print-file-name=adainclude`), prove with `--steps`
  and all provers, never a time limit, and clear
  `obj/<profile>/gnatprove` after renaming a unit. A justified check
  still goes to every prover, and z3 once took 80 minutes to fail one:
  give a helper subprogram the bounds its callers know (`Rotate`'s
  `Fcr`, `Fci`), so only really unbounded values are justified. Keep
  every check provable by some prover well under the step limit: measure
  a kernel's checks with `--limit-lines` and one `--prover` at a time
  (the `max steps` line of `gnatprove.out` doesn't track it); where a
  conversion hides a float's range, state it once with `pragma Assert`
  (as in `Cross_Entropy_Backward`). Keep a justified product out of view
  of a `Math` function's contract: with `Sigmoid` in view, cvc5 ran
  eleven minutes on one without finishing (`SwiGLU_Backward` now works
  in two passes). The `.spark` files keep each prover's time per check.
  Try a new kernel's lines alone (`--limit-lines`) before the full proof,
  with a hang guard for that experiment only, and with `-f` after
  emptying `obj/<profile>/gnatprove`: otherwise gnatprove replays earlier
  attempts, and old failures come back as "step limit exceeded" in 0 s. Run-time assertion
  policy goes in `llamada.adc`: a pragma in `Llamada.Generic_Kernels`'
  package body, outside the generic bodies, reaches no instance (one
  first in each generic body does). Time one sampled development run
  after touching a loop invariant.
- Tensors stay on the heap: `new Matrix (bounds)`, no aggregate
  initializers, never return a tensor from a function.
- Kernels index relative to `'First`; callers will pass slices.
- Kernels live in `Llamada.Generic_Kernels`, generic over their index and
  array types, with offsets in each index type's `'Base` (never the index
  type itself: `0 .. Dim - 1` can't hold a shift; no dump would catch it,
  as typed arrays start at 0). `Llamada.Kernels` is
  their `Natural` instances; `Llamada.Shapes` (one distinct index type per
  dimension, instantiated from a `Config`) holds the typed ones. A new
  kernel gets typed runs in the `kernels` dump that reach the last
  position and head in a development build (one with no `run.c`
  counterpart, like `Cross_Entropy`, gets them in its own piece, `loss`).
  `Llamada.Engine` (generic
  over a `Shapes` instance) is the typed model, run state and `Forward`
  that `llamada` and the `forward`, `generate` and `weights` dumps use,
  loaded through its own typed loader from the file; both loaders share
  `Model.Read_Tensors`. `Llamada.Device_Engine` is that `Forward` on the
  GPU, a position at a time (milestone 7: the model on the GPU, the
  user's choice), on `Training`'s `Device_Weights`, exact matmuls only:
  the KV cache on the device, each position's key and value computed
  into their cache rows through `GPU.Rows_Of` (views of device memory,
  `CUDA.Part`s, never freed), attention from that position
  (`Attention_Rows`' `First`). It is checked by `llamada_dump
  gpu_forward` against `ref_dump forward`, on the checkpoint and on an
  untied copy whose classifier is not the embedding (`New-UntiedCopy
  -Reversed`; equal values would hide one read for the other), and its
  kernels in `gpu_step` at a later position on its own (the last, and
  others: position 0 hides a dropped `First` or a view at row 0).
  Wrong-shaped statements go into `$shapeCases` in
  `check.ps1`, each one statement away from the real `Forward` (or its
  caller in `Generation`, or `Llamada.Training`'s `Forward` and
  `Backward`, or `Device_Engine`'s `Forward`).
- Training (milestone 6) starts from the released stories15M, the user's
  choice. `ref/llama2.c` has no training code, so what `run.c` computes
  stays bit for bit (`Llamada.Training.Forward` against a copy of
  `forward()` lifted with recording calls, which must give the real
  logits), and what it doesn't (loss, gradients, the optimizer) is
  checked against llama2.c's `model.py` within a stated tolerance and
  against float64 finite differences, also the user's choice. Those
  pieces' bounds are fixed in `check.ps1`, with their reasoning, before
  the first comparison; the OK line prints how close it came. A backward
  kernel's elements are compared with PyTorch's float64 autograd within
  gamma_k times a magnitude plus 2^-147, k and the magnitude derived
  beside the kernel in `tools/torch_ref.py`; finite differences check
  the oracle, not us. Each is fed from the weights, and mutated to fail
  before it is trusted, a dropped term in a sum included: such a bound
  can't see one term of a sum longer than about 4,096 (1/k < k u), so
  give each kernel a case with a shorter sum. Inputs Python can't
  reproduce bit for bit come from the C side or are built so it can:
  RoPE's cosines and sines from `ref_dump rope_coefficients`; attention's
  weights from float operations numpy repeats in the same order (no
  `np.sum`, which adds pairwise). The `gradients` piece holds the whole
  backward pass to 1e-4 relative L2 per tensor and layer against
  `model.py` in float64, patched to compute llamada's forward (`run.c`'s
  RoPE cosines and sines and `1e-5f`, no float32 casts). A sum whose
  terms cancel loses accuracy in float (the classifier's input gradient
  lost 2e-4); where it isn't `run.c`'s, sum it in `Long_Float`, as
  `Matmul_Backward_Input` does. A tolerance that fails goes to the user
  with the numbers, not retuned. The `optimizer` piece takes its exact
  values from torch itself in float64 (`clip_grad_norm_`, and
  `torch.optim.AdamW` as `model.py`'s `configure_optimizers` builds it),
  on llamada's own inputs, each step from llamada's state before it; its
  big files go under `$env:TEMP\llamada-check`, outside OneDrive. Ask before
  installing torch, numpy or sentencepiece, or downloading TinyStories.
  GPU code is checked against `run.c` bit for bit where a thread keeps
  `run.c`'s order (PTX's `mul.rn` then `add.rn`, never `fma`), otherwise
  against the CPU path within a tolerance, never instead of it. A GPU
  kernel that keeps the CPU's order where `run.c` has none (the backward
  pass's, the loss's) is checked against the CPU's kernel bit for bit,
  each fed from the weights or built (`llamada_dump gpu_backward` and
  `gpu_step`, the CPU's lines under "cpu."), and a whole pass or training
  run with it must write the CPU run's bytes (`gpu_sequence` and
  `gpu_forward` against `run.c`, `gpu_gradients`, `train
  --device=cuda`), tied and untied.
  Ordered sums stay in order (one thread a sum, or a thread adding a
  tile of values others computed); nothing adds with atomics. The step's
  `exp` (`Step_PTX`'s `expf_cpu`) is this CPU's `expf`, MinGW's through
  the x87: double-double inside (`fma` allowed there, as it mirrors no
  CPU operation), equal to `Math.Exp` on every non-NaN float
  (`gpu_exp`, run every time, the reference being this CPU's `f2xm1`; it
  also checks the x87 control word in the main task before and after
  `GPU.Open` and in its worker tasks, which make no GPU calls). What the GPU can't
  round as libm does (`cos`, `sin`, `pow`, `log`) is computed on the CPU:
  RoPE's table at `Upload`, each position's loss on the host. Each task
  that uses the GPU has its own `GPU.Workspace` (a stream, scratch kept
  between calls, the window's tokens); launches return at once, and a
  task waits for its stream before taking its turn; a device buffer
  several tasks add into is added to in turn, as on the CPU. Device
  matrices in `Training` are records around `GPU.Device_Matrix`, not
  types derived from it, which would inherit every GPU operation with
  matrices of one type. The GPU goes through `nvcuda.dll`,
  loaded at run time (`Llamada.CUDA`): no program may need it to start,
  and the `gpu` piece skips without it (the user's choice). The matmuls
  also run on the tensor cores in 3xTF32 (`GPU.TF32x3`, set per
  `Workspace` from `Device_Weights`): `llamada_train`'s default on the
  GPU (the user's choice), so every bit-for-bit GPU run in `check.ps1`
  passes `-matmul exact`. `llamada_train`'s `train` and `eval` run on the
  GPU by default where there is one, the CPU without one (stderr:
  `llamada_train: on the GPU (...)`, only when no `--device` is given),
  so `check.ps1`'s CPU runs pass `--device=cpu`; `validation` and
  `training` check the default's device by that line, and the fallback
  with `CUDA_VISIBLE_DEVICES=-1`. Piece `tf32` holds each element
  within a bound derived beside `Dump_TF32`'s `Bound`, against the CPU's
  kernels, and whole passes to the CPU path's own tolerances of float64
  (`$gradTol`, `$trainTol`), not looser ones (the user's choice). The
  tensor cores cut each `mma`'s sum toward zero (a probe found it; NVIDIA
  doesn't say), so the running sum stays in float registers, each 8
  terms' three `mma`s starting from zero and added to nearest; a sum of
  more than `GPU.Split_Terms` terms is split into chunks added in double.
  Plain TF32 missed those tolerances by up to 290 times and is not kept.
- TinyStories lives in `C:\llamada-data` (outside OneDrive; only the
  shards in use unpacked, `data00.json` being train.py's validation
  split). `tools/tinystories_ref.py` lifts what needs Python's own
  functions from `tinystories.py` (`json.load`, `str.strip`, the windows
  `random.Random (42)` picks), stdlib only, so run it with `python -I`;
  `llamada_train` does the rest. Stories are encoded with `run.c`'s
  `encode()`, not sentencepiece (the user's choice), checked byte for
  byte against `ref_dump pretokenize` (piece `stories`); the evaluation
  against `model.py` (piece `validation`). Training shards are prepared
  in `train.py`'s order (data26, data24, data20, ...: each shard's length
  sets how many draws the next shuffle takes, so a list needs every shard
  before the ones it reaches), and each new one is compared once, whole,
  with `ref_dump pretokenize` (32 processes on slices of its stories),
  the user's choice: `scripts/prepare-shard.ps1 <name>` does both. Windows across shards name their shard ("shard
  data26.bin" lines) and take a folder in place of a shard (the user's
  choice); `Data.Read_Shards` puts the shards in one array of ids, gives
  each window's offset in it beside its start in its shard (which is
  what llamada prints), and holds each window to its own shard's end. The windows are checked
  against `tinystories.py`'s own `PretokDataset` (piece `windows`,
  `torch_ref.py pretok` importing it with stand-ins for the modules it
  doesn't use), not only against the lift.
- A run saves `train.py`'s two files into `out_dir`: `model.bin` in
  `run.c`'s format (`Engine.Write_Checkpoint`; the RoPE tables carried
  over from the file it started from, so a model saved untouched writes
  that file back) and `ckpt.bin`, llamada's own form of `ckpt.pt`
  (`Model.Saved_Magic`, a version, one count of iterations done that is
  also AdamW's step, `best_val_loss`, `model.bin`'s bytes, the moments).
  Change its layout only with a new `Saved_Version` (2 since
  `best_val_loss`; older ones are refused). Resuming goes on in the
  windows where `train.py` would replay them (the user's choice), so a
  resumed run must write one run's bytes (pieces `training` and `tf32`).
  `train` evaluates (`train.py`'s `estimate_loss`, on the trainer's own
  task activations, and its saves) only when given the validation shard
  and windows, and refuses the evaluation settings without them; `-save`
  stays beside `train.py`'s save points (both the user's choice). Each
  save decision the check relies on is pinned by the data, as clipping
  is: the validation loss rises at iteration 1 by more than twice the
  bound, by torch's account. C: is short of room: a check deletes the big
  files it makes once they compare equal.
- The long run is `scripts/long-run.ps1`, which holds its settings (the
  user's: 1,000 iterations of 512 windows from stories15M, the gentle
  restart, an evaluation of all 12,800 validation windows every 100, a
  save at each). `ckpt.bin` carries no settings, so the same line starts
  the run and resumes it; change them there, never on a resume's command
  line. It runs a release build copied to `C:\llamada-data\long-run`, so
  `bin/` keeps the development one (`prepare-shard.ps1` runs
  `bin\llamada_train.exe`: build release for it, development after).
  Its check is `-Report`, the bound fixed before the run (the user's
  choice): stories15M's and the run's `model.bin`'s losses on the 12,800
  windows with exact matmuls (stories15M's must be `val_losses.txt`'s
  bytes), paired window by window, the mean difference at most +0.005,
  then the `run.c` pieces on the new weights (`check.ps1 -Checkpoint`).
  `check.ps1` doesn't repeat the run (three hours); a new long run gets
  its bound, and a rehearsal stopped and resumed, before it starts.
- Tasks go through `Llamada.Parallel_For`: each item's result in its own
  place, combined in item order afterwards, each task with its own
  scratch (its own `Activations`), the weights shared read-only, so the
  output doesn't depend on `-j`. Where results are too big to keep one
  per item (a window's gradient is 57 MiB), each is added in item order
  as its turn comes, as `Llamada.Trainer` does; whatever waits for a
  turn must be released when another item fails. A check compares one
  task with several (two or three, so that items can finish out of
  order), bit for bit. An exception in a task is raised again by
  `Parallel_For`; a bare task would lose it.
- Code must pass Alire's development-profile style checks (lines up to 79
  columns, 3-space indent, `--  ` comments, no explicit `in` mode).
- For token-for-token identity with `run.c`: same loop order, same
  grouping of operations, `Real` (float32) accumulators like C's `float`,
  and math functions that round like C's. All math goes through
  `Llamada.Math`; add each new function to the `math` piece and compare
  it with libm bit for bit, with inputs fine enough to hit edge regions.
  If `Ada.Numerics` differs, import the C function there. So far `Cos` is
  imported (GNAT returns 1.0 below |x| ~3.45e-4); `Sqrt`, `Exp` (tested on
  [-32, 32) and [80, 128)), `**`, `Sin` and `Log` (tested on [1, 32768),
  the 256 floats either side of 1, and (0, 1)) match through
  `Ada.Numerics`.
  `Atof`/`To_Real` (C's double-to-float, but the largest float where C
  gives infinity) and `Quotient_Is_Finite` are there too, so infinities
  stay where validity checks are off. The optimizer's scalars are Python
  doubles in train.py and torch, so `Long_Pow`, `Long_Cos` and
  `Long_Sqrt` (C's `pow`, `cos`, `sqrt`, imported) are in `math` too.
- Where `run.c` relies on unspecified C library behaviour, call the same
  library function: `sample_topp`'s order of equal probabilities is
  whatever `qsort` leaves, so `Sample_Top_P` imports `qsort` with an Ada
  comparator of C convention.
- Infinities: development builds (`-gnatVa`) raise when an infinity
  crosses a function boundary; C carries it on. `Llamada.Math` and
  `Llamada.Diagnostics` have `pragma Validity_Checks (Off)`; kernels must
  not. When a C expression relies on an intermediate infinity (SwiGLU's
  sigmoid; softmax's `expf(x - max)` at a tiny sampling temperature),
  move that whole sub-expression into `Llamada.Math` with the same
  operations, so only a finite value reaches the kernel. Probe extreme
  inputs in both programs and both builds; where `run.c`'s behaviour is
  undefined, stop with a message, never an exception trace.
- When `run.c` does something inline in `forward()` (RoPE, attention,
  SwiGLU), `ref_dump.c` lifts those lines verbatim into a function, with
  a comment naming the run.c line numbers. Change only variable plumbing.
