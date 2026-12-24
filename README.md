# llamada

A Llama-style transformer engine in Ada: inference first, then training,
at the ~15M-parameter scale, on the CPU and on an NVIDIA GPU (through
its driver alone, nothing else to install). It starts as a port of
`run.c` from Andrej Karpathy's
[llama2.c](https://github.com/karpathy/llama2.c), whose list of ports
covers about 20 languages but not Ada.

The name is *llama* + *Ada*, and *llamada* is Spanish for "a call".

## Status

Milestone 1 is done: the checkpoint loader reads `stories15M.bin` and is
verified bit for bit against `run.c`'s own loader. Milestone 2 is done:
the full forward pass produces the same logits as `run.c`'s `forward()`,
bit for bit, at every position of a 256-token sequence, in development
and release builds. Milestone 3 is done: `llamada -t 0` prints the same
bytes as `run.c -t 0`, and exits the same way, over a set of command
lines. Milestone 4 is done: the BPE encoder matches `run.c`'s `encode()`
on every vocabulary piece and a set of hand-picked texts; sampling
(`-t`, `-p`, `-s`) matches `run.c`'s random numbers, `sample_mult` and
`sample_topp` bit for bit, ties included; and `llamada` prints the same
bytes as `run.c` for greedy and seeded runs, with or without a prompt
(for non-ASCII prompts, `run.c` running with a UTF-8 code page; see
"Things that bite"). Milestone 5 is done: the kernels are generic
over their index types, and `Llamada.Shapes` gives each dimension of a
model its own index type, so a kernel call with the wrong shapes is a
compile error. `llamada` now runs on those types: it reads the header,
instantiates `Shapes` and a typed `Llamada.Engine` (weights, run state,
`Forward`), and a wrong-shaped statement in `Forward` doesn't compile (the
`shapes` check tries 13). The kernels are proved in SPARK: GNATprove
proves every index, range, overflow, division and initialization check
in them, for the engine's typed instances with any `Config` that
`Read_Config` accepts (the `prove` check), with 233 float overflow checks
justified rather than proved (92 when milestone 5 ended; the training
kernels since have added theirs). And the speed experiment: Ada's run-time
checks cost about a third of the speed (the release build runs at 0.64
of `run.c`'s), nearly all of it in the kernels, and with the checks of
the proved kernels suppressed, the rest kept, `llamada` runs as fast as
`run.c` (see "Speed").

Milestone 6, training, is done, from the released stories15M rather
than from scratch (see "Milestones" for why): `Llamada.Training` runs a
whole sequence through the model layer by layer, keeping every activation
the backward pass will need, and gives `run.c`'s logits bit for bit (the
`sequence` check). Its loss is `model.py`'s cross-entropy, checked against
llama2.c's own PyTorch model run on the same weights and tokens (the
`loss` check). Every kernel of the backward pass is written: the loss,
RMS norm, matmul (input and weight gradients), SwiGLU, RoPE and
attention, each checked against PyTorch's autograd in float64 within a
bound derived from its float32 rounding (the `backward` check), and
proved in SPARK with the rest. `Llamada.Training.Backward` puts them
together: the gradient of the mean loss with respect to every weight,
within 3e-6 of `model.py`'s float64 autograd for every tensor of every
layer (the `gradients` check), ten times closer than PyTorch's own
float32. And `train.py`'s optimizer step, its learning-rate schedule,
gradient clipping and AdamW, comes within per-element bounds of
`torch.optim.AdamW` and `clip_grad_norm_` in float64 (the `optimizer`
check). And the data: `llamada_train` pretokenizes TinyStories'
validation shard with `run.c`'s encoder, matching `run.c`'s `encode()`
byte for byte (the `stories` check, on 312 stories; once, on all
100,000), and gives stories15M a validation loss of 1.0718 (standard
error 0.0022) over the 12,800 windows `train.py` evaluates, against the
1.072 published with it. Its window losses are within 2e-4 of
`model.py`'s (the `validation` check, on 8 windows; once, on the first
batch of 128 of those 12,800). And the backward pass is faster: its
input gradients read the weights in memory order and give the same
bits, and a window's forward and backward passes take 0.61 of the
time they took (see "Speed"). And `llamada_train train` runs
`train.py`'s training loop, an iteration at a time: the gradient of a
batch of windows (its micro-steps, the loss divided by
`gradient_accumulation_steps`) in tasks, added in window order so the
result is the same bits for any number of tasks, then clipping, the rate
and the AdamW step, with `train.py`'s settings and its command line;
two iterations are within bounds of `model.py` and torch in float64 (the
`training` check). And the training step runs on the GPU: llamada drives
the laptop's RTX 4080 through NVIDIA's CUDA driver (`nvcuda.dll`, loaded
at run time, nothing to install) with kernels written in PTX, the whole
step there, its activations kept on the device, each kernel computing
what the CPU's computes in the same order with the same roundings, down
to an `exp` that is this CPU's `expf` on every float. So `Training`'s
forward pass on the GPU gives `run.c`'s bits, and `llamada_train eval
--device=cuda` and `train --device=cuda` print and write the CPU's bytes
(the `gpu` check, with `-matmul exact`). By default, though, the
matmuls run on the tensor cores in 3xTF32: each float split into two
TF32s, three of their products added 8 terms at a time, each 8 added
to the running sum in float, to nearest. That is about float's accuracy
but not its bits: every element within a bound derived for it, and
whole passes within the CPU's own tolerances of float64 (the `tf32`
check). One iteration of `train.py`'s 512 windows then took 6.6 seconds,
against 66 with the exact kernels and 607 on the CPU (each run once).
And a run can be saved and resumed: `-save` writes `train.py`'s two
files into `out_dir`, `model.bin` in `run.c`'s format (which `run.c`
reads, printing what `llamada` prints from it) and `ckpt.bin`, llamada's
form of `ckpt.pt` (the iterations done, `best_val_loss`, the weights and
AdamW's moments); `--init_from=resume` goes on from it, and a run stopped
and resumed writes what one run writes, byte for byte, on the CPU and on
the tensor cores (the `training` and `tf32` checks). And, given the
validation shard, a run evaluates as `train.py` does: `estimate_loss`
every `eval_interval` iterations, within 2e-4 of `model.py`'s in float64
(it comes within 1e-7, and 1.7e-7 on the tensor cores), saving where
`train.py` saves. And training reads on past `data26`, its first shard,
into the next, as `train.py` does: a folder of shards, its windows those
`tinystories.py`'s own `PretokDataset` yields, byte for byte, across
shards and passes over them (the `windows` check); `data24`, the second,
is prepared, and gives `run.c`'s `encode()`'s bytes. And the long run:
from stories15M, 1,000 iterations of `train.py`'s 512 windows on the
tensor cores, over seven shards (each checked against `run.c`'s
`encode()`), with the user's gentle restart (AdamW's moments at zero, a
short warmup to 5e-5, cosine down to 0). The validation loss rose by
0.011 while the rate was high and came most of the way back as it
annealed: over the 12,800 validation windows, with exact matmuls and
window by window, the trained model's loss is 0.0031 above stories15M's
(standard error 0.00005), within the +0.005 fixed before the run, and
`run.c` and `llamada` print the same bytes from the trained weights (see
"The long run").

Milestone 7, `run.c`'s chat mode with the model on the GPU, is done.
Its first piece runs `run.c`'s `forward()` on the GPU a position at a
time, as generation does: `Llamada.Device_Engine` copies the weights to
the device once and keeps the KV cache there, computes each position's
key and value straight into their cache rows, as `run.c` does, through
views of device memory (`GPU.Rows_Of`), and attends from that position
over the rows before it; only the logits come back to the host. They are
`run.c`'s at all 256 positions, bit for bit, on stories15M and on an
untied copy whose classifier is not the embedding (the `gpu` check). And
`llamada` now runs its model there by default, where there is a GPU (the
user's choice), and prints the same bytes as `run.c`: every command line
of the `text` check runs on the GPU and again with `--device=cpu`, its
own flag, which keeps the model on the CPU. On the GPU it says so on
stderr, which lets the check see which device the default picked; with
no GPU it runs on the CPU, and `--device=cuda` refuses. And `llamada -m
chat` runs `run.c`'s `chat()`, ported statement for statement: the
system and user prompts from `-y` and `-i` or from standard input,
through C's own `fgets` (511 bytes a read, CRLF and Ctrl-Z as the C
runtime reads them), rendered into Llama 2's `[INST]` schema, a sample
at every step, the prompt's included, and a turn ended by EOS. On 17
conversations piped into both programs, it prints `run.c`'s bytes, on
the GPU and on the CPU (the `text` check), the second user turn
included: stories15M never picks EOS on its own, so a seed found by
running `run.c` at temperature 1e30, where every token is equally
likely, draws it. Where `run.c`'s behaviour is undefined (the input
ending before the first prompt it reads, `-i` or `-y` past its 512-byte
buffers), `llamada` stops with a message.

```text
> bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
Once upon a time, there was a little girl named Lily. She loved to play
outside in the sunshine. One day, she saw a big, red ball in the sky. ...
achieved tok/s: ...
```

```text
> .\scripts\check.ps1
OK   weights  42 lines match run.c bit for bit
OK   math     3469 lines match run.c bit for bit
OK   kernels  31842 lines match run.c bit for bit
OK   shapes   the engine compiles; all 37 wrong statements are type errors on their own line
OK   prove    2048 checks: 1815 proved, 233 float overflow checks justified
OK   forward  16256 lines match run.c bit for bit
OK   sequence 32443 lines match run.c bit for bit
OK   loss     24594 lines within bounds of model.py: cross-entropy at 0.38 of its bound, logits within 2.9e-5, losses within 4.9e-5
OK   backward 146307 gradient values within bounds of float64 autograd (worst at 0.82 of its bound); the oracle's own checks at 0.50 of theirs
OK   gradients 168 gradient tensors within tolerance of float64 autograd (worst at 0.03 of it); the oracle's own checks at 0.29 of theirs; logits within 3.1e-5, mean losses within 8.4e-7
OK   optimizer 470 learning rates, norms and tensors within bounds of torch in float64 (worst at 0.76 of its bound); torch's own float32 AdamW at 0.73
OK   stories  312 stories, 65065 ids match run.c's encode() byte for byte, with 1 and 8 tasks
OK   windows  400 windows over 132 readings of 49 shards (past two passes) read as tinystories.py's own PretokDataset yields them, byte for byte; a list made from data26 alone the start of one made from the folder; a count past the shards there refused, and seven bad shard folders and files
OK   validation 8 window losses and their mean within 1.2e-5 of model.py's; one task gives the same bits as eight
OK   training 625 losses, gradients, norms, rates, steps and evaluations of two iterations within bounds of model.py and torch in float64 (worst at 0.87 of its bound); the step moved the gradient 9.1e-1; one task gives the same bits as three; evaluated and saved where train.py does (always_save_checkpoint, an improvement, an equal loss, eval_interval, eval_only, at iteration 0 only); saved and resumed, the same bits as one run, model.bin the trained weights in run.c's format (run.c prints what llamada does from it), a model saved untouched its own file (tied and untied), and twelve bad starts refused
OK   generate 598 lines match run.c bit for bit
OK   sample   77 lines match run.c bit for bit
OK   decode   32000 lines match run.c bit for bit
OK   encode   32094 lines match run.c bit for bit
OK   text     146 runs give run.c's bytes and exit code: 67 command lines, each on the GPU (the default) and with --device=cpu, 3 also with --device=cuda; --device=cpu last and between pairs; an unknown device a usage error in both; with no GPU visible, the default on the CPU and --device=cuda refused; 17 of the lines chat with standard input, and 4 refusals where run.c is undefined
OK   gpu      81991 lines match run.c bit for bit (matmuls; the training step's forward pass, all on the GPU; forward () a position at a time, tied and untied); 18345 lines of the other kernels match the CPU's; exp matches expf on all 4278190082 floats; eval on the GPU gives the CPU's bytes, with 1 and 3 tasks; with the whole step on the GPU, 52 gradient and training outputs are the CPU's bytes (2 models; 1 and 3 tasks)
OK   tf32     10990076 elements of 20 cases within their bounds (worst at 0.14 of it); on the tensor cores, 168 gradient tensors within the CPU's tolerances of float64 autograd (worst at 0.02), logits within 1.7e-5, mean losses within 2.5e-7; 611 training values within their bounds (worst at 0.80), one task the same bits as three, evaluated and saved where train.py does, saved and resumed the same bits as one run
```

The pieces run four at a time (`-Jobs`, 1 for one after another), each
a `check.ps1 -Piece` of its own with a scratch folder of its own, the
longest first; each piece's lines print as it ends, then each piece's
time. `-Piece` also takes a list (`-Piece gpu,tf32`). The release build
runs everything in about half an hour, nearly all of it `prove` (six and
a half minutes before the backward kernels, whose unbounded float checks
every prover has to fail before they count as justified); the
development build (`-Og`, every check on) takes longer, mostly in the
pieces that train on the CPU (`training`, and `gpu`'s references): there
a window takes about three minutes, against 17 s at `-O2` without
validity checks. Nine-tenths of that is `-gnatVa`'s validity checks:
without the checks on operators' operands (`-gnatVO`) a window took 98
s, without those on copies as well 44 s, while any one other kind alone
changed little (one window each, 10 December). One after another, the
development build's pieces' times added up to about 100 minutes, `prove`
included; four at a time they took 36 (11 December), `prove` the
longest and every other piece done before it: `training` 23 minutes,
`gpu` 17 (its CPU references now start at once, in the background),
`text` 7 (its cases now eight at a time). On this laptop the development build's `forward` dump
has taken anywhere from about 16 s to 60 s, from the same compiled
objects; the cause isn't known, so single timings mean little.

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
4. [x] Tokenizer and top-p sampling; seeded (`-s`) output identical
   - [x] The BPE encoder, and `-i` prompts at `-t 0` (both builds)
   - [x] Temperature and top-p sampling with `run.c`'s random numbers,
     seeded output byte-identical (both builds)
5. [x] Typed-index rewrite and SPARK-proven kernels
   - [x] Kernels generic over index types; `Llamada.Shapes` with one index
     type per dimension, wrong-shaped calls rejected at compile time
     (typed instances bit-identical, both builds)
   - [x] The model and `Forward` on typed shapes: `Llamada.Engine`, which
     `llamada` and the `forward` and `generate` dumps run on (both builds)
   - [x] SPARK proofs for the kernels: absence of run-time errors, float
     overflow justified
   - [x] The speed experiment: with checks, 0.64x of `run.c`'s speed;
     with the proved kernels' checks suppressed, the same speed as `run.c`
6. [x] Training, measured against stories15M's validation loss of 1.072.
   It starts from the released checkpoint: `train.py`'s defaults (128 ×
   256 × 4 tokens a step for 100,000 steps, about 13 billion tokens) would
   take about nine years on one CPU thread at today's speed. `ref/llama2.c`
   has no C training code, so what `run.c` computes stays bit for bit, and
   the rest (loss, gradients, the optimizer) is checked against llama2.c's
   own `model.py` (PyTorch) within a stated tolerance, and against
   finite differences. The laptop's GPU (an RTX 4080 Laptop) comes in for
   the long runs, checked against the CPU path.
   - [x] Forward over a whole sequence, keeping every activation
     (bit-identical to `run.c`, both builds)
   - [x] The loss: `model.py`'s cross-entropy, within bounds of `model.py`
     and of its exact value (both builds)
   - [x] Backward kernels for the loss, RMS norm and matmul, within
     derived bounds of float64 autograd (both builds), proved in SPARK
   - [x] Backward kernels for SwiGLU, RoPE and attention, the same way
   - [x] The whole backward pass: every weight's gradient within 1e-4 of
     `model.py`'s float64 autograd, per tensor and layer (both builds)
   - [x] The optimizer step: `train.py`'s schedule, clipping and AdamW,
     within per-element bounds of torch in float64 (both builds)
   - [x] TinyStories' validation shard, pretokenized with `run.c`'s
     encoder (byte for byte), and `train.py`'s validation loss on it:
     stories15M at 1.0718, standard error 0.0022 (published: 1.072)
   - [x] A faster backward pass: `Matmul_Backward_Input` reads the
     weights in memory order, the same bits in both builds; a window in
     0.61 of the time
   - [x] `train.py`'s training loop: `llamada_train train`, its iterations
     within bounds of `model.py` and torch in float64, the same bits with
     any number of tasks (both builds)
   - [x] The GPU, first piece: the CUDA driver API from Ada (`nvcuda.dll`
     loaded at run time) and a PTX matmul, bit-identical to `run.c`'s
     (both builds; skipped without a GPU)
   - [x] The GPU, second piece: `Training`'s forward pass with each
     layer's matmuls on the GPU for every position at once, the weights
     kept there, bit-identical to `run.c`; `eval --device=cuda`
     (both builds)
   - [x] The GPU, third piece: the backward pass's matmuls on the GPU,
     each task with its own stream and scratch on the device, the
     windows' gradients added there in window order; every backward
     kernel the CPU's bits, and `train --device=cuda` the CPU run's bytes
     (both builds)
   - [x] The GPU, fourth piece: the whole training step on the GPU, the
     activations kept there: the norms, RoPE, attention, SwiGLU, the loss
     and their backward kernels, each the CPU's bits, through one `exp`
     that is this CPU's `expf` on every float; the forward pass `run.c`'s
     bits, and `train --device=cuda` the CPU run's bytes (both builds)
   - [x] The GPU, fifth piece: the matmuls on the tensor cores (3xTF32,
     `mma.sync` in PTX), `llamada_train`'s default: every element within
     a bound derived for it, whole passes within the CPU's tolerances of
     float64, an iteration ten times faster; `-matmul exact` keeps the
     CPU's bytes (both builds)
   - [x] Checkpoints: `-save` writes `model.bin` in `run.c`'s format (a
     model saved untouched gives its own file back, byte for byte) and
     `ckpt.bin`, the weights, AdamW's moments and the iterations done;
     `--init_from=resume` goes on from it, a resumed run the same bits as
     one run (both builds; on the CPU and the tensor cores)
   - [x] Evaluation during a run: `train.py`'s `estimate_loss` on both
     splits every `eval_interval` iterations, within bounds of `model.py`
     in float64, and its saves (`always_save_checkpoint`, `eval_only`,
     `best_val_loss` carried through `ckpt.bin`), when given the
     validation shard (both builds; on the CPU and the tensor cores, and
     the GPU's bytes the CPU's)
   - [x] Data past `data26`: a folder of shards (`tinystories_ref.py
     train-windows` on a folder names each shard before its windows),
     read as `tinystories.py`'s own `PretokDataset` yields it across
     shards and passes; `data24` prepared and checked against `run.c`'s
     `encode()`, byte for byte
   - [x] The long run: 1,000 iterations from stories15M on the tensor
     cores, over seven shards (`data20`, `data12`, `data05`, `data45` and
     `data27` prepared and checked against `run.c`'s `encode()`), with the
     gentle restart; the validation loss 0.0031 above stories15M's, window
     by window with exact matmuls, within the +0.005 fixed before it; the
     trained weights give `run.c`'s bytes in `llamada`
     (`scripts/long-run.ps1`)
7. [x] Chat mode (`run.c`'s `chat()`), the model on the GPU: each
   token's forward pass there, `run.c`'s bits; reading the input, the
   tokenizer, sampling and printing stay on the host (top-p's order of
   equal probabilities is C's `qsort`'s). Both the user's choice, as is
   the GPU by default where there is one.
   - [x] `run.c`'s `forward()` on the GPU, a position at a time:
     `Llamada.Device_Engine`, the KV cache kept on the device; every
     position's logits bit-identical to `run.c`'s, tied and untied (both
     builds)
   - [x] `llamada` on the GPU by default, `--device=cpu` for the CPU,
     the `text` piece's command lines on both (both builds)
   - [x] Chat mode: `run.c`'s `chat()`, its turns read from standard
     input, byte for byte against `run.c`, on both devices (both builds)

## How it is checked

- **Correctness.** Greedy decoding or seeded sampling must produce the same
  tokens as `run.c` built with `-O3` (never `-Ofast`, whose fast-math
  reorders float arithmetic).
- **Piece by piece.** `tools/ref_dump.c` runs `run.c`'s own functions and
  `bin/llamada_dump` runs the Ada port, with the same subcommand per piece
  (`weights`, `math`, `kernels`, `forward`, `sequence`, `generate`,
  `sample`, `decode`, `encode`) and the same output: exact bit patterns.
  Each kernel is fed from the weights
  rather than another kernel's output, so a failure names the kernel at
  fault. `kernels` also runs every kernel through `Llamada.Shapes`'
  typed instances, for this checkpoint and for a grouped-query shape of
  it, at the last position and through the last head, with every index
  check on in development builds. `forward` runs a fixed 256-token sequence
  through `run.c`'s real `forward()` and prints, per position, the argmax
  and an order-sensitive hash of all 32,000 logits (every logit for
  positions 0, 1, 2 and 255). `sequence` runs `Llamada.Training`'s
  forward pass over that sequence, then a 37-token one through the same
  storage; for each, it hashes every activation kept, per layer in the
  order they are computed (the attention weights only at positions 0 .. T
  of each head), then prints `forward`'s lines for the logits. `run.c`
  keeps none of these, so `ref_dump.c` lifts `forward()` with a call
  after each step that records it, and stops unless the lifted copy's
  logits equal the real `forward()`'s at every position. `generate` runs
  greedy and seeded sampled generation; for an empty prompt the C side
  calls `run.c`'s real
  `generate()`, with a stand-in tokenizer whose "pieces" are the token
  ids, so it prints ids instead of text. Prompts given as ids use
  `generate()`'s loop lifted verbatim, since `encode()` would mangle the
  stand-in vocabulary; one sampled prompt shows no coin is drawn while
  the prompt is forced. `sample` runs `run.c`'s `random_u32` and
  `random_f32` from five seeds; `sample_mult` and `sample_topp` on
  softmaxed embedding columns, with 16 random coins and 5 exact ones, and
  the hash of the `probindex` buffer each top-p leaves (its candidates in
  sorted order); `sample()` itself for eight temperature, top-p and seed
  settings, with the hash of the probabilities it leaves in the logits;
  and hand-built distributions: ties of 4 to 50 equal probabilities, and
  boundaries made exact with powers of two (a probability equal to the
  cutoff, a running sum equal to top-p, coins equal to running sums,
  sums short of 1); and `sample()` at temperature 2^-127, where the
  negative logits divided by it overflow and the largest does not.
  `decode` runs `run.c`'s real `decode()` on all 32,000 tokens, after BOS
  and not, with whether `safe_printf()` would print the result. `encode`
  runs `run.c`'s real `encode()` on every vocabulary piece as text; on
  hand-picked texts (runs of one letter or of spaces, where equal scores
  make the leftmost merge matter; tabs and newlines, which fall back to
  byte tokens; the special tokens' text; UTF-8 of one to four bytes;
  Latin-1; broken UTF-8), the first two with every combination of BOS and
  EOS; on long texts (a sentence repeated, 20 consecutive pieces glued);
  and on a 12-piece vocabulary built by hand for what `tokenizer.bin`
  never does (BOS merging with the next token, a pair scoring exactly the
  starting best of -1e10, a would-be merge with EOS, an outright tie).
  `scripts/check.ps1` compares them line by line.
- **Against `model.py`.** What `run.c` doesn't compute, from the loss on,
  is checked against llama2.c's own PyTorch model, within bounds fixed in
  `check.ps1` before the first comparison, with the reasoning beside them.
  `tools/torch_ref.py` loads the checkpoint into `ref/llama2.c/model.py`
  (every float of the file used, every tensor's shape checked, one thread,
  float32), and `bin/llamada_dump` prints the same lines. The `loss`
  piece has two parts. First the cross-entropy function itself, on rows
  of the token embedding at three scales (nearly flat to sharply peaked)
  and hand-built rows (all equal, one value 100 above the rest, a tie for
  the largest), against the first, last and middle index and those of the
  smallest and largest value: each must be within 2^-24 (4 + 3 ln n + 3
  |loss|) of the exact value, computed in float64 from the same inputs,
  about 4e-6 for a loss of 10 over 32,000 values. Then whole sequences
  from `tests/loss/sequences.txt`, one file of token ids both sides read:
  `forward`'s 257 tokens, an original short story as `run.c`'s `encode()`
  gives it (made once by a program not kept in the repository; the file
  carries the text), and the story's first 38 tokens, a window shorter
  than the context. `model.py`'s logits at the first and last
  position must be within 1e-3 of ours (which are `run.c`'s), so its
  loader is checked before its losses count; then its loss at every
  position, and their mean, within 2e-4. The story's mean loss is 1.4956.
  The `backward` piece checks each backward kernel on its own, fed from
  the weights: `Matmul_Backward_Input` (W'g, for all five weight shapes
  and a `Natural` instance on offset bounds), `Matmul_Backward_Weights`
  (two gradients accumulated into a copy of the weights; whole rows, the
  first and last among them), `RMS_Norm_Backward` (two gradients through
  one norm, accumulating its weight gradient; activations scaled down to
  where the norm's epsilon matters) and `Cross_Entropy_Backward` (the
  loss piece's scales, a tie, a single logit). The exact values come
  from PyTorch's autograd in float64, through `model.py`'s operations, on
  the same float32 inputs, so ours is compared with the true derivative
  rather than with another float32 rounding of it. Each element must be
  within γ_k × magnitude + 2^-147: Higham's first-order bound, with k
  the rounding steps that element's float32 arithmetic takes (2 for an
  input gradient, summed in float64 and rounded once; 3 for a weight
  accumulated twice; 4n + 23 for RMS norm's dx; each derived beside its
  kernel in `torch_ref.py`). The oracle is checked too: float64 central differences
  at a few elements of every case must agree with its autograd, and
  `model.py`'s own float32 `RMSNorm` with the float64 formula it uses.
  `SwiGLU_Backward` runs on gates from the embedding at two scales and on
  gates picked out to ±1000, past where `expf (-x)` overflows (the bound
  adds σ's absolute error there, 2^-126). `Rope_Backward` turns each pair
  back by `run.c`'s own angle: Python can't compute `powf`, `cosf` and
  `sinf` bit for bit, so `ref_dump rope_coefficients` prints the cosines
  and sines `run.c` uses (its lifted `rope ()` turning pairs (1, 0)), and
  the oracle reads them. `model.py`'s rotation lines give the same
  gradient (run in float64: its `apply_rotary_emb` first casts to
  float32), and its own cosines and sines come within 2^-22 (1 + angle)
  of `run.c`'s. `Attention_Backward` takes the weights `Attention` left
  as an input, so the dump builds them with float operations numpy
  repeats exactly (squares of embedding values plus 1/64, over their
  running sum, and 1000 past the position, where a kernel must not
  read); the exact gradients come from the backward formula in float64,
  and that formula is checked against autograd through `model.py`'s
  attention lines (its path without flash, `repeat_kv` included) to
  within 2^-40. Three calls accumulate into one pair of key and value
  gradients (the last position, the eighth, and the first, where the only
  weight is 1 and the query's gradient is exactly 0), and a `Natural`
  case has two query heads to each key/value head, with a row past the
  position that must stay as it was.
- **The whole backward pass, against `model.py`.** The `gradients` piece
  runs `Training`'s forward, loss and backward passes over each sequence
  of `tests/loss/sequences.txt` in turn, adding into one set of gradients
  as PyTorch's `.grad` does without `zero_grad`, and writes every
  gradient, float32 in the checkpoint's order, after each sequence.
  `torch_ref.py` runs `model.py` on the same weights and tokens three
  ways. In float64, made to compute llamada's forward (`run.c`'s RoPE
  cosines and sines and its `1e-5f`, and its two casts to float32 taken
  out), it gives the exact gradients; in float32, PyTorch's own; and in
  float64 as it is, a check that the changes took. Every tensor of every
  layer, after every sequence, must be within 1e-4 of the exact one in
  relative L2 norm, and its largest element's error within 1e-3 of its
  largest element: both fixed before the first comparison. PyTorch's
  float32 must meet them too, and float64 finite differences at each
  tensor's largest gradient must agree with the exact run's autograd.
  llamada's logits (`run.c`'s) must be within 1e-4 of the exact run's,
  and its mean losses within 1e-5.
- **The optimizer step, against torch.** The `optimizer` piece runs
  `train.py`'s step: its learning-rate schedule (at both ends of the
  warmup and of the decay, past it, and with a non-zero `min_lr`, each
  within 4 ulps of `train.py`'s own `get_lr`), clipping at norm 1.0 (the
  three sequences' gradient, norm 269) and an AdamW step at iteration 0,
  where the learning rate is 0 and only the moments move; then another
  gradient clipped at 1000, which it doesn't reach, and a step at
  iteration 1500. Every gradient before and after clipping, and the
  parameters and both moments after each step, are written out, and
  `torch_ref.py` takes the exact values from torch itself in float64:
  `clip_grad_norm_`, and `torch.optim.AdamW` as `model.py`'s
  `configure_optimizers` builds it, so `model.py` decides what decays.
  Each step starts from llamada's own state, so a failure names its step.
  Every element must be within γ_k times a magnitude, with k counted
  along each value's path (4 for the moments, 2 for a clipped gradient;
  for a parameter, 3 over its decayed self and 14 over the update, kept
  apart so the update's error can't hide behind the parameter). torch's
  own float32 AdamW must meet the same bounds. The clipping norms, summed
  in double a row at a time, must be within 1e-12 of torch's. The piece
  passes on stories15M and on its untied copy, whose classifier is
  stepped and counted in the norm apart from the embedding.
- **A faster kernel, against the one it replaced.** `Matmul_Backward_Input`
  now reads the weights a row at a time (see "Speed"), adding each
  element's terms in the same order with the same operations, so it
  should give the same bits as before, and it does: once, the
  `backward`, `gradients` and `optimizer` dumps of the new kernel gave
  the previous commit's bytes, every line and every gradient, moment
  and parameter file, on stories15M and on its untied copy, in
  development and release builds. And `speed.ps1 -Baseline` builds the
  previous commit beside the new code: every timed run of its
  `backward` workload must write the baseline's gradients byte for byte.
- **The training data, against run.c.** The `stories` piece encodes 312
  stories of TinyStories' validation shard with `run.c`'s own `encode()`
  (`ref_dump pretokenize`) and with `llamada_train pretokenize`, with one
  task and with eight, and the three shards must hold the same bytes. The
  stories: the first 300, then the first story with each character the
  shard holds beyond printable ASCII and newline (curly quotes, dashes, a
  tab, é, ñ, an ellipsis, a no-break space), the two that are empty once
  stripped, the longest (4,251 bytes) and the last. Once, the whole
  shard: 100,000 stories, 20,658,981 ids, the same bytes from both. And
  once for each training shard prepared past `data26` (`data24` so far),
  the whole shard, `run.c`'s `encode()` run as 32 processes on slices of
  the stories: the same bytes.
- **The windows, against tinystories.py's own PretokDataset.** The
  `windows` piece writes 50 small shards of random ids (`data00` to
  `data49`, shard k with 1 + k mod 5 windows and 37k mod 256 ids left
  over, so every count of each comes up), lists the first 400 windows of
  `train.py`'s training split with `tinystories_ref.py train-windows` on
  the folder (132 readings of a shard: past two passes over the 49), and
  `llamada_train windows` must print every window's 257 ids, byte for
  byte, as `tinystories.py`'s own `PretokDataset` yields them
  (`torch_ref.py pretok` imports it, with stand-ins for `requests`,
  `tqdm` and `sentencepiece`, which it imports but doesn't use). That
  holds the lift (the names shuffled, each shard's windows from the same
  `random.Random(42)` in turn, the next pass's names shuffled again in
  place, the last partial batch dropped, `data00` left to validation) and
  llamada's reading (each shard in its place in one array of ids, each
  window within its own shard) to `train.py`'s own. The list made from
  `data26.bin` alone (as the other pieces make theirs) must be the
  folder's list's first shard, so a list made from more shards goes on
  from one made from fewer. `tinystories_ref.py` must refuse a count that
  reads on into a shard that isn't there, naming it, and `llamada_train`
  seven bad inputs, each with its own line: a file that names shards
  given a shard, one that names none given a folder, a named shard that
  isn't there, one not a whole number of ids, a window that runs past its
  shard (into the next, in the one array), windows before the first
  "shard" line, and, in a list of one shard's windows (the form every
  other piece uses), a window one id past it. Once, on the real folder
  (`data24` and `data26`): the list made from it starts with the 512
  windows of `train_windows.txt` made from `data26.bin` alone;
  `llamada_train windows` reads the three windows either side of the
  step from `data26` into `data24` as the shards hold them; and `eval` on
  the folder gives those six windows the losses, bit for bit, that it
  gives them from two lists of one shard each, printing each window's
  start in its shard, as the list has it.
- **The evaluation, against model.py.** The `validation` piece
  pretokenizes those stories, lists the first 8 windows `train.py`'s
  validation batches would read from them (`tinystories_ref.py`, with
  Python's own `random`), and runs `llamada_train eval` on them with
  eight tasks, and `torch_ref.py validation`, which cuts each window as
  `tinystories.py` does and takes `model.py`'s loss. Each window's loss
  and their mean must be within 2e-4 of `model.py`'s, the `loss` piece's
  bound, fixed before the first comparison. Meanwhile the first two
  windows run again with one task, the second on the activations the
  first left, and must give the same lines bit for bit.
- **The training loop, against model.py and torch.** The `training`
  piece runs `llamada_train train` on windows of those stories, as
  `train.py`'s training batches would read them from its first training
  shard (`tinystories_ref.py train-windows` on a folder holding them as
  `data26.bin`, so every run in the piece reads a folder of shards, as
  the long runs do): two iterations of two
  micro-steps of two windows, at `train.py`'s rate of 5e-4 with no warmup
  (5e-4, then 2.5e-4: neither 0, so the second gradient is taken where
  the first step moved the weights), and `grad_clip` 12.0, between the
  two iterations' norms (8.4 and 19.8, read from llamada alone before any
  comparison), so one clips and one doesn't. With `-dump` it writes each
  window's loss, each iteration's rate and norm, and every gradient
  (before and after clipping), weight and moment. `torch_ref.py
  training` takes each iteration from llamada's own state before it:
  `train.py`'s micro-steps on `model.py` in float64 (`model(X, Y)`, the
  loss divided by `gradient_accumulation_steps`, `backward()`, as
  `gradients` patches it) give the exact gradient and losses; torch's
  `clip_grad_norm_` and AdamW in float64, on llamada's own gradient, the
  clipping and the step; `train.py`'s `get_lr`, the rate. Its settings
  come from the same `--key=value` arguments, read as `train.py`'s
  `configurator.py` reads them. Bounds, fixed before the first
  comparison: each window's loss within 2e-4 (`validation`'s); each
  gradient tensor within `gradients`' tolerances (each window's gradient
  is `Backward`'s; the four are added in float32); the norm within 1e-4;
  clipping, the rate and AdamW as `optimizer` bounds them; iteration 0
  unclipped and 1 clipped, by llamada's account and torch's; and the
  exact gradient at iteration 1 at least 1e-2 from the same windows' at
  the checkpoint's weights (it is 0.91), so a step not taken would show.
  Meanwhile the first iteration runs again with one task, and must write
  the same files and lines, byte for byte, as with three: the windows'
  gradients are added in window order, each as its turn comes, so the
  sum doesn't depend on which task finished first. The piece passes on
  stories15M and, once, on an untied copy whose classifier is a copy of
  the embedding (634 comparisons, the classifier's among them, with
  the saving, resuming and evaluating below).
- **Saving and resuming.** The `training` piece's one-task run, given
  no validation data, also saves (`-save`) after its iteration. Its
  `model.bin` must be the checkpoint's header and RoPE tables with that
  iteration's weights (`iter0.p.bin`) in their places; `run.c` skips the
  tables, so only this comparison sees them. Its `ckpt.bin` must be the
  count 1, `best_val_loss` 1e9 (`train.py`'s before an evaluation), those
  bytes and the moments (`iter0.m.bin`, `.v.bin`). `run.c` must print
  from that `model.bin` what `llamada` prints. A run resumed from it
  (`--init_from=resume`) for one iteration must write iteration 1's
  gradients, weights, moments and lines as the run of two did, byte for
  byte, and save over the files it resumed from: its `model.bin` with
  iteration 1's weights and the tables carried through `ckpt.bin`, its
  `ckpt.bin` the count 2, iteration 1's val loss, those weights and
  iteration 1's moments, and no `.tmp` file left. The `tf32` piece does
  the same on the tensor cores. Then a model saved untouched (`-iters 0
  -save`) must write back the file it came from, tied and untied, its
  `ckpt.bin` the count 0, those bytes and zero moments. And twelve starts
  must each be refused with its own line of `llamada_train`'s, the run's
  settings otherwise valid: no `ckpt.bin`, a truncated one, `run.c`'s
  checkpoint as one, one of version 1 (no `best_val_loss`), one whose
  `best_val_loss` is a NaN and one whose is infinite (either would end in
  a trace in a development build), one with a second moment below 0
  (AdamW takes their square roots, and a trace would follow), `--init_from=scratch`, a
  checkpoint given with `--init_from=resume`, an evaluation setting
  without validation data, and training or validation windows fewer than
  an evaluation reads.
- **Evaluating during a run.** The same piece gives the run of two five
  validation windows `tinystories_ref.py windows` picks from its shard,
  and evaluates at both iterations (two batches of two windows of each
  split) with `always_save_checkpoint`. `torch_ref.py training` runs
  `train.py`'s `estimate_loss` on `model.py` in float64 at llamada's
  weights before each iteration's step, and each loss must be within
  2e-4 of it (the bound of the window losses it is a mean of; they come
  within 1e-7), each "step" line what Python's format prints from them,
  the run evaluating and saving where `train.py` would (never at
  iteration 0). The validation loss must rise at iteration 1 (step 0's
  rate, 5e-4, overfits the windows it reads: 1.231 to 1.729), by more
  than twice the bound, so that llamada's comparison can't go the other way,
  the save at 1 is `always_save_checkpoint`'s (`best_val_loss` then the
  worse loss, as `train.py` sets it), and an evaluation of stale weights
  would show. That save must be the count 1, iteration 1's val loss,
  iteration 0's weights and moments. A run with `eval_only`, one task,
  must print iteration 0's evaluation as the two-task run did, and
  nothing more, and save (`-save`) the checkpoint untouched with that val
  loss. Three runs resumed at once for iteration 1: the one above, from
  the one-task run's save (`best_val_loss` 1e9, so its evaluation
  improves on it and saves without `always_save_checkpoint`; its lines
  from "step 1" on as the run of two's); one from the run of two's save,
  without `always_save_checkpoint`, which meets the val loss it saved and
  must not save (only "<" improves, and `best_val_loss` must come back
  from `ckpt.bin`); and one from the same save with `eval_interval` 2
  and `eval_only`, which must not evaluate, and must train (`train.py`
  reads `eval_only` only at iteration 0). In the `gpu` piece, both
  models' training runs evaluate at both iterations, the second after
  the device's weights are refreshed, and the GPU's must print the CPU's
  lines.
- **The GPU, against run.c.** The `gpu` piece runs `Llamada.GPU`'s matmul
  on the `kernels` piece's matmul cases (both tokens' embedding rows
  through every weight shape, the attention norm's output into Wq, Wq on
  slices that don't start at 0, W2 on its own row 0) and on two built
  ones real weights don't give: "fused", a sum whose bits an fma would
  change (w1 x1 = 1 + 2^-11 + 2^-24 rounds, a tie to even, to
  1 + 2^-11, which the running sum -(1 + 2^-11) cancels: 0, where an fma
  gives 2^-24), and "subnormal", 288 exact products below float's
  smallest normal whose sum crosses into the normal range. `ref_dump gpu`
  runs `run.c`'s own `matmul` on the same cases, and every line must
  match, bit for bit: one GPU thread a row adds the products in `run.c`'s
  order, each rounded on its own (PTX's `mul.rn` and `add.rn`). Then
  llamada's CPU matmul runs again on every case with the GPU open, and
  must match too. Then `Training`'s forward pass on the GPU
  (`llamada_dump gpu_sequence`), every step there, the activations kept
  on the device: the matmuls run for every position at once, one launch
  a weight, their blocks 64 positions each so that the 256-position
  sequence takes four and the 37-position one a part of one; the norms,
  RoPE, attention, SwiGLU and the residual adds each in one launch too;
  and every activation's hash and the logits, copied back, must be
  `ref_dump sequence`'s, bit for bit. Then `run.c`'s `forward()` a
  position at a time on the GPU (`llamada_dump gpu_forward`, through
  `Llamada.Device_Engine`): the `forward` piece's 256 positions, each
  one token's pass with the KV cache kept on the device and its logits
  copied back, must be `ref_dump forward`'s, bit for bit, on stories15M
  and on an untied copy the piece makes, whose classifier is the
  embedding's rows in reverse order (a copy with the embedding's own
  values would hide the embedding read in the classifier's place). Each
  of six mutations fails it: the first position left out of either
  attention kernel, views that ignore their first row, RoPE reading its
  table's row 0, the key and value caches swapped, and the embedding as
  the classifier, which only the untied copy shows (`check.ps1` itself
  fails on that one); `gpu_sequence`, whose passes start at position 0
  and don't go through `Device_Engine`, passes all six. The
  rest of the step's kernels (`llamada_dump gpu_step`) are each compared
  with the CPU's computation of the same in the same run, bit for bit:
  RMS norm, RoPE (on all 256 positions, and backward), attention (37
  positions, all 256, and with key/value heads shared by two query
  heads, which stories15M doesn't have), the kernels as `Device_Engine`
  runs a later position on its own (attention from the last position,
  from three in the middle, and with shared heads from the last; RoPE
  and a matmul writing through a view of one cache row, the last and
  another, every row of the cache shown, so that a write into the wrong
  row shows), the residual add, SwiGLU (with built inputs past +-89,
  where `exp` overflows), the loss (on logits from the weights, and
  built rows: a largest value tied between +0 and -0, a spread so wide
  that nearly every exponential underflows, the largest in the last
  column), and the backward kernels of each. They share one `exp`, which
  must be this CPU's `expf` on every float (`llamada_dump gpu_exp`, all
  4,278,190,082 that aren't NaNs; see "Things that bite"). Then the
  backward pass's matmuls, also not in `run.c`: `llamada_dump
  gpu_backward` runs each on the GPU and then the CPU's computation of
  the same, and every line must match, bit for bit: the input gradient
  DX = W'g for every weight shape (37 positions, and one), the weights'
  gradient added from the weight itself as a non-zero start, the
  embedding's rows (a token repeated at several positions, its terms
  added in position order), one gradient added to another, and
  "saturate", built: sums past float's largest, which the input gradient
  takes in double and then saturates to the largest float with its sign
  (`Math.To_Real`; one is halfway to 2^128, which rounds to even, to
  infinity). Then the whole backward pass: the `gradients` dump with the
  matmuls on the GPU (`gpu_gradients`) must write the CPU's bytes, every
  gradient file of three sequences each added to the last, and so must
  two iterations of `llamada_train train --device=cuda`, with one task
  and with three: the same lines, and the same gradient, parameter and
  moment files, as the CPU's run. Both on stories15M and on an untied
  copy the piece makes (its classifier a copy of the embedding, a tensor
  of its own, kept, added and copied back apart on the device), with the
  whole step on the GPU. And `llamada_train eval --device=cuda`, with
  one task and with three, must print the bytes the CPU's `eval` prints,
  on 4 windows of the `validation` piece's stories. Without an NVIDIA
  GPU or driver the piece is skipped, saying why (the user's choice);
  hiding every device (`CUDA_VISIBLE_DEVICES=-1`) shows it does. Its GPU
  runs are `-matmul exact`: the default, the tensor cores, gives other
  bits.
- **The tensor cores, against the CPU and float64.** The `tf32` piece
  checks the matmuls in 3xTF32 (`Llamada.GPU.TF32x3`, one kernel for the
  forward matmul and both backward ones). `llamada_dump tf32` runs each
  of the three on the layers' shapes from the weights (Wq with 37
  positions and 256, W1, W2, the classifier; the classifier's input
  gradient also on a real loss gradient, p minus one-hot, whose 32,000
  terms cancel; the weights' gradient from the weight itself as a
  non-zero start) and on built shapes real ones don't reach: ragged in
  rows, columns and terms (tiles of 64, 32 and 32) with sums of 41 terms,
  and sums split into chunks of 512, the last one ragged. Every element
  must be within a bound derived for it from the CPU kernel's result: the
  split costs at most 3 * 2^-22 + 2^-31 of each product; each 8 terms'
  three `mma`s at most 4 * 2^-20 of their sizes (the tensor core aligns
  the terms to the largest and cuts below 2^-24 of it, then cuts the sum
  to float, toward zero, as a probe on this GPU found; NVIDIA doesn't say
  so); the running sum in float, gamma of its blocks; a split sum's
  double addition 2^-23; products below float's range 2^-126 each; and
  the CPU's own error; all times the sum of the factors' magnitudes
  (floored at 2^-115), which the exact kernel computes. Leaving out one
  term of a sum, 8 of every 32, the split's second parts, a split's last
  chunk or the weights' gradient's start, or misreading the fragments'
  rows or the chunk's end, each takes elements over (mutations). Then
  whole passes on the GPU against `model.py` in float64, held to the CPU
  path's own tolerances (the user's choice): the `gradients` dump in
  3xTF32 (`tf32x3_gradients`, every tensor within 1e-4 relative L2,
  logits within 1e-4, mean losses within 1e-5), and two iterations of
  `llamada_train train --device=cuda`, the default, within the
  `training` piece's bounds, one task giving the same bits as three. It
  needs a GPU with TF32 tensor cores (compute capability 8.0), torch and
  the shard; without such a GPU it is skipped.
- **At compile time.** The `shapes` piece compiles copies of the engine's
  real source: `Forward` in `src/llamada-engine.adb`, and the generation
  loop that calls it. Unchanged, they must compile cleanly with the
  project's own switches. Then it swaps single statements for wrong ones
  (Wq into the FFN buffer, Wk into a `Dim` buffer, W1 as the down
  projection, Wq as the classifier, RoPE with Q and K swapped, attention
  on K, SwiGLU on a `Dim` vector, FFN-sized RMS norm weights, Q into the
  key cache, the FFN's hidden state into the residual, the embedding row
  looked up by position, a cache row indexed by token, and `Forward`
  called with token and position swapped), sixteen in `Training`'s, and
  seven in `Device_Engine`'s.
  On the CPU, five in the forward pass (`W2` as the gate, keys from Wq,
  the FFN norm over hidden rows, a query row into the key cache, logits
  rows as the classifier's input) and five in the backward pass (W2's
  gradient into W1's, the gate's gradient back through W2, the logits'
  gradient back into hidden rows, RoPE's backward with the query and key
  gradients swapped, attention's backward into a key gradient); on the
  GPU, six (queries from Wk, an activation passed as the weight, the FFN
  norm over hidden rows, Wk as attention's keys, W1's gradient into
  W2's, the embedding's gradient from hidden rows). In
  `Device_Engine`'s, a position at a time on the GPU: the key from Wq,
  the query into the key cache, RoPE with Q and K swapped, attention on
  the key, W1 as the down projection, a cache row taken by token, the
  logits from Wq. Each must fail with a type error on its own line and
  nowhere else. These are generic bodies, compiled with no dimension
  known, so only the types can reject them. The GPU's matrices are
  records around `GPU.Device_Matrix`, not types derived from it: a
  derived type would inherit every GPU operation with all its matrices
  of one type, under which the activation passed as a weight would
  compile. The types can't reject a swap between two weights of one
  shape (W1's gradient into W3's): the `gpu` piece's byte comparisons
  catch that one (a mutation showed it).
- **By proof.** The `prove` piece runs GNATprove (all three provers, a
  step limit rather than a time limit, so the result doesn't depend on
  the machine's speed) on `Llamada.Kernel_Proofs`, which instantiates
  `Shapes`, and so every typed kernel, for any `Config` that `Model.Valid`
  accepts, and on `Llamada.Kernels`, the `Natural` instances, and on
  `Llamada.Optimizer`'s AdamW update. Every
  index, range, overflow, division-by-zero and initialization check must
  be proved. The float overflow checks of sums and products of
  activations, weights and gradients, which nothing bounds, are justified
  in the source instead, and their number (233) is pinned, so a new one
  has to be added on purpose. The proofs rest on the contracts of `Llamada.Math`,
  which GNATprove trusts: `Sqrt` is non-negative, positive for a
  positive input, at least 1 for an input of at least 1, and at most
  2e19 (the largest float's root is about 1.84e19); `Pow`, on
  RoPE's domain, is in [1, X]; `Cos` and `Sin` are in [-1, 1]; `Sigmoid`
  is in [0, 1]; `Exp_Of_Difference (X, Y)` is in [0, 1] for X <= Y and
  exactly 1 for X = Y; `Rope_Angle` is in [0, Pos]; `Log` is at least 0
  from 1 up, at most 0 up to 1, and below its argument. They hold for C's
  libm on finite inputs, development builds check every one of them on
  every call, and `math` compares each function with C's bit for bit.
- **Through the typed engine.** `forward` and `generate` run
  `Llamada.Engine`, loaded by its own typed loader from the file, as
  `llamada` runs. `weights` adds the typed loader's fingerprint for every
  named tensor, since two fields of one type (`Wk` and `Wv`) could be
  swapped without a compile error.
- **End to end.** The `text` piece runs `run_c.exe` and `llamada.exe`
  themselves with 49 command lines (default steps, `-n 1`, `-n 40`; `-n
  0`, `-n 1000` and `-n -5`, which all mean `seq_len`; `-i ""`; `-t 0.0`
  with unused `-p` and `-s`; `-t abc`, `-t -1` and `-n 12abc` as atof and
  atoi read them; a missing value, an unknown flag and an empty one;
  prompts: plain, cut short by `-n 4`, with leading, doubled and trailing
  spaces, with quotes and punctuation, a single letter, the special
  tokens' text, `--device=cpu` as a prompt (a value, not llamada's
  flag), and `café`, `naïve résumé`, `日本語` and a dog emoji; seeded
  sampling: top-p by default and at `-p 2`, `-p -1` (all three 0.9), `-p
  1` and `-p 0` (`sample_mult`), with a prompt, temperatures from 0.01
  to 2, and `1e30`, where every probability is equal; seeds as `atoi`
  reads them; `-t` and `-p` too big for a float or a double; and `-t
  8e-38`, where softmax's `x - max` overflows to minus infinity) and
  compares the bytes each writes to stdout, through `cmd` redirection
  into files so PowerShell never re-encodes them, plus the exit codes.
  The non-ASCII prompts run against `run_c_utf8.exe`, the same `run.c`
  linked with a manifest that gives it UTF-8 as its code page, with one
  ASCII line to show the manifest changes nothing else. `llamada` runs
  every line twice: on its default device, the GPU where there is one,
  and with `--device=cpu` right after the checkpoint (`run.c` gets the
  line without it); three lines once more with `--device=cuda`. On the
  GPU `llamada` prints `llamada: on the GPU (...)` on stderr, and every
  default run must say it where there is a GPU, no `--device=cpu` run
  may: the bytes alone can't tell the devices apart. Then where the flag
  meets `run.c`: `--device=gpu`, given to both, is a usage error in both
  (`run.c` calls any flag longer than two characters one); and with
  every device hidden (`CUDA_VISIBLE_DEVICES=-1`) the default runs on
  the CPU and still prints `run.c`'s bytes, while `--device=cuda` stops,
  exit 1, saying there is no GPU. Two lines put the flag elsewhere, last
  and between two pairs. A build without the flag (a `speed.ps1`
  baseline from before it) runs each line once, as before. Six
  mutations each fail it: the CPU by default and `--device=cpu` read as
  the default (both only through the stderr line), no fallback without a
  GPU, the flag taking the argument after it, the generation loop
  running each token a position late, and the flag looked for only
  after the test that a flag has a value (only the flag-last line shows
  that one). Chat mode's 17 lines each come with what both programs read
  on standard input, from a file: the system and user prompts from the
  input, an empty system prompt, `-y` and `-i`, `-i` alone, `-y ""`;
  CRLF, a last line without a newline, Ctrl-Z; a 600-byte line, which
  `fgets` cuts at 511; `-i` of 511 bytes, the most `run.c`'s buffer
  holds; the steps ending inside the prompt; UTF-8; seeded sampling; and
  EOS, which stories15M never picks: at `-t 1e30` every token is equally
  likely, and seed 60 (found by running `run.c` on 640 seeds) samples
  it, at `-p 1` and at the default 0.9, so the turn ends with a newline,
  one more piece, a second "User: " and a second turn; with one line too
  few that read meets the end of the input, and `run.c` goes on with the
  last user prompt; and with `-y` and `-i`, the same prompt and draws,
  the second turn's prompt from the input. Four more are refusals, where
  `run.c`'s behaviour is undefined: the input ending before the system
  prompt or the user's, and `-i` or `-y` of 512 bytes; `llamada` must
  print what `run.c` printed before it, then stop, exit 1, saying why.
  Each of these inputs was first shown to matter to `run.c`: CRLF prints
  what LF does, but a CR left in a prompt prints something else; Ctrl-Z
  prints what the line cut there does; and the 600-byte line prints what
  `-y` and `-i` of its first 511 bytes and the rest do, but not of its
  first
  510. Ten mutations each fail it: the newline kept, `fgets` reading
  510 bytes (only the 600-byte line shows that one), no sample inside
  the prompt (`generate()`'s way), the system template never used, the
  turn ending before the piece after EOS, the end of the input emptying
  the last prompt, `-y ""` read as no `-y`, a 512-byte `-i` let
  through, `strcpy` dropping a byte, and `-i` read at every turn (only
  the line with `-y` and `-i` shows that one).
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
  failed), Latin-1's idea of printable instead of C's (at first only
  `decode` failed, on the 96 byte tokens `<0xA0>` to `<0xFF>`, as the
  greedy story is plain ASCII; since the UTF-8 prompts, the dog-emoji
  case in `text` fails too, with 2 extra bytes: of its four fallback
  bytes, `F0` and `B6` are graphic in Latin-1), and no clamp on a
  negative temperature (only the `-t -1` case failed). For `encode`: no `" "` token in front (every line but the
  eight empty texts failed); ties going to the rightmost pair (52 lines:
  34 vocabulary pieces, `aaaa` and `aaaaaaa`, and 16 hand-built lines,
  `aaa` and those where `ab`, at exactly -1e10, now merged; no run of
  spaces failed, as they end in the same tokens either way); byte
  fallback off by one (18 lines); and three that only the hand-built
  vocabulary caught: the merge scan skipping BOS, EOS added before
  merging, and a starting best of -1e11 instead of -1e10. Cutting
  characters at three bytes instead of four failed only 3 lines, all in
  the every-piece sweep: `😀` alone isn't a piece, so it falls back to
  bytes either way. For the prompt cases in `text`: `llamada` encoding
  `""` in place of its prompt failed 7 of the 8; the eighth, `Once upon a
  time`, is what greedy writes from an empty prompt anyway. For sampling:
  the generator's third shift 26 instead of 27 (73 of 76 `sample` lines,
  most of `generate`, 18 `text` cases); `random_f32` built from all 32
  bits (only the 5 generator lines failed: coins moved in their last bits
  but never across a running sum, so no chosen token changed); `x *
  (1/T)` in place of `x / T` (only the 2 lines at temperature 0.01, by
  their probability hashes: 1, 0.5 and 2 have exact reciprocals, and at
  1e30 every probability is equal either way); Ada's own sort in place of
  C's `qsort` (41 lines); a top-p running sum compared with `>=` (6
  lines, all exact ties); the cutoff compared with `>` (2 lines, only by
  the `probindex` hash: no chosen token changed); `sample_mult`'s coin
  compared with `<=` (9 lines); a coin drawn while the prompt is forced
  (the sampled-prompt case in `generate`, and the 2 sampled prompts in
  `text`); the seed through `abs` instead of modulo 2^64 (only `-s -5`);
  and no clamp on top-p (the 4 out-of-range `-p` cases). For overflow:
  `Quotient_Is_Finite` without `abs` (the `math` line with `-FLT_MAX /
  0.5`), and a negative logit's overflow refused instead of stored (the
  `sample` dump stopped on the temperature-2^-127 case). Two passed in
  release, as expected: `To_Real` without saturation, and softmax's
  `exp (x - max)` back inside the kernel, since in release an infinity
  behaves as in C. Only the development build's validity checks catch
  those (both did, before the code moved). For `shapes`: a legal
  statement listed as wrong (that case failed), a broken engine
  (everything failed), and `KV_Index` made a subtype of `Dim_Index` (12
  of 13 were still rejected, since the array types stay distinct; only
  `Keys (Pos, J) := Q (J)`, which mixes element indices, compiled). The
  typed loader with `Wk` and `Wv` swapped compiled, and failed the two
  `typed_wk`/`typed_wv` lines of `weights` and every line of `forward`.
  For the generic kernels: `x * (1/sum)` in softmax failed 16,236
  `kernels` lines, 4,053 of them typed ones. For `prove`: an off-by-one
  index in `RMS_Norm` (9 unproved checks), `RMS_Norm` without its
  weight-length precondition (12), `Sqrt` without "positive in, positive
  out" (6 divisions by zero, in the typed and the `Natural` instances
  alike), and SwiGLU's justification removed (6 unproved, and 86
  justified against the pinned 92); and since the backward kernels, an
  off-by-one row in `Matmul_Backward_Weights` (7 unproved: an index check
  in all six instances, and an overflow in the `Natural` one) together
  with the loss gradient divided by N - 1 (12: a division by zero and an
  overflow in each instance); and, on those lines alone, an index one
  too far in `SwiGLU_Backward` (6 index checks and 3 overflows) and a
  column one too far in `Attention_Backward`'s first loop (2 and 1). `Rope_Angle` as `pos / pow (...)`
  instead of `pos * (1 / pow (...))` failed 48 of the 68 `rope_angle`
  lines of `math`, each by an ulp or so. For `sequence`: the gate kept
  after SwiGLU instead of before failed exactly the 12 `hb` lines (6
  layers, 2 sequences) with every logit still matching, which only the
  hashes can see; RoPE one position off failed from the first `q` line;
  the final norm read from the last layer's mid stream failed from
  `x_norm` on, with every layer's lines intact; and the lifted C copy with
  the wrong norm weights stopped `ref_dump` at position 0. For `loss`: the
  mean divided by one position more failed just the two mean lines (by
  4.8e-2 and 5.8e-3); targets one position late failed 468 lines; the
  last term left out of the exponentials' sum failed 12 cross-entropy
  lines, the near-flat ones, at about 7.5 times their bound (one term in
  32,000); and `model.py`'s loader with `Wq` and `Wo` swapped failed from
  the first logits line, before any loss was compared; the mean taken
  over the whole context failed the short window's mean line; and `log`
  one ulp toward zero failed all 608 `log` lines of `math`. Without
  Python on the PATH the piece fails, saying why. For `backward`,
  counting every element rather than each line's first failure: the
  weight gradient assigned instead of accumulated failed all 412 weight
  lines, every element, by 668 to 5.6 million times its bound; the
  input gradient without its last row failed 240 lines, 1,898 of the
  1,920 elements of the five shorter sums (by 1.03 to 1,200 times), and
  none of the classifier's. One term of 32,000 is about 1/k of the
  magnitude, under γ_k ≈ k u whenever k is above about 4,096 (k² = 1/u),
  so a first-order bound can't see one term dropped from a sum that long;
  the five shorter cases run the same generic body. Since that kernel
  sums in float64 and rounds once (k = 2), the same mutation fails 276
  lines, 287 of the classifier's 288 elements among them. RMS norm's last term
  left out of its sum D failed 101 of the 144 dx lines, 546 of their
  1,152 elements, by at most 1.8 times in the first case, 7.3 on offset
  bounds and 59 in the second, and none with activations near the norm's
  epsilon: dx's bound (k = 4n + 23) is loose, as the unmutated arrays
  come within only about 0.013 of it. The s³ term added instead of
  subtracted failed 110 lines (up to 6,670 times), and the loss gradient
  divided by one position more 9,454. Then, every element scored again:
  silu's derivative without its "1 +" failed all 195 SwiGLU gate lines;
  silu without its sigmoid failed the 195 up-projection lines; RoPE's
  backward turning the forward way failed all 228 of its lines but the
  position-0 ones, where there is no turn; attention's softmax backward
  without its c failed 467 lines (the value gradients, which don't use
  it, passed); its query gradient without the last position failed 183
  of the 288 elements at position 255 (a sum of 256, k = 563), 287 of
  288 at position 7, and all 32 in the short grouped case; query heads
  mapped to key/value heads by `mod` instead of `/` failed only the
  grouped `Natural` case, 13 lines, as stories15M has one query head per
  key/value head; the scores' gradient not divided by r failed 425
  lines; and accumulating one position past Pos failed 143, the
  untouched row of the grouped case's value gradient by up to 10^13
  times its bound, from the weights' 1000s. `Matmul_Backward_Input`
  reordered, which reads 256 columns at a time, so stories15M's widths
  (288 and 768) take two and three blocks: the sums kept from one block
  into the next failed 84 lines, each from element 256, the second
  block's first; later blocks reading the first block's columns failed
  the same 84 (elements 256 to 263 holding exactly 0 to 7's values);
  each block's last column left unwritten failed 13, at elements 255
  and 287, and 511 and 767 of W2's 768; and the first row of W skipped,
  or every term taking the first row's gradient, failed all 276 of the
  kernel's lines. For `gradients`, on the
  37-position sequence, each through mistakes the types can't catch:
  Wk's gradient added into Wv's, W1's into W3's, and the FFN norm's into
  the attention norm's (12 of 56 tensors failed each, by up to 2.4 in
  relative L2); W2's gradient taken from the gate before SwiGLU (6); the
  FFN norm's backward on x instead of x_mid (52); the FFN block's
  residual add dropped (51); the keys' and values' gradients cleared
  before each position (49); RoPE's backward one position late (49);
  and the embedding rows never added (the embedding, at 0.61, which the
  classifier's share of that tied tensor didn't hide). For `optimizer`,
  on the same sequence: M and V swapped (172 of 448 tensor comparisons),
  β1 used for 1 − β1 (168), the step counted twice a step and step 1's
  second bias correction kept (56 each), clipping without its
  `min (1, ...)` (56: step 2's gradient, clipped at 1000, multiplied by
  24 instead of 1), ε inside the denominator's scaling (52, from where
  the second moment is tiny), the step count off by one (43), and decay
  on the attention norm's weights or none on Wq (6 each, at step 2 only:
  at step 1 the learning rate is 0, and decay multiplies by 1). For
  `stories`: BOS left out, and the high byte written first (both shards
  differ from id 0); every other story skipped by `Parallel_For` (the
  writer then meets a story never encoded: an access check, so the piece
  fails without a comparison). For `validation`: targets not shifted (the
  first two windows by 13 and 10), all tasks on one set of activations (every window,
  and the single-task comparison), the mean over one window more (by
  0.13), and every window read one id late, the weakest: x and y move
  together, 255 of 256 positions stay, and the first window moved only
  4.0e-4, twice the bound (the others up to 4.9e-3). For `training`: the loss
  not divided by `gradient_accumulation_steps`, or a window's mean over
  its own positions rather than the batch's, failed 115 comparisons (the
  gradients twice and four times what they should be); the gradient not
  zeroed between iterations, 57; a tied model's embedding gradient added
  twice, 6 (its error 100%); each iteration starting a window on rather
  than an iteration's windows on, 60 (iteration 1 read no windows 6 to 8);
  the next iteration's rate, 3 (the rates, and then the clipping, as the
  weights moved less); no clipping, 61; and the windows' gradients added
  as each finished rather than in window order, which every bound let
  pass, failed only the one-task run's bits (all five files differ). A
  window failing mid-batch, the first of three with an id the vocabulary
  lacks while the others waited for its turn, stopped the run with a
  message and exit code 1, after 13 seconds, rather than hanging. For
  `gpu`: one `fma.rn` instead of `mul.rn` then `add.rn` failed 8,310 of
  the 17,036 lines, every GPU case but "subnormal" (whose products are
  exact, so fused or not gives the same), "fused" among them; each row
  read from row d - 1 - i failed 8,516, every case from real weights; and
  subnormals flushed to zero (`.ftz`) failed exactly one line,
  "subnormal". On the forward pass: each position's input read from the
  position before failed 24,435 lines, and GPU `eval` gave other bytes
  than the CPU's; each block's position ignoring its row of blocks
  failed 4,264, the positions past 64, and `eval` too; and keys cached
  before they are rotated failed 24,431 lines of `gpu` and the same of
  `sequence`, the CPU's forward pass, while GPU `eval` still matched the
  CPU's, as both share that code.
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

## Speed

`scripts/speed.ps1` times `run.c` against four builds of `llamada` from
the same source, all with the release build's switches (`-O3 -gnatn`,
contracts off), each from its own copy of `src/` in `out/speed/`:

| Build | Checked at run time |
| --- | --- |
| `checks` | Ada's checks everywhere (index, range, overflow, division, ...): what `alr build --release` builds |
| `suppressed` | Nothing (`-gnatp`), proved or not |
| `proved` | Everything but the kernels, whose checks GNATprove proves cannot fail: `pragma Suppress (All_Checks)` added to each generic body in `Llamada.Generic_Kernels` |
| `proved_pre` | As `proved`, plus every precondition |

One session of ten rounds on 2 December 2026, stories15M, 256 tokens a
run. In each round
every program ran once per workload, in an order rotated from round to
round; each Ada build's speed is its ratio to `run.c`'s in the same
round, since this laptop's speed drifts. `checks` ran twice a round under
two names (an A/A pair), which measures the noise.

| Program | `-t 0`: tok/s | ratio to `run.c` | `-t 1 -p 0.9 -s 42`: tok/s | ratio to `run.c` |
| --- | ---: | --- | ---: | --- |
| `run.c` | 140.1 | | 117.6 | |
| `checks` | 88.8 | 0.642 (0.585 - 0.705) | 81.6 | 0.688 (0.673 - 0.742) |
| `checks` again (A/A) | 90.8 | 0.642 (0.612 - 0.742) | 80.4 | 0.683 (0.610 - 0.741) |
| `suppressed` | 138.0 | 0.993 (0.938 - 1.155) | 117.8 | 0.992 (0.968 - 1.075) |
| `proved` | 140.8 | 1.008 (0.942 - 1.177) | 116.6 | 0.996 (0.897 - 1.072) |
| `proved_pre` | 139.9 | 0.991 (0.970 - 1.174) | 116.1 | 0.997 (0.958 - 1.079) |

Medians, with the range of the ten ratios in brackets.

- **The checks are the whole gap.** With them, `llamada` runs at 0.64 of
  `run.c`'s speed (0.69 when sampling, where the C library's `qsort`,
  the same in both, takes a share of the time). Without them in the
  kernels, it runs as fast as `run.c`: the three unchecked builds' medians
  are within 1% of `run.c`'s speed and within 2% of each other, while a
  build's ratio moves by 10 to 20% from round to round (the A/A pair's
  medians agree to within 0.005). Nothing here tells the three apart.
- **The proof is what lets `proved` drop the checks.** It removes them
  only where GNATprove shows they can't fail, and keeps the engine's,
  loader's and tokenizer's, yet it is as fast as `suppressed`, which
  removes every check: the checks that cost time are the kernels'. (One
  instance it covers isn't itself analysed by GNATprove: the sampler's
  softmax, an instance of `Vector_Ops` with the same actuals as
  `Shapes.Vocab_Ops`, which is.)
- **Why a third.** In `checks`, `Matmul`'s inner loop takes one element
  per pass, with two overflow checks (on `J - W'First (2)` and
  `X'First + ...`) and two comparisons (`X`'s index check) around one
  `mulss` and one `addss`. In `proved`, GCC compiles the loop just as it
  compiles `run.c`'s: four products at once (`mulps`), then added to the
  sum one at a time, in order (four `addss`), since without fast-math it
  keeps the float order. The checks add work and also stop that
  vectorization.
- **Checking preconditions costs nothing measurable.** The kernels are
  proved for callers that meet their preconditions, and nothing proves
  that the engine's calls do; `proved_pre` checks them at each call of a
  kernel or one of its helpers (once per matmul row, once per RoPE pair),
  not per multiply-add. This is the setup the SPARK User's Guide
  recommends when unproved code calls proved code ("Safe Optimization of
  Run-Time Checks").

How the script makes sure of what it measures:

- **Each build is what its name says.** It counts the calls to GNAT's
  check-failure routines (`__gnat_rcheck_*`) per function in each
  program's disassembly. `checks` has 301 in the port's own code (as many
  as `alr build --release`'s `llamada.exe`): 16 in the out-of-line
  kernels, 64 in `Forward` (where `-gnatn` inlines the others), 149 in the
  loader and tokenizer. `suppressed` has none. `proved` has none in the
  kernels, 30 in `Forward` (its own: the embedding, residuals, cache
  rows), and the loader's and tokenizer's 149. A first try with the
  pragma once in the enclosing package body changed none of the counts
  (see "Things that bite"). Preconditions fail through another routine,
  so for them it counts "failed precondition" messages naming
  `llamada-generic_kernels`: 58 in `proved_pre` (one more since the
  timed session, for `Rotate`'s bounds on Fcr and Fci, which have a
  source line of their own), none in the others.
- **Each build still gives `run.c`'s output:** `check.ps1 -Piece text
  -Llamada <build>` (its command lines, on the GPU and on the CPU; the
  timed runs are `--device=cpu`, as these are CPU speeds), the error
  paths (missing,
  truncated and malformed checkpoints) as in `checks`, and every timed
  run's output compared byte for byte with `run.c`'s.

Limits: one laptop (an i9-14900HX, which mixes performance and
efficiency cores; no core pinning), one model, one thread, and medians
of ten rounds. `run.c` is built with `-O3` and without OpenMP; llama2.c's
own fast builds use `-Ofast` and OpenMP, so its published numbers don't
compare. Development builds' validity checks (`-gnatVa`) and contracts
are not part of this. The release build `llamada` ships is still
`checks`: the experiment's builds live in `out/speed/` only.

### The backward pass

Training is the forward pass, the loss and the backward pass over
windows of 256 positions, and the backward pass took most of it: 84%
of a window's run, in a copy of `Training.Backward` with a timer around
each kernel call (one window, a release build, one task; shares of one
run's time, each within a percent in a second run, not speed results).
Of the backward pass, `Matmul_Backward_Input`, DX = W'g, took 81%: 52%
on the classifier and 29% on the layers' weights, against 13% for the
weight gradients and 4% for the loss's. It read W a column at a time:
DX (j) sums W (i, j) g (i) over i, and W is stored a row at a time
(1,152 bytes a row, 3,072 for W2), so every term read a new cache line,
and each column's sum waited on its last term. It now reads W a row at a
time, 256 columns at a time, with a running sum for each column, in
`Long_Float` as before: each DX (j) still adds the same terms in the
same order with the same operations, so it gives the same bits (see
"How it is checked").

`speed.ps1 -Baseline d11686b`, on 8 December 2026, ten rounds, the
`backward` workload: one window's forward pass, loss and backward pass,
and its gradients written out, timed around the whole process. The
baseline is the commit before, built as `checks` is; each build's speed
is its ratio to the baseline's in the same round.

| Program | windows/s | ratio to the baseline |
| --- | ---: | --- |
| baseline (the old kernel, `checks`) | 0.0524 | |
| `checks` | 0.0862 | 1.646 (1.642 - 1.650) |
| `checks` again (A/A) | 0.0863 | 1.646 (1.642 - 1.647) |
| `suppressed` | 0.1240 | 2.368 (2.359 - 2.374) |
| `proved` | 0.1220 | 2.329 (2.323 - 2.333) |
| `proved_pre` | 0.1216 | 2.320 (2.316 - 2.325) |

- **A window takes 0.61 of the time it took** in the build `alr build
  --release` makes (in that session, 11.6 seconds instead of 19.1; an
  hour later the same binaries ran at 0.6 of that speed, which is why
  only ratios within a round count). Every one of the 60 timed runs
  wrote the baseline's gradients, byte for byte, unchecked builds
  included.
- **The checks cost about what they cost in inference.** Without the
  kernels' checks a window takes 0.71 of the checked build's time; a
  token takes 0.65 of it.
- **Where a window's time goes now** (the instrumented copy, `checks`,
  as above): the backward pass is 73% of the run. Of it,
  `Matmul_Backward_Input` takes 64% (39% on the classifier), the weight
  gradients 25% (one pass over all 15 million gradients per position),
  the loss's backward 7%, and RMS norm, SwiGLU, RoPE and attention
  together 4%. A development build gains less: there, every check on,
  a window's run took 34.3 seconds against the old kernel's 36.6, in two
  alternating runs each.

The same ten rounds timed inference too: no build's tokens per second
moved (`checks` 0.645 of `run.c`'s, `proved` 0.996), as nothing it runs
changed. Limits as above, and one window: the training loop will run
windows in parallel tasks, which share the memory's bandwidth.

### The GPU

One iteration of `train.py`'s defaults on real data: 512 windows of
`data26`, 32 tasks, a release build, on 9 December 2026, each device
run once with `-dump` (one rough figure each, not a `speed.ps1`
result):

| Device | Iteration | Per window, task time: forward | backward |
| --- | ---: | ---: | ---: |
| CPU | 607 s | 7.7 s | 26.8 s |
| GPU, the matmuls only | 100 s | 1.7 s | 3.9 s |
| GPU, the whole step | 71 s | 0.13 s | 0.73 s |
| GPU, the whole step, matmuls on the tensor cores (3xTF32) | 9.5 s | 0.028 s | 0.054 s |

The first three wrote the same bytes: every gradient, parameter and
moment file, and all 514 lines of output, each window's loss among them.
The tensor cores' run (10 December) printed the same log line, its 512
window losses within 6e-7 of the CPU's (the median 1.2e-7), and its
gradient within 4.8e-6 of the CPU's in relative L2 (the CPU's is within
2.7e-6 of float64's, the `gradients` check). (At
iteration 0 the learning rate is 0, so this covers the gradient, its
norm and the moments; the step itself, and the device's weights
refreshed after it, are the `gpu` piece's second iteration.) Every
matmul of both passes runs on the GPU, each task on its own stream with
its own scratch kept between calls, and the windows' gradients are
added on the device in window order. In one more GPU run, without
`-dump` (92 s), `nvidia-smi` sampled every 5 seconds: the device's
memory in use rose from 695 MiB to a peak of 5,050 MiB of 12,282 (each
task keeps a window's gradients, 58 MB, and its scratch), and its
utilization averaged 64% over 19 readings. That was with only the
matmuls on the GPU (the second row, 9 December); the rest of each step
(the loss, attention, the norms, RoPE, SwiGLU) ran on the CPU between
the calls. With the whole step on the GPU (the third row, 10 December,
a dumped run, the same bytes again), a run without `-dump` took 67
seconds, the device's memory peaked at 6,265 MiB and its utilization
averaged 93% over 14 readings: the GPU is now nearly always busy,
about 130 ms a window. The kernels weren't timed one by one in that run;
alone, the loss's took about 4.7 ms a window for one forward and one
backward (most of it the double-precision `exp`, as this GPU runs
doubles at 1/64 of the rate of floats, and the vocabulary's ordered
sum), and training runs the forward part twice (`Loss`, then again in
`Backward`), so about 9 ms of a window. By their operation counts the
matmuls are most of the rest: their kernels are simple, one thread an
output, nothing shared between threads.

With the matmuls on the tensor cores (`-matmul tf32x3`, the default; 10
December, without `-dump`) the iteration took 6.6 s, and the same build
with `-matmul exact`, in the same session, 65.9 s: ten times faster,
each run once. Alone, in rotated rounds (the median of 15, 256
positions, one task), the classifier's matmul took 0.65 ms instead of
17.3, its input gradient 0.80 ms instead of 62.4, and its weights'
gradient 0.80 ms instead of 2.8; the layers' matmuls about 0.03 to
0.06 ms each, from 0.04 to 1.5. The device's memory peaked at 7,047 MiB
(each task's scratch now also holds a split sum's chunks, 19 MB for the
classifier's input gradient). The matmuls are now a few milliseconds of
a window, and the rest of the step most of it: the loss's 4.7 ms, now
computed once a window (`Backward` reuses `Loss`'s exponentials), and
attention, the norms and the other kernels, not yet timed one by one.

## Setup (Windows)

```powershell
winget install --id AdaLang.Alire.Portable -e
alr toolchain --select gnat_native gprbuild
git submodule update --init
curl.exe -L --create-dirs -o models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
python -m pip install --user torch==2.15.0 numpy==2.5.5
```

Developed with GNAT 16.1.0 and gprbuild 26.0.1. `alire.toml` depends on
GNATprove 16.2.0 (with Alt-Ergo, cvc5 and Z3) for the SPARK proofs; Alire
fetches it on the first build, a 533 MB download. `ref/llama2.c` is a
submodule pinned to the `run.c` that the port is checked against. The
`loss` check runs llama2.c's `model.py`, so it needs Python with torch
and numpy (developed with Python 3.14.10, torch 2.15.0 for the CPU, numpy
2.5.5); without them it fails, it doesn't skip. The `stories` and
`validation` checks read TinyStories' validation shard (see "Training
data"), and fail without it too. The `gpu` check needs an NVIDIA GPU and
driver (developed with an RTX 4080 Laptop GPU, compute capability 8.9,
driver 621.40, CUDA driver API 13.5) and nothing else: no CUDA toolkit,
as the driver compiles PTX itself. Without them it is skipped.

## Training data

`train.py` trains on TinyStories as `tinystories.py` downloads and
pretokenizes it: one archive of 50 JSON shards of about 140 MB each,
shard `data00` (100,000 stories) the validation split and the other 49
the training split.
llamada reads the same archive, kept outside OneDrive, with only the
shards in use unpacked (all 50 take about 7 GB):

```powershell
curl.exe -L --create-dirs -o C:\llamada-data\TinyStories_all_data.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
mkdir C:\llamada-data\TinyStories_all_data
tar -xzf C:\llamada-data\TinyStories_all_data.tar.gz -C C:\llamada-data\TinyStories_all_data ./data00.json
$d = 'C:\llamada-data\TinyStories_all_data'
python -I tools\tinystories_ref.py stories $d\data00.json $d\data00.stories
bin\llamada_train pretokenize models\stories15M.bin ref\llama2.c\tokenizer.bin $d\data00.stories $d\data00.bin
python -I tools\tinystories_ref.py windows $d\data00.bin 12800 $d\val_windows.txt
alr build --release   # eval: a development build takes about a minute a window
bin\llamada_train eval models\stories15M.bin $d\data00.bin $d\val_windows.txt
```

The archive is 1,608,001,638 bytes, SHA-256 `26cf7605aca15bc4ea6fa637256400d9d01317b28ed296172b2d1dd160cd7699`
(Hugging Face's own hash for it). What needs Python's own functions is
lifted from `tinystories.py` into `tools/tinystories_ref.py`, which uses
only the standard library, so it runs with `python -I`: taking the
stories out of the JSON (`json.load`, each story `strip()`ped), and
listing the windows `train.py`'s validation batches read (Python's
`random`, seeded with 42 as `train.py` seeds it; 12,800 windows are its
`eval_iters` of 100 batches of 128). `llamada_train` does the rest:
`pretokenize` encodes each story, BOS first, into a shard of uint16 ids
as `tinystories.py` writes them, and `eval` gives each window's loss and
their mean, as `train.py`'s `estimate_loss` does. Both run in Ada tasks,
one per processor unless `-j` says otherwise, with the same output
whatever the number.

With `--device=cuda`, `eval` runs its forward passes and the loss on the
GPU and prints the same bytes. When only the matmuls ran there, it ran
once on those 12,800 windows: every window's loss and the mean matched
the CPU run's, in 817 seconds with 32 tasks against its 87
minutes with 24 (one rough figure). Where a window's time went, timed
afterwards in a copy with timers (32 tasks, a release build): about a
third in the GPU's calls, a third in the forward pass's other kernels on
the CPU (norms, RoPE, attention, SwiGLU) and a third in the loss (a
softmax over 32,000 logits at each of 256 positions). So the tasks were
not, as first written here, mostly taking turns on the GPU: two thirds
of the time was the CPU's own work. Since then each task has its own
stream and scratch on the device, kept between calls, and a run on 9
December printed the same bytes in 729 seconds: single runs a day
apart, on a laptop whose timings have varied fourfold, so no gain is
claimed from it. With the whole forward pass and the loss on the GPU,
it printed them again, on 10 December, in 400 seconds (run once).

On stories15M, `eval` gives 1.0718 for those 12,800 windows (standard
error 0.0022; the mean of the 100 batches of 128 is the same), against
the 1.072 published for stories15M. On the first batch, `model.py`'s
window losses (`torch_ref.py validation`) are within 1.1e-5 of these. It took about an hour and a half
with 24 tasks, in a release build. The windows vary from 0.54 to 2.86.

Training reads `train.py`'s training split. Its batches come from the
49 training shards in an order Python's `random` picks, `data26` first,
then `data24`, `data20`, `data12`, `data05`, ...; only those two are
unpacked so far. A shard takes about 6 minutes to pretokenize with 32
tasks (`data26`: 340 seconds in a release build; `data24`: 370), and
holds about 80,700 windows, 157 iterations of `train.py`'s 512:

```powershell
tar -xzf C:\llamada-data\TinyStories_all_data.tar.gz -C C:\llamada-data\TinyStories_all_data ./data26.json ./data24.json
foreach ($n in 'data26', 'data24') {
  python -I tools\tinystories_ref.py stories $d\$n.json $d\$n.stories
  bin\llamada_train pretokenize models\stories15M.bin ref\llama2.c\tokenizer.bin $d\$n.stories $d\$n.bin
}
python -I tools\tinystories_ref.py train-windows $d\data26.bin 512 $d\train_windows.txt
bin\llamada_train train models\stories15M.bin $d\data26.bin $d\train_windows.txt --learning_rate=5e-5 --warmup_iters=10 --max_iters=1000 -iters 1
```

(`data26` and `data24`: 20,668,097 and 20,612,077 ids, 80,733 and 80,514
windows.) Given the folder instead of a shard, `train-windows` lists the
windows on across the shards in the order `train.py` reads them, and over
the 49 again, in `PretokDataset`'s next order, once all are read:

```powershell
python -I tools\tinystories_ref.py train-windows $d 161247 $d\train_windows_2.txt
bin\llamada_train train models\stories15M.bin $d $d\train_windows_2.txt ...
```

The file says `shard data26.bin` before that shard's starts, and
`shard data24.bin` before the next's, and `llamada_train` then takes the
folder that holds them where it took a shard (in `eval` and `train`, and
`windows`, which prints each window's ids). Each shard's length decides
how many draws its shuffle takes, so `train-windows` needs every shard
the windows reach, and every one before it: with only these two
prepared, one window more than they held was refused, naming
`data20.bin`. A list made from more shards
goes on from one made from fewer (its first 512 windows are
`train_windows.txt`'s), so a run resumed with a longer list reads on as
before. `train` reads every shard the list names, one after another, into
one array of ids, and holds each window to its own shard's end; what it
prints of a window (`eval`'s lines, `-dump`'s) is its start in its shard,
as the list has it. All 49 shards would be about 1.01e9 ids, 2.0 GB, in
the one array; seven have been read together (the long run's, 144 million
ids).

To prepare the next shard (in `train.py`'s order: `data26`, `data24`,
`data20`, `data12`, `data05`, `data45` and `data27` are prepared, and
`data10` comes next), with a release build in `bin\` (and the development
one built again afterwards):

```powershell
.\scripts\prepare-shard.ps1 data10
```

It unpacks the shard's JSON, takes its stories out, pretokenizes them,
then compares the shard with `run.c`'s own `encode()`, byte for byte (the
user's choice: every shard prepared is checked), with 32 `ref_dump
pretokenize` processes on slices of its stories at once: about 6 minutes
each. Preparing `data24` again with it gave the same file. The five
the long run added took 14 to 17 minutes each, both halves, one after
another (22 December); all five gave `run.c`'s bytes.

`train` takes `train.py`'s settings as its `configurator.py` takes them
(`--name=value`), with its defaults (`batch_size` 128,
`gradient_accumulation_steps` 4, `learning_rate` 5e-4, `warmup_iters`
1000, `max_iters` 100,000, ...), and starts AdamW's moments at zero: the
released checkpoint has none. The command above is the user's "gentle
restart" for continuing stories15M (a tenth of `train.py`'s rate, a
short warmup, cosine decay to 0), stopped after one iteration with
`-iters`. That one iteration, 512 windows, took 799 seconds with 32
tasks in a release build (one rough figure: each window's forward pass
took 11.6 seconds of its task's time and its backward pass 33.4, with
every core busy); its last micro-step's loss was 1.0820 and the norm
0.70. At that pace `train.py`'s 100,000 iterations would take about two
and a half years, which is why the GPU comes next.

`-save` writes the run's state when it stops, into `out_dir` (`train.py`'s
setting, `out` by default): `model.bin`, the weights in `run.c`'s format
as `train.py`'s `model_export` writes it (the RoPE tables, which `run.c`
skips, carried over from the checkpoint it started from), and
`ckpt.bin`, llamada's form of `train.py`'s `ckpt.pt`: the iterations done
(AdamW's steps), `best_val_loss`, the weights and AdamW's two moments,
182 MB for stories15M (version 2: version 1, without `best_val_loss`, is
refused). Each is written under a `.tmp` name, then put in the last
one's place: a run stopped while writing leaves the last one whole, and
one stopped between deleting it and the rename leaves the new one, whole,
under the `.tmp` name (rename it to resume).
`--init_from=resume` takes the model from `out_dir`'s `ckpt.bin` (so the
command line gives no checkpoint) and goes on with the next iteration.
Here 100 iterations' windows, the first 50 run, saved, then the other 50
resumed and saved, and the result read by `llamada`:

```powershell
python -I tools\tinystories_ref.py train-windows $d\data26.bin 51200 $d\train_windows100.txt
bin\llamada_train train models\stories15M.bin $d\data26.bin $d\train_windows100.txt --learning_rate=5e-5 --warmup_iters=10 --max_iters=1000 --device=cuda --out_dir=C:\llamada-data\run1 -iters 50 -save
bin\llamada_train train $d\data26.bin $d\train_windows100.txt --learning_rate=5e-5 --warmup_iters=10 --max_iters=1000 --device=cuda --out_dir=C:\llamada-data\run1 --init_from=resume -iters 50 -save
bin\llamada C:\llamada-data\run1\model.bin -z ref\llama2.c\tokenizer.bin -t 0
```

It goes on in the windows too: iteration K reads windows K·n + 1 to
(K + 1)·n of the list, resumed or not, so a run stopped and resumed
computes what one run does, bit for bit. `train.py` instead builds its
data iterator again with the same seed, so a resumed run reads the
windows from the first again; going on was the user's choice.

Given the validation shard and its windows after the training windows,
`train` evaluates as `train.py` does. At each iteration whose number is a
multiple of `eval_interval` (2,000), before its step, it runs
`estimate_loss`: the mean loss of `eval_iters` (100) batches of
`batch_size` windows of each split, the first ones listed, since
`train.py` starts both splits' iterators again for each evaluation (the
train split's from its first batch, wherever training has got to). It
prints `train.py`'s line, `step <k>: train loss <l>, val loss <l>`.
When the val loss is below `best_val_loss`, or with
`always_save_checkpoint`, that loss becomes `best_val_loss` and, after
iteration 0, the run saves as `-save` does ("saving checkpoint to
..."). `eval_only` stops the run after iteration 0's evaluation; as in
`train.py`, it is read only there, so a resumed run trains. A resumed run
starts with an evaluation when its first iteration is due one, as
`train.py`'s does, and its `best_val_loss` comes from `ckpt.bin`. Here
the run above with an evaluation every 50 iterations on 10 batches of
each split, saving when the val loss improves:

```powershell
bin\llamada_train train models\stories15M.bin $d\data26.bin $d\train_windows100.txt $d\data00.bin $d\val_windows.txt --learning_rate=5e-5 --warmup_iters=10 --max_iters=1000 --eval_interval=50 --eval_iters=10 --device=cuda --out_dir=C:\llamada-data\run2 -iters 100
```

Without them, `train` doesn't evaluate, says so, and refuses the four
evaluation settings; `train.py` always evaluates, at iteration 0 at
least. Evaluating only when given the data was the user's choice, as was
keeping `-save`: `train.py` saves only when it evaluates, so never its
last iterations (its last save comes before the last step).

`tinystories.py` encodes with sentencepiece (`tokenizer.model`);
llamada encodes with `run.c`'s `encode()` (`tokenizer.bin`), the user's
choice over installing sentencepiece. `encode()` follows
sentencepiece's merges but isn't guaranteed to give the same ids, so
llamada's shard can differ from `tinystories.py`'s in places, and its
validation loss isn't exactly `train.py`'s data's. Nor was 1.072 computed
as llamada computes: `train.py` evaluated under bfloat16 autocast on a
GPU. The two agree well within the standard error all the same.

## The long run

Milestone 6 ends with a real run: stories15M's training continued on
TinyStories, on the GPU, for 1,000 iterations, with the settings the
user chose. `scripts/long-run.ps1` holds them, because `ckpt.bin`
carries none and a resumed run must be given the ones it began with:
the same line starts the run and resumes it, and says so, changing
nothing, once the run is done.

```powershell
.\scripts\long-run.ps1           # starts the run, or resumes it
.\scripts\long-run.ps1 -Report   # judges it
```

The settings are `train.py`'s, with its defaults where the user didn't
choose otherwise: `batch_size` 128 and `gradient_accumulation_steps` 4,
so 512 windows of 256 tokens an iteration; AdamW with `train.py`'s
`weight_decay`, betas and `grad_clip`, its moments starting at zero (the
released checkpoint has none); the gentle restart, a warmup of 50
iterations to 5e-5 (a tenth of `train.py`'s peak) and `train.py`'s cosine
down to 0 at iteration 1,000; the matmuls on the tensor cores (3xTF32);
and an evaluation every 100 iterations of all 12,800 validation windows
(`eval_iters` 100, `train.py`'s) and the first 12,800 training windows,
saving at each (`always_save_checkpoint`), so a stopped run loses at most
100 iterations. Its 1,001 iterations read 512,512 windows over seven
shards, in `train.py`'s order. The run's log, its `model.bin` and
`ckpt.bin` stay in `C:\llamada-data\long-run`, beside the release build
that ran it.

| step | rate | train loss | val loss |
|---:|---:|---:|---:|
| 0 | 0 | 1.0566 | 1.0718 |
| 100 | 4.97e-5 | 1.0544 | 1.0815 |
| 200 | 4.70e-5 | 1.0587 | 1.0823 |
| 300 | 4.19e-5 | 1.0603 | 1.0824 |
| 400 | 3.50e-5 | 1.0600 | 1.0810 |
| 500 | 2.71e-5 | 1.0592 | 1.0798 |
| 600 | 1.89e-5 | 1.0579 | 1.0782 |
| 700 | 1.13e-5 | 1.0567 | 1.0768 |
| 800 | 5.27e-6 | 1.0557 | 1.0757 |
| 900 | 1.35e-6 | 1.0552 | 1.0750 |
| 1000 | 0 | 1.0550 | 1.0749 |

These are the run's own evaluations, on the tensor cores; the last is of
the final weights, as the last step's rate is 0. Step 0's validation
loss is the CPU's 1.0718. The restart lifts it by about 0.01 within the
first 100 iterations, while the rate is near its peak, and it stays
there until the rate falls; then it comes back down, 0.0012 to 0.0016
every 100 iterations at first, less as the rate goes to zero. AdamW
scales each weight's step to about the rate, whatever its gradient, so
even at 5e-5 one step can move a batch's loss by up to about 0.1, to
first order (a gradient of norm 0.7 spread over 15 million weights; an
estimate, not measured): a converged model is knocked out of its
minimum, and the anneal brings it back most of the way. A rehearsal of
20 iterations, whose anneal was 50 times shorter, ended 0.007 above
where it began, on its 256 validation windows. The train split's
estimate, always on the same first 12,800 windows of `data26`
(`train.py` starts its iterators again for each evaluation), goes the
other way, down by 0.0016: those windows are iterations 0 to 24's,
trained on early in the run.

`-Report` is the check, its bound fixed before the run (the user's
choice): it evaluates stories15M and the run's `model.bin` on the 12,800
validation windows with exact matmuls, so with the CPU's bits
(stories15M's losses must be the bytes of the CPU's `val_losses.txt`,
and are), pairs them window by window, and holds the mean difference,
after minus before, to at most +0.005: the run may not make the model
worse by more than about half a percent, and any improvement passes. The
pairing matters: each mean's standard error is 0.0022, but the
difference's is 0.00005, as both sides move together from window to
window. Then it runs `check.ps1`'s `run.c` pieces (`weights`, `forward`,
`generate`, `sample`, `text`) with the trained weights as `-Checkpoint`:

```text
OK   long run: mean difference +0.003107 (standard error 5.4e-05) over 12800 windows, after minus before (means 1.074906 and 1.071799); at most +0.005
OK   sample   77 lines match run.c bit for bit
OK   weights  42 lines match run.c bit for bit
OK   forward  16256 lines match run.c bit for bit
OK   generate 623 lines match run.c bit for bit
OK   text     48 command lines give run.c's bytes and exit code
```

The loss went down on 30.1% of the windows and up on 69.9%; the median
window moved by +0.0030, the 10th and 90th percentiles by -0.0041 and
+0.0105, the extremes by -0.033 and +0.090. So the run left the model
a little worse on the validation split, by 0.29%, everywhere a little
rather than anywhere much: the anneal brought it most of the way back,
not all of it (the last 100 iterations, at rates below 1.4e-6, moved it
by 0.0001). The check fails when it should: the same
restart without its anneal (`--decay_lr=False`, 50 iterations at 5e-5)
ends 0.0104 above, and fails the bound; a pairing shifted by one window
is refused at the first; and stories15M's losses on the tensor cores
are not the CPU's bytes, and fail. Greedily, the trained model tells
stories15M's story word for word as far as "It was the sun!", then its
own:

```text
> bin\llamada C:\llamada-data\long-run\out\model.bin -z ref\llama2.c\tokenizer.bin -t 0
Once upon a time, there was a little girl named Lily. She loved to play
outside in the sunshine. One day, she saw a big, red ball in the sky. It
was the sun! She wanted to touch it, but it was too high up.
Lily decided to climb up a tall tree to get closer to the ball. ...
```

Before it ran, a rehearsal (`-Rehearse`: the same settings for 20
iterations, into another folder) was stopped after iteration 13 and
started again with the same line: it resumed from step 12's save and
wrote the uninterrupted rehearsal's `model.bin` and `ckpt.bin`, byte for
byte. The run itself took 3 hours 13 minutes (22 December): its
iterations from 8.6 to 21 seconds, 9.4 on average, against 6.6 measured
the same day on the same build, and its evaluations 2.7 to 3.3
minutes each. As elsewhere on this laptop, single timings mean little.

## Build and run

```powershell
alr build                                   # Ada, -Og, contracts checked
alr build --release                         # Ada, -O3, contracts off
.\scripts\build-ref.ps1                     # bin\run_c.exe, run_c_utf8.exe, ref_dump.exe
.\scripts\check.ps1                         # every piece vs. run.c
.\scripts\speed.ps1                         # run.c vs. four Ada builds, and their backward pass (see "Speed")
.\scripts\speed.ps1 -Baseline HEAD~1        # the same, and HEAD~1 built beside them
bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
bin\run_c.exe models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0
bin\llamada_dump info models\stories15M.bin # checkpoint summary
```

```powershell
bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0 -n 60 -i "One day, Tom and his dog"
bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -t 0.8 -p 0.9 -s 42
bin\llamada models\stories15M.bin -z ref\llama2.c\tokenizer.bin -m chat -t 0 -n 120 -y "You are a kind storyteller."
```

`llamada` takes `run.c`'s flags with `run.c`'s defaults: temperature
1.0, top-p 0.9, and a seed from the clock (`-s 0` too), so give `-s` to
repeat a run. Its model runs on the GPU where there is one (`llamada: on
the GPU (...)` on stderr says so), with the same output as on the CPU;
`--device=cpu`, anywhere a flag may stand, keeps it on the CPU, and
`--device=cuda` insists on the GPU. `-m chat` is `run.c`'s chat:
without `-y` and `-i` it asks for both on standard input ("Enter system
prompt (optional): ", then "User: " for each turn), and an empty system
prompt uses the plain `[INST]` template. Arguments are read
as UTF-8, so `-i "café"` means `café` (see "Things that bite" for how
`run.c` on Windows differs). Numbers go through C's own `atof` and
`atoi`, so odd inputs parse as in `run.c` (`-t abc` is 0, `-n 12abc` is
12, `-s -5` is 2^64 - 5; all are `text` cases).

## Layout

| Path | What |
| --- | --- |
| `src/llamada.ads` | `Real` (IEEE binary32), `Vector`, row-major `Matrix`, `Token_Array`, `BOS`, `EOS` |
| `src/llamada-model.ad[sb]` | `Config`, `Read_Config`, the tensor sequence (`Read_Tensors`) both loaders share, the untyped `Load`; writing `run.c`'s header and floats, and `ckpt.bin`'s prefix with `best_val_loss` (`Open_Saved`) |
| `src/llamada-math.ad[sb]` | The one place math functions come from; their contracts are what the kernel proofs trust |
| `src/llamada-generic_kernels.ad[sb]` | `RMS_Norm`, `Matmul`, `Softmax`, `Rope`, `Attention`, `SwiGLU`, the loss and every backward kernel, generic over index types |
| `src/llamada-optimizer.ad[sb]` | AdamW's update of one element, as `torch.optim.AdamW` makes it, proved once in SPARK |
| `src/llamada-kernels.ads` | The kernels over `Natural` (untyped `Vector`, `Matrix`) |
| `src/llamada-shapes.ads` | One index type per dimension of a model, typed arrays, typed kernels |
| `src/llamada-kernel_proofs.ad[sb]` | Never called: instantiates `Shapes` for any valid `Config`, so GNATprove proves the typed kernels |
| `src/llamada-engine.ad[sb]` | Generic over a `Shapes` instance: typed `Weights`, their loader and writers (`Write_Checkpoint`, `run.c`'s format; `Write_Tensors`), `Run_State`, `Forward` |
| `src/llamada-training.ad[sb]` | Generic over an engine: the forward pass over a whole sequence, keeping every activation (`Activations`), the loss, and `Backward`, each a step for every position before the next, on the CPU or wholly on the GPU, the activations kept there (`Device_Weights`, `Device_Activations`, `Device_Gradients`, typed by shape as records, so that no GPU operation is inherited with matrices of one type); `train.py`'s optimizer step (`Learning_Rate`, `Clip_Gradients`, `Step`) |
| `src/llamada-data.ad[sb]` | TinyStories as `train.py` reads it: `Pretokenize` (stories to a shard of uint16 ids, with `run.c`'s encoder), `Read_Shard`, `Read_Windows` (one shard's, or a folder's, naming its shards), `Read_Shards` (the shards a list names, in one array of ids) |
| `src/llamada-evaluation.ad[sb]` | Generic over a `Training` instance: `train.py`'s `estimate_loss`, each window's loss (`Window_Loss`), in tasks |
| `src/llamada-cuda.ad[sb]` | The little of NVIDIA's CUDA driver API llamada uses (`nvcuda.dll`, loaded at run time): a context on device 0, PTX modules, device memory (and parts of it, never freed), streams, copies and launches on them |
| `src/llamada-gpu.ad[sb]` | Kernels on the GPU, in PTX, each the CPU's order and rounding: `Matmul`, one thread a row; matrices kept on the device; a task's `Workspace` (its stream, scratch, the window's tokens, and its matmuls' `Precision`: exact, or 3xTF32 on the tensor cores); for rows of positions on the device, the matmuls and their backward, and the rest of the training step (`Embed_Rows`, `RMS_Norm_Rows`, `Rope_Rows`, `Attention_Rows`, from position 0 or a later one, `SwiGLU_Rows`, `Cross_Entropy_Rows`, and their backward), launched without waiting; views of a matrix's rows (`Rows_Of`), the same memory |
| `src/llamada-device_engine.ad[sb]` | Generic over an engine and its `Training`: `run.c`'s `forward()` on the GPU, a position at a time (`Run_State` on the device, the KV cache kept there, `Forward` leaving the logits on the host), on `Training`'s `Device_Weights`, exact matmuls only |
| `src/llamada-gpu-step_ptx.ads` | The PTX of the training step's kernels other than the matmuls, one module, as they share `expf_cpu`: this CPU's `expf`, in double-double arithmetic |
| `src/llamada-gpu-tf32_ptx.ad[sb]` | The tensor cores' matmul, in a module of its own (sm_80, so that the exact kernels still load on older GPUs): `tf32x3_mm`, one kernel for the forward matmul and both backward ones (their strides are parameters), 3xTF32 through `mma.sync.m16n8k8`, each 8 terms added in float to nearest; `tf32_reduce`, a split sum's chunks added in double |
| `src/llamada-trainer.ad[sb]` | Generic over a `Training` instance: `train.py`'s training loop, an iteration at a time: the batch's gradient in tasks (added in window order, on the GPU too), clipping, the rate and the AdamW step, with `train.py`'s settings; `estimate_loss` during a run, on the tasks' own activations; saving the run (`model.bin`, `ckpt.bin`) and resuming it |
| `src/llamada-parallel_for.ad[sb]` | Items 1 .. N worked on by Ada tasks, any exception raised again in the caller |
| `src/llamada-sampling.ad[sb]` | Choosing the next token: `run.c`'s random numbers (a `mod 2**64` type), and, generic over the logits' type, `Argmax`, `Sample_Mult`, `Sample_Top_P` (with C's `qsort`), `Sample` |
| `src/llamada-sampling-untyped.ads` | The sampling functions over the untyped `Vector`, for the dumps |
| `src/llamada-generation.ad[sb]` | The generation loop, on token ids, generic over an engine, with the caller's forward pass |
| `src/llamada-chat.ad[sb]` | `run.c`'s chat loop, generic over an engine, with the caller's forward pass: prompts from `-y`, `-i` or standard input (C's `fgets`), the `[INST]` templates, a sample every step |
| `src/llamada-tokenizer.ad[sb]` | `tokenizer.bin`, `Encode` (BPE), `Decode`, `safe_printf`'s filter |
| `src/llamada-tokenizer-hand_built.ad[sb]` | Tokenizers from a hand-written vocabulary, for checks |
| `src/llamada_main.adb` | `run.c`'s command line (`bin/llamada`) |
| `src/llamada-diagnostics.ad[sb]` | Summary and the bit-exact dumps |
| `src/llamada_dump.adb` | Dump tool, one subcommand per piece, plus `info` (`bin/llamada_dump`) |
| `src/llamada_train.adb` | `llama2.c`'s training scripts so far: `pretokenize`, `windows`, `eval` and `train` (on a shard or a folder of them), with `-save`, `--init_from=resume` and, given the validation shard, `train.py`'s evaluation and its saves (`bin/llamada_train`) |
| `tools/ref_dump.c` | The same dumps from `run.c`'s own code; `rope_coefficients`: `run.c`'s RoPE cosines and sines for the `backward` piece's oracle; and `pretokenize`, stories encoded by `run.c`'s `encode()` |
| `tools/tinystories_ref.py` | What needs Python's own functions, lifted from `tinystories.py`: the stories out of a shard's JSON, and the windows `train.py`'s validation and training batches read (training's from one shard, or across a folder of them) |
| `tools/torch_ref.py` | `ref/llama2.c/model.py` as the oracle for training: the checkpoint loaded into it, the `loss` piece's lines, the `backward` piece's exact gradients and bounds (with `run.c`'s RoPE cosines and sines, from `ref_dump rope_coefficients`), the `gradients` piece's comparison of every weight's gradient, the `optimizer` piece's torch AdamW, the `validation` piece's window losses, the `training` piece's iterations of `train.py`'s loop and its evaluations, and the `windows` piece's windows, from `tinystories.py`'s own `PretokDataset` |
| `tests/loss/sequences.txt` | The token sequences the `loss` piece runs, read by both sides |
| `tools/utf8.manifest`, `tools/utf8.rc` | UTF-8 code page for `bin/run_c_utf8.exe` |
| `llamada.adc` | Configuration pragmas for every unit (loop invariants not checked at run time) |
| `scripts/` | C reference build, `check.ps1`, `speed.ps1`, `prepare-shard.ps1` (one training shard, checked against `run.c`'s `encode()`), and `long-run.ps1` (the long run's settings, and its check) |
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
  piece, `forward` included, matched `run.c`; again for the typed engine
  (`weights`, `kernels`, `forward` and `generate`, the typed loader
  reporting `shared=0`).
- **The file is tensor-major**: all layers' `wq`, then all layers' `wk`,
  and so on, not layer by layer.
- **Windows has no `mmap`.** `run.c` builds with the repo's `win.c`. GCC
  14+ rejects a pointer mismatch in `win.c`'s unused `mprotect`, so the
  build demotes that one error to a warning rather than patching upstream.
- **A checksum can't see a transpose.** The loader check also probes
  elements on both sides of each matrix's diagonal.
- **`expf` goes through the x87.** MinGW's `expf`, which GNAT's `Exp`
  calls and `run.c` links, is `(float) exp ((double) x)`, and its `exp`
  computes on the x87 in 80-bit precision (`f2xm1`, `fscale`), so each
  result is rounded twice: to a double, then to a float. A GPU has no
  x87, and a fast float `exp` rounds otherwise. The training step's `exp`
  on the GPU (`Llamada.GPU.Step_PTX`) computes `exp` to about 2^-65 in
  double-double arithmetic and rounds it the same two ways, and it gives
  this CPU's bits on all 4,278,190,082 floats that aren't NaNs: checked
  every time, since the reference is this CPU's own `f2xm1` (a polynomial
  cut after r^5, an error of 2^-49, differs on two of them; dropping the
  table's low halves, 2^-54, on none). The x87's precision is set by its
  control word, per thread: 16#037F# (64 bits) in the main task before
  and after the CUDA driver loads, and in the check's worker tasks,
  which call nothing on the GPU, as the check confirms; that a task's
  word survives its own GPU calls (training's tasks make them, then take
  each position's log on the host) is not checked.
- **"More accurate" is still wrong.** Accumulating `matmul` in
  `Long_Float` changed 88% of the outputs in their last bits. Matching
  `run.c` means float32 accumulators in the same order, and even the
  grouping `w * (s * x)` vs. `(w * s) * x` shows up in the last bit.
- **Contracts are off unless asked for.** Alire's development profile
  doesn't pass `-gnata` by default; `alire.toml` turns it on for
  development builds, and release (`-O3 -gnatn`) leaves it off. A
  wrong-shape `matmul` whose writes stay inside the output array (`Wq`'s
  288 rows into a 768-element buffer) raises nothing without contracts:
  it quietly produces wrong values. With the typed kernels of
  `Llamada.Shapes`, which `Forward` uses, it is a compile error
  (`Matmul (Hb, Xb, Wq)` has no matching `Matmul`).
- **Index types can have ranges set at run time.** `Llamada.Shapes` is a
  generic instantiated with a checkpoint's `Config` after its header is
  read, and declares `type Dim_Index is new Natural range 0 .. Cfg.Dim -
  1`: a distinct type, with a range no compiler could know. Offsets are
  computed in `Dim_Index'Base`, which has no such range, so a shift or a
  one-past-the-end value wouldn't raise. No run tests that: every typed
  array starts at 0, so no offset leaves the range, and declaring them as
  the index types instead changed no output.
- **Types can't tell same-shaped tensors apart.** `Wq` and `Wo` are both
  `Dim_Dim_Matrix`, `W1` and `W3` both `Hidden_Dim_Matrix`, `X` and `Xb`
  both `Dim_Vector`. The earlier mutation that swapped W1 and W3 would
  still compile; only the `forward` dump catches it. A loader that
  stored `Wk` as `Wv` compiles too (the typed `weights` lines catch it).
  `Pos` and `Head_Size` reach the kernels as plain integers. And slices
  of one type can differ in length, so the kernels keep their length
  preconditions.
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
- **Infinity is legal only inside a few sub-expressions.** `run.c`
  computes SwiGLU's `val * (1 / (1 + expf(-val)))`; for `val` below about
  -88.72, `expf` returns +infinity and the result is a clean -0.0.
  Release builds match that. Development builds' validity checks
  (`-gnatVa`) treat any infinity crossing a function boundary as invalid
  data, so `Llamada.Math` turns them off and owns every sub-expression
  that passes through one, so only a finite value comes out: the sigmoid,
  softmax's `exp (x - max)` (minus infinity when sampling at a tiny
  temperature such as `-t 8e-38`, giving 0), whether a logit divided by
  the temperature is finite, and `-t`/`-p` from `atof`. Kernels keep the
  checks: an infinite `exp` result stored in an activation raised in both
  cases tried (SwiGLU before the sigmoid moved, softmax without the max
  subtraction), and so did softmax's subtraction at `-t 8e-38` before it
  moved. The dump harness turns the checks off too, since it has to be
  able to print any bit pattern. Those moves are guarded only by
  development builds: in release, the infinities behave as in C anyway.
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
  (`-gnatW8`) may re-encode bytes above 127. Bytes above 127 do go
  through it now, byte-identical to `run.c`: the `café` and `日本語`
  prompts are printed back.
- **`llamada` and `run.c` don't receive the same arguments on Windows,
  by choice.** The C runtime hands `run.c` its arguments in the ANSI code
  page: `café` arrives as `63 61 66 E9`, and `日本` as `??`. GNAT's
  runtime hands them to `llamada` as UTF-8 (`63 61 66 C3 A9`), which is
  what every program gets on Linux, and `llamada` keeps it that way. So
  for `-i café`, plain `run_c.exe` writes a different story (`caf was
  walking down the street...`: its lone `0xE9` byte becomes a byte token
  that `safe_printf` drops) from `llamada`'s (`café was a happy
  place...`). The check compares non-ASCII prompts with
  `run_c_utf8.exe`, `run.c` linked with `tools/utf8.manifest`, which
  makes Windows run it with UTF-8 as its code page; with that, the two
  programs got identical bytes for every non-ASCII argument probed. One
  difference remains and is not a case: the C runtime reads `"a""b"` as
  `a"b` and GNAT as `ab`. Both expand wildcards (`*.c`, even quoted) to
  file names, and both read `\"` inside quotes the same.
- **The encoder merges pieces as stored.** A byte token joins a merge
  candidate as its text, `<0x0A>`, not as the byte, and BOS (`\n<s>\n`
  in `tokenizer.bin`) is scanned like any token, though it never merges
  there. Merging stops at the first round where no adjacent pair is in
  the vocabulary, and of equal scores the leftmost pair wins. That
  matters for spaces: the 16 pieces that are runs of 1 to 16 spaces all
  score -1e9.
- **Lookups are exact matches on unique pieces.** `run.c` sorts the
  vocabulary with `qsort` and searches it with `bsearch`; `llamada` sorts
  with `Ada.Containers.Generic_Array_Sort` and searches by hand. Both
  order bytes as unsigned values, and since no two pieces in
  `tokenizer.bin` are equal (checked, as C strings), any search finds the
  same id. With duplicates, `run.c`'s answer would depend on its C
  library's `qsort`.
- **Two encoder paths have never run.** `Encode` raises `Format_Error`
  for a vocabulary with no `" "` piece, where `run.c` would read outside
  its arrays; and it cuts text at a NUL byte as C would, which no
  command-line argument can contain.
- **Some command-line rules need the development build to be seen.**
  The greedy story stops at position 222, so removing the clamp that
  turns `-n 1000` into `seq_len` changes no output; in release it passes
  every `text` case. In development builds `Generate`'s precondition
  (`Steps <= Seq_Len`) fails instead, and the exit code gives it away.
- **Scripts return their last program's exit code** unless they `exit`
  explicitly. `check.ps1` once reported failure after all its checks
  passed, because its last program was a deliberate usage error.

- **Equal probabilities are ordered by the C library's `qsort`.**
  `sample_topp` sorts its candidates with `qsort`, which isn't stable, so
  among equal probabilities the order (and so the token a coin lands on)
  is whatever the library's algorithm leaves. `llamada` calls the same
  `qsort`, with an Ada comparator given C convention. The `sample` piece
  shows the order isn't index order: with seven equal probabilities and
  top-p 0.5, the nucleus in index order would be tokens 0 to 3, yet the
  first coin picks token 4. `-t 1e30` makes all 32,000 equal.
- **Temperatures can be too big or too small for a float.** `-t` and `-p`
  beyond float's range are infinities in `run.c`; `llamada` makes them
  the largest float instead (development builds reject infinities), with
  the same output: a top-p of either size is out of [0, 1] and becomes
  0.9, a temperature of either size below 0 becomes 0, and logits divided
  by infinity (0) or by `FLT_MAX` (about 1e-37) both give exactly equal
  probabilities. This C library's `atof` doesn't read `inf` or `nan` (they
  are 0). At the other end, stepping down from `-t 1e-37`: at `8e-38`
  softmax's `x - max` overflows to minus infinity and becomes 0, and both
  programs still print the same story (a `text` case). Where a negative
  logit divided by the temperature overflows, that is minus infinity in
  `run.c` and the largest negative float in `llamada`; softmax makes both
  exactly 0 (a hand-built `sample` case, temperature 2^-127). From about
  `7e-38` down, the largest logit overflows at some step: softmax computes
  infinity minus infinity, every probability is NaN, and `run.c` crashes
  reading before its `probindex` buffer. `llamada` prints the same bytes
  up to that step and then stops with a message. The one divergence is
  `-p 1` (or 0): there `run.c` doesn't crash but prints its last token,
  `给`, every step, and `llamada` stops all the same.
- **An unseeded run can't be checked.** Without `-s`, or with `-s 0`,
  the seed is the clock (`time(NULL)`, cut to 32 bits), so every sampling
  case in `text` gives a seed. `-s` goes through `atoi` into an unsigned
  64-bit state: `-s -5` is 2^64 - 5, in both.

- **The proof covers absence of run-time errors, nothing more.** It
  shows the kernels never index out of bounds, overflow an integer,
  divide by zero or read uninitialized data, for every valid shape. It
  says nothing about whether they compute the right numbers; that is
  what the dumps' bit-for-bit comparisons with `run.c` are for. And it
  leaves out the 233 justified float overflow checks, the bodies of
  `Llamada.Math` (trusted through their contracts), and everything
  outside the kernels: the engine, sampling, the tokenizer and the
  command line are not SPARK.
- **GNATprove 16.2 doesn't find GNAT 16.1's run-time library by
  itself** ("cannot locate file system.ads"). The `prove` piece asks GNAT
  where it is (`gcc -print-file-name=adainclude`) and passes `--RTS`.
- **Stale result files count in GNATprove's summary.** A unit removed
  from the project keeps its results in `obj/<profile>/gnatprove`, and
  `gnatprove.out` adds them in: a deleted probe once turned 0 unproved
  checks into 15. The `prove` piece clears the directory first.
- **A GPU fuses unless told not to.** PTX's plain `mul.f32` and
  `add.f32` may be fused into one `fma` by the driver's compiler, whose
  single rounding gives other bits than C's multiply then add. With an
  explicit rounding mode (`mul.rn.f32`, `add.rn.f32`) they never are: on
  this driver, measured once on 1,000,000 inputs, the pair matched the
  CPU's `a * b + c` every time, while `fma.rn` differed on 121,795. That
  is what lets a GPU matmul give `run.c`'s bits; the `gpu` check's
  "fused" case would show a driver that fused them anyway.
- **The tensor cores round toward zero.** NVIDIA doesn't document how
  `mma` adds; a probe on this GPU found that, within one `mma`, the terms
  are aligned to the largest and cut below 2^-24 of it, and the sum is
  then cut to float, toward zero (1 + 7 * 2^-24 came out 1 + 3 * 2^-23;
  2^24 + 3 came out 2^24 + 2). So a running sum kept in the tensor
  core's accumulator loses a little at every `mma`, always toward zero.
  The first 3xTF32 kernel did that, 108 `mma`s in a chain for 288 terms,
  and missed the CPU path's tolerances of float64 by up to 2.2 times
  (the largest logit 2.2e-4 off, where the CPU's is 3.1e-5 and the bound
  1e-4); splitting the floats was not the limit. Each 8 terms now go
  through their three `mma`s from zero and are added to the running sum
  in float, to nearest, as the CPU adds: the logits came to 1.7e-5 off,
  closer than the CPU's own. Plain TF32 (each float rounded to 10 bits
  after the point, what train.py's torch does with `allow_tf32`) gave
  2.9e-2 in the logits and 2.3e-3 in the mean loss, where the CPU's
  tolerances are 1e-4 and 1e-5, so llamada doesn't offer it. And
  `cvt.rna.tf32.f32`, rounding away from zero, turns the largest float
  into infinity.
- **Without `-f`, GNATprove replays.** It keeps each prover's earlier
  attempts per check and reuses them, so a quick `--limit-lines` run
  without `-f`, after earlier runs, reported trivial checks (an index
  minus its array's `'First`, inside a loop over that array) as "step
  limit exceeded", after 0 seconds and a few dozen steps. From an
  emptied directory, with `-f`, the same lines all proved.
- **Step limits, not time limits.** With time limits, which checks get
  proved depends on how fast the machine is that minute, and this
  laptop's speed varies about 4x. The `prove` piece allows 100,000
  steps. The "max steps used for successful proof" line in
  `gnatprove.out` read 26,906 when milestone 5 ended, and 76,788 in
  every run since the first backward kernels, in both profiles. It is no
  measure of the margin: the per-check records (the `.spark` files) show
  several provers succeeding on one check with very different step
  counts, and the line is neither the largest of them (Alt-Ergo spends
  90,498 on an `Attention` check cvc5 proves in 18) nor the largest of
  each check's smallest. Measured directly instead (`--limit-lines` and
  one `--prover`): Alt-Ergo alone proves `Cross_Entropy_Backward`'s two
  divisions and `RMS_Norm_Backward`'s division by n, the slowest checks
  of the first backward kernels, in at most 38,637 steps; of the later
  ones, the slowest proved check is `Attention_Backward`'s division by
  r, 23,781 steps for cvc5. `Matmul_Backward_Input` reordered (see
  "Speed") keeps 256 running sums, and its slowest check is the loop
  invariant that bounds them all, kept through an iteration: 31,288
  steps for cvc5, the one prover that proves it (z3 and Alt-Ergo give
  up). With the sums' type made the clamp's range instead, no invariant
  was needed and its slowest check took 10,321, but that type puts a
  range check on every term of a checked build, and its release build
  was the slower in three alternating runs of a window (not a
  `speed.ps1` measurement). The whole proof takes about half an hour
  (23 to 30 minutes in recent runs, each with other work sharing the
  processor).
- **Nonlinear arithmetic needs lemmas.** That a query head's span ends
  inside Q (`H * Head_Size + Head_Size <= Q'Length`, given `H < N_Heads`
  and `N_Heads * Head_Size = Q'Length`) is easy for a solver alone and
  hard inside `Attention`'s body. Stated as small ghost lemmas (in
  `Long_Long_Integer`, so the products cannot overflow) and proved on
  their own, they are easy again. Inline assertions instead made the
  goals so large that other checks flipped between proved and unproved
  from one edit to the next.
- **A row of a matrix isn't an array in Ada.** The engine's `Forward`
  copies k and v into the cache's rows for that reason. `Llamada.Training`
  keeps its activations as arrays of rows instead (`array (Position range
  <>) of Dim_Vector`), so a kernel takes `LA.Q (T)` directly, by
  reference. Types don't tell its six `Dim_Vector` rows apart, or its
  three `Hidden_Vector` rows; the `sequence` hashes do.
- **A float sum that can't overflow, and a conversion that can't be
  proved.** In `Cross_Entropy`, GNATprove proves `Sum + E`, with E in [0,
  1], never overflows: at worst it rounds back to the largest float. But
  converting that `Long_Float` sum to `Real` is a range check, which no
  invariant it can prove bounds (the sum is at most the vector's length),
  and only float overflow may be justified. So the kernel converts
  `Long_Float'Min (Sum, Long_Float (Real'Last))`, a minimum that never
  binds.
- **A justified check still goes to every prover.** `pragma Annotate`
  justifies a check only once the provers have failed it, and how long
  failing takes isn't bounded by the step limit the way proving is.
  Adding the backward kernels changed the context of an old goal that
  can't be proved, `V1 * Fci` in RoPE's `Rotate` (its contract said
  nothing of `Fci`, though every caller passes a sine), and z3 took about
  80 minutes to give up on it: the whole proof took 94 minutes instead
  of about 21. Giving `Rotate` the bounds its callers already know
  (`Fcr` and `Fci` in [-1, 1], `Math.Cos`'s and `Math.Sin`'s
  postconditions) made its four products true goals, proved in a few
  thousand steps; only the sum and the difference stay justified.
- **Conversions hide ranges from the provers.** In
  `Cross_Entropy_Backward`, every check after `Real (Count)` or the
  probability's conversion from float64 rederived the value's range
  through the conversion, and only cvc5 proved `G / N`, in 85,485 of
  the 100,000 steps allowed. Stating each range once, with `pragma
  Assert` (the sum and N at least 1; the exponential, the float64
  probability and P in [0, 1]; G in [-1, 1]), each proved in a few
  thousand steps at most, let Alt-Ergo prove every check there, the
  slowest in 38,637 steps.
- **Failing a justified check can take a prover a quarter of an hour.**
  `SwiGLU_Backward` first computed `G * Silu`, a product nothing bounds,
  with `Silu = X * Sigmoid (X)` in view, and cvc5 ran eleven minutes on
  that one check without finishing before I stopped it (perhaps because
  `Sigmoid`'s contract reaches it as a quantified float axiom; that is a
  guess). The kernel now works in two passes: the first stores silu and
  its derivative (both within about |x|, proved from that contract), the
  second multiplies the gradient in, where the provers see only plain
  stored floats, and its proof took under four minutes. Same operations,
  same bits. Others cost minutes anyway. In the last full proof (the
  per-check records keep each prover's time, under the whole proof's
  load), z3 took a minute or more on most justified checks, up to 380 s;
  cvc5 took 8 to 14 minutes on `RMS_Norm_Backward`'s `X (K) * Coef` in
  each of its six instances, and 16 and 17 minutes on
  `Attention_Backward`'s two products with a score's gradient in the
  `Natural` instance, each ending at its step limit. Splitting that loop
  in three didn't help, so it stayed one.
- **Python can't compute `run.c`'s RoPE angles.** `powf`, `cosf` and
  `sinf` may round differently from numpy's, and at position 255 an
  angle an ulp off moves a cosine by up to 1.5e-5, a hundred times the
  backward kernel's bound. So the oracle reads `run.c`'s own cosines and
  sines from `ref_dump`. And `model.py`'s `apply_rotary_emb` casts its
  input to float32 first, so its lines are run in float64 without the
  cast to check the oracle's formula.
- **A float sum that cancels loses what it cancels.** The first full
  backward pass missed its tolerance by up to 3.8x (relative L2 3.8e-4
  where PyTorch's float32 was at 3e-5), with the error spread evenly over
  every tensor and layer. The cause was one sum: the classifier's input
  gradient, W' times the loss's gradient, adds 32,000 terms that nearly
  cancel (p - one-hot sums to zero over the vocabulary). Added one float
  at a time it lost 2.1e-4, against PyTorch's blocked matrix product's
  1.0e-5, and every gradient downstream inherited it. Summing the 256
  positions of a weight gradient one at a time, by contrast, lost only
  2.7e-7: those terms don't cancel. `Matmul_Backward_Input` now sums in
  `Long_Float` and rounds once, and the gradients came within 2.7e-6 of
  exact, ten times closer than PyTorch's float32. My 1e-4 had assumed
  errors growing like a square root, and no cancellation; the tolerance
  stayed (the user's choice), and the kernel changed.
- **A clamp that never binds can replace a counting invariant.** Proving
  that the float64 sum can't overflow by bounding it by count times the
  largest product left cvc5 working for five minutes on the invariant's
  rounding. Clamping each partial sum to ±1e300 (2^24 products of floats
  stay under 2e84, so it never binds) makes the invariant |Sum| <= 1e300,
  and the whole kernel proved in 17 seconds.
- **The optimizer is an update of one element, not a kernel.** AdamW
  goes over every tensor of every shape, and a kernel generic over each
  (five matrix shapes, the vector, the `Natural` instances) would have
  its unbounded checks proved once per instance, each a goal the provers
  take minutes to fail. `Llamada.Optimizer.Update` works on one element
  and is proved once, in two minutes, with five checks justified;
  `Llamada.Training` loops over the tensors. One check proved that
  looked as if it wouldn't: the first moment's `M + (1 - beta1) (G - M)`,
  given its difference, stays between M and G. Another needed a contract:
  `sqrt (V) / Bias2_Sqrt` is finite only because a float's square root
  is at most about 1.84e19, so `Math.Sqrt` now says so (`<= 2.0e19`,
  checked on every call in development builds). The unit is in the
  prove command: with its `V >= 0.0` precondition taken out, `Sqrt`'s
  own precondition and the update's postcondition fail.
- **The optimizer's scalars are doubles.** `train.py` and torch compute
  the learning rate, the bias corrections and the step size in Python
  doubles and round each to float where it meets a tensor; so does
  llamada, through `pow`, `cos` and `sqrt` in double (`Math.Long_Pow`,
  `Long_Cos`, `Long_Sqrt`, C's own, compared in `math`). The learning
  rates came out identical to `train.py`'s.
- **A double sum drifts too, given enough terms.** Clipping's norm,
  summed one double addition at a time, came within 1.3e-13 of torch's
  for stories15M, but within only 9.2e-12 for its untied copy, whose
  classifier adds 9.2 million more squares: past the 1e-12 fixed for it.
  Summing each row, then the rows, then the tensors brought both within
  1.3e-14 (the user's choice over a looser bound), and no clipped
  gradient changed beyond its float32 rounding either way.
- **Logits too far apart to subtract.** With a logit at the largest
  float and the target at the most negative, `Cross_Entropy`'s logit minus
  the largest overflows: a release build returns an infinite loss, and a
  development build raises on invalid data (a target of 0.0 against the
  largest float gives 3.4e38 in both). The training loop is where a
  non-finite loss should stop training cleanly.
- **A nested subprogram doesn't see its parent's precondition.**
  `Matmul`'s inner `Dot` restates the part it needs (`X'Length =
  W'Length (2)`).
- **Loop invariants aren't checked at run time.** Softmax's invariant
  quantifies over the whole vector at every step, quadratic in the
  vocabulary: six sampled tokens took 76.6 s in a development build
  instead of 0.7 s. A policy pragma in `Llamada.Generic_Kernels`' package
  body didn't reach the instances (see the next point), so `llamada.adc`,
  a configuration pragma file `llamada.gpr` compiles every unit with,
  turns their checking off. GNATprove uses them regardless. Preconditions,
  `Math`'s contracts and the ghost lemmas' preconditions stay checked in
  development builds.
- **A pragma for the kernels has to be inside each generic body.** GNAT
  compiles an instance from the generic's own text, with the pragmas in
  force where the instance is made (in `Shapes`, inside `llamada`'s
  main). `Llamada.Generic_Kernels` is an ordinary package whose body
  holds the generic bodies, so one `pragma Suppress (All_Checks)` at the
  top of it reached no instance: the `proved` build first came out with
  exactly `checks`' 301 check sites. `speed.ps1` puts one first in each
  generic body (`Vector_Ops`, `Matmul`, `Rotate`, `Rope`, `Attention`,
  and the backward kernels' own: the two matmuls, `Rope_Backward`,
  `Attention_Backward`),
  and checks the counts every time. Under `-gnatp` some calls to
  `__gnat_rcheck_*` stay: explicit `raise` statements (`Ada.Numerics`'
  domain errors, in its instance in `Math`) and finalization's
  `Program_Error`. No pragma removes those, and `speed.ps1` doesn't
  count them.
- **`Read_Config` refuses oversized headers.** `Model.Valid` (what the
  proofs assume of a `Config`) bounds every dimension, and `n_heads *
  seq_len`, by 2^24; a header beyond it is a `Format_Error`, not an
  overflow when `llamada` instantiates `Shapes`. `KV_Dim` is now computed
  as `head_size * n_kv_heads`, equal to `run.c`'s `dim * n_kv_heads /
  n_heads` whenever `n_heads` divides `dim` (which `Decode` requires), and
  unable to overflow.
- **`encode()` is slow on whole stories.** Each merge scans every
  adjacent pair and looks the merged piece up, so a story costs about the
  square of its length: `run.c`'s `encode()` takes about 60 ms a story,
  100 minutes for one shard on one thread. llamada's `Encode` is the same
  algorithm (it must give the same ids), so `pretokenize` runs it in
  tasks: the validation shard took 503 s with 32 tasks in a development
  build.
- **An exception ends an Ada task silently.** A task that raises just
  stops, and whoever waits for it never hears why. `Parallel_For` catches
  the first exception in any task, hands out no more items, and raises it
  again in the caller once every task has ended.
- **`python -I` hides torch.** `-I` (run on downloaded data, so nothing
  from the current directory is imported) also leaves out the user
  site-packages, where torch and numpy are installed. So
  `tinystories_ref.py`, which reads the JSON, uses only the standard
  library, and `torch_ref.py` reads only files llamada wrote.
- **More tasks help less and less.** 64 windows took 32 s with 16
  tasks, 27 s with 24 and 25 s with 32 (release build, one run each).
  The likely limit is memory, not arithmetic: each position's logits
  read the whole 37 MB classifier, 256 times a window, and no cache
  holds it; that is untested. In a development build a window takes
  about a minute, so the `validation` piece runs eight windows at once
  and its single-task comparison alongside.

## Credits

`run.c`, `win.c` and `tokenizer.bin` are by Andrej Karpathy and
contributors, MIT licensed (see `ref/llama2.c/LICENSE`). The stories15M
checkpoint is from
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).

## License

MIT (see `LICENSE`). llamada is a port of llama2.c's `run.c`, and the
lines `tools/` lifts from llama2.c (in `ref_dump.c`, `torch_ref.py` and
`tinystories_ref.py`) are llama2.c's, under its own MIT notice (see
`LICENSE-llama2.c`).
