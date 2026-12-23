with Llamada.GPU;
with Llamada.Model;

--  Ways to look at a loaded checkpoint from the command line.
--
--  The Dump_ procedures print exact bit patterns in the same format that
--  tools/ref_dump.c prints for run.c, one subcommand per piece of the port,
--  so scripts/check.ps1 can compare the two outputs line by line.
package Llamada.Diagnostics is

   --  A human-readable overview: shape, parameter count, load time.
   procedure Print_Summary
     (Path         : String;
      CP           : Llamada.Model.Checkpoint;
      Load_Seconds : Duration);

   --  Piece "weights": the loader's view of every tensor.  Per tensor, the
   --  first and last element and the wrap-around sum of all bit patterns.
   --  A sum cannot see a transposed square matrix, so it also prints probe
   --  elements (layer, row, col) on both sides of the diagonal.
   --  Then the same fingerprints through the typed loader, from Path.
   procedure Dump_Weights (Path : String; CP : Llamada.Model.Checkpoint);

   --  Piece "math": Llamada.Math's functions over inputs taken from the
   --  checkpoint, to compare with C's libm.
   procedure Dump_Math (CP : Llamada.Model.Checkpoint);

   --  Piece "kernels": every output element of each Llamada.Kernels
   --  procedure on inputs taken from the (already verified) weights.
   procedure Dump_Kernels (CP : Llamada.Model.Checkpoint);

   --  Piece "gpu": Llamada.GPU's matmul on the kernels piece's matmul
   --  cases and two built ones (a sum an fma would change, products all
   --  subnormal), then Llamada.Kernels' matmul on the same cases, now that
   --  the GPU is open, under "cpu.".  Raises CUDA.No_GPU without a GPU.
   procedure Dump_GPU (CP : Llamada.Model.Checkpoint);

   --  Piece "gpu": Llamada.GPU's backward kernels, each fed from the
   --  weights, then the CPU's computation of the same, under "cpu.", for
   --  the piece to compare bit for bit: the input gradient (every weight
   --  shape, 37 positions and one, and "saturate", sums past float's
   --  largest), the weights' gradient (every shape, from the weight itself
   --  as a non-zero start), the embedding's rows (a token repeated, and
   --  one position), and a gradient added to another.  Raises CUDA.No_GPU
   --  without a GPU.
   procedure Dump_GPU_Backward (CP : Llamada.Model.Checkpoint);

   --  Piece "tf32": the three matmuls on the tensor cores (GPU.TF32x3)
   --  against the CPU's kernels, element by element, each within a bound
   --  derived for it (beside Bound in the body), on the layers' shapes
   --  from the weights and on built ragged and split ones: a line a case
   --  (its elements, how many over, the worst error as a fraction of its
   --  bound, and the relative L2 error), and the first three elements
   --  over.  Raises CUDA.No_GPU without a GPU with TF32 tensor cores.
   procedure Dump_TF32 (CP : Llamada.Model.Checkpoint);

   --  Piece "gpu": the GPU's exp against Math.Exp (this CPU's expf) on
   --  every float that is not a NaN, in tasks: each difference (at most
   --  20 printed), then the count; and the x87 control word, on which
   --  MinGW's expf depends, in the main task, after GPU.Open and in every
   --  worker task.  Raises CUDA.No_GPU without a GPU.
   procedure Dump_GPU_Exp;

   --  Piece "gpu": the training step's other kernels on the GPU (RMS
   --  norm, RoPE, attention, the residual add, SwiGLU, the embedding, the
   --  loss, and their backward kernels), each fed from the weights or
   --  from built inputs, then the CPU's computation of the same, under
   --  "cpu.", for the piece to compare bit for bit; the loss's kernels
   --  timed on a whole window, on standard error.  Raises CUDA.No_GPU
   --  without a GPU.
   procedure Dump_GPU_Step (CP : Llamada.Model.Checkpoint);

   --  Piece "forward": the full forward pass over every position of a
   --  fixed token sequence.  Per position, the argmax and an
   --  order-sensitive hash of all the logits' bits; every logit for
   --  positions 0, 1, 2 and the last.  Through the typed engine, loaded
   --  from Path, whose header is C.  On_GPU: through Device_Engine, a
   --  position at a time on the GPU (piece "gpu"); raises CUDA.No_GPU
   --  without one.
   procedure Dump_Forward
     (Path : String; C : Llamada.Model.Config; On_GPU : Boolean := False);

   --  Piece "sequence": Llamada.Training's forward pass over whole
   --  sequences: the "forward" piece's sequence, then a shorter one through
   --  the same activations.  Per sequence, a hash of every activation it
   --  keeps, per layer in the order they are computed (attention weights
   --  only at positions 0 .. T, per head), then the "forward" piece's lines
   --  for the logits.  Loaded from Path, whose header is C.  On_GPU: with
   --  Forward wholly on the GPU (piece "gpu"); raises CUDA.No_GPU
   --  without one.
   procedure Dump_Sequence
     (Path : String; C : Llamada.Model.Config; On_GPU : Boolean := False);

   --  Piece "loss", checked against model.py (tools/torch_ref.py) within
   --  bounds rather than bit for bit.  First Cross_Entropy itself, on rows
   --  taken from the weights and hand-built ones; then, for each sequence
   --  in the file Sequences, Training's forward pass and loss: the logits
   --  at the first and last position, every position's loss, and the
   --  mean.  Values in decimal, 9 significant digits.  Loaded from Path,
   --  whose header is C.
   procedure Dump_Loss
     (Path : String; C : Llamada.Model.Config; Sequences : String);

   --  Piece "backward", checked against PyTorch's autograd in float64 of
   --  model.py's operations (tools/torch_ref.py), within per-element
   --  bounds: each backward kernel on inputs taken from the weights,
   --  through the Natural instances with arrays away from index 0 and
   --  through the typed ones (every weight shape, the classifier's
   --  included), the weights' gradients accumulated twice from a non-zero
   --  start.  Values in decimal, 9 significant digits.  Loaded from Path,
   --  whose header is C.
   procedure Dump_Backward (Path : String; C : Llamada.Model.Config);

   --  Piece "gradients", checked against model.py in float64 within
   --  per-tensor tolerances (tools/torch_ref.py): for each sequence in the
   --  file Sequences in turn, Training's forward pass, loss and backward
   --  pass, every sequence adding into one set of gradients; after each,
   --  the mean loss and the logits at the first and last position (in
   --  decimal), and every gradient so far written to Prefix.seq<n>.bin
   --  (float32, in the checkpoint's order).  Loaded from Path, whose
   --  header is C.  On_GPU: with the forward pass, the loss and the
   --  backward pass on the GPU, the gradients kept there between
   --  sequences, the matmuls computing as How (Exact: piece "gpu", which
   --  compares the bytes with the CPU's; TF32x3: piece "tf32", against
   --  model.py as "gradients"); raises CUDA.No_GPU without one, or with
   --  How not Exact and no TF32 tensor cores.
   procedure Dump_Gradients
     (Path      : String;
      C         : Llamada.Model.Config;
      Sequences : String;
      Prefix    : String;
      On_GPU    : Boolean := False;
      How       : Llamada.GPU.Precision := Llamada.GPU.Exact);

   --  Piece "optimizer", checked against torch.optim.AdamW and
   --  clip_grad_norm_ in float64 (tools/torch_ref.py) within per-element
   --  bounds: train.py's learning-rate schedule at chosen iterations (as
   --  double bit patterns); the gradient of every sequence of Sequences
   --  together, clipped at 1.0, and an AdamW step at iteration 0; the last
   --  sequence's gradient at the weights then, clipped at 1000, and a
   --  step at iteration 1500.  Gradients before and after clipping, and
   --  the parameters and both moments after each step, are written to
   --  Dir (float32, in the checkpoint's order).  Loaded from Path, whose
   --  header is C.
   procedure Dump_Optimizer
     (Path : String; C : Llamada.Model.Config; Sequences, Dir : String);

   --  Piece "generate": greedy and seeded sampled generation at the level
   --  of token ids, from an empty prompt and from prompts given as ids,
   --  plus argmax ties.  Through the typed engine, loaded from Path, whose
   --  header is C.
   procedure Dump_Generate (Path : String; C : Llamada.Model.Config);

   --  Piece "sample": the random number generator; Sample_Mult and
   --  Sample_Top_P on distributions from the weights and on hand-built
   --  ones (ties, exact boundaries); and Sample itself across
   --  temperatures, top-p values and seeds, with the bits it leaves in the
   --  logits.
   procedure Dump_Sample (CP : Llamada.Model.Checkpoint);

   --  Piece "decode": for every token id, the bytes Decode gives after a
   --  non-BOS token and after BOS, each with whether Printable keeps it.
   procedure Dump_Decode
     (CP : Llamada.Model.Checkpoint; Tokenizer_Path : String);

   --  Piece "encode": the token ids Encode gives for hand-picked texts
   --  (with each combination of BOS and EOS for some), long texts, texts
   --  through a small hand-built vocabulary, and every vocabulary piece.
   procedure Dump_Encode
     (CP : Llamada.Model.Checkpoint; Tokenizer_Path : String);

end Llamada.Diagnostics;
