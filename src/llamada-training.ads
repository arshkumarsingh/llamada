with Llamada.Engine;
with Llamada.GPU;
with Llamada.Optimizer;

--  Training on one model's typed engine: the forward pass over a whole
--  sequence that keeps every activation the backward pass needs, the
--  loss, the backward pass, and train.py's optimizer step (the learning
--  rate schedule, gradient clipping and AdamW).
--
--  Forward computes, for each position, what Engine.Forward (run.c's
--  forward ()) computes for that position's token, with the same
--  operations in the same order, but layer by layer over the whole
--  sequence rather than position by position: position T of a layer needs
--  only that layer's keys and values at positions 0 .. T, which are
--  computed by then.  Each step runs for every position before the next,
--  on the CPU (the typed kernel a position at a time) or, given the
--  weights' copy on the GPU, wholly on the GPU (Llamada.GPU), the
--  activations kept there; each value is computed as run.c computes it
--  either way, bit for bit.  scripts/check.ps1, piece "sequence", compares
--  the logits with run.c's forward () and every stored activation with a
--  copy of it that records them; piece "gpu" does the same on the GPU.
generic
   with package E is new Llamada.Engine (<>);
package Llamada.Training is

   use E.S;
   use type E.Layer_Array_Ref;
   use type E.Vocab_Dim_Ref;
   use type GPU.Precision;

   --  Tokens (T) goes in at position T.
   type Token_Sequence is array (Position range <>) of Vocab_Index;

   --  One row per position.
   type Dim_Rows is array (Position range <>) of Dim_Vector;
   type Hidden_Rows is array (Position range <>) of Hidden_Vector;
   type Att_Rows is array (Position range <>) of Att_Vector;
   type Vocab_Rows is array (Position range <>) of Vocab_Vector;

   type KV_Rows is array (Position range <>) of KV_Vector;

   type Dim_Rows_Ref is access Dim_Rows;
   type KV_Rows_Ref is access KV_Rows;
   type Hidden_Rows_Ref is access Hidden_Rows;
   type Att_Rows_Ref is access Att_Rows;
   type Vocab_Rows_Ref is access Vocab_Rows;

   --  Matrices on the GPU, typed by shape as the host's are, so that a
   --  kernel call with the wrong ones does not compile.  Records, not
   --  types derived from GPU.Device_Matrix, which would inherit every GPU
   --  operation with all its matrices of one type (an activation passed
   --  as a weight would compile).
   type Dim_Dim_Device is record     --  Wq, Wo
      Matrix : GPU.Device_Matrix;
   end record;
   type KV_Dim_Device is record      --  Wk, Wv
      Matrix : GPU.Device_Matrix;
   end record;
   type Hidden_Dim_Device is record  --  W1, W3
      Matrix : GPU.Device_Matrix;
   end record;
   type Dim_Hidden_Device is record  --  W2
      Matrix : GPU.Device_Matrix;
   end record;
   type Vocab_Dim_Device is record   --  the classifier, the embedding
      Matrix : GPU.Device_Matrix;
   end record;
   type Dim_Device is record         --  a norm's weights, one row
      Matrix : GPU.Device_Matrix;
   end record;
   type Rope_Device is record        --  RoPE's cosines and sines
      Matrix : GPU.Device_Matrix;
   end record;

   --  Rows on the GPU, one a position, as the host's rows below.
   type Dim_Rows_Device is record
      Matrix : GPU.Device_Matrix;
   end record;
   type KV_Rows_Device is record     --  also the key and value caches
      Matrix : GPU.Device_Matrix;
   end record;
   type Hidden_Rows_Device is record
      Matrix : GPU.Device_Matrix;
   end record;
   type Vocab_Rows_Device is record
      Matrix : GPU.Device_Matrix;
   end record;
   type Att_Rows_Device is record
      Matrix : GPU.Device_Matrix;
   end record;

   --  A layer's activations on the GPU, as Layer_Activations.
   type Device_Layer_Activations is record
      X, Xb_Att, Q          : Dim_Rows_Device;
      Keys, Values          : KV_Rows_Device;
      Att                   : Att_Rows_Device;
      Xb_Out, X_Mid, Xb_FFN : Dim_Rows_Device;
      Hb, Hb2, H            : Hidden_Rows_Device;
   end record;

   type Device_Layer_Activations_Array is
     array (Layer_Index) of Device_Layer_Activations;

   --  All of them, with the last layer's output, its norm, the logits,
   --  scratch for Wo's and W2's outputs, and E: the loss's exponentials,
   --  which Backward turns into the logits' gradient.
   type Device_Activations is record
      Layers        : Device_Layer_Activations_Array;
      X_Out, X_Norm : Dim_Rows_Device;
      Xb            : Dim_Rows_Device;
      Logits, E     : Vocab_Rows_Device;
   end record;

   --  One layer's activations at every position, in the order Forward
   --  computes them.  Types don't tell the same-shaped fields apart (the
   --  six Dim_Rows, the three Hidden_Rows); the "sequence" check does.
   type Layer_Activations is record
      X      : Dim_Rows_Ref;     --  the residual stream into the layer
      Xb_Att : Dim_Rows_Ref;     --  its attention rmsnorm
      Q      : Dim_Rows_Ref;     --  queries, rotated
      Keys   : E.Cache_Ref;      --  keys, rotated, and values: what
      Values : E.Cache_Ref;      --  run.c's KV cache holds
      Att    : Att_Rows_Ref;     --  attention weights, 0 .. T per head
      Xb_Out : Dim_Rows_Ref;     --  attention's output, into Wo
      X_Mid  : Dim_Rows_Ref;     --  the residual stream after attention
      Xb_FFN : Dim_Rows_Ref;     --  its FFN rmsnorm
      Hb     : Hidden_Rows_Ref;  --  W1 x, the gate before SwiGLU
      Hb2    : Hidden_Rows_Ref;  --  W3 x, the up projection
      H      : Hidden_Rows_Ref;  --  SwiGLU's output, into W2
   end record;

   type Layer_Activations_Array is array (Layer_Index) of Layer_Activations;
   type Layer_Activations_Ref is access Layer_Activations_Array;

   type Activations is record
      Layers : Layer_Activations_Ref;
      X_Out  : Dim_Rows_Ref;    --  the residual stream after the last layer
      X_Norm : Dim_Rows_Ref;    --  its final rmsnorm, into the classifier
      Logits : Vocab_Rows_Ref;
      --  Scratch, a row a position: the keys and values before they go
      --  into the cache, and Wo's and W2's outputs.
      K_Rows  : KV_Rows_Ref;
      V_Rows  : KV_Rows_Ref;
      Xb_Rows : Dim_Rows_Ref;
      --  This task's room on the GPU and its activations there, made when
      --  it first goes there; On_Device says where the last Forward ran.
      Device    : GPU.Workspace;
      Dev       : Device_Activations;
      On_Device : Boolean := False;
      --  After a Loss on the GPU, its targets, the first Loss_Count of
      --  Loss_Targets: Dev.E then holds their exponentials, which a
      --  Backward with the same targets uses instead of computing them
      --  again.  0 after a Forward or a Backward.
      Loss_Count   : Natural := 0;
      Loss_Targets : Token_Sequence (Position) :=
        (others => Vocab_Index'First);
   end record;

   --  Room for a whole context (every position), zero-filled.
   procedure Allocate (A : out Activations);

   --  One layer's weights on the GPU, as E.Layer_Weights.
   type Device_Layer is record
      RMS_Att, RMS_FFN : Dim_Device;
      Wq, Wo           : Dim_Dim_Device;
      Wk, Wv           : KV_Dim_Device;
      W1, W3           : Hidden_Dim_Device;
      W2               : Dim_Hidden_Device;
   end record;

   type Device_Layer_Array is array (Layer_Index) of Device_Layer;

   --  The model on the GPU, with RoPE's cosines and sines (Math.Cos and
   --  Math.Sin of Math.Rope_Angle, computed on the CPU, as Rope takes
   --  them).  The classifier is the embedding when the model ties them.
   --  How: how the matmuls of a Forward and a Backward with it compute
   --  (GPU.Precision): Exact gives the CPU's bits, TF32 and TF32x3 don't.
   type Device_Weights is record
      Layers     : Device_Layer_Array;
      Embedding  : Vocab_Dim_Device;
      RMS_Final  : Dim_Device;
      Classifier : Vocab_Dim_Device;
      Rope       : Rope_Device;
      How        : GPU.Precision;
   end record;

   --  W, copied to the GPU (GPU.Open first), its matmuls to compute as
   --  How.  It doesn't follow later changes to W: Refresh after an
   --  optimizer step.
   procedure Upload
     (W : E.Weights; D : out Device_Weights; How : GPU.Precision)
     with Pre => W.Layers /= null and then GPU.Is_Open
                 and then (How = GPU.Exact or else GPU.Has_Tensor_Cores);

   --  Run Tokens through the model, Tokens (T) at position T, keeping every
   --  activation at positions Tokens'Range; later rows keep what they
   --  held.  A.Logits (T) is then what Engine.Forward leaves for
   --  Tokens (T) at T after positions 0 .. T - 1.  On, when not null, runs
   --  the whole pass on the GPU with its copy of W (Upload), the
   --  activations kept there (A.Dev), A's own left alone: Download copies
   --  them back.
   procedure Forward
     (W      : E.Weights;
      A      : in out Activations;
      Tokens : Token_Sequence;
      On     : access constant Device_Weights := null)
     with Pre => Tokens'Length > 0
                 and then Tokens'First = Position'First
                 and then W.Layers /= null
                 and then A.Layers /= null
                 and then (On = null or else GPU.Is_Open);

   --  Copy every activation of a Forward on the GPU into A's own, as a
   --  Forward on the CPU would have left them (for the checks).
   procedure Download (A : Activations)
     with Pre => A.On_Device and then A.Layers /= null;

   type Position_Values is array (Position range <>) of Real;

   --  The loss of Forward's last run against Targets, Targets (T) being
   --  the token that should follow position T (train.py's y = chunk[1:]
   --  for x = chunk[:-1]): model.py's F.cross_entropy at each position
   --  (Losses), and their mean (Mean, summed in Long_Float).  Not
   --  implemented: model.py's ignore_index (-1), which train.py's windows
   --  never produce.  scripts/check.ps1, piece "loss", checks it against
   --  model.py.  After a Forward on the GPU, on the GPU (each position's
   --  log on the host), with the same bits.
   procedure Loss
     (A       : in out Activations;
      Targets : Token_Sequence;
      Losses  : out Position_Values;
      Mean    : out Real)
     with Pre => Targets'Length > 0
                 and then Targets'First = Position'First
                 and then Losses'First = Targets'First
                 and then Losses'Last = Targets'Last
                 and then A.Logits /= null;

   --  Gradients have the weights' shapes, so they are an E.Weights:
   --  Allocate_Gradients makes a zero-filled one for W, whose Classifier
   --  is its own Token_Embedding when W's is (model.py's tied weights),
   --  so the classifier's gradient adds into the embedding's.
   procedure Allocate_Gradients (W : E.Weights; G : out E.Weights)
     with Pre => W.Layers /= null;

   --  Backward's scratch on the GPU, as Backward_State's.
   type Device_Backward_State is record
      DX, DM, D1, D2, D3, DQ : Dim_Rows_Device;
      DKeys, DValues         : KV_Rows_Device;
      DS                     : Att_Rows_Device;
      DH, DHb, DHb2          : Hidden_Rows_Device;
   end record;

   --  Backward's scratch: one layer's gradients at every position.
   type Backward_State is record
      DX         : Dim_Rows_Ref;     --  the residual stream's, into a layer
      DX_Mid     : Dim_Rows_Ref;     --  and after its attention block
      DQ         : Dim_Rows_Ref;     --  the queries', rotated, then not
      DKeys      : E.Cache_Ref;      --  the cached keys' and values',
      DValues    : E.Cache_Ref;      --  added over the positions reading
      DAtt       : E.Att_Ref;        --  Attention_Backward's scratch
      --  The rest a row a position, as each step runs for every position
      --  before the next (as Forward's do).
      DLogits    : Vocab_Rows_Ref;
      D1, D2, D3 : Dim_Rows_Ref;
      DK, DV     : KV_Rows_Ref;
      DH         : Hidden_Rows_Ref;
      DHb        : Hidden_Rows_Ref;
      DHb2       : Hidden_Rows_Ref;
      --  The same on the GPU, made when a Backward first runs there (the
      --  logits' gradient is A.Dev.E's).
      Dev        : Device_Backward_State;
      On_Device  : Boolean := False;
   end record;

   procedure Allocate (B : out Backward_State);

   --  The gradients on the GPU, shaped as Device_Weights (no RoPE
   --  table): the classifier's is the embedding's own when the model ties
   --  them.  A Backward on the GPU adds into them.
   type Device_Gradients is record
      Layers     : Device_Layer_Array;
      Embedding  : Vocab_Dim_Device;
      RMS_Final  : Dim_Device;
      Classifier : Vocab_Dim_Device;
   end record;

   --  Zero-filled, for a model shaped as W.
   procedure Allocate (W : E.Weights; DG : out Device_Gradients)
     with Pre => W.Layers /= null and then GPU.Is_Open;

   --  DG := 0; Into := Into + DG; G := DG, on Space's stream.
   procedure Zero (DG : Device_Gradients; Space : GPU.Workspace)
     with Pre => GPU.Is_Open and then GPU.Is_Created (Space);
   procedure Add
     (Into : Device_Gradients; DG : Device_Gradients; Space : GPU.Workspace)
     with Pre => GPU.Is_Open and then GPU.Is_Created (Space);
   procedure Download
     (DG : Device_Gradients; G : E.Weights; Space : GPU.Workspace)
     with Pre => GPU.Is_Open and then GPU.Is_Created (Space)
                 and then G.Layers /= null;

   --  W, copied again to D after W changed (an optimizer step).
   procedure Refresh (W : E.Weights; D : Device_Weights)
     with Pre => W.Layers /= null and then GPU.Is_Open;

   --  Add into G the gradient, with respect to every weight in W, of the
   --  mean of Loss over Targets'Range, after Forward's last run on
   --  Tokens left A: model.py's loss.backward ().  A second call adds
   --  another sequence's on top, as PyTorch's .grad does without
   --  zero_grad.  scripts/check.ps1, piece "gradients", checks it against
   --  model.py in float64.  Count, when not 0, is the number of positions
   --  the mean is over instead: a batch's, of which this sequence is a
   --  part (piece "training").
   --  On and DG, when not null, run it on the GPU, after a Forward there,
   --  with On's copy of W: the gradients are then added into DG, and G is
   --  left alone.  The same bits either way.
   procedure Backward
     (W       : E.Weights;
      A       : in out Activations;
      Tokens  : Token_Sequence;
      Targets : Token_Sequence;
      G       : E.Weights;
      B       : in out Backward_State;
      Count   : Natural := 0;
      On      : access constant Device_Weights := null;
      DG      : access constant Device_Gradients := null)
     with Pre => Tokens'Length > 0
                 and then (On = null) = (DG = null)
                 and then (On = null or else A.On_Device)
                 and then Tokens'First = Position'First
                 and then Targets'First = Tokens'First
                 and then Targets'Last = Tokens'Last
                 and then W.Layers /= null
                 and then G.Layers /= null
                 and then A.Layers /= null
                 and then B.DX /= null;

   --  Set every gradient of G to 0, each tensor once (a tied model's
   --  classifier is its embedding): what zero_grad () leaves.
   procedure Zero_Gradients (G : E.Weights)
     with Pre => G.Layers /= null;

   --  Into := Into + G, element by element, each tensor once: Into and G
   --  must both be tied or both untied.
   procedure Add_Gradients (Into : E.Weights; G : E.Weights)
     with Pre => Into.Layers /= null and then G.Layers /= null
                 and then (Into.Classifier = Into.Token_Embedding)
                          = (G.Classifier = G.Token_Embedding);

   --  train.py's learning-rate schedule, get_lr: linear warmup from 0,
   --  then cosine decay to Min_LR at LR_Decay_Iters, Min_LR after.
   type Schedule is record
      Learning_Rate  : Long_Float := 5.0E-4;
      Warmup_Iters   : Natural := 1000;
      LR_Decay_Iters : Natural := 100_000;
      Min_LR         : Long_Float := 0.0;
   end record;

   function Learning_Rate (S : Schedule; Iter : Natural) return Long_Float
     with Pre => S.LR_Decay_Iters > S.Warmup_Iters;

   --  torch.nn.utils.clip_grad_norm_ (parameters, Max_Norm), as train.py
   --  calls it before each step: the 2-norm of every gradient together
   --  (each tensor once), summed in Long_Float, and every gradient
   --  multiplied by min (1, Max_Norm / (Norm + 1e-6)), rounded to float.
   procedure Clip_Gradients
     (G : E.Weights; Max_Norm : Long_Float; Norm : out Long_Float)
     with Pre => G.Layers /= null and then Max_Norm > 0.0;

   --  train.py's AdamW settings, with torch.optim.AdamW's default eps.
   type AdamW_Settings is record
      Beta1        : Long_Float := 0.9;
      Beta2        : Long_Float := 0.95;
      Eps          : Long_Float := 1.0E-8;
      Weight_Decay : Long_Float := 0.1;
   end record;

   --  The optimizer's state: each parameter's first and second moments
   --  (shaped as gradients are, the tied tensor once) and the steps taken.
   type Optimizer_State is record
      M, V : E.Weights;
      Step : Natural := 0;
   end record;

   procedure Allocate (W : E.Weights; S : out Optimizer_State)
     with Pre => W.Layers /= null;

   --  One step's constants for one weight decay, from Python's doubles
   --  as torch.optim.AdamW computes them, each rounded to float.
   function Constants
     (Settings     : AdamW_Settings;
      LR           : Long_Float;
      Weight_Decay : Long_Float;
      Step         : Positive) return Optimizer.Step_Constants;

   --  optimizer.step (): one AdamW step of every parameter at learning
   --  rate LR, each tensor once, the matrices with Settings.Weight_Decay
   --  and the norms' weights with none, as model.py's
   --  configure_optimizers groups them (by dimension).
   procedure Step
     (W        : E.Weights;
      G        : E.Weights;
      S        : in out Optimizer_State;
      LR       : Long_Float;
      Settings : AdamW_Settings)
     with Pre => W.Layers /= null and then G.Layers /= null
                 and then S.M.Layers /= null;

end Llamada.Training;
