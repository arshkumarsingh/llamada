with Interfaces;
with System;

private with Llamada.CUDA;

--  Kernels on the GPU, written in PTX and run through Llamada.CUDA, each
--  computing what its CPU counterpart computes, bit for bit: the same
--  sums in the same order, each operation rounded on its own (PTX's .rn
--  forms, which the driver never fuses).  scripts/check.ps1, piece "gpu",
--  compares them with run.c and with the CPU.  After Open, any task may
--  call them: each makes the context current in its task first.
package Llamada.GPU is

   --  Open the device and load the kernels; raises CUDA.No_GPU or
   --  CUDA.CUDA_Error.  Once open, calling it does nothing.
   procedure Open;

   function Is_Open return Boolean;

   --  run.c's matmul on the GPU: Xout (i) is the sum over j of
   --  W (i, j) * X (j), one thread a row.  W and X go to the device and
   --  Xout comes back on each call; a W of 2 GiB or more raises
   --  CUDA.CUDA_Error.
   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix)
     with Pre => Is_Open
                 and then Xout'Length > 0
                 and then W'Length (1) = Xout'Length
                 and then W'Length (2) = X'Length;

   --  A matrix kept on the device, Rows by Cols, row-major as Matrix is.
   type Device_Matrix is private;

   function Rows (M : Device_Matrix) return Natural;
   function Cols (M : Device_Matrix) return Natural;

   --  Rows First .. First + Count - 1 of M: the same device memory, not a
   --  copy (CUDA.Part), so that a kernel writing into them writes into M,
   --  as run.c computes a position's key and value straight into their
   --  cache rows.  Kernels take it as they take any matrix of Count rows.
   function Rows_Of
     (M : Device_Matrix; First : Natural; Count : Positive)
      return Device_Matrix
     with Pre  => First <= Rows (M) and then Count <= Rows (M) - First,
          Post => Rows (Rows_Of'Result) = Count
                  and then Cols (Rows_Of'Result) = Cols (M);

   --  Copy the Rows by Cols floats at From (a Matrix's, or a typed one's
   --  with the same layout) to the device, into M.
   procedure Upload
     (M : out Device_Matrix; From : System.Address; Rows, Cols : Positive)
     with Pre => Is_Open;

   --  Copy them to M again, M's shape, after the floats at From changed.
   procedure Refresh (M : Device_Matrix; From : System.Address)
     with Pre => Is_Open and then Rows (M) > 0;

   --  A Rows by Cols matrix on the device, all 0.0: for gradients.
   procedure Allocate_Zero (M : out Device_Matrix; Rows, Cols : Positive)
     with Pre => Is_Open;

   --  A task's own room on the device: a stream (CUDA.Stream), so that
   --  its work doesn't wait on other tasks', and scratch that grows to
   --  fit and is kept, so that a call allocates nothing.  Each task that
   --  uses the GPU needs its own.
   type Workspace is private;

   function Is_Created (Space : Workspace) return Boolean;

   procedure Create (Space : out Workspace)
     with Pre => Is_Open, Post => Is_Created (Space);

   --  How the matmuls below compute.  Exact: each sum in the CPU's order
   --  and rounding.  TF32x3 ("3xTF32"), on the tensor cores: each float
   --  split into two TF32s (10 bits after the point, float's 23), hi and
   --  what hi leaves out, three of their four products added, 8 terms at
   --  a time, each 8 added in float to the running sum: about float's
   --  accuracy, not its bits.  Piece "tf32" holds every element within a
   --  bound derived for it, and whole passes within the CPU's tolerances
   --  of float64.  (Plain TF32, hi alone, as train.py's torch computes
   --  with allow_tf32, came to 2.9e-2 in the logits and 2.3e-3 in the mean
   --  loss, where those tolerances are 1e-4 and 1e-5: not kept.)
   type Precision is (Exact, TF32x3);

   --  The chunk of a split sum on the tensor cores, in terms (a multiple
   --  of their 32): its sum's error grows with it, and the chunks' sums
   --  are added in double.
   Split_Terms : constant := 512;

   --  TF32x3 needs compute capability 8.0 or more.
   function Has_Tensor_Cores return Boolean
     with Pre => Is_Open;

   --  The matmuls on Space use How; Exact until set.
   procedure Set_Precision (Space : Workspace; How : Precision)
     with Pre => Is_Open and then Is_Created (Space)
                 and then (How = Exact or else Has_Tensor_Cores);

   --  Into := Into + From, element by element; the same shape.
   procedure Add (Into, From : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Rows (Into) = Rows (From)
                 and then Cols (Into) = Cols (From);

   --  M := 0.0.
   procedure Zero (M : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  Copy M to the Rows by Cols floats at To.
   procedure Download
     (To : System.Address; M : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  The training step's exp: what this CPU's expf gives (MinGW's, through
   --  the x87), computed on the GPU; Llamada.GPU.Step_PTX says how.  For
   --  the floats whose bits are First, First + 1, ..., First + Count - 1,
   --  the bits of their exp go to the Count 32-bit words at To ("gpu_exp"
   --  compares every float's with the CPU's).
   procedure Exp_All
     (To    : System.Address;
      First : Interfaces.Unsigned_32;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  run.c's matmul for Count positions at once, on rows of positions on
   --  the device: Xout's row t := M times X's row t, each output summed
   --  as Matmul sums it (run.c's order and rounding), a block a row of M
   --  and 64 positions.  The backward pass's: DX's row t := M' times DY's
   --  row t, as Kernels.Matmul_Backward_Input computes it (a sum in
   --  double over M's rows in order, clamped to +-1e300 after each term,
   --  then rounded to float, to the largest float where C gives an
   --  infinity: Math.To_Real), a block a position and 64 columns; and
   --  DW (i, j) += DY's element i times X's element j for each row t in
   --  order, as Kernels.Matmul_Backward_Weights adds them, a block a row
   --  of DW and 64 columns.  Embedding_Backward: for t = 0, 1, ... in
   --  order, row Tokens (t) of DE += DX's row t, Space's tokens.  With
   --  Space's precision TF32x3, the three matmuls run on the tensor cores
   --  instead (Llamada.GPU.TF32_PTX): the same sums, but added in blocks
   --  of 8 terms, and a sum of more than Split_Terms terms in chunks of
   --  Split_Terms, whose sums are added in double.
   procedure Matmul_Rows
     (Xout  : Device_Matrix;
      X     : Device_Matrix;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (X) = Cols (M) and then Cols (Xout) = Rows (M)
                 and then Rows (X) >= Count and then Rows (Xout) >= Count;
   procedure Matmul_Backward_Input_Rows
     (DX    : Device_Matrix;
      DY    : Device_Matrix;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DY) = Rows (M) and then Cols (DX) = Cols (M)
                 and then Rows (DY) >= Count and then Rows (DX) >= Count;
   procedure Matmul_Backward_Weights_Rows
     (DW    : Device_Matrix;
      DY    : Device_Matrix;
      X     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DY) = Rows (DW) and then Cols (X) = Cols (DW)
                 and then Rows (DY) >= Count and then Rows (X) >= Count;

   --  For t = 0, 1, ... in order, row Tokens (t) of DE += DX's row t,
   --  Space's tokens.
   procedure Embedding_Backward
     (DE    : Device_Matrix;
      DX    : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DX) = Cols (DE) and then Rows (DX) >= Count;

   --  X's row t := E's row Tokens (t), Space's tokens.
   procedure Embed_Rows
     (X     : Device_Matrix;
      E     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (X) = Cols (E) and then Rows (X) >= Count;

   --  Kernels.RMS_Norm (O (t), X (t), Weight) for each row, Weight one row.
   procedure RMS_Norm_Rows
     (O      : Device_Matrix;
      X      : Device_Matrix;
      Weight : Device_Matrix;
      Count  : Positive;
      Space  : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (O) = Cols (X) and then Cols (Weight) = Cols (X)
                 and then Rows (X) >= Count and then Rows (O) >= Count;

   --  Kernels.Rope (Q (t), K (t), t, Head_Size) for each row, or with
   --  Backward, Kernels.Rope_Backward.  Table's row t holds, for each
   --  pair of a head, the cosine and sine Rope takes at position t
   --  (Head_Size floats a row).
   procedure Rope_Rows
     (Q         : Device_Matrix;
      K         : Device_Matrix;
      Table     : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Backward  : Boolean;
      Space     : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (K) <= Cols (Q)
                 and then Cols (Table) = Head_Size
                 and then Rows (Table) >= Count
                 and then Rows (Q) >= Count and then Rows (K) >= Count;

   --  Kernels.Attention (Xb (t), Att (t), Q (t), Keys, Values, First + t,
   --  Head_Size) for t = 0 .. Count - 1: Keys and Values one row a
   --  position (the cache), Att's rows a span of Rows (Keys) a head.  Row t
   --  of Xb, Att and Q is position First + t's: a sequence's every
   --  position from 0, or a later position on its own (Device_Engine).
   procedure Attention_Rows
     (Xb        : Device_Matrix;
      Att       : Device_Matrix;
      Q         : Device_Matrix;
      Keys      : Device_Matrix;
      Values    : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Space     : Workspace;
      First     : Natural := 0)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (Xb) = Cols (Q)
                 and then Cols (Q) mod Head_Size = 0
                 and then Cols (Keys) mod Head_Size = 0
                 and then Cols (Values) = Cols (Keys)
                 and then Cols (Att) = (Cols (Q) / Head_Size) * Rows (Keys)
                 and then First <= Rows (Keys)
                 and then Count <= Rows (Keys) - First;

   --  Into's rows := A's + B's, element by element (Into may be A).
   procedure Add_Rows
     (Into  : Device_Matrix;
      A     : Device_Matrix;
      B     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (A) = Cols (Into)
                 and then Cols (B) = Cols (Into)
                 and then Rows (Into) >= Count;

   --  H's rows := Kernels.SwiGLU of Hb's (copied) with Hb2's.
   procedure SwiGLU_Rows
     (H     : Device_Matrix;
      Hb    : Device_Matrix;
      Hb2   : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (Hb) = Cols (H) and then Cols (Hb2) = Cols (H)
                 and then Rows (H) >= Count;

   --  Kernels.RMS_Norm_Backward (DX (t), DWeight, DOut (t), X (t), Weight)
   --  for t = 0 .. Count - 1 in order: DWeight (one row) added into.
   procedure RMS_Norm_Backward_Rows
     (DX      : Device_Matrix;
      DWeight : Device_Matrix;
      DOut    : Device_Matrix;
      X       : Device_Matrix;
      Weight  : Device_Matrix;
      Count   : Positive;
      Space   : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DX) = Cols (X)
                 and then Cols (DOut) = Cols (X)
                 and then Cols (Weight) = Cols (X)
                 and then Cols (DWeight) = Cols (X)
                 and then Rows (X) >= Count and then Rows (DX) >= Count;

   --  Kernels.SwiGLU_Backward for each row.
   procedure SwiGLU_Backward_Rows
     (DHb   : Device_Matrix;
      DHb2  : Device_Matrix;
      DH    : Device_Matrix;
      Hb    : Device_Matrix;
      Hb2   : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DHb2) = Cols (DHb)
                 and then Cols (DH) = Cols (DHb)
                 and then Cols (Hb) = Cols (DHb)
                 and then Cols (Hb2) = Cols (DHb)
                 and then Rows (DHb) >= Count;

   --  Kernels.Attention_Backward (DQ (t), DKeys, DValues, DS (t),
   --  DXb (t), Att (t), Q (t), Keys, Values, t, Head_Size) for t = 0 ..
   --  Count - 1 in order, as Attention_Rows lays them out: DKeys and
   --  DValues are added into (zero them first); DS, shaped as Att, gets
   --  each position's ds.
   procedure Attention_Backward_Rows
     (DQ        : Device_Matrix;
      DKeys     : Device_Matrix;
      DValues   : Device_Matrix;
      DS        : Device_Matrix;
      DXb       : Device_Matrix;
      Att       : Device_Matrix;
      Q         : Device_Matrix;
      Keys      : Device_Matrix;
      Values    : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Space     : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Cols (DQ) = Cols (Q) and then Cols (DXb) = Cols (Q)
                 and then Cols (Q) mod Head_Size = 0
                 and then Cols (Keys) mod Head_Size = 0
                 and then Cols (Values) = Cols (Keys)
                 and then Cols (DKeys) = Cols (Keys)
                 and then Cols (DValues) = Cols (Keys)
                 and then Cols (Att) = (Cols (Q) / Head_Size) * Rows (Keys)
                 and then Cols (DS) = Cols (Att)
                 and then Rows (Keys) >= Count;

   --  The rest of the training step, its data kept on the device: rows of
   --  positions in Device_Matrix's (row t is position t), and the window's
   --  tokens in Space.  Each kernel keeps the CPU's order and rounding, so
   --  each gives the CPU's bits ("gpu_step" compares them).  These put
   --  their work on Space's stream and return without waiting for it: the
   --  stream runs it in order, and what copies to the host waits.

   --  Wait until everything put on Space's stream has run.
   procedure Synchronize (Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  The window's input tokens, or its targets, Count 32-bit words.
   procedure Upload_Tokens
     (Tokens : System.Address;
      Count  : Positive;
      Space  : Workspace)
     with Pre => Is_Open and then Is_Created (Space);
   procedure Upload_Targets
     (Targets : System.Address;
      Count   : Positive;
      Space   : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  Kernels.Cross_Entropy's work for Count rows of Logits against
   --  Space's targets: each row's largest logit, the sum in double of
   --  E (t, j) := exp (Logits (t, j) - largest) in the vocabulary's order,
   --  and the target's logit minus the largest.  E keeps the exponentials
   --  for Cross_Entropy_Backward_Rows.
   procedure Cross_Entropy_Rows
     (E      : Device_Matrix;
      Logits : Device_Matrix;
      Count  : Positive;
      Space  : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Rows (Logits) >= Count
                 and then Rows (E) = Rows (Logits)
                 and then Cols (E) = Cols (Logits);

   --  Copy Cross_Entropy_Rows' sums (Count doubles) and shifted target
   --  logits (Count floats) to the host, once it has run: Training ends
   --  each position's loss there, with Math.Log, as Cross_Entropy does.
   procedure Loss_Values
     (Sums    : System.Address;
      Shifted : System.Address;
      Count   : Positive;
      Space   : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  Kernels.Cross_Entropy_Backward for Count rows, N the positions the
   --  mean is over: D holds Cross_Entropy_Rows' exponentials and becomes
   --  the logits' gradient.
   procedure Cross_Entropy_Backward_Rows
     (D     : Device_Matrix;
      Count : Positive;
      N     : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Rows (D) >= Count;

private

   type Device_Matrix is record
      Data : CUDA.Buffer;
      Rows : Natural := 0;
      Cols : Natural := 0;
   end record;

   type Workspace_Record is record
      On      : CUDA.Stream;
      How     : Precision := Exact;
      Partial : CUDA.Buffer;   --  split sums' chunks (TF32_PTX)
      A       : CUDA.Buffer;   --  Exp_All's scratch, grown to fit
      --  The window's tokens and targets, and per position of the loss,
      --  the largest logit, the sum and the shifted target logit.
      Tokens, Targets      : CUDA.Buffer;
      Max, Sums, Shifted   : CUDA.Buffer;
      Scales               : CUDA.Buffer;  --  RMS_Norm_Backward_Rows'
   end record;

   type Workspace is access Workspace_Record;

end Llamada.GPU;
