--  The numeric building blocks of the forward pass, each a line-for-line
--  port of run.c: RMS_Norm, Matmul and Softmax of its functions of those
--  names, Rope, Attention and SwiGLU of code forward () has inline.  To
--  match run.c bit for bit they keep its loop order and grouping and
--  accumulate in Real, as C does in float.
--
--  Generic over the index types, so that each dimension of the model can
--  have a type of its own (Llamada.Shapes): then a matmul whose weights,
--  input and output don't belong together is a compile error, not a
--  precondition that only development builds check.  Llamada.Kernels
--  instantiates them all over Natural, for code that has no shapes.
--
--  Arrays may have any bounds (a KV-cache row, one head's span), so the
--  bodies index relative to 'First, with offsets in each index type's
--  'Base.  The preconditions are the shape rules C leaves to the caller;
--  with typed indices they still guard lengths, as slices of one type
--  can differ in length.
--
--  In SPARK: GNATprove proves every index, range, overflow, division and
--  initialization check in these bodies, for the instances in
--  Llamada.Kernels and, through Llamada.Kernel_Proofs, for the typed ones
--  of Llamada.Shapes with any valid Config.  The float overflow checks it
--  cannot prove (sums and products of unbounded activations) are
--  justified one by one in the body: run.c computes the same IEEE
--  arithmetic, and development builds' validity checks raise on an
--  infinity.
package Llamada.Generic_Kernels
  with SPARK_Mode
is

   --  Kernels on one vector shape.
   generic
      type Index is range <>;
      type Vector_Type is array (Index range <>) of Real;
   package Vector_Ops is

      --  run.c's rmsnorm:
      --    O := Weight * (X / sqrt (mean (X ** 2) + 1.0E-5))
      procedure RMS_Norm (O : out Vector_Type; X, Weight : Vector_Type)
        with Pre => X'Length in 1 .. Max_Length
                    and then O'Length = X'Length
                    and then Weight'Length = X'Length;

      --  The same, in place, for run.c's final rmsnorm (x, x, ...).  A
      --  separate procedure, because passing one array as both O and X
      --  would rely on how the compiler chooses to pass parameters.
      procedure RMS_Norm (X : in out Vector_Type; Weight : Vector_Type)
        with Pre => X'Length in 1 .. Max_Length
                    and then Weight'Length = X'Length;

      --  run.c's softmax, in place: X := exp (X - max X) / sum.
      --  Subtracting the maximum first keeps every exponent <= 0, so
      --  nothing overflows.
      procedure Softmax (X : in out Vector_Type)
        with Pre => X'Length in 1 .. Max_Length;

      --  The FFN's SwiGLU, as forward () in run.c does it inline, in place:
      --    Hb := silu (Hb) * Hb2,  silu (x) = x * (1 / (1 + exp (-x)))
      --  Hb is the gate projection (W1 x) and Hb2 the up projection (W3 x).
      procedure SwiGLU (Hb : in out Vector_Type; Hb2 : Vector_Type)
        with Pre => Hb'Length <= Max_Length and then Hb2'Length = Hb'Length;

      --  The cross-entropy of Logits against Target, -log (softmax
      --  (Logits) (Target)): model.py's F.cross_entropy at one position.
      --  Computed as log-softmax is, (Logits (Target) - max) - log (sum
      --  of exp (Logits (I) - max)), then negated.  Not in run.c; the
      --  sum is accumulated in Long_Float, so the result is good to a few
      --  ulps however long the vector ("loss" in scripts/check.ps1 holds
      --  it to that, against the exact value).
      function Cross_Entropy
        (Logits : Vector_Type; Target : Index) return Real
        with Pre => Logits'Length in 1 .. Max_Length
                    and then Target in Logits'Range;

      --  Backward kernels: the gradient of the loss with respect to a
      --  kernel's inputs, given its gradient with respect to the kernel's
      --  output.  Not in run.c; checked against model.py's operations
      --  ("backward" in scripts/check.ps1).

      --  The gradient of Cross_Entropy (Logits, Target) / Count with
      --  respect to Logits, as model.py's F.cross_entropy gives it for the
      --  mean over Count positions:
      --    DLogits := (softmax (Logits) - one_hot (Target)) / Count
      --  The softmax as Cross_Entropy computes it: exp (x - max) in float,
      --  divided by the sum, which is accumulated in Long_Float.
      procedure Cross_Entropy_Backward
        (DLogits : out Vector_Type;
         Logits  : Vector_Type;
         Target  : Index;
         Count   : Positive)
        with Pre => Logits'Length in 1 .. Max_Length
                    and then DLogits'Length = Logits'Length
                    and then Target in Logits'Range;

      --  Backward of RMS_Norm (O, X, Weight): given DOut, the gradient
      --  with respect to O, set DX to the gradient with respect to X, and
      --  add the gradient with respect to Weight into DWeight.  With s the
      --  inverse RMS of X as RMS_Norm computes it, n = X'Length and
      --  D = sum over k of (DOut (k) * Weight (k)) * X (k):
      --    DWeight (j) += DOut (j) * (s * X (j))
      --    DX (j)      := s * (Weight (j) * DOut (j)) - X (j) * (s**3 * D / n)
      procedure RMS_Norm_Backward
        (DX      : out Vector_Type;
         DWeight : in out Vector_Type;
         DOut    : Vector_Type;
         X       : Vector_Type;
         Weight  : Vector_Type)
        with Pre => X'Length in 1 .. Max_Length
                    and then DX'Length = X'Length
                    and then DWeight'Length = X'Length
                    and then DOut'Length = X'Length
                    and then Weight'Length = X'Length;

      --  Backward of SwiGLU (Hb, Hb2), Hb being the gate before it: given
      --  DH, the gradient with respect to SwiGLU's output, set DHb and DHb2
      --  to the gradients with respect to the gate and the up projection.
      --  With x = Hb (j), s = sigmoid (x) as SwiGLU computes it, and silu's
      --  derivative grouped as PyTorch's silu backward groups it:
      --    DHb2 (j) := DH (j) * (x * s)
      --    DHb (j)  := (DH (j) * Hb2 (j)) * (s * (1 + x * (1 - s)))
      procedure SwiGLU_Backward
        (DHb  : out Vector_Type;
         DHb2 : out Vector_Type;
         DH   : Vector_Type;
         Hb   : Vector_Type;
         Hb2  : Vector_Type)
        with Pre => Hb'Length <= Max_Length
                    and then DHb'Length = Hb'Length
                    and then DHb2'Length = Hb'Length
                    and then DH'Length = Hb'Length
                    and then Hb2'Length = Hb'Length;

   end Vector_Ops;

   --  run.c's matmul: Xout := W * X, where W (D, N) maps N inputs to D
   --  outputs.  C passes n and d separately; here they are W's bounds,
   --  and W's index types are Xout's and X's.
   generic
      type Out_Index is range <>;
      type In_Index is range <>;
      type Out_Vector is array (Out_Index range <>) of Real;
      type In_Vector is array (In_Index range <>) of Real;
      type Weights is array (Out_Index range <>, In_Index range <>) of Real;
   procedure Matmul (Xout : out Out_Vector; X : In_Vector; W : Weights)
     with Pre => Xout'Length <= Max_Length
                 and then X'Length <= Max_Length
                 and then W'Length (1) = Xout'Length
                 and then W'Length (2) = X'Length;

   --  Backward of Matmul (Xout, X, W) for its input: DX := W' * DXout,
   --  DX (j) being the sum over i of W (i, j) * DXout (i), its terms in the
   --  order of i, summed in Long_Float and rounded once.  The terms often
   --  nearly cancel (the loss's gradient sums to zero over the
   --  vocabulary), and summed in float, the classifier's 32,000 of them
   --  lost 2e-4 of the result, which reached every weight's gradient.
   generic
      type Out_Index is range <>;
      type In_Index is range <>;
      type Out_Vector is array (Out_Index range <>) of Real;
      type In_Vector is array (In_Index range <>) of Real;
      type Weights is array (Out_Index range <>, In_Index range <>) of Real;
   procedure Matmul_Backward_Input
     (DX : out In_Vector; DXout : Out_Vector; W : Weights)
     with Pre => DXout'Length <= Max_Length
                 and then DX'Length <= Max_Length
                 and then W'Length (1) = DXout'Length
                 and then W'Length (2) = DX'Length;

   --  And for its weights: DW (i, j) += DXout (i) * X (j).  Called once per
   --  position, it adds the positions' terms in their order.
   generic
      type Out_Index is range <>;
      type In_Index is range <>;
      type Out_Vector is array (Out_Index range <>) of Real;
      type In_Vector is array (In_Index range <>) of Real;
      type Weights is array (Out_Index range <>, In_Index range <>) of Real;
   procedure Matmul_Backward_Weights
     (DW : in out Weights; DXout : Out_Vector; X : In_Vector)
     with Pre => DXout'Length <= Max_Length
                 and then X'Length <= Max_Length
                 and then DW'Length (1) = DXout'Length
                 and then DW'Length (2) = X'Length;

   --  Rotary position embedding, as forward () in run.c does it inline:
   --  each pair (I, I + 1) of Q and K turns by the angle
   --    Pos * 10000 ** (-(I mod Head_Size) / Head_Size)
   --  so pairs early in a head spin fast with position and late ones
   --  slowly.  K may be shorter than Q (fewer key/value heads, as in
   --  multi-query attention); Q's remaining pairs are then rotated alone.
   generic
      type Q_Index is range <>;
      type Q_Vector is array (Q_Index range <>) of Real;
      type K_Index is range <>;
      type K_Vector is array (K_Index range <>) of Real;
   procedure Rope
     (Q         : in out Q_Vector;
      K         : in out K_Vector;
      Pos       : Natural;
      Head_Size : Positive)
     with Pre => Head_Size mod 2 = 0
                 and then Head_Size <= Max_Length
                 and then Pos <= Max_Length
                 and then Q'First >= 0
                 and then K'First >= 0
                 and then Q'Length <= Max_Length
                 and then K'Length <= Q'Length
                 and then Q'Length mod Head_Size = 0
                 and then K'Length mod Head_Size = 0;

   --  Backward of Rope (Q, K, Pos, Head_Size): DQ and DK, the gradients
   --  with respect to the rotated Q and K, become in place the gradients
   --  with respect to Q and K before it.  A rotation's transpose turns the
   --  other way: each pair turns by minus Rope's angle, with the same
   --  cosine and the sine negated (exact), so with Rope's products.
   generic
      type Q_Index is range <>;
      type Q_Vector is array (Q_Index range <>) of Real;
      type K_Index is range <>;
      type K_Vector is array (K_Index range <>) of Real;
   procedure Rope_Backward
     (DQ        : in out Q_Vector;
      DK        : in out K_Vector;
      Pos       : Natural;
      Head_Size : Positive)
     with Pre => Head_Size mod 2 = 0
                 and then Head_Size <= Max_Length
                 and then Pos <= Max_Length
                 and then DQ'First >= 0
                 and then DK'First >= 0
                 and then DQ'Length <= Max_Length
                 and then DK'Length <= DQ'Length
                 and then DQ'Length mod Head_Size = 0
                 and then DK'Length mod Head_Size = 0;

   --  One layer's multi-head attention at position Pos, as forward () in
   --  run.c does it inline.  For each query head: score its span of Q
   --  against the cached keys of positions 0 .. Pos (dot product divided
   --  by sqrt (Head_Size)), softmax the scores in place in Att, and write
   --  the score-weighted sum of the cached values into its span of Xb.
   --
   --  The caches hold one row per position.  When they are narrower than
   --  Q (fewer key/value heads), query heads share each key/value head in
   --  equal consecutive groups.  Att is scratch, one Seq_Len span per
   --  head, left holding the weights for inspection.  Pos counts rows from
   --  the caches' first.
   generic
      type Q_Index is range <>;
      type Q_Vector is array (Q_Index range <>) of Real;
      type Position is range <>;
      type KV_Index is range <>;
      type Cache is array (Position range <>, KV_Index range <>) of Real;
      type Att_Index is range <>;
      type Att_Vector is array (Att_Index range <>) of Real;
   procedure Attention
     (Xb          : out Q_Vector;       --  (Dim)
      Att         : in out Att_Vector;  --  (N_Heads * Seq_Len)
      Q           : Q_Vector;           --  (Dim)
      Key_Cache   : Cache;              --  (Seq_Len, KV_Dim)
      Value_Cache : Cache;              --  (Seq_Len, KV_Dim)
      Pos         : Natural;
      Head_Size   : Positive)
     with Pre =>
       --  Every index type here counts from 0 (they derive from
       --  Natural), which lets the prover turn offsets into indices.
       Xb'First >= 0 and then Q'First >= 0 and then Att'First >= 0
       and then Key_Cache'First (1) >= 0 and then Key_Cache'First (2) >= 0
       and then Value_Cache'First (1) >= 0
       and then Value_Cache'First (2) >= 0
       and then Xb'Length = Q'Length
       and then Q'Length in Head_Size .. Max_Length
       and then Q'Length mod Head_Size = 0
       and then Key_Cache'Length (2) in Head_Size .. Max_Length
       and then Key_Cache'Length (2) mod Head_Size = 0
       and then (Q'Length / Head_Size)
                  mod (Key_Cache'Length (2) / Head_Size) = 0
       and then Key_Cache'Length (1) <= Max_Length
       and then Value_Cache'Length (1) = Key_Cache'Length (1)
       and then Value_Cache'Length (2) = Key_Cache'Length (2)
       and then Pos < Key_Cache'Length (1)
       --  Att'Length = (Q'Length / Head_Size) * Key_Cache'Length (1),
       --  stated without a product that could overflow.
       and then Att'Length <= Max_Length
       and then Att'Length mod Key_Cache'Length (1) = 0
       and then Att'Length / Key_Cache'Length (1) = Q'Length / Head_Size;

   --  Backward of Attention (Xb, Att, Q, Key_Cache, Value_Cache, Pos,
   --  Head_Size): given DXb, the gradient with respect to Xb, and the
   --  weights Att that Attention left, set DQ to the gradient with respect
   --  to Q, and add into rows 0 .. Pos of DKey_Cache and DValue_Cache the
   --  gradients with respect to those cached keys and values.  For each
   --  query head, with a its weights, k (t) and v (t) the rows of its
   --  key/value head, q its span of Q and r = sqrt (Head_Size) as
   --  Attention takes it:
   --    da (t) := DXb . v (t)              the weights' gradient
   --    c      := sum over t of a (t) * da (t)
   --    ds (t) := (a (t) * (da (t) - c)) / r
   --                                       the scores' (the softmax's
   --                                       backward, then the division's)
   --    DValue_Cache (t) += a (t) * DXb    over the head's span
   --    DQ               += ds (t) * k (t)  in the order of t
   --    DKey_Cache (t)   += ds (t) * q
   --  DAtt is scratch shaped like Att, left holding each head's ds; only
   --  positions 0 .. Pos of Att are read.  Query heads that share a
   --  key/value head add into its rows in turn.
   generic
      type Q_Index is range <>;
      type Q_Vector is array (Q_Index range <>) of Real;
      type Position is range <>;
      type KV_Index is range <>;
      type Cache is array (Position range <>, KV_Index range <>) of Real;
      type Att_Index is range <>;
      type Att_Vector is array (Att_Index range <>) of Real;
   procedure Attention_Backward
     (DQ           : out Q_Vector;       --  (Dim)
      DKey_Cache   : in out Cache;       --  (Seq_Len, KV_Dim)
      DValue_Cache : in out Cache;       --  (Seq_Len, KV_Dim)
      DAtt         : in out Att_Vector;  --  (N_Heads * Seq_Len)
      DXb          : Q_Vector;           --  (Dim)
      Att          : Att_Vector;         --  (N_Heads * Seq_Len)
      Q            : Q_Vector;           --  (Dim)
      Key_Cache    : Cache;              --  (Seq_Len, KV_Dim)
      Value_Cache  : Cache;              --  (Seq_Len, KV_Dim)
      Pos          : Natural;
      Head_Size    : Positive)
     with Pre =>
       --  As Attention's, for every array here.
       DQ'First >= 0 and then DXb'First >= 0 and then Q'First >= 0
       and then Att'First >= 0 and then DAtt'First >= 0
       and then Key_Cache'First (1) >= 0 and then Key_Cache'First (2) >= 0
       and then Value_Cache'First (1) >= 0
       and then Value_Cache'First (2) >= 0
       and then DKey_Cache'First (1) >= 0
       and then DKey_Cache'First (2) >= 0
       and then DValue_Cache'First (1) >= 0
       and then DValue_Cache'First (2) >= 0
       and then DQ'Length = Q'Length
       and then DXb'Length = Q'Length
       and then Q'Length in Head_Size .. Max_Length
       and then Q'Length mod Head_Size = 0
       and then Key_Cache'Length (2) in Head_Size .. Max_Length
       and then Key_Cache'Length (2) mod Head_Size = 0
       and then (Q'Length / Head_Size)
                  mod (Key_Cache'Length (2) / Head_Size) = 0
       and then Key_Cache'Length (1) <= Max_Length
       and then Value_Cache'Length (1) = Key_Cache'Length (1)
       and then Value_Cache'Length (2) = Key_Cache'Length (2)
       and then DKey_Cache'Length (1) = Key_Cache'Length (1)
       and then DKey_Cache'Length (2) = Key_Cache'Length (2)
       and then DValue_Cache'Length (1) = Key_Cache'Length (1)
       and then DValue_Cache'Length (2) = Key_Cache'Length (2)
       and then Pos < Key_Cache'Length (1)
       and then Att'Length <= Max_Length
       and then Att'Length mod Key_Cache'Length (1) = 0
       and then Att'Length / Key_Cache'Length (1) = Q'Length / Head_Size
       and then DAtt'Length = Att'Length;

end Llamada.Generic_Kernels;
