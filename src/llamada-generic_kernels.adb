with Interfaces.C;
with Llamada.Math;

package body Llamada.Generic_Kernels
  with SPARK_Mode
is

   --  Loop invariants are for the prover; llamada.adc turns their run-time
   --  checking off (softmax's is quadratic in the vocabulary).

   Epsilon : constant Real := 1.0E-5;  --  1e-5f in run.c

   --  The float overflow checks justified below are all the same case: a
   --  sum or product of activations or weights that nothing bounds.  run.c
   --  computes the same IEEE operations and carries an infinity on;
   --  development builds' validity checks raise on one instead.  The
   --  prove check of scripts/check.ps1 counts them, so a new one has to be
   --  added there on purpose.

   package body Vector_Ops is

      --  1 / sqrt (mean (X ** 2) + Epsilon), step for step as run.c
      --  computes its ss: a float running sum, divide, add, then
      --  1.0f / sqrtf.
      function Inverse_RMS (X : Vector_Type) return Real
        with Pre => X'Length in 1 .. Max_Length
      is
         SS : Real := 0.0;
      begin
         for I in X'Range loop
            SS := SS + X (I) * X (I);
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "sum of squares of activations: unbounded, as in run.c");
            pragma Loop_Invariant (SS >= 0.0);
         end loop;
         SS := SS / Real (X'Length);
         SS := SS + Epsilon;
         declare
            Result : constant Real := 1.0 / Math.Sqrt (SS);
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "1 / sqrt (ss), ss at least 1e-5: at most about 316");
         begin
            return Result;
         end;
      end Inverse_RMS;

      procedure RMS_Norm (O : out Vector_Type; X, Weight : Vector_Type) is
         Scale : constant Real := Inverse_RMS (X);
      begin
         for J in O'Range loop
            --  weight[j] * (ss * x[j]): same grouping, same rounding.
            O (J) :=
              Weight (Weight'First + (J - O'First))
              * (Scale * X (X'First + (J - O'First)));
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "weight times scaled activation: unbounded, as in run.c");
         end loop;
      end RMS_Norm;

      procedure RMS_Norm (X : in out Vector_Type; Weight : Vector_Type) is
         Scale : constant Real := Inverse_RMS (X);
      begin
         for J in X'Range loop
            X (J) := Weight (Weight'First + (J - X'First)) * (Scale * X (J));
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "weight times scaled activation: unbounded, as in run.c");
         end loop;
      end RMS_Norm;

      procedure Softmax (X : in out Vector_Type) is
         Max_Val : Real := X (X'First);
         Sum     : Real := 0.0;
         --  Where the maximum is: exp (max - max) = 1 there, so the sum
         --  of the exponentials is at least 1 (proof only).
         Max_At  : Index'Base := X'First with Ghost;
      begin
         --  From X'First rather than X'First + 1: comparing X (X'First)
         --  with itself changes nothing, as > is strict.
         for I in X'Range loop
            if X (I) > Max_Val then
               Max_Val := X (I);
               Max_At := I;
            end if;
            pragma Loop_Invariant (Max_At in X'First .. I);
            pragma Loop_Invariant (X (Max_At) = Max_Val);
            pragma Loop_Invariant
              (for all J in X'First .. I => X (J) <= Max_Val);
         end loop;

         --  X (I) - Max_Val can overflow to -infinity (sampling at a tiny
         --  temperature); Math keeps that infinity to itself.
         for I in X'Range loop
            X (I) := Math.Exp_Of_Difference (X (I), Max_Val);
            Sum := Sum + X (I);
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "a sum of at most Max_Length values in 0 .. 1: finite, but"
               & " the provers do not bound float rounding over the loop");
            pragma Loop_Invariant
              (for all J in X'Range =>
                 (if J <= I then X (J) in 0.0 .. 1.0
                  else X (J) = X'Loop_Entry (J) and then X (J) <= Max_Val));
            pragma Loop_Invariant (Sum >= 0.0);
            pragma Loop_Invariant (if I >= Max_At then Sum >= 1.0);
         end loop;

         for I in X'Range loop
            X (I) := X (I) / Sum;
            pragma Loop_Invariant
              (for all J in X'Range => (if J > I then X (J) in 0.0 .. 1.0));
         end loop;
      end Softmax;

      procedure SwiGLU (Hb : in out Vector_Type; Hb2 : Vector_Type) is
      begin
         for J in Hb'Range loop
            declare
               Val : Real := Hb (J);
            begin
               --  val *= (1.0f / (1.0f + expf(-val))): the parenthesised
               --  sigmoid first, then the multiply, so the rounding
               --  matches.
               Val := Val * Math.Sigmoid (Val);
               Val := Val * Hb2 (Hb2'First + (J - Hb'First));
               pragma Annotate
                 (GNATprove, Intentional, "float overflow check might fail",
                  "gate times up projection: unbounded, as in run.c");
               Hb (J) := Val;
            end;
         end loop;
      end SwiGLU;

      function Cross_Entropy
        (Logits : Vector_Type; Target : Index) return Real
      is
         Max_Val : Real := Logits (Logits'First);
         Sum     : Long_Float := 0.0;
         --  As in Softmax: exp (max - max) = 1 at Max_At, so the sum is at
         --  least 1, and its log is defined (proof only).
         Max_At  : Index'Base := Logits'First with Ghost;
      begin
         for I in Logits'Range loop
            if Logits (I) > Max_Val then
               Max_Val := Logits (I);
               Max_At := I;
            end if;
            pragma Loop_Invariant (Max_At in Logits'First .. I);
            pragma Loop_Invariant (Logits (Max_At) = Max_Val);
            pragma Loop_Invariant
              (for all J in Logits'First .. I => Logits (J) <= Max_Val);
         end loop;

         --  Adding a value in 0 .. 1 to a finite float cannot overflow (at
         --  worst it rounds back to the largest float), which the provers
         --  show without a bound on Sum.
         for I in Logits'Range loop
            Sum :=
              Sum + Long_Float (Math.Exp_Of_Difference (Logits (I), Max_Val));
            pragma Loop_Invariant (Sum >= 0.0);
            pragma Loop_Invariant (if I >= Max_At then Sum >= 1.0);
         end loop;

         declare
            Shifted : constant Real := Logits (Target) - Max_Val;
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "a logit minus the largest: unbounded logits");
            --  Sum is at most Logits'Length, so the minimum never binds;
            --  it only lets the conversion to a float be proved in range.
            Log_Sum : constant Real :=
              Math.Log (Real (Long_Float'Min (Sum, Long_Float (Real'Last))));
            Result  : constant Real := -(Shifted - Log_Sum);
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "an unbounded difference minus a log");
         begin
            return Result;
         end;
      end Cross_Entropy;

      procedure Cross_Entropy_Backward
        (DLogits : out Vector_Type;
         Logits  : Vector_Type;
         Target  : Index;
         Count   : Positive)
      is
         Max_Val : Real := Logits (Logits'First);
         Sum     : Long_Float := 0.0;
         N       : constant Real := Real (Count);
         --  As in Cross_Entropy: the sum is at least 1 (proof only).
         Max_At  : Index'Base := Logits'First with Ghost;
      begin
         for I in Logits'Range loop
            if Logits (I) > Max_Val then
               Max_Val := Logits (I);
               Max_At := I;
            end if;
            pragma Loop_Invariant (Max_At in Logits'First .. I);
            pragma Loop_Invariant (Logits (Max_At) = Max_Val);
            pragma Loop_Invariant
              (for all J in Logits'First .. I => Logits (J) <= Max_Val);
         end loop;

         for I in Logits'Range loop
            Sum :=
              Sum + Long_Float (Math.Exp_Of_Difference (Logits (I), Max_Val));
            pragma Loop_Invariant (Sum >= 0.0);
            pragma Loop_Invariant (if I >= Max_At then Sum >= 1.0);
         end loop;

         --  The assertions below state each range once, for the provers:
         --  without them, every check after a conversion (Real (Count),
         --  Real (Q)) rederived it, and only cvc5 proved G / N, in 85,485
         --  of the 100,000 steps; with them, Alt-Ergo, at most 38,637.
         pragma Assert (Sum >= 1.0);
         pragma Assert (N >= 1.0);

         for J in DLogits'Range loop
            declare
               I : constant Index'Base := Logits'First + (J - DLogits'First);
               --  The same exponential as in the sum; over a sum of at
               --  least 1, so the probability is in 0 .. 1.
               E : constant Real :=
                 Math.Exp_Of_Difference (Logits (I), Max_Val);
               pragma Assert (E in 0.0 .. 1.0);
               Q : constant Long_Float :=
                 Long_Float'Min (Long_Float (E) / Sum, 1.0);
               pragma Assert (Q in 0.0 .. 1.0);
               P : constant Real := Real (Q);
               pragma Assert (P in 0.0 .. 1.0);
               G : constant Real := (if I = Target then P - 1.0 else P);
               pragma Assert (G in -1.0 .. 1.0);
            begin
               DLogits (J) := G / N;
            end;
         end loop;
      end Cross_Entropy_Backward;

      procedure RMS_Norm_Backward
        (DX      : out Vector_Type;
         DWeight : in out Vector_Type;
         DOut    : Vector_Type;
         X       : Vector_Type;
         Weight  : Vector_Type)
      is
         Scale : constant Real := Inverse_RMS (X);
         N     : constant Real := Real (X'Length);
         D     : Real := 0.0;
      begin
         for K in X'Range loop
            D := D
              + DOut (DOut'First + (K - X'First))
                * Weight (Weight'First + (K - X'First)) * X (K);
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "gradient times weight times activation, summed: unbounded");
         end loop;

         declare
            Coef : constant Real := Scale * Scale * Scale * D / N;
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "the cube of a scale of at most about 316 times an"
               & " unbounded sum");
         begin
            for J in DX'Range loop
               declare
                  K  : constant Index'Base := X'First + (J - DX'First);
                  G  : constant Real := DOut (DOut'First + (K - X'First));
                  W  : constant Real := Weight (Weight'First + (K - X'First));
                  SX : constant Real := Scale * X (K);
                  pragma Annotate
                    (GNATprove, Intentional, "float overflow check might fail",
                     "scale times activation: unbounded, as in RMS_Norm");
                  WI : constant Index'Base := DWeight'First + (K - X'First);
               begin
                  DWeight (WI) := DWeight (WI) + G * SX;
                  pragma Annotate
                    (GNATprove, Intentional, "float overflow check might fail",
                     "gradient times scaled activation, accumulated:"
                     & " unbounded");
                  DX (J) := Scale * (W * G) - X (K) * Coef;
                  pragma Annotate
                    (GNATprove, Intentional, "float overflow check might fail",
                     "products of unbounded gradients, weights and"
                     & " activations");
               end;
            end loop;
         end;
      end RMS_Norm_Backward;

      procedure SwiGLU_Backward
        (DHb  : out Vector_Type;
         DHb2 : out Vector_Type;
         DH   : Vector_Type;
         Hb   : Vector_Type;
         Hb2  : Vector_Type)
      is
      begin
         --  Two passes.  The first leaves silu (x) in DHb2 and silu's
         --  derivative in DHb: products of x with values in 0 .. 1, and 1
         --  plus one, so no larger than x, which the provers show from
         --  Sigmoid's contract.  The second multiplies the gradient in:
         --  products nothing bounds, whose justified overflow checks the
         --  provers then try on plain stored floats.  With the sigmoid in
         --  view, cvc5 ran eleven minutes on one without finishing.

         --  Zeroed first only so that flow analysis sees DHb2 initialized:
         --  the loop writes it through an offset.
         DHb2 := (others => 0.0);
         for J in DHb'Range loop
            declare
               K : constant Index'Base := Hb'First + (J - DHb'First);
               X : constant Real := Hb (K);
               --  SwiGLU's sigmoid, from the same Math function.
               S : constant Real := Math.Sigmoid (X);
            begin
               DHb2 (DHb2'First + (K - Hb'First)) := X * S;
               DHb (J) := S * (1.0 + X * (1.0 - S));
            end;
         end loop;

         for J in DHb'Range loop
            declare
               K    : constant Index'Base := Hb'First + (J - DHb'First);
               I2   : constant Index'Base := DHb2'First + (K - Hb'First);
               G    : constant Real := DH (DH'First + (K - Hb'First));
               Up   : constant Real := Hb2 (Hb2'First + (K - Hb'First));
               G_Up : constant Real := G * Up;
               pragma Annotate
                 (GNATprove, Intentional, "float overflow check might fail",
                  "gradient times up projection: unbounded");
            begin
               DHb2 (I2) := G * DHb2 (I2);
               pragma Annotate
                 (GNATprove, Intentional, "float overflow check might fail",
                  "gradient times silu: unbounded");
               DHb (J) := G_Up * DHb (J);
               pragma Annotate
                 (GNATprove, Intentional, "float overflow check might fail",
                  "gradient times up projection times silu's derivative:"
                  & " unbounded");
            end;
         end loop;
      end SwiGLU_Backward;

   end Vector_Ops;

   procedure Matmul (Xout : out Out_Vector; X : In_Vector; W : Weights) is

      --  Row I of W times X, accumulated in run.c's order.
      --  (A nested function does not see Matmul's precondition, so it
      --  restates the part it needs.)
      function Dot (I : Out_Index) return Real
        with Pre => I in W'Range (1) and then X'Length = W'Length (2)
      is
         Val : Real := 0.0;
      begin
         for J in W'Range (2) loop
            Val := Val + W (I, J) * X (X'First + (J - W'First (2)));
            pragma Annotate
              (GNATprove, Intentional, "float overflow check might fail",
               "dot product of weights and activations: unbounded");
         end loop;
         return Val;
      end Dot;

   begin
      for I in Xout'Range loop
         Xout (I) := Dot (W'First (1) + (I - Xout'First));
      end loop;
   end Matmul;

   procedure Matmul_Backward_Input
     (DX : out In_Vector; DXout : Out_Vector; W : Weights)
   is
      --  Each product of two floats is exact in Long_Float and at most
      --  Real'Last squared, about 1.2e77, so Max_Length of them sum to
      --  under 2e84: the clamp at 1e300 never binds.  It lets the provers
      --  bound the sums without counting their terms.
      Limit : constant Long_Float := 1.0E300;

      --  W is read in memory order: a row at a time, Block columns of it
      --  at a time, with a running sum for each column of the block.  Each
      --  DX (J) still adds its terms in the order of I, with the same
      --  operations, so it gets the bits that reading W a column at a time
      --  gives; that read a new cache line for every term (stories15M's
      --  rows are 1,152 or 3,072 bytes long) and took most of the backward
      --  pass's time.  The sums take a fixed 2 KiB whatever the width:
      --  stories15M's widths, 288 and 768, end on a partial block and on a
      --  whole one.
      Block : constant := 256;
      type Block_Sums is array (Natural range 0 .. Block - 1) of Long_Float;
      Sums  : Block_Sums;
      Lo    : In_Index'Base := DX'First;
      Hi    : In_Index'Base;
   begin
      --  Written again below, a block at a time; this shows flow analysis
      --  that all of DX is written.
      DX := (others => 0.0);

      while Lo <= DX'Last loop
         pragma Loop_Invariant (Lo >= DX'First);
         Hi := (if DX'Last - Lo < Block then DX'Last else Lo + (Block - 1));
         pragma Assert (Hi in Lo .. DX'Last and then Hi - Lo < Block);
         Sums := (others => 0.0);
         for I in DXout'Range loop
            declare
               Row : constant Out_Index'Base :=
                 W'First (1) + (I - DXout'First);
               G   : constant Long_Float := Long_Float (DXout (I));
            begin
               for J in Lo .. Hi loop
                  declare
                     K   : constant Natural := Natural (J - Lo);
                     Col : constant In_Index'Base :=
                       W'First (2) + (J - DX'First);
                  begin
                     Sums (K) := Long_Float'Max
                       (-Limit,
                        Long_Float'Min
                          (Limit, Sums (K) + Long_Float (W (Row, Col)) * G));
                  end;
                  pragma Loop_Invariant
                    (for all M in Sums'Range => abs Sums (M) <= Limit);
               end loop;
            end;
            pragma Loop_Invariant
              (for all M in Sums'Range => abs Sums (M) <= Limit);
         end loop;
         --  Rounded once, as C's (float) rounds a double, but to the
         --  largest float where C gives an infinity (Math.To_Real).
         for J in Lo .. Hi loop
            DX (J) :=
              Math.To_Real (Interfaces.C.double (Sums (Natural (J - Lo))));
         end loop;
         exit when Hi = DX'Last;
         Lo := Hi + 1;
      end loop;
   end Matmul_Backward_Input;

   procedure Matmul_Backward_Weights
     (DW : in out Weights; DXout : Out_Vector; X : In_Vector)
   is
   begin
      for I in DXout'Range loop
         declare
            Row : constant Out_Index'Base := DW'First (1) + (I - DXout'First);
            G   : constant Real := DXout (I);
         begin
            for J in X'Range loop
               declare
                  Col : constant In_Index'Base := DW'First (2) + (J - X'First);
               begin
                  DW (Row, Col) := DW (Row, Col) + G * X (J);
                  pragma Annotate
                    (GNATprove, Intentional, "float overflow check might fail",
                     "gradient times activation, accumulated: unbounded");
               end;
            end loop;
         end;
      end loop;
   end Matmul_Backward_Weights;

   --  Turn the pair (V (I), V (I + 1)) by the angle whose cosine and sine
   --  are Fcr and Fci: complex multiplication by Fcr + i Fci.  Generic,
   --  since Rope turns pairs of two vector types, Q's and K's.  The bounds
   --  on Fcr and Fci (Math.Cos's and Math.Sin's) prove the four products;
   --  without them each was a false goal that z3 took over an hour to
   --  give up on.
   generic
      type Index is range <>;
      type Vector_Type is array (Index range <>) of Real;
   procedure Rotate
     (V        : in out Vector_Type;
      I        : Index'Base;
      Fcr, Fci : Real)
     with Pre => I >= V'First and then I < V'Last
                 and then Fcr in -1.0 .. 1.0 and then Fci in -1.0 .. 1.0;

   procedure Rotate
     (V        : in out Vector_Type;
      I        : Index'Base;
      Fcr, Fci : Real)
   is
      V0 : constant Real := V (I);
      V1 : constant Real := V (I + 1);
   begin
      V (I)     := V0 * Fcr - V1 * Fci;
      pragma Annotate
        (GNATprove, Intentional, "float overflow check might fail",
         "difference of two bounded products: unbounded, as in run.c");
      V (I + 1) := V0 * Fci + V1 * Fcr;
      pragma Annotate
        (GNATprove, Intentional, "float overflow check might fail",
         "sum of two bounded products: unbounded, as in run.c");
   end Rotate;

   procedure Rope
     (Q         : in out Q_Vector;
      K         : in out K_Vector;
      Pos       : Natural;
      Head_Size : Positive)
   is
      procedure Rotate_Q is new Rotate (Q_Index, Q_Vector);
      procedure Rotate_K is new Rotate (K_Index, K_Vector);
   begin
      for Pair in 0 .. Q'Length / 2 - 1 loop
         declare
            I        : constant Natural := 2 * Pair;
            Head_Dim : constant Natural := I mod Head_Size;
            --  pos * (1.0f / powf (10000.0f, head_dim / (float) head_size)),
            --  run.c's expressions, computed whole in Math.
            Val      : constant Real :=
              Math.Rope_Angle (Pos, Head_Dim, Head_Size);
            Fcr      : constant Real := Math.Cos (Val);
            Fci      : constant Real := Math.Sin (Val);
         begin
            Rotate_Q (Q, Q'First + Q_Index'Base (I), Fcr, Fci);
            if I < K'Length then
               Rotate_K (K, K'First + K_Index'Base (I), Fcr, Fci);
            end if;
         end;
      end loop;
   end Rope;

   procedure Rope_Backward
     (DQ        : in out Q_Vector;
      DK        : in out K_Vector;
      Pos       : Natural;
      Head_Size : Positive)
   is
      procedure Turn_Q is new Rotate (Q_Index, Q_Vector);
      procedure Turn_K is new Rotate (K_Index, K_Vector);
   begin
      for Pair in 0 .. DQ'Length / 2 - 1 loop
         declare
            I        : constant Natural := 2 * Pair;
            Head_Dim : constant Natural := I mod Head_Size;
            --  Rope's angle, cosine and sine, from the same Math functions.
            Val      : constant Real :=
              Math.Rope_Angle (Pos, Head_Dim, Head_Size);
            Fcr      : constant Real := Math.Cos (Val);
            Fci      : constant Real := Math.Sin (Val);
         begin
            --  Turned by minus the angle: v0 fcr + v1 fci, v1 fcr - v0 fci.
            Turn_Q (DQ, DQ'First + Q_Index'Base (I), Fcr, -Fci);
            if I < DK'Length then
               Turn_K (DK, DK'First + K_Index'Base (I), Fcr, -Fci);
            end if;
         end;
      end loop;
   end Rope_Backward;

   --  Lemmas for Attention's index arithmetic.  The facts are nonlinear,
   --  which the solvers prove alone but not inside Attention's body; each
   --  is stated here in mathematical integers (Long_Long_Integer, where
   --  products of lengths up to Max_Length cannot overflow) and proved on
   --  its own.  Calling one puts its postcondition into Attention's proof.

   subtype Long is Long_Long_Integer;

   --  A multiple of B divided by B, times B, is itself.
   procedure Lemma_Exact_Division (A, B : Long)
     with Ghost,
          Pre  => A in 0 .. Max_Length and then B in 1 .. Max_Length
                  and then A mod B = 0,
          Post => (A / B) * B = A;

   procedure Lemma_Exact_Division (A, B : Long) is null;

   --  Span H of N spans of length S, which together are L long, ends
   --  within L.
   procedure Lemma_Span (H, N, S, L : Long)
     with Ghost,
          Pre  => H in 0 .. N - 1 and then N in 1 .. Max_Length
                  and then S in 1 .. Max_Length and then L <= Max_Length
                  and then N * S = L,
          Post => H * S + S <= L;

   procedure Lemma_Span (H, N, S, L : Long) is null;

   --  Query head H of K * M (K key/value heads, each shared by M query
   --  heads) reads key/value head H / M, one of the K.
   procedure Lemma_Group (H, K, M : Long)
     with Ghost,
          Pre  => K in 1 .. Max_Length and then M in 1 .. Max_Length
                  and then H in 0 .. K * M - 1,
          Post => H / M in 0 .. K - 1;

   procedure Lemma_Group (H, K, M : Long) is null;

   procedure Attention
     (Xb          : out Q_Vector;
      Att         : in out Att_Vector;
      Q           : Q_Vector;
      Key_Cache   : Cache;
      Value_Cache : Cache;
      Pos         : Natural;
      Head_Size   : Positive)
   is
      package Att_Ops is new Vector_Ops (Att_Index, Att_Vector);

      Seq_Len  : constant Positive := Key_Cache'Length (1);
      N_Heads  : constant Positive := Q'Length / Head_Size;
      KV_Heads : constant Positive := Key_Cache'Length (2) / Head_Size;
      KV_Mul   : constant Positive := N_Heads / KV_Heads;
      --  run.c divides by sqrtf (head_size), the int converted to float.
      Root     : constant Real := Math.Sqrt (Real (Head_Size));
      K_Row    : constant Position'Base := Key_Cache'First (1);
      K_Col    : constant KV_Index'Base := Key_Cache'First (2);
      V_Row    : constant Position'Base := Value_Cache'First (1);
      V_Col    : constant KV_Index'Base := Value_Cache'First (2);
   begin
      --  The shapes, multiplied out (the precondition states them with
      --  mod and /), for the prover.
      Lemma_Exact_Division (Long (Q'Length), Long (Head_Size));
      Lemma_Exact_Division (Long (Key_Cache'Length (2)), Long (Head_Size));
      Lemma_Exact_Division (Long (N_Heads), Long (KV_Heads));
      Lemma_Exact_Division (Long (Att'Length), Long (Seq_Len));

      --  Every head below zeroes its own span first, as run.c does; zero
      --  the whole of Xb as well, so the prover sees it initialized.
      Xb := (others => 0.0);

      --  Rows 0 .. Pos of both caches exist.
      pragma Assert (K_Row + Position'Base (Pos) <= Key_Cache'Last (1));
      pragma Assert (V_Row + Position'Base (Pos) <= Value_Cache'Last (1));

      for H in 0 .. N_Heads - 1 loop
         --  Each head's spans lie inside Q, Xb, the caches and Att.
         Lemma_Span
           (Long (H), Long (N_Heads), Long (Head_Size), Long (Q'Length));
         Lemma_Group (Long (H), Long (KV_Heads), Long (KV_Mul));
         Lemma_Span
           (Long (H / KV_Mul), Long (KV_Heads), Long (Head_Size),
            Long (Key_Cache'Length (2)));
         Lemma_Span
           (Long (H), Long (N_Heads), Long (Seq_Len), Long (Att'Length));
         declare
            Q_Base  : constant Q_Index'Base :=
              Q'First + Q_Index'Base (H * Head_Size);
            X_Base  : constant Q_Index'Base :=
              Xb'First + Q_Index'Base (H * Head_Size);
            --  Which key/value head this query head reads: h / kv_mul.
            K_Base  : constant KV_Index'Base :=
              K_Col + KV_Index'Base ((H / KV_Mul) * Head_Size);
            V_Base  : constant KV_Index'Base :=
              V_Col + KV_Index'Base ((H / KV_Mul) * Head_Size);
            S_First : constant Att_Index'Base :=
              Att'First + Att_Index'Base (H * Seq_Len);
            pragma Assert (S_First + Att_Index'Base (Pos) <= Att'Last);
            Scores  : Att_Vector renames
              Att (S_First .. S_First + Att_Index'Base (Pos));
         begin
            for T in 0 .. Pos loop
               declare
                  Score : Real := 0.0;
               begin
                  for I in 0 .. Head_Size - 1 loop
                     Score := Score
                       + Q (Q_Base + Q_Index'Base (I))
                         * Key_Cache (K_Row + Position'Base (T),
                                      K_Base + KV_Index'Base (I));
                     pragma Annotate
                       (GNATprove, Intentional,
                        "float overflow check might fail",
                        "dot product of a query and a key: unbounded");
                  end loop;
                  Scores (Scores'First + Att_Index'Base (T)) := Score / Root;
               end;
            end loop;

            Att_Ops.Softmax (Scores);

            for I in 0 .. Head_Size - 1 loop
               Xb (X_Base + Q_Index'Base (I)) := 0.0;
            end loop;
            for T in 0 .. Pos loop
               declare
                  A : constant Real :=
                    Scores (Scores'First + Att_Index'Base (T));
               begin
                  for I in 0 .. Head_Size - 1 loop
                     Xb (X_Base + Q_Index'Base (I)) :=
                       Xb (X_Base + Q_Index'Base (I))
                       + A * Value_Cache (V_Row + Position'Base (T),
                                          V_Base + KV_Index'Base (I));
                     pragma Annotate
                       (GNATprove, Intentional,
                        "float overflow check might fail",
                        "weighted sum of values: unbounded");
                  end loop;
               end;
            end loop;
         end;
      end loop;
   end Attention;

   procedure Attention_Backward
     (DQ           : out Q_Vector;
      DKey_Cache   : in out Cache;
      DValue_Cache : in out Cache;
      DAtt         : in out Att_Vector;
      DXb          : Q_Vector;
      Att          : Att_Vector;
      Q            : Q_Vector;
      Key_Cache    : Cache;
      Value_Cache  : Cache;
      Pos          : Natural;
      Head_Size    : Positive)
   is
      Seq_Len  : constant Positive := Key_Cache'Length (1);
      N_Heads  : constant Positive := Q'Length / Head_Size;
      KV_Heads : constant Positive := Key_Cache'Length (2) / Head_Size;
      KV_Mul   : constant Positive := N_Heads / KV_Heads;
      --  Attention's divisor, sqrtf (head_size): at least 1.
      Root     : constant Real := Math.Sqrt (Real (Head_Size));
   begin
      --  The shapes, multiplied out, as in Attention.
      Lemma_Exact_Division (Long (Q'Length), Long (Head_Size));
      Lemma_Exact_Division (Long (Key_Cache'Length (2)), Long (Head_Size));
      Lemma_Exact_Division (Long (N_Heads), Long (KV_Heads));
      Lemma_Exact_Division (Long (Att'Length), Long (Seq_Len));

      --  Each head adds its terms into its own span.
      DQ := (others => 0.0);

      for H in 0 .. N_Heads - 1 loop
         --  Each head's spans lie inside the vectors, the caches and Att.
         Lemma_Span
           (Long (H), Long (N_Heads), Long (Head_Size), Long (Q'Length));
         Lemma_Group (Long (H), Long (KV_Heads), Long (KV_Mul));
         Lemma_Span
           (Long (H / KV_Mul), Long (KV_Heads), Long (Head_Size),
            Long (Key_Cache'Length (2)));
         Lemma_Span
           (Long (H), Long (N_Heads), Long (Seq_Len), Long (Att'Length));
         declare
            Span    : constant Natural := H * Head_Size;
            --  The key/value head's columns start here: h / kv_mul.
            Col     : constant Natural := (H / KV_Mul) * Head_Size;
            A_First : constant Att_Index'Base :=
              Att'First + Att_Index'Base (H * Seq_Len);
            D_First : constant Att_Index'Base :=
              DAtt'First + Att_Index'Base (H * Seq_Len);
            C       : Real := 0.0;
         begin
            --  da (t), kept in DAtt, and c.
            for T in 0 .. Pos loop
               declare
                  DA : Real := 0.0;
               begin
                  for I in 0 .. Head_Size - 1 loop
                     DA := DA
                       + DXb (DXb'First + Q_Index'Base (Span + I))
                         * Value_Cache
                             (Value_Cache'First (1) + Position'Base (T),
                              Value_Cache'First (2) + KV_Index'Base (Col + I));
                     pragma Annotate
                       (GNATprove, Intentional,
                        "float overflow check might fail",
                        "dot product of a gradient and a value: unbounded");
                  end loop;
                  DAtt (D_First + Att_Index'Base (T)) := DA;
                  C := C + Att (A_First + Att_Index'Base (T)) * DA;
                  pragma Annotate
                    (GNATprove, Intentional,
                     "float overflow check might fail",
                     "weights times gradients, summed: unbounded");
               end;
            end loop;

            --  ds (t), in place of da (t).
            for T in 0 .. Pos loop
               declare
                  At_T : constant Att_Index'Base :=
                    D_First + Att_Index'Base (T);
                  A    : constant Real := Att (A_First + Att_Index'Base (T));
               begin
                  DAtt (At_T) := (A * (DAtt (At_T) - C)) / Root;
                  pragma Annotate
                    (GNATprove, Intentional,
                     "float overflow check might fail",
                     "a weight times a difference of gradients: unbounded");
               end;
            end loop;

            --  The values', the query's and the keys' gradients, t by t.
            for T in 0 .. Pos loop
               declare
                  A  : constant Real := Att (A_First + Att_Index'Base (T));
                  DS : constant Real := DAtt (D_First + Att_Index'Base (T));
               begin
                  for I in 0 .. Head_Size - 1 loop
                     declare
                        G  : constant Real :=
                          DXb (DXb'First + Q_Index'Base (Span + I));
                        QI : constant Real :=
                          Q (Q'First + Q_Index'Base (Span + I));
                        K  : constant Real :=
                          Key_Cache
                            (Key_Cache'First (1) + Position'Base (T),
                             Key_Cache'First (2) + KV_Index'Base (Col + I));
                        DQ_I : constant Q_Index'Base :=
                          DQ'First + Q_Index'Base (Span + I);
                        V_Row : constant Position'Base :=
                          DValue_Cache'First (1) + Position'Base (T);
                        V_Col : constant KV_Index'Base :=
                          DValue_Cache'First (2) + KV_Index'Base (Col + I);
                        K_Row : constant Position'Base :=
                          DKey_Cache'First (1) + Position'Base (T);
                        K_Col : constant KV_Index'Base :=
                          DKey_Cache'First (2) + KV_Index'Base (Col + I);
                     begin
                        DValue_Cache (V_Row, V_Col) :=
                          DValue_Cache (V_Row, V_Col) + A * G;
                        pragma Annotate
                          (GNATprove, Intentional,
                           "float overflow check might fail",
                           "weight times gradient, accumulated: unbounded");
                        DQ (DQ_I) := DQ (DQ_I) + DS * K;
                        pragma Annotate
                          (GNATprove, Intentional,
                           "float overflow check might fail",
                           "scores' gradients times keys, summed: unbounded");
                        DKey_Cache (K_Row, K_Col) :=
                          DKey_Cache (K_Row, K_Col) + DS * QI;
                        pragma Annotate
                          (GNATprove, Intentional,
                           "float overflow check might fail",
                           "score's gradient times query, accumulated:"
                           & " unbounded");
                     end;
                  end loop;
               end;
            end loop;
         end;
      end loop;
   end Attention_Backward;

end Llamada.Generic_Kernels;
