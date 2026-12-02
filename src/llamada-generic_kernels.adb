with Llamada.Math;

package body Llamada.Generic_Kernels is

   Epsilon : constant Real := 1.0E-5;  --  1e-5f in run.c

   package body Vector_Ops is

      --  1 / sqrt (mean (X ** 2) + Epsilon), step for step as run.c
      --  computes its ss: a float running sum, divide, add, then
      --  1.0f / sqrtf.
      function Inverse_RMS (X : Vector_Type) return Real is
         SS : Real := 0.0;
      begin
         for V of X loop
            SS := SS + V * V;
         end loop;
         SS := SS / Real (X'Length);
         SS := SS + Epsilon;
         return 1.0 / Math.Sqrt (SS);
      end Inverse_RMS;

      procedure RMS_Norm (O : out Vector_Type; X, Weight : Vector_Type) is
         Scale : constant Real := Inverse_RMS (X);
      begin
         for K in 0 .. X'Length - 1 loop
            --  weight[j] * (ss * x[j]): same grouping, same rounding.
            O (O'First + Index'Base (K)) :=
              Weight (Weight'First + Index'Base (K))
              * (Scale * X (X'First + Index'Base (K)));
         end loop;
      end RMS_Norm;

      procedure RMS_Norm (X : in out Vector_Type; Weight : Vector_Type) is
         Scale : constant Real := Inverse_RMS (X);
      begin
         for K in 0 .. X'Length - 1 loop
            X (X'First + Index'Base (K)) :=
              Weight (Weight'First + Index'Base (K))
              * (Scale * X (X'First + Index'Base (K)));
         end loop;
      end RMS_Norm;

      procedure Softmax (X : in out Vector_Type) is
         Max_Val : Real := X (X'First);
         Sum     : Real := 0.0;
      begin
         for I in X'First + 1 .. X'Last loop
            if X (I) > Max_Val then
               Max_Val := X (I);
            end if;
         end loop;

         --  V - Max_Val can overflow to -infinity (sampling at a tiny
         --  temperature); Math keeps that infinity to itself.
         for V of X loop
            V := Math.Exp_Of_Difference (V, Max_Val);
            Sum := Sum + V;
         end loop;

         for V of X loop
            V := V / Sum;
         end loop;
      end Softmax;

      procedure SwiGLU (Hb : in out Vector_Type; Hb2 : Vector_Type) is
      begin
         for K in 0 .. Hb'Length - 1 loop
            declare
               Val : Real := Hb (Hb'First + Index'Base (K));
            begin
               --  val *= (1.0f / (1.0f + expf(-val))): the parenthesised
               --  sigmoid first, then the multiply, so the rounding
               --  matches.
               Val := Val * Math.Sigmoid (Val);
               Val := Val * Hb2 (Hb2'First + Index'Base (K));
               Hb (Hb'First + Index'Base (K)) := Val;
            end;
         end loop;
      end SwiGLU;

   end Vector_Ops;

   procedure Matmul (Xout : out Out_Vector; X : In_Vector; W : Weights) is
      --  Map W's row index to Xout's and W's column index to X's.
      Out_Shift : constant Out_Index'Base := Xout'First - W'First (1);
      In_Shift  : constant In_Index'Base := X'First - W'First (2);
   begin
      for I in W'Range (1) loop
         declare
            Val : Real := 0.0;
         begin
            for J in W'Range (2) loop
               Val := Val + W (I, J) * X (J + In_Shift);
            end loop;
            Xout (I + Out_Shift) := Val;
         end;
      end loop;
   end Matmul;

   --  Turn the pair (V (I), V (I + 1)) by the angle whose cosine and sine
   --  are Fcr and Fci: complex multiplication by Fcr + i Fci.  Generic,
   --  since Rope turns pairs of two vector types, Q's and K's.
   generic
      type Index is range <>;
      type Vector_Type is array (Index range <>) of Real;
   procedure Rotate
     (V        : in out Vector_Type;
      I        : Index'Base;
      Fcr, Fci : Real);

   procedure Rotate
     (V        : in out Vector_Type;
      I        : Index'Base;
      Fcr, Fci : Real)
   is
      V0 : constant Real := V (I);
      V1 : constant Real := V (I + 1);
   begin
      V (I)     := V0 * Fcr - V1 * Fci;
      V (I + 1) := V0 * Fci + V1 * Fcr;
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
            --  Same expressions as run.c: int-to-float conversions, then
            --  1.0f / powf (10000.0f, head_dim / (float) head_size).
            Freq     : constant Real :=
              1.0 / Math.Pow (10_000.0, Real (Head_Dim) / Real (Head_Size));
            Val      : constant Real := Real (Pos) * Freq;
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
      for H in 0 .. N_Heads - 1 loop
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
                  end loop;
               end;
            end loop;
         end;
      end loop;
   end Attention;

end Llamada.Generic_Kernels;
