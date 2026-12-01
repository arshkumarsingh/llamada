with Llamada.Math;

package body Llamada.Kernels is

   Epsilon : constant Real := 1.0E-5;  --  1e-5f in run.c

   --  1 / sqrt (mean (X ** 2) + Epsilon), step for step as run.c computes
   --  its ss: a float running sum, divide, add, then 1.0f / sqrtf.
   function Inverse_RMS (X : Vector) return Real is
      SS : Real := 0.0;
   begin
      for V of X loop
         SS := SS + V * V;
      end loop;
      SS := SS / Real (X'Length);
      SS := SS + Epsilon;
      return 1.0 / Math.Sqrt (SS);
   end Inverse_RMS;

   procedure RMS_Norm (O : out Vector; X : Vector; Weight : Vector) is
      Scale : constant Real := Inverse_RMS (X);
   begin
      for K in 0 .. X'Length - 1 loop
         --  weight[j] * (ss * x[j]): same grouping, same rounding.
         O (O'First + K) :=
           Weight (Weight'First + K) * (Scale * X (X'First + K));
      end loop;
   end RMS_Norm;

   procedure RMS_Norm (X : in out Vector; Weight : Vector) is
      Scale : constant Real := Inverse_RMS (X);
   begin
      for K in 0 .. X'Length - 1 loop
         X (X'First + K) :=
           Weight (Weight'First + K) * (Scale * X (X'First + K));
      end loop;
   end RMS_Norm;

   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix) is
      --  Map W's row index to Xout's and W's column index to X's.
      Out_Shift : constant Integer := Xout'First - W'First (1);
      In_Shift  : constant Integer := X'First - W'First (2);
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

   procedure Softmax (X : in out Vector) is
      Max_Val : Real := X (X'First);
      Sum     : Real := 0.0;
   begin
      for I in X'First + 1 .. X'Last loop
         if X (I) > Max_Val then
            Max_Val := X (I);
         end if;
      end loop;

      for V of X loop
         V := Math.Exp (V - Max_Val);
         Sum := Sum + V;
      end loop;

      for V of X loop
         V := V / Sum;
      end loop;
   end Softmax;

   --  Turn the pair (V (I), V (I + 1)) by the angle whose cosine and sine
   --  are Fcr and Fci: complex multiplication by Fcr + i Fci.
   procedure Rotate (V : in out Vector; I : Integer; Fcr, Fci : Real) is
      V0 : constant Real := V (I);
      V1 : constant Real := V (I + 1);
   begin
      V (I)     := V0 * Fcr - V1 * Fci;
      V (I + 1) := V0 * Fci + V1 * Fcr;
   end Rotate;

   procedure Rope
     (Q, K      : in out Vector;
      Pos       : Natural;
      Head_Size : Positive)
   is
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
            Rotate (Q, Q'First + I, Fcr, Fci);
            if I < K'Length then
               Rotate (K, K'First + I, Fcr, Fci);
            end if;
         end;
      end loop;
   end Rope;

end Llamada.Kernels;
