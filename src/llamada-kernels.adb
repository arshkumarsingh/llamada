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

end Llamada.Kernels;
