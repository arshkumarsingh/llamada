with Llamada.Math;

package body Llamada.Optimizer
  with SPARK_Mode
is

   --  The float overflow checks justified below are the update's
   --  differences, squares and quotients of values nothing bounds, as in
   --  Llamada.Generic_Kernels; scripts/check.ps1 counts them.

   procedure Update (P, M, V : in out Real; G : Real; K : Step_Constants) is
      Diff : constant Real := G - M;
      pragma Annotate
        (GNATprove, Intentional, "float overflow check might fail",
         "a gradient minus its moment: unbounded");
   begin
      P := P * K.Decay;
      --  No further from 0 than M or G: proved, Diff granted.
      M := M + K.Lerp * Diff;
      V := V * K.Beta2;
      V := V + (K.Lerp2 * G) * G;
      pragma Annotate
        (GNATprove, Intentional, "float overflow check might fail",
         "the squared gradient added: unbounded");
      declare
         Denom : constant Real := Math.Sqrt (V) / K.Bias2_Sqrt + K.Eps;
      begin
         P := P + (K.Neg_Step * M) / Denom;
         pragma Annotate
           (GNATprove, Intentional, "float overflow check might fail",
            "the moment over its root mean square: unbounded");
      end;
   end Update;

end Llamada.Optimizer;
