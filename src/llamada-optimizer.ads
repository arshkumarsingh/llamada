--  The AdamW update of one parameter, as torch.optim.AdamW's single-tensor
--  step (the one PyTorch runs on the CPU) makes it, element by element.
--
--  An update of each element, not a kernel over a vector or a matrix: the
--  optimizer goes over every tensor of every shape, and a kernel generic
--  over each would prove its unbounded checks once per instance.  This
--  one is proved once (scripts/check.ps1, piece "prove"); the loops over
--  the tensors are Llamada.Training's.
package Llamada.Optimizer
  with SPARK_Mode
is

   --  One step's constants, Python doubles in torch.optim.AdamW, each
   --  rounded to float where it meets a tensor (Llamada.Training.Step's
   --  Constants computes them).
   type Step_Constants is record
      Decay      : Real;  --  1 - lr * weight_decay
      Lerp       : Real;  --  1 - beta1, exp_avg.lerp_'s weight
      Beta2      : Real;
      Lerp2      : Real;  --  1 - beta2
      Bias2_Sqrt : Real;  --  (1 - beta2 ** step) ** 0.5
      Eps        : Real;
      Neg_Step   : Real;  --  -lr / (1 - beta1 ** step)
   end record;

   --  The ranges AdamW's constants have for train.py's settings (and any
   --  sensible ones), which the update's proof assumes.
   function Valid (K : Step_Constants) return Boolean is
     (K.Decay in 0.0 .. 1.0 and then K.Lerp in 0.0 .. 0.5
      and then K.Beta2 in 0.0 .. 1.0 and then K.Lerp2 in 0.0 .. 1.0
      and then K.Bias2_Sqrt in 0.1 .. 1.0 and then K.Eps in 1.0E-30 .. 1.0
      and then K.Neg_Step in -1.0 .. 0.0);

   --  P is the parameter, M and V its first and second moments, G its
   --  gradient.  In torch.optim.AdamW's order and grouping:
   --    P := P * Decay                       param.mul_
   --    M := M + Lerp * (G - M)              exp_avg.lerp_ (weight < 0.5)
   --    V := V * Beta2                       exp_avg_sq.mul_
   --    V := V + (Lerp2 * G) * G             .addcmul_
   --    P := P + (Neg_Step * M) / (sqrt (V) / Bias2_Sqrt + Eps)
   --                                         denom, param.addcdiv_
   procedure Update (P, M, V : in out Real; G : Real; K : Step_Constants)
     with Inline,
          Pre  => Valid (K) and then V >= 0.0,
          Post => V >= 0.0;

end Llamada.Optimizer;
