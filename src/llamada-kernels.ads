with Llamada.Generic_Kernels;

--  The kernels of Llamada.Generic_Kernels over Natural indices, the
--  untyped Vector and Matrix: for code without typed shapes, such as the
--  dumps' hand-built cases with arbitrary bounds.  Nothing here stops a
--  matmul from taking the wrong weights; Llamada.Shapes does.
package Llamada.Kernels
  with SPARK_Mode
is

   package Natural_Ops is new Generic_Kernels.Vector_Ops (Natural, Vector);

   procedure RMS_Norm (O : out Vector; X, Weight : Vector)
     renames Natural_Ops.RMS_Norm;
   procedure RMS_Norm (X : in out Vector; Weight : Vector)
     renames Natural_Ops.RMS_Norm;
   procedure Softmax (X : in out Vector)
     renames Natural_Ops.Softmax;
   procedure SwiGLU (Hb : in out Vector; Hb2 : Vector)
     renames Natural_Ops.SwiGLU;
   function Cross_Entropy (Logits : Vector; Target : Natural) return Real
     renames Natural_Ops.Cross_Entropy;

   procedure Matmul is new Generic_Kernels.Matmul
     (Natural, Natural, Vector, Vector, Matrix);

   procedure Rope is new Generic_Kernels.Rope
     (Natural, Vector, Natural, Vector);

   procedure Attention is new Generic_Kernels.Attention
     (Q_Index    => Natural,
      Q_Vector   => Vector,
      Position   => Natural,
      KV_Index   => Natural,
      Cache      => Matrix,
      Att_Index  => Natural,
      Att_Vector => Vector);

end Llamada.Kernels;
