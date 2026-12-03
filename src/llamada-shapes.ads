with Llamada.Generic_Kernels;
with Llamada.Model;

--  A type for every dimension of one model, and the kernels over them.
--
--  Instantiated with a checkpoint's Config, once its header is read.  Each
--  dimension's index is a distinct type, even where two have the same
--  length (stories15M's Dim and KV_Dim are both 288): a Hidden_Array is
--  not a Dim_Array, so a matmul with the wrong weights for its buffers has
--  no matching Matmul and does not compile.  The ranges are set at run
--  time, which derived types allow.
--
--  What types cannot tell apart are tensors of the same shape: Wq from
--  Wo, W1 from W3, X from Xb.
generic
   Cfg : Llamada.Model.Config;
package Llamada.Shapes
  with SPARK_Mode
is

   type Dim_Index is new Natural range 0 .. Cfg.Dim - 1;
   type Hidden_Index is new Natural range 0 .. Cfg.Hidden_Dim - 1;
   type KV_Index is new Natural range 0 .. Model.KV_Dim (Cfg) - 1;
   type Vocab_Index is new Natural range 0 .. Cfg.Vocab_Size - 1;
   type Position is new Natural range 0 .. Cfg.Seq_Len - 1;
   --  run.c's att: one Seq_Len span of scores per query head.
   type Att_Index is new Natural range 0 .. Cfg.N_Heads * Cfg.Seq_Len - 1;
   type Layer_Index is new Natural range 0 .. Cfg.N_Layers - 1;

   Head_Size : constant Positive := Model.Head_Size (Cfg);

   --  Vectors.  The Arrays take any span (a head's slice); the Vectors are
   --  the full length.
   type Dim_Array is array (Dim_Index range <>) of Real;
   type Hidden_Array is array (Hidden_Index range <>) of Real;
   type KV_Array is array (KV_Index range <>) of Real;
   type Vocab_Array is array (Vocab_Index range <>) of Real;
   type Att_Array is array (Att_Index range <>) of Real;
   subtype Dim_Vector is Dim_Array (Dim_Index);
   subtype Hidden_Vector is Hidden_Array (Hidden_Index);
   subtype KV_Vector is KV_Array (KV_Index);
   subtype Vocab_Vector is Vocab_Array (Vocab_Index);
   subtype Att_Vector is Att_Array (Att_Index);

   --  Matrices, (outputs, inputs) as in run.c's matmul.
   type Dim_Dim_Matrix is                                --  Wq, Wo
     array (Dim_Index range <>, Dim_Index range <>) of Real;
   type KV_Dim_Matrix is                                 --  Wk, Wv
     array (KV_Index range <>, Dim_Index range <>) of Real;
   type Hidden_Dim_Matrix is                             --  W1, W3
     array (Hidden_Index range <>, Dim_Index range <>) of Real;
   type Dim_Hidden_Matrix is                             --  W2
     array (Dim_Index range <>, Hidden_Index range <>) of Real;
   type Vocab_Dim_Matrix is           --  token embedding, classifier
     array (Vocab_Index range <>, Dim_Index range <>) of Real;
   type Cache_Matrix is               --  one layer's keys or values
     array (Position range <>, KV_Index range <>) of Real;

   --  The kernels, one Matmul per weight shape in forward ().
   package Dim_Ops is new Generic_Kernels.Vector_Ops (Dim_Index, Dim_Array);
   package Hidden_Ops is new Generic_Kernels.Vector_Ops
     (Hidden_Index, Hidden_Array);
   package Vocab_Ops is new Generic_Kernels.Vector_Ops
     (Vocab_Index, Vocab_Array);

   procedure RMS_Norm (O : out Dim_Array; X, Weight : Dim_Array)
     renames Dim_Ops.RMS_Norm;
   procedure RMS_Norm (X : in out Dim_Array; Weight : Dim_Array)
     renames Dim_Ops.RMS_Norm;
   procedure SwiGLU (Hb : in out Hidden_Array; Hb2 : Hidden_Array)
     renames Hidden_Ops.SwiGLU;
   procedure Softmax (X : in out Vocab_Array)  --  the sampler's
     renames Vocab_Ops.Softmax;
   function Cross_Entropy                      --  training's loss
     (Logits : Vocab_Array; Target : Vocab_Index) return Real
     renames Vocab_Ops.Cross_Entropy;

   --  Backward kernels, for training.
   procedure Cross_Entropy_Backward
     (DLogits : out Vocab_Array;
      Logits  : Vocab_Array;
      Target  : Vocab_Index;
      Count   : Positive)
     renames Vocab_Ops.Cross_Entropy_Backward;
   procedure RMS_Norm_Backward
     (DX      : out Dim_Array;
      DWeight : in out Dim_Array;
      DOut    : Dim_Array;
      X       : Dim_Array;
      Weight  : Dim_Array)
     renames Dim_Ops.RMS_Norm_Backward;
   procedure SwiGLU_Backward
     (DHb  : out Hidden_Array;
      DHb2 : out Hidden_Array;
      DH   : Hidden_Array;
      Hb   : Hidden_Array;
      Hb2  : Hidden_Array)
     renames Hidden_Ops.SwiGLU_Backward;

   procedure Matmul is new Generic_Kernels.Matmul          --  Wq, Wo
     (Dim_Index, Dim_Index, Dim_Array, Dim_Array, Dim_Dim_Matrix);
   procedure Matmul is new Generic_Kernels.Matmul          --  Wk, Wv
     (KV_Index, Dim_Index, KV_Array, Dim_Array, KV_Dim_Matrix);
   procedure Matmul is new Generic_Kernels.Matmul          --  W1, W3
     (Hidden_Index, Dim_Index, Hidden_Array, Dim_Array, Hidden_Dim_Matrix);
   procedure Matmul is new Generic_Kernels.Matmul          --  W2
     (Dim_Index, Hidden_Index, Dim_Array, Hidden_Array, Dim_Hidden_Matrix);
   procedure Matmul is new Generic_Kernels.Matmul          --  classifier
     (Vocab_Index, Dim_Index, Vocab_Array, Dim_Array, Vocab_Dim_Matrix);

   --  Their backward kernels, for training: one of each per weight shape.
   procedure Matmul_Backward_Input is new
     Generic_Kernels.Matmul_Backward_Input
       (Dim_Index, Dim_Index, Dim_Array, Dim_Array, Dim_Dim_Matrix);
   procedure Matmul_Backward_Input is new
     Generic_Kernels.Matmul_Backward_Input
       (KV_Index, Dim_Index, KV_Array, Dim_Array, KV_Dim_Matrix);
   procedure Matmul_Backward_Input is new
     Generic_Kernels.Matmul_Backward_Input
       (Hidden_Index, Dim_Index, Hidden_Array, Dim_Array, Hidden_Dim_Matrix);
   procedure Matmul_Backward_Input is new
     Generic_Kernels.Matmul_Backward_Input
       (Dim_Index, Hidden_Index, Dim_Array, Hidden_Array, Dim_Hidden_Matrix);
   procedure Matmul_Backward_Input is new
     Generic_Kernels.Matmul_Backward_Input
       (Vocab_Index, Dim_Index, Vocab_Array, Dim_Array, Vocab_Dim_Matrix);
   procedure Matmul_Backward_Weights is new
     Generic_Kernels.Matmul_Backward_Weights
       (Dim_Index, Dim_Index, Dim_Array, Dim_Array, Dim_Dim_Matrix);
   procedure Matmul_Backward_Weights is new
     Generic_Kernels.Matmul_Backward_Weights
       (KV_Index, Dim_Index, KV_Array, Dim_Array, KV_Dim_Matrix);
   procedure Matmul_Backward_Weights is new
     Generic_Kernels.Matmul_Backward_Weights
       (Hidden_Index, Dim_Index, Hidden_Array, Dim_Array, Hidden_Dim_Matrix);
   procedure Matmul_Backward_Weights is new
     Generic_Kernels.Matmul_Backward_Weights
       (Dim_Index, Hidden_Index, Dim_Array, Hidden_Array, Dim_Hidden_Matrix);
   procedure Matmul_Backward_Weights is new
     Generic_Kernels.Matmul_Backward_Weights
       (Vocab_Index, Dim_Index, Vocab_Array, Dim_Array, Vocab_Dim_Matrix);

   procedure Rope is new Generic_Kernels.Rope
     (Q_Index => Dim_Index, Q_Vector => Dim_Array,
      K_Index => KV_Index, K_Vector => KV_Array);
   procedure Rope_Backward is new Generic_Kernels.Rope_Backward
     (Q_Index => Dim_Index, Q_Vector => Dim_Array,
      K_Index => KV_Index, K_Vector => KV_Array);

   procedure Attention is new Generic_Kernels.Attention
     (Q_Index    => Dim_Index,
      Q_Vector   => Dim_Array,
      Position   => Position,
      KV_Index   => KV_Index,
      Cache      => Cache_Matrix,
      Att_Index  => Att_Index,
      Att_Vector => Att_Array);
   procedure Attention_Backward is new Generic_Kernels.Attention_Backward
     (Q_Index    => Dim_Index,
      Q_Vector   => Dim_Array,
      Position   => Position,
      KV_Index   => KV_Index,
      Cache      => Cache_Matrix,
      Att_Index  => Att_Index,
      Att_Vector => Att_Array);

end Llamada.Shapes;
