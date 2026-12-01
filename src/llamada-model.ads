--  Loading a llama2.c checkpoint (the legacy "version 0" .bin that
--  run.c reads): a header of seven int32 values, then float32 tensors.
package Llamada.Model is

   Format_Error : exception;

   --  The decoded header.  In the file a negative vocab_size means the
   --  classifier has its own weights; here that sign becomes
   --  Shared_Classifier = False and Vocab_Size is always positive.
   type Config is record
      Dim               : Positive;  --  transformer width
      Hidden_Dim        : Positive;  --  FFN width
      N_Layers          : Positive;
      N_Heads           : Positive;  --  query heads
      N_KV_Heads        : Positive;  --  key/value heads (divides N_Heads)
      Vocab_Size        : Positive;
      Seq_Len           : Positive;  --  maximum context length
      Shared_Classifier : Boolean;   --  logits reuse the token embedding
   end record;

   function Head_Size (C : Config) return Positive is (C.Dim / C.N_Heads);

   function KV_Dim (C : Config) return Positive is
     (C.Dim * C.N_KV_Heads / C.N_Heads);

   --  Trainable float32 values, excluding the unused RoPE tables that
   --  legacy checkpoints still carry.
   function Parameter_Count (C : Config) return Long_Long_Integer;

   --  Per-layer tensors.  Norm weights are vectors of length Dim; the rest
   --  are matrices whose rows are the matmul's output size.
   type Layer_Tensor is (RMS_Att, RMS_FFN, Wq, Wk, Wv, Wo, W1, W2, W3);
   subtype Norm_Tensor is Layer_Tensor range RMS_Att .. RMS_FFN;
   subtype Matrix_Tensor is Layer_Tensor range Wq .. W3;

   --  The order memory_map_weights in run.c lays them out.  The file is
   --  tensor-major: every layer's RMS_Att, then every layer's Wq, etc.
   type Tensor_List is array (Positive range <>) of Layer_Tensor;
   File_Order : constant Tensor_List :=
     (RMS_Att, Wq, Wk, Wv, Wo, RMS_FFN, W1, W2, W3);

   --  Shapes as (rows, cols) = (outputs, inputs), taken from the matmul
   --  calls in run.c's forward.
   function Rows (C : Config; T : Matrix_Tensor) return Positive is
     (case T is
         when Wq | Wo => C.Dim,
         when Wk | Wv => KV_Dim (C),
         when W1 | W3 => C.Hidden_Dim,
         when W2      => C.Dim);

   function Cols (C : Config; T : Matrix_Tensor) return Positive is
     (case T is
         when W2     => C.Hidden_Dim,
         when others => C.Dim);

   type Layer_Weights is record
      RMS_Att : Vector_Access;  --  (Dim)             attention rmsnorm
      RMS_FFN : Vector_Access;  --  (Dim)             FFN rmsnorm
      Wq      : Matrix_Access;  --  (Dim, Dim)
      Wk      : Matrix_Access;  --  (KV_Dim, Dim)
      Wv      : Matrix_Access;  --  (KV_Dim, Dim)
      Wo      : Matrix_Access;  --  (Dim, Dim)
      W1      : Matrix_Access;  --  (Hidden_Dim, Dim)  SwiGLU gate
      W2      : Matrix_Access;  --  (Dim, Hidden_Dim)  down projection
      W3      : Matrix_Access;  --  (Hidden_Dim, Dim)  up projection
   end record;

   function Norm
     (LW : Layer_Weights; T : Norm_Tensor) return Vector_Access is
     (case T is
         when RMS_Att => LW.RMS_Att,
         when RMS_FFN => LW.RMS_FFN);

   function Weight
     (LW : Layer_Weights; T : Matrix_Tensor) return Matrix_Access is
     (case T is
         when Wq => LW.Wq,
         when Wk => LW.Wk,
         when Wv => LW.Wv,
         when Wo => LW.Wo,
         when W1 => LW.W1,
         when W2 => LW.W2,
         when W3 => LW.W3);

   type Layer_Array is array (Natural range <>) of Layer_Weights;
   type Layer_Array_Access is access Layer_Array;

   type Weights is record
      Token_Embedding : Matrix_Access;       --  (Vocab_Size, Dim)
      Layers          : Layer_Array_Access;  --  (0 .. N_Layers - 1)
      RMS_Final       : Vector_Access;       --  (Dim)
      Classifier      : Matrix_Access;       --  (Vocab_Size, Dim)
      --  Classifier designates the same object as Token_Embedding when
      --  Shared_Classifier is True.
   end record;

   type Checkpoint is record
      Cfg : Config;
      W   : Weights;
   end record;

   --  Read a checkpoint into heap-allocated tensors.  Raises Format_Error
   --  when the header is implausible or the file size is not exactly what
   --  the header implies.
   procedure Load (Path : String; Result : out Checkpoint);

end Llamada.Model;
