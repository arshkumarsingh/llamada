with Ada.Streams.Stream_IO;
with System;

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

   --  run.c's kv_dim, (dim * n_kv_heads) / n_heads; computed as below, the
   --  same value whenever n_heads divides dim (as Decode checks), it
   --  cannot overflow.
   function KV_Dim (C : Config) return Positive is
     (Head_Size (C) * C.N_KV_Heads);

   --  The headers Read_Config accepts: Decode's checks (head counts that
   --  divide, an even head size), and every length the engine builds from
   --  a header within Max_Length (a dimension, n_heads * seq_len).  The
   --  proofs of the typed kernels (Llamada.Kernel_Proofs) assume it.
   function Valid (C : Config) return Boolean is
     (C.Dim mod C.N_Heads = 0
      and then C.N_Heads mod C.N_KV_Heads = 0
      and then Head_Size (C) mod 2 = 0
      and then C.Dim <= Max_Length
      and then C.Hidden_Dim <= Max_Length
      and then C.Vocab_Size <= Max_Length
      and then C.Seq_Len <= Max_Length / C.N_Heads);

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

   --  The header alone, checked as Load checks it (fields, divisibility,
   --  the file's size against what the header implies), for instantiating
   --  Llamada.Shapes before any tensor is read.
   function Read_Config (Path : String) return Config
     with Post => Valid (Read_Config'Result);

   --  Floats in the RoPE tables a checkpoint carries after the final norm
   --  (freq_cis_real, then freq_cis_imag, seq_len * head_size / 2 each),
   --  which run.c steps over.
   function Rope_Floats (C : Config) return Long_Long_Integer;

   --  Reading tensors into storage of the caller's choosing.  Open checks
   --  the header and size; Read_Tensors goes through the file in run.c's
   --  order (memory_map_weights), handing each tensor to the caller, which
   --  reads its floats with Read_Floats; Close checks every byte was read.
   --  Abandon closes the file after an error.
   type Reader is limited private;

   procedure Open (R : in out Reader; Path : String; Cfg : out Config);
   procedure Close (R : in out Reader);
   procedure Abandon (R : in out Reader);

   --  Fill Count floats at Target straight from the file, in one read.
   procedure Read_Floats
     (R : in out Reader; Target : System.Address; Count : Positive);

   generic
      with procedure Embedding (R : in out Reader);
      with procedure Layer_Norm
        (R : in out Reader; T : Norm_Tensor; Layer : Natural);
      with procedure Layer_Weight
        (R : in out Reader; T : Matrix_Tensor; Layer : Natural);
      with procedure Final_Norm (R : in out Reader);
      --  Only called when the classifier is not shared.
      with procedure Classifier (R : in out Reader);
   procedure Read_Tensors (R : in out Reader; Cfg : Config);

   --  Have Read_Tensors keep the RoPE tables instead of stepping over them
   --  as run.c does: a checkpoint written from these weights carries them
   --  over (Engine.Write_Checkpoint), so that saving a model unchanged
   --  writes the file it came from.  Tables of more than Max_Length floats
   --  are then refused.  Open_Saved keeps them.
   procedure Keep_Rope (R : in out Reader);

   --  The RoPE tables Read_Tensors kept (Rope_Floats of them), or null if
   --  it wasn't asked to.
   function Rope (R : Reader) return Vector_Access;

   --  Writing a checkpoint in run.c's format, as export.py's
   --  legacy_export (version 0) writes it for train.py's model_export:
   --  the header (vocab_size negative when the classifier has its own
   --  weights), then the floats with Write_Floats.
   procedure Write_Header (F : Ada.Streams.Stream_IO.File_Type; Cfg : Config);

   --  Count floats at Source into F, in one write.
   procedure Write_Floats
     (F : Ada.Streams.Stream_IO.File_Type;
      Source : System.Address;
      Count  : Positive);

   --  llamada_train's checkpoint of a training run (ckpt.bin, its form of
   --  train.py's ckpt.pt): the 12 bytes of Saved_Magic, an int32
   --  Saved_Version, an int32 count of the iterations done (AdamW's steps
   --  taken; the next iteration's number), a float32 best_val_loss
   --  (train.py's: First_Best_Val_Loss until the first evaluation), then a
   --  checkpoint in run.c's format (model.bin's bytes), then AdamW's two
   --  moments, each tensor once in run.c's order without the RoPE tables
   --  (Engine.Write_Tensors).  Version 1 had no best_val_loss.
   Saved_Magic   : constant String := "llamada-ckpt";
   Saved_Version : constant := 2;

   --  train.py's best_val_loss before its first evaluation.
   First_Best_Val_Loss : constant Real := 1.0E9;

   --  Open a saved checkpoint as Open opens run.c's, checking the magic,
   --  the version, the iterations, that best_val_loss is a finite number,
   --  0 or more, the header and that the file's size is exactly what
   --  they imply; Read_Tensors then reads its weights (and Rope their
   --  tables), and Read_Floats its moments.
   procedure Open_Saved
     (R          : in out Reader;
      Path       : String;
      Cfg        : out Config;
      Iterations : out Natural;
      Best       : out Real);

   --  The header of the saved checkpoint at Path, checked as Open_Saved
   --  checks it.
   function Read_Saved_Config (Path : String) return Config
     with Post => Valid (Read_Saved_Config'Result);

   --  The magic, the version, Iterations and Best (best_val_loss), before
   --  a saved checkpoint's model.
   procedure Write_Saved_Prefix
     (F          : Ada.Streams.Stream_IO.File_Type;
      Iterations : Natural;
      Best       : Real);

private

   type Reader is limited record
      F    : Ada.Streams.Stream_IO.File_Type;
      Keep : Boolean := False;  --  Keep_Rope called
      Rope : Vector_Access;
   end record;

end Llamada.Model;
