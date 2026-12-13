with Ada.Streams.Stream_IO;

with Llamada.Model;
with Llamada.Sampling;
with Llamada.Shapes;

--  The forward pass on one model's typed shapes, as run.c's forward ():
--  the weights loaded into the arrays of Llamada.Shapes, the run state,
--  and Forward.  Every kernel call in Forward goes through the typed
--  instances, so one with the wrong tensors does not compile
--  (scripts/check.ps1, piece "shapes", tries a dozen).
--
--  Instantiated once the checkpoint's header is read:
--    Cfg : constant Config := Llamada.Model.Read_Config (Path);
--    package Shape is new Llamada.Shapes (Cfg);
--    package Engine is new Llamada.Engine (Shape);
generic
   with package S is new Llamada.Shapes (<>);
package Llamada.Engine is

   use S;

   --  Tensors on the heap (stories15M's embedding alone is 37 MB).
   type Dim_Ref is access Dim_Vector;
   type KV_Ref is access KV_Vector;
   type Hidden_Ref is access Hidden_Vector;
   type Vocab_Ref is access Vocab_Vector;
   type Att_Ref is access Att_Vector;
   type Dim_Dim_Ref is access Dim_Dim_Matrix;
   type KV_Dim_Ref is access KV_Dim_Matrix;
   type Hidden_Dim_Ref is access Hidden_Dim_Matrix;
   type Dim_Hidden_Ref is access Dim_Hidden_Matrix;
   type Vocab_Dim_Ref is access Vocab_Dim_Matrix;
   type Cache_Ref is access Cache_Matrix;

   type Layer_Weights is record
      RMS_Att : Dim_Ref;         --  attention rmsnorm
      RMS_FFN : Dim_Ref;         --  FFN rmsnorm
      Wq      : Dim_Dim_Ref;
      Wk      : KV_Dim_Ref;
      Wv      : KV_Dim_Ref;
      Wo      : Dim_Dim_Ref;
      W1      : Hidden_Dim_Ref;  --  SwiGLU gate
      W2      : Dim_Hidden_Ref;  --  down projection
      W3      : Hidden_Dim_Ref;  --  up projection
   end record;

   type Layer_Array is array (Layer_Index) of Layer_Weights;
   type Layer_Array_Ref is access Layer_Array;

   type Weights is record
      Token_Embedding : Vocab_Dim_Ref;
      Layers          : Layer_Array_Ref;
      RMS_Final       : Dim_Ref;
      --  The same object as Token_Embedding when the classifier is shared.
      Classifier      : Vocab_Dim_Ref;
   end record;

   --  Read the checkpoint at Path into typed tensors, through the same
   --  tensor sequence as Llamada.Model.Load.  Raises Model.Format_Error
   --  as Load does, and if the header is not the Config S was
   --  instantiated with.
   procedure Load (Path : String; W : out Weights);

   --  The same, and Rope, the RoPE tables the checkpoint carries
   --  (Model.Rope), for a checkpoint written from W.
   procedure Load (Path : String; W : out Weights; Rope : out Vector_Access);

   --  Load's tensors from R, opened (by Model.Open or Model.Open_Saved) on
   --  a file whose header the caller found to be S.Cfg.
   procedure Read_Weights (R : in out Model.Reader; W : out Weights);

   --  Write every tensor of X to F as float32 in memory order, in the
   --  checkpoint's order (run.c's memory_map_weights), each once, without
   --  the header or the RoPE tables: weights, gradients and AdamW's moments
   --  as the training checks read them, and as a saved checkpoint holds
   --  the moments.  Read_Tensors reads them back into X.
   procedure Write_Tensors
     (F : Ada.Streams.Stream_IO.File_Type; X : Weights)
     with Pre => X.Layers /= null;

   procedure Read_Tensors (R : in out Model.Reader; X : Weights)
     with Pre => X.Layers /= null;

   --  The same into a new file, File_Name.
   procedure Write_Tensors (File_Name : String; X : Weights)
     with Pre => X.Layers /= null;

   --  Whether every element of X is 0 or more, none a NaN: true of
   --  AdamW's second moments, averages of squares.
   function Not_Negative (X : Weights) return Boolean
     with Pre => X.Layers /= null;

   --  W as a checkpoint in run.c's format, as train.py's model_export
   --  writes model.bin (export.py's legacy_export): S.Cfg's header, the
   --  tensors as Write_Tensors writes them, with Rope after the final norm,
   --  where run.c steps over the tables.  A model loaded and written
   --  unchanged gives its file back, byte for byte.  The classifier is
   --  shared as S.Cfg says, so as W's is: export.py asks torch.equal
   --  instead, the same for model.py's models, which are always tied.
   procedure Write_Checkpoint
     (F    : Ada.Streams.Stream_IO.File_Type;
      W    : Weights;
      Rope : Vector_Access)
     with Pre => W.Layers /= null
                 and then (W.Classifier = W.Token_Embedding)
                          = S.Cfg.Shared_Classifier
                 and then Rope /= null
                 and then Long_Long_Integer (Rope'Length)
                          = Model.Rope_Floats (S.Cfg);

   type Cache_Array is array (Layer_Index) of Cache_Ref;
   type Cache_Array_Ref is access Cache_Array;

   --  run.c's RunState: the activations of one forward step plus the KV
   --  cache (one row per position, per layer).
   type Run_State is record
      X           : Dim_Ref;     --  the residual stream
      Xb          : Dim_Ref;     --  inside a residual branch
      Xb2         : Dim_Ref;     --  attention output projection
      Hb          : Hidden_Ref;  --  gate, then SwiGLU
      Hb2         : Hidden_Ref;  --  up projection
      Q           : Dim_Ref;     --  queries
      K           : KV_Ref;      --  this position's key
      V           : KV_Ref;      --  this position's value
      Att         : Att_Ref;     --  attention weights, per head
      Logits      : Vocab_Ref;   --  the output
      Key_Cache   : Cache_Array_Ref;
      Value_Cache : Cache_Array_Ref;
   end record;

   --  run.c's malloc_run_state: allocate everything, zero-filled as its
   --  calloc is.
   procedure Allocate (St : out Run_State);

   --  Run Token at position Pos and leave the next-token logits in
   --  St.Logits.  Positions must come in order 0, 1, 2, ...: position Pos
   --  attends over cache rows 0 .. Pos, written by this and earlier calls.
   procedure Forward
     (W     : Weights;
      St    : in out Run_State;
      Token : Vocab_Index;
      Pos   : Position)
     with Pre => W.Layers /= null and then St.X /= null;

   --  The sampler's functions on these logits.
   package Sampling is new Llamada.Sampling.Over (Vocab_Index, Vocab_Array);

end Llamada.Engine;
