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

   --  Write every tensor of X to the file File_Name as float32 in memory
   --  order, in the checkpoint's order (run.c's memory_map_weights), each
   --  once, without the header or the RoPE tables: weights, gradients and
   --  AdamW's moments as the training checks read them.
   procedure Write_Tensors (File_Name : String; X : Weights)
     with Pre => X.Layers /= null;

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
