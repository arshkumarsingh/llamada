with Llamada.Model;

--  The forward pass: one token at one position through every layer, as
--  run.c's forward (), producing the logits for the next token.
package Llamada.Transformer is

   --  One (Seq_Len, KV_Dim) cache matrix per layer: row Pos holds the key
   --  (or value) that position Pos wrote.
   type Cache_Array is array (Natural range <>) of Matrix_Access;
   type Cache_Array_Access is access Cache_Array;

   --  run.c's RunState: the activations of one forward step plus the KV
   --  cache, all on the heap.
   type Run_State is record
      X           : Vector_Access;  --  (Dim) the residual stream
      Xb          : Vector_Access;  --  (Dim) inside a residual branch
      Xb2         : Vector_Access;  --  (Dim) attention output projection
      Hb          : Vector_Access;  --  (Hidden_Dim) gate, then SwiGLU
      Hb2         : Vector_Access;  --  (Hidden_Dim) up projection
      Q           : Vector_Access;  --  (Dim) queries
      K           : Vector_Access;  --  (KV_Dim) this position's key
      V           : Vector_Access;  --  (KV_Dim) this position's value
      Att         : Vector_Access;  --  (N_Heads * Seq_Len) weights
      Logits      : Vector_Access;  --  (Vocab_Size) the output
      Key_Cache   : Cache_Array_Access;  --  (0 .. N_Layers - 1)
      Value_Cache : Cache_Array_Access;
   end record;

   --  run.c's malloc_run_state: allocate everything, zero-filled as its
   --  calloc is.
   procedure Allocate (S : out Run_State; C : Llamada.Model.Config);

   --  Run Token at position Pos and leave the next-token logits in
   --  S.Logits.  Positions must come in order 0, 1, 2, ...: position Pos
   --  attends over cache rows 0 .. Pos, written by this and earlier calls.
   procedure Forward
     (CP    : Llamada.Model.Checkpoint;
      S     : in out Run_State;
      Token : Natural;
      Pos   : Natural)
     with Pre => S.X /= null
                 and then Token < CP.Cfg.Vocab_Size
                 and then Pos < CP.Cfg.Seq_Len;

end Llamada.Transformer;
