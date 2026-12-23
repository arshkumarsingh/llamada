with Llamada.Engine;
with Llamada.GPU;
with Llamada.Training;

--  run.c's forward () on the GPU, a position at a time: what Engine.Forward
--  computes on the CPU, bit for bit.  The weights are copied to the device
--  once (Training.Upload, exact matmuls), the KV cache stays there, each
--  step is one of Llamada.GPU's kernels, which keep the CPU's order and
--  rounding, and only the logits come back, for the sampler on the host.
--  As in run.c, a position's key and value are computed straight into
--  their cache rows (GPU.Rows_Of), and attention reads rows 0 .. Pos.
--  scripts/check.ps1, piece "gpu", compares every position's logits with
--  run.c's forward () (llamada_dump gpu_forward), tied and untied.
generic
   with package E is new Llamada.Engine (<>);
   with package T is new Llamada.Training (E);
package Llamada.Device_Engine is

   use E.S;
   use type E.Vocab_Ref;
   use type GPU.Precision;

   type Cache_Array is array (Layer_Index) of T.KV_Rows_Device;

   --  run.c's RunState on the GPU: one position's activations, a row each,
   --  and each layer's keys and values, a row a position (all zero-filled,
   --  as run.c's calloc leaves them).  Logits is the host's copy of
   --  Device_Logits.
   type Run_State is record
      X             : T.Dim_Rows_Device;     --  the residual stream
      Xb            : T.Dim_Rows_Device;     --  inside a residual branch
      Xb2           : T.Dim_Rows_Device;     --  attention's output
      Q             : T.Dim_Rows_Device;     --  the query
      Hb            : T.Hidden_Rows_Device;  --  the gate
      Hb2           : T.Hidden_Rows_Device;  --  the up projection
      H             : T.Hidden_Rows_Device;  --  SwiGLU's output
      Att           : T.Att_Rows_Device;     --  attention, per head
      Device_Logits : T.Vocab_Rows_Device;
      Keys          : Cache_Array;
      Values        : Cache_Array;
      Space         : GPU.Workspace;         --  its own stream, scratch
      Logits        : E.Vocab_Ref;           --  on the host
   end record;

   procedure Allocate (St : out Run_State)
     with Pre  => GPU.Is_Open,
          Post => St.Logits /= null and then GPU.Is_Created (St.Space);

   --  Run Token at position Pos and leave the next-token logits in
   --  St.Logits.  Positions must come in order 0, 1, 2, ..., as for
   --  Engine.Forward: position Pos attends over cache rows 0 .. Pos.  D's
   --  matmuls must be exact (run.c's bits), not on the tensor cores.
   procedure Forward
     (D     : T.Device_Weights;
      St    : in out Run_State;
      Token : Vocab_Index;
      Pos   : Position)
     with Pre => GPU.Is_Open and then D.How = GPU.Exact
                 and then St.Logits /= null
                 and then GPU.Is_Created (St.Space);

end Llamada.Device_Engine;
