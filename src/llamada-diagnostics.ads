with Llamada.Model;

--  Ways to look at a loaded checkpoint from the command line.
package Llamada.Diagnostics is

   --  A human-readable overview: shape, parameter count, load time.
   procedure Print_Summary
     (Path         : String;
      CP           : Llamada.Model.Checkpoint;
      Load_Seconds : Duration);

   --  The loader's view of every tensor as exact bit patterns, in the same
   --  format tools/ref_dump.c prints for run.c's view, so the two outputs
   --  can be compared line by line (scripts/check-loader.ps1).
   --
   --  Per tensor: first and last element and the wrap-around sum of all
   --  bit patterns.  A sum cannot see a transposed square matrix, so it
   --  also prints probe elements (layer, row, col) on both sides of the
   --  diagonal.
   procedure Dump_Weights (CP : Llamada.Model.Checkpoint);

end Llamada.Diagnostics;
