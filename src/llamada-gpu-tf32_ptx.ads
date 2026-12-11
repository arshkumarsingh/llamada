--  The tensor-core matmul's PTX (Llamada.GPU's TF32x3), in a module of
--  its own: its target, sm_80, is the first with TF32 tensor cores, and
--  the exact kernels must still load on an older GPU.
private package Llamada.GPU.TF32_PTX is

   --  The module's text, built once by the body (it repeats one tile's
   --  multiply-adds for each of the warp's four 16 by 8 tiles).
   function Text return String;

end Llamada.GPU.TF32_PTX;
