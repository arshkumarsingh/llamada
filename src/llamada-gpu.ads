--  Kernels on the GPU, written in PTX and run through Llamada.CUDA, each
--  checked against run.c by scripts/check.ps1, piece "gpu".  Calls must
--  come from the task that called Open (Llamada.CUDA).
package Llamada.GPU is

   --  Open the device and load the kernels; raises CUDA.No_GPU or
   --  CUDA.CUDA_Error.  Once open, calling it does nothing.
   procedure Open;

   function Is_Open return Boolean;

   --  run.c's matmul on the GPU: Xout (i) is the sum over j of
   --  W (i, j) * X (j).  One thread a row adds the products in the order
   --  of j, rounding each product and each sum to float (PTX's mul.rn and
   --  add.rn, which the driver doesn't fuse into one fma), so it gives
   --  run.c's bits.  W and X go to the device and Xout comes back on each
   --  call; a W of 2 GiB or more raises CUDA.CUDA_Error.
   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix)
     with Pre => Is_Open
                 and then Xout'Length > 0
                 and then W'Length (1) = Xout'Length
                 and then W'Length (2) = X'Length;

end Llamada.GPU;
