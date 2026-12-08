with System;

private with Llamada.CUDA;

--  Kernels on the GPU, written in PTX and run through Llamada.CUDA, each
--  checked against run.c by scripts/check.ps1, piece "gpu".  After Open,
--  any task may call them: each makes the context current in its task.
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

   --  A matrix kept on the device, Rows by Cols, row-major as Matrix is.
   type Device_Matrix is private;

   --  Copy the Rows by Cols floats at From (a Matrix's, or a typed one's
   --  with the same layout) to the device, into M.
   procedure Upload
     (M : out Device_Matrix; From : System.Address; Rows, Cols : Positive)
     with Pre => Is_Open;

   function Rows (M : Device_Matrix) return Natural;
   function Cols (M : Device_Matrix) return Natural;

   --  Matmul for Count positions at once: for each position t, the Rows
   --  floats at Xout + t * Rows * 4 are M times the Cols floats at
   --  X + t * Cols * 4, each summed as Matmul sums (run.c's order and
   --  rounding), one thread a position and row.  X goes to the device and
   --  Xout comes back.
   procedure Matmul_Rows
     (Xout : System.Address; X : System.Address; M : Device_Matrix;
      Count : Positive)
     with Pre => Is_Open and then Rows (M) > 0;

private

   type Device_Matrix is record
      Data : CUDA.Buffer;
      Rows : Natural := 0;
      Cols : Natural := 0;
   end record;

end Llamada.GPU;
