with System;

private with Llamada.CUDA;

--  Kernels on the GPU, written in PTX and run through Llamada.CUDA, each
--  computing what its CPU counterpart computes, bit for bit: the same
--  sums in the same order, each operation rounded on its own (PTX's .rn
--  forms, which the driver never fuses).  scripts/check.ps1, piece "gpu",
--  compares them with run.c and with the CPU.  After Open, any task may
--  call them: each makes the context current in its task first.
package Llamada.GPU is

   --  Open the device and load the kernels; raises CUDA.No_GPU or
   --  CUDA.CUDA_Error.  Once open, calling it does nothing.
   procedure Open;

   function Is_Open return Boolean;

   --  run.c's matmul on the GPU: Xout (i) is the sum over j of
   --  W (i, j) * X (j), one thread a row.  W and X go to the device and
   --  Xout comes back on each call; a W of 2 GiB or more raises
   --  CUDA.CUDA_Error.
   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix)
     with Pre => Is_Open
                 and then Xout'Length > 0
                 and then W'Length (1) = Xout'Length
                 and then W'Length (2) = X'Length;

   --  A matrix kept on the device, Rows by Cols, row-major as Matrix is.
   type Device_Matrix is private;

   function Rows (M : Device_Matrix) return Natural;
   function Cols (M : Device_Matrix) return Natural;

   --  Copy the Rows by Cols floats at From (a Matrix's, or a typed one's
   --  with the same layout) to the device, into M.
   procedure Upload
     (M : out Device_Matrix; From : System.Address; Rows, Cols : Positive)
     with Pre => Is_Open;

   --  Copy them to M again, M's shape, after the floats at From changed.
   procedure Refresh (M : Device_Matrix; From : System.Address)
     with Pre => Is_Open and then Rows (M) > 0;

   --  A Rows by Cols matrix on the device, all 0.0: for gradients.
   procedure Allocate_Zero (M : out Device_Matrix; Rows, Cols : Positive)
     with Pre => Is_Open;

   --  A task's own room on the device: a stream (CUDA.Stream), so that
   --  its work doesn't wait on other tasks', and scratch that grows to
   --  fit and is kept, so that a call allocates nothing.  Each task that
   --  uses the GPU needs its own.
   type Workspace is private;

   function Is_Created (Space : Workspace) return Boolean;

   procedure Create (Space : out Workspace)
     with Pre => Is_Open, Post => Is_Created (Space);

   --  Matmul for Count positions at once: for each position t, the Rows
   --  floats at Xout + t * Rows * 4 are M times the Cols floats at
   --  X + t * Cols * 4, each summed as Matmul sums (run.c's order and
   --  rounding), a block a row of M and 64 positions.
   procedure Matmul_Rows
     (Xout  : System.Address;
      X     : System.Address;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Rows (M) > 0 and then Is_Created (Space);

   --  Kernels.Matmul_Backward_Input for Count positions at once: for each
   --  position t, the Cols floats at DX + t * Cols * 4 are M's transpose
   --  times the Rows floats at DY + t * Rows * 4, each a sum in double
   --  over M's rows in order, clamped to +-1e300 after each term as the
   --  CPU's is, then rounded to float, to the largest float where C gives
   --  an infinity (Math.To_Real).  A block a position and 64 columns.
   procedure Matmul_Backward_Input_Rows
     (DX    : System.Address;
      DY    : System.Address;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Cols (M) > 0 and then Is_Created (Space);

   --  Kernels.Matmul_Backward_Weights for Count positions in turn: DW
   --  (i, j) += the Rows (DW) floats at DY + t * Rows * 4, element i,
   --  times the Cols (DW) floats at X + t * Cols * 4, element j, for
   --  t = 0, 1, ... in order, each term rounded and added as the CPU adds
   --  it.  A block a row of DW and 64 columns.
   procedure Matmul_Backward_Weights_Rows
     (DW    : Device_Matrix;
      DY    : System.Address;
      X     : System.Address;
      Count : Positive;
      Space : Workspace)
     with Pre => Is_Open and then Cols (DW) > 0 and then Is_Created (Space);

   --  For t = 0, 1, ..., Count - 1 in order: row Tokens (t) of DE +=
   --  the Cols (DE) floats at DX + t * Cols * 4.  Tokens is Count 32-bit
   --  unsigned row numbers, each below Rows (DE).
   procedure Embedding_Backward
     (DE     : Device_Matrix;
      Tokens : System.Address;
      DX     : System.Address;
      Count  : Positive;
      Space  : Workspace)
     with Pre => Is_Open and then Cols (DE) > 0 and then Is_Created (Space);

   --  Into := Into + From, element by element; the same shape.
   procedure Add (Into, From : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space)
                 and then Rows (Into) = Rows (From)
                 and then Cols (Into) = Cols (From);

   --  M := 0.0.
   procedure Zero (M : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

   --  Copy M to the Rows by Cols floats at To.
   procedure Download
     (To : System.Address; M : Device_Matrix; Space : Workspace)
     with Pre => Is_Open and then Is_Created (Space);

private

   type Device_Matrix is record
      Data : CUDA.Buffer;
      Rows : Natural := 0;
      Cols : Natural := 0;
   end record;

   type Workspace_Record is record
      On      : CUDA.Stream;
      A, B, C : CUDA.Buffer;   --  scratch, each grown to fit
   end record;

   type Workspace is access Workspace_Record;

end Llamada.GPU;
