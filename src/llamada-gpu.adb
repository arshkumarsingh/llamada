with Interfaces;

with Llamada.CUDA;

package body Llamada.GPU is

   LF : constant Character := ASCII.LF;

   --  The kernels, in PTX (NVIDIA's virtual instruction set; the driver
   --  compiles it for the device when the module is loaded).
   --
   --  matmul (out, x, w, n, d): thread i of d, out[i] = sum of
   --  w[i * n + j] * x[j] over j = 0 .. n - 1, as run.c's matmul computes
   --  it: val = 0, then val = val + w * x, j in order.  mul.rn and add.rn
   --  round each to float and are never fused into fma.rn, whose single
   --  rounding would give other bits; a scratch probe found them unfused
   --  on 1,000,000 inputs where fma.rn differed on 121,795.  Subnormals
   --  are kept (no .ftz), as on the CPU.
   PTX : constant String :=
     ".version 7.0" & LF
     & ".target sm_52" & LF
     & ".address_size 64" & LF
     & ".visible .entry matmul (.param .u64 p_out, .param .u64 p_x," & LF
     & "    .param .u64 p_w, .param .u32 p_n, .param .u32 p_d)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<8>;" & LF
     & "  .reg .f32 %f<5>;" & LF
     & "  .reg .b64 %rd<9>;" & LF
     & "  ld.param.u64 %rd1, [p_out];" & LF
     & "  ld.param.u64 %rd2, [p_x];" & LF
     & "  ld.param.u64 %rd3, [p_w];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r2, [p_d];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     --  i = block * threads a block + thread; past d, nothing to do
     & "  mov.u32 %r3, %ctaid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mov.u32 %r5, %tid.x;" & LF
     & "  mad.lo.u32 %r6, %r3, %r4, %r5;" & LF
     & "  setp.ge.u32 %p1, %r6, %r2;" & LF
     & "  @%p1 bra DONE;" & LF
     --  %rd4: row i of w, at w + i * n * 4; %rd5: x
     & "  mul.wide.u32 %rd4, %r6, %r1;" & LF
     & "  shl.b64 %rd4, %rd4, 2;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  mov.u64 %rd5, %rd2;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u32 %r7, 0;" & LF
     & "  setp.eq.u32 %p2, %r1, 0;" & LF
     & "  @%p2 bra STORE;" & LF
     & "LOOP:" & LF
     & "  ld.global.f32 %f2, [%rd4];" & LF
     & "  ld.global.f32 %f3, [%rd5];" & LF
     & "  mul.rn.f32 %f4, %f2, %f3;" & LF
     & "  add.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.u64 %rd4, %rd4, 4;" & LF
     & "  add.u64 %rd5, %rd5, 4;" & LF
     & "  add.u32 %r7, %r7, 1;" & LF
     & "  setp.lt.u32 %p2, %r7, %r1;" & LF
     & "  @%p2 bra LOOP;" & LF
     & "STORE:" & LF
     & "  mul.wide.u32 %rd6, %r6, 4;" & LF
     & "  add.u64 %rd7, %rd1, %rd6;" & LF
     & "  st.global.f32 [%rd7], %f1;" & LF
     & "DONE:" & LF
     & "  ret;" & LF
     & "}" & LF;

   Threads : constant := 256;  --  a block

   Opened      : Boolean := False;
   Kernels     : CUDA.Module;
   Matmul_Code : CUDA.Kernel;

   procedure Open is
   begin
      if Opened then
         return;
      end if;
      CUDA.Open;
      CUDA.Load (PTX, Kernels);
      Matmul_Code := CUDA.Get (Kernels, "matmul");
      Opened := True;
   end Open;

   function Is_Open return Boolean is (Opened);

   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix) is
      D       : constant Positive := Xout'Length;
      N       : constant Natural := X'Length;
      W_Bytes : constant Long_Long_Integer :=
        Long_Long_Integer (D) * Long_Long_Integer (N) * 4;
      W_D, X_D, Out_D : CUDA.Buffer;
      Out_P, X_P, W_P : aliased CUDA.Device_Pointer;
      N_32    : aliased Interfaces.Unsigned_32 := Interfaces.Unsigned_32 (N);
      D_32    : aliased Interfaces.Unsigned_32 := Interfaces.Unsigned_32 (D);
   begin
      if W_Bytes >= 2 ** 31 then
         raise CUDA.CUDA_Error with "matmul: W is 2 GiB or more";
      end if;
      --  A buffer of at least 4 bytes, so an empty X still gets one.
      CUDA.Allocate (W_D, Positive'Max (4, Natural (W_Bytes)));
      CUDA.Allocate (X_D, Positive'Max (4, N * 4));
      CUDA.Allocate (Out_D, D * 4);
      if N > 0 then
         --  W is row-major (Llamada.Matrix), its rows one after another.
         CUDA.Copy_To_Device (W_D, W'Address, Natural (W_Bytes));
         CUDA.Copy_To_Device (X_D, X'Address, N * 4);
      end if;
      Out_P := CUDA.Pointer (Out_D);
      X_P := CUDA.Pointer (X_D);
      W_P := CUDA.Pointer (W_D);
      CUDA.Launch
        (Matmul_Code,
         Blocks    => (D + Threads - 1) / Threads,
         Threads   => Threads,
         Arguments =>
           (Out_P'Address, X_P'Address, W_P'Address,
            N_32'Address, D_32'Address));
      CUDA.Copy_From_Device (Xout'Address, Out_D, D * 4);
      CUDA.Free (W_D);
      CUDA.Free (X_D);
      CUDA.Free (Out_D);
   end Matmul;

end Llamada.GPU;
