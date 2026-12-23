with Llamada.GPU.Step_PTX;
with Llamada.GPU.TF32_PTX;
with Llamada.Math;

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
     & "}" & LF
     --  matmul_rows (out, x, w, n, d, count): block (i, b), thread k, for
     --  position t = b * 64 + k: out[t * d + i] = the sum of
     --  w[i * n + j] * x[t * n + j] over j in order, rounded as matmul's.
     --  A block's threads read the same row of w, which the device's
     --  caches serve once.
     & ".visible .entry matmul_rows (.param .u64 p_out, .param .u64 p_x," & LF
     & "    .param .u64 p_w, .param .u32 p_n, .param .u32 p_d," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<11>;" & LF
     & "  .reg .f32 %f<5>;" & LF
     & "  .reg .b64 %rd<9>;" & LF
     & "  ld.param.u64 %rd1, [p_out];" & LF
     & "  ld.param.u64 %rd2, [p_x];" & LF
     & "  ld.param.u64 %rd3, [p_w];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r2, [p_d];" & LF
     & "  ld.param.u32 %r3, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     --  i = block x; t = block y * threads a block + thread
     & "  mov.u32 %r4, %ctaid.x;" & LF
     & "  mov.u32 %r5, %ctaid.y;" & LF
     & "  mov.u32 %r6, %ntid.x;" & LF
     & "  mov.u32 %r7, %tid.x;" & LF
     & "  mad.lo.u32 %r8, %r5, %r6, %r7;" & LF
     & "  setp.ge.u32 %p1, %r8, %r3;" & LF
     & "  @%p1 bra RDONE;" & LF
     --  %rd4: row i of w; %rd5: row t of x
     & "  mul.wide.u32 %rd4, %r4, %r1;" & LF
     & "  shl.b64 %rd4, %rd4, 2;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  mul.wide.u32 %rd5, %r8, %r1;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u32 %r9, 0;" & LF
     & "  setp.eq.u32 %p2, %r1, 0;" & LF
     & "  @%p2 bra RSTORE;" & LF
     & "RLOOP:" & LF
     & "  ld.global.f32 %f2, [%rd4];" & LF
     & "  ld.global.f32 %f3, [%rd5];" & LF
     & "  mul.rn.f32 %f4, %f2, %f3;" & LF
     & "  add.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.u64 %rd4, %rd4, 4;" & LF
     & "  add.u64 %rd5, %rd5, 4;" & LF
     & "  add.u32 %r9, %r9, 1;" & LF
     & "  setp.lt.u32 %p2, %r9, %r1;" & LF
     & "  @%p2 bra RLOOP;" & LF
     & "RSTORE:" & LF
     --  out[t * d + i], in 64 bits (t * d can pass 2^32)
     & "  mul.wide.u32 %rd6, %r8, %r2;" & LF
     & "  cvt.u64.u32 %rd7, %r4;" & LF
     & "  add.u64 %rd6, %rd6, %rd7;" & LF
     & "  shl.b64 %rd6, %rd6, 2;" & LF
     & "  add.u64 %rd8, %rd1, %rd6;" & LF
     & "  st.global.f32 [%rd8], %f1;" & LF
     & "RDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  mbi_rows (dx, dy, w, n, d, count): block (b, t), thread k, column
     --  j = b * 64 + k: dx[t * n + j] = the sum over i = 0 .. d - 1 of
     --  w[i * n + j] * dy[t * d + i], each product of two floats exact in
     --  double, added in double, clamped to +-1e300 (min, then max, as
     --  the CPU's Long_Float'Max (-Limit, Long_Float'Min (Limit, .))),
     --  rounded to float once; an infinity becomes the largest float of
     --  its sign (Math.To_Real).  A block's threads read consecutive
     --  floats of a row of w.
     & ".visible .entry mbi_rows (.param .u64 p_dx, .param .u64 p_dy," & LF
     & "    .param .u64 p_w, .param .u32 p_n, .param .u32 p_d," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<4>;" & LF
     & "  .reg .b32 %r<12>;" & LF
     & "  .reg .f32 %f<5>;" & LF
     & "  .reg .f64 %fd<8>;" & LF
     & "  .reg .b64 %rd<10>;" & LF
     & "  ld.param.u64 %rd1, [p_dx];" & LF
     & "  ld.param.u64 %rd2, [p_dy];" & LF
     & "  ld.param.u64 %rd3, [p_w];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r2, [p_d];" & LF
     & "  ld.param.u32 %r3, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r4, %ctaid.x;" & LF
     & "  mov.u32 %r5, %ntid.x;" & LF
     & "  mov.u32 %r6, %tid.x;" & LF
     & "  mad.lo.u32 %r7, %r4, %r5, %r6;" & LF
     & "  mov.u32 %r8, %ctaid.y;" & LF
     & "  setp.ge.u32 %p1, %r7, %r1;" & LF
     & "  @%p1 bra IDONE;" & LF
     & "  setp.ge.u32 %p1, %r8, %r3;" & LF
     & "  @%p1 bra IDONE;" & LF
     --  %rd4: w[0][j]; %rd5: dy[t][0]; %rd6: a row of w, n * 4 bytes
     & "  mul.wide.u32 %rd4, %r7, 4;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  mul.wide.u32 %rd5, %r8, %r2;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  mul.wide.u32 %rd6, %r1, 4;" & LF
     & "  mov.f64 %fd1, 0d0000000000000000;" & LF
     & "  mov.f64 %fd5, 0d7E37E43C8800759C;" & LF
     & "  neg.f64 %fd6, %fd5;" & LF
     & "  mov.u32 %r9, 0;" & LF
     & "  setp.eq.u32 %p2, %r2, 0;" & LF
     & "  @%p2 bra ISTORE;" & LF
     & "ILOOP:" & LF
     & "  ld.global.f32 %f1, [%rd4];" & LF
     & "  ld.global.f32 %f2, [%rd5];" & LF
     & "  cvt.f64.f32 %fd2, %f1;" & LF
     & "  cvt.f64.f32 %fd3, %f2;" & LF
     & "  mul.rn.f64 %fd4, %fd2, %fd3;" & LF
     & "  add.rn.f64 %fd1, %fd1, %fd4;" & LF
     & "  min.f64 %fd1, %fd1, %fd5;" & LF
     & "  max.f64 %fd1, %fd1, %fd6;" & LF
     & "  add.u64 %rd4, %rd4, %rd6;" & LF
     & "  add.u64 %rd5, %rd5, 4;" & LF
     & "  add.u32 %r9, %r9, 1;" & LF
     & "  setp.lt.u32 %p2, %r9, %r2;" & LF
     & "  @%p2 bra ILOOP;" & LF
     & "ISTORE:" & LF
     & "  cvt.rn.f32.f64 %f3, %fd1;" & LF
     & "  abs.f32 %f4, %f3;" & LF
     & "  setp.eq.f32 %p3, %f4, 0f7F800000;" & LF
     & "  mov.b32 %r10, %f3;" & LF
     & "  and.b32 %r10, %r10, 0x80000000;" & LF
     & "  or.b32 %r10, %r10, 0x7F7FFFFF;" & LF
     & "  mov.b32 %f4, %r10;" & LF
     & "  selp.f32 %f3, %f4, %f3, %p3;" & LF
     & "  mul.wide.u32 %rd7, %r8, %r1;" & LF
     & "  cvt.u64.u32 %rd8, %r7;" & LF
     & "  add.u64 %rd7, %rd7, %rd8;" & LF
     & "  shl.b64 %rd7, %rd7, 2;" & LF
     & "  add.u64 %rd9, %rd1, %rd7;" & LF
     & "  st.global.f32 [%rd9], %f3;" & LF
     & "IDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  mbw_rows (dw, dy, x, n, d, count): block (b, i), thread k, column
     --  j = b * 64 + k: dw[i * n + j] += dy[t * d + i] * x[t * n + j] for
     --  t = 0, 1, ... in order, each product and sum rounded to float.
     & ".visible .entry mbw_rows (.param .u64 p_dw, .param .u64 p_dy," & LF
     & "    .param .u64 p_x, .param .u32 p_n, .param .u32 p_d," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<11>;" & LF
     & "  .reg .f32 %f<5>;" & LF
     & "  .reg .b64 %rd<11>;" & LF
     & "  ld.param.u64 %rd1, [p_dw];" & LF
     & "  ld.param.u64 %rd2, [p_dy];" & LF
     & "  ld.param.u64 %rd3, [p_x];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r2, [p_d];" & LF
     & "  ld.param.u32 %r3, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r4, %ctaid.x;" & LF
     & "  mov.u32 %r5, %ntid.x;" & LF
     & "  mov.u32 %r6, %tid.x;" & LF
     & "  mad.lo.u32 %r7, %r4, %r5, %r6;" & LF
     & "  mov.u32 %r8, %ctaid.y;" & LF
     & "  setp.ge.u32 %p1, %r7, %r1;" & LF
     & "  @%p1 bra WDONE;" & LF
     --  %rd4: dw[i][j]; %rd5: dy[0][i], then d * 4 bytes on;
     --  %rd6: x[0][j], then n * 4 bytes on
     & "  mul.wide.u32 %rd4, %r8, %r1;" & LF
     & "  cvt.u64.u32 %rd7, %r7;" & LF
     & "  add.u64 %rd4, %rd4, %rd7;" & LF
     & "  shl.b64 %rd4, %rd4, 2;" & LF
     & "  add.u64 %rd4, %rd1, %rd4;" & LF
     & "  mul.wide.u32 %rd5, %r8, 4;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  mul.wide.u32 %rd6, %r7, 4;" & LF
     & "  add.u64 %rd6, %rd3, %rd6;" & LF
     & "  mul.wide.u32 %rd8, %r2, 4;" & LF
     & "  mul.wide.u32 %rd9, %r1, 4;" & LF
     & "  ld.global.f32 %f1, [%rd4];" & LF
     & "  mov.u32 %r9, 0;" & LF
     & "  setp.eq.u32 %p2, %r3, 0;" & LF
     & "  @%p2 bra WSTORE;" & LF
     & "WLOOP:" & LF
     & "  ld.global.f32 %f2, [%rd5];" & LF
     & "  ld.global.f32 %f3, [%rd6];" & LF
     & "  mul.rn.f32 %f4, %f2, %f3;" & LF
     & "  add.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.u64 %rd5, %rd5, %rd8;" & LF
     & "  add.u64 %rd6, %rd6, %rd9;" & LF
     & "  add.u32 %r9, %r9, 1;" & LF
     & "  setp.lt.u32 %p2, %r9, %r3;" & LF
     & "  @%p2 bra WLOOP;" & LF
     & "WSTORE:" & LF
     & "  st.global.f32 [%rd4], %f1;" & LF
     & "WDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  emb_backward (de, tokens, dx, n, count): thread j of n: for
     --  t = 0, 1, ... in order, de[tokens[t] * n + j] += dx[t * n + j].
     & ".visible .entry emb_backward (.param .u64 p_de," & LF
     & "    .param .u64 p_tok, .param .u64 p_dx, .param .u32 p_n," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<10>;" & LF
     & "  .reg .f32 %f<4>;" & LF
     & "  .reg .b64 %rd<11>;" & LF
     & "  ld.param.u64 %rd1, [p_de];" & LF
     & "  ld.param.u64 %rd2, [p_tok];" & LF
     & "  ld.param.u64 %rd3, [p_dx];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r3, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r4, %ctaid.x;" & LF
     & "  mov.u32 %r5, %ntid.x;" & LF
     & "  mov.u32 %r6, %tid.x;" & LF
     & "  mad.lo.u32 %r7, %r4, %r5, %r6;" & LF
     & "  setp.ge.u32 %p1, %r7, %r1;" & LF
     & "  @%p1 bra EDONE;" & LF
     & "  cvt.u64.u32 %rd4, %r7;" & LF
     & "  mul.wide.u32 %rd5, %r7, 4;" & LF
     & "  add.u64 %rd5, %rd3, %rd5;" & LF
     & "  mul.wide.u32 %rd9, %r1, 4;" & LF
     & "  mov.u32 %r9, 0;" & LF
     & "  setp.eq.u32 %p2, %r3, 0;" & LF
     & "  @%p2 bra EDONE;" & LF
     & "ELOOP:" & LF
     & "  mul.wide.u32 %rd6, %r9, 4;" & LF
     & "  add.u64 %rd6, %rd2, %rd6;" & LF
     & "  ld.global.u32 %r8, [%rd6];" & LF
     & "  mul.wide.u32 %rd7, %r8, %r1;" & LF
     & "  add.u64 %rd7, %rd7, %rd4;" & LF
     & "  shl.b64 %rd7, %rd7, 2;" & LF
     & "  add.u64 %rd7, %rd1, %rd7;" & LF
     & "  ld.global.f32 %f1, [%rd7];" & LF
     & "  ld.global.f32 %f2, [%rd5];" & LF
     & "  add.rn.f32 %f1, %f1, %f2;" & LF
     & "  st.global.f32 [%rd7], %f1;" & LF
     & "  add.u64 %rd5, %rd5, %rd9;" & LF
     & "  add.u32 %r9, %r9, 1;" & LF
     & "  setp.lt.u32 %p2, %r9, %r3;" & LF
     & "  @%p2 bra ELOOP;" & LF
     & "EDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  add_into (into, from, count): into[k] = into[k] + from[k].
     & ".visible .entry add_into (.param .u64 p_into," & LF
     & "    .param .u64 p_from, .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<8>;" & LF
     & "  .reg .f32 %f<3>;" & LF
     & "  .reg .b64 %rd<6>;" & LF
     & "  ld.param.u64 %rd1, [p_into];" & LF
     & "  ld.param.u64 %rd2, [p_from];" & LF
     & "  ld.param.u32 %r1, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  mov.u32 %r4, %ctaid.x;" & LF
     & "  mov.u32 %r5, %ntid.x;" & LF
     & "  mov.u32 %r6, %tid.x;" & LF
     & "  mad.lo.u32 %r7, %r4, %r5, %r6;" & LF
     & "  setp.ge.u32 %p1, %r7, %r1;" & LF
     & "  @%p1 bra ADONE;" & LF
     & "  mul.wide.u32 %rd3, %r7, 4;" & LF
     & "  add.u64 %rd4, %rd1, %rd3;" & LF
     & "  add.u64 %rd5, %rd2, %rd3;" & LF
     & "  ld.global.f32 %f1, [%rd4];" & LF
     & "  ld.global.f32 %f2, [%rd5];" & LF
     & "  add.rn.f32 %f1, %f1, %f2;" & LF
     & "  st.global.f32 [%rd4], %f1;" & LF
     & "ADONE:" & LF
     & "  ret;" & LF
     & "}" & LF;

   Threads : constant := 256;  --  a block

   --  matmul_rows' block: 64 positions, so that stories15M's 256 take four
   --  rows of blocks and the "sequence" piece's 37 a part of one, and the
   --  checks reach both.  The backward kernels' blocks: 64 columns.
   Rows_Threads : constant := 64;

   Opened    : Boolean := False;
   Kernels   : CUDA.Module;
   K_Matmul  : CUDA.Kernel;
   K_Rows    : CUDA.Kernel;
   K_Input   : CUDA.Kernel;
   K_Weights : CUDA.Kernel;
   K_Embed   : CUDA.Kernel;
   K_Add     : CUDA.Kernel;
   Step      : CUDA.Module;      --  Step_PTX's kernels
   K_Exp_All : CUDA.Kernel;
   K_CE_Max  : CUDA.Kernel;
   K_CE_Sum  : CUDA.Kernel;
   K_CE_Back : CUDA.Kernel;
   K_Embed_Rows, K_RMS_Norm, K_Rope, K_Scores, K_Values, K_Add_Rows,
   K_SwiGLU  : CUDA.Kernel;
   K_RMS_Back, K_RMS_DW, K_SwiGLU_Back, K_Back_DS, K_Back_DQ,
   K_Back_DKV : CUDA.Kernel;
   Tensor    : Boolean := False;  --  TF32_PTX's kernels loaded
   Tensors   : CUDA.Module;
   K_TF32x3  : CUDA.Kernel;
   K_Reduce  : CUDA.Kernel;

   --  The major part of the device's compute capability ("8.9": 8).
   function Major return Natural is
      S : constant String := CUDA.Compute_Capability;
   begin
      for I in S'Range loop
         if S (I) = '.' then
            return Natural'Value (S (S'First .. I - 1));
         end if;
      end loop;
      return Natural'Value (S);
   end Major;

   procedure Open is
   begin
      if Opened then
         return;
      end if;
      CUDA.Open;
      CUDA.Load (PTX, Kernels);
      K_Matmul := CUDA.Get (Kernels, "matmul");
      K_Rows := CUDA.Get (Kernels, "matmul_rows");
      K_Input := CUDA.Get (Kernels, "mbi_rows");
      K_Weights := CUDA.Get (Kernels, "mbw_rows");
      K_Embed := CUDA.Get (Kernels, "emb_backward");
      K_Add := CUDA.Get (Kernels, "add_into");
      CUDA.Load (Step_PTX.Text, Step);
      K_Exp_All := CUDA.Get (Step, "exp_all");
      K_CE_Max := CUDA.Get (Step, "ce_max");
      K_CE_Sum := CUDA.Get (Step, "ce_sum");
      K_CE_Back := CUDA.Get (Step, "ce_backward");
      K_Embed_Rows := CUDA.Get (Step, "embed_rows");
      K_RMS_Norm := CUDA.Get (Step, "rmsnorm_rows");
      K_Rope := CUDA.Get (Step, "rope_rows");
      K_Scores := CUDA.Get (Step, "attn_scores");
      K_Values := CUDA.Get (Step, "attn_values");
      K_Add_Rows := CUDA.Get (Step, "add_rows");
      K_SwiGLU := CUDA.Get (Step, "swiglu_rows");
      K_RMS_Back := CUDA.Get (Step, "rmsnorm_back_rows");
      K_RMS_DW := CUDA.Get (Step, "rmsnorm_dweight");
      K_SwiGLU_Back := CUDA.Get (Step, "swiglu_back_rows");
      K_Back_DS := CUDA.Get (Step, "attn_back_ds");
      K_Back_DQ := CUDA.Get (Step, "attn_back_dq");
      K_Back_DKV := CUDA.Get (Step, "attn_back_dkv");
      --  The tensor cores' module only where it can load: sm_80 on.
      Tensor := Major >= 8;
      if Tensor then
         CUDA.Load (TF32_PTX.Text, Tensors);
         K_TF32x3 := CUDA.Get (Tensors, "tf32x3_mm");
         K_Reduce := CUDA.Get (Tensors, "tf32_reduce");
      end if;
      Opened := True;
   end Open;

   function Is_Open return Boolean is (Opened);

   function Has_Tensor_Cores return Boolean is (Tensor);

   --  Bytes for Count by Width floats, refusing 2 GiB or more.
   function Bytes_Of (Count, Width : Natural; What : String) return Natural
   is
      B : constant Long_Long_Integer :=
        Long_Long_Integer (Count) * Long_Long_Integer (Width) * 4;
   begin
      if B >= 2 ** 31 then
         raise CUDA.CUDA_Error with What & ": 2 GiB or more at once";
      end if;
      return Natural (B);
   end Bytes_Of;

   function U32 (N : Natural) return Interfaces.Unsigned_32 is
     (Interfaces.Unsigned_32 (N));

   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix) is
      D       : constant Positive := Xout'Length;
      N       : constant Natural := X'Length;
      W_Bytes : constant Natural := Bytes_Of (D, N, "matmul");
      W_D, X_D, Out_D : CUDA.Buffer;
      Out_P, X_P, W_P : aliased CUDA.Device_Pointer;
      N_32    : aliased constant Interfaces.Unsigned_32 := U32 (N);
      D_32    : aliased constant Interfaces.Unsigned_32 := U32 (D);
   begin
      CUDA.Attach;
      --  A buffer of at least 4 bytes, so an empty X still gets one.
      CUDA.Allocate (W_D, Positive'Max (4, W_Bytes));
      CUDA.Allocate (X_D, Positive'Max (4, N * 4));
      CUDA.Allocate (Out_D, D * 4);
      if N > 0 then
         --  W is row-major (Llamada.Matrix), its rows one after another.
         CUDA.Copy_To_Device (W_D, W'Address, W_Bytes);
         CUDA.Copy_To_Device (X_D, X'Address, N * 4);
      end if;
      Out_P := CUDA.Pointer (Out_D);
      X_P := CUDA.Pointer (X_D);
      W_P := CUDA.Pointer (W_D);
      CUDA.Launch
        (K_Matmul,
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

   function Rows (M : Device_Matrix) return Natural is (M.Rows);
   function Cols (M : Device_Matrix) return Natural is (M.Cols);

   function Rows_Of
     (M : Device_Matrix; First : Natural; Count : Positive)
      return Device_Matrix is
     ((Data => CUDA.Part (M.Data, First * M.Cols * 4, Count * M.Cols * 4),
       Rows => Count,
       Cols => M.Cols));

   procedure Upload
     (M : out Device_Matrix; From : System.Address; Rows, Cols : Positive)
   is
      Bytes : constant Natural := Bytes_Of (Rows, Cols, "a matrix");
   begin
      CUDA.Attach;
      CUDA.Allocate (M.Data, Bytes);
      CUDA.Copy_To_Device (M.Data, From, Bytes);
      CUDA.Synchronize (CUDA.Null_Stream);
      M.Rows := Rows;
      M.Cols := Cols;
   end Upload;

   procedure Refresh (M : Device_Matrix; From : System.Address) is
   begin
      CUDA.Attach;
      CUDA.Copy_To_Device (M.Data, From, M.Rows * M.Cols * 4);
      CUDA.Synchronize (CUDA.Null_Stream);
   end Refresh;

   procedure Allocate_Zero (M : out Device_Matrix; Rows, Cols : Positive) is
      Bytes : constant Natural := Bytes_Of (Rows, Cols, "a matrix");
   begin
      CUDA.Attach;
      CUDA.Allocate (M.Data, Bytes);
      CUDA.Zero (M.Data, Bytes);
      CUDA.Synchronize (CUDA.Null_Stream);
      M.Rows := Rows;
      M.Cols := Cols;
   end Allocate_Zero;

   function Is_Created (Space : Workspace) return Boolean is
     (Space /= null);

   procedure Create (Space : out Workspace) is
   begin
      CUDA.Attach;
      Space := new Workspace_Record;
      CUDA.Create (Space.On);
   end Create;

   --  B, made at least Bytes long (bigger than asked, so that it rarely
   --  grows: freeing device memory waits for the whole device).
   procedure Fit (B : in out CUDA.Buffer; Bytes : Natural) is
   begin
      if CUDA.Size (B) < Bytes then
         CUDA.Free (B);
         CUDA.Allocate (B, Positive'Max (4, Bytes));
      end if;
   end Fit;

   procedure Set_Precision (Space : Workspace; How : Precision) is
   begin
      Space.How := How;
   end Set_Precision;

   procedure Add (Into, From : Device_Matrix; Space : Workspace) is
      Count    : constant Natural := Into.Rows * Into.Cols;
      Into_P, From_P : aliased CUDA.Device_Pointer;
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      if Count = 0 then
         return;
      end if;
      CUDA.Attach;
      Into_P := CUDA.Pointer (Into.Data);
      From_P := CUDA.Pointer (From.Data);
      CUDA.Launch
        (K_Add,
         Blocks    => (Count + Threads - 1) / Threads,
         Threads   => Threads,
         Arguments => (Into_P'Address, From_P'Address, Count_32'Address),
         On        => Space.On);
   end Add;

   procedure Zero (M : Device_Matrix; Space : Workspace) is
   begin
      CUDA.Attach;
      CUDA.Zero (M.Data, M.Rows * M.Cols * 4, Space.On);
      CUDA.Synchronize (Space.On);
   end Zero;

   procedure Download
     (To : System.Address; M : Device_Matrix; Space : Workspace) is
   begin
      CUDA.Attach;
      CUDA.Copy_From_Device (To, M.Data, M.Rows * M.Cols * 4, Space.On);
   end Download;

   procedure Exp_All
     (To    : System.Address;
      First : Interfaces.Unsigned_32;
      Count : Positive;
      Space : Workspace)
   is
      Bytes    : constant Natural := Bytes_Of (Count, 1, "exp_all");
      Out_P    : aliased CUDA.Device_Pointer;
      First_32 : aliased constant Interfaces.Unsigned_32 := First;
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.A, Bytes);
      Out_P := CUDA.Pointer (Space.A);
      CUDA.Launch
        (K_Exp_All,
         Blocks    => (Count + Threads - 1) / Threads,
         Threads   => Threads,
         Arguments => (Out_P'Address, First_32'Address, Count_32'Address),
         On        => Space.On);
      CUDA.Copy_From_Device (To, Space.A, Bytes, Space.On);
   end Exp_All;

   --  A matrix's device address.
   function Ptr (M : Device_Matrix) return CUDA.Device_Pointer is
     (CUDA.Pointer (M.Data));

   --  Blocks of Threads threads for Total threads' work.
   function Blocks_For (Total : Positive) return Positive is
     ((Total + Threads - 1) / Threads);

   --  On the tensor cores, in TF32x3: C (i, j) := C0 (i, j)
   --  + the sum over k < K of A (i, k) * B (k, j), for i < M and j < N,
   --  element (i, j) of a matrix X being X's float i * X_RS + j * X_CS,
   --  C0 C's own value with From_C, else 0 (TF32_PTX).  A sum of more
   --  than Split_Terms terms is split into chunks, their sums kept in
   --  Space.Partial and added by tf32_reduce.
   procedure Tensor_Matmul
     (C, A, B    : Device_Matrix;
      M, N, K    : Positive;
      A_RS, A_CS : Natural;
      B_RS, B_CS : Natural;
      C_RS, C_CS : Natural;
      From_C     : Boolean;
      Space      : Workspace)
   is
      use type Interfaces.Unsigned_32;
      Chunks   : constant Positive := (K + Split_Terms - 1) / Split_Terms;
      Split    : constant Boolean := Chunks > 1;
      Tiles    : constant Positive := (M + 63) / 64;
      C_P      : aliased constant CUDA.Device_Pointer := Ptr (C);
      A_P      : aliased constant CUDA.Device_Pointer := Ptr (A);
      B_P      : aliased constant CUDA.Device_Pointer := Ptr (B);
      Part_P   : aliased CUDA.Device_Pointer := 0;
      M_32     : aliased constant Interfaces.Unsigned_32 := U32 (M);
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (N);
      K_32     : aliased constant Interfaces.Unsigned_32 := U32 (K);
      ARS_32   : aliased constant Interfaces.Unsigned_32 := U32 (A_RS);
      ACS_32   : aliased constant Interfaces.Unsigned_32 := U32 (A_CS);
      BRS_32   : aliased constant Interfaces.Unsigned_32 := U32 (B_RS);
      BCS_32   : aliased constant Interfaces.Unsigned_32 := U32 (B_CS);
      CRS_32   : aliased constant Interfaces.Unsigned_32 := U32 (C_RS);
      CCS_32   : aliased constant Interfaces.Unsigned_32 := U32 (C_CS);
      Flags    : aliased constant Interfaces.Unsigned_32 :=
        (if From_C then 1 else 0) + (if Split then 4 else 0);
      Tiles_32 : aliased constant Interfaces.Unsigned_32 := U32 (Tiles);
      Chunk_32 : aliased constant Interfaces.Unsigned_32 :=
        U32 (if Split then Split_Terms else K);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Chunks);
   begin
      if Split then
         Fit (Space.Partial,
              Bytes_Of (Chunks * M, N, "tensor cores' partial sums"));
         Part_P := CUDA.Pointer (Space.Partial);
      end if;
      CUDA.Launch
        (K_TF32x3,
         Blocks    => (N + 31) / 32,
         Blocks_Y  => Tiles * Chunks,
         Threads   => 128,
         Arguments =>
           (C_P'Address, A_P'Address, B_P'Address, Part_P'Address,
            M_32'Address, N_32'Address, K_32'Address,
            ARS_32'Address, ACS_32'Address, BRS_32'Address,
            BCS_32'Address, CRS_32'Address, CCS_32'Address,
            Flags'Address, Tiles_32'Address, Chunk_32'Address),
         On        => Space.On,
         Wait      => False);
      if Split then
         CUDA.Launch
           (K_Reduce,
            Blocks    => Blocks_For (M * N),
            Threads   => Threads,
            Arguments =>
              (C_P'Address, Part_P'Address, M_32'Address, N_32'Address,
               CRS_32'Address, CCS_32'Address, Count_32'Address,
               Flags'Address),
            On        => Space.On,
            Wait      => False);
      end if;
   end Tensor_Matmul;

   procedure Matmul_Rows
     (Xout  : Device_Matrix;
      X     : Device_Matrix;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      Out_P    : aliased constant CUDA.Device_Pointer := Ptr (Xout);
      X_P      : aliased constant CUDA.Device_Pointer := Ptr (X);
      W_P      : aliased constant CUDA.Device_Pointer := Ptr (M);
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      if Space.How /= Exact then
         --  Xout (t, i) := the sum over j of X (t, j) * M (i, j).
         Tensor_Matmul
           (C => Xout, A => X, B => M, M => Count, N => M.Rows,
            K => M.Cols, A_RS => X.Cols, A_CS => 1, B_RS => 1,
            B_CS => M.Cols, C_RS => Xout.Cols, C_CS => 1, From_C => False,
            Space => Space);
         return;
      end if;
      CUDA.Launch
        (K_Rows,
         Blocks    => M.Rows,
         Blocks_Y  => (Count + Rows_Threads - 1) / Rows_Threads,
         Threads   => Rows_Threads,
         Arguments =>
           (Out_P'Address, X_P'Address, W_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On,
         Wait      => False);
   end Matmul_Rows;

   procedure Matmul_Backward_Input_Rows
     (DX    : Device_Matrix;
      DY    : Device_Matrix;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      DX_P     : aliased constant CUDA.Device_Pointer := Ptr (DX);
      DY_P     : aliased constant CUDA.Device_Pointer := Ptr (DY);
      W_P      : aliased constant CUDA.Device_Pointer := Ptr (M);
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      if Space.How /= Exact then
         --  DX (t, j) := the sum over i of DY (t, i) * M (i, j).
         Tensor_Matmul
           (C => DX, A => DY, B => M, M => Count, N => M.Cols,
            K => M.Rows, A_RS => DY.Cols, A_CS => 1, B_RS => M.Cols,
            B_CS => 1, C_RS => DX.Cols, C_CS => 1, From_C => False,
            Space => Space);
         return;
      end if;
      CUDA.Launch
        (K_Input,
         Blocks    => (M.Cols + Rows_Threads - 1) / Rows_Threads,
         Blocks_Y  => Count,
         Threads   => Rows_Threads,
         Arguments =>
           (DX_P'Address, DY_P'Address, W_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On,
         Wait      => False);
   end Matmul_Backward_Input_Rows;

   procedure Matmul_Backward_Weights_Rows
     (DW    : Device_Matrix;
      DY    : Device_Matrix;
      X     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      DW_P     : aliased constant CUDA.Device_Pointer := Ptr (DW);
      DY_P     : aliased constant CUDA.Device_Pointer := Ptr (DY);
      X_P      : aliased constant CUDA.Device_Pointer := Ptr (X);
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (DW.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (DW.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      if Space.How /= Exact then
         --  DW (i, j) += the sum over t of DY (t, i) * X (t, j).
         Tensor_Matmul
           (C => DW, A => DY, B => X, M => DW.Rows, N => DW.Cols,
            K => Count, A_RS => 1, A_CS => DY.Cols, B_RS => X.Cols,
            B_CS => 1, C_RS => DW.Cols, C_CS => 1, From_C => True,
            Space => Space);
         return;
      end if;
      CUDA.Launch
        (K_Weights,
         Blocks    => (DW.Cols + Rows_Threads - 1) / Rows_Threads,
         Blocks_Y  => DW.Rows,
         Threads   => Rows_Threads,
         Arguments =>
           (DW_P'Address, DY_P'Address, X_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On,
         Wait      => False);
   end Matmul_Backward_Weights_Rows;

   procedure Embedding_Backward
     (DE    : Device_Matrix;
      DX    : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      DE_P     : aliased constant CUDA.Device_Pointer := Ptr (DE);
      Tok_P    : aliased CUDA.Device_Pointer;
      DX_P     : aliased constant CUDA.Device_Pointer := Ptr (DX);
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (DE.Cols);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Tok_P := CUDA.Pointer (Space.Tokens);
      CUDA.Launch
        (K_Embed,
         Blocks    => (DE.Cols + Rows_Threads - 1) / Rows_Threads,
         Threads   => Rows_Threads,
         Arguments =>
           (DE_P'Address, Tok_P'Address, DX_P'Address,
            N_32'Address, Count_32'Address),
         On        => Space.On,
         Wait      => False);
   end Embedding_Backward;

   procedure Embed_Rows
     (X     : Device_Matrix;
      E     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      X_P   : aliased constant CUDA.Device_Pointer := Ptr (X);
      E_P   : aliased constant CUDA.Device_Pointer := Ptr (E);
      Tok_P : aliased CUDA.Device_Pointer;
      N_32  : aliased constant Interfaces.Unsigned_32 := U32 (X.Cols);
   begin
      CUDA.Attach;
      Tok_P := CUDA.Pointer (Space.Tokens);
      CUDA.Launch
        (K_Embed_Rows,
         Blocks    => Blocks_For (X.Cols),
         Blocks_Y  => Count,
         Threads   => Threads,
         Arguments =>
           (X_P'Address, E_P'Address, Tok_P'Address, N_32'Address),
         On        => Space.On,
         Wait      => False);
   end Embed_Rows;

   procedure RMS_Norm_Rows
     (O      : Device_Matrix;
      X      : Device_Matrix;
      Weight : Device_Matrix;
      Count  : Positive;
      Space  : Workspace)
   is
      O_P  : aliased constant CUDA.Device_Pointer := Ptr (O);
      X_P  : aliased constant CUDA.Device_Pointer := Ptr (X);
      W_P  : aliased constant CUDA.Device_Pointer := Ptr (Weight);
      N_32 : aliased constant Interfaces.Unsigned_32 := U32 (X.Cols);
   begin
      CUDA.Attach;
      CUDA.Launch
        (K_RMS_Norm,
         Blocks    => Count,
         Threads   => Threads,
         Arguments =>
           (O_P'Address, X_P'Address, W_P'Address, N_32'Address),
         On        => Space.On,
         Wait      => False);
   end RMS_Norm_Rows;

   procedure Rope_Rows
     (Q         : Device_Matrix;
      K         : Device_Matrix;
      Table     : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Backward  : Boolean;
      Space     : Workspace)
   is
      Q_P     : aliased constant CUDA.Device_Pointer := Ptr (Q);
      K_P     : aliased constant CUDA.Device_Pointer := Ptr (K);
      Table_P : aliased constant CUDA.Device_Pointer := Ptr (Table);
      DQ_32   : aliased constant Interfaces.Unsigned_32 := U32 (Q.Cols);
      DK_32   : aliased constant Interfaces.Unsigned_32 := U32 (K.Cols);
      HS_32   : aliased constant Interfaces.Unsigned_32 := U32 (Head_Size);
      --  rope_rows reads only the sign of its sign argument: any negative
      --  number turns the other way.  Integer_32'First is one because the
      --  literal -1 needs Interfaces' "-", not visible here.
      Sign    : aliased constant Interfaces.Integer_32 :=
        (if Backward then Interfaces.Integer_32'First else 1);
   begin
      CUDA.Attach;
      CUDA.Launch
        (K_Rope,
         Blocks    => Blocks_For (Positive'Max (1, Q.Cols / 2)),
         Blocks_Y  => Count,
         Threads   => Threads,
         Arguments =>
           (Q_P'Address, K_P'Address, Table_P'Address, DQ_32'Address,
            DK_32'Address, HS_32'Address, Sign'Address),
         On        => Space.On,
         Wait      => False);
   end Rope_Rows;

   procedure Attention_Rows
     (Xb        : Device_Matrix;
      Att       : Device_Matrix;
      Q         : Device_Matrix;
      Keys      : Device_Matrix;
      Values    : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Space     : Workspace;
      First     : Natural := 0)
   is
      N_Heads  : constant Positive := Q.Cols / Head_Size;
      KV_Heads : constant Positive := Keys.Cols / Head_Size;
      Xb_P     : aliased constant CUDA.Device_Pointer := Ptr (Xb);
      Att_P    : aliased constant CUDA.Device_Pointer := Ptr (Att);
      Q_P      : aliased constant CUDA.Device_Pointer := Ptr (Q);
      K_P      : aliased constant CUDA.Device_Pointer := Ptr (Keys);
      V_P      : aliased constant CUDA.Device_Pointer := Ptr (Values);
      HS_32    : aliased constant Interfaces.Unsigned_32 := U32 (Head_Size);
      Dim_32   : aliased constant Interfaces.Unsigned_32 := U32 (Q.Cols);
      KV_32    : aliased constant Interfaces.Unsigned_32 := U32 (Keys.Cols);
      Seq_32   : aliased constant Interfaces.Unsigned_32 := U32 (Keys.Rows);
      Mul_32   : aliased constant Interfaces.Unsigned_32 :=
        U32 (N_Heads / KV_Heads);
      First_32 : aliased constant Interfaces.Unsigned_32 := U32 (First);
      --  sqrtf (head_size), as Kernels.Attention takes it.
      Root     : aliased constant Real := Math.Sqrt (Real (Head_Size));
   begin
      CUDA.Attach;
      CUDA.Launch
        (K_Scores,
         Blocks    => Count,
         Blocks_Y  => N_Heads,
         Threads   => Threads,
         Arguments =>
           (Att_P'Address, Q_P'Address, K_P'Address, HS_32'Address,
            Dim_32'Address, KV_32'Address, Seq_32'Address, Mul_32'Address,
            Root'Address, First_32'Address),
         On        => Space.On,
         Wait      => False);
      CUDA.Launch
        (K_Values,
         Blocks    => Count,
         Blocks_Y  => N_Heads,
         Threads   => Positive'Min (Head_Size, Threads),
         Arguments =>
           (Xb_P'Address, Att_P'Address, V_P'Address, HS_32'Address,
            Dim_32'Address, KV_32'Address, Seq_32'Address, Mul_32'Address,
            First_32'Address),
         On        => Space.On,
         Wait      => False);
   end Attention_Rows;

   --  An element-by-element kernel of three matrices over Count rows.
   procedure Elementwise
     (K       : CUDA.Kernel;
      R, A, B : Device_Matrix;
      Count   : Positive;
      Space   : Workspace)
   is
      Total    : constant Positive :=
        Bytes_Of (Count, R.Cols, "elementwise") / 4;
      R_P      : aliased constant CUDA.Device_Pointer := Ptr (R);
      A_P      : aliased constant CUDA.Device_Pointer := Ptr (A);
      B_P      : aliased constant CUDA.Device_Pointer := Ptr (B);
      Total_32 : aliased constant Interfaces.Unsigned_32 := U32 (Total);
   begin
      CUDA.Attach;
      CUDA.Launch
        (K,
         Blocks    => Blocks_For (Total),
         Threads   => Threads,
         Arguments =>
           (R_P'Address, A_P'Address, B_P'Address, Total_32'Address),
         On        => Space.On,
         Wait      => False);
   end Elementwise;

   procedure Add_Rows
     (Into  : Device_Matrix;
      A     : Device_Matrix;
      B     : Device_Matrix;
      Count : Positive;
      Space : Workspace) is
   begin
      Elementwise (K_Add_Rows, Into, A, B, Count, Space);
   end Add_Rows;

   procedure SwiGLU_Rows
     (H     : Device_Matrix;
      Hb    : Device_Matrix;
      Hb2   : Device_Matrix;
      Count : Positive;
      Space : Workspace) is
   begin
      Elementwise (K_SwiGLU, H, Hb, Hb2, Count, Space);
   end SwiGLU_Rows;

   procedure RMS_Norm_Backward_Rows
     (DX      : Device_Matrix;
      DWeight : Device_Matrix;
      DOut    : Device_Matrix;
      X       : Device_Matrix;
      Weight  : Device_Matrix;
      Count   : Positive;
      Space   : Workspace)
   is
      DX_P     : aliased constant CUDA.Device_Pointer := Ptr (DX);
      DW_P     : aliased constant CUDA.Device_Pointer := Ptr (DWeight);
      DOut_P   : aliased constant CUDA.Device_Pointer := Ptr (DOut);
      X_P      : aliased constant CUDA.Device_Pointer := Ptr (X);
      W_P      : aliased constant CUDA.Device_Pointer := Ptr (Weight);
      S_P      : aliased CUDA.Device_Pointer;
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (X.Cols);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.Scales, Count * 4);
      S_P := CUDA.Pointer (Space.Scales);
      CUDA.Launch
        (K_RMS_Back,
         Blocks    => Count,
         Threads   => Threads,
         Arguments =>
           (DX_P'Address, S_P'Address, DOut_P'Address, X_P'Address,
            W_P'Address, N_32'Address),
         On        => Space.On,
         Wait      => False);
      CUDA.Launch
        (K_RMS_DW,
         Blocks    => Blocks_For (X.Cols),
         Threads   => Threads,
         Arguments =>
           (DW_P'Address, S_P'Address, DOut_P'Address, X_P'Address,
            N_32'Address, Count_32'Address),
         On        => Space.On,
         Wait      => False);
   end RMS_Norm_Backward_Rows;

   procedure SwiGLU_Backward_Rows
     (DHb   : Device_Matrix;
      DHb2  : Device_Matrix;
      DH    : Device_Matrix;
      Hb    : Device_Matrix;
      Hb2   : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      Total    : constant Positive :=
        Bytes_Of (Count, DHb.Cols, "swiglu_back") / 4;
      DHb_P    : aliased constant CUDA.Device_Pointer := Ptr (DHb);
      DHb2_P   : aliased constant CUDA.Device_Pointer := Ptr (DHb2);
      DH_P     : aliased constant CUDA.Device_Pointer := Ptr (DH);
      Hb_P     : aliased constant CUDA.Device_Pointer := Ptr (Hb);
      Hb2_P    : aliased constant CUDA.Device_Pointer := Ptr (Hb2);
      Total_32 : aliased constant Interfaces.Unsigned_32 := U32 (Total);
   begin
      CUDA.Attach;
      CUDA.Launch
        (K_SwiGLU_Back,
         Blocks    => Blocks_For (Total),
         Threads   => Threads,
         Arguments =>
           (DHb_P'Address, DHb2_P'Address, DH_P'Address, Hb_P'Address,
            Hb2_P'Address, Total_32'Address),
         On        => Space.On,
         Wait      => False);
   end SwiGLU_Backward_Rows;

   procedure Attention_Backward_Rows
     (DQ        : Device_Matrix;
      DKeys     : Device_Matrix;
      DValues   : Device_Matrix;
      DS        : Device_Matrix;
      DXb       : Device_Matrix;
      Att       : Device_Matrix;
      Q         : Device_Matrix;
      Keys      : Device_Matrix;
      Values    : Device_Matrix;
      Head_Size : Positive;
      Count     : Positive;
      Space     : Workspace)
   is
      N_Heads  : constant Positive := Q.Cols / Head_Size;
      KV_Heads : constant Positive := Keys.Cols / Head_Size;
      DQ_P     : aliased constant CUDA.Device_Pointer := Ptr (DQ);
      DK_P     : aliased constant CUDA.Device_Pointer := Ptr (DKeys);
      DV_P     : aliased constant CUDA.Device_Pointer := Ptr (DValues);
      DS_P     : aliased constant CUDA.Device_Pointer := Ptr (DS);
      DXb_P    : aliased constant CUDA.Device_Pointer := Ptr (DXb);
      Att_P    : aliased constant CUDA.Device_Pointer := Ptr (Att);
      Q_P      : aliased constant CUDA.Device_Pointer := Ptr (Q);
      K_P      : aliased constant CUDA.Device_Pointer := Ptr (Keys);
      V_P      : aliased constant CUDA.Device_Pointer := Ptr (Values);
      HS_32    : aliased constant Interfaces.Unsigned_32 := U32 (Head_Size);
      Dim_32   : aliased constant Interfaces.Unsigned_32 := U32 (Q.Cols);
      KV_32    : aliased constant Interfaces.Unsigned_32 := U32 (Keys.Cols);
      Seq_32   : aliased constant Interfaces.Unsigned_32 := U32 (Keys.Rows);
      Mul_32   : aliased constant Interfaces.Unsigned_32 :=
        U32 (N_Heads / KV_Heads);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
      Heads_32 : aliased constant Interfaces.Unsigned_32 := U32 (N_Heads);
      Root     : aliased constant Real := Math.Sqrt (Real (Head_Size));
   begin
      CUDA.Attach;
      CUDA.Launch
        (K_Back_DS,
         Blocks    => Count,
         Blocks_Y  => N_Heads,
         Threads   => Threads,
         Arguments =>
           (DS_P'Address, DXb_P'Address, Att_P'Address, V_P'Address,
            HS_32'Address, Dim_32'Address, KV_32'Address, Seq_32'Address,
            Mul_32'Address, Root'Address),
         On        => Space.On,
         Wait      => False);
      CUDA.Launch
        (K_Back_DQ,
         Blocks    => Count,
         Blocks_Y  => N_Heads,
         Threads   => Positive'Min (Head_Size, Threads),
         Arguments =>
           (DQ_P'Address, DS_P'Address, K_P'Address, HS_32'Address,
            Dim_32'Address, KV_32'Address, Seq_32'Address, Mul_32'Address),
         On        => Space.On,
         Wait      => False);
      CUDA.Launch
        (K_Back_DKV,
         Blocks    => Blocks_For (Keys.Cols),
         Blocks_Y  => Count,
         Threads   => Threads,
         Arguments =>
           (DK_P'Address, DV_P'Address, DS_P'Address, Att_P'Address,
            DXb_P'Address, Q_P'Address, HS_32'Address, Dim_32'Address,
            KV_32'Address, Seq_32'Address, Mul_32'Address, Count_32'Address,
            Heads_32'Address),
         On        => Space.On,
         Wait      => False);
   end Attention_Backward_Rows;

   procedure Synchronize (Space : Workspace) is
   begin
      CUDA.Attach;
      CUDA.Synchronize (Space.On);
   end Synchronize;

   procedure Upload_Tokens
     (Tokens : System.Address;
      Count  : Positive;
      Space  : Workspace) is
   begin
      CUDA.Attach;
      Fit (Space.Tokens, Count * 4);
      CUDA.Copy_To_Device (Space.Tokens, Tokens, Count * 4, Space.On);
   end Upload_Tokens;

   procedure Upload_Targets
     (Targets : System.Address;
      Count   : Positive;
      Space   : Workspace) is
   begin
      CUDA.Attach;
      Fit (Space.Targets, Count * 4);
      CUDA.Copy_To_Device (Space.Targets, Targets, Count * 4, Space.On);
   end Upload_Targets;

   procedure Cross_Entropy_Rows
     (E      : Device_Matrix;
      Logits : Device_Matrix;
      Count  : Positive;
      Space  : Workspace)
   is
      Logits_P, E_P, Max_P, Targets_P, Sums_P, Shifted_P :
        aliased CUDA.Device_Pointer;
      V_32 : aliased constant Interfaces.Unsigned_32 := U32 (Logits.Cols);
   begin
      CUDA.Attach;
      Fit (Space.Max, Count * 4);
      Fit (Space.Sums, Count * 8);
      Fit (Space.Shifted, Count * 4);
      Logits_P := CUDA.Pointer (Logits.Data);
      E_P := CUDA.Pointer (E.Data);
      Max_P := CUDA.Pointer (Space.Max);
      Targets_P := CUDA.Pointer (Space.Targets);
      Sums_P := CUDA.Pointer (Space.Sums);
      Shifted_P := CUDA.Pointer (Space.Shifted);
      CUDA.Launch
        (K_CE_Max,
         Blocks    => Count,
         Threads   => Threads,
         Arguments => (Logits_P'Address, Max_P'Address, V_32'Address),
         On        => Space.On,
         Wait      => False);
      CUDA.Launch
        (K_CE_Sum,
         Blocks    => Count,
         Threads   => Threads,
         Arguments =>
           (Logits_P'Address, E_P'Address, Max_P'Address,
            Targets_P'Address, Sums_P'Address, Shifted_P'Address,
            V_32'Address),
         On        => Space.On,
         Wait      => False);
   end Cross_Entropy_Rows;

   procedure Loss_Values
     (Sums    : System.Address;
      Shifted : System.Address;
      Count   : Positive;
      Space   : Workspace) is
   begin
      CUDA.Attach;
      CUDA.Copy_From_Device (Sums, Space.Sums, Count * 8, Space.On);
      CUDA.Copy_From_Device (Shifted, Space.Shifted, Count * 4, Space.On);
   end Loss_Values;

   procedure Cross_Entropy_Backward_Rows
     (D     : Device_Matrix;
      Count : Positive;
      N     : Positive;
      Space : Workspace)
   is
      Total : constant Natural := Bytes_Of (Count, D.Cols, "ce_backward") / 4;
      D_P, Sums_P, Targets_P : aliased CUDA.Device_Pointer;
      V_32     : aliased constant Interfaces.Unsigned_32 := U32 (D.Cols);
      Total_32 : aliased constant Interfaces.Unsigned_32 := U32 (Total);
      --  Real (Count) in Cross_Entropy_Backward: exact below 2 ** 24.
      N_Real   : aliased constant Real := Real (N);
   begin
      CUDA.Attach;
      D_P := CUDA.Pointer (D.Data);
      Sums_P := CUDA.Pointer (Space.Sums);
      Targets_P := CUDA.Pointer (Space.Targets);
      CUDA.Launch
        (K_CE_Back,
         Blocks    => (Total + Threads - 1) / Threads,
         Threads   => Threads,
         Arguments =>
           (D_P'Address, Sums_P'Address, Targets_P'Address,
            V_32'Address, Total_32'Address, N_Real'Address),
         On        => Space.On,
         Wait      => False);
   end Cross_Entropy_Backward_Rows;

end Llamada.GPU;
