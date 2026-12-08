with Interfaces;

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
      Opened := True;
   end Open;

   function Is_Open return Boolean is (Opened);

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

   procedure Matmul_Rows
     (Xout  : System.Address;
      X     : System.Address;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      In_Bytes  : constant Natural := Bytes_Of (Count, M.Cols, "matmul_rows");
      Out_Bytes : constant Natural := Bytes_Of (Count, M.Rows, "matmul_rows");
      Out_P, X_P, W_P : aliased CUDA.Device_Pointer;
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.A, In_Bytes);
      Fit (Space.B, Out_Bytes);
      CUDA.Copy_To_Device (Space.A, X, In_Bytes, Space.On);
      Out_P := CUDA.Pointer (Space.B);
      X_P := CUDA.Pointer (Space.A);
      W_P := CUDA.Pointer (M.Data);
      CUDA.Launch
        (K_Rows,
         Blocks    => M.Rows,
         Blocks_Y  => (Count + Rows_Threads - 1) / Rows_Threads,
         Threads   => Rows_Threads,
         Arguments =>
           (Out_P'Address, X_P'Address, W_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On);
      CUDA.Copy_From_Device (Xout, Space.B, Out_Bytes, Space.On);
   end Matmul_Rows;

   procedure Matmul_Backward_Input_Rows
     (DX    : System.Address;
      DY    : System.Address;
      M     : Device_Matrix;
      Count : Positive;
      Space : Workspace)
   is
      In_Bytes  : constant Natural := Bytes_Of (Count, M.Rows, "mbi_rows");
      Out_Bytes : constant Natural := Bytes_Of (Count, M.Cols, "mbi_rows");
      DX_P, DY_P, W_P : aliased CUDA.Device_Pointer;
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (M.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.A, In_Bytes);
      Fit (Space.B, Out_Bytes);
      CUDA.Copy_To_Device (Space.A, DY, In_Bytes, Space.On);
      DX_P := CUDA.Pointer (Space.B);
      DY_P := CUDA.Pointer (Space.A);
      W_P := CUDA.Pointer (M.Data);
      CUDA.Launch
        (K_Input,
         Blocks    => (M.Cols + Rows_Threads - 1) / Rows_Threads,
         Blocks_Y  => Count,
         Threads   => Rows_Threads,
         Arguments =>
           (DX_P'Address, DY_P'Address, W_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On);
      CUDA.Copy_From_Device (DX, Space.B, Out_Bytes, Space.On);
   end Matmul_Backward_Input_Rows;

   procedure Matmul_Backward_Weights_Rows
     (DW    : Device_Matrix;
      DY    : System.Address;
      X     : System.Address;
      Count : Positive;
      Space : Workspace)
   is
      DY_Bytes : constant Natural := Bytes_Of (Count, DW.Rows, "mbw_rows");
      X_Bytes  : constant Natural := Bytes_Of (Count, DW.Cols, "mbw_rows");
      DW_P, DY_P, X_P : aliased CUDA.Device_Pointer;
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (DW.Cols);
      D_32     : aliased constant Interfaces.Unsigned_32 := U32 (DW.Rows);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.A, DY_Bytes);
      Fit (Space.C, X_Bytes);
      CUDA.Copy_To_Device (Space.A, DY, DY_Bytes, Space.On);
      CUDA.Copy_To_Device (Space.C, X, X_Bytes, Space.On);
      DW_P := CUDA.Pointer (DW.Data);
      DY_P := CUDA.Pointer (Space.A);
      X_P := CUDA.Pointer (Space.C);
      CUDA.Launch
        (K_Weights,
         Blocks    => (DW.Cols + Rows_Threads - 1) / Rows_Threads,
         Blocks_Y  => DW.Rows,
         Threads   => Rows_Threads,
         Arguments =>
           (DW_P'Address, DY_P'Address, X_P'Address,
            N_32'Address, D_32'Address, Count_32'Address),
         On        => Space.On);
   end Matmul_Backward_Weights_Rows;

   procedure Embedding_Backward
     (DE     : Device_Matrix;
      Tokens : System.Address;
      DX     : System.Address;
      Count  : Positive;
      Space  : Workspace)
   is
      DX_Bytes : constant Natural := Bytes_Of (Count, DE.Cols, "emb");
      DE_P, Tok_P, DX_P : aliased CUDA.Device_Pointer;
      N_32     : aliased constant Interfaces.Unsigned_32 := U32 (DE.Cols);
      Count_32 : aliased constant Interfaces.Unsigned_32 := U32 (Count);
   begin
      CUDA.Attach;
      Fit (Space.A, Count * 4);
      Fit (Space.B, DX_Bytes);
      CUDA.Copy_To_Device (Space.A, Tokens, Count * 4, Space.On);
      CUDA.Copy_To_Device (Space.B, DX, DX_Bytes, Space.On);
      DE_P := CUDA.Pointer (DE.Data);
      Tok_P := CUDA.Pointer (Space.A);
      DX_P := CUDA.Pointer (Space.B);
      CUDA.Launch
        (K_Embed,
         Blocks    => (DE.Cols + Rows_Threads - 1) / Rows_Threads,
         Threads   => Rows_Threads,
         Arguments =>
           (DE_P'Address, Tok_P'Address, DX_P'Address,
            N_32'Address, Count_32'Address),
         On        => Space.On);
   end Embedding_Backward;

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

end Llamada.GPU;
