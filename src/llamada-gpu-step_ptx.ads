--  The PTX of the training step's kernels other than the matmuls: one
--  module, as they share the exp below (a device function, which kernels
--  in another module cannot call).  Llamada.GPU loads it with its own.
private package Llamada.GPU.Step_PTX is

   LF : constant Character := ASCII.LF;

   Text : constant String :=
     ".version 7.0" & LF
     & ".target sm_52" & LF
     & ".address_size 64" & LF
     --  2 ** (j / 32) for j = 0 .. 31, each as a double hi and the double
     --  nearest the rest, lo, from 60 decimal digits.
     & ".const .align 8 .b64 exp_table[64] = {" & LF
     & "  0x3FF0000000000000, 0x0000000000000000," & LF
     & "  0x3FF059B0D3158574, 0x3C8D73E2A475B465," & LF
     & "  0x3FF0B5586CF9890F, 0x3C98A62E4ADC610B," & LF
     & "  0x3FF11301D0125B51, 0xBC96C51039449B3A," & LF
     & "  0x3FF172B83C7D517B, 0xBC819041B9D78A76," & LF
     & "  0x3FF1D4873168B9AA, 0x3C9E016E00A2643C," & LF
     & "  0x3FF2387A6E756238, 0x3C99B07EB6C70573," & LF
     & "  0x3FF29E9DF51FDEE1, 0x3C8612E8AFAD1255," & LF
     & "  0x3FF306FE0A31B715, 0x3C86F46AD23182E4," & LF
     & "  0x3FF371A7373AA9CB, 0xBC963AEABF42EAE2," & LF
     & "  0x3FF3DEA64C123422, 0x3C8ADA0911F09EBC," & LF
     & "  0x3FF44E086061892D, 0x3C489B7A04EF80D0," & LF
     & "  0x3FF4BFDAD5362A27, 0x3C7D4397AFEC42E2," & LF
     & "  0x3FF5342B569D4F82, 0xBC807ABE1DB13CAD," & LF
     & "  0x3FF5AB07DD485429, 0x3C96324C054647AD," & LF
     & "  0x3FF6247EB03A5585, 0xBC9383C17E40B497," & LF
     & "  0x3FF6A09E667F3BCD, 0xBC9BDD3413B26456," & LF
     & "  0x3FF71F75E8EC5F74, 0xBC816E4786887A99," & LF
     & "  0x3FF7A11473EB0187, 0xBC841577EE04992F," & LF
     & "  0x3FF82589994CCE13, 0xBC9D4C1DD41532D8," & LF
     & "  0x3FF8ACE5422AA0DB, 0x3C96E9F156864B27," & LF
     & "  0x3FF93737B0CDC5E5, 0xBC675FC781B57EBC," & LF
     & "  0x3FF9C49182A3F090, 0x3C7C7C46B071F2BE," & LF
     & "  0x3FFA5503B23E255D, 0xBC9D2F6EDB8D41E1," & LF
     & "  0x3FFAE89F995AD3AD, 0x3C97A1CD345DCC81," & LF
     & "  0x3FFB7F76F2FB5E47, 0xBC75584F7E54AC3B," & LF
     & "  0x3FFC199BDD85529C, 0x3C811065895048DD," & LF
     & "  0x3FFCB720DCEF9069, 0x3C7503CBD1E949DB," & LF
     & "  0x3FFD5818DCFBA487, 0x3C82ED02D75B3707," & LF
     & "  0x3FFDFC97337B9B5F, 0xBC91A5CD4F184B5C," & LF
     & "  0x3FFEA4AFA2A490DA, 0xBC9E9C23179C2893," & LF
     & "  0x3FFF50765B6E4540, 0x3C99D3E12DD8A18B" & LF
     & "};" & LF
     --  expf_cpu (x): what this CPU's expf (MinGW's: (float) exp ((double) x),
     --  exp computed by the x87 to 64 bits) gives: exp (x) to about 2 ** -65
     --  relative, rounded to a double, then to a float, as the CPU rounds
     --  twice.  Not in run.c's order (it has none to keep): its own double
     --  arithmetic, fma included.  x = n ln2/32 + r: r = x - n L1 - n L2
     --  in double-double (L1 = ln2/32 to 40 bits, so n L1 is exact for
     --  |n| < 2^13, and so is x - n L1), exp (r) = 1 + r + r^2 (1/2 + ...
     --  + r^6/8!) for |r| <= ln2/64, times 2 ** (j/32) from the table,
     --  times 2 ** k.  Every float's result is checked ("gpu_exp").
     & ".func (.param .f32 ret) expf_cpu (.param .f32 arg)" & LF
     & "{" & LF
     & "  .reg .pred %p<4>;" & LF
     & "  .reg .b32 %r<6>;" & LF
     & "  .reg .f32 %f<3>;" & LF
     & "  .reg .f64 %d<30>;" & LF
     & "  .reg .b64 %rd<6>;" & LF
     & "  ld.param.f32 %f1, [arg];" & LF
     --  NaN gives itself; 89 or more, infinity (exp (89) is past the largest
     --  float); -104 or less, 0 (below half the smallest subnormal)
     & "  setp.nan.f32 %p1, %f1, %f1;" & LF
     & "  @%p1 bra XRET;" & LF
     & "  setp.ge.f32 %p2, %f1, 0f42B20000;" & LF
     & "  @%p2 bra XINF;" & LF
     & "  setp.le.f32 %p3, %f1, 0fC2D00000;" & LF
     & "  @%p3 bra XZERO;" & LF
     & "  cvt.f64.f32 %d1, %f1;" & LF
     --  n = rint (x * 32/ln2), as a double too
     & "  mul.rn.f64 %d2, %d1, 0d40471547652B82FE;" & LF
     & "  cvt.rni.s32.f64 %r1, %d2;" & LF
     & "  cvt.rn.f64.s32 %d3, %r1;" & LF
     --  r1 = x - n L1, exact; t = n L2; r = r1 - t as r_hi + r_lo (TwoSum)
     & "  mul.rn.f64 %d4, %d3, 0d3F962E42FEFA2000;" & LF
     & "  sub.rn.f64 %d5, %d1, %d4;" & LF
     & "  mul.rn.f64 %d6, %d3, 0d3D19EF35793C7673;" & LF
     & "  neg.f64 %d11, %d6;" & LF
     & "  add.rn.f64 %d7, %d5, %d11;" & LF
     & "  sub.rn.f64 %d8, %d7, %d5;" & LF
     & "  sub.rn.f64 %d9, %d7, %d8;" & LF
     & "  sub.rn.f64 %d10, %d5, %d9;" & LF
     & "  sub.rn.f64 %d12, %d11, %d8;" & LF
     & "  add.rn.f64 %d13, %d10, %d12;" & LF
     --  q = r_hi^2 (1/2 + r_hi (1/6 + ... + r_hi / 8!)) + r_hi r_lo
     & "  fma.rn.f64 %d14, %d7, 0d3EFA01A01A01A01A, 0d3F2A01A01A01A01A;" & LF
     & "  fma.rn.f64 %d14, %d7, %d14, 0d3F56C16C16C16C17;" & LF
     & "  fma.rn.f64 %d14, %d7, %d14, 0d3F81111111111111;" & LF
     & "  fma.rn.f64 %d14, %d7, %d14, 0d3FA5555555555555;" & LF
     & "  fma.rn.f64 %d14, %d7, %d14, 0d3FC5555555555555;" & LF
     & "  fma.rn.f64 %d14, %d7, %d14, 0d3FE0000000000000;" & LF
     & "  mul.rn.f64 %d15, %d7, %d7;" & LF
     & "  mul.rn.f64 %d16, %d15, %d14;" & LF
     & "  fma.rn.f64 %d16, %d7, %d13, %d16;" & LF
     --  exp (r) - 1 = r_hi + (r_lo + q) as u_hi + u_lo (TwoSum), then
     --  exp (r) = e_hi + e_lo (1 + u_hi by Fast2Sum, |1| >= |u_hi|)
     & "  add.rn.f64 %d17, %d13, %d16;" & LF
     & "  add.rn.f64 %d18, %d7, %d17;" & LF
     & "  sub.rn.f64 %d19, %d18, %d7;" & LF
     & "  sub.rn.f64 %d20, %d18, %d19;" & LF
     & "  sub.rn.f64 %d20, %d7, %d20;" & LF
     & "  sub.rn.f64 %d21, %d17, %d19;" & LF
     & "  add.rn.f64 %d21, %d20, %d21;" & LF
     & "  add.rn.f64 %d22, %d18, 0d3FF0000000000000;" & LF
     & "  sub.rn.f64 %d23, %d22, 0d3FF0000000000000;" & LF
     & "  sub.rn.f64 %d23, %d18, %d23;" & LF
     & "  add.rn.f64 %d23, %d23, %d21;" & LF
     --  j = n mod 32, k = n / 32 rounded down; times T_hi + T_lo
     & "  and.b32 %r2, %r1, 31;" & LF
     & "  shr.s32 %r3, %r1, 5;" & LF
     & "  mov.u64 %rd1, exp_table;" & LF
     & "  mul.wide.u32 %rd2, %r2, 16;" & LF
     & "  add.u64 %rd2, %rd1, %rd2;" & LF
     & "  ld.const.f64 %d24, [%rd2];" & LF
     & "  ld.const.f64 %d25, [%rd2+8];" & LF
     & "  mul.rn.f64 %d26, %d24, %d22;" & LF
     & "  neg.f64 %d27, %d26;" & LF
     & "  fma.rn.f64 %d27, %d24, %d22, %d27;" & LF
     & "  fma.rn.f64 %d27, %d24, %d23, %d27;" & LF
     & "  fma.rn.f64 %d27, %d25, %d22, %d27;" & LF
     --  rounded to a double, scaled by 2 ** k (k + 1023 in 872 .. 1151, so
     --  exact), then rounded to a float
     & "  add.rn.f64 %d28, %d26, %d27;" & LF
     & "  add.s32 %r4, %r3, 1023;" & LF
     & "  cvt.u64.u32 %rd3, %r4;" & LF
     & "  shl.b64 %rd3, %rd3, 52;" & LF
     & "  mov.b64 %d29, %rd3;" & LF
     & "  mul.rn.f64 %d28, %d28, %d29;" & LF
     & "  cvt.rn.f32.f64 %f2, %d28;" & LF
     & "  st.param.f32 [ret], %f2;" & LF
     & "  ret;" & LF
     & "XINF:" & LF
     & "  st.param.f32 [ret], 0f7F800000;" & LF
     & "  ret;" & LF
     & "XZERO:" & LF
     & "  st.param.f32 [ret], 0f00000000;" & LF
     & "  ret;" & LF
     & "XRET:" & LF
     & "  st.param.f32 [ret], %f1;" & LF
     & "  ret;" & LF
     & "}" & LF
     --  exp_all (out, first, count): thread i of count, out[i] = the bits of
     --  expf_cpu of the float whose bits are first + i (the exhaustive check)
     & ".visible .entry exp_all (.param .u64 p_out, .param .u32 p_first," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<8>;" & LF
     & "  .reg .f32 %f<3>;" & LF
     & "  .reg .b64 %rd<4>;" & LF
     & "  ld.param.u64 %rd1, [p_out];" & LF
     & "  ld.param.u32 %r1, [p_first];" & LF
     & "  ld.param.u32 %r2, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  mov.u32 %r3, %ctaid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mov.u32 %r5, %tid.x;" & LF
     & "  mad.lo.u32 %r6, %r3, %r4, %r5;" & LF
     & "  setp.ge.u32 %p1, %r6, %r2;" & LF
     & "  @%p1 bra EXDONE;" & LF
     & "  add.u32 %r7, %r1, %r6;" & LF
     & "  mov.b32 %f1, %r7;" & LF
     & "  {" & LF
     & "  .param .f32 a0;" & LF
     & "  .param .f32 r0;" & LF
     & "  st.param.f32 [a0], %f1;" & LF
     & "  call (r0), expf_cpu, (a0);" & LF
     & "  ld.param.f32 %f2, [r0];" & LF
     & "  }" & LF
     & "  mul.wide.u32 %rd2, %r6, 4;" & LF
     & "  add.u64 %rd2, %rd1, %rd2;" & LF
     & "  st.global.f32 [%rd2], %f2;" & LF
     & "EXDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  ce_max (logits, max, v): block T (a position), its threads k: the
     --  largest of row T's v logits, as Cross_Entropy finds it (the first of
     --  equal values kept): each thread takes the largest of its own run of
     --  the row, the first kept, then thread 0 those runs' in order.
     & ".visible .entry ce_max (.param .u64 p_logits, .param .u64 p_max," & LF
     & "    .param .u32 p_v)" & LF
     & "{" & LF
     & "  .reg .pred %p<6>;" & LF
     & "  .reg .b32 %r<14>;" & LF
     & "  .reg .f32 %f<4>;" & LF
     & "  .reg .b64 %rd<8>;" & LF
     & "  .shared .align 4 .f32 cm_val[256];" & LF
     & "  .shared .align 4 .u32 cm_has[256];" & LF
     & "  ld.param.u64 %rd1, [p_logits];" & LF
     & "  ld.param.u64 %rd2, [p_max];" & LF
     & "  ld.param.u32 %r1, [p_v];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %tid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     --  each thread's run: seg = ceil (v / threads), from k seg to
     --  min ((k + 1) seg, v), not included
     & "  add.u32 %r5, %r1, %r4;" & LF
     & "  sub.u32 %r5, %r5, 1;" & LF
     & "  div.u32 %r5, %r5, %r4;" & LF
     & "  mul.lo.u32 %r6, %r3, %r5;" & LF
     & "  add.u32 %r7, %r6, %r5;" & LF
     & "  min.u32 %r7, %r7, %r1;" & LF
     & "  mul.wide.u32 %rd3, %r2, %r1;" & LF
     & "  shl.b64 %rd3, %rd3, 2;" & LF
     & "  add.u64 %rd3, %rd1, %rd3;" & LF
     & "  mov.u32 %r8, 0;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  setp.ge.u32 %p1, %r6, %r7;" & LF
     & "  @%p1 bra CMSTORE;" & LF
     & "  mul.wide.u32 %rd4, %r6, 4;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  ld.global.f32 %f1, [%rd4];" & LF
     & "  mov.u32 %r8, 1;" & LF
     & "  add.u32 %r9, %r6, 1;" & LF
     & "CMLOOP:" & LF
     & "  setp.ge.u32 %p2, %r9, %r7;" & LF
     & "  @%p2 bra CMSTORE;" & LF
     & "  add.u64 %rd4, %rd4, 4;" & LF
     & "  ld.global.f32 %f2, [%rd4];" & LF
     & "  setp.gt.f32 %p3, %f2, %f1;" & LF
     & "  @%p3 mov.f32 %f1, %f2;" & LF
     & "  add.u32 %r9, %r9, 1;" & LF
     & "  bra CMLOOP;" & LF
     & "CMSTORE:" & LF
     & "  mov.u64 %rd5, cm_val;" & LF
     & "  mov.u64 %rd7, cm_has;" & LF
     & "  mul.wide.u32 %rd6, %r3, 4;" & LF
     & "  add.u64 %rd5, %rd5, %rd6;" & LF
     & "  add.u64 %rd7, %rd7, %rd6;" & LF
     & "  st.shared.f32 [%rd5], %f1;" & LF
     & "  st.shared.u32 [%rd7], %r8;" & LF
     & "  bar.sync 0;" & LF
     & "  setp.ne.u32 %p4, %r3, 0;" & LF
     & "  @%p4 bra CMDONE;" & LF
     & "  mov.u32 %r10, 0;" & LF
     & "  mov.u32 %r11, 0;" & LF
     & "  mov.f32 %f3, 0f00000000;" & LF
     & "  mov.u64 %rd5, cm_val;" & LF
     & "  mov.u64 %rd7, cm_has;" & LF
     & "CMCOMB:" & LF
     & "  setp.ge.u32 %p2, %r10, %r4;" & LF
     & "  @%p2 bra CMOUT;" & LF
     & "  ld.shared.u32 %r12, [%rd7];" & LF
     & "  setp.eq.u32 %p3, %r12, 0;" & LF
     & "  @%p3 bra CMNEXT;" & LF
     & "  ld.shared.f32 %f2, [%rd5];" & LF
     & "  setp.eq.u32 %p5, %r11, 0;" & LF
     & "  @%p5 mov.f32 %f3, %f2;" & LF
     & "  @%p5 mov.u32 %r11, 1;" & LF
     & "  @%p5 bra CMNEXT;" & LF
     & "  setp.gt.f32 %p3, %f2, %f3;" & LF
     & "  @%p3 mov.f32 %f3, %f2;" & LF
     & "CMNEXT:" & LF
     & "  add.u64 %rd5, %rd5, 4;" & LF
     & "  add.u64 %rd7, %rd7, 4;" & LF
     & "  add.u32 %r10, %r10, 1;" & LF
     & "  bra CMCOMB;" & LF
     & "CMOUT:" & LF
     & "  mul.wide.u32 %rd6, %r2, 4;" & LF
     & "  add.u64 %rd6, %rd2, %rd6;" & LF
     & "  st.global.f32 [%rd6], %f3;" & LF
     & "CMDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  ce_sum (logits, e, max, targets, sum, shifted, v): block T, threads k:
     --  row T's e = expf (logit - max), and their sum in double in the
     --  vocabulary's order, as Cross_Entropy sums them, and the target's
     --  logit minus the largest.  A tile of 4 ntid values at a time: the
     --  threads compute its e (into e, and as doubles into shared memory),
     --  then thread 0 adds the tile's in order, eight a loop, while the
     --  others wait.
     & ".visible .entry ce_sum (.param .u64 p_logits, .param .u64 p_e," & LF
     & "    .param .u64 p_max, .param .u64 p_targets, .param .u64 p_sum," & LF
     & "    .param .u64 p_shifted, .param .u32 p_v)" & LF
     & "{" & LF
     & "  .reg .pred %p<5>;" & LF
     & "  .reg .b32 %r<16>;" & LF
     & "  .reg .f32 %f<12>;" & LF
     & "  .reg .f64 %d<10>;" & LF
     & "  .reg .b64 %rd<18>;" & LF
     & "  .shared .align 8 .f64 cs_tile[1024];" & LF
     & "  ld.param.u64 %rd1, [p_logits];" & LF
     & "  ld.param.u64 %rd2, [p_e];" & LF
     & "  ld.param.u64 %rd3, [p_max];" & LF
     & "  ld.param.u64 %rd4, [p_targets];" & LF
     & "  ld.param.u64 %rd5, [p_sum];" & LF
     & "  ld.param.u64 %rd6, [p_shifted];" & LF
     & "  ld.param.u32 %r1, [p_v];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  cvta.to.global.u64 %rd5, %rd5;" & LF
     & "  cvta.to.global.u64 %rd6, %rd6;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %tid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     --  %rd7: row T's offset in bytes; %f1: its largest logit; %r5: tile size
     & "  mul.wide.u32 %rd7, %r2, %r1;" & LF
     & "  shl.b64 %rd7, %rd7, 2;" & LF
     & "  mul.wide.u32 %rd8, %r2, 4;" & LF
     & "  add.u64 %rd9, %rd3, %rd8;" & LF
     & "  ld.global.f32 %f1, [%rd9];" & LF
     & "  shl.b32 %r5, %r4, 2;" & LF
     & "  mov.f64 %d1, 0d0000000000000000;" & LF
     & "  mov.u64 %rd16, cs_tile;" & LF
     --  %r6: the tile's first column
     & "  mov.u32 %r6, 0;" & LF
     & "CSTILE:" & LF
     & "  setp.ge.u32 %p1, %r6, %r1;" & LF
     & "  @%p1 bra CSEND;" & LF
     --  %r7: the tile's length, min (tile size, v - first)
     & "  sub.u32 %r7, %r1, %r6;" & LF
     & "  min.u32 %r7, %r7, %r5;" & LF
     --  this thread's columns of the tile: m = k, k + ntid, ... below length
     & "  mov.u32 %r8, %r3;" & LF
     & "CSEXP:" & LF
     & "  setp.ge.u32 %p2, %r8, %r7;" & LF
     & "  @%p2 bra CSSYNC;" & LF
     & "  add.u32 %r9, %r6, %r8;" & LF
     & "  mul.wide.u32 %rd10, %r9, 4;" & LF
     & "  add.u64 %rd10, %rd10, %rd7;" & LF
     & "  add.u64 %rd11, %rd1, %rd10;" & LF
     & "  ld.global.f32 %f2, [%rd11];" & LF
     & "  sub.rn.f32 %f3, %f2, %f1;" & LF
     & "  {" & LF
     & "  .param .f32 a0;" & LF
     & "  .param .f32 r0;" & LF
     & "  st.param.f32 [a0], %f3;" & LF
     & "  call (r0), expf_cpu, (a0);" & LF
     & "  ld.param.f32 %f4, [r0];" & LF
     & "  }" & LF
     & "  add.u64 %rd12, %rd2, %rd10;" & LF
     & "  st.global.f32 [%rd12], %f4;" & LF
     & "  cvt.f64.f32 %d2, %f4;" & LF
     & "  mul.wide.u32 %rd13, %r8, 8;" & LF
     & "  add.u64 %rd13, %rd16, %rd13;" & LF
     & "  st.shared.f64 [%rd13], %d2;" & LF
     & "  add.u32 %r8, %r8, %r4;" & LF
     & "  bra CSEXP;" & LF
     & "CSSYNC:" & LF
     & "  bar.sync 0;" & LF
     & "  setp.ne.u32 %p3, %r3, 0;" & LF
     & "  @%p3 bra CSNEXT;" & LF
     --  thread 0: the tile's values added in order
     & "  mov.u64 %rd14, %rd16;" & LF
     & "  mov.u32 %r10, 0;" & LF
     & "CSADD8:" & LF
     & "  add.u32 %r12, %r10, 8;" & LF
     & "  setp.gt.u32 %p4, %r12, %r7;" & LF
     & "  @%p4 bra CSADD;" & LF
     & "  ld.shared.v2.f64 {%d2, %d3}, [%rd14];" & LF
     & "  ld.shared.v2.f64 {%d4, %d5}, [%rd14+16];" & LF
     & "  ld.shared.v2.f64 {%d6, %d7}, [%rd14+32];" & LF
     & "  ld.shared.v2.f64 {%d8, %d9}, [%rd14+48];" & LF
     & "  add.rn.f64 %d1, %d1, %d2;" & LF
     & "  add.rn.f64 %d1, %d1, %d3;" & LF
     & "  add.rn.f64 %d1, %d1, %d4;" & LF
     & "  add.rn.f64 %d1, %d1, %d5;" & LF
     & "  add.rn.f64 %d1, %d1, %d6;" & LF
     & "  add.rn.f64 %d1, %d1, %d7;" & LF
     & "  add.rn.f64 %d1, %d1, %d8;" & LF
     & "  add.rn.f64 %d1, %d1, %d9;" & LF
     & "  add.u64 %rd14, %rd14, 64;" & LF
     & "  mov.u32 %r10, %r12;" & LF
     & "  bra CSADD8;" & LF
     & "CSADD:" & LF
     & "  setp.ge.u32 %p4, %r10, %r7;" & LF
     & "  @%p4 bra CSNEXT;" & LF
     & "  ld.shared.f64 %d2, [%rd14];" & LF
     & "  add.rn.f64 %d1, %d1, %d2;" & LF
     & "  add.u64 %rd14, %rd14, 8;" & LF
     & "  add.u32 %r10, %r10, 1;" & LF
     & "  bra CSADD;" & LF
     & "CSNEXT:" & LF
     & "  bar.sync 0;" & LF
     & "  add.u32 %r6, %r6, %r5;" & LF
     & "  bra CSTILE;" & LF
     & "CSEND:" & LF
     & "  setp.ne.u32 %p3, %r3, 0;" & LF
     & "  @%p3 bra CSDONE;" & LF
     & "  mul.wide.u32 %rd13, %r2, 8;" & LF
     & "  add.u64 %rd13, %rd5, %rd13;" & LF
     & "  st.global.f64 [%rd13], %d1;" & LF
     --  the target's logit minus the largest
     & "  add.u64 %rd14, %rd4, %rd8;" & LF
     & "  ld.global.u32 %r11, [%rd14];" & LF
     & "  mul.wide.u32 %rd15, %r11, 4;" & LF
     & "  add.u64 %rd15, %rd15, %rd7;" & LF
     & "  add.u64 %rd15, %rd1, %rd15;" & LF
     & "  ld.global.f32 %f9, [%rd15];" & LF
     & "  sub.rn.f32 %f10, %f9, %f1;" & LF
     & "  add.u64 %rd14, %rd6, %rd8;" & LF
     & "  st.global.f32 [%rd14], %f10;" & LF
     & "CSDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  ce_backward (d, sum, targets, v, total, n): thread i of total (= count
     --  v), at row T = i / v, column j = i mod v, turns d[i], which holds e,
     --  into Cross_Entropy_Backward's gradient: q = min (e / sum[T], 1) in
     --  double, p = (float) q, g = p - 1 at the target and p elsewhere, g / n.
     & ".visible .entry ce_backward (.param .u64 p_d, .param .u64 p_sum," & LF
     & "    .param .u64 p_targets, .param .u32 p_v, .param .u32 p_total," & LF
     & "    .param .f32 p_n)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<12>;" & LF
     & "  .reg .f32 %f<6>;" & LF
     & "  .reg .f64 %d<5>;" & LF
     & "  .reg .b64 %rd<10>;" & LF
     & "  ld.param.u64 %rd1, [p_d];" & LF
     & "  ld.param.u64 %rd2, [p_sum];" & LF
     & "  ld.param.u64 %rd3, [p_targets];" & LF
     & "  ld.param.u32 %r1, [p_v];" & LF
     & "  ld.param.u32 %r2, [p_total];" & LF
     & "  ld.param.f32 %f1, [p_n];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r3, %ctaid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mov.u32 %r5, %tid.x;" & LF
     & "  mad.lo.u32 %r6, %r3, %r4, %r5;" & LF
     & "  setp.ge.u32 %p1, %r6, %r2;" & LF
     & "  @%p1 bra CBDONE;" & LF
     & "  div.u32 %r7, %r6, %r1;" & LF
     & "  mul.lo.u32 %r8, %r7, %r1;" & LF
     & "  sub.u32 %r8, %r6, %r8;" & LF
     & "  mul.wide.u32 %rd4, %r6, 4;" & LF
     & "  add.u64 %rd4, %rd1, %rd4;" & LF
     & "  ld.global.f32 %f2, [%rd4];" & LF
     & "  mul.wide.u32 %rd5, %r7, 8;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  ld.global.f64 %d1, [%rd5];" & LF
     & "  cvt.f64.f32 %d2, %f2;" & LF
     & "  div.rn.f64 %d3, %d2, %d1;" & LF
     & "  min.f64 %d3, %d3, 0d3FF0000000000000;" & LF
     & "  cvt.rn.f32.f64 %f3, %d3;" & LF
     & "  mul.wide.u32 %rd6, %r7, 4;" & LF
     & "  add.u64 %rd6, %rd3, %rd6;" & LF
     & "  ld.global.u32 %r9, [%rd6];" & LF
     & "  setp.eq.u32 %p2, %r8, %r9;" & LF
     & "  @%p2 sub.rn.f32 %f3, %f3, 0f3F800000;" & LF
     & "  div.rn.f32 %f4, %f3, %f1;" & LF
     & "  st.global.f32 [%rd4], %f4;" & LF
     & "CBDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  embed_rows (x, e, tokens, n, count): thread (j, t): x[t n + j] =
     --  e[tokens[t] n + j], the token's embedding row starting position t's
     --  residual stream.  Grid: columns by count.
     & ".visible .entry embed_rows (.param .u64 p_x, .param .u64 p_e," & LF
     & "    .param .u64 p_tokens, .param .u32 p_n)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<10>;" & LF
     & "  .reg .f32 %f<2>;" & LF
     & "  .reg .b64 %rd<10>;" & LF
     & "  ld.param.u64 %rd1, [p_x];" & LF
     & "  ld.param.u64 %rd2, [p_e];" & LF
     & "  ld.param.u64 %rd3, [p_tokens];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %ntid.x;" & LF
     & "  mov.u32 %r4, %tid.x;" & LF
     & "  mad.lo.u32 %r5, %r2, %r3, %r4;" & LF
     & "  mov.u32 %r6, %ctaid.y;" & LF
     & "  setp.ge.u32 %p1, %r5, %r1;" & LF
     & "  @%p1 bra EMDONE;" & LF
     & "  mul.wide.u32 %rd4, %r6, 4;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  ld.global.u32 %r7, [%rd4];" & LF
     & "  mul.wide.u32 %rd5, %r7, %r1;" & LF
     & "  cvt.u64.u32 %rd6, %r5;" & LF
     & "  add.u64 %rd5, %rd5, %rd6;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  ld.global.f32 %f1, [%rd5];" & LF
     & "  mul.wide.u32 %rd7, %r6, %r1;" & LF
     & "  add.u64 %rd7, %rd7, %rd6;" & LF
     & "  shl.b64 %rd7, %rd7, 2;" & LF
     & "  add.u64 %rd7, %rd1, %rd7;" & LF
     & "  st.global.f32 [%rd7], %f1;" & LF
     & "EMDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  rmsnorm_rows (o, x, w, n): block t (a position): run.c's rmsnorm of
     --  row t: thread 0 sums x * x in order (float, each rounded), divides by
     --  n, adds 1e-5f and takes 1 / sqrt (both correctly rounded, as the CPU's
     --  are); then the threads write o = w * (scale * x).
     & ".visible .entry rmsnorm_rows (.param .u64 p_o, .param .u64 p_x," & LF
     & "    .param .u64 p_w, .param .u32 p_n)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<10>;" & LF
     & "  .reg .f32 %f<10>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  .shared .align 4 .f32 rn_scale;" & LF
     & "  ld.param.u64 %rd1, [p_o];" & LF
     & "  ld.param.u64 %rd2, [p_x];" & LF
     & "  ld.param.u64 %rd3, [p_w];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %tid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mul.wide.u32 %rd4, %r2, %r1;" & LF
     & "  shl.b64 %rd4, %rd4, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd4;" & LF
     & "  add.u64 %rd6, %rd1, %rd4;" & LF
     & "  setp.ne.u32 %p1, %r3, 0;" & LF
     & "  @%p1 bra RNSYNC;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u64 %rd7, %rd5;" & LF
     & "  mov.u32 %r5, 0;" & LF
     & "RNSUM:" & LF
     & "  setp.ge.u32 %p2, %r5, %r1;" & LF
     & "  @%p2 bra RNSCALE;" & LF
     & "  ld.global.f32 %f2, [%rd7];" & LF
     & "  mul.rn.f32 %f3, %f2, %f2;" & LF
     & "  add.rn.f32 %f1, %f1, %f3;" & LF
     & "  add.u64 %rd7, %rd7, 4;" & LF
     & "  add.u32 %r5, %r5, 1;" & LF
     & "  bra RNSUM;" & LF
     & "RNSCALE:" & LF
     & "  cvt.rn.f32.u32 %f4, %r1;" & LF
     & "  div.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.rn.f32 %f1, %f1, 0f3727C5AC;" & LF
     & "  sqrt.rn.f32 %f5, %f1;" & LF
     & "  div.rn.f32 %f6, 0f3F800000, %f5;" & LF
     & "  st.shared.f32 [rn_scale], %f6;" & LF
     & "RNSYNC:" & LF
     & "  bar.sync 0;" & LF
     & "  ld.shared.f32 %f6, [rn_scale];" & LF
     & "  mov.u32 %r6, %r3;" & LF
     & "RNOUT:" & LF
     & "  setp.ge.u32 %p2, %r6, %r1;" & LF
     & "  @%p2 bra RNDONE;" & LF
     & "  mul.wide.u32 %rd8, %r6, 4;" & LF
     & "  add.u64 %rd9, %rd5, %rd8;" & LF
     & "  ld.global.f32 %f7, [%rd9];" & LF
     & "  add.u64 %rd10, %rd3, %rd8;" & LF
     & "  ld.global.f32 %f8, [%rd10];" & LF
     & "  mul.rn.f32 %f9, %f6, %f7;" & LF
     & "  mul.rn.f32 %f9, %f8, %f9;" & LF
     & "  add.u64 %rd11, %rd6, %rd8;" & LF
     & "  st.global.f32 [%rd11], %f9;" & LF
     & "  add.u32 %r6, %r6, %r4;" & LF
     & "  bra RNOUT;" & LF
     & "RNDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  rope_rows (q, k, table, dq, dk, hs, sign): thread (p, t): RoPE's
     --  turn of pair i = 2 p of row t of q (dq wide), and of k (dk wide)
     --  when i < dk:
     --  v0 fcr - v1 fci, v0 fci + v1 fcr, each product rounded, with fcr and
     --  fci at table[t][(i mod hs) / 2] (the CPU's Math.Cos and Math.Sin of
     --  Math.Rope_Angle, computed on the CPU).  sign < 0 turns the other way
     --  (fci negated): Rope_Backward.  Grid: pairs of q by count.
     & ".visible .entry rope_rows (.param .u64 p_q, .param .u64 p_k," & LF
     & "    .param .u64 p_table, .param .u32 p_dq, .param .u32 p_dk," & LF
     & "    .param .u32 p_hs, .param .s32 p_sign)" & LF
     & "{" & LF
     & "  .reg .pred %p<4>;" & LF
     & "  .reg .b32 %r<16>;" & LF
     & "  .reg .f32 %f<12>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  ld.param.u64 %rd1, [p_q];" & LF
     & "  ld.param.u64 %rd2, [p_k];" & LF
     & "  ld.param.u64 %rd3, [p_table];" & LF
     & "  ld.param.u32 %r1, [p_dq];" & LF
     & "  ld.param.u32 %r2, [p_dk];" & LF
     & "  ld.param.u32 %r3, [p_hs];" & LF
     & "  ld.param.s32 %r4, [p_sign];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r5, %ctaid.x;" & LF
     & "  mov.u32 %r6, %ntid.x;" & LF
     & "  mov.u32 %r7, %tid.x;" & LF
     & "  mad.lo.u32 %r8, %r5, %r6, %r7;" & LF
     & "  mov.u32 %r9, %ctaid.y;" & LF
     & "  shr.u32 %r10, %r1, 1;" & LF
     & "  setp.ge.u32 %p1, %r8, %r10;" & LF
     & "  @%p1 bra RPDONE;" & LF
     --  i = 2 p; the table's entry: (t (hs / 2) + (i mod hs) / 2) * 2 floats
     & "  shl.b32 %r11, %r8, 1;" & LF
     & "  rem.u32 %r12, %r11, %r3;" & LF
     & "  shr.u32 %r12, %r12, 1;" & LF
     & "  shr.u32 %r13, %r3, 1;" & LF
     & "  mad.lo.u32 %r12, %r9, %r13, %r12;" & LF
     & "  mul.wide.u32 %rd4, %r12, 8;" & LF
     & "  add.u64 %rd4, %rd3, %rd4;" & LF
     & "  ld.global.f32 %f1, [%rd4];" & LF
     & "  ld.global.f32 %f2, [%rd4+4];" & LF
     & "  setp.lt.s32 %p2, %r4, 0;" & LF
     & "  @%p2 neg.f32 %f2, %f2;" & LF
     --  q's pair
     & "  mul.wide.u32 %rd5, %r9, %r1;" & LF
     & "  cvt.u64.u32 %rd6, %r11;" & LF
     & "  add.u64 %rd5, %rd5, %rd6;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd1, %rd5;" & LF
     & "  ld.global.f32 %f3, [%rd5];" & LF
     & "  ld.global.f32 %f4, [%rd5+4];" & LF
     & "  mul.rn.f32 %f5, %f3, %f1;" & LF
     & "  mul.rn.f32 %f6, %f4, %f2;" & LF
     & "  sub.rn.f32 %f7, %f5, %f6;" & LF
     & "  mul.rn.f32 %f5, %f3, %f2;" & LF
     & "  mul.rn.f32 %f6, %f4, %f1;" & LF
     & "  add.rn.f32 %f8, %f5, %f6;" & LF
     & "  st.global.f32 [%rd5], %f7;" & LF
     & "  st.global.f32 [%rd5+4], %f8;" & LF
     --  k's, when i < dk
     & "  setp.ge.u32 %p3, %r11, %r2;" & LF
     & "  @%p3 bra RPDONE;" & LF
     & "  mul.wide.u32 %rd7, %r9, %r2;" & LF
     & "  add.u64 %rd7, %rd7, %rd6;" & LF
     & "  shl.b64 %rd7, %rd7, 2;" & LF
     & "  add.u64 %rd7, %rd2, %rd7;" & LF
     & "  ld.global.f32 %f3, [%rd7];" & LF
     & "  ld.global.f32 %f4, [%rd7+4];" & LF
     & "  mul.rn.f32 %f5, %f3, %f1;" & LF
     & "  mul.rn.f32 %f6, %f4, %f2;" & LF
     & "  sub.rn.f32 %f7, %f5, %f6;" & LF
     & "  mul.rn.f32 %f5, %f3, %f2;" & LF
     & "  mul.rn.f32 %f6, %f4, %f1;" & LF
     & "  add.rn.f32 %f8, %f5, %f6;" & LF
     & "  st.global.f32 [%rd7], %f7;" & LF
     & "  st.global.f32 [%rd7+4], %f8;" & LF
     & "RPDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  attn_scores (att, q, k, hs, dim, kvdim, seq, kvmul, root, first):
     --  block (t, h) (row t, position first + t, query head h of
     --  nctaid.y), threads s: the attention weights of q's row t in head h
     --  over the cached keys of positions 0 .. first + t, as run.c computes
     --  them: each score the dot product in order, divided by root
     --  (sqrtf (head_size), from the CPU); then softmax: thread 0 the
     --  largest (the first kept), the threads exp (score - largest), thread
     --  0 their sum in order, the threads each over the sum.  Into att's row
     --  t, span h (seq wide).
     & ".visible .entry attn_scores (.param .u64 p_att, .param .u64 p_q," & LF
     & "    .param .u64 p_k, .param .u32 p_hs, .param .u32 p_dim," & LF
     & "    .param .u32 p_kvdim, .param .u32 p_seq, .param .u32 p_kvmul," & LF
     & "    .param .f32 p_root, .param .u32 p_first)" & LF
     & "{" & LF
     & "  .reg .pred %p<6>;" & LF
     & "  .reg .b32 %r<24>;" & LF
     & "  .reg .f32 %f<14>;" & LF
     & "  .reg .b64 %rd<16>;" & LF
     & "  .shared .align 4 .f32 as_max;" & LF
     & "  .shared .align 4 .f32 as_sum;" & LF
     & "  ld.param.u64 %rd1, [p_att];" & LF
     & "  ld.param.u64 %rd2, [p_q];" & LF
     & "  ld.param.u64 %rd3, [p_k];" & LF
     & "  ld.param.u32 %r1, [p_hs];" & LF
     & "  ld.param.u32 %r2, [p_dim];" & LF
     & "  ld.param.u32 %r3, [p_kvdim];" & LF
     & "  ld.param.u32 %r4, [p_seq];" & LF
     & "  ld.param.u32 %r5, [p_kvmul];" & LF
     & "  ld.param.f32 %f1, [p_root];" & LF
     & "  ld.param.u32 %r18, [p_first];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r6, %ctaid.x;" & LF
     & "  mov.u32 %r7, %ctaid.y;" & LF
     & "  mov.u32 %r8, %nctaid.y;" & LF
     & "  mov.u32 %r9, %tid.x;" & LF
     & "  mov.u32 %r10, %ntid.x;" & LF
     --  %rd4: q's span, at q + (t dim + h hs) * 4; %r11: the key/value head's
     --  first column, (h / kvmul) hs; %rd5: att's span, at att + (t nheads +
     --  h) seq * 4
     & "  mad.lo.u32 %r12, %r7, %r1, 0;" & LF
     & "  mad.lo.u32 %r12, %r6, %r2, %r12;" & LF
     & "  mul.wide.u32 %rd4, %r12, 4;" & LF
     & "  add.u64 %rd4, %rd2, %rd4;" & LF
     & "  div.u32 %r11, %r7, %r5;" & LF
     & "  mul.lo.u32 %r11, %r11, %r1;" & LF
     & "  mad.lo.u32 %r13, %r6, %r8, %r7;" & LF
     & "  mul.wide.u32 %rd5, %r13, %r4;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd1, %rd5;" & LF
     --  from here on %r6 is the position, first + t, which bounds the
     --  positions read (the rows above are row t's)
     & "  add.u32 %r6, %r6, %r18;" & LF
     --  scores, s = this thread's, then every ntid-th, up to the position
     & "  mov.u32 %r14, %r9;" & LF
     & "ASSCORE:" & LF
     & "  setp.gt.u32 %p1, %r14, %r6;" & LF
     & "  @%p1 bra ASSYNC1;" & LF
     & "  mad.lo.u32 %r15, %r14, %r3, %r11;" & LF
     & "  mul.wide.u32 %rd6, %r15, 4;" & LF
     & "  add.u64 %rd6, %rd3, %rd6;" & LF
     & "  mov.u64 %rd7, %rd4;" & LF
     & "  mov.f32 %f2, 0f00000000;" & LF
     & "  mov.u32 %r16, 0;" & LF
     & "ASDOT:" & LF
     & "  setp.ge.u32 %p2, %r16, %r1;" & LF
     & "  @%p2 bra ASDIV;" & LF
     & "  ld.global.f32 %f3, [%rd7];" & LF
     & "  ld.global.f32 %f4, [%rd6];" & LF
     & "  mul.rn.f32 %f5, %f3, %f4;" & LF
     & "  add.rn.f32 %f2, %f2, %f5;" & LF
     & "  add.u64 %rd7, %rd7, 4;" & LF
     & "  add.u64 %rd6, %rd6, 4;" & LF
     & "  add.u32 %r16, %r16, 1;" & LF
     & "  bra ASDOT;" & LF
     & "ASDIV:" & LF
     & "  div.rn.f32 %f2, %f2, %f1;" & LF
     & "  mul.wide.u32 %rd8, %r14, 4;" & LF
     & "  add.u64 %rd8, %rd5, %rd8;" & LF
     & "  st.global.f32 [%rd8], %f2;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra ASSCORE;" & LF
     & "ASSYNC1:" & LF
     & "  bar.sync 0;" & LF
     --  thread 0: the largest, the first of equal ones kept
     & "  setp.ne.u32 %p3, %r9, 0;" & LF
     & "  @%p3 bra ASSYNC2;" & LF
     & "  ld.global.f32 %f6, [%rd5];" & LF
     & "  mov.u64 %rd9, %rd5;" & LF
     & "  mov.u32 %r17, 0;" & LF
     & "ASMAX:" & LF
     & "  setp.gt.u32 %p4, %r17, %r6;" & LF
     & "  @%p4 bra ASMAXOUT;" & LF
     & "  ld.global.f32 %f7, [%rd9];" & LF
     & "  setp.gt.f32 %p5, %f7, %f6;" & LF
     & "  @%p5 mov.f32 %f6, %f7;" & LF
     & "  add.u64 %rd9, %rd9, 4;" & LF
     & "  add.u32 %r17, %r17, 1;" & LF
     & "  bra ASMAX;" & LF
     & "ASMAXOUT:" & LF
     & "  st.shared.f32 [as_max], %f6;" & LF
     & "ASSYNC2:" & LF
     & "  bar.sync 0;" & LF
     & "  ld.shared.f32 %f6, [as_max];" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "ASEXP:" & LF
     & "  setp.gt.u32 %p1, %r14, %r6;" & LF
     & "  @%p1 bra ASSYNC3;" & LF
     & "  mul.wide.u32 %rd8, %r14, 4;" & LF
     & "  add.u64 %rd8, %rd5, %rd8;" & LF
     & "  ld.global.f32 %f8, [%rd8];" & LF
     & "  sub.rn.f32 %f8, %f8, %f6;" & LF
     & "  {" & LF
     & "  .param .f32 a0;" & LF
     & "  .param .f32 r0;" & LF
     & "  st.param.f32 [a0], %f8;" & LF
     & "  call (r0), expf_cpu, (a0);" & LF
     & "  ld.param.f32 %f9, [r0];" & LF
     & "  }" & LF
     & "  st.global.f32 [%rd8], %f9;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra ASEXP;" & LF
     & "ASSYNC3:" & LF
     & "  bar.sync 0;" & LF
     --  thread 0: the sum, in order
     & "  @%p3 bra ASSYNC4;" & LF
     & "  mov.f32 %f10, 0f00000000;" & LF
     & "  mov.u64 %rd9, %rd5;" & LF
     & "  mov.u32 %r17, 0;" & LF
     & "ASSUM:" & LF
     & "  setp.gt.u32 %p4, %r17, %r6;" & LF
     & "  @%p4 bra ASSUMOUT;" & LF
     & "  ld.global.f32 %f7, [%rd9];" & LF
     & "  add.rn.f32 %f10, %f10, %f7;" & LF
     & "  add.u64 %rd9, %rd9, 4;" & LF
     & "  add.u32 %r17, %r17, 1;" & LF
     & "  bra ASSUM;" & LF
     & "ASSUMOUT:" & LF
     & "  st.shared.f32 [as_sum], %f10;" & LF
     & "ASSYNC4:" & LF
     & "  bar.sync 0;" & LF
     & "  ld.shared.f32 %f10, [as_sum];" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "ASNORM:" & LF
     & "  setp.gt.u32 %p1, %r14, %r6;" & LF
     & "  @%p1 bra ASDONE;" & LF
     & "  mul.wide.u32 %rd8, %r14, 4;" & LF
     & "  add.u64 %rd8, %rd5, %rd8;" & LF
     & "  ld.global.f32 %f8, [%rd8];" & LF
     & "  div.rn.f32 %f8, %f8, %f10;" & LF
     & "  st.global.f32 [%rd8], %f8;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra ASNORM;" & LF
     & "ASDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  attn_values (xb, att, v, hs, dim, kvdim, seq, kvmul, first): block
     --  (t, h), threads i of hs: xb[t][h hs + i] = the sum over s = 0 ..
     --  first + t, in order, of att's weight (row t) times
     --  v[s][(h / kvmul) hs + i], from 0.
     & ".visible .entry attn_values (.param .u64 p_xb, .param .u64 p_att," & LF
     & "    .param .u64 p_v, .param .u32 p_hs, .param .u32 p_dim," & LF
     & "    .param .u32 p_kvdim, .param .u32 p_seq, .param .u32 p_kvmul," & LF
     & "    .param .u32 p_first)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<20>;" & LF
     & "  .reg .f32 %f<6>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  ld.param.u64 %rd1, [p_xb];" & LF
     & "  ld.param.u64 %rd2, [p_att];" & LF
     & "  ld.param.u64 %rd3, [p_v];" & LF
     & "  ld.param.u32 %r1, [p_hs];" & LF
     & "  ld.param.u32 %r2, [p_dim];" & LF
     & "  ld.param.u32 %r3, [p_kvdim];" & LF
     & "  ld.param.u32 %r4, [p_seq];" & LF
     & "  ld.param.u32 %r5, [p_kvmul];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r6, %ctaid.x;" & LF
     & "  mov.u32 %r7, %ctaid.y;" & LF
     & "  mov.u32 %r8, %nctaid.y;" & LF
     & "  mov.u32 %r9, %tid.x;" & LF
     & "  mov.u32 %r10, %ntid.x;" & LF
     & "  div.u32 %r11, %r7, %r5;" & LF
     & "  mul.lo.u32 %r11, %r11, %r1;" & LF
     & "  mad.lo.u32 %r13, %r6, %r8, %r7;" & LF
     & "  mul.wide.u32 %rd5, %r13, %r4;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     --  %r19: the position, first + t, the last s
     & "  ld.param.u32 %r18, [p_first];" & LF
     & "  add.u32 %r19, %r6, %r18;" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "AVCOL:" & LF
     & "  setp.ge.u32 %p1, %r14, %r1;" & LF
     & "  @%p1 bra AVDONE;" & LF
     & "  add.u32 %r15, %r11, %r14;" & LF
     & "  mul.wide.u32 %rd6, %r15, 4;" & LF
     & "  add.u64 %rd6, %rd3, %rd6;" & LF
     & "  mul.wide.u32 %rd7, %r3, 4;" & LF
     & "  mov.u64 %rd8, %rd5;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u32 %r16, 0;" & LF
     & "AVSUM:" & LF
     & "  setp.gt.u32 %p2, %r16, %r19;" & LF
     & "  @%p2 bra AVSTORE;" & LF
     & "  ld.global.f32 %f2, [%rd8];" & LF
     & "  ld.global.f32 %f3, [%rd6];" & LF
     & "  mul.rn.f32 %f4, %f2, %f3;" & LF
     & "  add.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.u64 %rd8, %rd8, 4;" & LF
     & "  add.u64 %rd6, %rd6, %rd7;" & LF
     & "  add.u32 %r16, %r16, 1;" & LF
     & "  bra AVSUM;" & LF
     & "AVSTORE:" & LF
     & "  mad.lo.u32 %r17, %r7, %r1, %r14;" & LF
     & "  mad.lo.u32 %r17, %r6, %r2, %r17;" & LF
     & "  mul.wide.u32 %rd9, %r17, 4;" & LF
     & "  add.u64 %rd9, %rd1, %rd9;" & LF
     & "  st.global.f32 [%rd9], %f1;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra AVCOL;" & LF
     & "AVDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  add_rows (out, a, b, total): thread i of total: out[i] = a[i] + b[i]
     --  (the residual stream's adds; out may be a).
     & ".visible .entry add_rows (.param .u64 p_out, .param .u64 p_a," & LF
     & "    .param .u64 p_b, .param .u32 p_total)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<6>;" & LF
     & "  .reg .f32 %f<4>;" & LF
     & "  .reg .b64 %rd<8>;" & LF
     & "  ld.param.u64 %rd1, [p_out];" & LF
     & "  ld.param.u64 %rd2, [p_a];" & LF
     & "  ld.param.u64 %rd3, [p_b];" & LF
     & "  ld.param.u32 %r1, [p_total];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %ntid.x;" & LF
     & "  mov.u32 %r4, %tid.x;" & LF
     & "  mad.lo.u32 %r5, %r2, %r3, %r4;" & LF
     & "  setp.ge.u32 %p1, %r5, %r1;" & LF
     & "  @%p1 bra ARDONE;" & LF
     & "  mul.wide.u32 %rd4, %r5, 4;" & LF
     & "  add.u64 %rd5, %rd2, %rd4;" & LF
     & "  add.u64 %rd6, %rd3, %rd4;" & LF
     & "  add.u64 %rd7, %rd1, %rd4;" & LF
     & "  ld.global.f32 %f1, [%rd5];" & LF
     & "  ld.global.f32 %f2, [%rd6];" & LF
     & "  add.rn.f32 %f3, %f1, %f2;" & LF
     & "  st.global.f32 [%rd7], %f3;" & LF
     & "ARDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  swiglu_rows (h, hb, hb2, total): thread i of total: run.c's
     --  SwiGLU, h = (x * (1 / (1 + expf (-x)))) * hb2 for x = hb[i], each
     --  step rounded.
     & ".visible .entry swiglu_rows (.param .u64 p_h, .param .u64 p_hb," & LF
     & "    .param .u64 p_hb2, .param .u32 p_total)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<6>;" & LF
     & "  .reg .f32 %f<8>;" & LF
     & "  .reg .b64 %rd<8>;" & LF
     & "  ld.param.u64 %rd1, [p_h];" & LF
     & "  ld.param.u64 %rd2, [p_hb];" & LF
     & "  ld.param.u64 %rd3, [p_hb2];" & LF
     & "  ld.param.u32 %r1, [p_total];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %ntid.x;" & LF
     & "  mov.u32 %r4, %tid.x;" & LF
     & "  mad.lo.u32 %r5, %r2, %r3, %r4;" & LF
     & "  setp.ge.u32 %p1, %r5, %r1;" & LF
     & "  @%p1 bra SWDONE;" & LF
     & "  mul.wide.u32 %rd4, %r5, 4;" & LF
     & "  add.u64 %rd5, %rd2, %rd4;" & LF
     & "  add.u64 %rd6, %rd3, %rd4;" & LF
     & "  add.u64 %rd7, %rd1, %rd4;" & LF
     & "  ld.global.f32 %f1, [%rd5];" & LF
     & "  neg.f32 %f2, %f1;" & LF
     & "  {" & LF
     & "  .param .f32 a0;" & LF
     & "  .param .f32 r0;" & LF
     & "  st.param.f32 [a0], %f2;" & LF
     & "  call (r0), expf_cpu, (a0);" & LF
     & "  ld.param.f32 %f3, [r0];" & LF
     & "  }" & LF
     & "  add.rn.f32 %f3, 0f3F800000, %f3;" & LF
     & "  div.rn.f32 %f4, 0f3F800000, %f3;" & LF
     & "  mul.rn.f32 %f5, %f1, %f4;" & LF
     & "  ld.global.f32 %f6, [%rd6];" & LF
     & "  mul.rn.f32 %f5, %f5, %f6;" & LF
     & "  st.global.f32 [%rd7], %f5;" & LF
     & "SWDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  rmsnorm_back_rows (dx, scales, dout, x, w, n): block t: thread 0 the
     --  scale s as RMS_Norm computes it, and D = the sum in order of (dout *
     --  w) * x, coef = (((s s) s) D) / n; s into scales[t]; then the threads
     --  dx = s (w dout) - x coef, each product rounded.
     & ".visible .entry rmsnorm_back_rows (.param .u64 p_dx," & LF
     & "    .param .u64 p_scales, .param .u64 p_dout, .param .u64 p_x," & LF
     & "    .param .u64 p_w, .param .u32 p_n)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<10>;" & LF
     & "  .reg .f32 %f<20>;" & LF
     & "  .reg .b64 %rd<16>;" & LF
     & "  .shared .align 4 .f32 rb_scale;" & LF
     & "  .shared .align 4 .f32 rb_coef;" & LF
     & "  ld.param.u64 %rd1, [p_dx];" & LF
     & "  ld.param.u64 %rd2, [p_scales];" & LF
     & "  ld.param.u64 %rd3, [p_dout];" & LF
     & "  ld.param.u64 %rd4, [p_x];" & LF
     & "  ld.param.u64 %rd5, [p_w];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  cvta.to.global.u64 %rd5, %rd5;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %tid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mul.wide.u32 %rd6, %r2, %r1;" & LF
     & "  shl.b64 %rd6, %rd6, 2;" & LF
     & "  add.u64 %rd7, %rd4, %rd6;" & LF
     & "  add.u64 %rd8, %rd3, %rd6;" & LF
     & "  add.u64 %rd9, %rd1, %rd6;" & LF
     & "  setp.ne.u32 %p1, %r3, 0;" & LF
     & "  @%p1 bra RBSYNC;" & LF
     --  the scale, as rmsnorm_rows computes it
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u64 %rd10, %rd7;" & LF
     & "  mov.u32 %r5, 0;" & LF
     & "RBSS:" & LF
     & "  setp.ge.u32 %p2, %r5, %r1;" & LF
     & "  @%p2 bra RBSCALE;" & LF
     & "  ld.global.f32 %f2, [%rd10];" & LF
     & "  mul.rn.f32 %f3, %f2, %f2;" & LF
     & "  add.rn.f32 %f1, %f1, %f3;" & LF
     & "  add.u64 %rd10, %rd10, 4;" & LF
     & "  add.u32 %r5, %r5, 1;" & LF
     & "  bra RBSS;" & LF
     & "RBSCALE:" & LF
     & "  cvt.rn.f32.u32 %f4, %r1;" & LF
     & "  div.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.rn.f32 %f1, %f1, 0f3727C5AC;" & LF
     & "  sqrt.rn.f32 %f5, %f1;" & LF
     & "  div.rn.f32 %f6, 0f3F800000, %f5;" & LF
     --  D, in order: d = d + (dout w) x
     & "  mov.f32 %f7, 0f00000000;" & LF
     & "  mov.u64 %rd10, %rd7;" & LF
     & "  mov.u64 %rd11, %rd8;" & LF
     & "  mov.u64 %rd12, %rd5;" & LF
     & "  mov.u32 %r5, 0;" & LF
     & "RBD:" & LF
     & "  setp.ge.u32 %p2, %r5, %r1;" & LF
     & "  @%p2 bra RBCOEF;" & LF
     & "  ld.global.f32 %f8, [%rd11];" & LF
     & "  ld.global.f32 %f9, [%rd12];" & LF
     & "  ld.global.f32 %f10, [%rd10];" & LF
     & "  mul.rn.f32 %f11, %f8, %f9;" & LF
     & "  mul.rn.f32 %f11, %f11, %f10;" & LF
     & "  add.rn.f32 %f7, %f7, %f11;" & LF
     & "  add.u64 %rd10, %rd10, 4;" & LF
     & "  add.u64 %rd11, %rd11, 4;" & LF
     & "  add.u64 %rd12, %rd12, 4;" & LF
     & "  add.u32 %r5, %r5, 1;" & LF
     & "  bra RBD;" & LF
     & "RBCOEF:" & LF
     & "  mul.rn.f32 %f12, %f6, %f6;" & LF
     & "  mul.rn.f32 %f12, %f12, %f6;" & LF
     & "  mul.rn.f32 %f12, %f12, %f7;" & LF
     & "  div.rn.f32 %f12, %f12, %f4;" & LF
     & "  st.shared.f32 [rb_scale], %f6;" & LF
     & "  st.shared.f32 [rb_coef], %f12;" & LF
     & "  mul.wide.u32 %rd13, %r2, 4;" & LF
     & "  add.u64 %rd13, %rd2, %rd13;" & LF
     & "  st.global.f32 [%rd13], %f6;" & LF
     & "RBSYNC:" & LF
     & "  bar.sync 0;" & LF
     & "  ld.shared.f32 %f6, [rb_scale];" & LF
     & "  ld.shared.f32 %f12, [rb_coef];" & LF
     & "  mov.u32 %r6, %r3;" & LF
     & "RBOUT:" & LF
     & "  setp.ge.u32 %p2, %r6, %r1;" & LF
     & "  @%p2 bra RBDONE;" & LF
     & "  mul.wide.u32 %rd14, %r6, 4;" & LF
     & "  add.u64 %rd10, %rd7, %rd14;" & LF
     & "  add.u64 %rd11, %rd8, %rd14;" & LF
     & "  add.u64 %rd12, %rd5, %rd14;" & LF
     & "  ld.global.f32 %f13, [%rd11];" & LF
     & "  ld.global.f32 %f14, [%rd12];" & LF
     & "  ld.global.f32 %f15, [%rd10];" & LF
     & "  mul.rn.f32 %f16, %f14, %f13;" & LF
     & "  mul.rn.f32 %f16, %f6, %f16;" & LF
     & "  mul.rn.f32 %f17, %f15, %f12;" & LF
     & "  sub.rn.f32 %f16, %f16, %f17;" & LF
     & "  add.u64 %rd15, %rd9, %rd14;" & LF
     & "  st.global.f32 [%rd15], %f16;" & LF
     & "  add.u32 %r6, %r6, %r4;" & LF
     & "  bra RBOUT;" & LF
     & "RBDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  rmsnorm_dweight (dw, scales, dout, x, n, count): thread j of n: dw[j]
     --  plus, for t = 0 .. count - 1 in order, dout[t][j] * (scales[t] *
     --  x[t][j]): RMS_Norm_Backward's adds into the weight's gradient.
     & ".visible .entry rmsnorm_dweight (.param .u64 p_dw," & LF
     & "    .param .u64 p_scales," & LF
     & "    .param .u64 p_dout, .param .u64 p_x, .param .u32 p_n," & LF
     & "    .param .u32 p_count)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<10>;" & LF
     & "  .reg .f32 %f<8>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  ld.param.u64 %rd1, [p_dw];" & LF
     & "  ld.param.u64 %rd2, [p_scales];" & LF
     & "  ld.param.u64 %rd3, [p_dout];" & LF
     & "  ld.param.u64 %rd4, [p_x];" & LF
     & "  ld.param.u32 %r1, [p_n];" & LF
     & "  ld.param.u32 %r2, [p_count];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  mov.u32 %r3, %ctaid.x;" & LF
     & "  mov.u32 %r4, %ntid.x;" & LF
     & "  mov.u32 %r5, %tid.x;" & LF
     & "  mad.lo.u32 %r6, %r3, %r4, %r5;" & LF
     & "  setp.ge.u32 %p1, %r6, %r1;" & LF
     & "  @%p1 bra RWDONE;" & LF
     & "  mul.wide.u32 %rd5, %r6, 4;" & LF
     & "  add.u64 %rd6, %rd1, %rd5;" & LF
     & "  ld.global.f32 %f1, [%rd6];" & LF
     & "  add.u64 %rd7, %rd3, %rd5;" & LF
     & "  add.u64 %rd8, %rd4, %rd5;" & LF
     & "  mul.wide.u32 %rd9, %r1, 4;" & LF
     & "  mov.u64 %rd10, %rd2;" & LF
     & "  mov.u32 %r7, 0;" & LF
     & "RWLOOP:" & LF
     & "  setp.ge.u32 %p2, %r7, %r2;" & LF
     & "  @%p2 bra RWSTORE;" & LF
     & "  ld.global.f32 %f2, [%rd10];" & LF
     & "  ld.global.f32 %f3, [%rd8];" & LF
     & "  ld.global.f32 %f4, [%rd7];" & LF
     & "  mul.rn.f32 %f5, %f2, %f3;" & LF
     & "  mul.rn.f32 %f5, %f4, %f5;" & LF
     & "  add.rn.f32 %f1, %f1, %f5;" & LF
     & "  add.u64 %rd10, %rd10, 4;" & LF
     & "  add.u64 %rd8, %rd8, %rd9;" & LF
     & "  add.u64 %rd7, %rd7, %rd9;" & LF
     & "  add.u32 %r7, %r7, 1;" & LF
     & "  bra RWLOOP;" & LF
     & "RWSTORE:" & LF
     & "  st.global.f32 [%rd6], %f1;" & LF
     & "RWDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  swiglu_back_rows (dhb, dhb2, dh, hb, hb2, total): thread i of total:
     --  SwiGLU_Backward: with x = hb[i] and s its sigmoid as SwiGLU computes
     --  it, dhb2 = dh (x s), dhb = (dh hb2) (s (1 + x (1 - s))), each step
     --  rounded.
     & ".visible .entry swiglu_back_rows (.param .u64 p_dhb," & LF
     & "    .param .u64 p_dhb2," & LF
     & "    .param .u64 p_dh, .param .u64 p_hb, .param .u64 p_hb2," & LF
     & "    .param .u32 p_total)" & LF
     & "{" & LF
     & "  .reg .pred %p<2>;" & LF
     & "  .reg .b32 %r<6>;" & LF
     & "  .reg .f32 %f<16>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  ld.param.u64 %rd1, [p_dhb];" & LF
     & "  ld.param.u64 %rd2, [p_dhb2];" & LF
     & "  ld.param.u64 %rd3, [p_dh];" & LF
     & "  ld.param.u64 %rd4, [p_hb];" & LF
     & "  ld.param.u64 %rd5, [p_hb2];" & LF
     & "  ld.param.u32 %r1, [p_total];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  cvta.to.global.u64 %rd5, %rd5;" & LF
     & "  mov.u32 %r2, %ctaid.x;" & LF
     & "  mov.u32 %r3, %ntid.x;" & LF
     & "  mov.u32 %r4, %tid.x;" & LF
     & "  mad.lo.u32 %r5, %r2, %r3, %r4;" & LF
     & "  setp.ge.u32 %p1, %r5, %r1;" & LF
     & "  @%p1 bra SBDONE;" & LF
     & "  mul.wide.u32 %rd6, %r5, 4;" & LF
     & "  add.u64 %rd7, %rd4, %rd6;" & LF
     & "  ld.global.f32 %f1, [%rd7];" & LF
     & "  neg.f32 %f2, %f1;" & LF
     & "  {" & LF
     & "  .param .f32 a0;" & LF
     & "  .param .f32 r0;" & LF
     & "  st.param.f32 [a0], %f2;" & LF
     & "  call (r0), expf_cpu, (a0);" & LF
     & "  ld.param.f32 %f3, [r0];" & LF
     & "  }" & LF
     & "  add.rn.f32 %f3, 0f3F800000, %f3;" & LF
     & "  div.rn.f32 %f4, 0f3F800000, %f3;" & LF
     --  x s, and s (1 + x (1 - s))
     & "  mul.rn.f32 %f5, %f1, %f4;" & LF
     & "  sub.rn.f32 %f6, 0f3F800000, %f4;" & LF
     & "  mul.rn.f32 %f6, %f1, %f6;" & LF
     & "  add.rn.f32 %f6, 0f3F800000, %f6;" & LF
     & "  mul.rn.f32 %f6, %f4, %f6;" & LF
     & "  add.u64 %rd8, %rd3, %rd6;" & LF
     & "  ld.global.f32 %f7, [%rd8];" & LF
     & "  add.u64 %rd9, %rd5, %rd6;" & LF
     & "  ld.global.f32 %f8, [%rd9];" & LF
     & "  mul.rn.f32 %f9, %f7, %f8;" & LF
     & "  mul.rn.f32 %f10, %f7, %f5;" & LF
     & "  mul.rn.f32 %f11, %f9, %f6;" & LF
     & "  add.u64 %rd10, %rd2, %rd6;" & LF
     & "  st.global.f32 [%rd10], %f10;" & LF
     & "  add.u64 %rd11, %rd1, %rd6;" & LF
     & "  st.global.f32 [%rd11], %f11;" & LF
     & "SBDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  attn_back_ds (ds, dxb, att, v, hs, dim, kvdim, seq, kvmul, root):
     --  block (t, h), threads s: Attention_Backward's first steps for position
     --  t, head h: da (s) = dxb's span . v's row s (in order), c = the sum in
     --  order of att (s) da (s) (thread 0), ds (s) = (att (s) (da (s) - c)) /
     --  root, into ds, shaped as att.
     & ".visible .entry attn_back_ds (.param .u64 p_ds," & LF
     & "    .param .u64 p_dxb," & LF
     & "    .param .u64 p_att, .param .u64 p_v, .param .u32 p_hs," & LF
     & "    .param .u32 p_dim, .param .u32 p_kvdim, .param .u32 p_seq," & LF
     & "    .param .u32 p_kvmul, .param .f32 p_root)" & LF
     & "{" & LF
     & "  .reg .pred %p<6>;" & LF
     & "  .reg .b32 %r<24>;" & LF
     & "  .reg .f32 %f<14>;" & LF
     & "  .reg .b64 %rd<16>;" & LF
     & "  .shared .align 4 .f32 ad_c;" & LF
     & "  ld.param.u64 %rd1, [p_ds];" & LF
     & "  ld.param.u64 %rd2, [p_dxb];" & LF
     & "  ld.param.u64 %rd3, [p_att];" & LF
     & "  ld.param.u64 %rd4, [p_v];" & LF
     & "  ld.param.u32 %r1, [p_hs];" & LF
     & "  ld.param.u32 %r2, [p_dim];" & LF
     & "  ld.param.u32 %r3, [p_kvdim];" & LF
     & "  ld.param.u32 %r4, [p_seq];" & LF
     & "  ld.param.u32 %r5, [p_kvmul];" & LF
     & "  ld.param.f32 %f1, [p_root];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  mov.u32 %r6, %ctaid.x;" & LF
     & "  mov.u32 %r7, %ctaid.y;" & LF
     & "  mov.u32 %r8, %nctaid.y;" & LF
     & "  mov.u32 %r9, %tid.x;" & LF
     & "  mov.u32 %r10, %ntid.x;" & LF
     --  %rd5: dxb's span; %r11: the value head's first column; %r13: the
     --  offset (in floats) of att's and ds's span
     & "  mad.lo.u32 %r12, %r7, %r1, 0;" & LF
     & "  mad.lo.u32 %r12, %r6, %r2, %r12;" & LF
     & "  mul.wide.u32 %rd5, %r12, 4;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  div.u32 %r11, %r7, %r5;" & LF
     & "  mul.lo.u32 %r11, %r11, %r1;" & LF
     & "  mad.lo.u32 %r13, %r6, %r8, %r7;" & LF
     & "  mul.lo.u32 %r13, %r13, %r4;" & LF
     & "  mul.wide.u32 %rd6, %r13, 4;" & LF
     & "  add.u64 %rd7, %rd1, %rd6;" & LF
     & "  add.u64 %rd8, %rd3, %rd6;" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "ADDA:" & LF
     & "  setp.gt.u32 %p1, %r14, %r6;" & LF
     & "  @%p1 bra ADSYNC1;" & LF
     & "  mad.lo.u32 %r15, %r14, %r3, %r11;" & LF
     & "  mul.wide.u32 %rd9, %r15, 4;" & LF
     & "  add.u64 %rd9, %rd4, %rd9;" & LF
     & "  mov.u64 %rd10, %rd5;" & LF
     & "  mov.f32 %f2, 0f00000000;" & LF
     & "  mov.u32 %r16, 0;" & LF
     & "ADDOT:" & LF
     & "  setp.ge.u32 %p2, %r16, %r1;" & LF
     & "  @%p2 bra ADSTORE;" & LF
     & "  ld.global.f32 %f3, [%rd10];" & LF
     & "  ld.global.f32 %f4, [%rd9];" & LF
     & "  mul.rn.f32 %f5, %f3, %f4;" & LF
     & "  add.rn.f32 %f2, %f2, %f5;" & LF
     & "  add.u64 %rd10, %rd10, 4;" & LF
     & "  add.u64 %rd9, %rd9, 4;" & LF
     & "  add.u32 %r16, %r16, 1;" & LF
     & "  bra ADDOT;" & LF
     & "ADSTORE:" & LF
     & "  mul.wide.u32 %rd11, %r14, 4;" & LF
     & "  add.u64 %rd11, %rd7, %rd11;" & LF
     & "  st.global.f32 [%rd11], %f2;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra ADDA;" & LF
     & "ADSYNC1:" & LF
     & "  bar.sync 0;" & LF
     & "  setp.ne.u32 %p3, %r9, 0;" & LF
     & "  @%p3 bra ADSYNC2;" & LF
     & "  mov.f32 %f6, 0f00000000;" & LF
     & "  mov.u64 %rd12, %rd7;" & LF
     & "  mov.u64 %rd13, %rd8;" & LF
     & "  mov.u32 %r17, 0;" & LF
     & "ADC:" & LF
     & "  setp.gt.u32 %p4, %r17, %r6;" & LF
     & "  @%p4 bra ADCOUT;" & LF
     & "  ld.global.f32 %f7, [%rd13];" & LF
     & "  ld.global.f32 %f8, [%rd12];" & LF
     & "  mul.rn.f32 %f9, %f7, %f8;" & LF
     & "  add.rn.f32 %f6, %f6, %f9;" & LF
     & "  add.u64 %rd12, %rd12, 4;" & LF
     & "  add.u64 %rd13, %rd13, 4;" & LF
     & "  add.u32 %r17, %r17, 1;" & LF
     & "  bra ADC;" & LF
     & "ADCOUT:" & LF
     & "  st.shared.f32 [ad_c], %f6;" & LF
     & "ADSYNC2:" & LF
     & "  bar.sync 0;" & LF
     & "  ld.shared.f32 %f6, [ad_c];" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "ADDS:" & LF
     & "  setp.gt.u32 %p1, %r14, %r6;" & LF
     & "  @%p1 bra ADDONE;" & LF
     & "  mul.wide.u32 %rd11, %r14, 4;" & LF
     & "  add.u64 %rd12, %rd7, %rd11;" & LF
     & "  add.u64 %rd13, %rd8, %rd11;" & LF
     & "  ld.global.f32 %f10, [%rd12];" & LF
     & "  ld.global.f32 %f11, [%rd13];" & LF
     & "  sub.rn.f32 %f10, %f10, %f6;" & LF
     & "  mul.rn.f32 %f10, %f11, %f10;" & LF
     & "  div.rn.f32 %f10, %f10, %f1;" & LF
     & "  st.global.f32 [%rd12], %f10;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra ADDS;" & LF
     & "ADDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  attn_back_dq (dq, ds, k, hs, dim, kvdim, seq, kvmul): block (t, h),
     --  threads i of hs: dq[t][h hs + i] = the sum over s = 0 .. t, in order,
     --  of ds (s) k[s][(h / kvmul) hs + i], from 0.
     & ".visible .entry attn_back_dq (.param .u64 p_dq, .param .u64 p_ds," & LF
     & "    .param .u64 p_k, .param .u32 p_hs, .param .u32 p_dim," & LF
     & "    .param .u32 p_kvdim, .param .u32 p_seq, .param .u32 p_kvmul)" & LF
     & "{" & LF
     & "  .reg .pred %p<3>;" & LF
     & "  .reg .b32 %r<20>;" & LF
     & "  .reg .f32 %f<6>;" & LF
     & "  .reg .b64 %rd<12>;" & LF
     & "  ld.param.u64 %rd1, [p_dq];" & LF
     & "  ld.param.u64 %rd2, [p_ds];" & LF
     & "  ld.param.u64 %rd3, [p_k];" & LF
     & "  ld.param.u32 %r1, [p_hs];" & LF
     & "  ld.param.u32 %r2, [p_dim];" & LF
     & "  ld.param.u32 %r3, [p_kvdim];" & LF
     & "  ld.param.u32 %r4, [p_seq];" & LF
     & "  ld.param.u32 %r5, [p_kvmul];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  mov.u32 %r6, %ctaid.x;" & LF
     & "  mov.u32 %r7, %ctaid.y;" & LF
     & "  mov.u32 %r8, %nctaid.y;" & LF
     & "  mov.u32 %r9, %tid.x;" & LF
     & "  mov.u32 %r10, %ntid.x;" & LF
     & "  div.u32 %r11, %r7, %r5;" & LF
     & "  mul.lo.u32 %r11, %r11, %r1;" & LF
     & "  mad.lo.u32 %r13, %r6, %r8, %r7;" & LF
     & "  mul.wide.u32 %rd5, %r13, %r4;" & LF
     & "  shl.b64 %rd5, %rd5, 2;" & LF
     & "  add.u64 %rd5, %rd2, %rd5;" & LF
     & "  mov.u32 %r14, %r9;" & LF
     & "AQCOL:" & LF
     & "  setp.ge.u32 %p1, %r14, %r1;" & LF
     & "  @%p1 bra AQDONE;" & LF
     & "  add.u32 %r15, %r11, %r14;" & LF
     & "  mul.wide.u32 %rd6, %r15, 4;" & LF
     & "  add.u64 %rd6, %rd3, %rd6;" & LF
     & "  mul.wide.u32 %rd7, %r3, 4;" & LF
     & "  mov.u64 %rd8, %rd5;" & LF
     & "  mov.f32 %f1, 0f00000000;" & LF
     & "  mov.u32 %r16, 0;" & LF
     & "AQSUM:" & LF
     & "  setp.gt.u32 %p2, %r16, %r6;" & LF
     & "  @%p2 bra AQSTORE;" & LF
     & "  ld.global.f32 %f2, [%rd8];" & LF
     & "  ld.global.f32 %f3, [%rd6];" & LF
     & "  mul.rn.f32 %f4, %f2, %f3;" & LF
     & "  add.rn.f32 %f1, %f1, %f4;" & LF
     & "  add.u64 %rd8, %rd8, 4;" & LF
     & "  add.u64 %rd6, %rd6, %rd7;" & LF
     & "  add.u32 %r16, %r16, 1;" & LF
     & "  bra AQSUM;" & LF
     & "AQSTORE:" & LF
     & "  mad.lo.u32 %r17, %r7, %r1, %r14;" & LF
     & "  mad.lo.u32 %r17, %r6, %r2, %r17;" & LF
     & "  mul.wide.u32 %rd9, %r17, 4;" & LF
     & "  add.u64 %rd9, %rd1, %rd9;" & LF
     & "  st.global.f32 [%rd9], %f1;" & LF
     & "  add.u32 %r14, %r14, %r10;" & LF
     & "  bra AQCOL;" & LF
     & "AQDONE:" & LF
     & "  ret;" & LF
     & "}" & LF
     --  attn_back_dkv (dk, dv, ds, att, dxb, q, hs, dim, kvdim, seq, kvmul,
     --  count): thread (j, s), j of kvdim (column i = j mod hs of key/value
     --  head j / hs), s a cached position: dk[s][j] and dv[s][j] plus, for
     --  t = s .. count - 1 in order and within it the query heads h reading
     --  that key/value head in order, ds (t, h, s) q[t][h hs + i] and
     --  att (t, h, s) dxb[t][h hs + i]: Attention_Backward's adds, in its
     --  order.  Grid: columns by positions.
     & ".visible .entry attn_back_dkv (.param .u64 p_dk," & LF
     & "    .param .u64 p_dv," & LF
     & "    .param .u64 p_ds, .param .u64 p_att, .param .u64 p_dxb," & LF
     & "    .param .u64 p_q, .param .u32 p_hs, .param .u32 p_dim," & LF
     & "    .param .u32 p_kvdim, .param .u32 p_seq, .param .u32 p_kvmul," & LF
     & "    .param .u32 p_count, .param .u32 p_nheads)" & LF
     & "{" & LF
     & "  .reg .pred %p<4>;" & LF
     & "  .reg .b32 %r<28>;" & LF
     & "  .reg .f32 %f<12>;" & LF
     & "  .reg .b64 %rd<20>;" & LF
     & "  ld.param.u64 %rd1, [p_dk];" & LF
     & "  ld.param.u64 %rd2, [p_dv];" & LF
     & "  ld.param.u64 %rd3, [p_ds];" & LF
     & "  ld.param.u64 %rd4, [p_att];" & LF
     & "  ld.param.u64 %rd5, [p_dxb];" & LF
     & "  ld.param.u64 %rd6, [p_q];" & LF
     & "  ld.param.u32 %r1, [p_hs];" & LF
     & "  ld.param.u32 %r2, [p_dim];" & LF
     & "  ld.param.u32 %r3, [p_kvdim];" & LF
     & "  ld.param.u32 %r4, [p_seq];" & LF
     & "  ld.param.u32 %r5, [p_kvmul];" & LF
     & "  ld.param.u32 %r6, [p_count];" & LF
     & "  ld.param.u32 %r7, [p_nheads];" & LF
     & "  cvta.to.global.u64 %rd1, %rd1;" & LF
     & "  cvta.to.global.u64 %rd2, %rd2;" & LF
     & "  cvta.to.global.u64 %rd3, %rd3;" & LF
     & "  cvta.to.global.u64 %rd4, %rd4;" & LF
     & "  cvta.to.global.u64 %rd5, %rd5;" & LF
     & "  cvta.to.global.u64 %rd6, %rd6;" & LF
     & "  mov.u32 %r8, %ctaid.x;" & LF
     & "  mov.u32 %r9, %ntid.x;" & LF
     & "  mov.u32 %r10, %tid.x;" & LF
     & "  mad.lo.u32 %r11, %r8, %r9, %r10;" & LF
     & "  mov.u32 %r12, %ctaid.y;" & LF
     & "  setp.ge.u32 %p1, %r11, %r3;" & LF
     & "  @%p1 bra AKDONE;" & LF
     --  %r13: i = j mod hs; %r14: the first query head reading this
     --  key/value head, (j / hs) kvmul
     & "  rem.u32 %r13, %r11, %r1;" & LF
     & "  div.u32 %r14, %r11, %r1;" & LF
     & "  mul.lo.u32 %r14, %r14, %r5;" & LF
     --  %rd7: dk[s][j], %rd8: dv[s][j]
     & "  mad.lo.u32 %r15, %r12, %r3, %r11;" & LF
     & "  mul.wide.u32 %rd7, %r15, 4;" & LF
     & "  add.u64 %rd8, %rd2, %rd7;" & LF
     & "  add.u64 %rd7, %rd1, %rd7;" & LF
     & "  ld.global.f32 %f1, [%rd7];" & LF
     & "  ld.global.f32 %f2, [%rd8];" & LF
     & "  mov.u32 %r16, %r12;" & LF
     & "AKT:" & LF
     & "  setp.ge.u32 %p2, %r16, %r6;" & LF
     & "  @%p2 bra AKSTORE;" & LF
     & "  mov.u32 %r17, 0;" & LF
     & "AKH:" & LF
     & "  setp.ge.u32 %p3, %r17, %r5;" & LF
     & "  @%p3 bra AKNEXT;" & LF
     & "  add.u32 %r18, %r14, %r17;" & LF
     --  ds and att at (t, h, s): ((t nheads + h) seq + s)
     & "  mad.lo.u32 %r19, %r16, %r7, %r18;" & LF
     & "  mad.lo.u32 %r19, %r19, %r4, %r12;" & LF
     & "  mul.wide.u32 %rd9, %r19, 4;" & LF
     & "  add.u64 %rd10, %rd3, %rd9;" & LF
     & "  add.u64 %rd11, %rd4, %rd9;" & LF
     & "  ld.global.f32 %f3, [%rd10];" & LF
     & "  ld.global.f32 %f4, [%rd11];" & LF
     --  q and dxb at (t, h hs + i)
     & "  mad.lo.u32 %r20, %r18, %r1, %r13;" & LF
     & "  mad.lo.u32 %r20, %r16, %r2, %r20;" & LF
     & "  mul.wide.u32 %rd12, %r20, 4;" & LF
     & "  add.u64 %rd13, %rd6, %rd12;" & LF
     & "  add.u64 %rd14, %rd5, %rd12;" & LF
     & "  ld.global.f32 %f5, [%rd13];" & LF
     & "  ld.global.f32 %f6, [%rd14];" & LF
     --  the value's term first, then the key's, as the CPU adds them
     & "  mul.rn.f32 %f7, %f4, %f6;" & LF
     & "  add.rn.f32 %f2, %f2, %f7;" & LF
     & "  mul.rn.f32 %f8, %f3, %f5;" & LF
     & "  add.rn.f32 %f1, %f1, %f8;" & LF
     & "  add.u32 %r17, %r17, 1;" & LF
     & "  bra AKH;" & LF
     & "AKNEXT:" & LF
     & "  add.u32 %r16, %r16, 1;" & LF
     & "  bra AKT;" & LF
     & "AKSTORE:" & LF
     & "  st.global.f32 [%rd7], %f1;" & LF
     & "  st.global.f32 [%rd8], %f2;" & LF
     & "AKDONE:" & LF
     & "  ret;" & LF
     & "}" & LF;

end Llamada.GPU.Step_PTX;
